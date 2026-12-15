<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# conv1d — causal depthwise conv1d + SiLU (gated DeltaNet's short conv), 12 cores

`y[t][c] = act(sum_{k=0..TAPS-1} w[k][c] xs[t + k * DILATION][c])`, `act` = `ACTIVATION` in `config.toml`: `"silu"` (default) or `"none"`
(y = the sum; build with `config_none.toml`). `DILATION` defaults to `1` (`config_d3.toml` sets `DILATION = 3` for Qwen4 PLE).
`STATE_ROWS = (TAPS - 1) * DILATION`, `xs = [state (STATE_ROWS rows); x (L rows)]`,
`w[TAPS - 1]` on the newest row; the last `STATE_ROWS` rows of `xs` go back into the conv cache. One app for decode (L = 1) and prefill
(any L: the x and y BDs count the rows in the D3 dimension, which has no size field; tested to L 65536). Kernel: `kernel/conv1d.cc` + `kernel/asm/cv_conv2.s`: two rows at a time, as four short loops
over the 2 rows (conv in hand asm, 1 + exp2, seed of 1 / d, Newton step and y), the fp32 rows in L1
between the loops: Peano does not software-pipeline one long fp32 chain (it had 41 cycles a
vector), but it pipelines each short loop. The channel width is a constant of each core, L the one RTP
word; the fp32 rows are design buffers.

## Floorplan

Core r of column c takes `W_c` channels from `base[c] + r W_c`: W = 704 on
column 0, 672 on columns 1 and 2 (bases 0, 2816, 5504). The 4 cores of a column have adjacent channels, so
their rows side by side are one run of 4 W channels (5.6 KB) of a y row.

```
shim c MM2S r --> w [W/32][4][32], state [3][W], x [L][W] --> core r S2MM 0 (ring of 8 row slots; w is its first 4 rows)
core r MM2S 0 --> L y rows, 3 state rows --> mem c S2MM y_in(r) = 2, 3, 6, 7 (2 slots)
mem c MM2S 4 --> the rows of cores 0..3 in turn --> shim c S2MM 0 --> y [L][4W], state [3][4W]
```

The mem tile only merges the 4 cores' rows into one stream (mem switch: from the cores only S2MM
{0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7}). One y stream a column of 5.6 KB runs instead of two of 2.8 KB:
the DDR writes were 25 to 40 % slower, and noisy, with the short runs.
L1 of a core: ring 11 KB, w 5.5 KB, y 2.8 KB, 4 fp32 rows of 2 rows (s, d, r0, c) 22 KB, in
the 4 banks so that no loop reads and writes one bank.

The runtime sequence runs on uC 0 (all shim tokens route to column 0 `Controller32`). Per column:
8 RTP words (`n` and `valid`, written before the first push), 14 shim BDs (w, state, x for 4 cores; y, state_out), 1 token.
All BD chains are rings: w goes through the ring of a core in each launch and the kernel copies it to its w
buffer. So each launch is the same sequence and the program can `rerun`.

## Interface

`host/conv1d_seq.hpp`:

```cpp
void conv1d::sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out, int valid = 0);
```

| Bind | layout |
|---|---|
| x | `[L][8192]` bf16, qkv (q 2048 \| k 2048 \| v 4096) |
| w | `[4][8192]` bf16, `ssm_conv1d.weight` as q4nx stores it |
| state_in, state_out | `[3][8192]` bf16, the engine's "conv" cache; may be the same Bind |
| y | `[L][8192]` bf16 |

42 shim BDs, 12 RTP words (L). L is 1 or more, with no limit of its own (2026-11-12; `NOTES.md` section 7 lists the BD
fields). `metadata::rerun` can be true (2026-11-11): no once-only BD.
A core reads its RTP word when its w rows are there, so the host writes the RTP words before the first push.

## Sizes (library; all numbers in `config.toml`)

| | sizes | state |
|---|---|---|
| tuned | D 8192, TAPS 4, DILATION 1 (`cv_conv2` / `cv_conv4`) or DILATION > 1 (`cv_conv2_d`, e.g. `config_d3.toml` DILATION 3) | verified on HW (`bf16`, `mxint8`, `q8_1`; see `NOTES.md` §12) |
| general | D = a multiple of 128 (`bf16`/`mxint8`) or 256 (`q8_1`), `TAPS >= 2`, `DILATION >= 1` while ring + state + work fit 32 KiB/bank L1 (`pass_conv1_gen` fallback when `TAPS != 4`) | `TAPS=3, DILATION=2` verified on HW (`bf16`, `mxint8`) |
| not supported | `(TAPS, DILATION, D)` exceeding 32 KiB per core L1 bank, or `D` unaligned | design script stops with a clear message |

## Measured (HW, 2026-11-11, `make test`: 1 cold + 100 reruns, median of 5; A/B interleaved with the build of 2026-11-10)

| L | 2026-11-10 (100 warm calls) us | now (rerun) us | y bits |
|---:|---:|---:|---|
| 1 | 16.9-17.3 | 11.3-11.5 | same hash |
| 36 | 27.5-27.7 | 23.2-23.9 | same hash |
| 256 | 97.0-100.1 | 91.3-95.1 | same hash |
| 2048 | 661.7-688.6 | 653.0-680.1 | same hash |

Errors as in the table below (the y bits did not change). The machine had 6 more agents on the NPU and the DDR (3 % noise).
In the engine a call after another program is a warm call (no rerun): it keeps the old time there.

## Measured before (HW, 2026-11-10, `make test`, 100 calls without rerun, see NOTES.md)

Random inputs against `cpux::conv1d_silu` (fp32 sum, bf16 y) and an fp64 reference; state
bit-exact (in place and in a separate buffer). us a call, interleaved A/B with the HEAD op, median of 5:

| L | before us | after us | speedup | y rel L2 (bf16 ref) | rel L2 (fp64, raw) | cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.0 | 17.0 | 1.65 | 6.8e-4 | 1.70e-3 | 0.9999986 |
| 5 | 32.4 | 18.1 | 1.79 | 6.5e-4 | 1.68e-3 | 0.9999986 |
| 37 | 65.3 | 27.7 | 2.36 | 7.2e-4 | 1.67e-3 | 0.9999986 |
| 256 | 295.6 | 98.1 | 3.01 | 7.1e-4 | 1.68e-3 | 0.9999986 |
| 2048 | 2175.8 | 667.8 | 3.26 | 7.2e-4 | 1.68e-3 | 0.9999986 |
| 4095 | 4325.7 | 1245.8 | 3.47 | 7.1e-4 | 1.68e-3 | 0.9999986 |
| 4096 | not allowed | 1270 | - | 7.1e-4 | 1.68e-3 | 0.9999986 |
| 16384 | not allowed | 4916 | - | 7.1e-4 | 1.68e-3 | 0.9999986 |
| 65536 | not allowed | 19614 | - | 7.2e-4 | 1.68e-3 | 0.9999986 |

Large L runs at the mixed DDR read + write ceiling (about 107 GB/s: T = 17 us + 0.30 us x L); L <= 9 is the launch (12 us)
plus 14 shim BDs a column. The raw error is that of a bf16 output (1.65e-3); the error against the bf16 reference is
the same as before the change (the same y bits on normal data).

## Run

```
make -C conv1d/bf16 package     # build/pkg/conv1d/
make -C conv1d/bf16 test        # the test on the NPU; ARGS="--L 1,37,256,37o --calls 100"
make -C conv1d/bf16 trace       # build/trace/conv1d/studio.html, summary.txt, funcs.txt (one call, 256 rows)
make -C conv1d/bf16 dataflow    # build/trace/conv1d/dataflow.html (no run)
PEANO_BIN=<peano>/bin python3 kernel/asm/gen_conv_asm.py kernel/asm/cv_conv2.s   # only after a change of the asm loop
```

`37o` is an L with outliers (one x in 64 is 20 to 200 in size): conv sums beyond +-44 and +-89, the
range of the exp2 of the SiLU. `make test` also runs the call with the state in place (the
engine's cache) and with a separate state_out; y and state_out have a guard row after the data. The timed
runlist is 1 cold call + N reruns (`ARGS="--rerun 0"`: warm calls); a last runlist has all the L in turn, 3 times,
as reruns (each L leaves the rings at another slot) and must give the same y bits.
Remove `build/*.exe` after you change `host/conv1d_seq.hpp` (the Makefile does not track it).

## Decode

gdn_decode's `sequence_fused` does the decode conv itself; this app is for
prefill (it still runs L = 1).

---

# conv1d_mxint8 — causal depthwise conv1d + activation, MX36 x in, MXINT8 y out (all 12 cores)

```
y[L][D/32 blocks] = MX(act(conv(state_in | dequant(x), w)))    state_out = last STATE_ROWS rows of (state_in | x)
```

`conv1d` with MX rows. x is `[L][36 D / 32 B]`: D / 32 MX36 units (4 x [E][8 int8], the y of `dqmm_mxint8`). The kernel
makes each x row bf16 with the identity MX MMAC (exact). y is `[L][33 D / 32 B]`: D / 32 OCP MXINT8 blocks
`[E8M0][32 int8]`, quantized by the core stream port (`put_ms_v32mxint8_ebs32`), bit-exact to `common/mxint8_ref`;
the y row is the qkv row of `gdn_prefill_mxint8`. w and the state stay bf16.
Base design: [../bf16/README.md](../bf16/README.md). Interface diff, results, bound, faults: [NOTES.md](NOTES.md).

## Program
- `conv1d_mxint8` (`iron/conv1d_mxint8_design.py`, `kernel/conv1d_mxint8.cc`, `host/conv1d_mxint8_seq.hpp`).
- Activation from the config: `config.toml` (silu), `config_none.toml` (none). D must be a multiple of 512.
- L is a run-time value (no limit). The runtime sequence runs on uC 0 only. `rerun` works.

## Asm leaves
- `kernel/asm/cv_conv2.s` (conv, as `conv1d`), `kernel/asm/rcy_put.s` and `kernel/asm/rcy_deq_put.s` (silu + MX put,
  6 cycles a vector; `rcy_deq_put` also makes the next x rows bf16 in the same loop), `kernel/asm/cvt_deq_put.s`
  (ACTIVATION none: MX put + the same deq). Generated and checked in; the
  Makefile assembles them, it does not regenerate them.
- Regenerate (in `kernel/asm/`, `PEANO_BIN` = Peano bin dir): `python3 gen_conv_asm.py cv_conv2.s`,
  `python3 gen_rcy_asm.py` (writes `rcy_put.s`, `rcy_deq_put.s`, `cvt_deq_put.s`).

## Run
```
make -C conv1d/mxint8 package
make -C conv1d/mxint8 test       # silu; also makes the gdn_prefill_mxint8 / gdn_decode params headers (row check)
make -C conv1d/mxint8 trace      # column 0, one call of TRACE_L rows; build/trace/conv1d_mxint8/
build/test_conv1d_gdn_chain.exe --package build/pkg   # needs build/pkg/gdn_prefill_mxint8 (NOTES.md section 9)
```
The none build and test: NOTES.md section 9.
