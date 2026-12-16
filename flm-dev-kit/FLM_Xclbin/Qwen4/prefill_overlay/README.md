<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_overlay — Qwen4 dequant_mm (bfp16) on the decode weights

Qwen4-35B-A3B prefill runs every matrix product of a layer as a bfp16
dequant_mm on all 32 cores, reading the weights **in place** from the buffers
the decode engine keeps (`FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_decode.cpp`):
no second copy of the 35B model for prefill.

* routed experts: Q4_K, the decode's expert units (gate | up with the fused GLU,
  then down)
* every dense product: Q8_0, the decode rounds' 16-row half-block units (mHC down
  and up, shared expert gate | up and down, out, in_proj of both mixers)

| 2048 rows (Strix Halo, NPU2, Peano) | time | |
|---|---|---|
| expert gate \| up + GLU, Q4_K 2048 -> 512 | 725 us | 11.9 TOPS |
| expert down, Q4_K 512 -> 2048 | 496 us | 8.7 TOPS |
| in_proj GDN, Q8_0 2048 -> 12352 | 7328 us | 14.1 TOPS |
| in_proj attention, Q8_0 2048 -> 9216 | 5360 us | 14.4 TOPS |
| out, Q8_0 4096 -> 2048 | 2414 us | 14.2 TOPS |
| shared expert gate \| up + GLU, Q8_0 2048 -> 512 | 752 us | 11.4 TOPS |
| shared expert down, Q8_0 512 -> 2048 | 528 us | 8.1 TOPS |
| mHC down, Q8_0 8192 -> 256 | 1247 us | 6.9 TOPS |
| mHC up, Q8_0 256 -> 8192 | 1889 us | 9.1 TOPS (K padded to 512) |
| a layer's routed experts, 2048 tokens x top 8 of 256 | 11.6 + 10.7 ms | |

**dequant_mm** is the kernel of `../../dequant_mm_bfp16_rtm2_glu_512x512x512`
(weights dequantized to bfp16 inside the matmul, 128 x 512 x 64 tiles), here
with a runtime weight format (RTP 7): Q4_K units of 32 rows (2 per 256-column
block) or Q8_0 units of 16 rows (4 per block), both in the decode kernels'
order (`kernel/dq/q4_core.h`).

* **runtime m**: a dispatch of `rows` tokens runs `rtm_pick_geometry(rows)`
  rounds of 4 x m rows (m 16 .. 128), so a routed expert with 40 tokens does not
  pay for 512. The host re-arms the mem tiles' x / y descriptors for m and puts
  them back to m = 128 after the run (`rtm_rearm`); the cores get m in their RTP
  block. One run takes any number of jobs (`gen_dq_seq`): a layer's experts, by
  m, largest first.
* **fused GLU** (act 3): an array column takes 32 gate rows and the matching 32
  up rows and writes `silu(gate) * up`.

### dqx: x as bfp16 A tiles

The `dqx` op is dq with x already converted on the host into the bfp16 A tiles
the cores multiply (`host/xbfp.hpp`: blocks of one row's 8 k, a shared exponent
byte and 8 int8 mantissas, rounded exactly as the cores' `conv_even` does). x
then takes 1.78x fewer bytes and the cores skip the conversion; y is bit for bit
dq's. A core takes x through a ring of 3 chunks of 16 rows x 128 k (2304 B) at
its x0, whose position (RTP 9) the core keeps across calls and resets after a
switch. Same weights, y, routes for w and y, and rules as dq.

* job x layout: `[Din / 512 k tiles][NB 16-row blocks][64 k8][16 rows][9 B]`
  at `dq_job::xb_off`, NB = `xb_nb` (a run of many jobs packs each job's rows on
  their own, so no k-tile stride exceeds the shim's)
* the NPU time of the 40 layers' products at 2048 tokens: dq 1365 ms, dqx
  1217-1229 ms
* a switch between dq and dqx (or any full switch) costs about 260 us

### sx: the dense Q8_0 products at 128 n per column

dq and dqx stream every core's x on its own, so the dense products are bound by
the x stream (one shim stream per core row, ~43% of the MACs at best). The `sx`
op (`kernel/sx.h`, `iron/sx_tiles.py`) shares the work the other way: a core
computes 8 m8 groups x 128 n with its accumulator in bf16, an array column takes
8 units (128 n) per pass, and each unit is streamed once per column and read by
both cores of a pair. x is the host's bfp16 tiles in the sx layout
(`[K / 256][groups8][kt 32][r 8][9 B]`, `sx_pack_x`).

* a call is 4 core rows x 8 mg rows x 1024 n; `sx_pick_geometry(rows)` picks the
  row blocks and mg (`sx_rows(rows)` rows computed); a pass whose units fit the
  mem tile keeps them there for all row blocks (`sx_rearm`)
* Q8_0 units in place as in dq (nb dividing 8); mHC down (2 splits of K / 2) runs
  as twice the passes, each split's partial y at its own 1024 columns: the caller
  adds the two
* y_acc in bf16: the numbers are dq's up to the order of the sums (fp64 rel-rms
  0.89-0.96%, the same as dq), not bit for bit
* sx and dq / dqx write disjoint stream-switch ports: `gen_switch` first clears
  the ports any other op sets (`stale_ports`), so a switch leaves no stale
  circuit

| 2048 rows, sx | time | |
|---|---|---|
| in_proj GDN, Q8_0 2048 -> 12352 | 4787 us | 21.6 TOPS |
| in_proj attention, Q8_0 2048 -> 9216 | 3282 us | 23.6 TOPS |
| out, Q8_0 4096 -> 2048 | 1438 us | 23.9 TOPS |
| mHC up, Q8_0 256 -> 8192 | 1071 us | 8.0 TOPS |
| mHC down, Q8_0 8192 -> 256 | 1603 us | 5.4 TOPS |

mHC down alone is slower on sx than on dq, but in a layer it sits between mHC
products that run on sx: on sx it saves the switches, and the layer's mHC time is
the same either way.

### Where the weights are

An array column computes one *group* per pass: 64 output rows, or 32 GLU
channels.

* Q4_K experts: a group's units are contiguous in the decode buffers (gate | up:
  16 units, `[cb][gate, up]`; down: 4 units, `[cb][2 row blocks]`), one linear
  shim DMA.
* Q8_0 rounds: the decode packs a round's units per channel as `[G][nc][nb]`
  (`plan()`, `pack()`). A group's 4 units (GLU: 2 gate + 2 up) are runs of 4, 2
  or 1 adjacent units at a constant distance; `w_group` streams them per column
  block with one 4-d shim DMA per column split (mHC down has 2 splits). nb 5 has
  groups that straddle two decode groups unevenly, so in_proj of the GDN layers
  is packed with nb 4 (4% more decode bytes than nb 5).
* mHC up has K = 256: its weights are streamed twice against x zero padded to 512.

## How it works

An xclbin fixes the stream routes, DMA BDs and lock values at load time. The
base xclbin only holds the cores' arenas, RTP blocks, op locks and programs; the
host writes the dq op's routes, BDs, locks and chain starts into the array with
the first run (`gen_switch`). The layout leaves room for a second op (attention)
the same way.

* **base xclbin** (`iron/overlay_aie.py base`): per core an *arena*
  (`iron/layout.py`), an RTP block and an op lock; per mem tile an arena; the core
  programs. No routes, no DMA chains.
* **op variants** (`overlay_aie.py dq`, `dqx`, `sx`): base + the op's locks, chains and routes
  (`iron/dq_tiles.py`, `iron/sx_tiles.py`). Never run: `aiecc --aie-generate-txn` dumps its load-time
  configuration as register writes, `tools/extract_txn2.py` turns it into
  `host/op_configs.hpp`. `tools/check_memtile_bds.py` checks that the mem tile
  descriptor ids, lengths, channel starts and lock values are the ones
  `rtm_rearm` rewrites.
* **switch** (`host/overlay_host.hpp`, `gen_switch`): reset every DMA channel,
  write the routes, BDs and lock values, start the chains.
* **core program** (`kernel/fused_e.cc`, `fused_o.cc`): `kernel/dispatch.h`
  waits on the op lock, reads the RTP block (op, number of calls, "just
  switched", K / 512, m / 16, act, format) and runs the calls. The kernel sets
  its rounding mode (`conv_even`) itself.

## Rules for the caller

* Keep `configured` (the op the array is set up for) across runs.
* **After any other xclbin ran** (the decode layers), pass `configured = -1`:
  the NPU reloads the overlay and everything the host wrote is gone.
* **On HRX, every run is a full switch**: HRX may recreate the overlay's context
  between two runs.
* A job of `rows` rows computes `dq_rows(rows)` rows: x and y must span that many.
* All jobs of one run share Din, the weight format and the activation.

## Build and test

```
export MLIR_AIE_DIR=/path/to/mlir-aie
export PEANO_INSTALL_DIR=/path/to/llvm-aie   # the pinned Peano
source ../../setup.sh   # FLM_Xclbin/setup.sh
make            # kernels, base xclbin, txn dump, op table (+ checks), run.exe
./run.exe       # --iters N (timing), --soak N (dispatches per case), --quick (checks only)
./run.exe --xbfp   # the same with dqx, after checking every case bit for bit against dq
./run.exe --sx     # the sx op on the dense products: fp64 error, row counts, speed
```

`DQ_SWTIME=1` also times an op switch; `DQ_SWEEP=1` the experts' time per
expert against their row count. With `--sx`, `SX_SWTIME=1` times the switches
to and from sx and `SX_MIX=1` alternates sx with dq / dqx runs, every result
checked bit for bit against runs after a full switch.

`run.exe` packs random q4nx weights the way the decode engine does and checks

1. the nine products above at 64 .. 2048 rows: fp64 rel-rms (Q8_0 ~0.84%, Q4_K
   down 0.88%, GLU 1.6-1.7%), every row count bit for bit against the 2048-row
   run, nothing written past the covered rows;
2. batches of 8 experts with 7 .. 520 rows (m 16 .. 80) in one run, bit for bit
   against single-expert runs;
3. a soak: 200 dispatches per case, cases and row counts shuffled;
4. speed, and one layer's experts at 2048 tokens.

Result 2026-12-04: PASSED, soak 1800 / 1800. 2026-12-10 `--xbfp`: all nine
products at 2048 and 200 rows dqx == dq bit for bit. 2026-12-13 `--sx`: PASSED,
fp64 rel-rms 0.89-0.95 %, soak 200 / 200.

## Peano

* the ping/pong flags use `AIE_PING_FLAG` (in `.data`, volatile: Peano does not
  treat a lock acquire as a barrier for a flag it can prove).
* `tools/check_stack.py` checks the deepest call chain against the 4 KB stack
  (every build).
