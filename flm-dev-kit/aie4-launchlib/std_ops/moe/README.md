<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe: a token row's whole MoE on all 12 cores

Router, top 8 + softmax, the 8 routed experts, the shared expert and their
weighted sum, for one token row (decode) or a few rows in turn (short
prefill), in one call. A second program, **moe_norm** (the same kernel and
design, NORM = 1), also folds in the post-attention
rms_add: [x | h'] = rms_add(h, attn_out) with norm_post, bit-exact to the
rms_add app, written to post_attn_norm, then the MoE of x. The routed experts' addresses are made on the device:
no host work between the router and the experts.

```
moe_out = sum_k bf16(w_k) bf16(down_k(x)) + bf16(bf16(down_s(x)) bf16(sigmoid(gate . x)))
w = bf16(softmax of the top 8 logits)       logits = router x, fp32
expert: h = bf16(bf16(silu(bf16(gate x))) bf16(up x)), down = bf16(W_down h)
```

## Files

| File | Contents |
|---|---|
| `config.toml` | The model numbers (D, INTER, EXPERTS, TOP_K, EPS). |
| `iron/moe_design.py` | The floorplan, the BD chains and all the design numbers. With `--header` it writes `gen/<program>_params.hpp` (namespace `moe` or `moe_norm`). |
| `iron/moe_norm_design.py` | Calls `moe_design.main("moe_norm")`. |
| `kernel/moe_kernel.hpp` | The core kernel `moe_core`, and `zero_int32`, `make_pick`. The lock IDs and values come in as int32 arguments. |
| `kernel/q4k_l1.hpp` | The Q4_K chunk product from L1 (mvm's `q4k_kernel.hpp`; the q groups are hand asm). |
| `kernel/asm/` | `gen_q4k_groups_asm.py` writes `q4k_groups.s` (the q groups of one chunk, II = 38; a copy of mvm's). `op.mk` links it into each kernel object. |
| `kernel/moe.cc`, `kernel/moe_norm.cc` | Each includes its params header, sets `namespace params`, then includes `moe_kernel.hpp`. |
| `host/moe_seq.hpp` | `moe::sequence`, `moe::sequence_norm` and the metadata classes. All on uC 0. |
| `host/test_moe.cpp` | The test against the CPU reference, and the timing (1 cold + 100 reruns). |
| `host/trace_moe.cpp`, `trace.toml` | `make trace` (`TRACE_PROGRAM=moe_norm` for the other program): the traced ELF of one row, column 2 traced. |
| `NOTES.md` | Agent notes: bound, tries, assumption audit, open ideas. |

The compiler is Peano. The ring index of the W buffers is kept in `pp`
between launches: a row is 152 chunks on the shared column, which is not a
multiple of the ring size 3.

## Floorplan

Column c runs 3 experts on its 4 cores: column 0 the top slots 0-2, column 1
slots 3-5, column 2 the shared expert, then slots 6, 7. Column 2 also runs the
router (4 logit panels, one per core), takes the top 8 and sends them (ids,
bf16 weights: one 64 B beat) west on the core streams, which later carry the
partial sums; column 1 passes them on. Column 2 streams 19 rounds a row,
columns 0 and 1 18.

```
            col 0                  col 1                  col 2
  shim      MM2S 0  x (*)          MM2S 0  x (*)          MM2S 0  x (*), shared gate vector
            MM2S 1  W rows 0, 1    MM2S 1  W rows 0, 1    MM2S 1  W rows 0, 1
            MM2S 2  W rows 2, 3    MM2S 2  W rows 2, 3    MM2S 2  W rows 2, 3
            S2MM 0  moe_out
  mem tile  W slots (4 slots x 4 rows x 8 chunks), x | gate, logits [256] fp32, h [3][512]; col 0 moe_out
  core r    router panel r; per expert gate|up panels 4j + r (j < 4), the GLU,
            down panels 16j + 4r + i (i < 4, j < 2), sum into its 512 rows
  streams   core (2, r) --top 8, then fp32 512 rows--> core (1, r) --sum--> core (0, r) --bf16--> mem 0
  (*) moe_norm: [h | r | w] instead of x; every core makes x = rms_add itself,
      core (0, 0) sends [x | h'] to mem 0 -> shim 0 S2MM 0 ahead of moe_out
```

A column's weights are one stream of **rounds** of 32 Q4_K chunks (303 KB):
the router's 4 panels, then 6 rounds per expert (4 of gate|up panels, 2 of
down panels). Core r takes chunks 8r..8r+7 of every round, so every round
splits the same way and the mem tile needs no per-phase BDs. Each half of a
round (rows 0, 1 / rows 2, 3) has its own shim channel and mem tile S2MM: one
shim MM2S alone streams only ~35 GB/s (its read latency). Whole chunks go to
L1 (ring of 3), and the kernel reads q from L1 (`kernel/q4k_l1.hpp`: mvm's
q4k_kernel.hpp), which leaves the core streams for the
partial sums.

After the router each core of column 2 gets all 256 logits (mem tile gather +
broadcast) and takes the top 8 of the first EXPERTS itself (ties by index) and their softmax; the
other columns' cores get them on the core stream. Core (c, 0) writes the shim BD words 0-1 of its column's routed experts (2 halves
each) into its RTP buffer, from the experts' start that the uC read back once
from an unpushed BD (`npu_sequence::rtp_write_bd_address`). The uC waits
for that core's lock (`seq.lock_acquire`), copies an expert's 4 words in one
job (`seq.npu_uc_bundle`: READ_32 into r0..r3, WRITE_32_D into both BDs) and
pushes the BDs. All runs on uC 0 (rule of 2026-11-18), so the order of the
columns is on the critical path: the router BDs first, then the first expert of
columns 1 and 0, then their other experts, then the routed experts of column 2
(it has the shared expert in its queue). After each expert's
gate|up rounds the 4 cores' h pieces are gathered on the mem tile and
broadcast back.

Mem tile channels follow its switch's reach (AIE4 spec Fig. 6-7): shim in on
S2MM 0, 1, 4; core MM2S in on S2MM 2, 3, 6, 7; to the cores MM2S 0-3 (W) and 5
(broadcast); out MM2S 4. No data flow is on the 32-bit network.

## Shapes and buffers

```cpp
// moe/bf16/host/moe_seq.hpp
void moe::sequence(npu_utils::npu_sequence &seq, int rows, Bind x, size_t x_stride, Bind router, Bind experts,
                   Bind shared, Bind out, size_t out_stride);
```

| Bind | engine buffer | layout |
|---|---|---|
| `x` | `post_attn_norm` (x half) | row t at `x + t * x_stride`: [2048] bf16 |
| `router` | `router_lb` | Q4_K chunks [8 panels][8]; panels 0-3 (ROUTER_ROWS = 256 logits) are read. Rows EXPERTS..255: padding (zero by custom; never selected) |
| `experts` | `experts_lb` | [EXPERTS][EXPERT_BYTES]: 128 gate\|up chunks [16 p][8 kc], then 64 down [32 p][2 kc] |
| `shared` | `shared_lb` | one chunk (first 4 KiB: the gate vector, bf16), then the shared expert's 192 chunks |
| `out` | `moe_out` | row t at `out + t * out_stride`: [2048] bf16 |

```cpp
// moe_norm (decode, one row): post_attn_norm and the MoE in one call
void moe::sequence_norm(npu_utils::npu_sequence &seq, Bind h, Bind r, Bind w, Bind xh, Bind router, Bind experts,
                        Bind shared, Bind out);
```

| Bind | engine buffer | layout |
|---|---|---|
| `h` | `input_norm` + ROW_BYTES (its h row) | [2048] bf16 |
| `r` | `attn_out` | [2048] bf16 |
| `w` | `norm_post` | [2048] bf16, as stored |
| `xh` | `post_attn_norm` | [x \| h'] [2][2048] bf16, as rms_add (L = 1) writes it |

The engine registers it on app `moe_norm`; it replaces the rms call before
moe (`moe::sequence` on app `moe` stays for rows > 1).

`rows` is 1 (decode) or more (short prefill: the rows run one after the
other in one call, row t + 1's router queued behind row t's experts). The
engine's scratch buffers `router_logits`, `expert_y`, `shared_y` are not used. Decode: `moe::sequence(rt, 1, x, 0,
router, experts, shared, out, 0)`.

## EXPERTS below 256 (2026-11-19, issue 001-kernel-to-moe)

`EXPERTS` is the real expert count: a multiple of 32, at most `ROUTER_ROWS` (256).
The router stays one round of 256 rows (4 panels, one a core): rows past EXPERTS
are padding the caller fills (zero). `top_k` searches logits 0 .. EXPERTS only
(it always did: `VECS = EXPERTS / 32`), so a padded row is never a candidate and
no expert address >= EXPERTS x EXPERT_BYTES is formed. The design asserted
EXPERTS == 256 (router chunks == one round); now `ROUTER_ROWS` (256) sizes the
router and the logits buffer. At EXPERTS 256 the programs are byte-identical to
before (all 56 package files compared, only `config.toml`'s comment differs).

The test takes every size from `moe_params.hpp` (no model header) and routes on
the CPU itself (fp32 logits of the EXPERTS real rows, top 8, ties to the lower
id, bf16 softmax of the 8, bf16 sigmoid of the gate): at EXPERTS 256 the same
ids, weights and shared scale as `cpux::route` (checked on 6 rows). Router rows
EXPERTS..255 are zero. Case "neg": the real rows with S = 0 and x = +-|x| make
every real logit < 0 (-52.5 at most), so a padded row (logit 0) would win
without the EXPERTS bound; its output must match the CPU's picks. The
expert_ffn reference (`cpux::expert_ffn`) is used only at D 2048 and 192
chunks an expert (its fixed sizes); otherwise "rel L2 vs cpux" is the exact one.

Measured 2026-11-19, load 3.3, `make test` 5 times each, interleaved, median (us a row):

| config | result | moe 1 row | moe 4 rows | moe_norm |
|---|---|---:|---:|---:|
| default (EXPERTS 256) | 5/5 PASS | 154.5 | 144.7 | 152.2 |
| EXPERTS 192 | 5/5 PASS | 154.1 | 145.8 | 154.3 |

The same weight bytes a row (the router is 4 panels either way): 192 is within
1.4 % of 256. Both are ~10 % above the 11-14 benchmark (140 us): machine load.
`host/trace_moe.cpp` still includes `qwen_model.hpp` and `cpux::route` (256 experts):
`make trace` is for the default config only.

## Numbers

`make -C moe/bf16 test ARGS="--tokens 4"` (random Q4_K weights, no model file; `--calls`
for the timing). Each token row is checked
as its own call and as a row of one multi-row call, against `cpux::route`
(the router dequantized) + `cpux::expert_ffn`, and against the decode
kernel's numerics (exact dequant, fp64 sums, the same bf16 points: "exact").
2026-10-29, the machine shared with other builds (±5 us run to run, and
slow spells of +30 us; best of 8-20 runlists of 16 calls):

| | rel L2 vs cpux | vs exact | us a row | GB/s |
|---|---|---|---|---|
| random, 1 row a call (moe) | 2.6e-3 - 4.7e-3 | 1.7e-3 | 154.6 - 156.4 | 107 - 108 |
| random, 4 rows a call | the same per row | | 142.0 - 143.1 | 117 |
| moe_norm, 1 row a call | 4.4e-3 | 1.6e-3 | 158.3 - 161.5 | 103 - 105 |
| rms_add + moe, 2 calls | | | 170.4 - 172.5 | |
| layer 0 / 39, 1 row (4 tokens + 1 moe_norm each) | 8.5e-3 - 1.2e-2 | 1.8e-3 - 2.7e-3 | 154 - 155 | 108 |
| layer 0 / 39, 4 rows a call | the same per row | | 142 - 144 | 116 - 117 |

moe_norm's [x | h'] is bit-identical to the rms_add app's and to cpux::rms_add
(h' and x) on every run, random and real norm_post. GB/s counts the 16.7 MB
a row streams (8 experts + shared, 1.82 MB each, the router 0.3 MB).
cpux::expert_ffn rounds every dequantized weight to bf16 (the prefill
kernel), hence its ~1e-2 on real weights; "exact" is what this kernel
computes. ~121 GB/s is the DDR ceiling (mvm on lm_head), so a row's 16.7 MB
take >= 138 us; a call adds the program switch (~14 us).
History: one W shim channel a column 192 us (one shim MM2S streams ~35 GB/s),
two channels 174 us, BD writes behind the router and statics out of DM ~160
us, the router in column 2 only ~155 us (-1 to -2 us; 4 rows -2.5 us a row).

The table above is from the old chess kernel. The Peano port (not tuned),
2026-10-30, random weights, best of 5: 1 row a call 165 us (101 GB/s), 4
rows a call 149 us a row (112 GB/s), moe_norm 172.5 us, rms_add + moe 187
us. The rel L2 values did not change.

The tuned Peano kernel, 2026-11-09 (`make test`: 1 cold call + 100 reruns, outputs
poisoned and checked; warm median of 5 runs, interleaved with the old build in one
session; the run to run noise is +-3 us and the machine load moves all numbers by
up to 10 us, so compare only inside one session). Bit-identical to the Peano port
before: rel L2 3.3e-3 (vs cpux::expert_ffn), 1.7e-3 (vs "exact"), cosine 0.99999.

| | before | now | GB/s now |
|---|---|---|---|
| moe, 1 row a call | 157.3 us | 141.2 us | 118 |
| moe, 4 rows a call | 148.5 us a row | 133.2 us a row | 125 |
| moe_norm, 1 row | 159.8 us | 140.1 us | 119 |

What changed (details and the numbers of each step: NOTES.md): the top 8 is a vector
loop (it was 15k core cycles on the critical path of columns 0 and 1), one uC for each
column with one row, 4 mem tile slots, the q groups of a chunk in hand asm (mvm's) and
the x part of the chunks made once for each x. Model: 11.6 us empty launch + 16.68 MB /
~128 GB/s (the DDR rate of 6 shim streams) = 142 us: a decode row is at it.

## Not done

- moe_norm is one row only (decode). Prefill does not use this op: the engine runs the experts as `dqmm` jobs
  after `moe_route`. `moe` with rows > 1 is run by `host/test_moe.cpp` only.
- Columns 0 and 1 wait for the routing (router weights on 2 streams, logits, top 8, the
  stream hop, uC copy) while column 2 streams the shared expert: only 2 of the 6 W streams
  read DDR in that time.
- Column 2 streams 19 rounds a row, columns 0 and 1 18: the router could
  move into the shared expert's gap only by splitting experts across columns.
- 12 W streams (4 shim channels a column, packet flows as mvm): at most -3 to -8 us. NOTES.md has the plan.

`make trace` (column 2 traced; `TRACE_PROGRAM=moe_norm` for the other program) and `make dataflow`
work for both programs.
