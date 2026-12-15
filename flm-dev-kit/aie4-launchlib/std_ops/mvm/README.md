<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# mvm — matrix-vector product (Q4_K W: bf16; packed bf16 W: bf16w; row-major bf16 W dot: dot_bf16/dot_mxint8/dot_q8_1; Q8_0 W: q8w; MX33 W: mxw)

`iron/mvm_design.py` has the floorplan and the mem tile channel rules. It
writes `gen/<program>_params.hpp`, which the kernel (`kernel/mvm_core.hpp`)
and the host use. `config.toml` has the sizes (D, X_K, EPS).
The design uses only the raw IRON APIs: each buffer, lock (explicit id),
flow and DMA BD chain is written out (`chain()` = one channel's BD ring).

`make trace`: the design gets `--trace-size`, adds the trace units and a
runtime sequence for one plain call of `TRACE_M` x `TRACE_K` rows (8192 x `X_K`).
`host/trace_mvm.cpp` runs it once and checks y; `trace.toml` sets the trace
buffer (argument 3, after x, w, y). Without `--trace-size` the MLIR has no
trace and an empty sequence (the host builds the real one, `host/mvm_seq.hpp`).
The kernel marks each call with `event0()` / `event1()` (noinline wrappers).

Programs: `mvm`, and `mvm_glu` (`iron/mvm_glu_design.py`, knob GLU). In
mvm_glu, each 64-row panel of W is [32 gate | 32 up] rows and its y is the
32 values h = bf16(bf16(act(gate)) up) (dqmm's glu_tile arithmetic; act: silu by default in the dense MLP, see `ACT` below). It is the
GLU variant for the dense MLP's gate | up of other models (the Qwen3.6 engine does not call it):
`mvm::norm_metadata(D, h, r, norm_w, xh, {{gate_up, mlp_h, 2 * 9216}}, true)`.

## Launch sequence and numbers (2026-11-11)

A launch of a column: 4 register writes (one packed RTP word a core: chunks of a panel, panels of the core, act, norm,
xh), the x BDs, then for each round 4 W BDs (no token) and one y BD (with a token; the y token of round g - 2
frees the BD ids of round g). A core starts when x is there (the core body takes the x lock, then calls the kernel, which reads the RTP word).
A column with no round gets no write and no BD.
`make trace` and its analysis work (the x lock is in the core body since 2026-11-12).
2026-11-12 (interleaved A/B, 100 reruns, bit-exact): the x lock in the core body costs nothing; the y BD after the
W BDs of its round gives 256 x 2048 10.8 -> 10.4 us, 2048 x 2048 29.8 -> 29.0, 2048 x 4096 49.3 -> 48.7,
8192 x 2048 89.9 -> 88.1, 24576 x 2048 244.1 -> 242.4, norm 8192 + 4096 128.4 -> 127.8 (NOTES.md has the rounds).
At 256 x 2048 the rest is the core: one panel = 8 chunks x about 545 cycles (4.4 us), not the launch.
Sizes: all in `config.toml` (D, X_K; K of a call a multiple of 256 up to X_K, M a multiple of 256, any number
of segments). There is one kernel variant (it is general); no size is hard-wired.
The programs and `mvm_seq.hpp` / `*_params.hpp` must be from the same build (the RTP layout changed on 2026-11-11 and on 2026-11-12 night).
Activation: the 2-bit RTP field `ACT` (`RTP_ACT_OFFSET`): `ACT_NONE` 0, `ACT_GELU` 1 (tanh form), `ACT_SILU` 2 (the codes of `mm`; one file defines them: `common/act_codes.py`; `python3 common/check_act_codes.py` checks the generated headers). It is one value for a call
(all segments). `mvm`: y = act(y). `mvm_glu`: h = act(gate) x up. Host: the `act` argument; tests: `--act N`.

measured (HW, 2026-11-11, rerun, 100 calls, 5 interleaved rounds in one session, machine load 6-10), us a call:

| shape M x K | 2026-11-09 sequence | now | floor (launch + bytes / 137 GB/s) |
|---|---:|---:|---:|
| 256 x 2048 | 14.7 | 10.8 | 7.5 - 8.4 |
| 2048 x 2048 | 31.8 | 30.3 | 24.7 |
| 2048 x 4096 | 51.5 | 50.4 | 42.4 |
| norm 9216 x 2048 | 102.8 | 99.1 | 86.6 |
| norm 8192 + 4096 x 2048 | 133.1 | 130.6 | 113.2 |
| 248320 x 2048 (lm_head, 20 calls, 4 rounds) | 2389 | 2251 | 2153 |

Outputs are bit-exact (FNV hash of y, printed by the tests, equal in all builds). The numbers move with the machine
load (7 agents shared the machine): only the difference inside a session counts.

## Norm mode (`mvm::sequence_norm`, added 2026-10-29 by the rms agent)

```cpp
mvm::sequence_norm(seq, 2048, h, r, norm_w, xh_out, segs); // or mvm::norm_metadata(...) as an app
```

The rms_add app with L = 1 folded into the projection after it: h'
= h + r, x = rmsnorm(h') norm_w, `xh_out` = `[x | h']` (2 x 2048 bf16, as rms
writes it), then every segment against x. One call instead of two.

- The x slot (core L1) is X_LEN = max(3 D, X_K) bf16 (any X_K builds; bank 3), and
  the host fills it whole. Norm mode sends h, r, w (MM2S 0 BDs 0..2), then
  X_LEN - 3 D bf16 of padding (the first ones of h) if the slot is larger
  (BD 3). Plain mode sends x `reps` = X_LEN / K times (one BD), then
  `pad_len` = X_LEN % K bf16 of padding (the first ones of x, one more BD).
  The core does not read the padding. The sequence gives `Dtype::bf16` and element counts;
  `shim_copy`/`shim_linear` convert to words. So K of a call is any multiple of 256 up to X_K.
  `sequence` does not check the number of segments (it reuses the shim BDs round by round); NOTES.md says at most 5
  (more than 5 were not run).
- The norm bit of the RTP word (`RTP_NORM_OFFSET`) is 1; every core makes x in place (`add_norm` in
  `mvm_core.hpp`, the rms_add kernel's code: x and h' bit-identical to the rms_add app).
- Core 0_0 sends `[x | h']` once, at the end of its launch, with `put_ms` on its core stream
  (packet `PKT_XH`) straight to shim 0 S2MM `SHIM_XH` (shim BD `SHIM_BD_XH`). Plain mode sends nothing
  on it (the core has no xh bit).

`host/test_mvm_norm.cpp` (`make test ARGS="--segs 8192,4096"`): against
rms_add + mvm (bit-identical `[x | h']` and y) and cpux; after one call, 16 norm
calls, and plain / norm calls in turn. us per norm + projection (best of 10
runlists of 16), 2026-10-29:

| segments (K = 2048) | sequence_norm | rms_add + mvm | saved |
|---|---:|---:|---:|
| 256 | 19.8-20.3 | 33.4-34.0 | 13.6 |
| 2048, 256, 512 | 50.3-52.9 | 60.3-64.7 | 10-12 |
| 9216 (attn qkv) | 103.2-106.4 | 116.1-117.5 | 11-13 |
| 8192, 4096 (lin qkv + z) | 132.0-133.3 | 146.0-147.7 | 13-15 |
| 248320 (lm_head) | 2463 | 2410 | noise (DDR-bound) |

## Qwen3.5-4B config (2026-11-02, history: that engine is not in this tree)

D = 2560, X_K = 9216, so X_LEN was 9216 bf16 (18 KiB in core bank 3; X_LEN = max(3 D, X_K)). Norm mode sent h, r, w,
then 1536 bf16 of h. us/call, best of 10 runlists of 16 (one run):

| call | us |
|---|---:|
| 2560 x 9216 (MLP down) | 257-269 |
| 2560 x 4096 (out_proj) | 125 |
| 9216 x 2560 | 120 |
| norm, 8192 + 4096 at K 2560 | 155.5 |
| norm mvm_glu, 2 x 9216 (gate \| up) | 224 |
| norm, 248320 (lm_head) | 2839 |

M = 2560 gives only 10 rounds for 3 columns (4 / 3 / 3), so the K = 9216 call
gets ~53 GB/s.

## Design bf16w: bf16 W (2026-12-04, std issue 003, request minicpm_4_7 `mvm_bf16_decode`)

Programs `mvm_bf16w`, `mvm_bf16w_glu` (preset package `mvm_bf16w`, namespace `mvm_bf16w::`, header
`host/mvm_bf16w_seq.hpp`). The same floorplan, sequence, norm mode, Segment list and act codes as design bf16; only W
and the activation arithmetic differ. Knob `W_BF16` in `PROGRAMS` (`iron/mvm_design.py`); the kernel is
`kernel/mvm_core.hpp` with `MVM_W_BF16` defined (`kernel/mvm_bf16w.cc`, `mvm_bf16w_glu.cc`). The Q4_K images are
byte-identical to the build before the change (48 of 48 `.img` equal at the default config).

- W: mm's packed layout with an empty head block, `[M / 64][K / 32][64 n][32 k]` bf16 = `mm::pack_rows(K, dst, w,
  nullptr, 0, M)` (K % 128 == 0, no bias); GLU `mm::pack_glu_rows`. The bytes prefill `mm` reads.
- A chunk is 128 k (4 steps, 16 KiB; `CHUNK_K`, the K granule of a call). Core slots w0 / w1 16 KiB in banks 1 / 2;
  mem tile 2 x 4 x 16 KiB. One shim BD a panel (K x 128 B, up to 1.9 MB at K 7680: shim length field 32 bits).
- Kernel: per step `load_staging` (4 KiB) + one bf16 MMAC (`bf16w_chunk`, dqmm's `mm_chunk` pattern); ~250 cycles
  a 16 KiB chunk (disassembly: 128 `vldb za` + 4 `mmac.f`), about 60 B a cycle a core; DDR needs 9.5. Not core bound.
  PM 5088 B (`mvm_bf16w`), 4800 B (`_glu`); stack measured 512 B of 2048.
- Activation in fp32 (unlike design bf16): g, u stay fp32 sums; act(g) = g sigmoid(z), z = g (silu) or
  2 sqrt(2/pi)(g + 0.044715 g^3) (GELU tanh form), sigmoid by `aie::exp2` + two Newton steps (mm's GLU code).
  GLU: h = bf16(bf16(act(g)) u). Design bf16 keeps its NLF tanh on bf16(g) and multiplies bf16(u): against fp64 it
  is 1.1e-2 (GELU) / 1.6e-2 (silu) rel L2 at |g| ~ 0.6, and GLU act 0 3e-3 (u rounded first); bf16w: 1.7e-3 /
  1.6e-3, GLU act 0 1.8e-8, silu 1.0e-3 to 1.2e-3 (HW 2026-12-04). Design bf16 is unchanged (its callers' bits).
- X_K: any multiple of 256 (x slot X_LEN = max(3 D, X_K) in bank 3 with the y slot: X_LEN up to about 15 K).

Test: `host/test_mvm_bf16w.cpp` (`make test DESIGN=bf16w` or `PKG=mvm_bf16w`): `--plain M[+M..]xK,..`, `--norm M[+M..],..`,
`--glu M,..`, `--act N`, `--calls N`, `--big-calls N`. Random bf16 W and x against fp64 sums (rel L2 <= 2e-3); norm:
`[x | h']` and y bit-identical to rms_add (L = 1) + a plain call; the cold check call equals the reruns bit for bit.
Timing: 1 cold + N reruns into a poisoned y, median of 5 runlists, then a mixed runlist; CPU reference last.

Measured (HW 2026-12-04, minicpm_4_7 config D 1024 X_K 3584, 5 `make test` runs, all PASS, y hashes equal in all;
machine shared, load 2-3.6; the Q4_K design in the same session ran 20-30 % slower than its 11-14 benchmark):

| call | us (median of the 5 runs) | GB/s of W | % of model (7 us + W / 137 GB/s) |
|---|---:|---:|---:|
| plain 6144 + 2048 x 1024 (qkv + z) | 155.9 | 107.6 | 83 |
| plain 1024 x 2048 (out_proj / o_proj) | 54.5 | 77.0 | 69 |
| plain 1024 x 3584 (down_proj) | 79.8 | 92.0 | 74 |
| norm 5120 x 1024 (full-attn qkv) | 105.1 | 99.7 | 80 |
| glu 7168 x 1024, silu (gate \| up) | 141.5 | 103.7 | 80 |
| plain 248320 x 1024 (lm_head) | 4208.6 | 120.8 | 88 |
| norm 248320 x 1024 (final norm + lm_head) | 4201.6 | 121.0 | 89 |

What limits it (probes, same day): one round alone (256 x 2048, one column) 24.3 us; three rounds on three columns
(768 x 2048) 41.4 us: the columns share DDR at ~115-120 GB/s today; 256 x 128 (no W) 13.8 us is the fixed cost
(launch, x, y, `fill_idle`). Panel size does not matter (K 1024 / 1152 / 1280 / 1408 / 2048 / 3584 at ~25 MB: 110-113
GB/s), so the 16 KiB-aligned panels do not collide in DDR. Small M has few rounds: 1024 rows = 4 rounds = 2 / 1 / 1
on the columns. Next to try (not done): spread the panels of a small M over all 12 cores (a partial round needs a
mem tile y chain that is not a fixed 4-core ring).

## Design q8w: Q8_0 W (2026-12-05, std issue 004, request minicpm_4_7_q8 `mvm_q8_decode`)

Programs `mvm_q8w`, `mvm_q8w_glu` (preset package `mvm_q8w`, namespace `mvm_q8w::`, header `host/mvm_q8w_seq.hpp`).
The floorplan, sequence, norm mode, Segment list, act codes and the fp32 act / GLU code of design bf16w; only W
differs. Knob `W_Q8` in `PROGRAMS` (only the q8w params headers have it); the kernel is `kernel/mvm_core.hpp` with
`MVM_W_Q8` (`kernel/mvm_q8w.cc`, `mvm_q8w_glu.cc`) plus the asm leaf `kernel/asm/q8_blocks.s`. The bf16 and bf16w
packages are byte-identical to the build before (programs and headers; HW 2026-12-05).

- W (io format `q8w`, `common/formats.py`): `[M / 64 panels][K / 256 chunks]`, a chunk = 64 rows x 256 k = 17408 B:
  d fp16 `[8 blocks][64 rows]` (1024 B), then q int8 `[8 blocks][64 rows][32 k]`. Total M K 34 / 32 B; a zero row is
  d 0, q 0. Host packers `mvm_q8w::weight_bytes`, `pack_rows`, `pack_glu_rows` take llama.cpp `block_q8_0` rows. GLU:
  panel p = gate rows 32 p .. 32 p + 31 over up rows 32 p ... prefill `dqmm` design q8w reads the same bytes.
- Math: w = fp32(d) q, never rounded. u = q ^ 0x80 = q + 128 is staged as bf16 bits 0x00uu = u 2^-133 (exact; the
  Q4_K staging trick), x as xs = x 2^k (exact); per block P' = xs . u 2^-133 (one bf16 MMAC), y += d P' + d cneg with
  cneg = -2^-126 sum xs (fp32, once a launch); y 2^(133 - k) at the end. Only fp32 sums round: rel L2 1.6e-3 to 1.7e-3
  vs fp64 (that is the bf16 rounding of y), GLU silu 1.0e-3.
- Kernel: `q8_blocks` (hand asm, `kernel/asm/gen_q8_blocks_asm.py`, II 38 a block, 334 cycles a chunk): 32 `vlda`
  + 32 `vbxor` + 32 `vunpack.2x za` + one MMAC + 4 `vmac.f` a block. 2176 B in 38 cycles is ~57 B a cycle a core;
  DDR needs ~8. Not core bound. PM 5712 B (`mvm_q8w`), 5456 B (`_glu`); stack measured 9088 B of 10240 (xs of X_K).
- K a multiple of 256, at most X_K (X_K a multiple of 256); M a multiple of 256.

Test: `host/test_mvm_q8w.cpp` (`make test DESIGN=q8w` or `PKG=mvm_q8w`), flags as test_mvm_bf16w (`--dump N` prints
rows). W random, quantized to Q8_0 per block (row 0 of each panel an all-zero block, row 1 a block with one value 40x
the rest, row 2 subnormal fp16 d), packed by the header's packers; y against fp64 sums of fp32(d) q (rel L2 <= 3e-3;
row 2 alone <= 1e-2); norm: [x | h'] and y bit-identical to rms_add (L = 1) + a plain call.

Measured (HW 2026-12-05, minicpm_4_7_q8 config D 1024 X_K 3584, `--calls 20`, 3 runs all PASS, y hashes equal;
median of the 3 run medians; bf16w the same day, one clean run of its test):

| call | q8w us | GB/s of W | bf16w us |
|---|---:|---:|---:|
| plain 6144 + 2048 x 1024 (qkv + z, 8.9 MB) | 92.4 | 96.4 | 157.2 |
| plain 1024 x 2048 (out_proj / o_proj, 2.2 MB) | 35.7 | 62.4 | 53.8 |
| plain 1024 x 3584 (down_proj, 3.9 MB) | 49.6 | 78.7 | 80.6 |
| norm 5120 x 1024 (full-attn qkv, 5.6 MB) | 66.0 | 84.4 | 105.3 |
| glu 7168 x 1024, silu (gate \| up, 7.8 MB) | 85.6 | 91.0 | 141.5 (catalog) |
| plain 248320 x 1024 (lm_head, 270.2 MB) | 2286.9 | 118.2 | 4208.6 (catalog) |
| norm 248320 x 1024 (final norm + lm_head) | 2275.6 | 118.7 | 4211.1 |

With 100 reruns (default test) lm_head is 2233 us (121 GB/s). Small calls carry the fixed cost (256 x 256: 18.9 us,
bf16w 19.5 us the same session). The mid-size calls are below 120 GB/s because of that fixed cost and the few rounds
of a small M (README "Design bf16w", "What limits it"); the per-byte rate (time minus ~14 us) is ~110 GB/s.

## Design mxw: MX33 W, MX33 x (2026-12-07, std issue 007, request minicpm_4_7_mx `mvm_mx_decode`)

Programs `mvm_mxw`, `mvm_mxw_glu` (preset package `mvm_mxw`, namespace `mvm_mxw::`, header `host/mvm_mxw_seq.hpp`).
The floorplan, sequence, norm mode, Segment list, act codes and fp32 act / GLU code of design q8w; W and the x of the
MMAC differ. Knob `W_MX` in `PROGRAMS` (only the mxw params headers have it); the kernel is `kernel/mvm_core.hpp`
with `MVM_W_MX` (`kernel/mvm_mxw.cc`, `mvm_mxw_glu.cc`), C only (no asm). The two x quantize helpers are
`noinline`: inlined, Peano ran out of registers on `mvm_mxw_glu` at D 2048. The bf16, bf16w and q8w packages are
byte-identical to the build before (default config and D 1024 X_K 3584).

- W (io format `mx33`): `[M / 64 panels][K / 256 chunks][kp 2][n 64][132 B]`, a tile = 64 rows x 256 k = 16896 B; a
  132 B unit = the 4 MX33 blocks of 128 k of one row. M K 33 / 32 B. GLU panel = 32 gate rows over 32 up rows.
  The bytes prefill `dqmm` design mxw reads (one device copy). Host packers `mvm_mxw::weight_bytes`, `pack_rows`,
  `pack_glu_rows` take plain MX33 rows; byte-equal to the model run's `mx33_pack.py`.
- x_mx: made once a launch on each core with the hardware conversion (`fifo_st_push_conv_v64mxint8_ebs32`, the
  `mxint8_ref quantize` rule) into the store layout (72 B per 64 values; the MMAC reads it back as an ebs8 A
  operand, attn_fused's QK pattern). Plain mode: of the bf16 x. Norm mode: of the fp32 r = h' gamma s with
  rms_add mxint8's arithmetic (its sum order, shuffle reduction and Newton invsqrt), so x_mx = rms_add_mxint8's y at
  L = 1; `[x | h']` keeps rms_add bf16's x (`add_norm`, `aie::invsqrt`).
- MMAC: a staging is 32 units (32 rows x 128 k; one fill before each staging pop). The MMAC sees unit j as matrix
  columns 2 j (k 0..63) and 2 j + 1 (k 64..127), so A = x k 0..63 gives row j in lane 2 j of acc E and A = x k
  64..127 in lane 2 j + 1 of acc O. 4 accumulators (E, O of row groups 0..31, 32..63) live over the K loop; a tile is
  4 stagings + 8 MMACs. Row sum = E[2 j] + O[2 j + 1] in fp32, once a panel. y is bit-exact to `mxint8_ref`'s MMAC
  step rule run as these two sums (test: every act-0 row of every shape).
- Core memory: x_mx on the stack (X_K / 64 x 72 B + 128; stack 8 KiB at X_K 3584, measured 4992 B); w0 / w1
  16896 B in banks 1 / 2. PM 6688 B (`mvm_mxw`), 6496 B (`_glu`). The staging loop is ~70 cycles a 32-unit staging
  (one `vldb.fill` + one `vldb.pop` a unit): ~300 cycles a 16896 B tile, ~55 B a cycle a core; DDR needs ~8. Not core
  bound.
- K a multiple of 256, at most X_K (X_K a multiple of 512); M a multiple of 256.

Test: `host/test_mvm_mxw.cpp` (`make test PKG=mvm_mxw`; test_ops `rms_add` and `rms_add_mxint8`: a CONFIG folder
needs `rms_add.toml` and `rms_add_mxint8.toml`), flags as test_mvm_q8w. W random, quantized by
`mxint8_ref::quantize` (row 0 of each panel an all-zero block, row 1 a block with one value 40x the rest), packed by
the header's packers and checked against the layout's offset formula. Checks: bit-exact rows vs the CPU MMAC model
(printed), rel L2 <= 2e-3 vs fp64 on the same x_mx and W, model level (bf16 x, unquantized W) cos >= 0.999 and rel L2
<= 3e-2; norm: `[x | h']` == rms_add (L = 1), x_mx taken from rms_add_mxint8's y.

Measured (HW 2026-12-07, NPU in **balanced** power mode, minicpm_4_7_mx config D 1024 X_K 3584, `--calls 20`, 3 runs
all PASS, y hashes equal; median of the 3 run medians; q8w: one run of its test in the same session):

| call | mxw us | GB/s of W | q8w us (same day) | bit-exact rows |
|---|---:|---:|---:|---:|
| plain 6144 + 2048 x 1024 (qkv + z, 8.65 MB) | 90.1 | 96.0 | 93.9 | 8192 / 8192 |
| plain 1024 x 2048 (out_proj / o_proj, 2.16 MB) | 36.1 | 59.9 | 38.2 | 1024 / 1024 |
| plain 1024 x 3584 (down_proj, 3.78 MB) | 49.6 | 76.3 | 51.8 | 1024 / 1024 |
| norm 5120 x 1024 (full-attn qkv, 5.41 MB) | 64.9 | 83.3 | 65.0 | 5120 / 5120 |
| glu 7168 x 1024, silu (gate \| up, 7.57 MB) | 83.6 | 90.6 | 85.3 | 3415 / 3584 (silu) |
| plain 248320 x 1024 (lm_head, 262.2 MB) | 2161.1 | 121.3 | 2225.9 | 248320 / 248320 |
| norm 248320 x 1024 (final norm + lm_head) | 2162.2 | 121.3 | 2225.1 | 248320 / 248320 |

Default config (D 2048, X_K 4096, one run, balanced mode): all PASS, bit-exact; qkv + z 8192 x 2048 161.0 us
(108 GB/s), lm_head 248320 x 2048 4325.5 us (121 GB/s), norm 5120 109.6, glu 7168 144.7.
256 x 256: 19.2 us (one run, 5 reruns). The mid-size calls have the fixed cost and few rounds of design q8w (README
"Design bf16w", "What limits it"). No tuning was needed: lm_head is at the 120 GB/s goal.

Hardware facts found here (design mxw, HW 2026-12-07; filed to ref as model run minicpm_4_7_mx issue 003):
- Packed MX33 rows go into the MMAC matrix as they are for a matrix-vector product: unit j = columns 2 j / 2 j + 1,
  so two accumulators (E with A = x k 0..63, O with A = x k 64..127) and one fp32 add a row at the end.
- `fifo_st_push_conv_v64mxint8_ebs32` into L1 quantizes bit for bit like `put_ms_v32mxint8_ebs32` (rms_add_mxint8).
- With A in that store (ebs8) form, the MMAC follows `common/mxint8_ref` `mx_matmul`'s step rule exactly.
