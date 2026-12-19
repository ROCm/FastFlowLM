<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Muse Glimmer 1.5 30B — Decode Layer Overlay

## 0. Muse Glimmer in short

**What it does.** `layer.xclbin` runs one decoder layer of Muse-Glimmer-1.5-30B
for one token, on the AMD NPU2 (`npu2` device, 8 columns x 4 core rows).
The engine calls it 52 times per token, once per layer, from a single xrt
runlist. Every call streams that layer's weights, its KV rows and the hidden
state `x` from DDR, and writes `x` and the new K/V row back. The array keeps no
state from one call to the next that the host has to manage.

**Build.** There is one model in this directory, and it is the default:

```bash
source ../../setup.sh          # FLM_Xclbin/setup.sh; set MLIR_AIE_DIR, PEANO_INSTALL_DIR first
make                           # same as: make MODEL_TYPE=MUSE_GLIMMER_30B
```

The output is `build/MUSE_GLIMMER_30B/xclbins/layer.xclbin` plus
`rtp_addresses.txt`. In CI the build unit `MuseGlimmer/dense_decoding`
(`FLM_Xclbin/build_units.json`) produces the artifact
`xclbins-MuseGlimmer_dense_decoding`. `FLM_Xclbin/kernel_assignment.json` puts
that artifact in the `layer.xclbin` slot of `muse-glimmer1.5:30b` (model folder
`Muse-Glimmer-1.5-30B-NPU2`).

**How it differs from the generic decoding-layer overlay it was copied from:**

| | here |
|---|---|
| dims | D 6656, FFN 19968, 32 q heads, DH 128. The checkpoint has 2 kv heads; the host duplicates them to 4 (dup head `j` = original head `j/2`), so the kernels see `NUM_KV_HEADS = 4`, 8 q heads per group, `ATTN_IMPL_1x8x1`, `q_heads_padding = 8`, no pad heads. |
| output gate | `o = (attn * sigmoid(g)) Wo`. Phase 1 also projects `g` (DG = 4096 rows). A new **gate tile** (`kernels/gate.cc`, `iron/gate.py`, CT row 3 col 5) multiplies the attention output by `sigmoid(g)` and feeds the o projection. |
| sandwich norms | `HAS_SANDWICH_NORM`: four norms per layer on the RMS tile: input, post-attention, pre-FFN, post-FFN. Input and pre-FFN use eps 1e-5 (`RMS_EPS`); post-attention and post-FFN use eps 1e-8 (`POST_NORM_EPS`). The norm weights are stored as `1 + w`. |
| q/k norm | per-head RMS norm (eps 1e-5) before RoPE, in `rope.cc`. |
| SWA / full | Layers with `l % 4 != 3` use a 2048-token sliding window and NEOX RoPE (theta 5e5). Layers with `l % 4 == 3` use full attention with no position encoding (NoPE). The kernel has no window logic and no NoPE branch. The host handles both: it creates two apps on `layer.xclbin` (`layer_swa`, `layer_full`) whose sequences stream at most the last 2048 KV rows or all of them, and it gives NoPE layers `cos = 1, sin = 0`. |
| quantization | Q4_K throughout (QAT checkpoint, `FLM_Q4NX_Converter` config `configs/muse_glimmer.json`), `PARALLEL_ROWS = 32`, `QMM_LIMB_PRECISION 1` (§5.3). |
| rounding | `aie::set_rounding(conv_even)` at the top of `proj_main.cc`, `rms_residual.cc` and `rope.cc`. `attn_qk.cc` and `attn_kv.cc` keep the core default: setting it there hung the attention tiles on the NPU. The rounding mode, together with `QMM_LIMB_PRECISION 1`, brings decode logits close to an fp32 reference (8K context, top-1 25 of 25). |
| LM head | Not in this overlay. There is no LM-head mode, `IS_ATTN` is unread, and nothing acquires RTP lock 6 (§7). The LM head is a separate overlay, `FLM_Xclbin/MuseGlimmer/lm_head_npu_bin` → slot `lm_head.xclbin`. |
| biases / sinks | none. |

**Where the host side lives.** The production host is
`FLM_DLL/detail/muse_glimmer_npu/`:

- `muse_glimmer_npu.cpp` registers `layer.xclbin` and creates the apps
  `layer_swa` and `layer_full` plus one `layer_runlist`. Before each token it
  calls `gen_layer_seq(layer_swa.seq(), L+1, sliding_window)` and
  `gen_layer_seq(layer_full.seq(), L+1, MAX_L)`, adds one run per layer through
  `_layer_app(l)`, and writes the RoPE cos/sin into each RoPE layer's buffer.
  After that it runs `execute()`. The LM head runs in its own hardware context
  from `lm_head.xclbin`; setting `MUSE_LMHEAD_HOST`, or a missing xclbin, moves it to
  the CPU. Prefill uses `prefill_overlay.xclbin` and `mm_acc16.xclbin`, not
  this overlay.
- `muse_glimmer_npu_sequence.{hpp,cpp}` holds the DMA sequence (`gen_layer_seq`,
  `gen_lm_head_seq`) and the hard-coded RTP addresses (§7).
- `muse_glimmer_model_def.{hpp,cpp}` holds the config, the KV-head duplication,
  the projection blob layout and the RoPE/q-norm/k-norm buffer (`load_layer`),
  and the KV cache layout.

`host/` in this directory is a single-layer test (`run.exe`, §10). It is not
the engine.

---

## 1. Directory layout

```
MuseGlimmer/dense_decoding/
├── Makefile              # MODEL_TYPE ?= MUSE_GLIMMER_30B, ENABLE_CHESSCC ?= 0, FLM_VECTOR_BITS ?= 256
├── makefiles/
│   ├── common.mk         # tool paths + compiler flag sets
│   ├── kernel.mk         # kernels/*.cc -> build/$(MODEL_TYPE)/kernels/*.o
│   ├── bitstream.mk      # iron/layer_aie.py -> mlir -> xclbin (+ rtp_addresses.txt, alignment and stack checks)
│   ├── check_peano_stack.sh  # fails a Peano build whose stack frames can overrun a core's stack
│   └── host.mk           # test host run.exe
├── kernels/              # AIE core code (C++ / aie_api)
│   ├── model_spec.h      # kernel-side constants derived from models/*.h
│   ├── aie_array_layout.h# repeats, packet ids, packet header offsets
│   ├── aie_kernel_utils.h# lock helpers, AIE_LOCK_LOOP_CTR, compiler pragmas, vector utils
│   ├── qmm_core.h        # picks the MVM kernel for QUANT_TYPE
│   ├── q4_core.h  q8_core.h  bf16_limb_math.hpp
│   ├── typedef.hpp  lut_based_ops.h  flm_rsqrt.h
│   ├── proj_main.cc      # quantized MVM engine (16 cores)
│   ├── rms_residual.cc   # four sandwich norms + two residual adds
│   ├── rope.cc           # q/k norm + NEOX RoPE, K/V out to DDR
│   ├── gate.cc           # attn * sigmoid(g)
│   ├── glu.cc            # SwiGLU
│   ├── attn_qk.cc        # Q·Kᵀ + online-softmax max/correction
│   └── attn_kv.cc        # P·V + running denominator + normalize
├── models/
│   ├── all_models.h      # format / ATTN_IMPL ids, MUSE_GLIMMER_30B = 0, includes the header below
│   └── muse-glimmer-30b.h# the model's kernel-side constants
├── iron/                 # array construction (tiles, buffers, locks, DMA, routes)
│   ├── layer_aie.py      # top level: floorplan + all routing
│   ├── model_config.py   # ModelConfig base + registry + checks
│   ├── models/muse_glimmer.py  # muse_glimmer_30b_config
│   ├── constants.py      # ModelArch (MUSE_GLIMMER_30B only), packet ids, QuantType
│   ├── utils.py          # tile/port/context helpers
│   ├── proj_tile.py      # q4_proj_engine (16 CTs + 4 MTs + 4 shims)
│   ├── attn.py           # attn_column / qk_tile / kv_tile / attn_memtile
│   ├── gate.py  rms_residual.py  RoPE.py  glu.py  aux_memtile.py
│   └── test.py           # stale, see §9
├── host/                 # single-layer test run.exe (§10)
├── references/ref_gen.py # stale, see §9
├── visualize.py          # renders the routed switchbox graph (make route)
└── build/MUSE_GLIMMER_30B/{kernels,mlir,bitstream,xclbins}
```

The model is defined twice, once in `models/muse-glimmer-30b.h` for the
kernels and once in `iron/models/muse_glimmer.py` for the array. Both must
agree (§8).

---

## 2. Build

| Path | Contents |
|---|---|
| `build/MUSE_GLIMMER_30B/kernels/*.o` | per-core objects (`.o.lst` = chess listing, chess builds only) |
| `build/MUSE_GLIMMER_30B/mlir/` | generated by `python3 iron/layer_aie.py MUSE_GLIMMER_30B` |
| `build/MUSE_GLIMMER_30B/xclbins/layer.xclbin` | the overlay |
| `build/MUSE_GLIMMER_30B/xclbins/rtp_addresses.txt` | `RTP_<name> <byte address>` |

Targets: `make kernel`, `make link` (MLIR only), `make bitstream`, `make host`
(`run.exe`), `make route` (routing render with `visualize.py`), `make clean`
(host only), `make clean_all`. `make test` is stale: it passes `-m`, which
`run.exe` does not accept.

After linking, `bitstream.mk` does two checks:

- Every buffer must start on a 64-byte boundary. AIE2P truncates a misaligned
  512-bit access without faulting. The exempt name `gdl_rms_state` does not
  occur in this build.
- Under Peano, it runs `check_peano_stack.sh` on every core ELF.

### Build notes

- `MODEL_TYPE` reaches the kernels as `-DMODEL_TYPE=<name>` and IRON as
  `argv[1]`. The name must exist in both `models/all_models.h` and
  `iron/constants.py::ModelArch`. Only `MUSE_GLIMMER_30B` exists in either.
- `FLM_VECTOR_BITS` (default `256`) caps the width of the elementwise vector
  ops (load, store, `mul`, `mac`, `mac_square`) that the helpers in
  `kernels/aie_kernel_utils.h` emit, and the step of the RMS-norm, residual and
  RoPE loops. Every loop picks its lane count through `_fit_lanes<>`, so a width
  that does not divide the extent narrows instead of failing to compile.
  `aie::mmul` widths come from the `r/s/t` shape and are not covered.

### Peano

Peano is the default (`ENABLE_CHESSCC ?= 0`). `ENABLE_CHESSCC=1` builds the
kernels and runs `aiecc.py` with `xchesscc`; that needs Vitis AIE Essentials
(`AIETOOLS_ROOT` and `LM_LICENSE_FILE`, or `xchesscc` on PATH).

- Use the CI Peano (llvm-aie `22.0.0.2026090201`). The June 2026 Peano
  (llvm-aie `2026061101`) produced wrong attention outputs in this layer. Do not
  build with it.
- `kernel.mk` builds `attn_qk.o` at `-O1` under Peano. This keeps its stack
  frame within its stack, which cannot grow without moving the RTP buffers.
- `ATTN_KV_STACK` in `iron/layer_aie.py` is 4096 under Peano and 1024 under
  chess. Peano's `attn_kv` frames are larger.
- `AIE_LOCK_LOOP_CTR` (`aie_kernel_utils.h`) is `volatile int` under Peano.
  Without it Peano moves a per-iteration lock release past the loop back-edge
  and the array deadlocks. Any new loop whose body ends in a lock release must
  use it.
- `rope.cc` uses `aie::msc` instead of `aie::mac` with `aie::neg(sin)` under
  Peano. The negate version stalls the RoPE core and decode hangs. The chess
  build keeps the negate.
- If `check_peano_stack.sh` fires, raise the stack size in
  `iron/layer_aie.py`. Then check `rtp_addresses.txt` again, because a larger
  stack can move the RTP buffers that the engine hard-codes (§7).

---

## 3. Floorplan

Rows: 0 = shim (`IT`), 1 = memtile (`MT`), 2–5 = compute (`CT`).
In `iron/`, `CT[r][c]` uses `r ∈ 0..3` → physical row `r+2`.

```
col:      0        1        2         3         4         5        6        7
       ┌────────┬────────┬─────────┬─────────┬─────────┬────────┬────────┬────────┐
row 5  │ proj   │ proj   │  (free) │ attn_kv │ attn_kv │ (free) │ proj   │ proj   │
row 4  │ proj   │ proj   │  (free) │ attn_qk │ attn_qk │ (free) │ proj   │ proj   │
row 3  │ proj   │ proj   │  RoPE   │ attn_kv │ attn_kv │  gate  │ proj   │ proj   │
row 2  │ proj   │ proj   │  RMS    │ attn_qk │ attn_qk │  GLU   │ proj   │ proj   │
       ├────────┼────────┼─────────┼─────────┼─────────┼────────┼────────┼────────┤
row 1  │assemble│ MAIN   │  (free) │ attn KV │ attn KV │  aux   │assemble│ weight │
  (MT) │  col   │ mt     │         │  mem    │  mem    │  mt    │  col   │  only  │
       ├────────┼────────┼─────────┼─────────┼─────────┼────────┼────────┼────────┤
row 0  │ W str  │ W str  │ x in /  │ KV col 0│ KV col 1│ (free) │ W str  │ W str  │
  (IT) │        │        │ x out   │ K write │ V write │        │        │        │
       └────────┴────────┴─────────┴─────────┴─────────┴────────┴────────┴────────┘
```

`attn_qk` sits at rows 2 and 4 and `attn_kv` at rows 3 and 5
(`attn_qk_tile=[CT[0], CT[2]]`, `attn_kv_tile=[CT[1], CT[3]]`). Each (qk, kv)
pair is one attention CU, so there are 4 CUs, 2 per column, in columns 3 and 4.
Each CU handles one (duplicated) KV head and its 8 Q heads.

Stack sizes: proj 10 KB, RMS and RoPE 4 KB, GLU and gate 1 KB, `attn_qk` 1 KB,
`attn_kv` 1 KB (chess) or 4 KB (Peano).

Free: col 2 rows 4–5, col 5 rows 4–5, MT[2], IT[5].

### Shim (DDR) interface

| Shim | MM2S 0 | MM2S 1 | S2MM 0 | S2MM 1 |
|---|---|---|---|---|
| IT0/IT1/IT6/IT7 | weight stream A | weight stream B | — | — |
| IT2 | `x` (pkt 0 → RMS) and the RoPE buffer (pkt 1 → RoPE) | RMS weights, 4 × D | — | layer output `x` |
| IT3 | K cache, column 0 | V cache, column 0 | new **K** row from RoPE (two BDs, one per column) | — |
| IT4 | K cache, column 1 | V cache, column 1 | new **V** row from RoPE (two BDs, one per column) | — |

---

## 4. Dataflow of one layer

`layer_aie.py` wires this; `proj_main.cc` and `rms_residual.cc` drive the phases.

```
 IT2 ──x──▶ RMS (input norm) ──(pkt rms_to_proj)──▶ proj engine ─┐
 IT2 ──4×D norm w──▶ RMS                                         │
 IT2 ──cos|sin|q_norm|k_norm──▶ RoPE                             │
                                                                 ├─ phase 1a K,V,Q ─(pkt to_rope)──▶ RoPE
                                                                 │     RoPE ─Q──▶ aux MT ─4 slices─▶ attn CU 0..3
                                                                 │     RoPE ─K──▶ IT3 (DDR kv cache)
                                                                 │     RoPE ─V──▶ IT4 (DDR kv cache)
                                                                 ├─ phase 1b g ─(pkt to_gate)──▶ gate
                                                                 │
                                       IT3/IT4 ─K,V─▶ attn MT ─▶ attn CU 0..3 ─O──▶ aux MT ─O──▶ gate
                                                                 │
                                       gate ─attn·σ(g)─(pkt to_out_proj)─▶ proj engine
                                                                 ├─ phase 2 o ─(pkt to_rms_norm)─▶ RMS
                                                                 │     (post-attn norm, + x, pre-FFN norm)
                                       RMS ──────────────────────┤
                                                                 ├─ phase 3 up/gate ─(pkt to_glu)──▶ GLU ─h─▶ aux MT
                                       aux MT ─h─(pkt to_down_proj)─▶ proj engine
                                                                 └─ phase 4 down ─(pkt to_rms_norm)─▶ RMS
                                                                       (post-FFN norm, + x) ─(pkt rms_to_st)─▶ IT2
```

### RMS tile sequence (`rms_residual.cc`)

The RMS tile has a single `x` buffer, because D = 6656 leaves no room for
ping/pong. It keeps a copy of the residual stream (`x_buf`). The four norm
weights arrive on `W_in` in the order `[input | post_attn | pre_ffn | post_ffn]`,
one D each:

1. `xn = rms(x, 1e-5) * w_in` → proj, sent `PHASE1_REPEATS` times.
2. o arrives: `x += rms(o, 1e-8) * w_post_attn`, then
   `xn = rms(x, 1e-5) * w_pre_ffn` → proj, sent `UP_GATE_REPEATS` times.
3. down arrives: `x += rms(h, 1e-8) * w_post_ffn` → IT2.

A lock counts at most 63 (`MAX_LOCK_VALUE`), so the 78 sends of step 2 go out
in batches of at most 32.

### The projection phases (`proj_main.cc`)

One call is one decoder layer. 512 output rows per round (§5).

| Phase | GEMV | rounds | destination packet id |
|---|---|---|---|
| 1a | `xn(D) → K‖V‖Q (512 + 512 + 4096)` | 10 | `pkt_id_to_rope` (1) |
| 1b | `xn(D) → g (DG = 4096)` | 8 | `pkt_id_to_gate` (12) |
| 2 | `attn·σ(g) (DQ) → D` | 13 | `pkt_id_to_rms_norm` (4) |
| 3 | `xn(D) → up‖gate (2·I = 39936)` | 78 | `pkt_id_to_glu` (8) |
| 4 | `h(I) → D` | 13 | `pkt_id_to_rms_norm` (4) |

Phases 1a and 1b share one `x` and together make `PHASE1_REPEATS = 18`
rounds. K and V come first, so RoPE can release them to DDR before Q arrives,
and the KV write overlaps the Q projection. The gate tile sends its output to
the o projection `D/512 = 13` times; `aux_memtile` sends O to the gate once.
The host orders the up/gate rows `[up 256 | gate 256]` per round, so one round
is one `GLU_SLICE` (512).

### Packet IDs (`iron/constants.py` ↔ `kernels/aie_array_layout.h`)

These two files define the same numbers twice and must stay in sync.

| Stream | id |
|---|---|
| `proj → rope` | 1 |
| `proj → rms_norm` | 4 |
| `proj → glu` | 8 |
| `proj → gate` | 12 |
| `rms → proj` | 0 |
| `rms → shim` | 1 |
| `IT2 → rms` / `IT2 → rope` | 0 / 1 |
| `rope K → IT3` / `rope V → IT4` | 14 / 15 |
| `aux → down_proj` / `gate → out_proj` | 0 / 2 |

The projection engine's output is packet-switched from the compute tile to its
consumer. The kernel writes the packet header itself, as a `uint32` at bf16
offset `PKT_ID_OFFSET = 30`, and the payload starts at
`PKT_PAYLOAD_OFFSET = 32`. The offset is 32 so the payload is 64-byte aligned.
The DMA sends header + payload as one run, and the memtiles forward the header
with `keep_pkt_header=True` on the first contributor of each assembly stage.
This lets one output stream reach RoPE, gate, RMS or GLU without changing
routes.

> In `layer_aie.py`, the order of `connect_port` calls matters. The router
> gives earlier (longer) connections priority, so reordering can make the
> design unroutable.

---

## 5. The projection engine (`iron/proj_tile.py`, `kernels/proj_main.cc`)

16 compute tiles (cols 0, 1, 6, 7 × rows 2–5) run a Q4_K GEMV.

- **Core pairing (`proj_combo`)**: two vertically adjacent CTs form one MVM
  unit. The lower tile (`send_x_out=True`) owns the output buffer and the
  output DMA. The upper tile writes its 32 rows into the lower tile's buffer
  through the `_down_lock_*` helpers. Each pair produces 64 contiguous rows.
- **Output round**: 16 cores × `m=32` rows = `M_PER_ROUND = 512` per round,
  assembled memtile-side as header + payload:
  `CT (2m) → assemble_col MT (8m) → main MT (16m) → consumer`.
- **`x` broadcast**: `main_mt` (MT[1]) receives `x` in 512-element chunks and
  broadcasts it to all 16 CTs. The CTs consume it as two 256-element
  ping/pong buffers.
- **Weight fan-out**: each of the 4 weight memtiles takes 2 shim streams and
  sends one stream to each of the 4 CTs in its column group. The host streams
  4736-byte blocks, two channels per shim, with two BD sets used alternately
  per round.
- Memtile roles: `MT[0]`/`MT[6]` = `proj_assemble_col`,
  `MT[1]` = `proj_assemble_weight_x` (main: y + weights + x broadcast),
  `MT[7]` = `proj_assemble_weight_only`.

### 5.1 Q4_K (`kernels/qmm_core.h`, `kernels/q4_core.h`)

`QUANT_TYPE __Q4_K__`: `q4k_block_t`, `w = S'·s'·q − M'·m'` with uint8 `s'`, `m'`
per 32-group and bf16 `S'`, `M'` per 256-super-block. That is 4.625 bpw and
4736 bytes per 32×256 block. The Q4_0, Q4_1 and Q8_0 kernels are still in the
tree but are not used by this model. `model_spec.h` pins the block sizes with
`static_assert`s, because a size that disagrees with the DMA misreads the
weights without any fault.

`proj_main.cc` does not branch on the format. Each kernel exposes the same calls:

```
qmm_accum_t c_accum;
_QMM_zero(c_accum, y_acc);                            // per output row block
_QMM_x_bf16<m, k>(c_accum, y_acc, x, w, b_reduce);    // per K-loop block
_QMM_finalize(y_acc, c_accum);                        // once the K loop ends
```

Q4_K keeps its scale path and min path in two registers for the whole K loop.
The two paths are combined once, in `_QMM_finalize`.

### 5.2 `PARALLEL_ROWS = 32`

`PARALLEL_ROWS` is the row stride `FLM_Q4NX_Converter` packed the checkpoint
with. Here it is 32: plain column major over the whole 32-row span, one
full-width pass (`ROW_PASSES = 1`). Q4_K requires it; `aie_array_layout.h`
asserts `PARALLEL_ROWS == Q4NX_ROW_BLOCK_SIZE`. Q4_K also requires
`Q4NX_COL_BLOCK_SIZE == 256`, so one block is one super-block.

### 5.3 `QMM_LIMB_PRECISION 1`

The kernels reduce first and scale after. A 32-value group is reduced against
the bf16 activations in a float32 accumulator, and only then multiplied by the
group scale. Every multiplier operand is exact in bf16, so the only rounding
left is the group sum on its way into the scale MAC.

| | group sum | min path (`Σx`) |
|---|---|---|
| `0` | rounded to bf16, ~2e-03 relative | high limb only, one MAC |
| `1` (this model) | `bf16_limb::mac_f32_bf16_low`, two bf16 limbs, ~17 bits | both limbs, two MACs |

`muse-glimmer-30b.h` sets `1`. The header comment says that at `0` the rounding
gives every projection a common error of about 0.5–1%, and 52 layers add it up
past 2K tokens. Level 1 makes the inner loop longer, so check
the schedule as well as the build when you edit these kernels. A helper the
compiler does not inline turns the group loop into one call per group. Compare
the bundle count between `.begin_of_loop`/`.end_of_loop` in `_QMM_x_bf16` in a
chess `proj_main.o.lst` against a known-good build.

---

## 6. Attention

### Shapes

With the duplicated heads there are 4 KV heads and 32 Q heads: one KV head and
8 Q heads per CU. `ATTN_IMPL_1x8x1` (8×8×8 `mmul`, `GQA_SEGMENT_SIZE = 8`) fits
this exactly, so `PADDED_DQ = DQ = 4096` and there are no pad heads.
`model_config.py` derives `PADDED_DQ` from `q_heads_padding`.

### Q layout

`aux_memtile` (MT[5]) receives Q from RoPE and splits it into 4 slices of
8 × 128, one per CU. Each slice is reordered on the fly to the `mmul` A-operand
layout:

```
dimensions = [(DH//8, 8), (heads_per_cu, DH), (8, 1)]   # -> (DH/8, heads, 8)
```

### K/V path and DDR layout

RoPE writes the new K row to `IT3.S2MM[0]` and the new V row to
`IT4.S2MM[0]`. Each write uses two BDs of 256 values, one per attention column.
The host then streams the cache back: each column's shim (IT3 for column 3,
IT4 for column 4) reads its K block on MM2S 0 and its V block on MM2S 1.
`attn_memtile` buffers 16 tokens × 2 heads × DH and splits them into the two
CU slices.

The cache of one layer is four blocks of `MAX_L × 256` bf16 (2 duplicated heads
× DH 128 per token), in the order `[K col 0][K col 1][V col 0][V col 1]`. The
block index is `2*kv + col` (`kv_block_offset` in `muse_glimmer_model_def.hpp`,
`kv_block` in `host/decoding_layer.cpp`). Every layer has a full-length cache,
including the sliding layers: they still write row `pos`, and the host picks the
window out of it. The engine allocates `KV_TAIL_ROWS = 512` zero rows after the
last block for prefill. Reads are whole 16-row chunks. Rows past `L` are
masked but must hold finite values, so zero the cache when you allocate it.

### Online softmax split across two cores

| | `attn_qk` (rows 2, 4) | `attn_kv` (rows 3, 5) |
|---|---|---|
| computes | `S = scale · Q·Kᵀ`, running max `m`, correction `c = exp(m_old − m_new)` | `l += Σ exp(S)` with rescale by `c`; `y += P·V`; final `y/l` |
| shared state | locks (`s_prod=4`, `s_cons=5`, `l_cons=7`) on the qk tile | buffers `s_shared_buffer_{0,1}` on the kv tile |

The kv core reaches the qk core's locks with `_down_lock_acquire/_release`.
The lock offsets in `aie_kernel_utils.h` are `+0` down, `+16` left, `+32` up,
`+48` own. The qk core writes into its up-neighbour's memory. Any change to the
qk/kv row assignment must change these offsets too.

Context is walked in 16-token chunks. `attn_qk` masks the tail chunk, so `L`
need not be a multiple of 16, but the DMAs always move whole 16-row tiles.
`ATTN_SCALE = DH^-0.5` exists only on the kernel side.

The output DMA in `kv_tile` reorders the result back to head-major, 8 heads ×
DH per CU. `aux_memtile` joins the 4 CU outputs into `DQ` and sends it to the
gate tile.

---

## 7. Run-time parameters (RTP)

Buffers created with `use_write_rtp=True` are named `RTP_*`. `bitstream.mk`
writes their addresses to `build/MUSE_GLIMMER_30B/xclbins/rtp_addresses.txt`.

| RTP buffer | on tile | used |
|---|---|---|
| `RTP_L_attn_qk_core_<r>_<c>` | 4 qk CTs (address 5120) | yes: `L_attn`, the number of KV rows streamed this call |
| `RTP_L_attn_kv_core_<r>_<c>` | 4 kv CTs (address 34816) | yes: same value |
| `RTP_RMS_IS_ATTN_BUFFER` | CT(2,2) | no: allocated so addresses do not move, never read |
| `RTP_PROJ_IS_ATTN_BUFFER_<r>_<c>` | 16 proj CTs | no: same |

All RTP buffers are `L_ty = int32[8]`. The attention cores read `L[0]`
directly. The RMS and proj kernels still define `rtp_available_lock = 6`, but
neither acquires it (the acquire in `proj_main.cc` is commented out). The host
must not release lock 6.

The window is applied this way. For a sliding layer, the sequence reads rows
`[L - min(L, 2048), L)` and writes `min(L, 2048)` as `L_attn`. For a full layer,
it reads `[0, L)`. The kernels see a plain context length either way.

The engine hard-codes 5120 and 34816 in `muse_glimmer_npu_sequence.hpp`.
`FLM_Xclbin/rtp_addresses.lock.txt` pins the same values for the
`xclbins-MuseGlimmer_dense_decoding` artifact, and CI fails if a build moves
them. If you change a stack size or add a buffer, compare the new
`rtp_addresses.txt` with both files.

---

## 8. Changing the model constants

Three definitions must agree. Only the `QUANT_TYPE` pair is checked by a
machine.

1. `models/muse-glimmer-30b.h`: the kernel constants.
2. `iron/models/muse_glimmer.py`: `muse_glimmer_30b_config`, which also sets
   `DG = DQ`.
3. The converter config that produced the `.q4nx` weights, and the engine
   (`muse_glimmer_model_def.*`), which packs the blob the DMA reads.

| kernel (`models/muse-glimmer-30b.h`) | IRON (`iron/models/muse_glimmer.py`) |
|---|---|
| `MODEL_DIM` 6656 | `hidden_size` |
| `NUM_ATTN_HEADS` 32 | `num_heads` |
| `NUM_KV_HEADS` 4 (duplicated) | `num_kv_heads` |
| `INTERMEDIATE_SIZE` 19968 | `intermediate_size` |
| `DH` 128 | `head_dim` |
| `GLU_SLICE` 512 | `glu_slice` |
| `DG` = 32 × 128 | `self.DG = self.DQ` |
| `HAS_QK_NORM` | `has_qk_norm=True` |
| `GQA_SEGMENT_SIZE` 8 (from `ATTN_IMPL_1x8x1`) | `q_heads_padding=8` |
| `Q4NX_*` 32 / 256 / 32 | `q4nx_*` |
| `QUANT_TYPE __Q4_K__` | `quant_type=QuantType.Q4_K`, checked automatically |

`ModelConfig.__init__` reads `QUANT_TYPE` back out of the header and refuses
to build if it disagrees. It also checks that `D`, `DQ` and
`intermediate_size` are multiples of 256. `VOCAB_SIZE` / `vocab_size` is still
declared on both sides, but nothing in this build uses it.

Kernel-only constants, with no IRON counterpart and no check: `ATTN_SCALE`,
`A_FUNC`, `RMS_EPS`, `POST_NORM_EPS`, `HAS_SANDWICH_NORM`, `HAS_ATTN_GATE`,
`QMM_LIMB_PRECISION`, `PARALLEL_ROWS`.

Constraints that nothing checks. If one fails, the overlay gives wrong output or
hangs:

- `D % 512 == 0`. This is `M_PER_ROUND`, and `D/512` sets the repeats of the
  o and down phases and of the gate.
- `(DQ + DK + DV + DG) % 512 == 0` (`PHASE1_REPEATS`), and `2·I % 512 == 0`
  (`UP_GATE_REPEATS`).
- `2·I % GLU_SLICE == 0`.
- `num_kv_heads == 4` after duplication: 4 CUs, `num_kv_heads / 2` per column.
- `head_dim % 16 == 0`, and `head_dim/2 % 16 == 0` for the RoPE half rotation.
- The engine's blob layout must match the phase order in §4: phase 1 rows
  `[K 512 | V 512 | Q 4096 | g 4096] × D` (9216 rows), then o `D × DQ`, then
  up/gate `2I × D` interleaved per round, then down `D × I`.

---

## 9. Landmines and stale files

- **Duplicated constants.** Packet IDs live in both `iron/constants.py` and
  `kernels/aie_array_layout.h`. Lock IDs live in both the IRON IP class
  (`aie.lock(..., lock_id=N)`) and the kernel `constexpr int *_lock = N`.
  Nothing cross-checks them, and a mismatch deadlocks the array.
- **Lock neighbour offsets depend on the floorplan.** `proj_main.cc` and
  `attn_kv.cc` reach their partner one row down with `_down_lock_*`. Moving an
  IP to another row breaks both.
- **Buffer names are off by one row.** `kv_tile` allocates
  `s_shared_buffer_*_{row+1}_{col}` on the row-`row` tile. Do not trust the
  name when you read `rtp_addresses.txt` or a listing.
- **`connect_port` order matters** for the router (§4).
- **Ping/pong parity carries across calls.** Every core loops forever
  (`for _ in range_(0xFFFFFFFF)`) with `static bool is_*_ping` state. A phase
  whose round count changed between calls would put the DMA BD chain and the
  kernel's ping/pong choice out of step. Both apps run the same layer shape,
  only `L_attn` differs, so this holds today.
- **RTP addresses are hard-coded in the engine** (§7).
- **The window and NoPE are host-side.** A host that forgets the window on a
  sliding layer still gets plausible output up to 2048 tokens. `run.exe
  --full_attn` is the negative control for this. A NoPE layer given real cos/sin
  gives wrong output without any error.
- **Lock values are 6 bits** (`MAX_LOCK_VALUE = 63`). Any phase that repeats
  more than 63 times must release in batches, as the up/gate phase does.
- **Stale leftovers from the generic copy:**
  - `references/ref_gen.py` knows only other model families. References for
    `run.exe` come from scripts that are not in this directory
    (`pack_layer.py`, `layer_ref.py`).
  - `iron/test.py` imports a config that does not exist here.
  - `make test` passes `-m`, which `run.exe` does not accept.
  - `kernels/model_spec.h` still defines `VOCAB_SIZE_PADDED` and a
    `SELF_SEQUENCED_LM_HEAD` assert, and `models/all_models.h` still has a
    comment about it. Neither kernel implements an LM head.

---

## 10. Debugging and the test host

`run.exe` (`make host`) runs a single layer against a reference:

```
run.exe --weights <pack_layer.py dir> --data <layer_ref.py dir> \
        [--start S] [--steps N] [--ctx 4096] [--per_step] \
        [--bench N --bench_ctx 128,4096] [--poison] [--full_attn] [--xclbin <path>]
```

- It takes KV rows `0..S-1` from the reference, decodes positions `S..S+N-1`,
  and compares `x_out` and the new K and V rows with the reference by cosine.
  The pass threshold is cos > 0.999.
- `--poison` fills cache rows outside the window with values that wreck the
  output if anything reads them. It checks the window.
- `--full_attn` turns the window off on a sliding layer. The output is expected
  to miss the reference past 2048 tokens.
- On a failure it holds the hardware context for 90 s and writes
  `~/.npu_suspect`, so `npu_guard.sh` refuses later runs until someone has
  checked the NPU.

Run arguments: 0 `x`, 1 proj weights (Q4_K blob), 2 RMS weights (4 × D),
3 RoPE buffer (`cos 64 | sin 64 | q_norm 128 | k_norm 128`, 384 bf16),
4 KV cache.

Other tools:

- `make route` writes `routes/route.json` and renders switchbox use with
  `visualize.py`. This is the fastest way to see why routing failed.
- `iron/*.py` write `// …` comment lines with every derived shape into the
  MLIR. `python3 iron/layer_aie.py MUSE_GLIMMER_30B | head -60` audits the
  shapes without a build.
- With `ENABLE_CHESSCC=1`, `build/MUSE_GLIMMER_30B/kernels/*.o.lst` is the
  schedule listing. Use it to check whether a loop pipelined.
- A hang (`ERT_CMD_STATE_TIMEOUT`) is almost always a lock mismatch: the
  acquire/release counts in the kernel differ from the IRON `init=` value, or a
  release that Peano moved out of its loop (§2, Peano).
