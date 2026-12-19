<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->

# Qwen3 speech decoding layer (a copy of `generic_decoding_layer`)

## 0. Why this copy exists

This folder is a copy of `generic_decoding_layer`. Only the Qwen3 speech models build it (`QWEN3_TTS_TALKER`, the
Qwen3-TTS talker; `QWEN3_TTS_CP`, the Qwen3-TTS code predictor; `QWEN3_ASR_1_7B_MIX`, the Qwen3-ASR decode layer). `generic_decoding_layer` is shared by many shipped
models and stays as it is (Confucius4-R2T2, the other model on the Qwen3-ASR engine, keeps its `QWEN3_ASR_1_7B_MIX`
build from there). The copy differs in one thing: **how fp32 results are rounded to bf16**.

- Every fp32 → bf16 store on an AIE core uses the core's rounding mode. After a reset that mode is floor (toward −∞),
  and `generic_decoding_layer` never sets it. So every stored value (projections, RMSNorm and residual adds, GLU,
  RoPE, attention) lands about half a bf16 step low. That is a bias, not noise: the residual stream is rounded again
  twice per layer, and the bias adds up over the layers.
- Here every kernel sets its mode when it starts (`KERNEL_SET_ROUNDING`, `kernels/typedef.hpp`): round to nearest
  even. Setting it at the start also keeps out a mode that another design left on the core.
- The lookup tables keep floor. The attention's exp (`getExpBf16`, called in `attn_qk.cc`) and the GLU's SiLU / GELU
  (`getActivationBf16`, `kernels/lut_based_ops.h`) compute their table index through the rounding mode, and the tables
  are built for floor. Those calls run under floor; their bf16 result is rounded in the kernel's own mode again.
- `KERNEL_RNE_MASK` (Makefile; default 63 = all) picks the mode per kernel, for A/B checks only: bit 0 `rms_residual`,
  1 `proj_main`, 2 `glu`, 3 `rope` (and `rope_hunyuan`, `rope_phi4`), 4 `attn_qk`, 5 `attn_kv`; a clear bit = floor.
- Everything else (layout, RTP addresses, host protocol) is the same as `generic_decoding_layer`, and the rest of this
  guide is its guide. A fix there should be copied here by hand.

---

# Generic Decoding Layer — Overlay Guide

A single AIE overlay (`layer.xclbin`) that executes **one full transformer decoder
layer** (and, in a second mode, the **LM head**) for batch-1 / one-token decoding on
AMD Ryzen AI **Strix Point (NPU2, `npu2` device, 8 cols × 4 core rows)**.

The same bitstream is re-invoked once per hidden layer; all weights are streamed in
from DDR every invocation, so the array holds no persistent per-layer state other
than the residual accumulator on the RMS tile.

This document describes the **kernel** (`kernels/`) and **IRON/MLIR** (`iron/`)
halves. The `host/` directory is a standalone test harness and may be out of date —
treat it as a reference for the DDR-side data layout only. The production host lives
in `FLM_DLL/`.

---

## 1. Repository layout

```
qwen3_speech_decoding/
├── Makefile              # top level; MODEL_TYPE selects the build
├── makefiles/
│   ├── common.mk         # tool paths + compiler flag sets
│   ├── kernel.mk         # kernels/*.cc -> build/$(MODEL_TYPE)/kernels/*.o
│   ├── bitstream.mk      # iron/*_aie.py -> mlir -> xclbin  (+ rtp_addresses.txt)
│   └── host.mk           # test host only
├── kernels/              # AIE core code (C++ / aie_api), compiled per model
│   ├── model_spec.h      # derives kernel-side constants from models/*.h
│   ├── aie_array_layout.h# array-level constants (repeats, packet ids)
│   ├── aie_kernel_utils.h# lock helpers, compiler pragmas, small vector utils
│   ├── qmm_core.h        # picks the MVM kernel for the model's QUANT_TYPE
│   ├── q4_core.h         # Q4_0 / Q4_1 / Q4_K MVM kernels (one API)
│   ├── q8_core.h         # Q8_0 MVM kernel (same API)
│   ├── bf16_limb_math.hpp# two/three-bf16-limb emulation of fp32 MACs
│   ├── typedef.hpp  lut_based_ops.h
│   ├── proj_main.cc      # quantized MVM engine (16 cores)
│   ├── rms_residual.cc   # RMSNorm + residual + LM-head driver
│   ├── rope.cc / rope_phi4.cc
│   ├── glu.cc            # SwiGLU / GeGLU
│   ├── attn_qk.cc        # Q·Kᵀ + online-softmax max/correction
│   └── attn_kv.cc        # P·V + running denominator + normalize
├── models/               # KERNEL-side model headers (C preprocessor)
│   └── all_models.h      # model id defines + includes every model header
├── iron/                 # array construction (tiles, buffers, locks, DMA, routes)
│   ├── layer_aie.py      # TOP LEVEL: floorplan + all inter-IP routing
│   ├── model_config.py   # IRON-side ModelConfig base + registry
│   ├── models/*.py       # IRON-side per-model configs
│   ├── constants.py      # ModelArch enum + packet id enums
│   ├── utils.py          # tile/port/context helpers, AIE_CT_IP / AIE_MT_IP bases
│   ├── proj_tile.py      # q4_proj_engine (16 CTs + 4 MTs + 4 shims)
│   ├── attn.py           # attn_column / attn_cu / qk_tile / kv_tile / attn_memtile
│   ├── rms_residual.py  RoPE.py  glu.py  aux_memtile.py
├── references/ref_gen.py # golden-reference generator (HF/GGUF -> safetensors)
├── visualize.py          # ASCII render of the routed switchbox graph
└── build/$(MODEL_TYPE)/{kernels,mlir,bitstream,xclbins}
```

**A model is defined twice, independently**: once in `models/<model>.h` for the
kernels and once in `iron/models/<model>.py` for the array. Both must agree. See
§8.

---

## 2. Build

```bash
source ../setup.sh                     # FLM_Xclbin/setup.sh; set MLIR_AIE_DIR, PEANO_INSTALL_DIR first
make MODEL_TYPE=QWEN3_0_6B -j8         # kernels + mlir + xclbin
```

Artifacts:

| Path | Contents |
|---|---|
| `build/$(MODEL_TYPE)/kernels/*.o` | per-core objects (`.o.lst` = chess listing) |
| `build/$(MODEL_TYPE)/mlir/layer.mlir` | generated by `python3 iron/layer_aie.py $(MODEL_TYPE)` |
| `build/$(MODEL_TYPE)/xclbins/layer.xclbin` | the overlay |
| `build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt` | `RTP_<name> <byte address>` — the host needs this to poke run-time params |

Useful targets: `make kernel`, `make link` (MLIR only), `make bitstream`,
`make route` (renders the routing with `visualize.py`), `make clean_all`.

### Build notes / gotchas

- Peano is the default. A Chess build (`ENABLE_CHESSCC=1`) needs Vitis AIE Essentials:
  set `AIETOOLS_ROOT` (and `LM_LICENSE_FILE`), or put `xchesscc` on PATH.
- `ENABLE_CHESSCC=1` uses `xchesscc` for both kernels and `aiecc.py`.
  `ENABLE_CHESSCC=0` (the default) uses Peano/llvm-aie, which needs two
  workarounds already encoded in the tree:
  - `kernel.mk` forces `-O1` on `attn_qk.o` / `attn_kv.o` (at `-O2` Peano
    miscompiles the context-length `do/while`, deadlocking from ctx ≥ 128).
  - `AIE_LOCK_LOOP_CTR` (`aie_kernel_utils.h`) is `volatile int` under Peano so
    the per-iteration lock release is not sunk past the loop back-edge.
  Any new loop whose body ends in a lock release must use `AIE_LOCK_LOOP_CTR`.
- `MODEL_TYPE` is passed to kernels as `-DMODEL_TYPE=<name>` and to IRON as
  `argv[1]`; the string must exist in **both** `models/all_models.h` and
  `iron/constants.py::ModelArch`.
- `FLM_VECTOR_BITS` (default `256`) caps the width of the *elementwise* vector
  ops — load, store, `mul`, `mac`, `mac_square` — that the helpers in
  `kernels/aie_kernel_utils.h` emit, and the width the RMS-norm / residual /
  RoPE loops step in. It reaches the kernels as `-DFLM_VECTOR_BITS=<n>` and
  drives `AIE_BF16_LANES` / `AIE_BYTE_LANES` / `AIE_F32_LANES`; every loop picks
  its own lane count through `_fit_lanes<>`, so a width that does not divide the
  extent narrows instead of failing to compile.

  `512` restores the full-register forms this tree used to emit. It is not the
  default because the 512-bit ops are avoided here, and under Peano it does not
  currently build at all: `aie::neg` on a 32-lane bf16 vector hits an
  unlegalized `G_FNEG <32 x s16>` in the llvm-aie backend, crashing the compiler
  on `rope.cc` / `rope_hunyuan.cc`. `aie::mmul` operand widths are set by the
  matmul `r/s/t` shape and are deliberately *not* covered by this flag.

---

## 3. Floorplan

Rows: 0 = shim (`IT`), 1 = memtile (`MT`), 2–5 = compute (`CT`).
In `iron/`, `CT[r][c]` uses `r ∈ 0..3` → physical row `r+2`.

```
col:      0        1        2         3         4         5        6        7
       ┌────────┬────────┬─────────┬─────────┬─────────┬────────┬────────┬────────┐
row 5  │ proj   │ proj   │  (free) │ attn_kv │ attn_kv │ (free) │ proj   │ proj   │
row 4  │ proj   │ proj   │  (free) │ attn_qk │ attn_qk │ (free) │ proj   │ proj   │
row 3  │ proj   │ proj   │  RoPE   │ attn_kv │ attn_kv │ (free) │ proj   │ proj   │
row 2  │ proj   │ proj   │  RMS    │ attn_qk │ attn_qk │  GLU   │ proj   │ proj   │
       ├────────┼────────┼─────────┼─────────┼─────────┼────────┼────────┼────────┤
row 1  │assemble│ MAIN   │  (free) │ attn KV │ attn KV │  aux   │assemble│ weight │
  (MT) │  col   │ mt     │         │  mem    │  mem    │  mt    │  col   │  only  │
       ├────────┼────────┼─────────┼─────────┼─────────┼────────┼────────┼────────┤
row 0  │ W str  │ W str  │ x in /  │ K cache │ V cache │ (free) │ W str  │ W str  │
  (IT) │        │        │ x out   │ logits  │         │        │        │        │
       └────────┴────────┴─────────┴─────────┴─────────┴────────┴────────┴────────┘
```

Note the attention rows: `attn_qk` sits at rows 2 and 4, `attn_kv` at rows 3 and 5
(`attn_column` is constructed with `attn_qk_tile=[CT[0], CT[2]]`,
`attn_kv_tile=[CT[1], CT[3]]`). Each (qk, kv) pair is one **attention CU**; there
are 4 CUs, 2 per column, in columns 3 and 4.

Free tiles (col 2 rows 4–5, col 5 rows 3–5, MT[2], IT[5]) are available for new
features.

### Shim (DDR) interface

| Shim | MM2S 0 | MM2S 1 | S2MM 0 | S2MM 1 |
|---|---|---|---|---|
| IT0/IT1/IT6/IT7 | weight stream A | weight stream B | — | — |
| IT2 | hidden state `x` **and** RoPE/QK-norm weights (packet-switched) | RMS weights | — | layer output `x` |
| IT3 | K cache replay | V cache replay | **K** written back from RoPE | logits (LM-head mode) |
| IT4 | K cache replay | V cache replay | **V** written back from RoPE | — |

---

## 4. Dataflow of one layer

`layer_aie.py` wires this; `proj_main.cc` and `rms_residual.cc` drive the phases.

```
 IT2 ──x──▶ RMS ──(pkt rms_to_proj)──▶ proj engine ─┐
 IT2 ──w──▶ RMS                                     │
                                                    ├─ phase 1 QKV  ─(pkt to_rope)──▶ RoPE
 IT2 ──rope/qk-norm w──▶ RoPE                       │
                                                    │      RoPE ─Q──▶ aux MT ─4×─▶ attn CU 0..3
                                                    │      RoPE ─K──▶ IT3 (DDR kv cache)
                                                    │      RoPE ─V──▶ IT4 (DDR kv cache)
                                                    │
                                     IT3/IT4 ─K,V─▶ attn MT ─▶ attn CU 0..3 ─O──▶ aux MT
                                                    │
                                     aux MT ─O──(pkt to_out_proj)─▶ proj engine
                                                    ├─ phase 2 O    ─(pkt to_rms_norm)─▶ RMS  (residual add + 2nd norm)
                                                    │
                                        RMS ────────┤
                                                    ├─ phase 3 up/gate ─(pkt to_glu)──▶ GLU ─▶ aux MT
                                                    │
                                     aux MT ─h──(pkt to_down_proj)─▶ proj engine
                                                    └─ phase 4 down ─(pkt to_rms_norm)─▶ RMS ─(pkt rms_to_st)─▶ IT2
```

### The four projection phases (`proj_main.cc`)

`IS_ATTN[0] == 1` (decoder-layer mode):

| Phase | GEMV | rows / 512 | destination packet id |
|---|---|---|---|
| 1 | `x(D) → QKV(DQ+DK+DV)` | `QKV_REPEATS` | `pkt_id_to_rope` (1) |
| 2 | `attn_out(DQ) → D` | `MODEL_DIM/512` | `pkt_id_to_rms_norm` (4) |
| 3 | `x(D) → up‖gate(2·I)` | `UP_GATE_REPEATS` | `pkt_id_to_glu` (8) |
| 4 | `h(I) → D` | `MODEL_DIM/512` | `pkt_id_to_rms_norm` (4) |

`IS_ATTN[0] == 0` (LM-head mode): a single `x(D) → VOCAB_SIZE_PADDED` GEMV, and
`rms_residual` switches to the `y_out_0/y_out_1` path that streams logits out via
`IT3.S2MM[1]`.

### Packet IDs (`iron/constants.py` ↔ `kernels/aie_array_layout.h`)

These two files define the **same numbers twice** and must stay in sync.

| Stream | id |
|---|---|
| `proj → rope` | 1 |
| `proj → rms_norm` | 4 |
| `proj → glu` | 8 |
| `rms → proj` | 0 |
| `rms → shim` | 1 |
| `IT2 → rms` / `IT2 → rope` | 0 / 1 |
| `rope K → IT3` / `rope V → IT4` | 14 / 15 |
| `aux → down_proj` / `aux → out_proj` | 0 / 2 |

Routing is a mix of circuit-switched `aie.flow` and packet-switched
`aie.packetflow`. The projection engine's output is packet-switched all the way
from the compute tile to the final consumer: the **packet header is written by the
kernel** into `y_buffer[14..15]` (a `uint32` alias) each round, and the memtiles
forward it with `keep_pkt_header=True` on the first contributor of each assembly
stage. This is how one physical output stream fans to RoPE / RMS / GLU without
reconfiguring routes.

> In `layer_aie.py`, **the order of `connect_port` calls matters** — the router
> gives earlier (longer) connections priority. Reordering can turn a routable
> design into an unroutable one.

---

## 5. The projection engine (`iron/proj_tile.py`, `kernels/proj_main.cc`)

16 compute tiles (cols 0, 1, 6, 7 × rows 2–5) run a Q4-NX quantized GEMV.

- **Weight format**: a `32×256` block of one of four formats (three 4-bit, one
  8-bit), selected at compile time by the model's own `QUANT_TYPE` — see §5.1.
  The same tiles and the same format serve the LM head.
- **Core pairing (`proj_combo`)**: two vertically adjacent CTs form one MVM unit.
  The lower tile (`send_x_out=True`) owns the output buffer and the output DMA;
  the upper tile writes its 32 rows into the lower tile's buffer at offset `16+m`
  through the `_down_lock_*` helpers. Result: 64 contiguous output rows per pair.
- **Output round**: 16 cores × `m=32` rows = **`M_PER_ROUND = 512`** elements per
  round, assembled memtile-side as `2` header + `512` payload:
  `CT (2m+2) → assemble_col MT (8m+2) → main MT (16m+2) → consumer`.
- **`x` broadcast**: `main_mt` (MT[1]) receives `x` in 512-element chunks on
  `S2MM[3]` and broadcasts on `MM2S[4]` to all 16 CTs, which consume it as two
  256-element (`x_slice_size`) ping/pong buffers.
- **Weight fan-out**: each of the 4 weight memtiles takes 2 shim streams of
  `2·W_BLOCK_SIZE` and issues 4 streams of `W_BLOCK_SIZE`, one per CT in its
  column group.
- Memtile roles: `MT[0]`/`MT[6]` = `proj_assemble_col` (y + weights),
  `MT[1]` = `proj_assemble_weight_x` (**main**: y + weights + x broadcast),
  `MT[7]` = `proj_assemble_weight_only`.

### 5.1 Quantized weight formats (`kernels/qmm_core.h`, `kernels/model_spec.h`)

Every model header picks a format with `QUANT_TYPE` and the packing stride it was
converted with, `PARALLEL_ROWS` (§5.2). All four formats are implemented and build
clean; `__Q4_1__` is what the layer has shipped from the start and is the fallback
if a header omits `QUANT_TYPE`.

| `QUANT_TYPE` | struct | dequant | per 32-group | per 256-super-block | bpw | block bytes | `PARALLEL_ROWS` |
|---|---|---|---|---|---|---|---|
| `__Q4_0__` | `q40_block_t` | `w = s·q`, `q` signed | bf16 `s` | — | 4.5 | 4608 | 16 or 32 |
| `__Q4_1__` | `q41_block_t` | `w = s·q + m`, `q` unsigned | bf16 `s`, bf16 `m` | — | 5 | 5120 | 16 or 32 |
| `__Q4_K__` | `q4k_block_t` | `w = S'·s'·q − M'·m'` | uint8 `s'`, uint8 `m'` | bf16 `S'`, bf16 `M'` | 4.625 | 4736 | 32 only |
| `__Q8_0__` | `q80_block_t` | `w = s·q`, `q` signed int8 | bf16 `s` | — | 8.5 | 8704 | 32 only |

`QUANT_BLOCK` is the selected struct, `QUANT_BLOCK_BYTES` its size, and
`QUANT_HAS_MIN` says whether there is a min path at all (`0` for Q4_0 and Q8_0 —
both are symmetric, so `proj_main.cc` skips the `Σx` reduction entirely).
`static_assert`s in `model_spec.h` pin all four sizes, because a mismatch against
the DMA descriptor is a silently misread weight rather than a fault.

`proj_main.cc` does not branch on the format: it includes `qmm_core.h`, which
selects `q4_core.h` (Q4_0 / Q4_1 / Q4_K) or `q8_core.h` (Q8_0). Every kernel
exposes the same four calls, and what carries the running row across the K loop is
the format's business:

```
qmm_accum_t c_accum;                                  // empty for Q4_0/Q4_1
_QMM_zero(c_accum, y_acc);                            // per output row block
_QMM_x_bf16<m, k>(c_accum, y_acc, x, w, b_reduce);    // per K-loop block
_QMM_finalize(y_acc, c_accum);                        // once the K loop ends
```

Q4_K keeps its scale path and min path in two registers for the whole K loop and
lets them meet once in `_QMM_finalize`; Q8_0 keeps its single row accumulator in a
register the same way; Q4_0/Q4_1 round-trip the float32 `y_acc` buffer, because at
stride 16 their two half-width row passes would otherwise both have to stay live
— that costs bandwidth but no bits, `y_acc` is float32 end to end.

### 5.2 `PARALLEL_ROWS` — the packing stride (`models/<model>.h`)

`PARALLEL_ROWS` is how many rows of a weight block one vector operand covers, and
it is exactly the row stride `FLM_Q4NX_Converter` packed the checkpoint with. It
is a **per-model** constant, declared in `models/<model>.h` next to `QUANT_TYPE`,
not derived from the format — a format does not by itself determine how a given
checkpoint was packed, and guessing wrong misreads every weight silently.

| value | packing | passes |
|---|---|---|
| `16` | parallel-strided re-order: a 32-row block is two 16-row planes (`_pack_q4nx`) | `ROW_PASSES = 2`, half width |
| `32` | plain column major over the whole 32-row span (`_pack_q4k`, `_pack_q8nx`) | `ROW_PASSES = 1`, full width |

`aie_array_layout.h` derives `ROW_PASSES` from it and asserts that Q4_K and Q8_0
get `PARALLEL_ROWS == Q4NX_ROW_BLOCK_SIZE`, since the converter only emits those
plain column major. `q4_core.h` derives `COLS_PER_LOAD`, `LOADS_PER_GROUP` and
`ACC_CHAINS` from it (`ACC_CHAINS = 2` only below full width, where one MAC chain
would serialise on its own accumulator), so the shared `_group_reduce()` covers
both strides; `q8_core.h` does the same for 64-int8 loads. Omitting
`PARALLEL_ROWS` from a new model header is a compile error, by design.

### 5.3 Precision: `QMM_LIMB_PRECISION` (`kernels/qmm_core.h`)

All four kernels **reduce first and scale after**: a whole 32-value group is
reduced against the bf16 activations in one float32 accumulator, and only then
meets the group scale. That makes every multiplier operand bf16-exact — `q` is a
4- or 8-bit integer, Q4_K's `s'`/`m'` are uint8 (bf16 holds every integer up to
256), and every bf16 scale is *stored* bf16 — so a rounding can only ever land on
an accumulator. There is exactly one such rounding left: the group sum on its way
into the scale MAC.

`QMM_LIMB_PRECISION` decides what happens there:

| | group sum | min path (`Σx`) | inner loop, QWEN3_0_6B Q4_1 |
|---|---|---|---|
| `0` (default) | rounded to bf16, 8 mantissa bits, ~2e-03 relative | high limb only, one MAC | **963 bundles/row pass** |
| `1` | `bf16_limb::mac_f32_bf16_low`, two bf16 limbs, ~17 bits | both limbs, two MACs | 1228 bundles/row pass (+28%) |

The default is `0` because the projections *are* the decode rate, and at `0` this
kernel schedules to the same 963 bundles and the same opcode mix as the
hand-written `q4_k.h` it replaced — verified by diffing the two `.o.lst` files. A
model header can `#define QMM_LIMB_PRECISION 1` before including anything if that
checkpoint needs the bits; `proj_main.cc` always hands the kernel `Σx` as two
interleaved bf16 limbs, so only the kernel side changes.

Why it is worth having at all: the bf16 cast costs ~2e-03 relative once per group,
correlated across the groups sharing a scale, and it does not average away over
the K loop — `|y|` ends up far smaller than the group sums that build it, so the
error is measured against the small number. `bf16_limb_math.hpp` also has
`mac_f32_bf16_safe` (3 MACs, fp32-exact) and the pre-split forms, with measured
accuracy and cost per form in its header comment.

**If you touch these kernels, check the schedule, not just the build.** The
inliner is the thing to watch: a helper the compiler leaves out of line turns the
group loop into a call per group and cost ~3x here before it was caught. Compare
`build/<MODEL>/kernels/proj_main.o.lst` against a known-good build — the bundle
count between `.begin_of_loop`/`.end_of_loop` in `_QMM_x_bf16` is the number that
matters, and an accumulator held by value or an `aie::add` on two accumulators
shows up in it as VMOVs.

---

## 6. Attention

### Shapes and the GQA padding scheme

Q heads are split across **4 CUs**. Because the `mmul` intrinsic works on fixed
`r×s×t` tiles, `Q_HEADS_PER_GROUP` (= `num_heads / num_kv_heads`) is padded up to
`GQA_SEGMENT_SIZE`; the pad rows are zero-filled by RoPE and dropped again when
`attn_kv` writes `O`.

`kernels/model_spec.h` selects one of three implementations from `ATTN_IMPL`:

| `ATTN_IMPL` | `mmul` r×s×t | `GQA_SEGMENT_SIZE` | typical use |
|---|---|---|---|
| `ATTN_IMPL_2x4x1` | 8×8×8, two blocks | 4 | 8 KV heads, 2–8 Q per group |
| `ATTN_IMPL_1x4x1` | 4×8×8, one block | 4 | 4 KV heads, ≤4 Q per group |
| `ATTN_IMPL_1x8x1` | 8×8×8, one block | 8 | 4 KV heads, 5–8 Q per group |

Derived (`model_spec.h`):
```
KV_HEADS_PER_CU        = NUM_KV_HEADS / 4
Q_HEADS_PER_GROUP_PADDED = ceil(Q_HEADS_PER_GROUP / GQA_SEGMENT_SIZE) * GQA_SEGMENT_SIZE
Q_HEADS_PADDED_PER_CU  = KV_HEADS_PER_CU * Q_HEADS_PER_GROUP_PADDED
```

### Q layout

`aux_memtile` (MT[5]) receives the padded Q vector (`PADDED_DQ`) from RoPE and
splits it into 4 slices of `q_offset = (NUM_Q_HEADS_PADDED/4) · DH`, each reordered
on the fly to the `mmul` A-operand layout:

```
dimensions = [(DH//8, 8), (heads_per_cu, DH), (8, 1)]   # -> (DH/8, heads, 8)
```

### K/V path

RoPE writes K to `IT3.S2MM[0]` and V to `IT4.S2MM[0]` (two BDs of `DV/2` each).
The host appends them to the DDR KV cache, then replays the whole cache back into
`IT3.MM2S[0,1]` and `IT4.MM2S[0,1]`. `attn_memtile` buffers `lk = 16` tokens ×
`(NUM_KV_HEADS/2)·DH` and splits it into two CU slices (`k_cu_offset`), reordering
K and V into their respective `mmul` operand layouts.

### Online softmax split across two cores

| | `attn_qk` (rows 2, 4) | `attn_kv` (rows 3, 5) |
|---|---|---|
| computes | `S = scale · Q·Kᵀ`, running max `m`, correction `c = exp(m_old − m_new)` | `l += Σ exp(S)` with rescale by `c`; `y += P·V`; final `y/l` |
| shared state | **locks** (`s_prod=4`, `s_cons=5`, `l_cons=7`) live on the **qk** tile | **buffers** `s_shared_buffer_{0,1}` live on the **kv** tile |

The kv core reaches the qk core's locks with `_down_lock_acquire/_release`
(lock-offset convention in `aie_kernel_utils.h`: `+0` = down, `+16` = left,
`+32` = up, `+48` = own). The qk core writes into its up-neighbour's memory.
**Anything that changes the qk/kv row assignment must change these offsets too.**

Context is walked in 16-token chunks (`lq = lk = 16`); the tail chunk is handled by
`aie::mask<16> mask = aie::le(idx, min(i,16))` in `attn_qk`, so `L` need not be a
multiple of 16 — but the DMAs always move a full 16-row tile.

The output DMA in `kv_tile` un-shuffles the accumulator back to head-major:
`dimensions = [(NQ_PER_CU, 8), (DH//8, NQ_PER_CU*8), (8, 1)]`, length
`NQ_PER_CU · DH` with `NQ_PER_CU = num_heads/4` (**unpadded** — the pad heads are
dropped here). `aux_memtile` concatenates the 4 CU outputs into `DQ` and forwards
it as the O-projection input.

---

## 7. Run-time parameters (RTP)

Buffers created with `ctx.buffer(..., use_write_rtp=True)` are named `RTP_*` and
their addresses are extracted into `build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt`
by `bitstream.mk`:

| RTP buffer | on tile | meaning |
|---|---|---|
| `RTP_RMS_IS_ATTN_BUFFER` | CT(2,2) | `1` = decoder layer, `0` = LM head |
| `RTP_PROJ_IS_ATTN_BUFFER_<r>_<c>` | 16 proj CTs | same flag |
| `RTP_L_attn_qk_core_<r>_<c>` | 4 qk CTs | context length `L` |
| `RTP_L_attn_kv_core_<r>_<c>` | 4 kv CTs | context length `L` |

All RTP buffers are `L_ty = int32[8]`. The RMS and proj cores gate on
`rtp_available_lock` (**lock id 6**) at the top of every invocation, so the host
must, per layer: write the RTP value, then release lock 6 by writing to
`0x1F000 + 16·6` on that tile. The attention cores read `L[0]` directly without a
gate. See `host/decoding_layer.cpp::_gen_sequence` for the exact sequence.

### 7.1 `SELF_SEQUENCED_LM_HEAD` — opting out of the IS_ATTN handshake

A model header may define `SELF_SEQUENCED_LM_HEAD` together with
`constexpr int NUM_HIDDEN_LAYERS`. With the switch on, `rms_residual.cc` and
`proj_main.cc` stop asking *which* phase this is and count instead: one call is
one whole token —

```c
for (AIE_LOCK_LOOP_CTR layer = 0; layer < NUM_HIDDEN_LAYERS; layer++)
    <decoder layer>;
<lm head>;
```

The loop counter must be `AIE_LOCK_LOOP_CTR` (`kernels/aie_kernel_utils.h`): the
body ends in a lock release, and Peano will otherwise sink that release past the
back-edge and deadlock the array.

The two schemes are mutually exclusive at run time. With the switch on the host
must **not** write `RTP_RMS_IS_ATTN_BUFFER` / `RTP_PROJ_IS_ATTN_BUFFER_<r>_<c>`
and must **not** release lock 6 — nothing acquires it any more, so releasing it
only saturates the semaphore. `RTP_L_attn_*` is a different buffer on different
tiles and is unaffected; the context length still comes over RTP as before.

`int* IS_ATTN` stays in both kernel signatures, and `iron/rms_residual.py` /
`iron/proj_tile.py` still allocate the buffer, so RTP addresses do not move
between a self-sequenced and a non-self-sequenced build. The parameter is simply
unread. A header that defines the switch without `NUM_HIDDEN_LAYERS` fails on a
`static_assert` in `kernels/model_spec.h`.

Opt-in, per model: every model that does not define it keeps the RTP protocol
above unchanged. Currently only `HUNYUAN_DENSE_1_8B` uses it.

---

## 8. Adding / supporting a new model

A model is defined **three** times: the kernel header, the IRON config, and
whatever `FLM_Q4NX_Converter` config produced the `.q4nx` weights. Only one pair
is machine-checked — `ModelConfig.__init__` reads `QUANT_TYPE` back out of
`models/<model>.h` and refuses to build if it disagrees with `quant_type` (§8.3).
Everything else you check by eye. The order that wastes the least time:

1. Convert the checkpoint first (`FLM_Q4NX_Converter`) — it tells you the format
   and the packing stride the other two have to agree with.
2. `models/<model>.h` + `models/all_models.h` (§8.1), then `make kernel
   MODEL_TYPE=<M>` — this is where a shape or format mistake still fails loudly.
3. `iron/constants.py` + `iron/models/<model>.py` (§8.2), then `make
   MODEL_TYPE=<M>` for the xclbin.
4. Check the numbers in §8.3 agree by eye, and the constraints in §8.5 hold.
5. Host side (`FLM_DLL/`): see the `QUANT_TYPE` landmine in §9 before using
   anything other than Q4_1.

**Nothing about the weights is inferred — you declare it.** The overlay cannot
look at a `.q4nx` file, so every property of how that checkpoint was quantized is
a constant *you* write into `models/<model>.h`, and it is model-specific even
when two models share an architecture:

| you must specify | where | what it is |
|---|---|---|
| `QUANT_TYPE` | `models/<model>.h` | the format of the projection **and LM head** weights (§5.1) |
| `PARALLEL_ROWS` | `models/<model>.h` | the row stride the converter packed with (§5.2) |
| `Q4NX_ROW_BLOCK_SIZE` / `Q4NX_COL_BLOCK_SIZE` / `Q4NX_GROUP_SIZE` | `models/<model>.h` | the block and group geometry it packed with |
| `quant_type` | `iron/models/<model>.py` | the same format again, this time sizing the weight DMA (cross-checked against the header) |

The LM head streams through the same 16 proj tiles and the same `QUANT_BLOCK` as
q/k/v/o/up/gate/down, so **one `QUANT_TYPE` covers both**. Checkpoints that
quantize the output head differently from the body (a common convert-time choice)
cannot be expressed today — convert the head in the same format, or the overlay
will read it as if it were.

Get any of these wrong and the build still succeeds: the DMA hands the cores the
right number of bytes with the wrong meaning, and you get plausible-looking
garbage logits rather than a fault. The one exception is a `QUANT_TYPE` /
`quant_type` disagreement, which now fails the build. §8.3 and §8.5 are the rest,
to check by eye.

### 8.1 Kernel side

1. `models/<model>.h` — guard with `#if MODEL_TYPE == <MODEL_ID>`, define
   `MODEL_DIM`, `NUM_ATTN_HEADS`, `NUM_KV_HEADS`, `INTERMEDIATE_SIZE`,
   `GLU_SLICE`, `DH`, `VOCAB_SIZE`, `ATTN_SCALE`, `ATTN_IMPL`, `A_FUNC`,
   `Q4NX_{ROW_BLOCK,COL_BLOCK,GROUP}_SIZE`, `QUANT_TYPE` (§5.1) and
   `PARALLEL_ROWS` (§5.2), plus optional `HAS_QK_NORM`.
   Copy the nearest existing header and edit — that is the whole recipe, but
   re-derive the quantization constants from *your* checkpoint rather than
   inheriting the neighbour's; they are per-model, not per-architecture.
   Use `__<NAME>_H__` include guards.
   `QUANT_TYPE` falls back to `__Q4_1__` if omitted; a missing `PARALLEL_ROWS`
   is a compile error on purpose, there is no safe value to guess.
2. `models/all_models.h` — add `#define <MODEL_ID> <n>` and the `#include`.

### 8.2 IRON side

3. `iron/constants.py` — add to `ModelArch` **and** `ModelArchNames`. The string
   must exactly match the kernel `#define` name (it is the `MODEL_TYPE` you pass
   to `make`).
4. `iron/models/<model>.py` — subclass `ModelConfig` with
   `model_arch=ModelArch.<NAME>`; export it from `iron/models/__init__.py`
   (the subclass hook self-registers it, but the import must execute). Pass
   `quant_type=QuantType.<FORMAT>` matching the header's `QUANT_TYPE` — that is
   what sizes every weight DMA (`W_BLOCK_SIZE`). Every existing config states it
   explicitly rather than leaning on the Q4_1 default; a value that disagrees
   with the header raises at config construction, so this cannot silently drift.

### 8.3 The two definitions must agree

| kernel (`models/*.h`) | IRON (`iron/models/*.py`) |
|---|---|
| `MODEL_DIM` | `hidden_size` |
| `NUM_ATTN_HEADS` | `num_heads` |
| `NUM_KV_HEADS` | `num_kv_heads` |
| `INTERMEDIATE_SIZE` | `intermediate_size` |
| `DH` | `head_dim` |
| `GLU_SLICE` | `glu_slice` |
| `VOCAB_SIZE` | `vocab_size` |
| `HAS_QK_NORM` defined | `has_qk_norm=True` |
| `GQA_SEGMENT_SIZE` (from `ATTN_IMPL`) | `q_heads_padding` |
| `Q4NX_*` | `q4nx_*` |
| `QUANT_TYPE` | `quant_type` (sets `W_BLOCK_SIZE`) — **verified automatically** |

`QUANT_TYPE` is the only row here that is checked for you: `ModelConfig` parses
the `#if MODEL_TYPE == <M>` block of every `models/*.h` and compares. A header
that omits `QUANT_TYPE` is compared against the `__Q4_1__` fallback, and a model
with no kernel header at all is skipped.

`PARALLEL_ROWS` is kernel-side only — the IRON side never sees the packing
stride, only the block *size*, which `quant_type` gives it.

`ATTN_SCALE` and `A_FUNC` exist **only** on the kernel side; there is no IRON
counterpart, so a wrong `ATTN_SCALE` will build cleanly and produce wrong numbers.

### 8.4 Non-default kernels

If a model needs a variant kernel, add the `.cc` to `kernels/` (it is compiled
unconditionally by the wildcard rule) and point the config at it via the
`*_link_with` fields — e.g. Phi-4 uses partial-rotary RoPE:

```python
rope_link_with = "rope_phi4.o"
```

`RoPE.py` derives the external-func name from `link_with[:-2]`, so the object
basename **is** the symbol name (`rope_phi4.o` → `extern "C" void rope_phi4(...)`)
with the same signature as `rope`. The other overridable slots are
`rms_residual_link_with`, `glu_link_with`, `attn_qk_link_with`,
`attn_kv_link_with`.

### 8.5 Constraints a new model must satisfy

Checked by `ModelConfig.__init__`:
- `hidden_size`, `DQ`, `intermediate_size` all multiples of `x_slice_size = 256`.
- `quant_type` matches the kernel header's `QUANT_TYPE` (§8.3).

Not checked — violating these produces a silently wrong or hanging overlay:
- `hidden_size % 512 == 0` — `M_PER_ROUND`; also `aux_memtile.repeats = D/512`
  must be an integer.
- `(DQ + DK + DV) % 512 == 0` — `QKV_REPEATS`.
- `2 * intermediate_size % 512 == 0` — `UP_GATE_REPEATS`.
- `2 * intermediate_size % GLU_SLICE == 0` — GLU consumes fixed `GLU_SLICE`
  chunks. (Nanbeige pads `10496 → 10496+256` for exactly this reason.)
- `num_kv_heads % 4 == 0` — 4 attention CUs, and `attn_memtile` splits
  `num_kv_heads / 2` per column.
- `head_dim % 16 == 0`, and `head_dim/2 % 16 == 0` for the RoPE half-rotation.
- `head_dim` a multiple of 8 for the `mmul` K-dimension walk (`DH/8` columns).
- Sliding-window attention is fine; anything that is not a "traditional" decoder
  layer (cross-attention, MoE, per-layer KV sharing, non-GQA) is not supported by
  this overlay.
- `QUANT_TYPE` / `PARALLEL_ROWS` (kernel) must match `quant_type` (IRON) **and**
  how `FLM_Q4NX_Converter` actually packed the `.q4nx` file. Nothing checks this
  triple; every mismatch is silently wrong weights, not a fault.
- The LM head must be quantized in the same format as the projections — there is
  one `QUANT_TYPE` for all weights (§8).
- Q4_K and Q8_0 additionally require `PARALLEL_ROWS == Q4NX_ROW_BLOCK_SIZE` (this
  one *is* asserted, in `aie_array_layout.h`), and Q4_K requires
  `Q4NX_COL_BLOCK_SIZE == 256` — one block is exactly one super-block.

### 8.6 Known model table

| Model series | Head dim | Q heads | KV heads | Q/group | `ATTN_IMPL` | QK norm | Notes |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B / 3.1-8B | 64 / 128 | 32 | 8 | 4 | 2x4x1 | no | no padding |
| Llama-3.2-3B | 128 | 24 | 8 | 3 | 2x4x1 | no | 1 pad head per group |
| Qwen3-0.6B / 1.7B | 128 | 16 | 8 | 2 | 2x4x1 | yes | 2 pad heads per group |
| Qwen3-4B / 8B | 128 | 32 | 8 | 4 | 2x4x1 | yes | no padding |
| Phi-4-mini | 128 | 24 | 8 | 3 | 2x4x1 | no | partial-rotary `rope_phi4.o` |
| Nanbeige-3B | 128 | 20 | 4 | 5 | 1x8x1 | no | `q_heads_padding=8` |
| Gemma3-4B | 256 | 8 | 4 | 2 | 1x4x1 | yes | **IRON config only — no `models/gemma3-4b.h`, cannot build yet** |
| Hy-MT2-1.8B (`hunyuan-dense`) | 128 | 16 | 4 | 4 | 1x4x1 | yes | Q4_0 / `PARALLEL_ROWS=32`; QK norm **after** RoPE → `rope_hunyuan.o`; `SELF_SEQUENCED_LM_HEAD`, `NUM_HIDDEN_LAYERS=32` (§7.1) |

---

## 9. Landmines

- **`PADDED_DQ` ignores `q_heads_padding`.** `ModelConfig.__init__` computes
  `PADDED_DQ` with a hard-coded `4`, while `RoPE.py` recomputes `DQ_PADDED` from
  `q_heads_padding`. They happen to agree for every model in the tree (Nanbeige:
  `ceil(5/4)·4 = ceil(5/8)·8 = 8`), but a model with e.g. 3 Q per group and
  `q_heads_padding=8` would get two different Q sizes and a silently corrupt
  layer. Fix `model_config.py` if you add such a model.
- **Duplicated constants.** Packet IDs live in both `iron/constants.py` and
  `kernels/aie_array_layout.h`. Lock IDs live in both the IRON IP class
  (`aie.lock(..., lock_id=N)`) and the kernel `constexpr int *_lock = N`. There is
  no cross-check; a mismatch deadlocks the array.
- **Lock neighbour offsets are hard-coded to the floorplan.** `proj_main.cc` uses
  `_down_lock_*` to reach its pair partner and `attn_kv.cc` uses `_down_lock_*` to
  reach the qk tile. Moving an IP to a different row breaks both.
- **Kernel buffer names encode positions that are off by one.** `kv_tile`
  allocates `s_shared_buffer_*_{row+1}_{col}` on the row-`row` tile. Cosmetic, but
  do not trust the name when reading `rtp_addresses.txt` or a listing.
- **`connect_port` ordering is load-bearing** for the router (see §4).
- **The infinite core loop keeps ping/pong parity across invocations.** Every core
  body is `for _ in range_(0xFFFFFFFF)` with `static bool is_*_ping` state, so
  buffer alternation is continuous across layers and across kernel launches. A
  phase whose slice count changes between launches will desynchronise the DMA BD
  chain from the kernel's ping/pong choice.
- **`QUANT_TYPE` is understood by the kernels and by IRON, but not further.**
  All four formats build clean, and `iron/model_config.py` now derives
  `W_BLOCK_SIZE` from `quant_type` (`iron/constants.py::QuantBytesPerWeight`), so
  the overlay's DMA lengths follow the format. What is still hardwired to Q4_1's
  5 bpw is the DDR side: `host/decoding_layer.cpp` has `* 5 / 8` baked into the
  weight offsets and `a_block_size`, and `FLM_Q4NX_Converter`'s `_pack_q4nx`
  returns an unpacked bf16 tensor when `m is None`, so it does not emit Q4_0
  blocks at all. A non-default `QUANT_TYPE` end to end means fixing those two
  first — and neither will fail loudly. `FLM_DLL/` is the production host; check
  its block-size arithmetic too.
- **`PARALLEL_ROWS` is a property of the checkpoint, not of the format.** It
  lives in `models/<model>.h` for that reason (§5.2). Q4_0/Q4_1 weights exist in
  both strides; only the converter run that produced the `.q4nx` file knows
  which, and reading it with the wrong one produces plausible-looking garbage.
- **The overlay has exactly one `QUANT_TYPE` for every weight it reads**, the
  seven per-layer projections *and* the LM head. A checkpoint whose head is
  quantized differently from its body does not fault — the block *count* is
  unchanged, only the block *size*, so LM-head mode reads misaligned bytes and
  returns garbage logits while decoder-layer mode looks fine. Check the head's
  packed block size in the `.q4nx` header, not just `default_tensor_type` in the
  converter config. (Hy-MT2-1.8B shipped this way once: `lm_head` Q8_0 over a
  Q4_0 body. It is now Q4_0 throughout, with a BF16 `embedding`.)
- **`VOCAB_SIZE_PADDED = ceil(VOCAB_SIZE / MODEL_DIM) · MODEL_DIM`** — the LM-head
  GEMV computes the padded width; the host must slice the valid logits out.

---

## 10. Debugging

- `make route MODEL_TYPE=<M>` writes `routes/route.json` and renders the
  switchbox usage with `visualize.py` — the fastest way to see why routing failed.
- `iron/*.py` emit `// …` comment lines with every derived shape into the
  generated MLIR; `head -60 build/<M>/mlir/layer.mlir` is a quick shape audit.
  `python3 iron/layer_aie.py <M> | head -60` gives the same without a build.
- `build/<M>/kernels/*.o.lst` is the chess schedule listing — use it to check
  whether a loop actually pipelined.
- A hang (`ERT_CMD_STATE_TIMEOUT`) is almost always a lock mismatch: an
  acquire/release count that differs between the IRON `init=` value and the kernel,
  or an RTP lock 6 that the host never released.
