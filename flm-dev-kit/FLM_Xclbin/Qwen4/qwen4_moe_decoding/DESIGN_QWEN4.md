# Qwen4-35B-A3B Native Decode `.xclbin` Design (Option B: Host-Passthrough Hyper-Connections)

This directory implements the native AIE2P single-token decode overlay (`layer.xclbin`) for **Qwen4-35B-A3B** on AMD Ryzen AI XDNA2 NPUs, branched from `FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding`.

## 1. Architecture Overview (Option B)

Qwen4-35B-A3B shares all heavy compute dimensions with Qwen3.6-35B-A3B (`D=2048`, `16Q/2KV`, `DH=256`, `RoPE_DIM=64`, DeltaNet `16QK/32V×128`, `conv1d=4`, MoE `256` experts / `8` active / `1` shared, `intermediate_size=512`, `LAYER_PERIOD=4`, `Q4_K`), with two architectural deltas in the decode path:

1. **4-stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`)** replace `input_layernorm`, `post_attention_layernorm`, and single-stream residual adds. Because the HC low-rank weights (`down`: `8192×256`, `up`: `256×8192`) are ~8 MB/sublayer and exceed `CT[0][2]`'s 64 KB DM, the host runs HC mix/inject on CPU (~50 µs/sublayer on AVX512-BF16) while **all 31 other AIE2P tiles** (`16× Q4_K MVM`, `4× Attn`, `4× DeltaNet`, `RoPE`, `Gate`, `Conv`, `AB`, `Router`, `GLU`) execute at 100% native NPU speed.
2. **Sigmoid output gate on Gated DeltaNet layers** (`output_gate_type: "sigmoid"` instead of SiLU).

`CT[0][2]` (`rms_residual.cc`) acts as a clean host passthrough for Phase 1 (Attention / DeltaNet) and Phase 2 (MoE), while retaining the in-tile `share_expert_output_gate` computation.

---

## 2. Files Changed vs `FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding`

| File | Change |
| :--- | :--- |
| `models/qwen4-35b-a3b.h` | **Added.** Defines `MODEL_TYPE == QWEN4_35B_A3B` dimensions and `QUANT_TYPE = __Q4_K__`. |
| `models/all_models.h` | Added `#define QWEN4_35B_A3B 1`, defaulted `MODEL_TYPE` to `QWEN4_35B_A3B`, included `qwen4-35b-a3b.h`. |
| `iron/constants.py` | Added `ModelArch.QWEN4_35B_A3B` and `ModelArchNames` entry `"QWEN4_35B_A3B"`. |
| `iron/models/qwen4_moe.py` | **Added.** Registered `qwen4_35b_a3b_config(ModelConfig, model_arch=ModelArch.QWEN4_35B_A3B)`. |
| `iron/models/__init__.py` | Exported `qwen4_35b_a3b_config`. |
| `Makefile` | Changed default `MODEL_TYPE ?= QWEN4_35B_A3B`. |
| `makefiles/kernel.mk` | Added `$(wildcard ${HOME_DIR}/kernels/*.hpp)` and `$(wildcard ${HOME_DIR}/models/*.h)` to `KERNEL_HEADERS`. |
| `host/models.h` | Added `QWEN4_35B_A3B` enum and helper cases. |
| `kernels/gate.cc` | Line 178 (`layer != LAYER_PERIOD - 1`): changed `activate_and_apply_gate_silu<Linear_DV>` → **`activate_and_apply_gate_sigmoid<Linear_DV>`**. |
| `kernels/rms_residual.cc` | Replaced `rms_norm` / `residual_add` with Option B two-phase Host-Passthrough; removed `restrict` on `y` / `y_out` (with `volatile` `pkt_id_ptr` retained under Peano) to prevent DSE across lock calls; kept `share_expert_output_gate`. |

**Unchanged IRON routing/DMA files (`iron/layer_aie.py`, `iron/rms_residual.py`, `iron/aux_memtile.py`, `iron/linear_aux_tile.py`, `iron/Conv.py`, `iron/glu.py`, `iron/router_tile.py`, `iron/attn.py`):**
Zero changes were needed to the AIE2P DMA routing graph, buffer layout, or MemTile BD loops. In particular, `RTP_L_attn_qk_core_*` (`9216`) and `RTP_L_attn_kv_core_*` (`36864`) remain at their exact `FLM_DLL`-expected addresses.

---

## 3. Exact `IT[2]` DMA Transfers & Weight Layout per Layer

Each layer executes as **two host-synchronized NPU phases** (two XRT sequences / command buffers, with CPU Hyper-Connection mix/inject between them). Layer order in hardware is fixed by `LAYER_PERIOD = 4`: layers `0, 1, 2` are Gated DeltaNet (linear) and layer `3` is Full Attention.

### Phase 1: Attention (`layer % 4 == 3`) or Gated DeltaNet (`layer % 4 != 3`)

| Direction | Shim Port | Packet ID | Elements (`bf16`) | Bytes | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Host → NPU | `IT[2].MM2S[0]` | `0` (`it1_pkt_id.to_rms`) | `D = 2048` | `4096` | HC-mixed + pre-normed `h_attn_in` → `rms_core.X_in`. Broadcast to `proj_engine` (`QKV_REPEATS=18` attn / `L_QKV_REPEATS=24` linear) and also copied to `AB_Yout` → `ab_core` on linear layers. |
| Host → NPU *(attn only)* | `IT[2].MM2S[0]` | `1` (`it1_pkt_id.to_rope`) | `RoPE_DIM + 2*DH = 576` | `1152` | RoPE cos/sin + Q/K RMSNorm weights → `rope_core.ROPE_in` (identical to Qwen3.6). |
| NPU → Host | `IT[2].S2MM[1]` | stripped (`rms_pkt_id.to_st = 1`) | `D = 2048` | `4096` | Raw `attn_out` (attn) or `ssm_out` (linear) streamed directly out of `rms_core.Y_out` (no residual add). |

*(All other Phase 1 shim ports—`IT0/1/6/7` for QKV/gate/o_proj or ssm_out weights, `IT3` for KV cache, `IT4` for DeltaNet state `S`, `IT5` for conv/alpha-beta/delta_norm weights & conv cache—are identical to Qwen3.6. On linear layers, wait on `IT[2].S2MM[1]` and optionally `IT[4].S2MM[0]` for strict `S` state writeback completion before returning from Phase 1.)*

Between Phase 1 and Phase 2, the host injects `attn_out`/`ssm_out` into the 4-stream HC state and produces `h_mlp_in` (`D = 2048` bf16).

### Phase 2: MoE (`shared_expert` + top-8 routed experts)

| Direction | Shim Port | Packet ID | Elements (`bf16`) | Bytes | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Host → NPU | `IT[2].MM2S[0]` | `0` (`it1_pkt_id.to_rms`) | `D = 2048` | `4096` | HC-mixed + pre-normed `h_mlp_in` → `rms_core.X_in`. Forwarded to `glu.D_in`/`router` (`pkt_id=7`) and broadcast to `proj_engine` (`UP_GATE_REPEATS=2`, `pkt_id=0`). |
| Host → NPU | `IT[2].MM2S[1]` | `0` (`it1_pkt_id.to_rms`) | `3 * D = 6144` | `12288` | `w_buffer` for `rms_core.W_in` (see layout below). Can be sent in Phase 2 (recommended) or earlier in Phase 1 (`w_prod_lock` initializes to `1`). |
| NPU → Host | `IT[2].S2MM[1]` | stripped (`rms_pkt_id.to_st = 1`) | `D = 2048` | `4096` | Raw combined `mlp_out` (`routed_experts + sigmoid(h_mlp_in · w_share_exp_gate) * shared_expert`) streamed directly out of `rms_core.Y_out` (no residual add). |

*(All other Phase 2 shim ports—`IT0/1/6/7` for shared expert up/gate/down + control-packet-fetched Q4_K routed experts, `IT5.MM2S[0]` `pkt_id=10` for `256×2048` router weights, and `router_CT` `shimtile_configure_ready_lock=10`—are identical to Qwen3.6.)*

### `w_buffer` Layout (`iron/rms_residual.py`, `IT[2].MM2S[1]` → `CT[0][2].S2MM[1]`)

`iron/rms_residual.py` keeps the original `3 * D = 6144` bf16 (`12288` bytes) BD size so no MemTile/CoreTile DMA descriptors change:

| `bf16` Offset | Byte Offset | Length (`bf16`) | Contents |
| :--- | :--- | :---: | :--- |
| `0 .. 2047` | `0 .. 4095` | `2048` (`D`) | Unused (padding / zeros) |
| `2048 .. 4095` | `4096 .. 8191` | `2048` (`D`) | Unused (padding / zeros) |
| `4096 .. 6143` | `8192 .. 12287` | `2048` (`D`) | `shared_expert_gate.weight` (`w_share_exp_gate = w + 2 * MODEL_DIM`) |

---

## 4. Lock, Ping/Pong, and Packet-Flow Verification

### `rms_core.X_in` (`S2MM[0]`) Ping/Pong Alignment
`iron/rms_residual.py` runs an infinite 2-BD ping/pong loop (`x_ping` ↔ `x_pong`, `len = D = 2048`, `x_prod_lock` init=2, `x_cons_lock` init=0). Each layer performs **5** strictly serialized consumes on `x_cons_lock`:

1. `h_attn_in` from `IT[2].MM2S[0]` (`pkt_id=0`)
2. `attn_out` / `ssm_out` from `aux_mt.OUT` (`pkt_id=0`)
3. `h_mlp_in` from `IT[2].MM2S[0]` (`pkt_id=0`)
4. `shared_exp_out` from `aux_mt.OUT` (`pkt_id=0`)
5. `mlp_out` from `glu.D_out` (`pkt_id=11`)

- **No packet interleaving:** Transfer (1) finishes before `proj_engine` starts; transfer (2) finishes and is streamed back to host before host computes/sends transfer (3); transfer (3) finishes before shared expert runs to produce transfer (4); transfer (4) is gated and sent to `glu.D_in` before `glu` emits transfer (5); transfer (5) returns to host before the next layer's transfer (1).
- **No ping/pong drift:** `is_x_ping` is `AIE_PERSIST_ZERO static bool` (placed in `.data` under Peano) and toggles on every `_lock_acquire(x_cons_lock)`. Per layer = 5 toggles; per `LAYER_PERIOD = 4` layers = **20** toggles (even), returning to `x_ping` / `is_x_ping = false` at every 4-layer period boundary and staying 1:1 with `S2MM[0]` indefinitely.
- **No MemTile mismatch:** `IT[2].MM2S[0]` connects directly to `rms_core.X_in` (not through `aux_mt`). `aux_mt` still handles exactly 1× `gate` (`DQ`), 1× `out` (`D`), 1× `shared_down` (`D`), and `GLU` slices per layer—identical to Qwen3.6.
- **No lock leak:** At the end of every layer, all locks return to exact initial values: `w_prod=1, w_cons=0, y_prod=0, y_cons=0, x_prod=2, x_cons=0, ab_out_prod=1, ab_out_cons=0`.

---

## 5. Build Command (inside Docker `aie-build`)

```bash
cd /path/to/FastFlowLM/flm-dev-kit/FLM_Xclbin/Qwen4/qwen4_moe_decoding
make clean_all
make bitstream MODEL_TYPE=QWEN4_35B_A3B
```

Expected outputs:
- `build/QWEN4_35B_A3B/xclbins/layer.xclbin`
- `build/QWEN4_35B_A3B/xclbins/rtp_addresses.txt` (verified by `makefiles/bitstream.mk` to place `RTP_L_attn_qk` at `9216` and `RTP_L_attn_kv` at `36864`)
