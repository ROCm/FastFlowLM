<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# eg2_switches

Control-packet switches for the embedding_gemma2 pass (`embed-gemma2:740m`). Every layer moves from the acc16 matmul
to its bidirectional attention (sliding or global) and back, and so does every layer of the vision tower (its
linears on the same matmul). Without the switches, each move is a hardware-context
switch of about 2 ms (two per layer). With them, the attentions run as guests in the matmul's context.

`make bitstream` builds `build/xclbins/eg2.switches` and `eg2_switches_base.xclbin`. `build.sh` builds:
- `mm`: `Embedding_Gemma2/mm_eg2` with `MODEL_TYPE=TEXT_W16_GEGLU`;
- `attn`: `Embedding_Gemma2/attention_sliding_chunked`;
- `gattn`: `Embedding_Gemma2/attention_global_mqa`;
- `vattn`: the vision tower's attention, `VisionAttention/hostAttention_whoel_array` with
  `MODEL_TYPE=GEMMA4_E4B-VISION-ATTENTION` (unchanged; the same build as the package's `vision_attn.xclbin`).

The switches are `cold_mm`, `mm_then_attn`, `attn_then_mm`, `mm_then_gattn`, `gattn_then_mm`, `mm_then_vattn` and
`vattn_then_mm`.

The engine (`FLM_DLL/detail/embedding_gemma2_npu/eg2_launch.hpp`) loads `eg2.switches` from the model's xclbin folder:
- `mm.xclbin` must be the same matmul build;
- `EMBEDDING_GEMMA2_NO_SWITCH=1` turns the switches off (each attention then keeps its own context,
  `attn_sliding.xclbin` and `attn_global.xclbin`);
- `EMBEDDING_GEMMA2_GLOBAL_MM=1` runs the global layers' attention as two matmuls around a host softmax instead;
- a package without `mm_then_gattn` and `gattn_then_mm` still loads: the global attention then keeps its own
  context (likewise the vision attention without `mm_then_vattn` and `vattn_then_mm`, `vision_attn.xclbin`);
- `EMBEDDING_GEMMA2_SWITCH_DIR` loads a directory of loose switch files instead.

The engine runs the switches under the system-wide NPU array lock that the d1, d3 and Qwen3.5 engines also use.
