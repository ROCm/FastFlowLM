<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# eg2_switches

Control-packet switches for the embedding_gemma2 pass (`embed-gemma2:740m`). Every sliding-window layer moves from
the acc16 matmul to the bidirectional sliding attention and back. Without the switches, each move is a
hardware-context switch of about 2 ms (two per sliding layer, 20 sliding layers). With them, the attention runs as a
guest in the matmul's context.

`make bitstream` builds `build/xclbins/eg2.switches` and `eg2_switches_base.xclbin`. `build.sh` builds:
- `mm`: `dequant_mm_bfp16_acc16_512x1024` with `MODEL_TYPE=TEXT_W16_GEGLU`;
- `attn`: `Embedding_Gemma2/attention_sliding_chunked`.

The engine (`FLM_DLL/detail/embedding_gemma2_npu/eg2_launch.hpp`) loads `eg2.switches` from the model's xclbin folder:
- `mm.xclbin` must be the same matmul build;
- `EMBEDDING_GEMMA2_NO_SWITCH=1` turns the switches off (the attention then keeps its own context,
  `attn_sliding.xclbin`);
- `EMBEDDING_GEMMA2_SWITCH_DIR` loads a directory of loose switch files instead.

The engine runs the switches under the system-wide NPU array lock that the d1, d3 and Qwen3.5 engines also use.
