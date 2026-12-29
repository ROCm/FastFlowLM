<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# bonsai27b_npu

AIE2P NPU engine for **Ternary Bonsai 2.5 27B** (`bonsai2.5:27b`), a 64-layer hybrid Qwen3.5 dense architecture (48 Gated DeltaNet linear-attention layers + 16 GQA full-attention layers) quantized with 2-bit ternary `PQ2_0` weights and block-1024 Walsh-Hadamard rotation.

## Kernels

- `layer.xclbin` (`FLM_Xclbin/Bonsai27B/decoding`): Single-context whole-layer decode (`lx`, `ax`) and rotated ternary LM head (`lm`) with 12-core KV-sliced G5 attention, HPREP off-path down-projection preparation, and integer Fast Walsh-Hadamard activation prep.
- `prefill_mm.xclbin` (`FLM_Xclbin/Bonsai27B/prefill_mm`): 32-core 2-bit `t2` x `bfp16ebs8` block-prefill GEMM (`T=256`), sharing compact per-layer weight BOs zero-copy with decode.
- `prefill_attn.xclbin` (`FLM_Xclbin/Bonsai27B/prefill_attn`): 32-core causal flash attention (`head_dim=256`, 24 Q / 4 KV heads, `T=256`).
