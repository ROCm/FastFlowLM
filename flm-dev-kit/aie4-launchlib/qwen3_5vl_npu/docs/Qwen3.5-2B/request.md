<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Request: qwen3_5_2b_r2

> The request the workflow run started from (model, scope, precision rules, decisions). Made by the workflow run qwen3_5_2b_r2, 2026-11-12; published with the engine.

- Hugging Face repo: Qwen/Qwen3.5-2B
- transformers arch: <arch> (folder under src/transformers/models/), version/tag: main
- Variant / size: 2B
- Target: aie4 only
- Scope: text + vision
- Weights (for the weights and plan stages): qwen3.5-2b-q4-k-m.gguf
- Model folder (the weights stage writes model.q4nx here): a local folder (`MODEL_DIR`)

## Precision (optional; the plan stage proposes the rest and asks)

Rules over q4nx names, first match wins. Values: Q4_K, Q6_K, Q8_0, BF16, FP32, skip.

| pattern | precision |
|---|---|
| `model.layers.*.self_attn.*_proj.weight` | Q4_K |
| `model.layers.*.mlp.*_proj.weight` | Q4_K |
| `model.layers.*.linear_attn.in_proj_a.weight` | BF16 |
| `model.layers.*.linear_attn.in_proj_b.weight` | BF16 |
| `lm_head.weight` | Q4_K |

## Notes from the user

Precision table: projections Q4_K (re-quantize Q5_K/Q6_K), A and dt_bias FP32, norms and small vectors BF16. Label the table as pre-approved, as the old one did, so the plan stage approves it itself.
Decisions:FastFlowLM family qwen3.5, engine class qwen3_5vl_npu
GDN V heads in grouped order
MLP gate|up as [32 gate | 32 up] panels
this run serves the 2B only
Notes: "Run to the end without stopping for questions that this file answers."

