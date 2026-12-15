<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Request: qwen3_5_4b_r2

> The request the workflow run started from (model, scope, precision rules, decisions). Made by the workflow run qwen3_5_4b_r2 (derived from qwen3_5_2b_r2), 2026-11-13; published with the engine.

- Hugging Face repo: Qwen/Qwen3.5-4B
- transformers arch: qwen3_5 (folder under src/transformers/models/), version/tag: main
- Variant / size: 4B
- Target: aie4 only
- Scope: text + vision (as the 2B: the vision tower and the image path through flm run / serve)
- Weights (for the weights and plan stages): https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf?download=true
- Model folder (the weights stage writes model.q4nx here): a local folder (`MODEL_DIR`)
- Base run: the Qwen3.5-2B run (docs/Qwen3.5-2B)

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

Precision: exactly the base run's (the 2B's precision.md, `../Qwen3.5-2B/precision.md`, its rules and chosen values, vision tensors included): projections Q4_K (re-quantize Q5_K/Q6_K), A and dt_bias FP32, norms and small vectors BF16. Pre-approved by the user: apply it, set status: approved, go on.
Decisions:FastFlowLM family qwen3.5, engine class qwen3_5vl_npu
GDN V heads in grouped order
MLP gate|up as [32 gate | 32 up] panels
this run adds the 4B to the same engine (qwen3_5vl_npu): one library serves 2B and 4B; the 2B must keep working (its op tests and flm run qwen3.5:2b, text and an image)
Notes: "Run to the end without stopping for questions that this file answers."



Derived run: reuse the base run's decisions and files (common.md, "Derived run"); check each decision against this model's config.json.