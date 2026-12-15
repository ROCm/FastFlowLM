<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Weight precision: qwen3_5_2b_r2

> The precision of every checkpoint tensor (the rules the converter applies). Made by the workflow run qwen3_5_2b_r2, 2026-11-12; published with the engine.

Approved 2026-11-12 (pre-approved by the request, `request.md`).

Values: Q4_K, Q6_K, Q8_0, BF16, FP32, skip.
Supported today by aie4 ops and converter (skel CLAUDE.md 3.3, op pages):
- **Q4_K**: every LLM projection (mvm decode; q4k_dequant + gemm prefill),
  lm_head. Converter: from GGUF Q4_K blocks by rearranging. A Q5_K / Q6_K GGUF
  tensor needs re-quantizing to Q4_K: today the converter does that for
  lm_head only, so the qwen3.5 aie4 path must re-quantize the others too
  (weights-stage work, no op work).
- **BF16**: norms, q/k norms, ssm_norm, conv1d weight, alpha / beta
  (gdn ops read them bf16), the whole vision tower (vision_mm, host norms).
  alpha / beta are Q8_0 in this GGUF: the converter dequantizes them to bf16
  (weights-stage work; catalog qwen35 path expects them unquantized).
- **FP32**: A (`ssm_a`) and dt_bias: gdn ops' `pack_ab_w` takes them as f32.
- **Q6_K**: the token embedding, used on the host only (one row per token
  dequantized on the CPU); no op reads it. Converter copies the GGUF blocks.
- **Q8_0**: no aie4 op reads Q8_0.

## Rules (first match wins; from request.md, then the user)

| q4nx name pattern | precision | why |
|---|---|---|
| `model.layers.*.linear_attn.ssm_alpha_proj.weight` | BF16 | request.md `model.layers.*.linear_attn.in_proj_a.weight` BF16 (HF name; this is its q4nx name) |
| `model.layers.*.linear_attn.ssm_beta_proj.weight` | BF16 | request.md `model.layers.*.linear_attn.in_proj_b.weight` BF16 |
| `model.layers.*.self_attn.*_proj.weight` | Q4_K | request.md (q, k, v, o; and z, whose q4nx name is `self_attn.gate_proj`) |
| `model.layers.*.mlp.*_proj.weight` | Q4_K | request.md (gate_up, down) |
| `model.layers.*.linear_attn.qkv_proj.weight` | Q4_K | request.md notes: "projections Q4_K" |
| `model.layers.*.linear_attn.ssm_out_proj.weight` | Q4_K | request.md notes: "projections Q4_K" |
| `lm_head.weight` | Q4_K | request.md |
| `model.layers.*.linear_attn.ssm_a` | FP32 | request.md notes: "A and dt_bias FP32" |
| `model.layers.*.linear_attn.ssm_dt.bias` | FP32 | request.md notes |
| `model.embed_tokens.weight` | Q6_K | as the GGUF has it (host-side lookup) |
| `model.visual.*` | BF16 | vision_mm takes bf16 W; norms, biases, pos_embed bf16 |
| `model.*norm*` | BF16 | request.md notes: "norms and small vectors BF16" |
| `model.layers.*.linear_attn.ssm_conv1d.weight` | BF16 | small vector; conv ops read bf16 |
| `-` (MTP head) | skip | no speculative decoding in this engine |

Re-quantize: Q5_K / Q6_K GGUF projections -> Q4_K (request.md notes).

## Summary

| precision | tensors | parameters | bytes (model files; Q6_K embedding is host memory, MTP skipped) |
|---|---|---|---|
| Q4_K | 150 | 1371537408 | 771489792 |
| Q6_K | 1 | 508559360 | 417177600 |
| BF16 | 430 | 333144320 | 666288640 |
| FP32 | 36 | 576 | 2304 |
| skip | 15 | 60828160 | 0 |
| Q4_K (derived lm_head.weight, tied) | 1 | 508559360 | 286064640 |
| total | 632 + 1 derived | 2274069824 + 508559360 | 2141022976 |

Source: Qwen/Qwen3.5-2B@main, 632 tensors in 1 shard (2,274,069,824 parameters, 4,548,144,832 B bf16 = index total_size); GGUF types from qwen3.5-2b-q4-k-m.gguf (320 tensors, text only: the vision tower comes from the HF checkpoint); listed by `tools/list_weights.py`.

## Tensors (every one, every layer)

| # | HF name | q4nx name | shape | params | source dtype | GGUF type | proposed | chosen | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | model.language_model.embed_tokens.weight | model.embed_tokens.weight | 248320x2048 | 508559360 | BF16 | Q6_K | Q6_K | Q6_K | tied: lm_head.weight is made from it |
| 2 | model.language_model.norm.weight | model.norm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 3 | model.language_model.layers.0.input_layernorm.weight | model.layers.0.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 4 | model.language_model.layers.0.linear_attn.A_log | model.layers.0.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 5 | model.language_model.layers.0.linear_attn.conv1d.weight | model.layers.0.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 6 | model.language_model.layers.0.linear_attn.dt_bias | model.layers.0.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 7 | model.language_model.layers.0.linear_attn.in_proj_a.weight | model.layers.0.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 8 | model.language_model.layers.0.linear_attn.in_proj_b.weight | model.layers.0.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 9 | model.language_model.layers.0.linear_attn.in_proj_qkv.weight | model.layers.0.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 10 | model.language_model.layers.0.linear_attn.in_proj_z.weight | model.layers.0.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 11 | model.language_model.layers.0.linear_attn.norm.weight | model.layers.0.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 12 | model.language_model.layers.0.linear_attn.out_proj.weight | model.layers.0.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 13 | model.language_model.layers.0.mlp.down_proj.weight | model.layers.0.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 14 | model.language_model.layers.0.mlp.gate_proj.weight | model.layers.0.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 15 | model.language_model.layers.0.mlp.up_proj.weight | model.layers.0.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 16 | model.language_model.layers.0.post_attention_layernorm.weight | model.layers.0.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 17 | model.language_model.layers.1.input_layernorm.weight | model.layers.1.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 18 | model.language_model.layers.1.linear_attn.A_log | model.layers.1.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 19 | model.language_model.layers.1.linear_attn.conv1d.weight | model.layers.1.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 20 | model.language_model.layers.1.linear_attn.dt_bias | model.layers.1.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 21 | model.language_model.layers.1.linear_attn.in_proj_a.weight | model.layers.1.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 22 | model.language_model.layers.1.linear_attn.in_proj_b.weight | model.layers.1.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 23 | model.language_model.layers.1.linear_attn.in_proj_qkv.weight | model.layers.1.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 24 | model.language_model.layers.1.linear_attn.in_proj_z.weight | model.layers.1.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 25 | model.language_model.layers.1.linear_attn.norm.weight | model.layers.1.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 26 | model.language_model.layers.1.linear_attn.out_proj.weight | model.layers.1.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 27 | model.language_model.layers.1.mlp.down_proj.weight | model.layers.1.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 28 | model.language_model.layers.1.mlp.gate_proj.weight | model.layers.1.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 29 | model.language_model.layers.1.mlp.up_proj.weight | model.layers.1.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 30 | model.language_model.layers.1.post_attention_layernorm.weight | model.layers.1.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 31 | model.language_model.layers.2.input_layernorm.weight | model.layers.2.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 32 | model.language_model.layers.2.linear_attn.A_log | model.layers.2.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 33 | model.language_model.layers.2.linear_attn.conv1d.weight | model.layers.2.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 34 | model.language_model.layers.2.linear_attn.dt_bias | model.layers.2.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 35 | model.language_model.layers.2.linear_attn.in_proj_a.weight | model.layers.2.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 36 | model.language_model.layers.2.linear_attn.in_proj_b.weight | model.layers.2.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 37 | model.language_model.layers.2.linear_attn.in_proj_qkv.weight | model.layers.2.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 38 | model.language_model.layers.2.linear_attn.in_proj_z.weight | model.layers.2.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 39 | model.language_model.layers.2.linear_attn.norm.weight | model.layers.2.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 40 | model.language_model.layers.2.linear_attn.out_proj.weight | model.layers.2.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 41 | model.language_model.layers.2.mlp.down_proj.weight | model.layers.2.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 42 | model.language_model.layers.2.mlp.gate_proj.weight | model.layers.2.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 43 | model.language_model.layers.2.mlp.up_proj.weight | model.layers.2.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 44 | model.language_model.layers.2.post_attention_layernorm.weight | model.layers.2.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 45 | model.language_model.layers.3.input_layernorm.weight | model.layers.3.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 46 | model.language_model.layers.3.mlp.down_proj.weight | model.layers.3.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 47 | model.language_model.layers.3.mlp.gate_proj.weight | model.layers.3.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 48 | model.language_model.layers.3.mlp.up_proj.weight | model.layers.3.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 49 | model.language_model.layers.3.post_attention_layernorm.weight | model.layers.3.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 50 | model.language_model.layers.3.self_attn.k_norm.weight | model.layers.3.self_attn.k_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 51 | model.language_model.layers.3.self_attn.k_proj.weight | model.layers.3.self_attn.k_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 52 | model.language_model.layers.3.self_attn.o_proj.weight | model.layers.3.self_attn.o_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 53 | model.language_model.layers.3.self_attn.q_norm.weight | model.layers.3.self_attn.q_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 54 | model.language_model.layers.3.self_attn.q_proj.weight | model.layers.3.self_attn.q_proj.weight | 4096x2048 | 8388608 | BF16 | Q4_K | Q4_K | Q4_K | rows reordered to [q 8x256 | gate 8x256] |
| 55 | model.language_model.layers.3.self_attn.v_proj.weight | model.layers.3.self_attn.v_proj.weight | 512x2048 | 1048576 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 56 | model.language_model.layers.4.input_layernorm.weight | model.layers.4.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 57 | model.language_model.layers.4.linear_attn.A_log | model.layers.4.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 58 | model.language_model.layers.4.linear_attn.conv1d.weight | model.layers.4.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 59 | model.language_model.layers.4.linear_attn.dt_bias | model.layers.4.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 60 | model.language_model.layers.4.linear_attn.in_proj_a.weight | model.layers.4.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 61 | model.language_model.layers.4.linear_attn.in_proj_b.weight | model.layers.4.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 62 | model.language_model.layers.4.linear_attn.in_proj_qkv.weight | model.layers.4.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 63 | model.language_model.layers.4.linear_attn.in_proj_z.weight | model.layers.4.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 64 | model.language_model.layers.4.linear_attn.norm.weight | model.layers.4.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 65 | model.language_model.layers.4.linear_attn.out_proj.weight | model.layers.4.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 66 | model.language_model.layers.4.mlp.down_proj.weight | model.layers.4.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 67 | model.language_model.layers.4.mlp.gate_proj.weight | model.layers.4.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 68 | model.language_model.layers.4.mlp.up_proj.weight | model.layers.4.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 69 | model.language_model.layers.4.post_attention_layernorm.weight | model.layers.4.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 70 | model.language_model.layers.5.input_layernorm.weight | model.layers.5.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 71 | model.language_model.layers.5.linear_attn.A_log | model.layers.5.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 72 | model.language_model.layers.5.linear_attn.conv1d.weight | model.layers.5.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 73 | model.language_model.layers.5.linear_attn.dt_bias | model.layers.5.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 74 | model.language_model.layers.5.linear_attn.in_proj_a.weight | model.layers.5.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 75 | model.language_model.layers.5.linear_attn.in_proj_b.weight | model.layers.5.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 76 | model.language_model.layers.5.linear_attn.in_proj_qkv.weight | model.layers.5.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 77 | model.language_model.layers.5.linear_attn.in_proj_z.weight | model.layers.5.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 78 | model.language_model.layers.5.linear_attn.norm.weight | model.layers.5.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 79 | model.language_model.layers.5.linear_attn.out_proj.weight | model.layers.5.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 80 | model.language_model.layers.5.mlp.down_proj.weight | model.layers.5.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 81 | model.language_model.layers.5.mlp.gate_proj.weight | model.layers.5.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 82 | model.language_model.layers.5.mlp.up_proj.weight | model.layers.5.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 83 | model.language_model.layers.5.post_attention_layernorm.weight | model.layers.5.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 84 | model.language_model.layers.6.input_layernorm.weight | model.layers.6.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 85 | model.language_model.layers.6.linear_attn.A_log | model.layers.6.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 86 | model.language_model.layers.6.linear_attn.conv1d.weight | model.layers.6.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 87 | model.language_model.layers.6.linear_attn.dt_bias | model.layers.6.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 88 | model.language_model.layers.6.linear_attn.in_proj_a.weight | model.layers.6.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 89 | model.language_model.layers.6.linear_attn.in_proj_b.weight | model.layers.6.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 90 | model.language_model.layers.6.linear_attn.in_proj_qkv.weight | model.layers.6.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 91 | model.language_model.layers.6.linear_attn.in_proj_z.weight | model.layers.6.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 92 | model.language_model.layers.6.linear_attn.norm.weight | model.layers.6.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 93 | model.language_model.layers.6.linear_attn.out_proj.weight | model.layers.6.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 94 | model.language_model.layers.6.mlp.down_proj.weight | model.layers.6.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 95 | model.language_model.layers.6.mlp.gate_proj.weight | model.layers.6.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 96 | model.language_model.layers.6.mlp.up_proj.weight | model.layers.6.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 97 | model.language_model.layers.6.post_attention_layernorm.weight | model.layers.6.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 98 | model.language_model.layers.7.input_layernorm.weight | model.layers.7.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 99 | model.language_model.layers.7.mlp.down_proj.weight | model.layers.7.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 100 | model.language_model.layers.7.mlp.gate_proj.weight | model.layers.7.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 101 | model.language_model.layers.7.mlp.up_proj.weight | model.layers.7.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 102 | model.language_model.layers.7.post_attention_layernorm.weight | model.layers.7.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 103 | model.language_model.layers.7.self_attn.k_norm.weight | model.layers.7.self_attn.k_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 104 | model.language_model.layers.7.self_attn.k_proj.weight | model.layers.7.self_attn.k_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 105 | model.language_model.layers.7.self_attn.o_proj.weight | model.layers.7.self_attn.o_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 106 | model.language_model.layers.7.self_attn.q_norm.weight | model.layers.7.self_attn.q_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 107 | model.language_model.layers.7.self_attn.q_proj.weight | model.layers.7.self_attn.q_proj.weight | 4096x2048 | 8388608 | BF16 | Q4_K | Q4_K | Q4_K | rows reordered to [q 8x256 | gate 8x256] |
| 108 | model.language_model.layers.7.self_attn.v_proj.weight | model.layers.7.self_attn.v_proj.weight | 512x2048 | 1048576 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 109 | model.language_model.layers.8.input_layernorm.weight | model.layers.8.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 110 | model.language_model.layers.8.linear_attn.A_log | model.layers.8.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 111 | model.language_model.layers.8.linear_attn.conv1d.weight | model.layers.8.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 112 | model.language_model.layers.8.linear_attn.dt_bias | model.layers.8.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 113 | model.language_model.layers.8.linear_attn.in_proj_a.weight | model.layers.8.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 114 | model.language_model.layers.8.linear_attn.in_proj_b.weight | model.layers.8.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 115 | model.language_model.layers.8.linear_attn.in_proj_qkv.weight | model.layers.8.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 116 | model.language_model.layers.8.linear_attn.in_proj_z.weight | model.layers.8.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 117 | model.language_model.layers.8.linear_attn.norm.weight | model.layers.8.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 118 | model.language_model.layers.8.linear_attn.out_proj.weight | model.layers.8.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 119 | model.language_model.layers.8.mlp.down_proj.weight | model.layers.8.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 120 | model.language_model.layers.8.mlp.gate_proj.weight | model.layers.8.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 121 | model.language_model.layers.8.mlp.up_proj.weight | model.layers.8.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 122 | model.language_model.layers.8.post_attention_layernorm.weight | model.layers.8.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 123 | model.language_model.layers.9.input_layernorm.weight | model.layers.9.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 124 | model.language_model.layers.9.linear_attn.A_log | model.layers.9.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 125 | model.language_model.layers.9.linear_attn.conv1d.weight | model.layers.9.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 126 | model.language_model.layers.9.linear_attn.dt_bias | model.layers.9.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 127 | model.language_model.layers.9.linear_attn.in_proj_a.weight | model.layers.9.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 128 | model.language_model.layers.9.linear_attn.in_proj_b.weight | model.layers.9.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 129 | model.language_model.layers.9.linear_attn.in_proj_qkv.weight | model.layers.9.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 130 | model.language_model.layers.9.linear_attn.in_proj_z.weight | model.layers.9.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 131 | model.language_model.layers.9.linear_attn.norm.weight | model.layers.9.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 132 | model.language_model.layers.9.linear_attn.out_proj.weight | model.layers.9.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 133 | model.language_model.layers.9.mlp.down_proj.weight | model.layers.9.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 134 | model.language_model.layers.9.mlp.gate_proj.weight | model.layers.9.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 135 | model.language_model.layers.9.mlp.up_proj.weight | model.layers.9.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 136 | model.language_model.layers.9.post_attention_layernorm.weight | model.layers.9.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 137 | model.language_model.layers.10.input_layernorm.weight | model.layers.10.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 138 | model.language_model.layers.10.linear_attn.A_log | model.layers.10.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 139 | model.language_model.layers.10.linear_attn.conv1d.weight | model.layers.10.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 140 | model.language_model.layers.10.linear_attn.dt_bias | model.layers.10.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 141 | model.language_model.layers.10.linear_attn.in_proj_a.weight | model.layers.10.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 142 | model.language_model.layers.10.linear_attn.in_proj_b.weight | model.layers.10.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 143 | model.language_model.layers.10.linear_attn.in_proj_qkv.weight | model.layers.10.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 144 | model.language_model.layers.10.linear_attn.in_proj_z.weight | model.layers.10.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 145 | model.language_model.layers.10.linear_attn.norm.weight | model.layers.10.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 146 | model.language_model.layers.10.linear_attn.out_proj.weight | model.layers.10.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 147 | model.language_model.layers.10.mlp.down_proj.weight | model.layers.10.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 148 | model.language_model.layers.10.mlp.gate_proj.weight | model.layers.10.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 149 | model.language_model.layers.10.mlp.up_proj.weight | model.layers.10.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 150 | model.language_model.layers.10.post_attention_layernorm.weight | model.layers.10.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 151 | model.language_model.layers.11.input_layernorm.weight | model.layers.11.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 152 | model.language_model.layers.11.mlp.down_proj.weight | model.layers.11.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 153 | model.language_model.layers.11.mlp.gate_proj.weight | model.layers.11.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 154 | model.language_model.layers.11.mlp.up_proj.weight | model.layers.11.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 155 | model.language_model.layers.11.post_attention_layernorm.weight | model.layers.11.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 156 | model.language_model.layers.11.self_attn.k_norm.weight | model.layers.11.self_attn.k_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 157 | model.language_model.layers.11.self_attn.k_proj.weight | model.layers.11.self_attn.k_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 158 | model.language_model.layers.11.self_attn.o_proj.weight | model.layers.11.self_attn.o_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 159 | model.language_model.layers.11.self_attn.q_norm.weight | model.layers.11.self_attn.q_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 160 | model.language_model.layers.11.self_attn.q_proj.weight | model.layers.11.self_attn.q_proj.weight | 4096x2048 | 8388608 | BF16 | Q4_K | Q4_K | Q4_K | rows reordered to [q 8x256 | gate 8x256] |
| 161 | model.language_model.layers.11.self_attn.v_proj.weight | model.layers.11.self_attn.v_proj.weight | 512x2048 | 1048576 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 162 | model.language_model.layers.12.input_layernorm.weight | model.layers.12.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 163 | model.language_model.layers.12.linear_attn.A_log | model.layers.12.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 164 | model.language_model.layers.12.linear_attn.conv1d.weight | model.layers.12.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 165 | model.language_model.layers.12.linear_attn.dt_bias | model.layers.12.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 166 | model.language_model.layers.12.linear_attn.in_proj_a.weight | model.layers.12.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 167 | model.language_model.layers.12.linear_attn.in_proj_b.weight | model.layers.12.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 168 | model.language_model.layers.12.linear_attn.in_proj_qkv.weight | model.layers.12.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 169 | model.language_model.layers.12.linear_attn.in_proj_z.weight | model.layers.12.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 170 | model.language_model.layers.12.linear_attn.norm.weight | model.layers.12.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 171 | model.language_model.layers.12.linear_attn.out_proj.weight | model.layers.12.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 172 | model.language_model.layers.12.mlp.down_proj.weight | model.layers.12.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 173 | model.language_model.layers.12.mlp.gate_proj.weight | model.layers.12.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 174 | model.language_model.layers.12.mlp.up_proj.weight | model.layers.12.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 175 | model.language_model.layers.12.post_attention_layernorm.weight | model.layers.12.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 176 | model.language_model.layers.13.input_layernorm.weight | model.layers.13.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 177 | model.language_model.layers.13.linear_attn.A_log | model.layers.13.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 178 | model.language_model.layers.13.linear_attn.conv1d.weight | model.layers.13.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 179 | model.language_model.layers.13.linear_attn.dt_bias | model.layers.13.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 180 | model.language_model.layers.13.linear_attn.in_proj_a.weight | model.layers.13.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 181 | model.language_model.layers.13.linear_attn.in_proj_b.weight | model.layers.13.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 182 | model.language_model.layers.13.linear_attn.in_proj_qkv.weight | model.layers.13.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 183 | model.language_model.layers.13.linear_attn.in_proj_z.weight | model.layers.13.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 184 | model.language_model.layers.13.linear_attn.norm.weight | model.layers.13.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 185 | model.language_model.layers.13.linear_attn.out_proj.weight | model.layers.13.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 186 | model.language_model.layers.13.mlp.down_proj.weight | model.layers.13.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 187 | model.language_model.layers.13.mlp.gate_proj.weight | model.layers.13.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 188 | model.language_model.layers.13.mlp.up_proj.weight | model.layers.13.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 189 | model.language_model.layers.13.post_attention_layernorm.weight | model.layers.13.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 190 | model.language_model.layers.14.input_layernorm.weight | model.layers.14.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 191 | model.language_model.layers.14.linear_attn.A_log | model.layers.14.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 192 | model.language_model.layers.14.linear_attn.conv1d.weight | model.layers.14.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 193 | model.language_model.layers.14.linear_attn.dt_bias | model.layers.14.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 194 | model.language_model.layers.14.linear_attn.in_proj_a.weight | model.layers.14.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 195 | model.language_model.layers.14.linear_attn.in_proj_b.weight | model.layers.14.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 196 | model.language_model.layers.14.linear_attn.in_proj_qkv.weight | model.layers.14.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 197 | model.language_model.layers.14.linear_attn.in_proj_z.weight | model.layers.14.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 198 | model.language_model.layers.14.linear_attn.norm.weight | model.layers.14.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 199 | model.language_model.layers.14.linear_attn.out_proj.weight | model.layers.14.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 200 | model.language_model.layers.14.mlp.down_proj.weight | model.layers.14.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 201 | model.language_model.layers.14.mlp.gate_proj.weight | model.layers.14.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 202 | model.language_model.layers.14.mlp.up_proj.weight | model.layers.14.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 203 | model.language_model.layers.14.post_attention_layernorm.weight | model.layers.14.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 204 | model.language_model.layers.15.input_layernorm.weight | model.layers.15.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 205 | model.language_model.layers.15.mlp.down_proj.weight | model.layers.15.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 206 | model.language_model.layers.15.mlp.gate_proj.weight | model.layers.15.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 207 | model.language_model.layers.15.mlp.up_proj.weight | model.layers.15.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 208 | model.language_model.layers.15.post_attention_layernorm.weight | model.layers.15.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 209 | model.language_model.layers.15.self_attn.k_norm.weight | model.layers.15.self_attn.k_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 210 | model.language_model.layers.15.self_attn.k_proj.weight | model.layers.15.self_attn.k_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 211 | model.language_model.layers.15.self_attn.o_proj.weight | model.layers.15.self_attn.o_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 212 | model.language_model.layers.15.self_attn.q_norm.weight | model.layers.15.self_attn.q_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 213 | model.language_model.layers.15.self_attn.q_proj.weight | model.layers.15.self_attn.q_proj.weight | 4096x2048 | 8388608 | BF16 | Q4_K | Q4_K | Q4_K | rows reordered to [q 8x256 | gate 8x256] |
| 214 | model.language_model.layers.15.self_attn.v_proj.weight | model.layers.15.self_attn.v_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 215 | model.language_model.layers.16.input_layernorm.weight | model.layers.16.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 216 | model.language_model.layers.16.linear_attn.A_log | model.layers.16.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 217 | model.language_model.layers.16.linear_attn.conv1d.weight | model.layers.16.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 218 | model.language_model.layers.16.linear_attn.dt_bias | model.layers.16.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 219 | model.language_model.layers.16.linear_attn.in_proj_a.weight | model.layers.16.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 220 | model.language_model.layers.16.linear_attn.in_proj_b.weight | model.layers.16.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 221 | model.language_model.layers.16.linear_attn.in_proj_qkv.weight | model.layers.16.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 222 | model.language_model.layers.16.linear_attn.in_proj_z.weight | model.layers.16.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 223 | model.language_model.layers.16.linear_attn.norm.weight | model.layers.16.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 224 | model.language_model.layers.16.linear_attn.out_proj.weight | model.layers.16.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 225 | model.language_model.layers.16.mlp.down_proj.weight | model.layers.16.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 226 | model.language_model.layers.16.mlp.gate_proj.weight | model.layers.16.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 227 | model.language_model.layers.16.mlp.up_proj.weight | model.layers.16.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 228 | model.language_model.layers.16.post_attention_layernorm.weight | model.layers.16.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 229 | model.language_model.layers.17.input_layernorm.weight | model.layers.17.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 230 | model.language_model.layers.17.linear_attn.A_log | model.layers.17.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 231 | model.language_model.layers.17.linear_attn.conv1d.weight | model.layers.17.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 232 | model.language_model.layers.17.linear_attn.dt_bias | model.layers.17.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 233 | model.language_model.layers.17.linear_attn.in_proj_a.weight | model.layers.17.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 234 | model.language_model.layers.17.linear_attn.in_proj_b.weight | model.layers.17.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 235 | model.language_model.layers.17.linear_attn.in_proj_qkv.weight | model.layers.17.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 236 | model.language_model.layers.17.linear_attn.in_proj_z.weight | model.layers.17.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 237 | model.language_model.layers.17.linear_attn.norm.weight | model.layers.17.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 238 | model.language_model.layers.17.linear_attn.out_proj.weight | model.layers.17.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 239 | model.language_model.layers.17.mlp.down_proj.weight | model.layers.17.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 240 | model.language_model.layers.17.mlp.gate_proj.weight | model.layers.17.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 241 | model.language_model.layers.17.mlp.up_proj.weight | model.layers.17.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 242 | model.language_model.layers.17.post_attention_layernorm.weight | model.layers.17.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 243 | model.language_model.layers.18.input_layernorm.weight | model.layers.18.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 244 | model.language_model.layers.18.linear_attn.A_log | model.layers.18.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 245 | model.language_model.layers.18.linear_attn.conv1d.weight | model.layers.18.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 246 | model.language_model.layers.18.linear_attn.dt_bias | model.layers.18.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 247 | model.language_model.layers.18.linear_attn.in_proj_a.weight | model.layers.18.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 248 | model.language_model.layers.18.linear_attn.in_proj_b.weight | model.layers.18.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 249 | model.language_model.layers.18.linear_attn.in_proj_qkv.weight | model.layers.18.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 250 | model.language_model.layers.18.linear_attn.in_proj_z.weight | model.layers.18.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 251 | model.language_model.layers.18.linear_attn.norm.weight | model.layers.18.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 252 | model.language_model.layers.18.linear_attn.out_proj.weight | model.layers.18.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 253 | model.language_model.layers.18.mlp.down_proj.weight | model.layers.18.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 254 | model.language_model.layers.18.mlp.gate_proj.weight | model.layers.18.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 255 | model.language_model.layers.18.mlp.up_proj.weight | model.layers.18.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 256 | model.language_model.layers.18.post_attention_layernorm.weight | model.layers.18.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 257 | model.language_model.layers.19.input_layernorm.weight | model.layers.19.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 258 | model.language_model.layers.19.mlp.down_proj.weight | model.layers.19.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 259 | model.language_model.layers.19.mlp.gate_proj.weight | model.layers.19.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 260 | model.language_model.layers.19.mlp.up_proj.weight | model.layers.19.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 261 | model.language_model.layers.19.post_attention_layernorm.weight | model.layers.19.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 262 | model.language_model.layers.19.self_attn.k_norm.weight | model.layers.19.self_attn.k_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 263 | model.language_model.layers.19.self_attn.k_proj.weight | model.layers.19.self_attn.k_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 264 | model.language_model.layers.19.self_attn.o_proj.weight | model.layers.19.self_attn.o_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 265 | model.language_model.layers.19.self_attn.q_norm.weight | model.layers.19.self_attn.q_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 266 | model.language_model.layers.19.self_attn.q_proj.weight | model.layers.19.self_attn.q_proj.weight | 4096x2048 | 8388608 | BF16 | Q4_K | Q4_K | Q4_K | rows reordered to [q 8x256 | gate 8x256] |
| 267 | model.language_model.layers.19.self_attn.v_proj.weight | model.layers.19.self_attn.v_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 268 | model.language_model.layers.20.input_layernorm.weight | model.layers.20.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 269 | model.language_model.layers.20.linear_attn.A_log | model.layers.20.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 270 | model.language_model.layers.20.linear_attn.conv1d.weight | model.layers.20.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 271 | model.language_model.layers.20.linear_attn.dt_bias | model.layers.20.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 272 | model.language_model.layers.20.linear_attn.in_proj_a.weight | model.layers.20.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 273 | model.language_model.layers.20.linear_attn.in_proj_b.weight | model.layers.20.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 274 | model.language_model.layers.20.linear_attn.in_proj_qkv.weight | model.layers.20.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 275 | model.language_model.layers.20.linear_attn.in_proj_z.weight | model.layers.20.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 276 | model.language_model.layers.20.linear_attn.norm.weight | model.layers.20.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 277 | model.language_model.layers.20.linear_attn.out_proj.weight | model.layers.20.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 278 | model.language_model.layers.20.mlp.down_proj.weight | model.layers.20.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 279 | model.language_model.layers.20.mlp.gate_proj.weight | model.layers.20.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 280 | model.language_model.layers.20.mlp.up_proj.weight | model.layers.20.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 281 | model.language_model.layers.20.post_attention_layernorm.weight | model.layers.20.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 282 | model.language_model.layers.21.input_layernorm.weight | model.layers.21.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 283 | model.language_model.layers.21.linear_attn.A_log | model.layers.21.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 284 | model.language_model.layers.21.linear_attn.conv1d.weight | model.layers.21.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 285 | model.language_model.layers.21.linear_attn.dt_bias | model.layers.21.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 286 | model.language_model.layers.21.linear_attn.in_proj_a.weight | model.layers.21.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 287 | model.language_model.layers.21.linear_attn.in_proj_b.weight | model.layers.21.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 288 | model.language_model.layers.21.linear_attn.in_proj_qkv.weight | model.layers.21.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 289 | model.language_model.layers.21.linear_attn.in_proj_z.weight | model.layers.21.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 290 | model.language_model.layers.21.linear_attn.norm.weight | model.layers.21.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 291 | model.language_model.layers.21.linear_attn.out_proj.weight | model.layers.21.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 292 | model.language_model.layers.21.mlp.down_proj.weight | model.layers.21.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 293 | model.language_model.layers.21.mlp.gate_proj.weight | model.layers.21.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 294 | model.language_model.layers.21.mlp.up_proj.weight | model.layers.21.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 295 | model.language_model.layers.21.post_attention_layernorm.weight | model.layers.21.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 296 | model.language_model.layers.22.input_layernorm.weight | model.layers.22.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 297 | model.language_model.layers.22.linear_attn.A_log | model.layers.22.linear_attn.ssm_a | 16 | 16 | F32 | F32 | FP32 | FP32 | GGUF holds -exp(A_log) |
| 298 | model.language_model.layers.22.linear_attn.conv1d.weight | model.layers.22.linear_attn.ssm_conv1d.weight | 6144x1x4 | 24576 | BF16 | F32 | BF16 | BF16 | stored [TAPS 4][6144] |
| 299 | model.language_model.layers.22.linear_attn.dt_bias | model.layers.22.linear_attn.ssm_dt.bias | 16 | 16 | BF16 | F32 | FP32 | FP32 |  |
| 300 | model.language_model.layers.22.linear_attn.in_proj_a.weight | model.layers.22.linear_attn.ssm_alpha_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 301 | model.language_model.layers.22.linear_attn.in_proj_b.weight | model.layers.22.linear_attn.ssm_beta_proj.weight | 16x2048 | 32768 | BF16 | Q8_0 | BF16 | BF16 | stored transposed [D][16]; dequantize Q8_0 -> BF16 |
| 302 | model.language_model.layers.22.linear_attn.in_proj_qkv.weight | model.layers.22.linear_attn.qkv_proj.weight | 6144x2048 | 12582912 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 303 | model.language_model.layers.22.linear_attn.in_proj_z.weight | model.layers.22.self_attn.gate_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K | z (gate of the gated norm) |
| 304 | model.language_model.layers.22.linear_attn.norm.weight | model.layers.22.linear_attn.ssm_norm.weight | 128 | 128 | F32 | F32 | BF16 | BF16 | w as is (no 1 +) |
| 305 | model.language_model.layers.22.linear_attn.out_proj.weight | model.layers.22.linear_attn.ssm_out_proj.weight | 2048x2048 | 4194304 | BF16 | Q5_K | Q4_K | Q4_K | re-quantize Q5_K -> Q4_K |
| 306 | model.language_model.layers.22.mlp.down_proj.weight | model.layers.22.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 307 | model.language_model.layers.22.mlp.gate_proj.weight | model.layers.22.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 308 | model.language_model.layers.22.mlp.up_proj.weight | model.layers.22.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 309 | model.language_model.layers.22.post_attention_layernorm.weight | model.layers.22.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 310 | model.language_model.layers.23.input_layernorm.weight | model.layers.23.input_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 311 | model.language_model.layers.23.mlp.down_proj.weight | model.layers.23.mlp.down_proj.weight | 2048x6144 | 12582912 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 312 | model.language_model.layers.23.mlp.gate_proj.weight | model.layers.23.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | gate rows of the GLU panels (32 gate | 32 up) |
| 313 | model.language_model.layers.23.mlp.up_proj.weight | model.layers.23.mlp.gate_up_proj.weight | 6144x2048 | 12582912 | BF16 | Q4_K | Q4_K | Q4_K | up rows of the GLU panels (32 gate | 32 up) |
| 314 | model.language_model.layers.23.post_attention_layernorm.weight | model.layers.23.post_attention_layernorm.weight | 2048 | 2048 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 315 | model.language_model.layers.23.self_attn.k_norm.weight | model.layers.23.self_attn.k_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 316 | model.language_model.layers.23.self_attn.k_proj.weight | model.layers.23.self_attn.k_proj.weight | 512x2048 | 1048576 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 317 | model.language_model.layers.23.self_attn.o_proj.weight | model.layers.23.self_attn.o_proj.weight | 2048x2048 | 4194304 | BF16 | Q4_K | Q4_K | Q4_K |  |
| 318 | model.language_model.layers.23.self_attn.q_norm.weight | model.layers.23.self_attn.q_norm.weight | 256 | 256 | BF16 | F32 | BF16 | BF16 | 1 + w in GGUF |
| 319 | model.language_model.layers.23.self_attn.q_proj.weight | model.layers.23.self_attn.q_proj.weight | 4096x2048 | 8388608 | BF16 | Q4_K | Q4_K | Q4_K | rows reordered to [q 8x256 | gate 8x256] |
| 320 | model.language_model.layers.23.self_attn.v_proj.weight | model.layers.23.self_attn.v_proj.weight | 512x2048 | 1048576 | BF16 | Q6_K | Q4_K | Q4_K | re-quantize Q6_K -> Q4_K |
| 321 | mtp.fc.weight | - | 2048x4096 | 8388608 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 322 | mtp.norm.weight | - | 2048 | 2048 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 323 | mtp.pre_fc_norm_embedding.weight | - | 2048 | 2048 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 324 | mtp.pre_fc_norm_hidden.weight | - | 2048 | 2048 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 325 | mtp.layers.0.input_layernorm.weight | - | 2048 | 2048 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 326 | mtp.layers.0.mlp.down_proj.weight | - | 2048x6144 | 12582912 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 327 | mtp.layers.0.mlp.gate_proj.weight | - | 6144x2048 | 12582912 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 328 | mtp.layers.0.mlp.up_proj.weight | - | 6144x2048 | 12582912 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 329 | mtp.layers.0.post_attention_layernorm.weight | - | 2048 | 2048 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 330 | mtp.layers.0.self_attn.k_norm.weight | - | 256 | 256 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 331 | mtp.layers.0.self_attn.k_proj.weight | - | 512x2048 | 1048576 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 332 | mtp.layers.0.self_attn.o_proj.weight | - | 2048x2048 | 4194304 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 333 | mtp.layers.0.self_attn.q_norm.weight | - | 256 | 256 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 334 | mtp.layers.0.self_attn.q_proj.weight | - | 4096x2048 | 8388608 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 335 | mtp.layers.0.self_attn.v_proj.weight | - | 512x2048 | 1048576 | BF16 | - | skip | skip | MTP head: not used (no speculative decoding) |
| 336 | model.visual.merger.linear_fc1.bias | model.visual.merger.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 337 | model.visual.merger.linear_fc1.weight | model.visual.merger.linear_fc1.weight | 4096x4096 | 16777216 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 338 | model.visual.merger.linear_fc2.bias | model.visual.merger.linear_fc2.bias | 2048 | 2048 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 339 | model.visual.merger.linear_fc2.weight | model.visual.merger.linear_fc2.weight | 2048x4096 | 8388608 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 340 | model.visual.merger.norm.bias | model.visual.merger.norm.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 341 | model.visual.merger.norm.weight | model.visual.merger.norm.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 342 | model.visual.patch_embed.proj.bias | model.visual.patch_embed.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 343 | model.visual.patch_embed.proj.weight | model.visual.patch_embed.proj.weight | 1024x3x2x16x16 | 1572864 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 344 | model.visual.pos_embed.weight | model.visual.pos_embed.weight | 2304x1024 | 2359296 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 345 | model.visual.blocks.0.attn.proj.bias | model.visual.blocks.0.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 346 | model.visual.blocks.0.attn.proj.weight | model.visual.blocks.0.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 347 | model.visual.blocks.0.attn.qkv.bias | model.visual.blocks.0.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 348 | model.visual.blocks.0.attn.qkv.weight | model.visual.blocks.0.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 349 | model.visual.blocks.0.mlp.linear_fc1.bias | model.visual.blocks.0.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 350 | model.visual.blocks.0.mlp.linear_fc1.weight | model.visual.blocks.0.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 351 | model.visual.blocks.0.mlp.linear_fc2.bias | model.visual.blocks.0.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 352 | model.visual.blocks.0.mlp.linear_fc2.weight | model.visual.blocks.0.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 353 | model.visual.blocks.0.norm1.bias | model.visual.blocks.0.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 354 | model.visual.blocks.0.norm1.weight | model.visual.blocks.0.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 355 | model.visual.blocks.0.norm2.bias | model.visual.blocks.0.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 356 | model.visual.blocks.0.norm2.weight | model.visual.blocks.0.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 357 | model.visual.blocks.1.attn.proj.bias | model.visual.blocks.1.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 358 | model.visual.blocks.1.attn.proj.weight | model.visual.blocks.1.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 359 | model.visual.blocks.1.attn.qkv.bias | model.visual.blocks.1.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 360 | model.visual.blocks.1.attn.qkv.weight | model.visual.blocks.1.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 361 | model.visual.blocks.1.mlp.linear_fc1.bias | model.visual.blocks.1.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 362 | model.visual.blocks.1.mlp.linear_fc1.weight | model.visual.blocks.1.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 363 | model.visual.blocks.1.mlp.linear_fc2.bias | model.visual.blocks.1.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 364 | model.visual.blocks.1.mlp.linear_fc2.weight | model.visual.blocks.1.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 365 | model.visual.blocks.1.norm1.bias | model.visual.blocks.1.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 366 | model.visual.blocks.1.norm1.weight | model.visual.blocks.1.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 367 | model.visual.blocks.1.norm2.bias | model.visual.blocks.1.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 368 | model.visual.blocks.1.norm2.weight | model.visual.blocks.1.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 369 | model.visual.blocks.2.attn.proj.bias | model.visual.blocks.2.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 370 | model.visual.blocks.2.attn.proj.weight | model.visual.blocks.2.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 371 | model.visual.blocks.2.attn.qkv.bias | model.visual.blocks.2.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 372 | model.visual.blocks.2.attn.qkv.weight | model.visual.blocks.2.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 373 | model.visual.blocks.2.mlp.linear_fc1.bias | model.visual.blocks.2.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 374 | model.visual.blocks.2.mlp.linear_fc1.weight | model.visual.blocks.2.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 375 | model.visual.blocks.2.mlp.linear_fc2.bias | model.visual.blocks.2.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 376 | model.visual.blocks.2.mlp.linear_fc2.weight | model.visual.blocks.2.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 377 | model.visual.blocks.2.norm1.bias | model.visual.blocks.2.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 378 | model.visual.blocks.2.norm1.weight | model.visual.blocks.2.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 379 | model.visual.blocks.2.norm2.bias | model.visual.blocks.2.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 380 | model.visual.blocks.2.norm2.weight | model.visual.blocks.2.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 381 | model.visual.blocks.3.attn.proj.bias | model.visual.blocks.3.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 382 | model.visual.blocks.3.attn.proj.weight | model.visual.blocks.3.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 383 | model.visual.blocks.3.attn.qkv.bias | model.visual.blocks.3.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 384 | model.visual.blocks.3.attn.qkv.weight | model.visual.blocks.3.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 385 | model.visual.blocks.3.mlp.linear_fc1.bias | model.visual.blocks.3.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 386 | model.visual.blocks.3.mlp.linear_fc1.weight | model.visual.blocks.3.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 387 | model.visual.blocks.3.mlp.linear_fc2.bias | model.visual.blocks.3.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 388 | model.visual.blocks.3.mlp.linear_fc2.weight | model.visual.blocks.3.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 389 | model.visual.blocks.3.norm1.bias | model.visual.blocks.3.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 390 | model.visual.blocks.3.norm1.weight | model.visual.blocks.3.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 391 | model.visual.blocks.3.norm2.bias | model.visual.blocks.3.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 392 | model.visual.blocks.3.norm2.weight | model.visual.blocks.3.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 393 | model.visual.blocks.4.attn.proj.bias | model.visual.blocks.4.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 394 | model.visual.blocks.4.attn.proj.weight | model.visual.blocks.4.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 395 | model.visual.blocks.4.attn.qkv.bias | model.visual.blocks.4.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 396 | model.visual.blocks.4.attn.qkv.weight | model.visual.blocks.4.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 397 | model.visual.blocks.4.mlp.linear_fc1.bias | model.visual.blocks.4.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 398 | model.visual.blocks.4.mlp.linear_fc1.weight | model.visual.blocks.4.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 399 | model.visual.blocks.4.mlp.linear_fc2.bias | model.visual.blocks.4.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 400 | model.visual.blocks.4.mlp.linear_fc2.weight | model.visual.blocks.4.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 401 | model.visual.blocks.4.norm1.bias | model.visual.blocks.4.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 402 | model.visual.blocks.4.norm1.weight | model.visual.blocks.4.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 403 | model.visual.blocks.4.norm2.bias | model.visual.blocks.4.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 404 | model.visual.blocks.4.norm2.weight | model.visual.blocks.4.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 405 | model.visual.blocks.5.attn.proj.bias | model.visual.blocks.5.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 406 | model.visual.blocks.5.attn.proj.weight | model.visual.blocks.5.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 407 | model.visual.blocks.5.attn.qkv.bias | model.visual.blocks.5.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 408 | model.visual.blocks.5.attn.qkv.weight | model.visual.blocks.5.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 409 | model.visual.blocks.5.mlp.linear_fc1.bias | model.visual.blocks.5.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 410 | model.visual.blocks.5.mlp.linear_fc1.weight | model.visual.blocks.5.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 411 | model.visual.blocks.5.mlp.linear_fc2.bias | model.visual.blocks.5.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 412 | model.visual.blocks.5.mlp.linear_fc2.weight | model.visual.blocks.5.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 413 | model.visual.blocks.5.norm1.bias | model.visual.blocks.5.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 414 | model.visual.blocks.5.norm1.weight | model.visual.blocks.5.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 415 | model.visual.blocks.5.norm2.bias | model.visual.blocks.5.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 416 | model.visual.blocks.5.norm2.weight | model.visual.blocks.5.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 417 | model.visual.blocks.6.attn.proj.bias | model.visual.blocks.6.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 418 | model.visual.blocks.6.attn.proj.weight | model.visual.blocks.6.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 419 | model.visual.blocks.6.attn.qkv.bias | model.visual.blocks.6.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 420 | model.visual.blocks.6.attn.qkv.weight | model.visual.blocks.6.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 421 | model.visual.blocks.6.mlp.linear_fc1.bias | model.visual.blocks.6.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 422 | model.visual.blocks.6.mlp.linear_fc1.weight | model.visual.blocks.6.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 423 | model.visual.blocks.6.mlp.linear_fc2.bias | model.visual.blocks.6.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 424 | model.visual.blocks.6.mlp.linear_fc2.weight | model.visual.blocks.6.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 425 | model.visual.blocks.6.norm1.bias | model.visual.blocks.6.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 426 | model.visual.blocks.6.norm1.weight | model.visual.blocks.6.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 427 | model.visual.blocks.6.norm2.bias | model.visual.blocks.6.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 428 | model.visual.blocks.6.norm2.weight | model.visual.blocks.6.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 429 | model.visual.blocks.7.attn.proj.bias | model.visual.blocks.7.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 430 | model.visual.blocks.7.attn.proj.weight | model.visual.blocks.7.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 431 | model.visual.blocks.7.attn.qkv.bias | model.visual.blocks.7.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 432 | model.visual.blocks.7.attn.qkv.weight | model.visual.blocks.7.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 433 | model.visual.blocks.7.mlp.linear_fc1.bias | model.visual.blocks.7.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 434 | model.visual.blocks.7.mlp.linear_fc1.weight | model.visual.blocks.7.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 435 | model.visual.blocks.7.mlp.linear_fc2.bias | model.visual.blocks.7.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 436 | model.visual.blocks.7.mlp.linear_fc2.weight | model.visual.blocks.7.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 437 | model.visual.blocks.7.norm1.bias | model.visual.blocks.7.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 438 | model.visual.blocks.7.norm1.weight | model.visual.blocks.7.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 439 | model.visual.blocks.7.norm2.bias | model.visual.blocks.7.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 440 | model.visual.blocks.7.norm2.weight | model.visual.blocks.7.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 441 | model.visual.blocks.8.attn.proj.bias | model.visual.blocks.8.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 442 | model.visual.blocks.8.attn.proj.weight | model.visual.blocks.8.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 443 | model.visual.blocks.8.attn.qkv.bias | model.visual.blocks.8.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 444 | model.visual.blocks.8.attn.qkv.weight | model.visual.blocks.8.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 445 | model.visual.blocks.8.mlp.linear_fc1.bias | model.visual.blocks.8.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 446 | model.visual.blocks.8.mlp.linear_fc1.weight | model.visual.blocks.8.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 447 | model.visual.blocks.8.mlp.linear_fc2.bias | model.visual.blocks.8.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 448 | model.visual.blocks.8.mlp.linear_fc2.weight | model.visual.blocks.8.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 449 | model.visual.blocks.8.norm1.bias | model.visual.blocks.8.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 450 | model.visual.blocks.8.norm1.weight | model.visual.blocks.8.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 451 | model.visual.blocks.8.norm2.bias | model.visual.blocks.8.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 452 | model.visual.blocks.8.norm2.weight | model.visual.blocks.8.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 453 | model.visual.blocks.9.attn.proj.bias | model.visual.blocks.9.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 454 | model.visual.blocks.9.attn.proj.weight | model.visual.blocks.9.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 455 | model.visual.blocks.9.attn.qkv.bias | model.visual.blocks.9.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 456 | model.visual.blocks.9.attn.qkv.weight | model.visual.blocks.9.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 457 | model.visual.blocks.9.mlp.linear_fc1.bias | model.visual.blocks.9.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 458 | model.visual.blocks.9.mlp.linear_fc1.weight | model.visual.blocks.9.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 459 | model.visual.blocks.9.mlp.linear_fc2.bias | model.visual.blocks.9.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 460 | model.visual.blocks.9.mlp.linear_fc2.weight | model.visual.blocks.9.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 461 | model.visual.blocks.9.norm1.bias | model.visual.blocks.9.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 462 | model.visual.blocks.9.norm1.weight | model.visual.blocks.9.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 463 | model.visual.blocks.9.norm2.bias | model.visual.blocks.9.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 464 | model.visual.blocks.9.norm2.weight | model.visual.blocks.9.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 465 | model.visual.blocks.10.attn.proj.bias | model.visual.blocks.10.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 466 | model.visual.blocks.10.attn.proj.weight | model.visual.blocks.10.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 467 | model.visual.blocks.10.attn.qkv.bias | model.visual.blocks.10.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 468 | model.visual.blocks.10.attn.qkv.weight | model.visual.blocks.10.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 469 | model.visual.blocks.10.mlp.linear_fc1.bias | model.visual.blocks.10.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 470 | model.visual.blocks.10.mlp.linear_fc1.weight | model.visual.blocks.10.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 471 | model.visual.blocks.10.mlp.linear_fc2.bias | model.visual.blocks.10.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 472 | model.visual.blocks.10.mlp.linear_fc2.weight | model.visual.blocks.10.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 473 | model.visual.blocks.10.norm1.bias | model.visual.blocks.10.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 474 | model.visual.blocks.10.norm1.weight | model.visual.blocks.10.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 475 | model.visual.blocks.10.norm2.bias | model.visual.blocks.10.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 476 | model.visual.blocks.10.norm2.weight | model.visual.blocks.10.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 477 | model.visual.blocks.11.attn.proj.bias | model.visual.blocks.11.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 478 | model.visual.blocks.11.attn.proj.weight | model.visual.blocks.11.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 479 | model.visual.blocks.11.attn.qkv.bias | model.visual.blocks.11.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 480 | model.visual.blocks.11.attn.qkv.weight | model.visual.blocks.11.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 481 | model.visual.blocks.11.mlp.linear_fc1.bias | model.visual.blocks.11.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 482 | model.visual.blocks.11.mlp.linear_fc1.weight | model.visual.blocks.11.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 483 | model.visual.blocks.11.mlp.linear_fc2.bias | model.visual.blocks.11.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 484 | model.visual.blocks.11.mlp.linear_fc2.weight | model.visual.blocks.11.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 485 | model.visual.blocks.11.norm1.bias | model.visual.blocks.11.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 486 | model.visual.blocks.11.norm1.weight | model.visual.blocks.11.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 487 | model.visual.blocks.11.norm2.bias | model.visual.blocks.11.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 488 | model.visual.blocks.11.norm2.weight | model.visual.blocks.11.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 489 | model.visual.blocks.12.attn.proj.bias | model.visual.blocks.12.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 490 | model.visual.blocks.12.attn.proj.weight | model.visual.blocks.12.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 491 | model.visual.blocks.12.attn.qkv.bias | model.visual.blocks.12.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 492 | model.visual.blocks.12.attn.qkv.weight | model.visual.blocks.12.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 493 | model.visual.blocks.12.mlp.linear_fc1.bias | model.visual.blocks.12.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 494 | model.visual.blocks.12.mlp.linear_fc1.weight | model.visual.blocks.12.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 495 | model.visual.blocks.12.mlp.linear_fc2.bias | model.visual.blocks.12.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 496 | model.visual.blocks.12.mlp.linear_fc2.weight | model.visual.blocks.12.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 497 | model.visual.blocks.12.norm1.bias | model.visual.blocks.12.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 498 | model.visual.blocks.12.norm1.weight | model.visual.blocks.12.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 499 | model.visual.blocks.12.norm2.bias | model.visual.blocks.12.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 500 | model.visual.blocks.12.norm2.weight | model.visual.blocks.12.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 501 | model.visual.blocks.13.attn.proj.bias | model.visual.blocks.13.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 502 | model.visual.blocks.13.attn.proj.weight | model.visual.blocks.13.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 503 | model.visual.blocks.13.attn.qkv.bias | model.visual.blocks.13.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 504 | model.visual.blocks.13.attn.qkv.weight | model.visual.blocks.13.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 505 | model.visual.blocks.13.mlp.linear_fc1.bias | model.visual.blocks.13.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 506 | model.visual.blocks.13.mlp.linear_fc1.weight | model.visual.blocks.13.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 507 | model.visual.blocks.13.mlp.linear_fc2.bias | model.visual.blocks.13.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 508 | model.visual.blocks.13.mlp.linear_fc2.weight | model.visual.blocks.13.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 509 | model.visual.blocks.13.norm1.bias | model.visual.blocks.13.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 510 | model.visual.blocks.13.norm1.weight | model.visual.blocks.13.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 511 | model.visual.blocks.13.norm2.bias | model.visual.blocks.13.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 512 | model.visual.blocks.13.norm2.weight | model.visual.blocks.13.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 513 | model.visual.blocks.14.attn.proj.bias | model.visual.blocks.14.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 514 | model.visual.blocks.14.attn.proj.weight | model.visual.blocks.14.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 515 | model.visual.blocks.14.attn.qkv.bias | model.visual.blocks.14.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 516 | model.visual.blocks.14.attn.qkv.weight | model.visual.blocks.14.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 517 | model.visual.blocks.14.mlp.linear_fc1.bias | model.visual.blocks.14.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 518 | model.visual.blocks.14.mlp.linear_fc1.weight | model.visual.blocks.14.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 519 | model.visual.blocks.14.mlp.linear_fc2.bias | model.visual.blocks.14.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 520 | model.visual.blocks.14.mlp.linear_fc2.weight | model.visual.blocks.14.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 521 | model.visual.blocks.14.norm1.bias | model.visual.blocks.14.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 522 | model.visual.blocks.14.norm1.weight | model.visual.blocks.14.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 523 | model.visual.blocks.14.norm2.bias | model.visual.blocks.14.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 524 | model.visual.blocks.14.norm2.weight | model.visual.blocks.14.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 525 | model.visual.blocks.15.attn.proj.bias | model.visual.blocks.15.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 526 | model.visual.blocks.15.attn.proj.weight | model.visual.blocks.15.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 527 | model.visual.blocks.15.attn.qkv.bias | model.visual.blocks.15.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 528 | model.visual.blocks.15.attn.qkv.weight | model.visual.blocks.15.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 529 | model.visual.blocks.15.mlp.linear_fc1.bias | model.visual.blocks.15.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 530 | model.visual.blocks.15.mlp.linear_fc1.weight | model.visual.blocks.15.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 531 | model.visual.blocks.15.mlp.linear_fc2.bias | model.visual.blocks.15.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 532 | model.visual.blocks.15.mlp.linear_fc2.weight | model.visual.blocks.15.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 533 | model.visual.blocks.15.norm1.bias | model.visual.blocks.15.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 534 | model.visual.blocks.15.norm1.weight | model.visual.blocks.15.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 535 | model.visual.blocks.15.norm2.bias | model.visual.blocks.15.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 536 | model.visual.blocks.15.norm2.weight | model.visual.blocks.15.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 537 | model.visual.blocks.16.attn.proj.bias | model.visual.blocks.16.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 538 | model.visual.blocks.16.attn.proj.weight | model.visual.blocks.16.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 539 | model.visual.blocks.16.attn.qkv.bias | model.visual.blocks.16.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 540 | model.visual.blocks.16.attn.qkv.weight | model.visual.blocks.16.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 541 | model.visual.blocks.16.mlp.linear_fc1.bias | model.visual.blocks.16.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 542 | model.visual.blocks.16.mlp.linear_fc1.weight | model.visual.blocks.16.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 543 | model.visual.blocks.16.mlp.linear_fc2.bias | model.visual.blocks.16.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 544 | model.visual.blocks.16.mlp.linear_fc2.weight | model.visual.blocks.16.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 545 | model.visual.blocks.16.norm1.bias | model.visual.blocks.16.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 546 | model.visual.blocks.16.norm1.weight | model.visual.blocks.16.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 547 | model.visual.blocks.16.norm2.bias | model.visual.blocks.16.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 548 | model.visual.blocks.16.norm2.weight | model.visual.blocks.16.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 549 | model.visual.blocks.17.attn.proj.bias | model.visual.blocks.17.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 550 | model.visual.blocks.17.attn.proj.weight | model.visual.blocks.17.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 551 | model.visual.blocks.17.attn.qkv.bias | model.visual.blocks.17.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 552 | model.visual.blocks.17.attn.qkv.weight | model.visual.blocks.17.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 553 | model.visual.blocks.17.mlp.linear_fc1.bias | model.visual.blocks.17.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 554 | model.visual.blocks.17.mlp.linear_fc1.weight | model.visual.blocks.17.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 555 | model.visual.blocks.17.mlp.linear_fc2.bias | model.visual.blocks.17.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 556 | model.visual.blocks.17.mlp.linear_fc2.weight | model.visual.blocks.17.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 557 | model.visual.blocks.17.norm1.bias | model.visual.blocks.17.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 558 | model.visual.blocks.17.norm1.weight | model.visual.blocks.17.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 559 | model.visual.blocks.17.norm2.bias | model.visual.blocks.17.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 560 | model.visual.blocks.17.norm2.weight | model.visual.blocks.17.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 561 | model.visual.blocks.18.attn.proj.bias | model.visual.blocks.18.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 562 | model.visual.blocks.18.attn.proj.weight | model.visual.blocks.18.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 563 | model.visual.blocks.18.attn.qkv.bias | model.visual.blocks.18.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 564 | model.visual.blocks.18.attn.qkv.weight | model.visual.blocks.18.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 565 | model.visual.blocks.18.mlp.linear_fc1.bias | model.visual.blocks.18.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 566 | model.visual.blocks.18.mlp.linear_fc1.weight | model.visual.blocks.18.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 567 | model.visual.blocks.18.mlp.linear_fc2.bias | model.visual.blocks.18.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 568 | model.visual.blocks.18.mlp.linear_fc2.weight | model.visual.blocks.18.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 569 | model.visual.blocks.18.norm1.bias | model.visual.blocks.18.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 570 | model.visual.blocks.18.norm1.weight | model.visual.blocks.18.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 571 | model.visual.blocks.18.norm2.bias | model.visual.blocks.18.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 572 | model.visual.blocks.18.norm2.weight | model.visual.blocks.18.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 573 | model.visual.blocks.19.attn.proj.bias | model.visual.blocks.19.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 574 | model.visual.blocks.19.attn.proj.weight | model.visual.blocks.19.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 575 | model.visual.blocks.19.attn.qkv.bias | model.visual.blocks.19.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 576 | model.visual.blocks.19.attn.qkv.weight | model.visual.blocks.19.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 577 | model.visual.blocks.19.mlp.linear_fc1.bias | model.visual.blocks.19.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 578 | model.visual.blocks.19.mlp.linear_fc1.weight | model.visual.blocks.19.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 579 | model.visual.blocks.19.mlp.linear_fc2.bias | model.visual.blocks.19.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 580 | model.visual.blocks.19.mlp.linear_fc2.weight | model.visual.blocks.19.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 581 | model.visual.blocks.19.norm1.bias | model.visual.blocks.19.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 582 | model.visual.blocks.19.norm1.weight | model.visual.blocks.19.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 583 | model.visual.blocks.19.norm2.bias | model.visual.blocks.19.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 584 | model.visual.blocks.19.norm2.weight | model.visual.blocks.19.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 585 | model.visual.blocks.20.attn.proj.bias | model.visual.blocks.20.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 586 | model.visual.blocks.20.attn.proj.weight | model.visual.blocks.20.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 587 | model.visual.blocks.20.attn.qkv.bias | model.visual.blocks.20.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 588 | model.visual.blocks.20.attn.qkv.weight | model.visual.blocks.20.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 589 | model.visual.blocks.20.mlp.linear_fc1.bias | model.visual.blocks.20.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 590 | model.visual.blocks.20.mlp.linear_fc1.weight | model.visual.blocks.20.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 591 | model.visual.blocks.20.mlp.linear_fc2.bias | model.visual.blocks.20.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 592 | model.visual.blocks.20.mlp.linear_fc2.weight | model.visual.blocks.20.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 593 | model.visual.blocks.20.norm1.bias | model.visual.blocks.20.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 594 | model.visual.blocks.20.norm1.weight | model.visual.blocks.20.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 595 | model.visual.blocks.20.norm2.bias | model.visual.blocks.20.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 596 | model.visual.blocks.20.norm2.weight | model.visual.blocks.20.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 597 | model.visual.blocks.21.attn.proj.bias | model.visual.blocks.21.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 598 | model.visual.blocks.21.attn.proj.weight | model.visual.blocks.21.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 599 | model.visual.blocks.21.attn.qkv.bias | model.visual.blocks.21.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 600 | model.visual.blocks.21.attn.qkv.weight | model.visual.blocks.21.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 601 | model.visual.blocks.21.mlp.linear_fc1.bias | model.visual.blocks.21.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 602 | model.visual.blocks.21.mlp.linear_fc1.weight | model.visual.blocks.21.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 603 | model.visual.blocks.21.mlp.linear_fc2.bias | model.visual.blocks.21.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 604 | model.visual.blocks.21.mlp.linear_fc2.weight | model.visual.blocks.21.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 605 | model.visual.blocks.21.norm1.bias | model.visual.blocks.21.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 606 | model.visual.blocks.21.norm1.weight | model.visual.blocks.21.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 607 | model.visual.blocks.21.norm2.bias | model.visual.blocks.21.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 608 | model.visual.blocks.21.norm2.weight | model.visual.blocks.21.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 609 | model.visual.blocks.22.attn.proj.bias | model.visual.blocks.22.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 610 | model.visual.blocks.22.attn.proj.weight | model.visual.blocks.22.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 611 | model.visual.blocks.22.attn.qkv.bias | model.visual.blocks.22.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 612 | model.visual.blocks.22.attn.qkv.weight | model.visual.blocks.22.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 613 | model.visual.blocks.22.mlp.linear_fc1.bias | model.visual.blocks.22.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 614 | model.visual.blocks.22.mlp.linear_fc1.weight | model.visual.blocks.22.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 615 | model.visual.blocks.22.mlp.linear_fc2.bias | model.visual.blocks.22.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 616 | model.visual.blocks.22.mlp.linear_fc2.weight | model.visual.blocks.22.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 617 | model.visual.blocks.22.norm1.bias | model.visual.blocks.22.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 618 | model.visual.blocks.22.norm1.weight | model.visual.blocks.22.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 619 | model.visual.blocks.22.norm2.bias | model.visual.blocks.22.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 620 | model.visual.blocks.22.norm2.weight | model.visual.blocks.22.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 621 | model.visual.blocks.23.attn.proj.bias | model.visual.blocks.23.attn.proj.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 622 | model.visual.blocks.23.attn.proj.weight | model.visual.blocks.23.attn.proj.weight | 1024x1024 | 1048576 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 623 | model.visual.blocks.23.attn.qkv.bias | model.visual.blocks.23.attn.qkv.bias | 3072 | 3072 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 624 | model.visual.blocks.23.attn.qkv.weight | model.visual.blocks.23.attn.qkv.weight | 3072x1024 | 3145728 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 625 | model.visual.blocks.23.mlp.linear_fc1.bias | model.visual.blocks.23.mlp.linear_fc1.bias | 4096 | 4096 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 626 | model.visual.blocks.23.mlp.linear_fc1.weight | model.visual.blocks.23.mlp.linear_fc1.weight | 4096x1024 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 627 | model.visual.blocks.23.mlp.linear_fc2.bias | model.visual.blocks.23.mlp.linear_fc2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 628 | model.visual.blocks.23.mlp.linear_fc2.weight | model.visual.blocks.23.mlp.linear_fc2.weight | 1024x4096 | 4194304 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 629 | model.visual.blocks.23.norm1.bias | model.visual.blocks.23.norm1.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 630 | model.visual.blocks.23.norm1.weight | model.visual.blocks.23.norm1.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 631 | model.visual.blocks.23.norm2.bias | model.visual.blocks.23.norm2.bias | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| 632 | model.visual.blocks.23.norm2.weight | model.visual.blocks.23.norm2.weight | 1024 | 1024 | BF16 | - | BF16 | BF16 | vision tower, from the HF checkpoint |
| D1 | (tied: model.language_model.embed_tokens.weight) | lm_head.weight | 248320x2048 | 508559360 | - | Q6_K (token_embd) | Q4_K | Q4_K | derived, not a checkpoint tensor: re-quantize token_embd Q6_K -> Q4_K |
