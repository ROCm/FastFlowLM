<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Weights: qwen3_5_2b_r2

> Every tensor of model.q4nx / vision_weight.q4nx: name, precision, shape, layout, transform (the converter's contract). Made by the workflow run qwen3_5_2b_r2, 2026-11-12; published with the engine.

Layout: aie4 `model.q4nx` (text) and `vision_weight.q4nx` (vision tower). Q4_K tensors are 64-row x
256-k chunks of 9472 B (`FLM_Q4NX_Converter/q4nx/aie_next.py` header); rows = output dim M, cols = input dim
K; matrix order [M/64][K/256] chunks. bf16 / fp32 tensors are row-major in the shape given.
Precisions: `precision.md` (status approved). GGUF: `qwen3.5-2b-q4-k-m.gguf`
(arch qwen35; no vision tensors). Shapes are [rows x cols] as the engine sees them.
q4nx names follow `FLM_Q4NX_Converter/configs/qwen3.5_2b.json` `name_map`; new names are marked (new).

## Global tensors

| HF name | GGUF name | q4nx name | shape [M x K] | precision (from precision.md) | transform |
|---|---|---|---|---|---|
| model.language_model.embed_tokens.weight | token_embd.weight (Q6_K) | model.embed_tokens.weight | 248320 x 2048 | Q6_K | none: ggml Q6_K blocks copied as is (210 B per 256 values, row-major, 8 blocks a row); host-only |
| model.language_model.norm.weight | output_norm.weight (F32) | model.norm.weight | 2048 | BF16 | GGUF has 1 + w; fp32 -> bf16 RNE |
| (tied: embed_tokens) | token_embd.weight (Q6_K) | lm_head.weight | 248320 x 2048 | Q4_K | dequantize token_embd to fp32, quantize to Q4_K (ggml `quantize_row_q4_K_ref`), chunk layout |

## Per layer, kind linear (layers 0 1 2 4 5 6 8 9 10 12 13 14 16 17 18 20 21 22), `{bid}` = layer index

| HF name | GGUF name | q4nx name | shape | precision | layers | transform |
|---|---|---|---|---|---|---|
| model.language_model.layers.{bid}.input_layernorm.weight | blk.{bid}.attn_norm.weight | model.layers.{bid}.input_layernorm.weight | 2048 | BF16 | all linear | GGUF 1 + w; F32 -> bf16 |
| ...post_attention_layernorm.weight | blk.{bid}.post_attention_norm.weight | model.layers.{bid}.post_attention_layernorm.weight | 2048 | BF16 | all linear | GGUF 1 + w; F32 -> bf16 |
| ...linear_attn.in_proj_qkv.weight | blk.{bid}.attn_qkv.weight (Q5_K) | model.layers.{bid}.linear_attn.qkv_proj.weight | 6144 x 2048, rows [q 16x128 \| k 16x128 \| v 16x128] | Q4_K | all linear | re-quantize Q5_K -> Q4_K (T2); V-head order T5 (identity) |
| ...linear_attn.in_proj_z.weight | blk.{bid}.attn_gate.weight (Q4_K) | model.layers.{bid}.self_attn.gate_proj.weight | 2048 x 2048 | Q4_K | all linear | chunk layout (T1); T5 identity |
| ...linear_attn.in_proj_a.weight | blk.{bid}.ssm_alpha.weight (Q8_0) | model.layers.{bid}.linear_attn.ssm_alpha_proj.weight | 2048 x 16 (stored transposed: [D k][16 h]) | BF16 | all linear | dequantize Q8_0 -> fp32 -> bf16 RNE (T3); transpose |
| ...linear_attn.in_proj_b.weight | blk.{bid}.ssm_beta.weight (Q8_0) | model.layers.{bid}.linear_attn.ssm_beta_proj.weight | 2048 x 16 (transposed) | BF16 | all linear | as alpha |
| ...linear_attn.A_log | blk.{bid}.ssm_a (F32) | model.layers.{bid}.linear_attn.ssm_a | 16 | FP32 | all linear | GGUF holds -exp(A_log): copy |
| ...linear_attn.dt_bias | blk.{bid}.ssm_dt.bias (F32) | model.layers.{bid}.linear_attn.ssm_dt.bias | 16 | FP32 | all linear | copy |
| ...linear_attn.conv1d.weight | blk.{bid}.ssm_conv1d.weight (F32, ne [4, 6144]) | model.layers.{bid}.linear_attn.ssm_conv1d.weight | 4 x 6144 ([TAPS][channel]) | BF16 | all linear | transpose [6144][4] -> [4][6144] (row 3 = tap on the newest row); F32 -> bf16 |
| ...linear_attn.norm.weight | blk.{bid}.ssm_norm.weight (F32) | model.layers.{bid}.linear_attn.ssm_norm.weight | 128 | BF16 | all linear | w as is (no 1 +); F32 -> bf16 |
| ...linear_attn.out_proj.weight | blk.{bid}.ssm_out.weight (Q5_K) | model.layers.{bid}.linear_attn.ssm_out_proj.weight | 2048 x 2048 | Q4_K | all linear | re-quantize Q5_K -> Q4_K (T2); T5 identity |
| ...mlp.gate_proj.weight + ...mlp.up_proj.weight | blk.{bid}.ffn_gate.weight (Q4_K) + blk.{bid}.ffn_up.weight (Q4_K) | model.layers.{bid}.mlp.gate_up_proj.weight (new) | 12288 x 2048, GLU panels | Q4_K | all linear | GLU panels (T4) |
| ...mlp.down_proj.weight | blk.{bid}.ffn_down.weight (GGUF Q6_K in 0 1 2 5 8 14 17 20 21 22; Q4_K in 4 6 9 10 12 13 16 18) | model.layers.{bid}.mlp.down_proj.weight | 2048 x 6144 | Q4_K | all linear | T2 for the Q6_K layers, T1 for the others |

## Per layer, kind full attention (layers 3 7 11 15 19 23)

| HF name | GGUF name | q4nx name | shape | precision | layers | transform |
|---|---|---|---|---|---|---|
| ...input_layernorm.weight | blk.{bid}.attn_norm.weight | model.layers.{bid}.input_layernorm.weight | 2048 | BF16 | all full | GGUF 1 + w |
| ...post_attention_layernorm.weight | blk.{bid}.post_attention_norm.weight | model.layers.{bid}.post_attention_layernorm.weight | 2048 | BF16 | all full | GGUF 1 + w |
| ...self_attn.q_proj.weight | blk.{bid}.attn_q.weight (Q4_K) | model.layers.{bid}.self_attn.q_proj.weight | 4096 x 2048, rows [q h0..h7 (256 each) \| gate h0..h7] | Q4_K | all full | row reorder (T6), whole 32-row blocks, no re-quantization |
| ...self_attn.k_proj.weight | blk.{bid}.attn_k.weight (Q4_K) | model.layers.{bid}.self_attn.k_proj.weight | 512 x 2048 | Q4_K | all full | chunk layout |
| ...self_attn.v_proj.weight | blk.{bid}.attn_v.weight (GGUF Q6_K in 3 7 11 23; Q4_K in 15 19) | model.layers.{bid}.self_attn.v_proj.weight | 512 x 2048 | Q4_K | all full | T2 for the Q6_K layers, T1 for the others |
| ...self_attn.o_proj.weight | blk.{bid}.attn_output.weight (Q4_K) | model.layers.{bid}.self_attn.o_proj.weight | 2048 x 2048 | Q4_K | all full | chunk layout |
| ...self_attn.q_norm.weight | blk.{bid}.attn_q_norm.weight | model.layers.{bid}.self_attn.q_norm.weight | 256 | BF16 | all full | GGUF 1 + w |
| ...self_attn.k_norm.weight | blk.{bid}.attn_k_norm.weight | model.layers.{bid}.self_attn.k_norm.weight | 256 | BF16 | all full | GGUF 1 + w |
| ...mlp.gate_proj + up_proj | ffn_gate + ffn_up | model.layers.{bid}.mlp.gate_up_proj.weight (new) | 12288 x 2048 | Q4_K | all full | T4 |
| ...mlp.down_proj.weight | blk.{bid}.ffn_down.weight (GGUF Q6_K in 11 23; Q4_K in 3 7 15 19) | model.layers.{bid}.mlp.down_proj.weight | 2048 x 6144 | Q4_K | all full | T2 for the Q6_K layers, T1 for the others |

The engine places `q_proj`, `k_proj`, `v_proj` back to back in one weights part (rows [q | gate | k | v] = 5120);
all three are whole 64-row chunk rows, so no repacking.

## Vision tower (`vision_weight.q4nx`, all BF16, from the HF checkpoint; `{bid}` = 0..23)

Matrices are stored as vision_mm's input blocks: bf16 [N/64][K/512][64 n][512 k] (tile_k 512 = converter
`vision_MM_K`, `vision_MM_N` 64), K and N as below (all multiples of 512 / 64: no padding). Biases and norm
vectors bf16 [N]. The engine packs them with `vision_mm::pack_weights(shape, ..., tile_k = 512)` at load.

| HF name | GGUF name | q4nx name | shape [N x K] | precision | transform |
|---|---|---|---|---|---|
| model.visual.patch_embed.proj.weight | (not in GGUF) | model.visual.patch_embed.proj.weight | 1024 x 1536 | BF16 | Conv3d [1024][3][2][16][16] -> [1024][1536] (k = ((c 2 + t) 16 + ph) 16 + pw), then blocks |
| model.visual.patch_embed.proj.bias | - | model.visual.patch_embed.proj.bias | 1024 | BF16 | none |
| model.visual.pos_embed.weight | - | model.visual.pos_embed.weight | 2304 x 1024 (row-major, host) | BF16 | none (not blocked) |
| model.visual.blocks.{bid}.norm1.weight / .bias | - | same | 1024 each | BF16 | none (host LayerNorm) |
| model.visual.blocks.{bid}.attn.qkv.weight | - | same | 3072 x 1024, rows [q 16x64 \| k 16x64 \| v 16x64] | BF16 | blocks |
| model.visual.blocks.{bid}.attn.qkv.bias | - | same | 3072 | BF16 | none |
| model.visual.blocks.{bid}.attn.proj.weight | - | same | 1024 x 1024 | BF16 | blocks |
| model.visual.blocks.{bid}.attn.proj.bias | - | same | 1024 | BF16 | none |
| model.visual.blocks.{bid}.norm2.weight / .bias | - | same | 1024 each | BF16 | none |
| model.visual.blocks.{bid}.mlp.linear_fc1.weight | - | same | 4096 x 1024 | BF16 | blocks |
| model.visual.blocks.{bid}.mlp.linear_fc1.bias | - | same | 4096 | BF16 | none |
| model.visual.blocks.{bid}.mlp.linear_fc2.weight | - | same | 1024 x 4096 | BF16 | blocks |
| model.visual.blocks.{bid}.mlp.linear_fc2.bias | - | same | 1024 | BF16 | none |
| model.visual.merger.norm.weight / .bias | - | same | 1024 each | BF16 | none |
| model.visual.merger.linear_fc1.weight | - | same | 4096 x 4096 | BF16 | blocks |
| model.visual.merger.linear_fc1.bias | - | same | 4096 | BF16 | none |
| model.visual.merger.linear_fc2.weight | - | same | 2048 x 4096 | BF16 | blocks |
| model.visual.merger.linear_fc2.bias | - | same | 2048 | BF16 | none |

## Transforms

- **T1 chunk layout** (every Q4_K tensor): GGUF Q4_K blocks -> aie4 64 x 256 chunks of 9472 B, two
  32-row blocks a chunk, rows r and r + 32 in one byte (`aie_next.py projection()`); no re-quantization.
- **T2 re-quantize to Q4_K**: GGUF Q5_K / Q6_K tensors (this file: every `attn_qkv` and `ssm_out` (Q5_K), `ffn_down` of
  layers 0 1 2 5 8 11 14 17 20 21 22 23 and `attn_v` of layers 3 7 11 23 (Q6_K); the converter reads the type
  per tensor) are
  dequantized to fp32 with gguf's dequantizer and quantized with ggml's reference Q4_K quantizer (no imatrix),
  then T1. Today the converter does this for lm_head only: extend the qwen3.5 aie4 path.
- **T3 Q8_0 -> BF16**: alpha / beta GGUF Q8_0 -> fp32 (d x q) -> bf16 RNE, stored transposed [2048 k][16 h]
  (`pack_ab_w` input). The catalog qwen35 path expects them unquantized: extend it.
- **T4 GLU panels**: one tensor [12288 x 2048] of 192 panels; panel p (64 rows) = gate rows 32p..32p+31 then
  up rows 32p..32p+31 (p = 0..191); chunk (p, kc) = [gate 32-row block | up 32-row block] at k chunk kc.
  As `aie_next.py experts()` builds for experts. mvm_glu output i (0..6143) = silu(gate_i) up_i in order;
  the prefill gemm output column 64p + j = gate row 32p + j (j < 32), up row 32p + j - 32 (j >= 32).
- **T5 linear-attention V-head order**: HF grouped order (v heads 2g, 2g+1 share q/k head g). With
  16 v / 16 qk heads llama.cpp's tiled order is the same, so the converter's un-tiling is the identity
  (it may still run it).
- **T6 full-attention q_proj rows**: GGUF / HF rows per head h: [q_h 256 rows | gate_h 256 rows] ->
  q4nx [q_0 .. q_7 | gate_0 .. gate_7] (`(g p h) -> (p g h)`, p = q / gate), by whole 32-row blocks.
- **GGUF transforms already applied** (llama.cpp `Qwen3NextModel.modify_tensors`): RMSNorm weights + 1 (not
  `linear_attn.norm`), A = -exp(A_log), conv1d squeezed to [6144][4]. The converter does not undo them.

## Not converted

- `mtp.*` (15 tensors): the MTP head; no speculative decoding.
- No vision tensors are in the GGUF: the vision tower comes from `Qwen/Qwen3.5-2B` `model.safetensors`
  (bf16; range-read only `model.visual.*`, 0.67 GB).
