<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Graph: qwen3_5_2b_r2 (Qwen/Qwen3.5-2B, text + vision, aie4)

> The model graph: every node, buffer and call of the engine (contract between plan, kernel and engine). Made by the workflow run qwen3_5_2b_r2, 2026-11-12; published with the engine.

Source: transformers `qwen3_5` @ main `46b887d9705c6107cec7ed3335cd63cf93f33a23`
(`modeling_qwen3_5.py`, `configuration_qwen3_5.py`, `vision_utils.py`), config.json of Qwen/Qwen3.5-2B (main).
GGUF: `qwen3.5-2b-q4-k-m.gguf` (arch `qwen35`, text only).
Reference: `tools/reference.py` (numpy, one layer of each kind + the vision tower);
`tools/check_reference.py` checks it against transformers' classes: 33/33 PASS
(fp32 rel L2 <= 9.2e-7, bf16 <= 4.9e-3; prefill 5, decode 1, a 3-row M-RoPE chunk).
Weights: `weights.md`. Precision: `precision.md` (approved). Op usage pages: `ops/` (op configs: `op_configs/`).

## 1. Config

Text keys are under `text_config` in the HF file (flm's folder lifts them to the top, section 12).

| config.json name | value | used by |
|---|---|---|
| hidden_size | 2048 | everything (D) |
| num_hidden_layers | 24 | layer loop |
| layer_types / full_attention_interval | 4: layer l is full attention iff (l + 1) % 4 == 0 | section 2 |
| num_attention_heads | 8 | attn ops (Q_HEADS) |
| num_key_value_heads | 2 | attn ops (KV_HEADS), GROUP 4 |
| head_dim | 256 | attn ops |
| attn_output_gate | true | q_proj rows hold [q \| gate] per head |
| attention_bias | false | no biases |
| intermediate_size | 6144 | MLP (I) |
| hidden_act | silu | SwiGLU MLP, GDN conv |
| vocab_size | 248320 | embedding, lm_head, logits |
| tie_word_embeddings | true | lm_head = embed_tokens |
| rms_norm_eps | 1e-6 | every RMSNorm, gated norm |
| rope_parameters.rope_type | default (M-RoPE) | rope table |
| rope_parameters.rope_theta | 10000000 | rope table |
| rope_parameters.partial_rotary_factor | 0.25 | ROPE_DIM 64 |
| rope_parameters.mrope_section | [11, 11, 10] | rope rows of image tokens |
| rope_parameters.mrope_interleaved | true | frequency j uses (t, h, w)[j % 3] |
| linear_num_key_heads | 16 | GDN QK_HEADS |
| linear_num_value_heads | 16 | GDN V_HEADS (GROUP 1) |
| linear_key_head_dim / linear_value_head_dim | 128 / 128 | GDN DK / DV |
| linear_conv_kernel_dim | 4 | GDN TAPS |
| mamba_ssm_dtype | float32 | GDN state S fp32 |
| max_position_embeddings | 262144 | upper bound of max_length |
| mtp_num_hidden_layers | 1 | not used (MTP head skipped) |
| eos_token_id (text_config) | 248044 | flm stop ids (section 12) |
| image_token_id / vision_start_token_id / vision_end_token_id | 248056 / 248053 / 248054 | image payload placement, M-RoPE groups |
| vision_config.depth | 24 | vision blocks |
| vision_config.hidden_size | 1024 | vision (V_HID) |
| vision_config.num_heads | 16 | vision_attn HEADS (head 64) |
| vision_config.intermediate_size | 4096 | vision MLP |
| vision_config.hidden_act | gelu_pytorch_tanh | vision MLP (merger: nn.GELU, erf) |
| vision_config.patch_size / temporal_patch_size / in_channels | 16 / 2 / 3 | patch row = 1536 |
| vision_config.spatial_merge_size | 2 | merger: 4 patches -> 1 token |
| vision_config.out_hidden_size | 2048 | merger output = D |
| vision_config.num_position_embeddings | 2304 | 48 x 48 learned grid, bilinear resample |
| vision rope_theta (not in the file) | 10000 | transformers default (`default_theta`) |
| deepstack_visual_indexes | [] | none |

Derived: kv_rows = max_length + 192 rounded up to 64 (Qwen3.6 convention: attn_prefill reads up to
126 rows past pos + L4); default max_length 32768 (FLM `default_context_length`) -> kv_rows 32960.

## 2. Layer kinds

| kind | layers | what it has |
|---|---|---|
| linear (GDN) | 0 1 2 4 5 6 8 9 10 12 13 14 16 17 18 20 21 22 (18) | input RMSNorm, Gated DeltaNet (qkv + z + a/b projections, conv1d 4 taps + SiLU, gated delta rule, gated RMSNorm, out_proj), post RMSNorm, SwiGLU MLP |
| full (attention) | 3 7 11 15 19 23 (6) | input RMSNorm, q(+gate)/k/v projections, q/k RMSNorm, M-RoPE on 64 of 256 dims, causal GQA 8/2, sigmoid output gate, o_proj, post RMSNorm, SwiGLU MLP |

Spec: `is_full(l) = (l + 1) % 4 == 0` (from `full_attention_interval`; equals `layer_types`).
First layers: kLinearLayer 0, kFullLayer 3.

## 3. Buffers (the five-buffer convention)

Per layer: weights / tables / cache are that layer's BOs; activations and params are shared.
Sizes in bytes. Q4_K = `q4kc::chunk_bytes(M, K)` = M/64 x K/256 x 9472.

| buffer | parts (reserve order) | size |
|---|---|---|
| weights, linear layer | `lin_qkv` Q4_K [6144 x 2048]; `lin_z` Q4_K [2048 x 2048]; `lin_out` Q4_K [2048 x 2048]; `gate_up` Q4_K GLU panels [12288 x 2048]; `down` Q4_K [2048 x 6144]; `ab_gemm` bf16 [64][2048] (rows 0..15 alpha^T, 16..31 beta^T, 32..63 zero; made at load from q4nx alpha/beta, prefill only) | 7,274,496 + 2,424,832 + 2,424,832 + 14,548,992 + 7,274,496 + 262,144 = 34,209,792 |
| weights, full layer | `att_qkv` Q4_K [5120 x 2048] (rows [q 8x256 \| gate 8x256 \| k 2x256 \| v 2x256]: q_proj, k_proj, v_proj back to back); `att_o` Q4_K [2048 x 2048]; `gate_up`; `down` | 6,062,080 + 2,424,832 + 14,548,992 + 7,274,496 = 30,310,400 |
| weights, head (global BO) | `lm_head` Q4_K [248320 x 2048]; `final_norm` bf16 [2048] | 294,010,880 + 4,096 |
| tables, linear layer | `input_norm` bf16 [2048]; `post_norm` bf16 [2048]; `conv_w` bf16 [4][6144]; `ab_w` gdn `pack_ab_w` record [16][2064] words; `ssm_norm` bf16 [128] | 4,096 + 4,096 + 49,152 + 132,096 + 256 (each part 4 KiB aligned) |
| tables, full layer | `input_norm` bf16 [2048]; `post_norm` bf16 [2048]; `qk_norm` bf16 [q_norm 256 \| k_norm 256] | 4,096 + 4,096 + 1,024 |
| params (shared) | `pos` int32 [8] (word 0 cache row, word 1 rope_offset); `rope` bf16 [kv_rows + 2048][64] (rows >= kv_rows: per-chunk M-RoPE rows) | 32 + 128 x (kv_rows + 2048) |
| cache, linear layer | `conv_state` bf16 [3][6144]; `S` fp32 [16][4][128 k][32 v] | 36,864 + 1,048,576 |
| cache, full layer | `k` bf16 [2][kv_rows][256]; `v` bf16 [2][kv_rows][256] | 1,024 x kv_rows each (kv_rows 32960: 33,751,040) |

Activations, decode (bf16 unless noted): `xh_in` [2][2048] (input norm's [x \| h]), `xh_post` [2][2048]
(post norm's [x \| h]), `qkvz` [8192] (linear: qkv 0..6143, z 6144..8191; full: qkv [5120]), `mix` [2048]
(gdn y, or attention out [8][256]), `attn_r` [2048] (o_proj / out_proj output), `act` [6144], `mlp_r` [2048],
`xh_final` [2][2048], `logits` [248320].

Activations, prefill, for Lmax = 2048 rows (all chunk sizes are multiples of 16, so no op's row padding
goes past L; x of a gemm with L < 32 reads 32 rows, so every gemm input part has >= 32 rows):
`xh_in` [2][Lmax][2048] (x rows 0..L-1 then h rows at L x 4096 B), `xh_post` same, `qkv` [Lmax][6144]
(full: [L][5120]), `z` [Lmax][2048], `ab` [Lmax][64], `qkvc` [Lmax][6144] (conv1d out), `o` [Lmax][2048]
(gdn out), `mix` [Lmax][2048] (rms_gated out; full: q [L][8][256]), `att` [Lmax][2048] (attention out),
`attn_r` [Lmax][2048], `gu` [Lmax][12288], `act` [Lmax][6144], `mlp_r` [Lmax][2048], `logits` [248320];
scratch `wb` bf16 [12288][2048] = 50,331,648 B (q4k_dequant output, largest projection gate_up).

## 4. Decode (one token)

Residual stream (skel 3.2): layer 0 starts with the token's embedding row (bf16, dequantized from Q6_K on
the host) in `xh_post.h` and `mlp_r` = 0. Layer l's input norm takes h = `xh_post.h`, r = `mlp_r`.

### 4a. Linear layer (18 layers), 5 calls

| # | node | request id | inputs (buffer.part [shape]) | outputs (buffer.part [shape]) | note |
|---|---|---|---|---|---|
| 1 | input norm + residual add + qkv and z projections | mvm_decode (`mvm::norm_metadata`, 2 segments) | act.xh_post.h [2048], act.mlp_r [2048], tables.input_norm [2048], weights.lin_qkv, weights.lin_z | act.xh_in [2][2048] = [x \| h], act.qkvz [6144 \| 2048] | segments (lin_qkv -> qkvz[0..6143], M 6144), (lin_z -> qkvz[6144..], M 2048) |
| 2 | conv1d + SiLU + state shift, a/b, gated delta rule, gated RMSNorm | gdn_decode | act.qkvz[0..6143] (qkv_raw), tables.conv_w, cache.conv_state, act.xh_in.x (x), tables.ab_w, cache.S, act.qkvz[6144..] (z), tables.ssm_norm | act.mix [2048] (y), cache.conv_state, cache.S (in place) | 3 BOs: activations, tables, cache |
| 3 | out_proj | mvm_decode (`mvm::metadata`, K 2048) | act.mix [2048], weights.lin_out | act.attn_r [2048] | |
| 4 | post norm + residual add + gate/up + SiLU-mul | mvm_decode (`norm_metadata`, glu, program mvm_glu) | act.xh_in.h, act.attn_r, tables.post_norm, weights.gate_up [12288 x 2048] | act.xh_post [2][2048], act.act [6144] | GLU panels [32 gate \| 32 up]; y = bf16(bf16(silu(g)) u) |
| 5 | down_proj | mvm_decode (`mvm::metadata`, K 6144) | act.act [6144], weights.down | act.mlp_r [2048] | K = K_MAX |

### 4b. Full-attention layer (6 layers), 5 calls

| # | node | request id | inputs | outputs | note |
|---|---|---|---|---|---|
| 1 | input norm + residual add + q/gate/k/v projection | mvm_decode (`norm_metadata`, 1 segment M 5120) | act.xh_post.h, act.mlp_r, tables.input_norm, weights.att_qkv | act.xh_in [2][2048], act.qkvz [5120] = [q 2048 \| gate 2048 \| k 512 \| v 512] | |
| 2 | q/k RMSNorm (1 + w stored), M-RoPE (64 dims), K/V write at pos, causal attention 0..pos, sigmoid gate | attn_decode | params.pos, act.qkvz [5120], tables.qk_norm, params.rope, cache.k, cache.v | act.mix [8][256], cache.k / cache.v row pos | rope row = pos + rope_offset |
| 3 | o_proj | mvm_decode (`metadata`, K 2048) | act.mix [2048], weights.att_o | act.attn_r [2048] | |
| 4 | post norm + gate/up + SiLU-mul | mvm_decode (`norm_metadata`, glu) | as 4a #4 | act.xh_post, act.act [6144] | |
| 5 | down_proj | mvm_decode (`metadata`, K 6144) | act.act, weights.down | act.mlp_r [2048] | |

### 4c. Head, 1 call

| # | node | request id | inputs | outputs | note |
|---|---|---|---|---|---|
| 1 | final norm (h + r) + tied lm_head | mvm_decode (`norm_metadata`, 1 segment M 248320) | act.xh_post.h, act.mlp_r, head.final_norm, head.lm_head | act.xh_final, act.logits [248320] | no softcap, no scale |

Decode: 24 x 5 + 1 = 121 calls a token in one runlist.

## 5. Prefill (L rows)

L range: 16..2048 per chunk. Chunk sizes (one runlist each): 2048, 1024, 512, 256, 128, 64, 32, 16. A prompt
runs as the largest chunks that fit, the remainder (< 16 tokens) through the decode runlist token by token
(skel 8.1: recurrent ops must not see padding rows). Layer 0's h = the L embedding rows (image rows replaced
by the vision tower's output), r = 0.

### 5a. Linear layer, 17 calls

| # | node | request id | inputs | outputs | note |
|---|---|---|---|---|---|
| 1 | input norm + residual add | std:rms_norm (L, D 2048, eps 1e-6, with r) | xh_post h rows, mlp_r, tables.input_norm | xh_in [x rows \| h rows] | |
| 2-3 | qkv projection | std:q4k_dequant (6144, 2048) + std:gemm (L, 2048, 6144) | weights.lin_qkv -> wb; xh_in.x | act.qkv [L][6144] | |
| 4-5 | z projection | std:q4k_dequant (2048, 2048) + std:gemm (L, 2048, 2048) | weights.lin_z -> wb; xh_in.x | act.z [L][2048] | |
| 6 | alpha \| beta projection | std:gemm (L, 2048, 64) | xh_in.x, weights.ab_gemm bf16 [64][2048] | act.ab [L][64]: alpha cols 0..15, beta 16..31 | bf16 weights, no dequant |
| 7 | causal conv1d + SiLU, conv state in / out | conv1d_prefill | act.qkv [L][6144], tables.conv_w, cache.conv_state | act.qkvc [L][6144], cache.conv_state | |
| 8 | gated delta rule over L tokens | gdn_prefill (ab_row 64) | act.qkvc, act.ab, tables.ab_w (A, dt_bias words), cache.S | act.o [L][2048], cache.S | |
| 9 | gated RMSNorm | rms_gated_prefill | act.o, act.z, tables.ssm_norm | act.mix [L][2048] | |
| 10-11 | out_proj | std:q4k_dequant (2048, 2048) + std:gemm (L, 2048, 2048) | weights.lin_out -> wb; act.mix | act.attn_r [L][2048] | |
| 12 | post norm + residual add | std:rms_norm (L, 2048, 1e-6, with r) | xh_in h rows, attn_r, tables.post_norm | xh_post | |
| 13-14 | gate \| up (GLU panels) | std:q4k_dequant (12288, 2048) + std:gemm (L, 2048, 12288) | weights.gate_up -> wb; xh_post.x | act.gu [L][12288] | output columns in panels [32 gate \| 32 up] |
| 15 | SiLU-mul | std:silu_mul (L, I 6144, ld_in 12288, ld_out 6144, gate gu, up gu + 32, panel 32) | act.gu | act.act [L][6144] | bit-exact to mvm_glu's rounding |
| 16-17 | down_proj | std:q4k_dequant (2048, 6144) + std:gemm (L, 6144, 2048) | weights.down -> wb; act.act | act.mlp_r [L][2048] | |

### 5b. Full-attention layer, 13 calls

| # | node | request id | inputs | outputs | note |
|---|---|---|---|---|---|
| 1 | input norm + residual add | std:rms_norm (L, 2048, 1e-6, with r) | xh_post h, mlp_r, tables.input_norm | xh_in | |
| 2-3 | q/gate/k/v projection | std:q4k_dequant (5120, 2048) + std:gemm (L, 2048, 5120) | weights.att_qkv -> wb; xh_in.x | act.qkv [L][5120] | |
| 4 | q/k RMSNorm + M-RoPE, k/v into the cache at pos..pos+L-1 | qk_norm_rope_prefill | params.pos, act.qkv, tables.qk_norm, params.rope, cache.k / v | act.mix (q [L][8][256]), cache rows | text chunks: table rows pos + rope_offset + t; chunks with image rows: `rope_per_chunk` = true, table rows kv_rows .. kv_rows + L - 1 written by the host |
| 5 | causal gated attention against cache rows 0..pos+L-1 | attn_prefill (gate_stride 5120, gate Bind = qkv + 2048 elements) | params.pos, act.mix (q), act.qkv (gate), cache.k / v | act.att [L][8][256] | |
| 6-7 | o_proj | std:q4k_dequant (2048, 2048) + std:gemm (L, 2048, 2048) | weights.att_o -> wb; act.att | act.attn_r | |
| 8 | post norm | std:rms_norm | xh_in h, attn_r, tables.post_norm | xh_post | |
| 9-13 | MLP | as 5a #13-17 | | act.mlp_r | |

### 5c. Head (last row only), 1 call

| # | node | request id | inputs | outputs | note |
|---|---|---|---|---|---|
| 1 | final norm + lm_head of row L-1 | mvm_decode (`norm_metadata`, M 248320) | xh_post h row L-1, mlp_r row L-1, head.final_norm, head.lm_head | act.xh_final, act.logits | Binds at row offsets (any multiple of 4 B) |

## 5v. Vision tower (one image, on the same npu manager, own arenas)

Per image FLM passes the grid (t = 1 for an image, gh, gw in 16-px patches) and the pixels as rows
[S = gh x gw][1536] in HF's processor order (c, t, ph, pw) and merge-block patch order (2 x 2 blocks,
blocks row-major). Rows R = S rounded up to 256; runlists for R in {256, 512, 1024, 2048, 4096}
(S <= 4096 patches = 1024 image tokens); an image runs on the smallest R that holds it.
Host = engine C++ on the CPU (fp32 math, bf16 out), as skel 8.3 allows.

| # | node | where / request id | inputs | outputs | note |
|---|---|---|---|---|---|
| 1 | patch embed (Conv3d stride = kernel = matmul) | vision_mm (K 1536, N 1024, bias) | pixels [R][1536] | xv [R][1024] | |
| 2 | + bilinear-resampled pos_embed | host | pos_embed [2304][1024] (48 x 48 grid, align_corners, 4 taps a patch) | xv | `get_vision_interpolation_indices_and_weights` |
| 3 | rope cos/sin for every patch | host | patch (h, w) in merge-block order | cs, sn fp32 [S][32] = [16 h-freq \| 16 w-freq] | inv_freq_j = 10000^(-2j/32) |
| per block (24): | | | | | |
| b1 | LayerNorm norm1 (eps 1e-6, w, b) | host | xv | yv [R][1024] | |
| b2 | qkv + bias | vision_mm (K 1024, N 3072) | yv | qkv [R][3072] = [q \| k \| v], head h at 64h | |
| b3 | rope on q, k + pack | host `vision_attn::pack_block` (cs, sn) | qkv | q_buf, kv_buf | rotate-half over all 64 dims |
| b4 | attention, non-causal, scale 1/8 | vision_attn (HEADS 16, HEAD_DIM 64) | q_buf, kv_buf | ov [R][1024] (o_row 1024) | keys past S masked |
| b5 | proj + bias | vision_mm (K 1024, N 1024) | ov | pv [R][1024] | |
| b6 | residual add, LayerNorm norm2 | host | xv += pv; yv = LN2(xv) | xv, yv | |
| b7 | fc1 + bias + GELU (tanh) | vision_mm (K 1024, N 4096, GELU) | yv | fv [R][4096] | |
| b8 | fc2 + bias | vision_mm (K 4096, N 1024) | fv | pv | |
| b9 | residual add | host | xv += pv | xv | |
| merger: | | | | | |
| m1 | LayerNorm (merger.norm) per patch, then 4 consecutive patches -> one row | host | xv [S][1024] | mv [S/4][4096] (rows padded to 256) | |
| m2 | fc1 + bias + GELU (erf in HF; see vision_mm request) | vision_mm (K 4096, N 4096, GELU) | mv | fm [S/4][4096] | |
| m3 | fc2 + bias | vision_mm (K 4096, N 2048) | fm | image embeddings [S/4][2048] | replace the `<\|image_pad\|>` token embeddings in order (no scale) |

## 6. Head and tail

- Embedding: `model.embed_tokens.weight` [248320][2048], Q6_K blocks (GGUF as is), host lookup: the engine
  dequantizes the token's row (ggml `dequantize_row_q6_K`: 8 blocks of 256) to fp32 then bf16 (RNE).
  No embedding scale. Image tokens take the tower's rows instead.
- Final norm: Qwen3_5RMSNorm, (1 + w) stored by the GGUF / q4nx, eps 1e-6; folded into the head's mvm call.
- lm_head: tied; q4nx `lm_head.weight` = token_embd re-quantized to Q4_K by the converter.
- Logits: bf16 [248320]; no soft-capping, no scaling, no bias.

## 7. Rope (text, M-RoPE)

- Type default, theta 1e7, partial rotary 0.25: ROPE_DIM 64 of head_dim 256, dims 64..255 untouched.
- Pair layout: rotate-half within the first 64 dims: pairs (d, d + 32), d < 32:
  `out[d] = x[d] cos_d - x[d+32] sin_d`, `out[d+32] = x[d+32] cos_d + x[d] sin_d`.
- Frequencies: `f_j = theta^(-2j / 64)`, j = 0..31 (fp32: `1 / theta ** (arange(0, 64, 2) / 64)`).
- M-RoPE interleaved, section [11, 11, 10]: frequency j uses position `(t, h, w)[j % 3]` for all j < 32
  (HF: H on j = 1, 4, .., 31; W on j = 2, 5, .., 29; T elsewhere).
- Table the engine builds: bf16 [kv_rows + 2048][64]; row p (text, t = h = w = p) =
  `[cos(p f_j) j < 32 | sin(p f_j) j < 32]`, angle `fp32(p) * fp32(f_j)` in fp32, cos / sin in fp32, rounded
  to bf16 (RNE). `reference.rope_rows`.
- Positions: text token i after the previous context: (p, p, p). An image of merged grid (gh' = gh/2, gw' = gw/2)
  starting at position s: token (i, j) has (t, h, w) = (s, s + i, s + j); after it the position continues at
  s + max(gh', gw') (HF `get_rope_index`). K/V cache rows stay the token's index in the sequence; only the
  rope row moves: `rope_offset` = rope position - cache row (pos word 1; negative after an image).
- Rows of a chunk with image tokens: the host writes the chunk's L rows (each row its own (t, h, w)) to table
  rows kv_rows .. kv_rows + L - 1, and qk_norm_rope runs with `rope_per_chunk`. A decode-path image token
  (remainder < 16): the host writes its row to row kv_rows and sets rope_offset = kv_rows - pos for that call.
  The context keeps rope_offset (saved states too).

## 8. Attention details (full layers)

- q_proj output per head h: [q_h 256 | gate_h 256] (HF `view(L, 8, 512)` then chunk). The converter
  reorders q_proj rows to [all 8 q heads | all 8 gate heads] (q4nx); the device row is
  [q 2048 | gate 2048 | k 512 | v 512] = 5120.
- q_norm, k_norm: Qwen3_5RMSNorm over 256 per head, (1 + w), eps 1e-6, then rope.
- Scale 1/sqrt(256) = 1/16. GQA: q head h uses kv head h / 4.
- Causal over cache rows 0..pos (+ t in prefill). No sliding window, no sinks, no softcap, no ALiBi.
- Output: `attn * sigmoid(gate)` per element (gate of the same head and dim), then o_proj.
- Vision attention: non-causal within one image, 16 heads x 64, scale 1/8, rope over all 64 dims
  (2D: dims d < 16 and 32 <= d < 48 use h, the others w; `reference.vision_rope`), qkv and proj with bias.

## 9. Norms and residuals

- RMSNorm (input, post, final, q, k): fp32 `x / sqrt(mean(x^2) + 1e-6) * (1 + w)`, one bf16 rounding at the end.
  q4nx stores 1 + w (GGUF already added it), ops use the weight as stored.
- Gated RMSNorm (GDN `linear_attn.norm`, q4nx `ssm_norm`): per v head over 128,
  `y = bf16(bf16(rmsnorm(o)) * w) * silu(z)` (HF order); w as stored (no 1 +).
- Residual: h' = h + r in bf16 at every add. Decode / prefill [x | h] stream: the norm op adds r into h and
  writes x = norm(h') (skel 3.2). Layer 0: h = embedding, r = 0.
- Vision LayerNorm (norm1, norm2, merger.norm): fp32 mean / var, eps 1e-6, w and b.

## 10. Caches and state

- Full layers: K, V bf16 [2][kv_rows][256] each, head-major; row = token index. get_k_cache / get_v_cache
  return [2 x 256] of a row.
- Linear layers: conv_state bf16 [3][6144] (last 3 qkv rows before the conv, oldest first; channel order
  q | k | v), S fp32 [16][4][128 k][32 v] (gdn ops' layout: S[h][k][v] at ((h 4 + v / 32) 128 + k) 32 + v % 32).
- clear_context: length 0, rope_offset 0, conv_state and S zeroed (K/V need no clearing).
- Checkpoint: full layers' K/V rows [kv_from, length) and every linear layer's conv_state + S whole
  (18 x 1,085,440 B = 19,537,920 B), plus length and rope_offset. A restore to a shorter length than the
  saved one is not possible for the recurrent part (skel 8.1).
- update_max_length: grow K/V (and the rope table) to the new kv_rows, keep rows 0..length-1.

## 11. Special cases

- MTP head (`mtp.*`, 15 tensors): skipped.
- Video: not served (scope says image; `video_token_id` unused).
- Q6_K embedding on the host (section 6).
- alpha / beta: the decode op reads them from `pack_ab_w` records (bf16, from q4nx `ssm_alpha_proj` /
  `ssm_beta_proj` stored [D][16]); prefill reads the same values as a bf16 gemm weight `ab_gemm` [64][2048]
  made at load (alpha^T rows 0..15, beta^T rows 16..31, zero rows 32..63).
- A = q4nx `ssm_a` = -exp(A_log) (GGUF's transform), fp32; decay = exp(A softplus(a + dt_bias)).
- GDN head order: V_HEADS = QK_HEADS = 16 (GROUP 1), so llama.cpp's tiled order and HF's grouped order are
  the same; the converter's reorder is the identity here (request.md: grouped order).

## 12. FLM integration (for the engine and integrate stages; the launcher parses the first three lines)

- Engine class: qwen3_5vl_npu
- Family: qwen3.5
- Tag: qwen3.5:2b
- Library: libqwen3_5vl_npu_aie4.so (flm loads it on npu3 via flm_engine_create)
- Model folder name (model_list name): Qwen3.5-2B-NPU3; images name (IMAGES_NAME): Qwen3.5-2B-dev04
- Existing family in FastFlowLM: yes (`RegisterFlm<qwen3_5vl_npu>(registry, "qwen3.5", ...)`, no aie4
  library argument yet: the integrate stage adds it). Public header to match:
  `src/include/models/qwen3_5vl/flm/aie2p/qwen3_5vl_npu.hpp`.
- Sizes served by this one engine: 2B only (request.md). Dims are read from config.json and checked
  against the spec; the catalog op packages are built at the 2B's numbers.
- Model folder: `config.json` flat (text_config keys at the top level, `flm_version` "1.0.3",
  `model_type` "qwen3_5_text", `tie_word_embeddings` true, `vocab_size` 248320) plus `vision_config`,
  `image_token_id`, `vision_start_token_id`, `vision_end_token_id` kept for the VLM (the 2B catalog entry is
  `vlm: true`); `tokenizer_config.json` with `"eos_token_id": [248044, 248046, 248048]`; `tokenizer.json`,
  `chat_template.jinja`; `model.q4nx` (text) and `vision_weight.q4nx` (vision tower).
- model_list (npu3): `qwen3.5.2b` gets `"npu3"` in supported_platforms and a `platform_sources.npu3`
  entry (name Qwen3.5-2B-NPU3, model_info_key `qwen3.5:2b-npu3`). FLM: default_context_length 32768,
  max_prefill_len 4096.

## 13. Decisions (co-design)

| decision | why | affects |
|---|---|---|
| Precision pre-approved from request.md rules; HF-named alpha/beta rules mapped to q4nx names `ssm_alpha_proj` / `ssm_beta_proj`; qkv_proj and ssm_out_proj added as Q4_K ("projections Q4_K") | request.md says approve it ourselves | precision.md, weights stage |
| Re-quantize Q5_K (attn_qkv, ssm_out) and Q6_K (some ffn_down, attn_v) GGUF tensors to Q4_K | request.md; every LLM projection op reads Q4_K only | weights stage (converter extension), no op change |
| alpha / beta BF16 from the GGUF's Q8_0 (dequantize, round RNE) | request.md; gdn ops read bf16 | weights stage |
| Embedding Q6_K as the GGUF has it, host-side dequant per token | not on the device; no re-quantization loss | weights (copy blocks), engine (CPU row dequant) |
| lm_head Q4_K re-quantized from token_embd (tied) | request.md | weights stage |
| Decode: input norm folded into the projection mvm (norm mode), post norm + gate/up + SiLU-mul in one mvm_glu call: 5 calls a layer | decode is launch-bound (~13.5 us a switch) | mvm_decode |
| Linear decode: qkv and z as two segments of one norm-mode mvm; conv, a/b, delta rule, gated norm in one gdn_decode call | fewest calls; gdn_decode_group takes raw qkv, z and x | mvm_decode, gdn_decode |
| MLP gate \| up as [32 gate \| 32 up] GLU panels (one q4nx tensor `gate_up_proj`) | request.md; mvm_glu and std silu_mul panel 32 read it | weights, mvm_decode, prefill silu_mul |
| GDN V heads in grouped order | request.md; 16/16 makes it the identity | weights |
| Full-attention qkv row [q 8x256 \| gate 8x256 \| k 2x256 \| v 2x256] (q_proj rows reordered) | attn_fused / qk_norm_rope / attn_prefill layout | weights, attn ops |
| Prefill projections on std q4k_dequant + gemm; norms on std rms_norm; SwiGLU on std silu_mul | std ops first | engine |
| Prefill alpha \| beta as one bf16 gemm (Dout 64, rows 32..63 zero), `ab_row` 64 | gdn_prefill_group reads raw a \| b; 64 = gemm's Dout minimum | engine (load-time pack), gdn_prefill |
| Prefill z and qkv as two gemms (not one Dout 8192) | conv1d and rms_gated take packed rows with no stride | engine |
| Prefill chunks 16..2048 (powers of 2), remainder < 16 by decode | gdn_prefill_group (since 2026-11-17 gdn_prefill, any L) L <= 2048; recurrent ops must not see padding | engine |
| Catalog ops at Qwen3.5-2B / 0.8B configs: attn_fused (Q 8 KV 2), qk_norm_rope (Q 8 KV 2), attn_prefill (Q 8 KV 2), gdn_decode_group, gdn_prefill_group (D 2048 16/16), conv1d (6144), rms_gated (16 x 128) | measured at exactly these head numbers (page Measured rows) | kernel stage: config + test only |
| attn_prefill (not _group) for Q 8 / KV 2 | 0 hangs in 70 calls at Q 8 / KV 2; _group tested once there | kernel stage may switch if it hangs |
| Vision tower: projections on vision_mm (bf16 W, bias, GELU flag), attention on vision_attn; LayerNorms, residual adds, pos-embed resample, rope + packing, merger reshape on the host | skel 8.3; no LayerNorm op; vision_attn packs on the host anyway | vision_mm, vision_attn, engine |
| Vision K values 1024, 1536, 4096 on single-buffered vision_mm programs | the K_HIDDEN program is the double-buffered one that hangs | vision_mm request |
| vision_weight.q4nx bf16 blocks [N/64][K/512][64][512] (tile_k 512, converter `vision_MM_K` 512 for qwen3.5_2b) | converter config already says 512 | weights, vision_mm pack_weights(tile_k 512) |
| Vision weights from the HF checkpoint (bf16) | the GGUF has no vision tensors (no mmproj given) | weights stage |
| MTP head skipped | no speculative decoding | weights |

## 14. OPEN

- vision_mm GELU form: blocks use tanh-GELU, the merger erf-GELU. The vision_mm request asks the kernel stage
  which one the op computes; either is accepted for both within the request's tolerance (the other form
  differs by < 1e-3 absolute). No action needed unless the test fails.
- FLM's vision payload format (pixel row order, grid) is the qwen3_5vl frontend's; the engine stage reads it
  from the class header. If it differs from HF's (c, t, ph, pw) order the engine permutes on the host.
