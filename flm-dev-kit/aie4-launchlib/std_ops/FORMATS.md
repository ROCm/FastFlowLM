<!-- Generated file: do not edit; run tools/gen_formats.py. -->

# Operand formats of the std_ops packages

This file is generated: do not edit; run `tools/gen_formats.py`.
Sources: `[io]` and `[[combo]]` of each `<op>/<tag>/variant.toml` and `common/formats.py`.
The schema and the words (tag, program, image, combo) are in [VARIANTS.md](VARIANTS.md).
Operands are in host argument order in each column. A type `a|b` is a or b, set by a mode of the call.
A combo is one type for each operand (`-`: not bound) and the mode that selects it.
The engines column lists the engines under `FLM_DLL/detail/aie_next/` that ship the package.

## Formats

| name | size | description |
|---|---|---|
| bf16 | 2 B | bfloat16 values (row layout in the op README) |
| fp32 | 4 B | IEEE float32 values |
| int32 | 4 B | int32 words (parameters, headers, index tables) |
| bf16_word | 4 B | a bf16 value in an int32 word: bf16 bits << 16, low half 0 (vec_dot_proj out, moe_combine sw) |
| mx36 | 36 B / 32 values | MXINT8, 4 x [E8M0][8 int8] with the same E (common/mxint8_ref.py pack36) |
| mx33 | 33 B / 32 values | OCP MXINT8 block [E8M0][32 int8] (common/mxint8_ref.py pack33) |
| q4k | 9472 B / chunk | FLM Q4_K chunk of 64 rows x 256 k: s\|m u8, S bf16, M bf16, q nibbles (frozen) |
| q4k_shared | 9472 B / chunk | moe shared expert: chunk 0 = bf16 gate vector [D] + pad, then q4k chunks |
| ab_panel | 2 B | dqmm_ab bf16 MMAC panel [K/256][8][64][32] (panel_metadata) |
| mm_wb | 2 B | bf16 weight pack of mm: head block, then [N/64][steps][64 n][32 k], bias in k0 |
| mm_wbk | 2 B | bf16 weight pack of the mm_k images: 64 x 32 head, then [N/64][P][S][64][32], bias in k0 |
| gdn_abw | (D + 16) words / head | alpha bf16 [D] \| beta bf16 [D], A fp32, dt_bias fp32, valid int32, pad (pack_ab_w) |
| gdn_state | 4 B | fp32 GDN state in slab order [V_HEADS][DV/32][DK k][32 v] |
| attn_pos | 4 B | 16 int32 (pos, rope offset), then the rope row of the token: ROPE_DIM bf16 (cos \| sin) |
| vattn_q | 2 B | vision_attn q pack (host): roped bf16 q items with mask / bias lanes and uint16 control words |
| vattn_kv | 2 B | vision_attn kv pack (host): bf16 K images and V^T images for each pass, kv_bytes(S) B |
| topk | 2 x TOP_K x 4 B / row | moe_route row: TOP_K int32 expert ids, then TOP_K fp32 weights |
| combine_tab | 32 x 4 B / row | moe_combine row: 8 int32 pool rows, 8 fp32 weights, fp32 sw, int32 n, pad |
| yh_mx36 | 4 x L x D B | rms_add_mxint8 out: plane y = packed mx36 rows [L][D / 32 * 36 B], plane h = bf16 [L][D] |

## attn_fused

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | attn_fused | pos: attn_pos<br>qkv: bf16<br>norm: bf16 | out: bf16 | k: bf16<br>v: bf16 | decode(kv_rows, pos, qkv, norm, k, v, out). norm read only with HAS_QK_NORM. k, v cache [KV_HEADS][kv_rows][HEAD_DIM]: the op writes row pos. | qwen3_5vl_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | attn_fused_mxint8 | pos: attn_pos<br>qkv: bf16<br>norm: bf16 | out: bf16 | k: mx33<br>v: mx33 | As bf16, but the k, v cache rows are mx33 [KV_HEADS][kv_rows][HEAD_DIM/32 x 33 B]. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | pos attn_pos, qkv bf16, norm bf16, out bf16, k bf16, v bf16 |  | attn_fused_s | metadata | general |
| mxint8 | default | pos attn_pos, qkv bf16, norm bf16, out bf16, k mx33, v mx33 |  | attn_fused_mx | metadata | general |

## attn_prefill

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | attn_prefill | hdr: int32<br>q: bf16<br>gate: bf16<br>k: bf16<br>v: bf16 | out: bf16 | scratch: bf16 | prefill(L, cap, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out). gate is a strided view of the qkv rows (HAS_GATE only). scratch holds V^T blocks and a dump area. | qwen3_5vl_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | attn_prefill_mxint8 | hdr: int32<br>q: mx36<br>gate: mx36<br>k: mx33<br>v: mx33 | out: mx36 | scratch: bf16 | scratch holds the dequantized K pieces, V^T blocks and a dump area. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | hdr int32, q bf16, gate bf16, k bf16, v bf16, out bf16, scratch bf16 |  | attn_prefill_row | metadata | general |
| mxint8 | default | hdr int32, q mx36, gate mx36, k mx33, v mx33, out mx36, scratch bf16 |  | attn_prefill_mx | metadata | general |

## conv1d

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | conv1d | x: bf16<br>w: bf16<br>state_in: bf16 | y: bf16<br>state_out: bf16 |  | sequence(L, x, w, state_in, y, state_out). state_out can be the same buffer as state_in. | qwen3_5vl_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | conv1d_mxint8 | x: mx36<br>w: bf16<br>state_in: bf16 | y: mx33<br>state_out: bf16 |  | state_out can be state_in. The DMA moves the bf16 state as int32 words. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, w bf16, state_in bf16, y bf16, state_out bf16 |  | conv1d | metadata | general |
| mxint8 | default | x mx36, w bf16, state_in bf16, y mx33, state_out bf16 |  | conv1d_mxint8 | metadata | general |

## dqmm

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | dqmm | x: bf16<br>w: q4k\|ab_panel | y: bf16 |  | linear_metadata(k, L, N, glu, x, w, y), programs dqmm, dqmm_s, dqmm_k. GLU: gate \| up rows by 32 in each panel. dqmm_ab (panel_metadata) takes a bf16 MMAC panel w [K/256][8][64][32]. | qwen3_5vl_npu, qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | dqmm_mxint8 | x: mx36<br>w: q4k | y: mx36\|bf16 |  | Programs dqmm_mx, dqmm_mxs. No ab program. y bf16 is a run-time option (linear_metadata y_bf16), no GLU. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, w q4k, y bf16 |  | dqmm dqmm_s dqmm_k dqmm_o dqmm_o_l256 dqmm_o_k4096 dqmm_o_k512 dqmm_o_glu dqmm_o_glu_l256 | linear_metadata | general |
| bf16 | ab | x bf16, w ab_panel, y bf16 |  | dqmm_ab | panel_metadata | general |
| mxint8 | default | x mx36, w q4k, y mx36 | y_bf16=0 | dqmm_mx dqmm_mxs | linear_metadata | general |
| mxint8 | ybf | x mx36, w q4k, y bf16 | y_bf16=1 | dqmm_mx dqmm_mxs | linear_metadata | general |

## gdn_decode

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | gdn_decode | qkvz: bf16<br>conv_w: bf16<br>x: bf16<br>ab_w: gdn_abw<br>ssm_norm: bf16 | y: bf16 | conv_state: bf16<br>S: gdn_state | sequence_fused(qkvz, conv_w, conv_state, x, ab_w, S, ssm_norm, y). qkvz = q \| k \| v, then z at Z_OFFSET. | qwen3_5vl_npu, qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | qkvz bf16, conv_w bf16, x bf16, ab_w gdn_abw, ssm_norm bf16, y bf16, conv_state bf16, S gdn_state |  | gdn_decode | metadata | general |

## gdn_prefill

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | gdn_prefill | qkv: bf16<br>ab: bf16<br>ab_w: gdn_abw | o: bf16 | S: gdn_state | sequence(L, ab_row, qkv, ab, ab_w, S, o). ab = alpha \| beta per row, pitch ab_row. From ab_w only A, dt_bias and the valid word are read. | qwen3_5vl_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | gdn_prefill_mxint8 | qkv: mx33<br>ab: bf16<br>ab_w: gdn_abw | o: mx36 | S: gdn_state | o has Lc rows; the rows from L up are zero. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | qkv bf16, ab bf16, ab_w gdn_abw, o bf16, S gdn_state |  | gdn_prefill | metadata | general |
| mxint8 | default | qkv mx33, ab bf16, ab_w gdn_abw, o mx36, S gdn_state |  | gdn_prefill_mxint8 | metadata | general |

## mm

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | mm | x: bf16<br>wb: mm_wb\|mm_wbk | y: bf16 |  | metadata(k, L, N, act, x, wb, y, x_stride, y_stride, ...). The bias is in wb. The mm_k image uses another wb pack (64 x 32 head, then [N/64][P][S][64][32]). | qwen3_5vl_npu, qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, wb mm_wb, y bf16 | K <= X_K (plan) | mm_t8 mm_h6 mm mm_glu | metadata glu_metadata | general |
| bf16 | k | x bf16, wb mm_wbk, y bf16 | K > X_K (plan) | mm_k mm_glu_k | metadata glu_metadata | general |

## moe

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | moe | x: bf16<br>h: bf16<br>r: bf16<br>w: bf16<br>router: q4k<br>experts: q4k<br>shared: q4k_shared | out: bf16<br>xh: bf16 |  | sequence(rows, x, x_stride, router, experts, shared, out, out_stride, norm). experts: 128 gate\|up + 64 down chunks each. moe_norm: in h, r, w bf16, out xh bf16 [x \| h']. | qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, h -, r -, w -, router q4k, experts q4k, shared q4k_shared, out bf16, xh - |  | moe | metadata | general |
| bf16 | norm | x -, h bf16, r bf16, w bf16, router q4k, experts q4k, shared q4k_shared, out bf16, xh bf16 |  | moe_norm | norm_metadata | general |

## moe_combine

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | moe_combine | y: bf16<br>start: bf16\|fp32<br>tab: combine_tab<br>sw: bf16_word | out: bf16\|fp32<br>scratch: int32 |  | sequence(L, mode, y, start, tab, out, scratch). start: bf16 sy (kShared) or fp32 acc. out: bf16 (kBf16) or fp32 acc, can be start. scratch: dump target. sw (kSwDev): word t = bf16 sw << 16. | qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | moe_combine_mxint8 | y: mx36<br>start: mx36\|fp32<br>tab: combine_tab<br>sw: bf16_word | out: bf16\|fp32<br>scratch: int32 |  | start: mx36 sy (kShared) or fp32 acc. out: bf16 (kBf16) or fp32 acc. sw (kSwDev): word t = bf16 sw << 16. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | first | y bf16, start bf16, tab combine_tab, sw -, out fp32, scratch int32 | mode=kShared | moe_combine | metadata | general |
| bf16 | first_sw | y bf16, start bf16, tab combine_tab, sw bf16_word, out fp32, scratch int32 | mode=kShared\|kSwDev | moe_combine | metadata | general |
| bf16 | mid | y bf16, start fp32, tab combine_tab, sw -, out fp32, scratch int32 | mode=0 | moe_combine | metadata | general |
| bf16 | last | y bf16, start fp32, tab combine_tab, sw -, out bf16, scratch int32 | mode=kBf16 | moe_combine | metadata | general |
| bf16 | one | y bf16, start bf16, tab combine_tab, sw -, out bf16, scratch int32 | mode=kShared\|kBf16 | moe_combine | metadata | general |
| mxint8 | first | y mx36, start mx36, tab combine_tab, sw -, out fp32, scratch int32 | mode=kShared | moe_combine_mxint8 | metadata | general |
| mxint8 | first_sw | y mx36, start mx36, tab combine_tab, sw bf16_word, out fp32, scratch int32 | mode=kShared\|kSwDev | moe_combine_mxint8 | metadata | general |
| mxint8 | mid | y mx36, start fp32, tab combine_tab, sw -, out fp32, scratch int32 | mode=0 | moe_combine_mxint8 | metadata | general |
| mxint8 | last | y mx36, start fp32, tab combine_tab, sw -, out bf16, scratch int32 | mode=kBf16 | moe_combine_mxint8 | metadata | general |
| mxint8 | one | y mx36, start mx36, tab combine_tab, sw -, out bf16, scratch int32 | mode=kShared\|kBf16 | moe_combine_mxint8 | metadata | general |

## moe_gather

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | moe_gather | x: bf16<br>tab: int32 | pool: bf16 |  | sequence(x, tab, pool). tab int32 [COLS][2 + SETS x 9]. pool [sets][8][D] plus a scratch set. | qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | moe_gather_mxint8 | x: mx36<br>tab: int32 | pool: mx36 |  |  | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, tab int32, pool bf16 |  | moe_gather | metadata | general |
| mxint8 | default | x mx36, tab int32, pool mx36 |  | moe_gather_mxint8 | metadata | general |

## moe_route

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | moe_route | logits: bf16 | out: topk |  | sequence(L, logits_cols, logits, out). out [L_pad] rows. | qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | logits bf16, out topk |  | moe_route | metadata | general |

## mvm

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | mvm | x: bf16<br>w: q4k<br>h: bf16<br>add: bf16<br>gamma: bf16 | y: bf16<br>xh: bf16 |  | metadata(K, x, segs, act), Segment{w, y, M}: w and y repeat for each segment. mvm_glu: y has M/2. norm_metadata adds h, add, gamma (bf16 in) and xh (bf16 out, [x \| h + add]). | qwen3_5vl_npu, qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, w q4k, h -, add -, gamma -, y bf16, xh - |  | mvm mvm_glu | metadata | general |
| bf16 | norm | x -, w q4k, h bf16, add bf16, gamma bf16, y bf16, xh bf16 |  | mvm mvm_glu | norm_metadata | general |

## qk_norm_rope

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | qk_norm_rope | pos: int32<br>qkv: bf16<br>norm: bf16<br>rope: bf16 | q: bf16 | k: bf16<br>v: bf16 | sequence(L, kv_rows, pos, qkv, norm, rope, q, k, v, ...). pos: 8 words (pos, rope offset). The op writes cache rows pos .. pos + L - 1 of k, v. | qwen3_5vl_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | qk_norm_rope_mxint8 | pos: int32<br>qkv: mx36<br>norm: bf16<br>rope: bf16 | q: mx36 | k: mx33<br>v: mx33 |  | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | pos int32, qkv bf16, norm bf16, rope bf16, q bf16, k bf16, v bf16 |  | qk_norm_rope | metadata | general |
| mxint8 | default | pos int32, qkv mx36, norm bf16, rope bf16, q mx36, k mx33, v mx33 |  | qk_norm_rope_mx | metadata | general |

## rms_add

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | rms_add | x: bf16<br>r: bf16<br>w: bf16 | out: bf16 |  | sequence(L, x, r, w, out). out [2][L][D]: plane y, then plane h. | qwen3_5vl_npu, qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | rms_add_mxint8 | x: bf16<br>r: bf16<br>w: bf16 | out: yh_mx36 |  | y rows are packed mx36 [L][D / 32 * 36 B] from byte 0; the rest of the y plane is not written. | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, r bf16, w bf16, out bf16 |  | rms_add | metadata | general |
| mxint8 | default | x bf16, r bf16, w bf16, out yh_mx36 |  | rms_add_mxint8 | metadata | general |

## rms_gated

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | rms_gated | x: bf16<br>z: bf16<br>w: bf16 | y: bf16 |  | sequence(L, x, z, w, y). w = ssm_norm [HEAD] for each head. | qwen3_5vl_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |
| mxint8 | rms_gated_mxint8 | x: mx36<br>z: mx36<br>w: bf16 | y: mx36 |  |  | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, z bf16, w bf16, y bf16 |  | rms_gated | metadata | general |
| mxint8 | default | x mx36, z mx36, w bf16, y mx36 |  | rms_gated_mxint8 | metadata | general |

## vec_dot_proj

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | vec_dot_proj | x: bf16<br>w: bf16 | out: bf16_word |  | out [L][N] int32: each word is the bf16 bits of y << 16 (the sw word of moe_combine). | qwen3_6_moe_npu |
| mxint8 | vec_dot_proj_mxint8 | x: mx36<br>w: bf16 | out: bf16_word |  | out [L][N] int32: each word is the bf16 bits of y << 16 (the sw word of moe_combine). | qwen3_6_moe_mxint8_npu |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | x bf16, w bf16, out bf16_word |  | vec_dot_proj | metadata | general |
| mxint8 | default | x mx36, w bf16, out bf16_word |  | vec_dot_proj_mxint8 | metadata | general |

## vision_attn

| tag | package | in | out | inout | notes | engines |
|---|---|---|---|---|---|---|
| bf16 | vision_attn | q: vattn_q<br>kv: vattn_kv | out: bf16 |  | sequence(S, R, q, kv, out, o_row, piece_override). out [R][o_row]. | qwen3_5vl_npu, qwen3_6_moe_mxint8_npu, qwen3_6_moe_npu, qwen3_6_pruned_npu3 |

| tag | combo | types | mode | program | api | status |
|---|---|---|---|---|---|---|
| bf16 | default | q vattn_q, kv vattn_kv, out bf16 |  | vision_attn_row | metadata | general |
