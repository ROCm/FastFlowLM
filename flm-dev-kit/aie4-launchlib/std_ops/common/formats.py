# The closed list of DDR operand formats of the ops (the [io] tables of */*/variant.toml).
# tools/gen_formats.py checks each type against FORMATS and writes ../FORMATS.md.
# A type "a|b" in [io] means: a or b, set by a mode of the call (each name must be here).
# A [[combo]] picks one type of each operand; "-" in a combo means the operand is absent (not bound).

FORMATS = {
    # name: (size, description)
    "bf16": ("2 B", "bfloat16 values (row layout in the op README)"),
    "fp32": ("4 B", "IEEE float32 values"),
    "int32": ("4 B", "int32 words (parameters, headers, index tables)"),
    "bf16_word": ("4 B", "a bf16 value in an int32 word: bf16 bits << 16, low half 0 (vec_dot_proj out, moe_combine sw)"),
    "mx36": ("36 B / 32 values", "MXINT8, 4 x [E8M0][8 int8] with the same E (common/mxint8_ref.py pack36)"),
    "mx33": ("33 B / 32 values", "OCP MXINT8 block [E8M0][32 int8] (common/mxint8_ref.py pack33)"),
    "q4k": ("9472 B / chunk", "FLM Q4_K chunk of 64 rows x 256 k: s|m u8, S bf16, M bf16, q nibbles (frozen)"),
    "q4k_shared": ("9472 B / chunk", "moe shared expert: chunk 0 = bf16 gate vector [D] + pad, then q4k chunks"),
    "ab_panel": ("2 B", "dqmm_ab bf16 MMAC panel [K/256][8][64][32] (panel_metadata)"),
    "mm_wb": ("2 B", "bf16 weight pack of mm: head block, then [N/64][steps][64 n][32 k], bias in k0"),
    "mm_wbk": ("2 B", "bf16 weight pack of the mm_k images: 64 x 32 head, then [N/64][P][S][64][32], bias in k0"),
    "gdn_abw": ("(D + 16) words / head", "alpha bf16 [D] | beta bf16 [D], A fp32, dt_bias fp32, valid int32, pad (pack_ab_w)"),
    "gdn_state": ("4 B", "fp32 GDN state in slab order [V_HEADS][DV/32][DK k][32 v]"),
    "attn_pos": ("4 B", "16 int32 (pos, rope offset), then the rope row of the token: ROPE_DIM bf16 (cos | sin)"),
    "vattn_q": ("2 B", "vision_attn q pack (host): roped bf16 q items with mask / bias lanes and uint16 control words"),
    "vattn_kv": ("2 B", "vision_attn kv pack (host): bf16 K images and V^T images for each pass, kv_bytes(S) B"),
    "topk": ("2 x TOP_K x 4 B / row", "moe_route row: TOP_K int32 expert ids, then TOP_K fp32 weights"),
    "combine_tab": ("32 x 4 B / row", "moe_combine row: 8 int32 pool rows, 8 fp32 weights, fp32 sw, int32 n, pad"),
    "yh_mx36": ("4 x L x D B", "rms_add_mxint8 out: plane y = packed mx36 rows [L][D / 32 * 36 B], plane h = bf16 [L][D]"),
}
