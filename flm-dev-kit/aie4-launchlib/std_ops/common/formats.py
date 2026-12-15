# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Closed list of DDR operand formats and compile-time traits for std_ops.
# tools/gen_formats.py checks each type against FORMATS and writes ../FORMATS.md.

# name: (code, block_vals, block_bytes, size_str, description)
FORMAT_SPEC = {
    "none":        (0,  1,    0,    "0 B", "optional port disabled at build time"),
    "bf16":        (1,  1,    2,    "2 B", "bfloat16 values (row layout in the op README)"),
    "fp32":        (2,  1,    4,    "4 B", "IEEE float32 values"),
    "int32":       (3,  1,    4,    "4 B", "int32 words (parameters, headers, index tables)"),
    "bf16_word":   (4,  1,    4,    "4 B", "a bf16 value in an int32 word: bf16 bits << 16, low half 0 (mm_dot/mvm_dot out, moe_combine sw)"),
    "mx33":        (6,  32,   33,   "33 B / 32 values", "OCP MXINT8 block [E8M0][32 int8] (common/mxint8_ref.py pack33)"),
    "q4k":         (7,  16384, 9472, "9472 B / chunk", "FLM Q4_K chunk of 64 rows x 256 k: s|m u8, S bf16, M bf16, q nibbles (frozen)"),
    "q4k_shared":  (8,  16384, 9472, "9472 B / chunk", "moe shared expert: chunk 0 = bf16 gate vector [D] + pad, then q4k chunks"),
    "mm_wb":       (10, 1,    2,    "2 B", "bf16 weight pack of mm: head block, then [N/64][steps][64 n][32 k], bias in k0"),
    "mm_wbk":      (11, 1,    2,    "2 B", "bf16 weight pack of the mm_k images: 64 x 32 head, then [N/64][P][S][64][32], bias in k0"),
    "gdn_abw":     (12, 1,    4,    "(D + 16) words / head", "alpha bf16 [D] | beta bf16 [D], A fp32, dt_bias fp32, valid int32, pad (pack_ab_w)"),
    "gdn_state":   (13, 1,    4,    "4 B", "fp32 GDN state in slab order [V_HEADS][DV/32][DK k][32 v]"),
    "attn_pos":    (14, 1,    4,    "4 B", "16 int32 (pos, rope offset), then the rope row of the token: ROPE_DIM bf16 (cos | sin)"),
    "vattn_q":     (15, 1,    2,    "2 B", "vision_attn q pack (host): roped bf16 q items with mask / bias lanes and uint16 control words"),
    "vattn_kv":    (16, 1,    2,    "2 B", "vision_attn kv pack (host): bf16 K images and V^T images for each pass, kv_bytes(S) B"),
    "topk":        (17, 1,    8,    "2 x TOP_K x 4 B / row", "moe_route row: TOP_K int32 expert ids, then TOP_K fp32 weights"),
    "combine_tab": (18, 1,    128,  "32 x 4 B / row", "moe_combine row: 8 int32 pool rows, 8 fp32 weights, fp32 sw, int32 n, pad"),
    "yh_mx33":     (20, 1,    4,    "4 x L x D B", "rms_add_mxint8 out: plane y = packed mx33 rows [L][D / 32 * 33 B], plane h = bf16 [L][D]"),
    "q8w":         (21, 16384, 17408, "17408 B / chunk", "Q8_0 chunk of 64 rows x 256 k: d fp16 [8 blocks][64 rows], q int8 [8][64][32] (mvm q8w, dqmm q8w)"),
    "vmm_wb":      (22, 1,    2,    "2 B", "bf16 weight pack of vmm: 4 head tiles, then 3 shim streams of W pieces [step][64 n][32 k], bias in step 0"),
    "q8_1":        (23, 256,  288,  "288 B / 256 values", "Q8_1 256-group: [256 int8][8 bf16 d][8 bf16 s] (36 B / 32 values, 32B-aligned)"),
    "yh_q8_1":     (24, 1,    4,    "4 x L x D B", "rms_add_q8_1 out: plane y = packed q8_1 rows [L][D / 256 * 288 B], plane h = bf16 [L][D]"),
}

FORMATS = {k: (v[3], v[4]) for k, v in FORMAT_SPEC.items() if k != "none"}


def row_bytes(fmt: str, elems: int) -> int:
    """Exact byte count for `elems` values in format `fmt`."""
    _, vals, b, _, _ = FORMAT_SPEC[fmt]
    if elems % vals != 0:
        raise ValueError(f"format {fmt}: elems {elems} is not a multiple of block {vals}")
    return (elems // vals) * b
