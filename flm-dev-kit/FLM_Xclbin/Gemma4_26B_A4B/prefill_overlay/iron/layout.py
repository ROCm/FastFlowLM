# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Memory layout of the prefill overlay, shared by the IRON design and the core code.

Each core tile has one arena that both ops lay their buffers into (only one op
runs at a time, and neither keeps state in L1 between runs). The arena starts
right after the 4 KB stack; the RTP block follows the arena.

dequant_mm is the bfp16 runtime-m design (../../dequant_mm_bfp16_rtm2_glu_512x512x512),
packed tighter than its standalone addresses (no RTPs in the middle), same order
and so the same bank split: x first, then y_acc, the q4_k blocks, y and the bfp16
w slice. Attention (Gemma 4's sliding layers, dh 256) puts each buffer the
inner loops read together into its own 8 KB bank (address = offset + STACK):
s in bank 0 (with the stack), in0 1, q 2-3, in1 4, y 5-6, m / o 7, so the QK
tiles read q and k, the PV tiles s, v and y from different banks.

Global attention (attn_g: the global layers, dh 512) splits each query block over
a core pair: the even core (rows 2, 4) takes q, the K tiles, Q K^T and the softmax
and leaves the probabilities of a 128-key block in one of two s slots of its arena;
the north (odd) core takes the V tiles, reads the slot (its south neighbour's
arena), accumulates y (16 x 512 fp32, 32 KB) and sends o. Even banks: s0 0, in0
1-2, in1 2-3, q 3-5, qb 5-6, s1 / m / slot extras 6-7; odd: y 0-4, in0 5-6,
in1 6, o 7.

    python3 layout.py > overlay_layout.h      # the same numbers for the core code
"""

STACK = 4096          # bytes; attention used 3 KB, dequant_mm 2 KB

# ---- core tile arena (byte offsets from the arena start = address - STACK) ----
# dequant_mm even core (rows 2, 4): q4_k blocks arrive here; w slice 0 (bfp16)
CT_DQ_E = dict(x0=0, x1=4096, y_acc=8192, qw0=40960, qw1=45696, y0=50432, y1=50944, ws=51456)
# dequant_mm odd core (rows 3, 5): w slice 1 and the converted x chunks of both cores
CT_DQ_O = dict(x0=0, x1=4096, y_acc=8192, ws=40960, xce=50176, xco=54784, y0=59392, y1=59904)
# attention (every core): q 32 x 256 bf16, in0 / in1 a K or V tile of 16 keys as host-packed
# bfp16 (16 x 256 x 9 / 8 bytes), y 16 x 256 fp32, s 16 x 128 bf16, qb this core's 16 q rows
# as bfp16, m 256 bf16, o0 / o1 one 8 x 8 bf16 piece
CT_AT = dict(s=0, in0=4096, q=12288, in1=28672, y=36864, qb=53248, m=57856, o0=58368, o1=58496)
# global attention, even rows: q 16 x 512, in0 / in1 a K tile (16 x 512 bfp16), qb (16 x 512 bfp16),
# s0 / s1 the two slots of a 128-key block's probabilities (16 x 128 bf16), m as above, ext the
# slots' extras (per slot 64 B: the block's 16 corrections, then 1 / l of the block's rows)
CT_AG = dict(s0=0, in0=4096, in1=13312, q=22528, qb=38912, s1=48128, m=52224, ext=52736)
# global attention, odd rows: y 16 x 512 fp32, in0 / in1 a V tile, o0 / o1 one 8 x 8 bf16 piece
CT_AGO = dict(y=0, in0=36864, in1=46080, o0=55296, o1=55424)
AG_EXT_BYTES = 64     # per slot
CT_ARENA_BYTES = 60672

# ---- mem tile arena (byte offsets) ---------------------------------------------
MT_DQ = dict(x0=0, x1=131072, y0=262144, y1=327680, qw0=393216, qw1=397952)
MT_AT_EVEN = dict(q0=0, q1=65536, o0=131072, o1=163840)      # q in (128 x 256), o out (64 x 256)
MT_AT_ODD = dict(in0=0, in1=73728, o0=262144, o1=294912)     # [k | v] in (2 x 8 bfp16 16-key tiles), o out
# global attention, every column: q in (32 x 512, rows 32 (col % 4) of the round), o out
# (32 x 512); column 3 also K / V in 64-row halves of a 128-row block, out to all 16 cores
MT_AG = dict(q0=0, q1=32768, o0=65536, o1=98304, k0=131072, k1=167936, v0=204800, v1=241664)
MT_ARENA_BYTES = 402688

# ---- per-core RTP block (int32 indices), right after the arena ------------------
RTP_WORDS = 32
RTP = dict(op=0, calls=1, switched=2,      # dispatcher
           dq_k_div_k=4, dq_m=5, dq_act=6, # dequant_mm (the kernel reads m at k_div_k + 1)
           at_l_begin=8, at_l_chunks=9, at_window=10)   # attention

OPS = dict(none=0, dq=1, attn=2, attn_g=3)
OP_LOCK = 15          # core lock the dispatcher waits on; the host sets it to 1


def bfp(values):
    """bytes of `values` values as bfp16 (blocks of 8: a shared exponent byte, 8 int8 mantissas)"""
    assert values % 8 == 0
    return values // 8 * 9


def elems(byte_offset, elem_bytes=2):
    """byte offset -> element offset in a bf16 arena"""
    assert byte_offset % elem_bytes == 0
    return byte_offset // elem_bytes


def check():
    assert STACK + CT_ARENA_BYTES + 4 * RTP_WORDS <= 65536
    for d in (CT_DQ_E, CT_DQ_O, CT_AT, CT_AG, CT_AGO, MT_DQ, MT_AG):
        assert all(v % 64 == 0 for v in d.values()), d
    assert RTP["dq_m"] == RTP["dq_k_div_k"] + 1
    # attention buffers (bytes) must not overlap and must fit their arenas
    at_sizes = (
        (CT_AT, dict(q=32 * 256 * 2, s=16 * 128 * 2, y=16 * 256 * 4, m=256 * 2, in0=bfp(16 * 256),
                     in1=bfp(16 * 256), qb=bfp(16 * 256), o0=128, o1=128), CT_ARENA_BYTES),
        (MT_AT_EVEN, dict(q0=128 * 256 * 2, q1=128 * 256 * 2, o0=64 * 256 * 2, o1=64 * 256 * 2), MT_ARENA_BYTES),
        (MT_AT_ODD, dict(in0=2 * bfp(128 * 256), in1=2 * bfp(128 * 256), o0=64 * 256 * 2, o1=64 * 256 * 2),
         MT_ARENA_BYTES),
        (CT_AG, dict(q=16 * 512 * 2, s0=16 * 128 * 2, s1=16 * 128 * 2, m=256 * 2, in0=bfp(16 * 512),
                     in1=bfp(16 * 512), qb=bfp(16 * 512), ext=2 * AG_EXT_BYTES), CT_ARENA_BYTES),
        (CT_AGO, dict(y=16 * 512 * 4, in0=bfp(16 * 512), in1=bfp(16 * 512), o0=128, o1=128), CT_ARENA_BYTES),
        (MT_AG, dict(q0=32 * 512 * 2, q1=32 * 512 * 2, o0=32 * 512 * 2, o1=32 * 512 * 2,
                     k0=bfp(64 * 512), k1=bfp(64 * 512), v0=bfp(64 * 512), v1=bfp(64 * 512)), MT_ARENA_BYTES),
    )
    for offs, sizes, limit in at_sizes:
        spans = sorted((offs[k], offs[k] + sizes[k]) for k in offs)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])) and spans[-1][1] <= limit, offs


def header():
    check()
    L = ["// Generated by iron/layout.py. Do not edit.", "#pragma once", ""]
    L.append(f"constexpr int OVERLAY_STACK = {STACK};")
    L.append(f"constexpr int CT_ARENA_BYTES = {CT_ARENA_BYTES};")
    for prefix, d in (("CT_DQ_E", CT_DQ_E), ("CT_DQ_O", CT_DQ_O), ("CT_AT", CT_AT), ("CT_AG", CT_AG),
                      ("CT_AGO", CT_AGO)):
        for k, v in d.items():
            L.append(f"constexpr int {prefix}_{k.upper()} = {v};   // bytes")
    for k, v in RTP.items():
        L.append(f"constexpr int RTP_{k.upper()} = {v};")
    for k, v in OPS.items():
        L.append(f"constexpr int OP_{k.upper()} = {v};")
    L.append(f"constexpr int OP_LOCK = {OP_LOCK};")
    L.append(f"constexpr int AG_EXT_BYTES = {AG_EXT_BYTES};")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    print(header(), end="")
