# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Gemma4-26B-A4B prefill overlay: bfp16 dequant_mm and attention in ONE xclbin, no context switch.

    variant base : arenas, RTP blocks, op locks and the core programs (both
                   kernels + a dispatcher). No routes, no DMA chains. This is
                   the xclbin that runs.
    variant dq   : base + dequant_mm_bfp16_rtm2_glu_512x512x512's locks, chains
                   and routes (q4_k weights in the relaid order, see kernel/dq/q4_core.h)
    variant attn : base + sliding attention (dh 256): the locks, chains and routes of
                   ../../Hy_mem_30BA3B/prefill_overlay's attention, repeated on columns
                   4..7 (4 CUs, a K / V stream per half)
    variant attn_g : base + global attention (dh 512) on core pairs (even: Q K^T +
                   softmax, odd: P V): q / o per column through its own shim and
                   memtile, K (to the even cores) and V (to the odd ones) from memtile 3

The dq / attn variants are never run. aiecc --aie-generate-txn dumps their
load-time configuration, tools/extract_txn2.py turns it into host/op_configs.hpp,
and the host writes one op's configuration into the base xclbin when the op
changes (stream switches, BDs, lock values, chain starts -- see
host/overlay_host.hpp and ../README.md).

    python3 overlay_aie.py base | dq | attn | attn_g
"""
import sys
import numpy as np
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_

from utils import generate_tile_map, connect_dma
from layout import CT_ARENA_BYTES, MT_ARENA_BYTES, RTP_WORDS, OP_LOCK, STACK
from dq_tiles import dq_core_pair, dq_memtile
from attn_tiles import attn_core, attn_memtile_even, attn_memtile_odd, attn_g_core, attn_g_core_odd, attn_g_memtile

COLS = 8
ROWS = 4
ATTN_COLS = 8  # 4 CUs of 2 columns


def flow_arch(variant):
    dev = aie.AIEDevice.npu2
    bf16 = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(ROWS + 2, COLS)

            ct_arena_ty = np.ndarray[(CT_ARENA_BYTES // 2,), bf16]
            mt_arena_ty = np.ndarray[(MT_ARENA_BYTES // 2,), bf16]
            rtp_ty = np.ndarray[(RTP_WORDS,), np.dtype[np.int32]]
            # fused(arena, neighbour arena, rtp, row, col): even rows get the
            # north (odd) arena -- w slice 1 and the converted x -- and odd rows
            # the south (even) arena -- the q4_k blocks and w slice 0
            # Upstream mlir-aie takes link_with on the external_func declaration
            # instead of on the core, and the pass follows the call edges to work
            # out which object each core needs. The two objects therefore export
            # two names (kernel/dispatch.h FUSED_SYMBOL) rather than one.
            fused_args = [ct_arena_ty, ct_arena_ty, rtp_ty, T.i32(), T.i32()]
            fused_even = aie.external_func("fused_e", fused_args, link_with = "fused_e.o")
            fused_odd = aie.external_func("fused_o", fused_args, link_with = "fused_o.o")
            # The engine writes every core's RTP block right after the arena:
            # FLM_DLL/detail/gemma4_moe_npu/gemma4_moe_prefill_overlay.cpp:47
            # (RTP_ADDR = 64768 = STACK + CT_ARENA_BYTES).
            rtp_address = STACK + CT_ARENA_BYTES

            # ---- arenas, RTP blocks, op locks: identical in every variant --------
            ct_arena = [[None] * COLS for _ in range(ROWS)]
            ct_rtp = [[None] * COLS for _ in range(ROWS)]
            for r in range(ROWS):
                for c in range(COLS):
                    t = CT[r][c].tile
                    # Pin both. The old build got this layout from aiecc's
                    # --alloc-scheme=basic-sequential, which upstream mlir-aie
                    # removed: the arena came first, at the top of the stack, and
                    # the RTP block followed it. The arena address is load-bearing
                    # too: iron/layout.py's byte offsets are address - STACK.
                    ct_arena[r][c] = aie.buffer(t, ct_arena_ty, name=f"arena_{r + 2}_{c}", address=STACK)
                    ct_rtp[r][c] = aie.buffer(t, rtp_ty, name=f"rtp_{r + 2}_{c}", address=rtp_address)
                    aie.lock(t, lock_id=OP_LOCK, init=0)
            mt_arena = [aie.buffer(MT[c].tile, mt_arena_ty, name=f"mt_arena_{c}") for c in range(COLS)]

            def make_core(r, c):
                # a function per core so the body captures r, c (the decorator
                # would read default arguments as MLIR block arguments)
                even = r % 2 == 0
                other = ct_arena[r + 1][c] if even else ct_arena[r - 1][c]
                fused = fused_even if even else fused_odd

                @aie.core(CT[r][c].tile, stack_size=STACK)
                def core_body():
                    for _ in range_(0xFFFFFFFF):
                        fused(ct_arena[r][c], other, ct_rtp[r][c], r, c)

            for r in range(ROWS):
                for c in range(COLS):
                    make_core(r, c)

            if variant == "base":
                return

            if variant == "dq":
                for c in range(COLS):
                    for r in range(0, ROWS, 2):
                        dq_core_pair(ct_arena[r][c], ct_arena[r + 1][c], CT[r][c].tile, CT[r + 1][c].tile)
                    dq_memtile(mt_arena[c], MT[c].tile)
                # w: shim -> mem S2MM 5 -> mem MM2S 2 -> the even cores of the column
                for c in range(COLS):
                    connect_dma(IT[c], MT[c], 1, 5)
                    for r in range(0, ROWS, 2):
                        connect_dma(MT[c], CT[r][c], 2, 1)
                # x: one mem tile per core row, broadcast along the row
                for r in range(ROWS):
                    connect_dma(IT[2 * r], MT[2 * r], 0, 0)
                    for c in range(COLS):
                        connect_dma(MT[2 * r], CT[r][c], 0, 0)
                # y: 4 cores of a row into one mem tile, then to the shim
                for r in range(ROWS):
                    for c in range(COLS):
                        connect_dma(CT[r][c], MT[r if c < 4 else r + 4], 0, 1 + c % 4)
                for c in range(COLS):
                    connect_dma(MT[c], IT[c], 1, 0)

            elif variant == "attn":
                for c in range(ATTN_COLS):
                    for r in range(ROWS):
                        attn_core(ct_arena[r][c], CT[r][c].tile)
                    if c % 2 == 0:
                        attn_memtile_even(mt_arena[c], MT[c].tile)
                    else:
                        attn_memtile_odd(mt_arena[c], MT[c].tile)
                # q: shim 2j -> mem 2j (two halves) -> core rows of columns 2j, 2j + 1
                for j in range(ATTN_COLS // 2):
                    connect_dma(IT[2 * j], MT[2 * j], 0, 0)
                    connect_dma(IT[2 * j], MT[2 * j], 1, 1)
                    for r in range(ROWS):
                        connect_dma(MT[2 * j], CT[r][2 * j], r, 0)
                        connect_dma(MT[2 * j], CT[r][2 * j + 1], r, 0)
                # k / v: per half of the array (columns 4h .. 4h + 3, two CUs that
                # share a KV head), shim 4h + 3 -> mem 4h + 3 -> every core of the half
                for h in range(ATTN_COLS // 4):
                    kv = 4 * h + 3
                    connect_dma(IT[kv], MT[kv], 0, 0)
                    connect_dma(IT[kv], MT[kv], 1, 1)
                    for c in range(4 * h, 4 * h + 4):
                        for r in range(ROWS):
                            connect_dma(MT[kv], CT[r][c], 0, 1)
                # o: rows 0, 1 into mem 2j, rows 2, 3 into mem 2j + 1, then to the shim
                for j in range(ATTN_COLS // 2):
                    connect_dma(CT[0][2 * j], MT[2 * j], 0, 2)
                    connect_dma(CT[0][2 * j + 1], MT[2 * j], 0, 3)
                    connect_dma(CT[1][2 * j], MT[2 * j], 0, 4)
                    connect_dma(CT[1][2 * j + 1], MT[2 * j], 0, 5)
                    connect_dma(CT[2][2 * j], MT[2 * j + 1], 0, 2)
                    connect_dma(CT[2][2 * j + 1], MT[2 * j + 1], 0, 3)
                    connect_dma(CT[3][2 * j], MT[2 * j + 1], 0, 4)
                    connect_dma(CT[3][2 * j + 1], MT[2 * j + 1], 0, 5)
                for c in range(ATTN_COLS):
                    connect_dma(MT[c], IT[c], 5, 0)

            elif variant == "attn_g":
                KV_COL = 3
                for c in range(COLS):
                    for r in (0, 2):
                        attn_g_core(ct_arena[r][c], CT[r][c].tile)
                        attn_g_core_odd(ct_arena[r + 1][c], CT[r + 1][c].tile)
                    attn_g_memtile(mt_arena[c], MT[c].tile, c, c == KV_COL)
                for c in range(COLS):
                    # q: shim c -> mem c -> core rows 0 (first 16 rows) and 2 (next 16)
                    connect_dma(IT[c], MT[c], 0, 0)
                    connect_dma(MT[c], CT[0][c], 0, 0)
                    connect_dma(MT[c], CT[2][c], 1, 0)
                    # o: core rows 1, 3 (the pairs' odd cores) -> mem c -> shim c
                    connect_dma(CT[1][c], MT[c], 0, 2)
                    connect_dma(CT[3][c], MT[c], 0, 3)
                    connect_dma(MT[c], IT[c], 5, 0)
                # K from shim 3, V from shim 2 (their second MM2S channels) -> mem 3 -> K to the
                # 16 even cores, V to the 16 odd cores
                connect_dma(IT[KV_COL], MT[KV_COL], 1, 4)
                connect_dma(IT[KV_COL - 1], MT[KV_COL], 1, 5)
                for c in range(COLS):
                    for r in (0, 2):
                        connect_dma(MT[KV_COL], CT[r][c], 2, 1)
                        connect_dma(MT[KV_COL], CT[r + 1][c], 3, 1)
            else:
                raise ValueError(variant)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch(sys.argv[1] if len(sys.argv) > 1 else "base")
