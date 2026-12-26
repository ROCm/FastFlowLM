# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Qwen4 prefill overlay: bfp16 dequant_mm of the decode weight units (Q4_K and Q8_0) in one
xclbin whose ops the host switches without a context switch (forked from the MiniCPM5 overlay).

    variant base : arenas, RTP blocks, op locks and the core programs (the
                   kernels + a dispatcher). No routes, no DMA chains. This is
                   the xclbin that runs.
    variant dq   : base + dequant_mm_bfp16_rtm2_glu_512x512x512's locks, chains
                   and routes (weights in the decode unit order, see kernel/dq/q4_core.h)
    variant dqx  : dq with x streamed as bfp16 A tiles (host/xbfp.hpp): 1.78x fewer x bytes, no
                   conversion in the cores
    variant sx   : Q8_0 dense products with the acc16 structure (kernel/sx.h, iron/sx_tiles.py): 128 n per
                   column, y_acc in bf16, each unit streamed once per column and shared by the core pair

The op variants are never run. aiecc --get-txn dumps their load-time
configuration, tools/extract_txn2.py turns it into host/op_configs.hpp, and the
host writes one op's configuration into the base xclbin when the op changes
(stream switches, BDs, lock values, chain starts).

    python3 overlay_aie.py base | dq | dqx | sx
"""
import sys
import numpy as np
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_

from utils import generate_tile_map, connect_dma
from layout import CT_ARENA_BYTES, MT_ARENA_BYTES, RTP_WORDS, OP_LOCK, STACK, RTP_ADDR
from dq_tiles import dq_core_pair, dq_memtile
from sx_tiles import sx_core, sx_memtile

COLS = 8
ROWS = 4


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
            # the south (even) arena -- the weight units and w slice 0
            # Upstream mlir-aie takes link_with on the external_func declaration
            # instead of on the core, and the pass follows the call edges to work
            # out which object each core needs. The two objects therefore export
            # two names (kernel/dispatch.h FUSED_SYMBOL) rather than one.
            fused_args = [ct_arena_ty, ct_arena_ty, rtp_ty, T.i32(), T.i32()]
            fused_even = aie.external_func("fused_e", fused_args, link_with = "fused_e.o")
            fused_odd = aie.external_func("fused_o", fused_args, link_with = "fused_o.o")

            # ---- arenas, RTP blocks, op locks: identical in every variant --------
            ct_arena = [[None] * COLS for _ in range(ROWS)]
            ct_rtp = [[None] * COLS for _ in range(ROWS)]
            for r in range(ROWS):
                for c in range(COLS):
                    t = CT[r][c].tile
                    # Pin both. The old build got this layout from aiecc's
                    # --alloc-scheme=basic-sequential, which upstream mlir-aie
                    # removed: the arena right above the stack, the RTP block
                    # right after it. The engine writes the RTP block at
                    # FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_overlay.hpp:34
                    # RTP_ADDR = 64768, and iron/layout.py's byte offsets are
                    # chosen against the arena starting at STACK.
                    ct_arena[r][c] = aie.buffer(t, ct_arena_ty, name=f"arena_{r + 2}_{c}", address=STACK)
                    ct_rtp[r][c] = aie.buffer(t, rtp_ty, name=f"rtp_{r + 2}_{c}", address=RTP_ADDR)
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

            if variant in ("dq", "dqx"):
                xbfp = variant == "dqx"
                for c in range(COLS):
                    for r in range(0, ROWS, 2):
                        dq_core_pair(ct_arena[r][c], ct_arena[r + 1][c], CT[r][c].tile, CT[r + 1][c].tile, xbfp)
                    dq_memtile(mt_arena[c], MT[c].tile, xbfp)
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

            elif variant == "sx":
                for c in range(COLS):
                    for r in range(ROWS):
                        sx_core(ct_arena[r][c], CT[r][c].tile)
                    sx_memtile(mt_arena[c], MT[c].tile, c % 2 == 0)
                # w: shim -> mem S2MM 5 -> mem MM2S 2 (even units) / 3 (odd units) -> the even / odd cores
                for c in range(COLS):
                    connect_dma(IT[c], MT[c], 1, 5)
                    for r in range(ROWS):
                        connect_dma(MT[c], CT[r][c], 2 + r % 2, 1)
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

            else:
                raise ValueError(variant)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch(sys.argv[1] if len(sys.argv) > 1 else "base")
