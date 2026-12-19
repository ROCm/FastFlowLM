# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
from aie.helpers.dialects.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace.events import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace.events import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.dialects import memref

from utils import dma_mm2s_ch, dma_s2mm_ch, flow_mm2s_ch, flow_s2mm_ch, connect_dma, generate_tile_map, mlir_context
from utils import dma_port, connect_port
from attn_tile import attn_cttile, attn_memtile_even, attn_memtile_odd, CT_L_OFFSET

def flow_arch(variant=""):
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 72          # Qwen3-VL vision head_dim (1152 / 16 heads)
    lq_buf = 64     # core buffers (kernel/common.h lq), the same in every variant so the overlay's addresses agree
    lq = 48 if variant == 'OVL48' else lq_buf     # query rows per core and round
    lk = 16
    lk_mt = 128
    lq_mt = lq * 4
    lq_ct = lq * 2

    q_dtype = np.dtype[bfloat16]
    k_dtype = np.dtype[bfloat16]
    v_dtype = np.dtype[bfloat16]
    o_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[np.float32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            q_slice_ty = mctx.data_ty('q_slice_ty', (64,), q_dtype)
            q_ty = mctx.data_ty('q_ty', (lq_buf, d), q_dtype)
            in_ty = mctx.data_ty('in_ty', (lk, d), k_dtype) 
            q_mem_ty = mctx.data_ty('q_mem_ty', (lq_mt * 2, d), q_dtype)
            in_mem_ty = mctx.data_ty('in_mem_ty', (lk_mt * 2, d), k_dtype)

            o_ty = mctx.data_ty('o_ty', (64, ), o_dtype)
            o_mem_ty = mctx.data_ty('o_mem_ty', (lq * 4, d), o_dtype)
            s_ty = mctx.data_ty('s_ty', (lq_buf, lk_mt), v_dtype)
            y_ty = mctx.data_ty('y_ty', (lq_buf, d), y_dtype)
            L_ty = mctx.data_ty('L_ty', (8,), np.dtype[np.int32])

            mctx.parameter('lq', lq)
            mctx.parameter('lk', lk)
            mctx.parameter('lk_mt', lk_mt)
            mctx.parameter('lq_mt', lq_mt)
            mctx.parameter('lq_ct', lq_ct)
            mctx.parameter('d', d)
            # OVL, OVL48: the vision overlay's variants, whose buffers must start after the overlay's 3 KB stack
            mctx.parameter('stack_size', 1024 * 3 if variant in ('OVL', 'OVL48') else 1024 * 8)
            mctx.func("attn", [o_ty, o_ty, q_slice_ty, q_slice_ty, q_ty, in_ty, in_ty, s_ty, y_ty, L_ty, T.i32(), T.i32()], link_with = "attn.o")

            for j in range(total_cols):
                memref.global_(f"q_in_{j}", T.memref(lq_mt * 2 * d, T.bf16()), sym_visibility = "public")
                memref.global_(f"o_out_{j}", T.memref(lq_mt * 2 * d, T.bf16()), sym_visibility = "public")

            attn_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            L_buffers = []
            for i in range(total_rows):
                for j in range(total_cols):
                    # The RTP sits at the top of the core's buffers, so its
                    # address follows the stack: 57344 in the stand-alone
                    # variant (8 KB stack), 52224 in the two overlay variants
                    # (3 KB stack).
                    # 57344 (L_pad) and 57348 (L_valid) are what the engine
                    # hard-codes. See FLM_DLL/detail/minicpm_v_4_7_npu/
                    # image/npu/vision_attn_sequence.hpp:97 (its doc comment at
                    # :98 names this unit by path) and .cpp:63-64, which write
                    # rtp.l and rtp.l + 4 to all 32 cores. minicpm_v_4_7_npu.cpp
                    # :270 builds attn_rtp{} with the default l and only sets
                    # kv_once = true for this slot (:274), so l stays 57344.
                    # kernel_assignment.json ties this artifact to
                    # minicpm-v-4.7:1b only, i.e. to that one engine.
                    # 52224 is what the vision overlays' engine copies record:
                    # ATTN_RTP_ADDR in FLM_DLL/detail/minicpm_v_4_7_q80_npu/
                    # image/npu/vision_overlay_layout.hpp and
                    # vision_overlay2_layout.hpp.
                    # The old build kept it in place with
                    # --alloc-scheme=basic-sequential, which upstream removed.
                    L_buffers.append(mctx.buffer(f"L_attn_core_{attn_core[i][j].row}_{attn_core[i][j].col}", attn_core[i][j], L_ty, use_write_rtp = True, address = mctx.stack_size + CT_L_OFFSET))

            for j in range(total_cols):
                for i in range(total_rows):
                    attn_cttile(attn_core[i][j], mctx)
            
            for j in range(total_cols):
                if j & 0x1 == 0:
                    attn_memtile_even(MT[j], mctx)
                else:
                    attn_memtile_odd(MT[j], mctx)
        
            # q_in
            for j in range(total_cols // 2):
                connect_dma(IT[j * 2], MT[j * 2], 0, 0)
                connect_dma(IT[j * 2], MT[j * 2], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[j * 2], attn_core[i][j * 2], i, 0)
                    connect_dma(MT[j * 2], attn_core[i][j * 2 + 1], i, 0)

            # k_in & v_in
            for j in range(total_cols // 2):
                connect_dma(IT[j * 2 + 1], MT[j * 2 + 1], 0, 0)
                connect_dma(IT[j * 2 + 1], MT[j * 2 + 1], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[j * 2 + 1], attn_core[i][j * 2], 0, 1)
                    connect_dma(MT[j * 2 + 1], attn_core[i][j * 2 + 1], 0, 1)
    
            # o_out
            for j in range(total_cols // 2):
                connect_dma(attn_core[0][2 * j], MT[2 * j], 0, 2)
                connect_dma(attn_core[0][2 * j + 1], MT[2 * j], 0, 3)
                connect_dma(attn_core[1][2 * j], MT[2 * j], 0, 4)
                connect_dma(attn_core[1][2 * j + 1], MT[2 * j], 0, 5)

                connect_dma(attn_core[2][2 * j], MT[2 * j + 1], 0, 2)
                connect_dma(attn_core[2][2 * j + 1], MT[2 * j + 1], 0, 3)
                connect_dma(attn_core[3][2 * j], MT[2 * j + 1], 0, 4)
                connect_dma(attn_core[3][2 * j + 1], MT[2 * j + 1], 0, 5)
            for j in range(total_cols):
                connect_dma(MT[j], IT[j], 5, 0)

        print(ctx.module)

if __name__ == "__main__":
    flow_arch(sys.argv[1] if len(sys.argv) > 1 else "")