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
from dequant_mm_tile import dequant_mm_memtile, dequant_mm_tile

def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    m = 64
    k = 512
    n = 128
    
    m_slice = 16
    k_slice = 256
    n_slice = 32
    y_slice = 64

    x_dtype = np.dtype[bfloat16]
    w_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]
    y_acc_dtype = np.dtype[np.float32]
    qw_dtype = np.dtype[np.uint32]

    qw_size = int(k_slice * n_slice * 4.625 // 8 // 4)
    qw_mem_size = int(k * n * 4.625 // 8 // 4)
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(4 + 2, 8)

            mctx = mlir_context()
            x_ty = mctx.data_ty('x_ty', (m_slice, 128), x_dtype)
            x_mem_ty = mctx.data_ty('x_mem_ty', (m, k), x_dtype)
            qw_ty = mctx.data_ty('qw_ty', (qw_size, 1), qw_dtype)
            w_ty = mctx.data_ty('w_ty', (n_slice, k_slice), w_dtype) 
            qw_mem_ty = mctx.data_ty('qw_mem_ty', (qw_mem_size, 1), qw_dtype)
            y_ty = mctx.data_ty('y_ty', (y_slice,), y_dtype)
            y_acc_ty = mctx.data_ty('y_acc_ty', (m * n, ), y_acc_dtype)
            y_mem_ty = mctx.data_ty('y_mem_ty', (m, n * 4), y_dtype)
            K_div_k_ty = mctx.data_ty('K_div_k_ty', (16, ), np.dtype[np.int32])

            mctx.parameter('m', m)
            mctx.parameter('k', k)
            mctx.parameter('n', n)
            mctx.parameter('m_slice', m_slice)
            mctx.parameter('k_slice', k_slice)
            mctx.parameter('n_slice', n_slice)
            mctx.parameter('qw_size', qw_size)
            mctx.parameter('qw_mem_size', qw_mem_size)

            mctx.func("dequant_mm_e", [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.y_acc_ty, mctx.K_div_k_ty, mctx.K_div_k_ty], link_with = "dequant_mm_e.o")
            mctx.func("dequant_mm_o", [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.y_acc_ty, mctx.K_div_k_ty, mctx.K_div_k_ty], link_with = "dequant_mm_o.o")

            mm_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]
            K_div_k_buffers = []
            rtp_activate_buffers = []

            # FLM_DLL writes these two RTPs at fixed addresses while the
            # kernel runs, and the address depends on the core row.
            # qwen3_6_moe_npu_sequence.hpp:43-46 and the identical
            # minicpm_v_4_7_moe_npu_sequence.hpp:43-46 hold the four numbers;
            # gen_dequant_mm (qwen3_6_moe_npu_sequence.cpp:280-293) writes them
            # over rows 2-5, cols 0-7. This unit's own host/seq_gen.hpp:42-50 is
            # an independent copy and agrees.
            # The old build kept them in place with
            # --alloc-scheme=basic-sequential, which upstream mlir-aie removed,
            # so pin them explicitly instead.
            rtp_k_div_k_even_row = 54784
            rtp_act_even_row = 54848
            rtp_odd_row_offset = 6912

            for i in range(total_rows):
                for j in range(total_cols):
                    row = mm_core[i][j].row
                    col = mm_core[i][j].col
                    odd_row_shift = rtp_odd_row_offset if row % 2 else 0
                    K_div_k_buffers.append(mctx.buffer(f"K_div_k_{row}_{col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True, address = rtp_k_div_k_even_row + odd_row_shift))
                    rtp_activate_buffers.append(mctx.buffer(f"rtp_act_{row}_{col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True, address = rtp_act_even_row + odd_row_shift))

            for j in range(total_cols):
                for i in range(total_rows // 2):
                    dequant_mm_tile(mm_core[2 * i][j], mm_core[2 * i + 1][j], mctx)
                dequant_mm_memtile(MT[j], mctx)
  
            # w_in
            for j in range(total_cols):
                connect_dma(IT[j], MT[j], 1, 5)
                for i in range(total_rows // 2):
                    connect_dma(MT[j], mm_core[2 * i][j], 2, 1)

            # x_in
            for i in range(total_rows):
                connect_dma(IT[2 * i], MT[2 * i], 0, 0)
                for j in range(total_cols):
                    connect_dma(MT[2 * i], mm_core[i][j], 0, 0)

            # y_out 
            for i in range(total_rows):
                connect_dma(mm_core[i][0], MT[i], 0, 1)
                connect_dma(mm_core[i][1], MT[i], 0, 2)
                connect_dma(mm_core[i][2], MT[i], 0, 3)
                connect_dma(mm_core[i][3], MT[i], 0, 4)
                connect_dma(mm_core[i][4], MT[i + 4], 0, 1)
                connect_dma(mm_core[i][5], MT[i + 4], 0, 2)
                connect_dma(mm_core[i][6], MT[i + 4], 0, 3)
                connect_dma(mm_core[i][7], MT[i + 4], 0, 4)

            for j in range(total_cols):
                connect_dma(MT[j], IT[j], 1, 0)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch()