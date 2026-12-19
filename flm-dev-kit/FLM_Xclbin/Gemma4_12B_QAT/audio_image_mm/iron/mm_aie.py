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
from mm_tile import mm_cttile, mm_memtile
from mm_bias_tile import mm_bias_cttile, mm_bias_memtile

def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    m = 64
    k = 640
    k_bias = 768
    n = 64
    m_slice = 16
    k_slice = 64
    n_slice = 64
    y_slice = 64

    x_dtype = np.dtype[bfloat16]
    w_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]
    y_acc_dtype = np.dtype[np.float32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            ## mm
            x_ty = mctx.data_ty('x_ty', (m_slice, k_slice), x_dtype)
            x_mem_ty = mctx.data_ty('x_mem_ty', (m, k), x_dtype)
            w_ty = mctx.data_ty('w_ty', (n_slice, k_slice), w_dtype) 
            w_mem_ty = mctx.data_ty('w_mem_ty', (n, k), w_dtype)
            y_ty = mctx.data_ty('y_ty', (y_slice,), y_dtype)
            y_acc_ty = mctx.data_ty('y_acc_ty', (m * n, ), y_acc_dtype)
            y_mem_ty = mctx.data_ty('y_mem_ty', (m, n * 4), y_dtype)
            K_div_k_ty = mctx.data_ty('K_div_k_ty', (16, ), np.dtype[np.int32])

            
            ## mm_bias
            x_bias_ty = mctx.data_ty('x_bias_ty', (m_slice, k_slice), x_dtype)
            x_bias_mem_ty = mctx.data_ty('x_bias_mem_ty', (m, k_bias), x_dtype)
            w_bias_ty = mctx.data_ty('w_bias_ty', (n_slice, k_slice), w_dtype) 
            w_bias_mem_ty = mctx.data_ty('w_bias_mem_ty', (n, k_bias), w_dtype)
            b_ty = mctx.data_ty('b_ty', (n, ), y_acc_dtype)
            y_bias_ty = mctx.data_ty('y_bias_ty', (y_slice,), y_dtype)
            y_bias_acc_ty = mctx.data_ty('y_bias_acc_ty', (m * n, ), y_acc_dtype)
            y_bias_mem_ty = mctx.data_ty('y_bias_mem_ty', (m, n * 4), y_dtype)

            mctx.parameter('m', m)
            mctx.parameter('k', k)
            mctx.parameter('k_bias', k_bias)
            mctx.parameter('n', n)
            mctx.parameter('m_slice', m_slice)
            mctx.parameter('k_slice', k_slice)
            mctx.parameter('n_slice', n_slice)

            mctx.func("mm", [mctx.x_ty, mctx.x_ty, mctx.w_ty, mctx.w_ty, mctx.y_ty, mctx.y_ty, mctx.y_acc_ty], link_with = "mm.o")
            mctx.func("mm_bias", [mctx.x_bias_ty, mctx.x_bias_ty, mctx.w_bias_ty, mctx.w_bias_ty, mctx.y_bias_ty, mctx.y_bias_ty, mctx.y_bias_acc_ty, mctx.b_ty, mctx.K_div_k_ty], link_with = "mm_bias.o")

            mm_core = [[CT[i][j] for j in range(4)] for i in range(total_rows)]
            mm_bias_core = [[CT[i][j + 4] for j in range(4)] for i in range(total_rows)]

            # The engine writes the four mm_bias loop bounds from this address:
            # FLM_DLL/detail/gemma4_12b_npu/gemma4_12b_npu_sequence.hpp:351-355
            # (mm_projector_rtp.rtp_base_address). Pin it so the allocator cannot move it.
            rtp_base_address = 57600

            rtp_buffers = []
            for i in range(total_rows):
                for j in range(4):
                    rtp_buffers.append(mctx.buffer(f"rtp_{mm_bias_core[i][j].row}_{mm_bias_core[i][j].col}", mm_bias_core[i][j], K_div_k_ty, use_write_rtp = True, address = rtp_base_address))
                    
                    
            for j in range(4):
                for i in range(total_rows):
                    mm_cttile(mm_core[i][j], mctx)
                    mm_bias_cttile(mm_bias_core[i][j], mctx)
                mm_memtile(MT[j], mctx)
                mm_bias_memtile(MT[j + 4], mctx)
  
            # w_in
            for j in range(4):
                connect_dma(IT[j], MT[j], 1, 1)
                connect_dma(IT[j + 4], MT[j + 4], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[j], mm_core[i][j], 1, 1)
                    connect_dma(MT[j + 4], mm_bias_core[i][j], 1, 1)

            # x_in
            for i in range(total_rows):
                connect_dma(IT[i], MT[i], 0, 0)
                connect_dma(IT[i + 4], MT[i + 4], 0, 0)
                for j in range(4):
                    connect_dma(MT[i], mm_core[i][j], 0, 0)
                    connect_dma(MT[i + 4], mm_bias_core[i][j], 0, 0)

            # y_out 
            for i in range(total_rows):
                connect_dma(mm_core[i][0], MT[i], 0, 2)
                connect_dma(mm_core[i][1], MT[i], 0, 3)
                connect_dma(mm_core[i][2], MT[i], 0, 4)
                connect_dma(mm_core[i][3], MT[i], 0, 5)
                connect_dma(mm_bias_core[i][0], MT[i + 4], 0, 2)
                connect_dma(mm_bias_core[i][1], MT[i + 4], 0, 3)
                connect_dma(mm_bias_core[i][2], MT[i + 4], 0, 4)
                connect_dma(mm_bias_core[i][3], MT[i + 4], 0, 5)

            for j in range(4):
                connect_dma(MT[j], IT[j], 2, 0)
                connect_dma(MT[j + 4], IT[j + 4], 2, 0)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch()