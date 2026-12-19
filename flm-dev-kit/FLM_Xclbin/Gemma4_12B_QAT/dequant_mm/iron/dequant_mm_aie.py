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

    m = 128
    k = 256
    n = 64
    
    m_slice = 16
    k_slice = 256
    n_slice = 32
    y_slice = 64

    x_dtype = np.dtype[bfloat16]
    w_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]
    y_acc_dtype = np.dtype[np.float32]
    qw_dtype = np.dtype[np.int32]

    qw_size = k_slice * n_slice * 9 // 16 // 4
    qw_mem_size = k * n * 9 // 16 // 4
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

            # The engine writes K_div_k and rtp_act at fixed addresses, one pair
            # for even core rows and one for odd:
            # FLM_DLL/detail/gemma4_12b_npu/gemma4_12b_npu_sequence.cpp:726-729
            # (even_row_k_addr / even_row_act_addr / odd_row_k_addr / odd_row_act_addr).
            # Upstream mlir-aie places them elsewhere on its own, so pin them.
            k_div_k_even_row_address = 54528
            rtp_act_even_row_address = 54592
            k_div_k_odd_row_address = 61696
            rtp_act_odd_row_address = 61760

            for i in range(total_rows):
                for j in range(total_cols):
                    row = mm_core[i][j].row
                    col = mm_core[i][j].col
                    odd_row = row % 2
                    k_div_k_address = k_div_k_odd_row_address if odd_row else k_div_k_even_row_address
                    rtp_act_address = rtp_act_odd_row_address if odd_row else rtp_act_even_row_address
                    K_div_k_buffers.append(mctx.buffer(f"K_div_k_{row}_{col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True, address = k_div_k_address))
                    rtp_activate_buffers.append(mctx.buffer(f"rtp_act_{row}_{col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True, address = rtp_act_address))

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
                connect_dma(IT[i], MT[i], 0, 0)
                connect_dma(IT[i + 4], MT[i + 4], 0, 0)
                for j in range(4):
                    connect_dma(MT[i], mm_core[i][j], 0, 0)
                    connect_dma(MT[i + 4], mm_core[i][j + 4], 0, 0)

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