# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import os
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
try:  # mlir-aie as pinned by CI
    from aie.helpers.dialects.ext.scf import _for as range_
except ImportError:  # newer mlir-aie moved it
    from aie.helpers.dialects.scf import _for as range_
from aie.dialects import memref

from utils import dma_mm2s_ch, dma_s2mm_ch, flow_mm2s_ch, flow_s2mm_ch, connect_dma, generate_tile_map, mlir_context
from utils import dma_port, connect_port
from dequant_mm_tile import dequant_mm_memtile, dequant_mm_tile

SPLIT = os.environ.get("Q1_SPLIT", "0") == "1"
W7 = SPLIT and os.environ.get("Q1_W7", "0") == "1"


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    m = 128
    k = 512
    n = 64
    
    m_slice = 16
    k_slice = 256
    n_slice = 32
    y_slice = 256

    x_dtype = np.dtype[bfloat16]
    w_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]
    y_acc_dtype = np.dtype[np.float32]
    qw_dtype = np.dtype[np.uint32]

    # 1-bit blocks (Bonsai Q1_0): 32 rows x 256 columns = 1152 bytes, 1.125 bits per weight
    qw_size = k_slice * n_slice * 9 // 64 // 4
    qw_mem_size = k * n * 9 // 64 // 4
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(4 + 2, 8)

            mctx = mlir_context()
            # x arrives as bfp16 tiles packed by the host in consumption order (9 bytes per 8 values)
            if SPLIT and not W7:  # one 128 k chunk of an m16 group: frees the room the doubled weight tiles need
                x_ty = mctx.data_ty('x_ty', (m_slice * k_slice // 2 * 9 // 8 // 4,), np.dtype[np.uint32])
            else:
                x_ty = mctx.data_ty('x_ty', (m_slice * k_slice * 9 // 8 // 4,), np.dtype[np.uint32])  # one m16 group, 256 k
            x_mem_ty = mctx.data_ty('x_mem_ty', (m * k * 9 // 8 // 4,), np.dtype[np.uint32])
            qw_ty = mctx.data_ty('qw_ty', (qw_size, 1), qw_dtype)
            # one n slice of a k slice: bfp16 +-1 tiles of both n pairs (9216 B), then their scale tables (2048 B)
            w_ty = mctx.data_ty('w_ty', (9216 + 2048,), np.dtype[np.uint8])
            t_ty = mctx.data_ty('t_ty', (2 * 2 * 2 * 2 * 64,), np.dtype[np.float32])  # raw 128 k sums of one n slice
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

            if W7:
                # one tile per block: a core's n slice 0 and n slice 1 pieces (both 128 k chunks, 2 x 2304 B each)
                mctx.data_ty('w3_ty', (2 * 2304,), np.dtype[np.uint8])
                mctx.data_ty('w1_ty', (2 * 2304,), np.dtype[np.uint8])
            elif SPLIT:
                # A / B weight pieces of 4608 B (kernel/q1_split.h): 3 + 1 per core of a pair
                mctx.data_ty('w3_ty', (3 * 4608,), np.dtype[np.uint8])
                mctx.data_ty('w1_ty', (4608,), np.dtype[np.uint8])
            if SPLIT:
                for f in ("dequant_mm_e", "dequant_mm_o"):
                    mctx.func(f, [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w3_ty, mctx.w1_ty, mctx.w3_ty, mctx.w1_ty, mctx.y_acc_ty, mctx.K_div_k_ty, mctx.K_div_k_ty])
            else:
                mctx.func("dequant_mm_e", [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.w_ty, mctx.y_acc_ty, mctx.t_ty, mctx.K_div_k_ty, mctx.K_div_k_ty])
                mctx.func("dequant_mm_o", [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.w_ty, mctx.y_acc_ty, mctx.t_ty, mctx.K_div_k_ty, mctx.K_div_k_ty])

            mm_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]
            K_div_k_buffers = []
            rtp_activate_buffers = []

            for i in range(total_rows):
                for j in range(total_cols):
                    K_div_k_buffers.append(mctx.buffer(f"K_div_k_{mm_core[i][j].row}_{mm_core[i][j].col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True))
                    rtp_activate_buffers.append(mctx.buffer(f"rtp_act_{mm_core[i][j].row}_{mm_core[i][j].col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True))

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