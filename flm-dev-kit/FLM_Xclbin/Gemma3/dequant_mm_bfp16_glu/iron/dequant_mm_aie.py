# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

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

def flow_arch(m = 128):
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    k = 512
    n = 64
    
    m_slice = 16
    k_slice = 256
    n_slice = 32
    y_slice = 512

    x_dtype = np.dtype[bfloat16]
    w_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[bfloat16]
    y_acc_dtype = np.dtype[np.float32]
    qw_dtype = np.dtype[np.uint32]

    # Q4_1 is 5 bits per weight: half a byte of quant plus a bf16 scale and a
    # bf16 min per 32-weight group, i.e. 5120 B for a 32x256 block.  The buffers
    # are typed uint32, hence the extra // 4.
    q4_1_bpw = 5
    qw_size = k_slice * n_slice * q4_1_bpw // 8 // 4
    qw_mem_size = k * n * q4_1_bpw // 8 // 4
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(4 + 2, 8)

            mctx = mlir_context()
            # X arrives as bfp16ebs8 tiles (9 bytes per 8 values), already in the order the core eats them; both buffers are sized as bf16 words
            # core: 16 rows x 128 k = 32 tiles of 72 B = 2304 B;  memtile: m rows x 512 k = 8 m tiles = 576 m B
            x_ty = mctx.data_ty('x_ty', (9, 128), x_dtype)
            x_mem_ty = mctx.data_ty('x_mem_ty', (72, 4 * m), x_dtype)
            qw_ty = mctx.data_ty('qw_ty', (qw_size, 1), qw_dtype)
            # two n slices of bfp16ebs8 tiles (1.125 bytes per weight), sized as bf16 words: 2 * n_slice * k_slice * 9 / 8 / 2
            w_ty = mctx.data_ty('w_ty', (2 * n_slice * 9 // 16, k_slice), w_dtype) 
            qw_mem_ty = mctx.data_ty('qw_mem_ty', (qw_mem_size, 1), qw_dtype)
            y_ty = mctx.data_ty('y_ty', (y_slice,), y_dtype)
            y_acc_ty = mctx.data_ty('y_acc_ty', (m * n, ), y_acc_dtype)
            y_mem_ty = mctx.data_ty('y_mem_ty', (m, n * 4), y_dtype)
            K_div_k_ty = mctx.data_ty('K_div_k_ty', (16, ), np.dtype[np.int32])
            # pass A's product of a GLU pair: m rows x 32 channels, kept while pass B runs
            glu_ty = mctx.data_ty('glu_ty', (m * n // 2, ), y_dtype)

            mctx.parameter('m', m)
            mctx.parameter('k', k)
            mctx.parameter('n', n)
            mctx.parameter('m_slice', m_slice)
            mctx.parameter('k_slice', k_slice)
            mctx.parameter('n_slice', n_slice)
            mctx.parameter('qw_size', qw_size)
            mctx.parameter('qw_mem_size', qw_mem_size)

            mctx.func("dequant_mm_e", [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.y_acc_ty, mctx.K_div_k_ty, mctx.K_div_k_ty, mctx.glu_ty], link_with = "dequant_mm_e.o")
            mctx.func("dequant_mm_o", [mctx.y_ty, mctx.y_ty, mctx.x_ty, mctx.x_ty, mctx.qw_ty, mctx.qw_ty, mctx.w_ty, mctx.y_acc_ty, mctx.K_div_k_ty, mctx.K_div_k_ty, mctx.glu_ty], link_with = "dequant_mm_o.o")

            mm_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]
            K_div_k_buffers = []
            rtp_activate_buffers = []

            # The gemma_npu engine writes these two RTPs while the kernel runs,
            # at addresses compiled into it. Rows 2 and 4 take the "even" pair,
            # rows 3 and 5 the "odd" pair.
            #   FLM_DLL/detail/gemma_npu/gemma_bfp_gemm.hpp:46-47
            #     VARIANT_M64_GLU = {64, 56576, 9216, 49664, 49728}
            #     VARIANT_M32_GLU = {32, 14592, 23552, 39424, 39488}
            #     (rows_per_core, ct_even, act_even, ct_odd, act_odd)
            #   written by write_rtps(), same file :216-232
            # The old build kept them in place with --alloc-scheme=basic-
            # sequential, which upstream mlir-aie removed, so pin them. These
            # are the numbers in FLM_Xclbin/rtp_addresses.lock.txt too.
            rtp_variant = {
                64: {"K_div_k_even": 56576, "rtp_act_even": 9216,  "K_div_k_odd": 49664, "rtp_act_odd": 49728},
                32: {"K_div_k_even": 14592, "rtp_act_even": 23552, "K_div_k_odd": 39424, "rtp_act_odd": 39488},
            }[m]

            for i in range(total_rows):
                for j in range(total_cols):
                    parity = "even" if mm_core[i][j].row % 2 == 0 else "odd"
                    K_div_k_buffers.append(mctx.buffer(f"K_div_k_{mm_core[i][j].row}_{mm_core[i][j].col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True, address = rtp_variant[f"K_div_k_{parity}"]))
                    rtp_activate_buffers.append(mctx.buffer(f"rtp_act_{mm_core[i][j].row}_{mm_core[i][j].col}", mm_core[i][j], K_div_k_ty, use_write_rtp = True, address = rtp_variant[f"rtp_act_{parity}"]))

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
    # MODEL_TYPE (first argument): one containing _M64 / _M32 gives each core row 64 / 32 batch rows (no 128-row build)
    model_type = sys.argv[1] if len(sys.argv) > 1 else ""
    if "_M64" in model_type:
        m = 64
    elif "_M32" in model_type:
        m = 32
    else:
        sys.exit("MODEL_TYPE must contain _M32 or _M64: the 128-row build has no room for the GLU pair (README)")
    flow_arch(m)
