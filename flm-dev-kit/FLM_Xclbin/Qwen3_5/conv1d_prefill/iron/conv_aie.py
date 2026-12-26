# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import os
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
from conv_tile import conv_cu, conv_memtile, conv_cu_blk, conv_memtile_blk

# tokens per DMA block (see kernel/conv.cc); the Makefile exports it
CONV_T = int(os.environ.get("CONV_T", "1"))
# Block design: L is the first buffer of bank 3, so the allocator puts it at the bank's start, 49152 (the host's
# l_address for conv_block in gen_seq_conv1d). A pinned address is not used: this toolchain shifts it by its own size.
L_MEM_BANK = 3


def round_up(x, multiple):
    return ((x + multiple - 1) // multiple) * multiple


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    
    d = 256

    w_dtype = np.dtype[bfloat16]
    x_dtype = np.dtype[bfloat16]
    o_dtype = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            # CONV_T > 1 (kernel/conv.cc): CONV_T tokens per x / o block, w carries the 3 conv state rows after the taps
            t = CONV_T
            w_rows = 7 if t > 1 else 4
            x_in_ty = mctx.data_ty('x_in_ty', (t * d, ), x_dtype)
            x_ty = mctx.data_ty('x_ty', (4, d), x_dtype)
            x_mem_ty = mctx.data_ty('x_mem_ty', (t, d * 4), x_dtype)
            w_ty = mctx.data_ty('w_ty', (w_rows, d * 4), w_dtype)
            w_mem_ty = mctx.data_ty('w_mem_ty', (w_rows, d * 4), w_dtype)

            o_ty = mctx.data_ty('o_ty', (t * d, ), o_dtype)
            o_mem_ty = mctx.data_ty('o_mem_ty', (t, d * 4), o_dtype)
            # block design: 64 bytes, so the buffers placed after L in bank 3 keep the 512-bit vector load alignment
            L_ty = mctx.data_ty('L_ty', (16 if t > 1 else 8,), np.dtype[np.int32])

            mctx.parameter('d', d)
            mctx.parameter('t', t)
            mctx.func("conv", [o_ty, o_ty, x_in_ty, x_in_ty, x_ty, w_ty, L_ty, T.i32(), T.i32()], link_with = "conv.o")

            for j in range(total_cols):
                memref.global_(f"x_{j}", T.memref(1 * d * 4, T.bf16()), sym_visibility = "public")
                memref.global_(f"w_{j}", T.memref(4 * d * 4, T.bf16()), sym_visibility = "public")
                memref.global_(f"o_{j}", T.memref(1 * d * 4, T.bf16()), sym_visibility = "public")

            conv_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            L_buffers = []
            # FLM_DLL writes this RTP at a fixed address
            # (detail/qwen3_5vl_npu/qwen3_5vl_npu_sequence.cpp:
            #  l_address = conv_block ? 49152 : 49664). The old build left it there
            # by luck of allocation order; upstream mlir-aie's allocator does not,
            # so pin it. CONV_T > 1 is the conv_block build.
            l_address = 49152 if t > 1 else 49664
            for i in range(total_rows):
                for j in range(total_cols):
                    L_buffers.append(mctx.buffer(f"L_buffer_{conv_core[i][j].row}_{conv_core[i][j].col}", conv_core[i][j], L_ty, use_write_rtp = True,
                                                 mem_bank = L_MEM_BANK if t > 1 else None,
                                                 address = l_address))

            for j in range(total_cols):
                for i in range(total_rows):
                    (conv_cu_blk if t > 1 else conv_cu)(CT[i][j], mctx)
                (conv_memtile_blk if t > 1 else conv_memtile)(MT[j], mctx)
        
            # x_in
            for j in range(total_cols):
                connect_dma(IT[j], MT[j], 0, 0)
                for i in range(total_rows):
                    connect_dma(MT[j], conv_core[i][j], i, 0)

            # # w_in
            for j in range(total_cols): 
                connect_dma(IT[j], MT[j], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[j], conv_core[i][j], 4, 1)
                    
            # o_out
            for j in range(total_cols):
                for i in range(total_rows):
                    connect_dma(conv_core[i][j], MT[j], 0, i + 2)
                connect_dma(MT[j], IT[j], 5, 0)

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()