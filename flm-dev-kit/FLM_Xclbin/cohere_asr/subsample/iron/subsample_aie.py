# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Cohere Transcribe 2 Nano subsampler convolutions (kernel/subsample.cc). A column takes a segment of output rows, its
# four cores 64 of the 256 channels each.
#   x:  shim c MM2S0 -> memtile S2MM0 (one row [32 px][256 ch], ping / pong) -> MM2S0..3 -> core S2MM0 ([32 px][64 ch])
#   b:  shim c MM2S1 -> memtile S2MM1 -> MM2S4, broadcast to the 4 cores' S2MM1 in blocks of 192: the parameters, then
#       (stem mode) the mel rows
#   y:  core MM2S0 ([16 px][64 ch]) -> memtile S2MM2..5 (into [16 px][256 ch]) -> MM2S5 -> shim c S2MM0

import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.dialects import memref

from utils import connect_dma, generate_tile_map, mlir_context
from subsample_tile import subsample_cu, subsample_memtile, CH, X_PX, O_PX, BLOCK, RING, PARAMS, MEL


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    bf = np.dtype[bfloat16]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            x_in_ty = mctx.data_ty('x_in_ty', (X_PX * CH, ), bf)
            x_mem_ty = mctx.data_ty('x_mem_ty', (X_PX * 4 * CH, ), bf)
            b_ty = mctx.data_ty('b_ty', (BLOCK, ), bf)
            o_ty = mctx.data_ty('o_ty', (O_PX * CH, ), bf)
            o_mem_ty = mctx.data_ty('o_mem_ty', (O_PX * 4 * CH, ), bf)
            ring_ty = mctx.data_ty('ring_ty', (RING, ), bf)
            params_ty = mctx.data_ty('params_ty', (PARAMS, ), bf)
            mel_ty = mctx.data_ty('mel_ty', (MEL, ), bf)
            rtp_ty = mctx.data_ty('rtp_ty', (16,), np.dtype[np.int32])

            mctx.func("subsample", [o_ty, o_ty, x_in_ty, x_in_ty, b_ty, ring_ty, params_ty, mel_ty, rtp_ty, T.i32()], link_with = "subsample.o")

            for j in range(total_cols):
                memref.global_(f"x_{j}", T.memref(X_PX * 4 * CH, T.bf16()), sym_visibility = "public")
                memref.global_(f"b_{j}", T.memref(BLOCK, T.bf16()), sym_visibility = "public")
                memref.global_(f"o_{j}", T.memref(O_PX * 4 * CH, T.bf16()), sym_visibility = "public")

            # The engine writes this RTP at a fixed address: package_rtp() in
            # FLM_DLL/detail/cohere_asr_npu/npu/cohere_asr_chain.cpp ("sub", 57728),
            # also locked in rtp_addresses.lock.txt. Upstream mlir-aie has no
            # --alloc-scheme=basic-sequential, so pin it explicitly.
            rtp_address = 57728
            for i in range(total_rows):
                for j in range(total_cols):
                    mctx.buffer(f"rtp_subsample_{CT[i][j].row}_{CT[i][j].col}", CT[i][j], rtp_ty, use_write_rtp = True, address = rtp_address)

            for j in range(total_cols):
                for i in range(total_rows):
                    subsample_cu(CT[i][j], mctx)
                subsample_memtile(MT[j], mctx)

            for j in range(total_cols):
                connect_dma(IT[j], MT[j], 0, 0)       # x
                connect_dma(IT[j], MT[j], 1, 1)       # broadcast blocks
                for i in range(total_rows):
                    connect_dma(MT[j], CT[i][j], i, 0)
                    connect_dma(MT[j], CT[i][j], 4, 1)
                    connect_dma(CT[i][j], MT[j], 0, i + 2)
                connect_dma(MT[j], IT[j], 5, 0)       # y

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()
