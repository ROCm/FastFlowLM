# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Cohere Transcribe 2 Nano's boundary head: x' = a + b and its GroupNorm (one group over all frames), kernel/bnorm.cc.
# Each column's core (row 2) reads every frame twice for the statistics (every column computes the same ones), then
# writes x' and the normed rows of its segment. Rows 3 to 5 are not used.
#   a:   shim c MM2S0 -> core S2MM0 (blocks of BLK frames, ping / pong)
#   b:   shim c MM2S1 -> core S2MM1 (the parameter block, then blocks of BLK frames)
#   x':  core MM2S0 -> shim c S2MM0
#   xn:  core MM2S1 -> shim c S2MM1

import numpy as np

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import connect_dma, generate_tile_map, mlir_context
from bnorm_tile import bnorm_cu, C, BLK, PARAMS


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
            blk_ty = mctx.data_ty('blk_ty', (BLK * C, ), bf)
            params_ty = mctx.data_ty('params_ty', (PARAMS, ), bf)
            rtp_ty = mctx.data_ty('rtp_ty', (16,), np.dtype[np.int32])

            mctx.func("bnorm", [blk_ty] * 8 + [params_ty, rtp_ty], link_with = "bnorm.o")

            # The engine writes this RTP at a fixed address: package_rtp() in
            # FLM_DLL/detail/cohere_asr_npu/npu/cohere_asr_chain.cpp ("bnorm", 24576),
            # also locked in rtp_addresses.lock.txt. Upstream mlir-aie has no
            # --alloc-scheme=basic-sequential, so pin it explicitly.
            rtp_address = 24576
            for j in range(total_cols):
                mctx.buffer(f"rtp_bnorm_{CT[0][j].row}_{CT[0][j].col}", CT[0][j], rtp_ty, use_write_rtp = True, address = rtp_address)

            for j in range(total_cols):
                bnorm_cu(CT[0][j], mctx)

            for j in range(total_cols):
                connect_dma(IT[j], CT[0][j], 0, 0)    # a
                connect_dma(IT[j], CT[0][j], 1, 1)    # parameters, b
                connect_dma(CT[0][j], IT[j], 0, 0)    # x'
                connect_dma(CT[0][j], IT[j], 1, 1)    # xn

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()
