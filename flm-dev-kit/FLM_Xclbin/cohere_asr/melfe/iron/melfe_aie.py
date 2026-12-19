# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Cohere Transcribe 2 Nano's feature extractor around its STFT product (a gemm call), kernel/melfe.cc: PRE (dither,
# preemphasis, each sample as two bf16), LOGMEL (power, mel filterbank, log, partial sums), NORM (per-bin normalisation).
# One core per column (row 2), each on its segment; rows 3 to 5 are not used.
#   a:  shim c MM2S0 -> core S2MM0      b:  shim c MM2S1 -> core S2MM1
#   x:  core MM2S0 -> shim c S2MM0      n:  core MM2S1 -> shim c S2MM1

import numpy as np

from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie

from utils import connect_dma, generate_tile_map, mlir_context
from melfe_tile import melfe_cu, BLK_WORDS, PARAM_WORDS, SCRATCH_WORDS


def flow_arch():
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4

    i32 = np.dtype[np.int32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            blk_ty = mctx.data_ty('blk_ty', (BLK_WORDS, ), i32)
            params_ty = mctx.data_ty('params_ty', (PARAM_WORDS, ), i32)
            scratch_ty = mctx.data_ty('scratch_ty', (SCRATCH_WORDS, ), i32)
            rtp_ty = mctx.data_ty('rtp_ty', (16,), i32)

            mctx.func("melfe", [blk_ty] * 8 + [params_ty, scratch_ty, rtp_ty], link_with = "melfe.o")

            # The engine writes this RTP at a fixed address: package_rtp() in
            # FLM_DLL/detail/cohere_asr_npu/npu/cohere_asr_chain.cpp ("melfe", 45056),
            # also locked in rtp_addresses.lock.txt. Upstream mlir-aie has no
            # --alloc-scheme=basic-sequential, so pin it explicitly.
            rtp_address = 45056
            for j in range(total_cols):
                mctx.buffer(f"rtp_melfe_{CT[0][j].row}_{CT[0][j].col}", CT[0][j], rtp_ty, use_write_rtp = True, address = rtp_address)

            for j in range(total_cols):
                melfe_cu(CT[0][j], mctx)

            for j in range(total_cols):
                connect_dma(IT[j], CT[0][j], 0, 0)
                connect_dma(IT[j], CT[0][j], 1, 1)
                connect_dma(CT[0][j], IT[j], 0, 0)
                connect_dma(CT[0][j], IT[j], 1, 1)

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()
