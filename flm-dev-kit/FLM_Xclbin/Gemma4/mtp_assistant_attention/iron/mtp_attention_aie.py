# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""IRON topology for the 4-head Gemma4 MTP attention kernel (mtp_attention.xclbin).

Columns 0..3 execute heads 0..3 in parallel (one compute tile per head at row 2):
  - Shim ch 0 -> MemTile ch 0 -> Compute ch 0: query head vector (512 BF16)
  - Shim ch 1 -> MemTile ch 1 -> Compute ch 1: streamed K tiles then V tiles (256 x 32 BF16)
  - Compute ch 0 -> MemTile ch 2 -> Shim ch 0: attention output vector (512 BF16)
  - RTP buffer pinned at compute-tile address 4128 (`RTP_mtp_attention_2_{0..3}`).
    The old mlir-aie fork added 32 to a requested `use_address`, so its 4096 landed at 4128.
    Upstream honours an explicit address exactly, so 4128 is written here.
"""

import numpy as np
from ml_dtypes import bfloat16

from aie.extras.context import mlir_mod
from aie.extras import types as T
import aie.dialects.aie as aie
from aie import ir
from aie.dialects import memref

from attention_tile import attention_compute_tile, attention_memtile
from utils import connect_dma, generate_tile_map, mlir_context


def build_module():
    with ir.Context(), mlir_mod() as module:

        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            shim_tiles, mem_tiles, compute_tiles = generate_tile_map(3, 4)

            mctx = mlir_context()
            input_ty = mctx.data_ty("input_ty", (512,), np.dtype[bfloat16])
            weight_ty = mctx.data_ty("weight_ty", (8192,), np.dtype[bfloat16])
            output_ty = mctx.data_ty("output_ty", (512,), np.dtype[bfloat16])
            accumulator_ty = mctx.data_ty("accumulator_ty", (32,), np.dtype[np.float32])
            rtp_ty = mctx.data_ty("rtp_ty", (8,), np.dtype[np.int32])
            query_ty = mctx.data_ty("query_ty", (512,), np.dtype[bfloat16])
            probabilities_ty = mctx.data_ty("probabilities_ty", (1024,), np.dtype[bfloat16])
            mctx.func(
                "mtp_attention",
                [
                    input_ty,
                    input_ty,
                    weight_ty,
                    weight_ty,
                    output_ty,
                    output_ty,
                    query_ty,
                    probabilities_ty,
                    accumulator_ty,
                    rtp_ty,
                ],
                # Upstream mlir-aie names the kernel object here, not on aie.core().
                link_with="mtp_attention.o",
            )
            # Keep public shim symbols in the xclbin metadata. The runtime binds
            # BOs through the normal instruction argument table.
            memref.global_("input", T.memref(512, T.bf16()), sym_visibility="public")
            memref.global_("weights", T.memref(8192, T.bf16()), sym_visibility="public")
            memref.global_("output", T.memref(512, T.bf16()), sym_visibility="public")

            for col in range(4):
                shim = shim_tiles[col]
                mem = mem_tiles[col]
                compute = compute_tiles[0][col]
                suffix = f"2_{col}"
                rtp = mctx.buffer(
                    f"RTP_mtp_attention_{suffix}",
                    compute,
                    rtp_ty,
                    use_write_rtp=True,
                    # 4128, not 4096: the engine writes here
                    # (FLM_DLL/detail/gemma4e_dflash/mtp_draft.cpp:38 kDefaultRtpAddr)
                    # and rtp_addresses.lock.txt records 4128.
                    use_address=4128,
                )

                attention_compute_tile(compute, mctx, rtp, suffix)
                attention_memtile(mem, mctx, suffix)

                connect_dma(shim, mem, 0, 0)
                connect_dma(mem, compute, 0, 0)
                connect_dma(shim, mem, 1, 1)
                connect_dma(mem, compute, 1, 1)
                connect_dma(compute, mem, 0, 2)
                connect_dma(mem, shim, 2, 0)

        print(module)


if __name__ == "__main__":
    build_module()
