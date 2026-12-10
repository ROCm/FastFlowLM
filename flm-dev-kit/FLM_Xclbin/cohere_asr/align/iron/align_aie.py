# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Cohere Transcribe 2 Nano word alignment (kernel/align.cc) on one core of column 0.
#   in:  shim 0 MM2S0 -> core (0, 2) S2MM0, 4 KB elements ping / pong (parameters, CTC rows, back pointer blocks,
#        log-sigmoid table, boundary logits; the host's run-time sequence sends them in that order)
#   out: core (0, 2) MM2S0 -> shim 0 S2MM0, 4 KB elements ping / pong (back pointer blocks, result)
# No RTPs: the core waits for the parameter element.

import numpy as np

from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import connect_dma, generate_tile_map, lock_acquire, lock_release

EW = 1024           # 32-bit words per stream element
SCRATCH = 9632      # 32-bit words of the kernel's scratch (kernel/align.cc SCRATCH_WORDS)


def flow_arch():
    dev = aie.AIEDevice.npu2
    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(3, 1)
            ct = CT[0][0].tile
            elem_ty = np.ndarray[(EW,), np.dtype[np.int32]]
            scratch_ty = np.ndarray[(SCRATCH,), np.dtype[np.int32]]
            align = aie.external_func("align", [elem_ty, elem_ty, elem_ty, elem_ty, scratch_ty])

            in_bufs = [aie.buffer(tile = ct, datatype = elem_ty, name = f"in_{k}") for k in range(2)]
            out_bufs = [aie.buffer(tile = ct, datatype = elem_ty, name = f"out_{k}") for k in range(2)]
            scratch = aie.buffer(tile = ct, datatype = scratch_ty, name = "scratch")

            in_prod = aie.lock(ct, lock_id = 0, init = 2)
            in_cons = aie.lock(ct, lock_id = 1, init = 0)
            out_prod = aie.lock(ct, lock_id = 2, init = 2)
            out_cons = aie.lock(ct, lock_id = 3, init = 0)

            @aie.core(ct, link_with = "align.o", stack_size = 1024 * 4)
            def core_body():
                for _ in range_(0xFFFFFFFF):
                    align(in_bufs[0], in_bufs[1], out_bufs[0], out_bufs[1], scratch)

            @aie.mem(ct)
            def mem_body(block):
                aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0, dest = block[1], chain = block[3])
                for k in range(2):
                    with block[1 + k]:
                        lock_acquire(in_prod, 1)
                        aie.dma_bd(in_bufs[k])
                        lock_release(in_cons, 1)
                        aie.next_bd(block[2 - k])
                with block[3]:
                    aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0, dest = block[4], chain = block[6])
                for k in range(2):
                    with block[4 + k]:
                        lock_acquire(out_cons, 1)
                        aie.dma_bd(out_bufs[k])
                        lock_release(out_prod, 1)
                        aie.next_bd(block[5 - k])
                with block[6]:
                    aie.EndOp()

            connect_dma(IT[0], CT[0][0], 0, 0)
            connect_dma(CT[0][0], IT[0], 0, 0)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch()
