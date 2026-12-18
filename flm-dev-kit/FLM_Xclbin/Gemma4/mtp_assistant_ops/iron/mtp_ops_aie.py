# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""IRON topology for the single-column Gemma4 MTP vector-ops kernel (mtp_ops.xclbin).

Column 0 routes three single-buffered 4096-BF16 (8 KB) streams through MemTile (0, 1) to Core (0, 2):
  - Shim ch 0 -> MemTile ch 0 -> Compute ch 0: primary input x
  - Shim ch 1 -> MemTile ch 1 -> Compute ch 1: auxiliary input aux (weights, cos/sin, residual, or up)
  - Compute ch 0 -> MemTile ch 2 -> Shim ch 0: output y
  - RTP buffer pinned at compute-tile address 4128 (`RTP_mtp_ops_2_0`).
    The old mlir-aie fork added 32 to a requested `use_address`, so its 4096 landed at 4128.
    Upstream honours an explicit address exactly, so 4128 is written here.
"""

import numpy as np
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.dialects import memref
from aie.extras import types as T
from aie.extras.context import mlir_mod
from aie.helpers.dialects.scf import _for as range_
from aie import ir
from utils import connect_dma, generate_tile_map, mlir_context, lock_acquire, lock_release


def build_module():
    with ir.Context(), mlir_mod() as module:

        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            shims, mems, cores = generate_tile_map(3, 1)
            shim, mem, core = shims[0], mems[0], cores[0][0]
            mctx = mlir_context()
            ty = mctx.data_ty("ty", (4096,), np.dtype[bfloat16])
            rty = mctx.data_ty("rty", (8,), np.dtype[np.int32])
            # Upstream mlir-aie names the kernel object here, not on aie.core().
            fn = aie.external_func("mtp_ops", [ty, ty, ty, rty], link_with="mtp_ops.o")
            memref.global_("input", T.memref(4096, T.bf16()), sym_visibility="public")
            memref.global_("aux", T.memref(4096, T.bf16()), sym_visibility="public")
            memref.global_("output", T.memref(4096, T.bf16()), sym_visibility="public")
            # 4128, not 4096: the engine writes here
            # (FLM_DLL/detail/gemma4e_dflash/mtp_draft.cpp:38 kDefaultRtpAddr)
            # and rtp_addresses.lock.txt records 4128.
            rtp = mctx.buffer("RTP_mtp_ops_2_0", core, rty, use_write_rtp=True, use_address=4128)
            x = aie.buffer(core.tile, ty, name="ops_x")
            aux = aie.buffer(core.tile, ty, name="ops_aux")
            y = aie.buffer(core.tile, ty, name="ops_y")
            xp = aie.lock(core.tile, lock_id=0, init=1)
            xc = aie.lock(core.tile, lock_id=1, init=0)
            ap = aie.lock(core.tile, lock_id=2, init=1)
            ac = aie.lock(core.tile, lock_id=3, init=0)
            yp = aie.lock(core.tile, lock_id=4, init=1)
            yc = aie.lock(core.tile, lock_id=5, init=0)
            aie.lock(core.tile, lock_id=6, init=0)

            @aie.core(core.tile, stack_size=2048)
            def core_body():
                for _ in range_(0xFFFFFFFF):
                    fn(x, aux, y, rtp)

            @aie.mem(core.tile)
            def core_dma(b):
                aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=b[1], chain=b[2])
                with b[1]:
                    lock_acquire(xp, 1)
                    aie.dma_bd(x)
                    lock_release(xc, 1)
                    aie.next_bd(b[1])
                with b[2]:
                    aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=b[3], chain=b[4])
                with b[3]:
                    lock_acquire(ap, 1)
                    aie.dma_bd(aux)
                    lock_release(ac, 1)
                    aie.next_bd(b[3])
                with b[4]:
                    aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=b[5], chain=b[6])
                with b[5]:
                    lock_acquire(yc, 1)
                    aie.dma_bd(y)
                    lock_release(yp, 1)
                    aie.next_bd(b[5])
                with b[6]:
                    aie.EndOp()

            # Shim-to-core DMA via a memory tile, one 8KB buffer per stream.
            mx = aie.buffer(mem.tile, ty, name="ops_mem_x")
            ma = aie.buffer(mem.tile, ty, name="ops_mem_aux")
            my = aie.buffer(mem.tile, ty, name="ops_mem_y")
            locks = [aie.lock(mem.tile, lock_id=i, init=1 if i % 2 == 0 else 0) for i in range(6)]

            @aie.memtile_dma(mem.tile)
            def memory_dma(b):
                buffers = [mx, mx, ma, ma, my, my]
                for j in range(6):
                    source = j in (0, 2, 4)
                    direction = aie.DMAChannelDir.S2MM if source else aie.DMAChannelDir.MM2S
                    channel = (0, 0, 1, 1, 2, 2)[j]
                    if j == 0:
                        aie.dma_start(direction, channel, dest=b[1], chain=b[2])
                    else:
                        with b[2 * j]:
                            aie.dma_start(direction, channel, dest=b[2 * j + 1], chain=b[2 * j + 2])
                    with b[2 * j + 1]:
                        producer, consumer = locks[(j // 2) * 2 : (j // 2) * 2 + 2]
                        lock_acquire(producer if source else consumer, 1)
                        aie.dma_bd(buffers[j])
                        lock_release(consumer if source else producer, 1)
                        aie.next_bd(b[2 * j + 1])
                with b[12]:
                    aie.EndOp()

            connect_dma(shim, mem, 0, 0)
            connect_dma(mem, core, 0, 0)
            connect_dma(shim, mem, 1, 1)
            connect_dma(mem, core, 1, 1)
            connect_dma(core, mem, 0, 2)
            connect_dma(mem, shim, 2, 0)

        print(module)


if __name__ == "__main__":
    build_module()
