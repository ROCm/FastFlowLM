# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Parakeet block products with the activations kept on the array (fused data flow).

Y[M, N] = X[M, K] W[N, K]^T, bfp16 X and W, fp32 accumulation. One call computes a whole product in one round:
  core (2 + r, c) owns the rows of core row r (S strips of 16, S <= 6) and 64 columns of every 512-column N block.

  weights  shim c MM2S0 / MM2S1 (even / odd 128-k chunks of column c, one task each for the whole run)
           -> memtile c S2MM0 / S2MM1 (a ring of chunk slots) -> memtile c MM2S0 -> the 4 cores of column c, S2MM1
  y        core (2 + r, c) MM2S0 -> memtile 2r + c // 4, S2MM 2 + c % 4: core row r's activations live in memtiles
           2r and 2r + 1
  x        memtile 2r MM2S2 (reads its own memory and its east neighbour's) -> the 8 cores of core row r, S2MM0
  out      memtile c MM2S3 -> shim c S2MM0 (test read-back)
Every memtile descriptor, lock value and start queue is the host's (host/seq_gen.hpp); the design only routes and
pins the core buffers.
"""

import numpy as np

from aie.extras.context import mlir_mod_ctx
import aie.dialects.aie as aie
from aie.ir import IntegerAttr, IntegerType

from utils import connect_dma, core_link_kwargs, dma_bd_compat, generate_tile_map, lock_acquire, lock_release, mlir_context, range_

COLS, ROWS = 8, 4
MAX_STRIPS = 6
# core memory = 4 banks of 16 KB: x0, x1, w0, w1 each in its own bank (the multiply loop reads one x and one w
# buffer while the DMAs fill the other two). Keep in sync with kernel/gemm.h and host/seq_gen.hpp.
W_ADDR = (4096, 16384)    # 9216 B each: 64 columns x 128 k bfp16 (bank 0, bank 1)
STACK = 4096              # 0 .. STACK - 1 (the accurate SiLU spills ~2.8 KB)
SCRATCH_ADDR = 61952      # 1152 B: the bfp16 epilogue builds its half strip here (bank 3)
X_ADDR = (32768, 59648)   # 2304 B each: a bfp16 strip, 16 rows x 128 k (bank 2, bank 3)
ACC_ADDR = 35072          # 6 strips x 16 rows x 64 columns fp32 = 24 KB, y written in place (banks 2-3)
RTP_ADDR = 64000          # 2 slots x 8 int32, then the first-call flag and the core row
F1_ADDR, F1_BYTES = 13312, 3072   # glue scratch in the gaps after w0 and w1
F2_ADDR, F2_BYTES = 25600, 7168
W_PROD, W_CONS, X_PROD, X_CONS, Y_PROD, Y_CONS = 0, 1, 4, 5, 6, 7


def core_tile(ct, mctx):
    tile = ct.tile
    i32 = IntegerType.get_signless(32)

    def pinned(ty, name, address):
        return aie.buffer(tile=tile, datatype=ty, name=f"{name}_{ct.row}_{ct.col}", address=address)
    acc = pinned(mctx.acc_ty, "acc", ACC_ADDR)
    x = [pinned(mctx.x_ty, f"x{i}", X_ADDR[i]) for i in range(2)]
    w = [pinned(mctx.w_ty, f"w{i}", W_ADDR[i]) for i in range(2)]
    scratch = pinned(mctx.sc_ty, "scratch", SCRATCH_ADDR)
    f1 = pinned(mctx.f1_ty, "f1", F1_ADDR)
    f2 = pinned(mctx.f2_ty, "f2", F2_ADDR)
    rtp = mctx.buffers[f"rtp_{ct.row}_{ct.col}"]
    rtp.owner.attributes["address"] = IntegerAttr.get(i32, RTP_ADDR)

    w_prod = aie.lock(tile, lock_id=W_PROD, init=2)
    w_cons = aie.lock(tile, lock_id=W_CONS, init=0)
    x_prod = aie.lock(tile, lock_id=X_PROD, init=2)
    x_cons = aie.lock(tile, lock_id=X_CONS, init=0)
    y_prod = aie.lock(tile, lock_id=Y_PROD, init=MAX_STRIPS)
    y_cons = aie.lock(tile, lock_id=Y_CONS, init=0)

    @aie.core(tile, stack_size=STACK, **core_link_kwargs("gemm.o"))
    def core_body():
        for _ in range_(0xFFFFFFFF):
            mctx.gemm(acc, x[0], x[1], w[0], w[1], scratch, rtp, f1, f2)

    @aie.mem(tile)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
        for i in range(2):   # x: one bfp16 strip per buffer
            with block[1 + i]:
                lock_acquire(x_prod, 1)
                dma_bd_compat(x[i])
                lock_release(x_cons, 1)
                aie.next_bd(block[2 - i])
        with block[3]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])
        for i in range(2):   # w: one 128-k chunk of the core's 64 columns per buffer
            with block[4 + i]:
                lock_acquire(w_prod, 1)
                dma_bd_compat(w[i])
                lock_release(w_cons, 1)
                aie.next_bd(block[5 - i])
        # y: accumulator slot s (16 rows x 64 columns) leaves as four 16 x 16 bf16 blocks re-tiled to 16 rows of 64;
        # a bfp16 y is placed by the kernel so that it leaves first, in order (kernel/gemm.h epilogue_bfp16)
        with block[6]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[7 + MAX_STRIPS])
        for s in range(MAX_STRIPS):
            with block[7 + s]:
                lock_acquire(y_cons, 1)
                dma_bd_compat(acc, offset=1024 * s, len=512, dimensions=[(16, 8), (4, 128), (8, 1)])
                lock_release(y_prod, 1)
                aie.next_bd(block[7 + (s + 1) % MAX_STRIPS])
        with block[7 + MAX_STRIPS]:
            aie.EndOp()


def flow_arch():
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT, MT, CT = generate_tile_map(ROWS + 2, COLS)
            mctx = mlir_context()
            mctx.data_ty('acc_ty', (1024 * MAX_STRIPS,), np.dtype[np.float32])
            mctx.data_ty('x_ty', (2304,), np.dtype[np.uint8])
            mctx.data_ty('w_ty', (9216,), np.dtype[np.uint8])
            mctx.data_ty('sc_ty', (1152,), np.dtype[np.uint8])
            mctx.data_ty('rtp_ty', (32,), np.dtype[np.int32])
            mctx.data_ty('f1_ty', (F1_BYTES // 4,), np.dtype[np.float32])
            mctx.data_ty('f2_ty', (F2_BYTES // 4,), np.dtype[np.float32])
            mctx.func("gemm", [mctx.acc_ty, mctx.x_ty, mctx.x_ty, mctx.w_ty, mctx.w_ty, mctx.sc_ty, mctx.rtp_ty, mctx.f1_ty, mctx.f2_ty])

            for r in range(ROWS):
                for c in range(COLS):
                    t = CT[r][c]
                    mctx.buffer(f"rtp_{t.row}_{t.col}", t, mctx.rtp_ty, use_write_rtp=True)
            for r in range(ROWS):
                for c in range(COLS):
                    core_tile(CT[r][c], mctx)

            for c in range(COLS):
                connect_dma(IT[c], MT[c], 0, 0)
                connect_dma(IT[c], MT[c], 1, 1)
                for r in range(ROWS):
                    connect_dma(MT[c], CT[r][c], 0, 1)
                connect_dma(MT[c], IT[c], 3, 0)
            for r in range(ROWS):
                for c in range(COLS):
                    connect_dma(CT[r][c], MT[2 * r + c // 4], 0, 2 + c % 4)
                    connect_dma(MT[2 * r], CT[r][c], 2, 0)

        print(ctx.module)


if __name__ == "__main__":
    flow_arch()
