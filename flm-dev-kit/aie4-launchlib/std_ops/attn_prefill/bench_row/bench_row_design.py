# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
#
# One-core bench of attn_prefill_row: q (32 KiB, step order) by DMA into L1; the K / V^T images of ND key blocks
# streamed from a mem tile ring to core stream port 1. Out: y (4 x 16 KiB fp32), ones + l, P of the last pass.
#
import argparse
import sys

import numpy as np

from aie.dialects.aie import (
    AIEDevice, DMAChannelDir, LockAction, WireBundle, buffer, core, device, external_func, flow, lock, mem,
    memtile_dma, packetflow, shim_dma_allocation, tile, use_lock,
)
from aie.dialects.aiex import npu_dma_memcpy_nd, npu_dma_wait, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.ir import AttrBuilder

from placed import Bd, Chain, dma_chains, dma_flow, vector

ap = argparse.ArgumentParser()
ap.add_argument("--nd", type=int, default=4, help="key blocks of 64 keys in the mem tile ring")
ap.add_argument("--stack", type=int, default=3072)
args = ap.parse_args()

ND = args.nd
PASS = 2                                   # key blocks a pass (P buffer)
W_WORDS = ND * 65536 // 4                  # per block: K images 32 KiB + V^T images 32 KiB
Q_WORDS, Y_WORDS, OL_WORDS, P_WORDS = 32768 // 4, 16384 // 4, 512 // 4, PASS * 8192 // 4
cfg_ty = vector(16, np.int32)
q_ty = vector(Q_WORDS, np.int32)
y_ty = vector(Y_WORDS, np.int32)
ol_ty = vector(OL_WORDS, np.int32)
p_ty = vector(P_WORDS, np.int32)
img_ty = vector(1024, np.int32)
w_ty = vector(W_WORDS, np.int32)
in_ty = vector(16 + Q_WORDS, np.int32)
out_ty = vector(4 * Y_WORDS + OL_WORDS + P_WORDS, np.int32)
OUT_BDS = 6

with mlir_mod_ctx() as ctx:

    @device(AIEDevice.npu3)
    def _():
        k = external_func("bench", inputs=[cfg_ty, q_ty, y_ty, y_ty, y_ty, y_ty, ol_ty, p_ty, img_ty, img_ty],
                          link_with="bench.o")
        shim, mt, ct = tile(0, 0), tile(0, 1), tile(0, 2)
        shim.attributes["controller_id"] = AttrBuilder.get("PacketInfoAttr")([0, 0])
        for ch in (0, 1):
            packetflow(0, shim, WireBundle.Control32, ch,
                       [{"dest": shim, "port": WireBundle.Controller32, "channel": 0}])

        cfg = buffer(ct, cfg_ty, name="cfg")
        q = buffer(ct, q_ty, name="q")
        y = [buffer(ct, y_ty, name=f"y{t}") for t in range(4)]
        ol = buffer(ct, ol_ty, name="ol")
        p = buffer(ct, p_ty, name="p")
        img = buffer(ct, img_ty, name="img")
        xb = buffer(ct, img_ty, name="xb")
        in_prod = lock(ct, lock_id=0, init=2)
        in_cons = lock(ct, lock_id=1, init=0)
        y_prod = lock(ct, lock_id=2, init=OUT_BDS)
        y_cons = lock(ct, lock_id=3, init=0)

        @core(ct, stack_size=args.stack)
        def _():
            use_lock(in_cons, LockAction.AcquireGreaterEqual, value=2)
            use_lock(y_prod, LockAction.AcquireGreaterEqual, value=OUT_BDS)
            k(cfg, q, y[0], y[1], y[2], y[3], ol, p, img, xb)
            use_lock(y_cons, LockAction.Release, value=OUT_BDS)
            use_lock(in_prod, LockAction.Release, value=2)

        @mem(ct)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, 0, [Bd(cfg, in_prod, in_cons), Bd(q, in_prod, in_cons)]),
                Chain(DMAChannelDir.MM2S, 0, [Bd(b, y_cons, y_prod) for b in (*y, ol, p)]),
            ])

        wm = buffer(mt, w_ty, name="wm")
        w_free, w_ready = lock(mt, init=1), lock(mt, init=0)

        @memtile_dma(mt)
        def _(block):
            dma_chains(block, [
                Chain(DMAChannelDir.S2MM, 0, [Bd(wm, w_free, w_ready)]),
                # the ring: one BD that takes and gives back the token (it replays forever once the fill is done)
                Chain(DMAChannelDir.MM2S, 0, [Bd(wm, w_ready, w_ready)]),
            ])

        flow(shim, WireBundle.DMA, 0, ct, WireBundle.DMA, 0)  # cfg, q
        dma_flow(ct, 0, shim, 0)  # out
        dma_flow(shim, 1, mt, 0)  # images
        flow(mt, WireBundle.DMA, 0, ct, WireBundle.Core, 1)
        shim_dma_allocation("in_0", shim, DMAChannelDir.MM2S, 0)
        shim_dma_allocation("w_0", shim, DMAChannelDir.MM2S, 1)
        shim_dma_allocation("out_0", shim, DMAChannelDir.S2MM, 0)

        @runtime_sequence(in_ty, w_ty, out_ty)
        def sequence(i, w, o):
            npu_dma_memcpy_nd(metadata="w_0", bd_id=1, mem=w, offsets=[0, 0, 0, 0], sizes=[1, 1, 1, W_WORDS],
                              strides=[0, 0, 0, 1])
            npu_dma_memcpy_nd(metadata="in_0", bd_id=0, mem=i, offsets=[0, 0, 0, 0], sizes=[1, 1, 1, 16 + Q_WORDS],
                              strides=[0, 0, 0, 1])
            npu_dma_memcpy_nd(metadata="out_0", bd_id=2, mem=o, offsets=[0, 0, 0, 0],
                              sizes=[1, 1, 1, 4 * Y_WORDS + OL_WORDS + P_WORDS], strides=[0, 0, 0, 1], issue_token=True)
            npu_dma_wait("out_0")

    res = ctx.module.operation.verify()
    if res is not True:
        sys.exit(f"verify: {res}")
    print(ctx.module)
