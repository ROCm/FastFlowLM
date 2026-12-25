# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Small MLIR-AIE helpers for Qwen4/moe_prefill."""

from aie.dialects import aie
from aie.dialects.aie import LockAction
from aie.ir import Block, InsertionPoint


def lock_acquire(lock, value: int):
    aie.use_lock(lock, LockAction.AcquireGreaterEqual, value=value)


def lock_release(lock, value: int):
    aie.use_lock(lock, LockAction.Release, value=value)


def packet_flow(pkt_id: int, src, dests, keep_pkt_header: bool = False):
    """Emit an aie.packet_flow from `src` = (tile, port, ch) to one or more `dests`."""
    op = aie.PacketFlowOp(ID=pkt_id, keep_pkt_header=keep_pkt_header)
    blk = Block.create_at_start(op.ports)
    with InsertionPoint(blk):
        aie.PacketSourceOp(src[0], src[1], src[2])
        for dst in dests:
            aie.PacketDestOp(dst[0], dst[1], dst[2])
        aie.EndOp()
    return op
