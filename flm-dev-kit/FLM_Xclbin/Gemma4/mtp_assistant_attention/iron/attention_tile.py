# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import aie.dialects.aie as aie
from aie.helpers.dialects.ext.scf import _for as range_

from utils import lock_acquire, lock_release, mlir_context, tile_with_location


def attention_compute_tile(tile: tile_with_location, mctx: mlir_context, rtp, suffix: str):
    ct = tile.tile
    input_ty = mctx.input_ty
    weight_ty = mctx.weight_ty
    output_ty = mctx.output_ty

    input_ping = aie.buffer(ct, input_ty, name=f"input_ping_{suffix}")
    input_pong = aie.buffer(ct, input_ty, name=f"input_pong_{suffix}")
    weight_ping = aie.buffer(ct, weight_ty, name=f"weight_ping_{suffix}")
    weight_pong = aie.buffer(ct, weight_ty, name=f"weight_pong_{suffix}")
    output_ping = aie.buffer(ct, output_ty, name=f"output_ping_{suffix}")
    output_pong = aie.buffer(ct, output_ty, name=f"output_pong_{suffix}")
    query = aie.buffer(ct, mctx.query_ty, name=f"query_{suffix}")
    probabilities = aie.buffer(ct, mctx.probabilities_ty, name=f"probabilities_{suffix}")
    accumulator = aie.buffer(ct, mctx.accumulator_ty, name=f"accumulator_{suffix}")

    input_prod = aie.lock(ct, lock_id=0, init=2)
    input_cons = aie.lock(ct, lock_id=1, init=0)
    weight_prod = aie.lock(ct, lock_id=2, init=2)
    weight_cons = aie.lock(ct, lock_id=3, init=0)
    output_prod = aie.lock(ct, lock_id=4, init=2)
    output_cons = aie.lock(ct, lock_id=5, init=0)
    aie.lock(ct, lock_id=6, init=0)

    @aie.core(ct, link_with="mtp_attention.o", stack_size=2048)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            mctx.mtp_attention(
                input_ping,
                input_pong,
                weight_ping,
                weight_pong,
                output_ping,
                output_pong,
                query,
                probabilities,
                accumulator,
                rtp,
            )

    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        with block[1]:
            lock_acquire(input_prod, 1)
            aie.dma_bd(input_ping)
            lock_release(input_cons, 1)
            aie.next_bd(block[2])
        with block[2]:
            lock_acquire(input_prod, 1)
            aie.dma_bd(input_pong)
            lock_release(input_cons, 1)
            aie.next_bd(block[1])

        with block[3]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
        with block[4]:
            lock_acquire(weight_prod, 1)
            aie.dma_bd(weight_ping)
            lock_release(weight_cons, 1)
            aie.next_bd(block[5])
        with block[5]:
            lock_acquire(weight_prod, 1)
            aie.dma_bd(weight_pong)
            lock_release(weight_cons, 1)
            aie.next_bd(block[4])

        with block[6]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
        with block[7]:
            lock_acquire(output_cons, 1)
            aie.dma_bd(output_ping)
            lock_release(output_prod, 1)
            aie.next_bd(block[8])
        with block[8]:
            lock_acquire(output_cons, 1)
            aie.dma_bd(output_pong)
            lock_release(output_prod, 1)
            aie.next_bd(block[7])
        with block[9]:
            aie.EndOp()


def attention_memtile(tile: tile_with_location, mctx: mlir_context, suffix: str):
    mt = tile.tile
    input_ty = mctx.input_ty
    weight_ty = mctx.weight_ty
    output_ty = mctx.output_ty

    input_ping = aie.buffer(mt, input_ty, name=f"mt_input_ping_{suffix}")
    input_pong = aie.buffer(mt, input_ty, name=f"mt_input_pong_{suffix}")
    weight_ping = aie.buffer(mt, weight_ty, name=f"mt_weight_ping_{suffix}")
    weight_pong = aie.buffer(mt, weight_ty, name=f"mt_weight_pong_{suffix}")
    output_ping = aie.buffer(mt, output_ty, name=f"mt_output_ping_{suffix}")
    output_pong = aie.buffer(mt, output_ty, name=f"mt_output_pong_{suffix}")

    input_prod = aie.lock(mt, lock_id=0, init=2)
    input_cons = aie.lock(mt, lock_id=1, init=0)
    weight_prod = aie.lock(mt, lock_id=2, init=2)
    weight_cons = aie.lock(mt, lock_id=3, init=0)
    output_prod = aie.lock(mt, lock_id=4, init=2)
    output_cons = aie.lock(mt, lock_id=5, init=0)

    @aie.memtile_dma(mt)
    def dma_body(block):
        aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
        with block[1]:
            lock_acquire(input_prod, 1)
            aie.dma_bd(input_ping)
            lock_release(input_cons, 1)
            aie.next_bd(block[2])
        with block[2]:
            lock_acquire(input_prod, 1)
            aie.dma_bd(input_pong)
            lock_release(input_cons, 1)
            aie.next_bd(block[1])

        with block[3]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
        with block[4]:
            lock_acquire(input_cons, 1)
            aie.dma_bd(input_ping)
            lock_release(input_prod, 1)
            aie.next_bd(block[5])
        with block[5]:
            lock_acquire(input_cons, 1)
            aie.dma_bd(input_pong)
            lock_release(input_prod, 1)
            aie.next_bd(block[4])

        with block[6]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[7], chain=block[9])
        with block[7]:
            lock_acquire(weight_prod, 1)
            aie.dma_bd(weight_ping)
            lock_release(weight_cons, 1)
            aie.next_bd(block[8])
        with block[8]:
            lock_acquire(weight_prod, 1)
            aie.dma_bd(weight_pong)
            lock_release(weight_cons, 1)
            aie.next_bd(block[7])

        with block[9]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 1, dest=block[10], chain=block[12])
        with block[10]:
            lock_acquire(weight_cons, 1)
            aie.dma_bd(weight_ping)
            lock_release(weight_prod, 1)
            aie.next_bd(block[11])
        with block[11]:
            lock_acquire(weight_cons, 1)
            aie.dma_bd(weight_pong)
            lock_release(weight_prod, 1)
            aie.next_bd(block[10])

        with block[12]:
            aie.dma_start(aie.DMAChannelDir.S2MM, 2, dest=block[13], chain=block[15])
        with block[13]:
            lock_acquire(output_prod, 1)
            aie.dma_bd(output_ping)
            lock_release(output_cons, 1)
            aie.next_bd(block[14])
        with block[14]:
            lock_acquire(output_prod, 1)
            aie.dma_bd(output_pong)
            lock_release(output_cons, 1)
            aie.next_bd(block[13])

        with block[15]:
            aie.dma_start(aie.DMAChannelDir.MM2S, 2, dest=block[16], chain=block[18])
        with block[16]:
            lock_acquire(output_cons, 1)
            aie.dma_bd(output_ping)
            lock_release(output_prod, 1)
            aie.next_bd(block[17])
        with block[17]:
            lock_acquire(output_cons, 1)
            aie.dma_bd(output_pong)
            lock_release(output_prod, 1)
            aie.next_bd(block[16])
        with block[18]:
            aie.EndOp()
