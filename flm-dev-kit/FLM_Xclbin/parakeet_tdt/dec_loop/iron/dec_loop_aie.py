# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Parakeet TDT greedy loop on the array, free mode (code notes: ../README.md).
#
# 32 cores (c, r), c = 0..7, r = 2..5: L cores rows 2/4 (LSTM units, projector rows, head rows), B cores rows 3/5 (head
# rows), hub (0,3) (the loop). Plus:
#   L2 (all 8 memtiles, one linear image, dec_layout.py): P = the whole lap of (0,2); U_c = embedding table slice c +
#   the resident chunks of (c,4); V_c = the resident chunks of (c,2). Memtile c MM2S0 streams U_c to (c,5) S2MM0,
#   MM2S1 streams V_c to (c,3) S2MM0 (P to (0,2) for c = 0), forever, held back only by the consumers' locks.
#   The host loads L2 each launch: shim c MM2S0/1 -> memtile c S2MM0/1 (packets 1/2, BDs written by the sequence).
#   Shim c MM2S0 (c >= 1) -> (c,2) S2MM0 (packet 3); shim c MM2S1 -> (c,4) S2MM0 (packet 4); shim 0 MM2S0 -> hub.
#   Control packets (mode (a)): (0,4) MM2S0 sends id 10 -> shims 1..7 and id 11 -> shims 0..7 (TileControl).
#   "python3 dec_loop_aie.py e" (= dec_loop_e_aie.py) = E' (dec_layout_e.py): no table in L2, (0,4) sends 4 packets
#   per step (dims of shim BDs 8/9, then pushes 8/9, which chain to the lap BDs 4/5).
#   "python3 dec_loop_aie.py v3" (= dec_loop_v3_aie.py) = E' for v3 (8192 tokens): the lap BDs chain to the head BDs
#   10/11 (the streamed head rows); a joint step without a predictor step pushes 10/11 (the hub sets the values of
#   packets C/D, two more hub arguments). Larger L core state (the streamed rows' bias).
import os
import sys

import numpy as np
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
from aie.helpers.dialects.scf import _for as range_
from aie.ir import Block, InsertionPoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
V3 = len(sys.argv) > 1 and sys.argv[1] == "v3"
E_MODE = len(sys.argv) > 1 and sys.argv[1] in ("e", "v3")
if E_MODE:
    import dec_layout_e as L
else:
    import dec_layout as L
OBJ = "_v3.o" if V3 else "_e.o" if E_MODE else ".o"

COLS = 8
WS = 43136
LSTATE = 7040 if V3 else 5120
WCHUNK = L.WCHUNK
MSG = 1344
REC = 1344
OUT = 4288
DEC = 2560

(W_PROD, W_CONS, M_PROD, M_CONS, O_PROD, O_CONS, RTP_SYNC, G_FULL, HEAD_READY, Q_PROD, Q_CONS, RES_GO, CTRL_GO, CTRL_D,
 CTRL_SENT) = range(15)
LOCK_INIT = {W_PROD: 2, M_PROD: 2, O_PROD: 2, Q_PROD: 1, CTRL_SENT: 1}
PKT_LOAD0, PKT_LOAD1, PKT_CORE0, PKT_CORE1, PKT_CTRL0, PKT_CTRL1 = 1, 2, 3, 4, 10, 11
SHIM_MM2S0_TQ, SHIM_MM2S1_TQ = 0x1D214, 0x1D21C
SHIM_LAP_BD0, SHIM_LAP_BD1 = 4, 5


def parity_hdr(addr, beats=1, op=0, sid=0):
    h = (sid << 24) | (op << 22) | ((beats - 1) << 20) | addr
    if bin(h).count("1") % 2 == 0:
        h |= 1 << 31
    return np.array([h], np.uint32).view(np.int32)[0]


def u8(n):
    return np.ndarray[(n,), np.dtype[np.uint8]]


def i32(n):
    return np.ndarray[(n,), np.dtype[np.int32]]


def lock_acq(lock, v=1):
    aie.use_lock(lock, aie.LockAction.AcquireGreaterEqual, value=v)


def lock_rel(lock, v=1):
    aie.use_lock(lock, aie.LockAction.Release, value=v)


def ring(block, first, bufs, prod, cons):
    n = len(bufs)
    for i in range(n):
        with block[first + i]:
            lock_acq(prod)
            aie.dma_bd(bufs[i])
            lock_rel(cons)
            aie.next_bd(block[first + (i + 1) % n])
    return first + n


def multicast(pkt_id, src, src_port, src_ch, dests):
    # Upstream mlir-aie gave aie.packet_flow an optional list of via waypoints,
    # so the raw op builder now takes `vias` as a positional operand list. This
    # flow has no waypoints, so the list is empty.
    op = aie.PacketFlowOp(ID=pkt_id, vias=[])
    bb = Block.create_at_start(op.ports)
    with InsertionPoint(bb):
        aie.PacketSourceOp(src, src_port, src_ch)
        for t, port, ch in dests:
            aie.PacketDestOp(t, port, ch)
        aie.EndOp()


def design():
    with mlir_mod_ctx() as ctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            IT = [aie.tile(c, 0) for c in range(COLS)]
            MT = [aie.tile(c, 1) for c in range(COLS)]
            CT = [[aie.tile(c, r) for r in range(2, 6)] for c in range(COLS)]

            ws_ty, ls_ty = u8(WS), u8(LSTATE)
            wc_ty, msg_ty, rec_ty, out_ty, dec_ty = u8(WCHUNK), u8(MSG), u8(REC), u8(OUT), u8(DEC)

            # Upstream mlir-aie names the object file on the external_func
            # declaration, not on the core; aie-assign-core-link-files then
            # follows each core's call edges to find the objects it needs.
            lcore = aie.external_func("lcore", [ws_ty, ws_ty, ws_ty, ls_ty, wc_ty, wc_ty, wc_ty, wc_ty, msg_ty, msg_ty,
                                                T.i32(), T.i32()], link_with="lcore" + OBJ)
            bcore = aie.external_func("bcore", [ws_ty, ws_ty, wc_ty, wc_ty, msg_ty, msg_ty, T.i32(), T.i32()],
                                      link_with="bcore" + OBJ)
            hub_args = [ws_ty, dec_ty, rec_ty, rec_ty, msg_ty, msg_ty, out_ty, ws_ty, ls_ty]
            if E_MODE:
                hub_args += [i32(3), i32(3)]
            if V3:
                hub_args += [i32(2), i32(2)]
            hub = aie.external_func("hub", hub_args + [T.i32(), T.i32()], link_with="hub" + OBJ)

            l2 = [aie.buffer(tile=MT[c], datatype=u8(L.MT_CHUNKS[c] * WCHUNK), name=f"l2_{c}") for c in range(COLS)]

            ws, ls, ring0, locks = {}, {}, {}, {}
            for c in range(COLS):
                for r in range(2, 6):
                    t = CT[c][r - 2]
                    ws[(c, r)] = aie.buffer(tile=t, datatype=ws_ty, name=f"ws_{c}_{r}")
                    init = dict(LOCK_INIT)
                    if E_MODE and (c, r) == (0, 4):
                        init[O_PROD] = 0
                    locks[(c, r)] = {i: aie.lock(t, lock_id=i, init=init.get(i, 0)) for i in range(15)}
                    if (c, r) == (0, 3):
                        ring0[(c, r)] = [aie.buffer(tile=t, datatype=rec_ty, name=f"rec{i}") for i in range(2)]
                        hub_p2 = [aie.buffer(tile=t, datatype=wc_ty, name=f"p2_{i}") for i in range(2)]
                    else:
                        ring0[(c, r)] = [aie.buffer(tile=t, datatype=wc_ty, name=f"w{i}_{c}_{r}") for i in range(2)]
                    if r in (2, 4):
                        ls[(c, r)] = aie.buffer(tile=t, datatype=ls_ty, name=f"ls_{c}_{r}")
                    if E_MODE and (c, r) == (0, 4):
                        ctrl_e = [aie.buffer(tile=t, datatype=i32(3), name="ctrlA",
                                             initial_value=np.array([parity_hdr(0x1D000 + 0x20 * 8 + 16, beats=2), 0, 0], np.int32)),
                                  aie.buffer(tile=t, datatype=i32(3), name="ctrlB",
                                             initial_value=np.array([parity_hdr(0x1D000 + 0x20 * 9 + 16, beats=2), 0, 0], np.int32)),
                                  aie.buffer(tile=t, datatype=i32(2), name="ctrlC",
                                             initial_value=np.array([parity_hdr(SHIM_MM2S0_TQ), 8], np.int32)),
                                  aie.buffer(tile=t, datatype=i32(2), name="ctrlD",
                                             initial_value=np.array([parity_hdr(SHIM_MM2S1_TQ), 9], np.int32))]

            for c in range(COLS):
                for r in range(2, 6):
                    t = CT[c][r - 2]
                    Lk = locks[(c, r)]
                    if (c, r) == (0, 3):
                        dec = aie.buffer(tile=t, datatype=dec_ty, name="dec_hub")
                        rb = ring0[(c, r)]
                        ob = [aie.buffer(tile=t, datatype=msg_ty, name=f"bc{i}") for i in range(2)]
                        qb = aie.buffer(tile=t, datatype=out_ty, name="outb")
                        ws02, ls02 = ws[(0, 2)], ls[(0, 2)]

                        @aie.core(t, stack_size=4096)
                        def core_body():
                            for _ in range_(0xFFFFFFFF):
                                if V3:
                                    hub(ws[(0, 3)], dec, rb[0], rb[1], ob[0], ob[1], qb, ws02, ls02, ctrl_e[0], ctrl_e[1],
                                        ctrl_e[2], ctrl_e[3], 0, 3)
                                elif E_MODE:
                                    hub(ws[(0, 3)], dec, rb[0], rb[1], ob[0], ob[1], qb, ws02, ls02, ctrl_e[0], ctrl_e[1], 0, 3)
                                else:
                                    hub(ws[(0, 3)], dec, rb[0], rb[1], ob[0], ob[1], qb, ws02, ls02, 0, 3)

                        @aie.mem(t)
                        def mem_body(block):
                            aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                            ring(block, 1, rb, Lk[W_PROD], Lk[W_CONS])
                            with block[3]:
                                aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
                            ring(block, 4, ob, Lk[O_CONS], Lk[O_PROD])
                            with block[6]:
                                aie.dma_start(aie.DMAChannelDir.MM2S, 1, dest=block[7], chain=block[8])
                            ring(block, 7, [qb], Lk[Q_CONS], Lk[Q_PROD])
                            with block[8]:
                                aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[9], chain=block[11])
                            ring(block, 9, hub_p2, Lk[M_PROD], Lk[M_CONS])
                            with block[11]:
                                aie.EndOp()
                        continue

                    mb = [aie.buffer(tile=t, datatype=msg_ty, name=f"msg{i}_{c}_{r}") for i in range(2)]
                    rb = ring0[(c, r)]
                    if r == 2:
                        parent = ws[(c, 3)]
                    elif r == 3:
                        parent = ws[(c - 1, 3)]
                    else:
                        parent = ws[(c, r - 1)]

                    if r in (2, 4):
                        above = ws[(c, r + 1)]
                        north_ring = hub_p2 if (c, r) == (0, 2) else ring0[(c, r + 1)]
                        ctrl = None
                        if E_MODE and (c, r) == (0, 4):
                            ctrl = ctrl_e
                        elif (c, r) == (0, 4):
                            ctrl = [aie.buffer(tile=t, datatype=i32(2), name="ctrlA",
                                               initial_value=np.array([parity_hdr(SHIM_MM2S0_TQ), SHIM_LAP_BD0], np.int32)),
                                    aie.buffer(tile=t, datatype=i32(2), name="ctrlB",
                                               initial_value=np.array([parity_hdr(SHIM_MM2S1_TQ), SHIM_LAP_BD1], np.int32))]

                        def make_l(c=c, r=r, t=t, Lk=Lk, mb=mb, rb=rb, parent=parent, above=above, north_ring=north_ring,
                                   ctrl=ctrl):
                            @aie.core(t, stack_size=4096)
                            def core_body():
                                for _ in range_(0xFFFFFFFF):
                                    lcore(ws[(c, r)], parent, above, ls[(c, r)], rb[0], rb[1], north_ring[0],
                                          north_ring[1], mb[0], mb[1], c, r)

                            @aie.mem(t)
                            def mem_body(block):
                                aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                                ring(block, 1, rb, Lk[W_PROD], Lk[W_CONS])
                                with block[3]:
                                    aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[4],
                                                  chain=block[6] if ctrl else block[9])
                                ring(block, 4, mb, Lk[M_PROD], Lk[M_CONS])
                                end = 9
                                if ctrl and len(ctrl) == 4:
                                    end = 11
                                    with block[6]:
                                        aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[7], chain=block[end])
                                    steps = [(CTRL_GO, 0, PKT_CTRL1, CTRL_D), (CTRL_D, 1, PKT_CTRL1, O_PROD),
                                             (O_PROD, 2, PKT_CTRL0, O_CONS), (O_CONS, 3, PKT_CTRL1, CTRL_SENT)]
                                    for k, (la, bi, pk, lr) in enumerate(steps):
                                        with block[7 + k]:
                                            lock_acq(Lk[la])
                                            aie.dma_bd(ctrl[bi], packet=(0, pk))
                                            lock_rel(Lk[lr])
                                            aie.next_bd(block[7 + (k + 1) % 4])
                                elif ctrl:
                                    with block[6]:
                                        aie.dma_start(aie.DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
                                    with block[7]:
                                        lock_acq(Lk[CTRL_GO])
                                        aie.dma_bd(ctrl[0], packet=(0, PKT_CTRL0))
                                        lock_rel(Lk[CTRL_D])
                                        aie.next_bd(block[8])
                                    with block[8]:
                                        lock_acq(Lk[CTRL_D])
                                        aie.dma_bd(ctrl[1], packet=(0, PKT_CTRL1))
                                        lock_rel(Lk[CTRL_SENT])
                                        aie.next_bd(block[7])
                                with block[end]:
                                    aie.EndOp()

                        make_l()
                    else:
                        def make_b(c=c, r=r, t=t, Lk=Lk, mb=mb, rb=rb, parent=parent):
                            @aie.core(t, stack_size=4096)
                            def core_body():
                                for _ in range_(0xFFFFFFFF):
                                    bcore(ws[(c, r)], parent, rb[0], rb[1], mb[0], mb[1], c, r)

                            @aie.mem(t)
                            def mem_body(block):
                                aie.dma_start(aie.DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                                ring(block, 1, rb, Lk[W_PROD], Lk[W_CONS])
                                with block[3]:
                                    aie.dma_start(aie.DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
                                ring(block, 4, mb, Lk[M_PROD], Lk[M_CONS])
                                with block[6]:
                                    aie.EndOp()

                        make_b()

            # memtile streams: endless BD loops over L2, no locks (the consumer's ring holds them back)
            for c in range(COLS):
                def make_mt(c=c):
                    @aie.memtile_dma(MT[c])
                    def mt_body(block):
                        chains, n = [], 0
                        for port in range(L.ports(c)):
                            p = L.pieces(L.stream_of(c, port))
                            chains.append((port, n, p))
                            n += 1 + len(p)
                        for idx, (port, at, p) in enumerate(chains):
                            nxt = chains[idx + 1][1] if idx + 1 < len(chains) else n
                            if at == 0:
                                aie.dma_start(aie.DMAChannelDir.MM2S, port, dest=block[at + 1], chain=block[nxt])
                            else:
                                with block[at]:
                                    aie.dma_start(aie.DMAChannelDir.MM2S, port, dest=block[at + 1], chain=block[nxt])
                            for k, (m, off, nbytes) in enumerate(p):
                                with block[at + 1 + k]:
                                    aie.dma_bd(l2[m], offset=off, transfer_len=nbytes)
                                    aie.next_bd(block[at + 1 + (k + 1) % len(p)])
                        with block[n]:
                            aie.EndOp()

                make_mt()

            for c in range(COLS):
                core0 = CT[0][1] if c == 0 else CT[c][0]
                aie.packetflow(pkt_id=PKT_LOAD0, source=IT[c], source_port=aie.WireBundle.DMA, source_channel=0,
                               dests=[{"dest": MT[c], "port": aie.WireBundle.DMA, "channel": 0}], keep_pkt_header=False)
                aie.packetflow(pkt_id=PKT_CORE0, source=IT[c], source_port=aie.WireBundle.DMA, source_channel=0,
                               dests=[{"dest": core0, "port": aie.WireBundle.DMA, "channel": 0}], keep_pkt_header=False)
                aie.packetflow(pkt_id=PKT_LOAD1, source=IT[c], source_port=aie.WireBundle.DMA, source_channel=1,
                               dests=[{"dest": MT[c], "port": aie.WireBundle.DMA, "channel": 1}], keep_pkt_header=False)
                aie.packetflow(pkt_id=PKT_CORE1, source=IT[c], source_port=aie.WireBundle.DMA, source_channel=1,
                               dests=[{"dest": CT[c][2], "port": aie.WireBundle.DMA, "channel": 0}], keep_pkt_header=False)
                aie.flow(MT[c], aie.WireBundle.DMA, 0, CT[c][3], aie.WireBundle.DMA, 0)
                aie.flow(MT[c], aie.WireBundle.DMA, 1, CT[0][0] if c == 0 else CT[c][1], aie.WireBundle.DMA, 0)
            aie.flow(MT[0], aie.WireBundle.DMA, 2, CT[0][1], aie.WireBundle.DMA, 1)
            for c in range(COLS):
                for r in range(2, 6):
                    if (c, r) != (0, 3):
                        aie.flow(CT[0][1], aie.WireBundle.DMA, 0, CT[c][r - 2], aie.WireBundle.DMA, 1)
            aie.flow(CT[0][1], aie.WireBundle.DMA, 1, IT[0], aie.WireBundle.DMA, 0)
            multicast(PKT_CTRL0, CT[0][2], aie.WireBundle.DMA, 0,
                      [(IT[c], aie.WireBundle.TileControl, 0) for c in range(1, COLS)])
            multicast(PKT_CTRL1, CT[0][2], aie.WireBundle.DMA, 0,
                      [(IT[c], aie.WireBundle.TileControl, 0) for c in range(COLS)])

        print(ctx.module)


if __name__ == "__main__":
    design()
