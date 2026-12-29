# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""8-column, 16-channel dedicated Q4_K routed MoE prefill app for Qwen4-35B-A3B.

Each column independently runs routed experts end-to-end:
  GU (D=2048 -> FF=512, SwiGLU -> bfp16 H in MemTile) -> DN (FF=512 -> D=2048, bf16 Y to DDR).
All 16 Shim MM2S channels (8 x X/QW0 + 8 x QW1) and 16 Shim S2MM channels (2 x Y per col) are active.
All 4 southbound streams per column are circuit-switched (zero southbound packets / zero TLAST).
"""

from aie.dialects import aie
from aie.dialects.aie import AIEDevice, DMAChannelDir, LockAction, WireBundle
from aie.extras import types as T
from aie.extras.context import mlir_mod_ctx
from aie.ir import Block, InsertionPoint

from layout import (
    COLS,
    CT_ARENA_WORDS,
    H_WORDS,
    L_GO,
    L_H_CONS,
    L_H_PROD,
    L_QW0_CONS,
    L_QW0_PROD,
    L_QW1_CONS,
    L_QW1_PROD,
    L_SYNC,
    L_X_CONS,
    L_X_PROD,
    L_Y_CONS,
    L_Y_PROD,
    M16_MAX,
    MT_ARENA_WORDS,
    MT_H_E_OFF,
    MT_H_O_OFF,
    MT_L_HE_READY,
    MT_L_HO_READY,
    MT_L_XE_CONS,
    MT_L_XE_PROD,
    MT_L_XO_CONS,
    MT_L_XO_PROD,
    MT_L_ZERO,
    MT_X_E_OFF,
    MT_X_O_OFF,
    OFF_H0,
    OFF_H1,
    OFF_QW0,
    OFF_QW1,
    OFF_X0,
    OFF_X1,
    OFF_Y0,
    OFF_Y1,
    PKT_IT_QW0,
    PKT_IT_XE,
    PKT_MT_HE,
    PKT_MT_HO,
    PKT_MT_XE,
    PKT_MT_XO,
    QW_WORDS,
    ROWS,
    RTP_ADDR,
    RTP_WORDS,
    STACK,
    X_WORDS,
    Y_WORDS,
)
from utils import lock_acquire, lock_release, packet_flow


def emit_memtile_dma(mt, buf, locks):
    """Build 22 even (BD 0..21) + 17 odd (BD 24..40) MemTile DMA descriptors for M16 = 8."""
    M16 = M16_MAX
    x_len = 4608 * M16       # 36,864 w
    h_half = 576 * M16       # 4,608 w (offset of ks=1 within MT_H_E / MT_H_O)
    h_full = 1152 * M16      # 9,216 w (full H_e or H_o for all 512 FF cols)
    # MiniCPM5 zero-copy expert interleave: Pair 0 owns even 32-col slots (0,2,4,6 of ks=0 and ks=1),
    # Pair 1 owns odd 32-col slots (1,3,5,7 of ks=0 and ks=1). Two chained BDs per pair fill ks=0 then ks=1.
    h_dims = [(4, 144), (M16, 576), (2, MT_H_O_OFF - MT_H_E_OFF), (72, 1)]

    L_xe_p = locks[MT_L_XE_PROD]
    L_xe_c = locks[MT_L_XE_CONS]
    L_he_r = locks[MT_L_HE_READY]
    L_xo_p = locks[MT_L_XO_PROD]
    L_xo_c = locks[MT_L_XO_CONS]
    L_ho_r = locks[MT_L_HO_READY]
    L_zero = locks[MT_L_ZERO]

    dma_op = aie.MemTileDMAOp(T.index(), mt)
    reg = dma_op.body

    # Channel dispatch entry blocks
    entry_s2mm4 = reg.blocks.append()
    entry_s2mm0 = reg.blocks.append()
    entry_s2mm2 = reg.blocks.append()
    entry_mm2s2 = reg.blocks.append()
    entry_mm2s4 = reg.blocks.append()
    entry_mm2s3 = reg.blocks.append()
    entry_mm2s5 = reg.blocks.append()
    end_blk = reg.blocks.append()

    # BD blocks
    b_xe = reg.blocks.append()
    b_xo = reg.blocks.append()
    b_h0 = reg.blocks.append()
    b_h0_hi = reg.blocks.append()
    b_h1 = reg.blocks.append()
    b_h1_hi = reg.blocks.append()
    b_m_xe = reg.blocks.append()
    b_m_he = [reg.blocks.append() for _ in range(17)]  # BD 5 (576w) + BD 6 (rem) + BD 7..21
    b_m_xo = reg.blocks.append()
    b_m_ho = [reg.blocks.append() for _ in range(16)]  # BD 25..40

    # Channel dispatch chain
    with InsertionPoint(entry_s2mm4):
        aie.DMAStartOp(DMAChannelDir.S2MM, 4, dest=b_xe, chain=entry_s2mm0)
    with InsertionPoint(entry_s2mm0):
        aie.DMAStartOp(DMAChannelDir.S2MM, 0, dest=b_h0, chain=entry_s2mm2)
    with InsertionPoint(entry_s2mm2):
        aie.DMAStartOp(DMAChannelDir.S2MM, 2, dest=b_h1, chain=entry_mm2s2)
    with InsertionPoint(entry_mm2s2):
        aie.DMAStartOp(DMAChannelDir.MM2S, 2, dest=b_m_xe, chain=entry_mm2s4)
    with InsertionPoint(entry_mm2s4):
        aie.DMAStartOp(DMAChannelDir.MM2S, 4, dest=b_m_he[0], chain=entry_mm2s3)
    with InsertionPoint(entry_mm2s3):
        aie.DMAStartOp(DMAChannelDir.MM2S, 3, dest=b_m_xo, chain=entry_mm2s5)
    with InsertionPoint(entry_mm2s5):
        aie.DMAStartOp(DMAChannelDir.MM2S, 5, dest=b_m_ho[0], chain=end_blk)
    with InsertionPoint(end_blk):
        aie.EndOp()

    # ---- Even bank (BD 0..21) ----
    # S2MM 4: BD 0 (X_e) <-> BD 1 (X_o)
    with InsertionPoint(b_xe):
        lock_acquire(L_xe_p, 1)
        aie.dma_bd(buf, offset=MT_X_E_OFF, len=x_len, bd_id=0)
        lock_release(L_xe_c, 8)
        aie.NextBDOp(b_xo)
    with InsertionPoint(b_xo):
        lock_acquire(L_xo_p, 1)
        aie.dma_bd(buf, offset=MT_X_O_OFF, len=x_len, bd_id=1)
        lock_release(L_xo_c, 8)
        aie.NextBDOp(b_xe)

    # S2MM 0: BD 2 (Pair 0 ks=0 even slots) -> BD 22 (Pair 0 ks=1 even slots)
    with InsertionPoint(b_h0):
        lock_acquire(L_zero, 0)
        aie.dma_bd(buf, offset=MT_H_E_OFF, len=h_half, dimensions=h_dims, bd_id=2)
        lock_release(L_zero, 0)
        aie.NextBDOp(b_h0_hi)
    with InsertionPoint(b_h0_hi):
        lock_acquire(L_zero, 0)
        aie.dma_bd(buf, offset=MT_H_E_OFF + h_half, len=h_half, dimensions=h_dims, bd_id=22)
        lock_release(L_he_r, 1)
        aie.NextBDOp(b_h0)

    # S2MM 2: BD 3 (Pair 1 ks=0 odd slots) -> BD 23 (Pair 1 ks=1 odd slots)
    with InsertionPoint(b_h1):
        lock_acquire(L_zero, 0)
        aie.dma_bd(buf, offset=MT_H_E_OFF + 72, len=h_half, dimensions=h_dims, bd_id=3)
        lock_release(L_zero, 0)
        aie.NextBDOp(b_h1_hi)
    with InsertionPoint(b_h1_hi):
        lock_acquire(L_zero, 0)
        aie.dma_bd(buf, offset=MT_H_E_OFF + h_half + 72, len=h_half, dimensions=h_dims, bd_id=23)
        lock_release(L_he_r, 1)
        aie.NextBDOp(b_h1)

    # MM2S 2: BD 4 (X_e broadcast to CT[0,2] S2MM 1, 4D 2-row interleave [ks,p][kt][2 rows][18w])
    x_read_dims = [(4 * M16, 1152), (32, 18), (2, 576), (18, 1)]
    h_read_kick_dims = [(1, 1152), (32, 18), (2, 576), (18, 1)]
    h_read_rem_dims = [(M16 - 1, 1152), (32, 18), (2, 576), (18, 1)]
    h_read_full_dims = [(M16, 1152), (32, 18), (2, 576), (18, 1)]

    with InsertionPoint(b_m_xe):
        lock_acquire(L_xe_c, 1)
        aie.dma_bd(buf, offset=MT_X_E_OFF, len=x_len, dimensions=x_read_dims, bd_id=4, packet=(0, PKT_MT_XE))
        lock_release(L_zero, 0)
        aie.NextBDOp(b_m_xe)

    # MM2S 4: BD 5 (1152w kickoff -> wake MM2S 5) + BD 6 (rem of pass 0) + BD 7..21 (passes 1..15)
    with InsertionPoint(b_m_he[0]):
        lock_acquire(L_he_r, 2)
        aie.dma_bd(buf, offset=MT_H_E_OFF, len=X_WORDS, dimensions=h_read_kick_dims, bd_id=5, packet=(0, PKT_MT_HE))
        lock_release(L_ho_r, 1)
        aie.NextBDOp(b_m_he[1])

    with InsertionPoint(b_m_he[1]):
        lock_acquire(L_zero, 0)
        aie.dma_bd(
            buf,
            offset=MT_H_E_OFF + X_WORDS,
            len=h_full - X_WORDS,
            dimensions=h_read_rem_dims,
            bd_id=6,
            packet=(0, PKT_MT_HE),
        )
        lock_release(L_zero, 0)
        aie.NextBDOp(b_m_he[2])

    for i in range(1, 16):
        with InsertionPoint(b_m_he[i + 1]):
            lock_acquire(L_zero, 0)
            aie.dma_bd(
                buf,
                offset=MT_H_E_OFF,
                len=h_full,
                dimensions=h_read_full_dims,
                bd_id=6 + i,
                packet=(0, PKT_MT_HE),
            )
            lock_release(L_xe_p if i == 15 else L_zero, 1 if i == 15 else 0)
            aie.NextBDOp(b_m_he[0] if i == 15 else b_m_he[i + 2])

    # ---- Odd bank (BD 24..40) ----
    # MM2S 3: BD 24 (X_o broadcast to CT[1,3] S2MM 1, 4D 2-row interleave)
    with InsertionPoint(b_m_xo):
        lock_acquire(L_xo_c, 1)
        aie.dma_bd(buf, offset=MT_X_O_OFF, len=x_len, dimensions=x_read_dims, bd_id=24, packet=(0, PKT_MT_XO))
        lock_release(L_zero, 0)
        aie.NextBDOp(b_m_xo)

    # MM2S 5: BD 25..40 (16x H_o broadcast to CT[1,3] S2MM 1, 4D 2-row interleave)
    for i in range(16):
        with InsertionPoint(b_m_ho[i]):
            lock_acquire(L_ho_r if i == 0 else L_zero, 1 if i == 0 else 0)
            aie.dma_bd(
                buf,
                offset=MT_H_O_OFF,
                len=h_full,
                dimensions=h_read_full_dims,
                bd_id=25 + i,
                packet=(0, PKT_MT_HO),
            )
            lock_release(L_xo_p if i == 15 else L_zero, 1 if i == 15 else 0)
            aie.NextBDOp(b_m_ho[0] if i == 15 else b_m_ho[i + 1])


def emit_coretile_dma(ct, buf, locks, is_even: bool):
    """Build CoreTile DMA: even uses 4 channels (S2MM 0/1, MM2S 0/1); odd uses S2MM 1 only."""
    mem_op = aie.MemOp(T.index(), ct)
    reg = mem_op.body

    if is_even:
        e_qw = reg.blocks.append()
        e_x = reg.blocks.append()
        e_h = reg.blocks.append()
        e_y = reg.blocks.append()
        end_blk = reg.blocks.append()

        b_qw0 = reg.blocks.append()
        b_qw1 = reg.blocks.append()
        b_x0 = reg.blocks.append()
        b_x1 = reg.blocks.append()
        b_h0 = reg.blocks.append()
        b_h1 = reg.blocks.append()
        b_y0 = reg.blocks.append()
        b_y1 = reg.blocks.append()

        with InsertionPoint(e_qw):
            aie.DMAStartOp(DMAChannelDir.S2MM, 0, dest=b_qw0, chain=e_x)
        with InsertionPoint(e_x):
            aie.DMAStartOp(DMAChannelDir.S2MM, 1, dest=b_x0, chain=e_h)
        with InsertionPoint(e_h):
            aie.DMAStartOp(DMAChannelDir.MM2S, 0, dest=b_h0, chain=e_y)
        with InsertionPoint(e_y):
            aie.DMAStartOp(DMAChannelDir.MM2S, 1, dest=b_y0, chain=end_blk)
        with InsertionPoint(end_blk):
            aie.EndOp()

        # S2MM 0: QW0 / QW1 (each 1184 words = 4736 B, shared by even + odd core -> lock value 2)
        with InsertionPoint(b_qw0):
            lock_acquire(locks[L_QW0_PROD], 2)
            aie.dma_bd(buf, offset=OFF_QW0 // 4, len=QW_WORDS, bd_id=0)
            lock_release(locks[L_QW0_CONS], 2)
            aie.NextBDOp(b_qw1)
        with InsertionPoint(b_qw1):
            lock_acquire(locks[L_QW1_PROD], 2)
            aie.dma_bd(buf, offset=OFF_QW1 // 4, len=QW_WORDS, bd_id=1)
            lock_release(locks[L_QW1_CONS], 2)
            aie.NextBDOp(b_qw0)

        # S2MM 1: X0 / X1 (576 words = 2304 B)
        with InsertionPoint(b_x0):
            lock_acquire(locks[L_X_PROD], 1)
            aie.dma_bd(buf, offset=OFF_X0 // 4, len=X_WORDS, bd_id=2)
            lock_release(locks[L_X_CONS], 1)
            aie.NextBDOp(b_x1)
        with InsertionPoint(b_x1):
            lock_acquire(locks[L_X_PROD], 1)
            aie.dma_bd(buf, offset=OFF_X1 // 4, len=X_WORDS, bd_id=3)
            lock_release(locks[L_X_CONS], 1)
            aie.NextBDOp(b_x0)

        # MM2S 0: H0 / H1 (144 words = 576 B = [H_e (72w), H_o (72w)], circuit-switched)
        with InsertionPoint(b_h0):
            lock_acquire(locks[L_H_CONS], 1)
            aie.dma_bd(buf, offset=OFF_H0 // 4, len=H_WORDS, bd_id=4)
            lock_release(locks[L_H_PROD], 1)
            aie.NextBDOp(b_h1)
        with InsertionPoint(b_h1):
            lock_acquire(locks[L_H_CONS], 1)
            aie.dma_bd(buf, offset=OFF_H1 // 4, len=H_WORDS, bd_id=5)
            lock_release(locks[L_H_PROD], 1)
            aie.NextBDOp(b_h0)

        # MM2S 1: Y0 / Y1 (2 x 256 words each, 3D-transposed [n8 8][r 8][n 8] -> [r 8][n 64] contiguous!)
        b_y0_o = reg.blocks.append()
        b_y1_o = reg.blocks.append()
        y_half_dims = [(8, 4), (8, 32), (4, 1)]
        with InsertionPoint(b_y0):
            lock_acquire(locks[L_Y_CONS], 1)
            aie.dma_bd(buf, offset=OFF_Y0 // 4, len=Y_WORDS // 2, dimensions=y_half_dims, bd_id=6)
            lock_release(locks[L_Y_PROD], 1)
            aie.NextBDOp(b_y0_o)
        with InsertionPoint(b_y0_o):
            lock_acquire(locks[L_Y_CONS], 1)
            aie.dma_bd(buf, offset=OFF_Y0 // 4 + Y_WORDS // 2, len=Y_WORDS // 2, dimensions=y_half_dims, bd_id=7)
            lock_release(locks[L_Y_PROD], 1)
            aie.NextBDOp(b_y1)
        with InsertionPoint(b_y1):
            lock_acquire(locks[L_Y_CONS], 1)
            aie.dma_bd(buf, offset=OFF_Y1 // 4, len=Y_WORDS // 2, dimensions=y_half_dims, bd_id=8)
            lock_release(locks[L_Y_PROD], 1)
            aie.NextBDOp(b_y1_o)
        with InsertionPoint(b_y1_o):
            lock_acquire(locks[L_Y_CONS], 1)
            aie.dma_bd(buf, offset=OFF_Y1 // 4 + Y_WORDS // 2, len=Y_WORDS // 2, dimensions=y_half_dims, bd_id=9)
            lock_release(locks[L_Y_PROD], 1)
            aie.NextBDOp(b_y0)
    else:
        e_x = reg.blocks.append()
        end_blk = reg.blocks.append()
        b_x0 = reg.blocks.append()
        b_x1 = reg.blocks.append()

        with InsertionPoint(e_x):
            aie.DMAStartOp(DMAChannelDir.S2MM, 1, dest=b_x0, chain=end_blk)
        with InsertionPoint(end_blk):
            aie.EndOp()

        with InsertionPoint(b_x0):
            lock_acquire(locks[L_X_PROD], 1)
            aie.dma_bd(buf, offset=OFF_X0 // 4, len=X_WORDS, bd_id=0)
            lock_release(locks[L_X_CONS], 1)
            aie.NextBDOp(b_x1)
        with InsertionPoint(b_x1):
            lock_acquire(locks[L_X_PROD], 1)
            aie.dma_bd(buf, offset=OFF_X1 // 4, len=X_WORDS, bd_id=1)
            lock_release(locks[L_X_CONS], 1)
            aie.NextBDOp(b_x0)


def make_core(tile, entry_fn, my_buf, other_buf, rtp_buf, link_with: str):
    @aie.core(tile, link_with=link_with, stack_size=STACK)
    def _core():
        entry_fn(my_buf, other_buf, rtp_buf)


def build_design():
    with mlir_mod_ctx() as ctx:

        @aie.device(AIEDevice.npu2)
        def device_body():
            ct_mem_ty = T.memref(CT_ARENA_WORDS, T.i32())
            rtp_mem_ty = T.memref(RTP_WORDS, T.i32())
            mt_mem_ty = T.memref(MT_ARENA_WORDS, T.i32())

            moe_entry_e = aie.external_func(
                "moe_entry_e", inputs=[ct_mem_ty, ct_mem_ty, rtp_mem_ty]
            )
            moe_entry_o = aie.external_func(
                "moe_entry_o", inputs=[ct_mem_ty, ct_mem_ty, rtp_mem_ty]
            )

            its = [aie.tile(c, 0) for c in range(COLS)]
            mts = [aie.tile(c, 1) for c in range(COLS)]
            cts = [[aie.tile(c, 2 + r) for r in range(ROWS)] for c in range(COLS)]

            for c in range(COLS):
                it = its[c]
                mt = mts[c]
                ct = cts[c]

                mt_buf = aie.buffer(mt, mt_mem_ty, name=f"mt_buf_{c}")
                mt_locks = {
                    MT_L_XE_PROD: aie.lock(mt, lock_id=MT_L_XE_PROD, init=1),
                    MT_L_XE_CONS: aie.lock(mt, lock_id=MT_L_XE_CONS, init=0),
                    MT_L_HE_READY: aie.lock(mt, lock_id=MT_L_HE_READY, init=0),
                    MT_L_XO_PROD: aie.lock(mt, lock_id=MT_L_XO_PROD, init=1),
                    MT_L_XO_CONS: aie.lock(mt, lock_id=MT_L_XO_CONS, init=0),
                    MT_L_HO_READY: aie.lock(mt, lock_id=MT_L_HO_READY, init=0),
                    MT_L_ZERO: aie.lock(mt, lock_id=MT_L_ZERO, init=0),
                }
                emit_memtile_dma(mt, mt_buf, mt_locks)

                ct_buf = []
                ct_rtp = []
                ct_locks = []
                for r in range(ROWS):
                    is_even = (r % 2 == 0)
                    buf = aie.buffer(ct[r], ct_mem_ty, name=f"ct_buf_{c}_{r}")
                    rtp = aie.buffer(ct[r], rtp_mem_ty, name=f"ct_rtp_{c}_{r}")
                    locks = {
                        L_X_PROD: aie.lock(ct[r], lock_id=L_X_PROD, init=2),
                        L_X_CONS: aie.lock(ct[r], lock_id=L_X_CONS, init=0),
                        L_SYNC: aie.lock(ct[r], lock_id=L_SYNC, init=0),
                        L_GO: aie.lock(ct[r], lock_id=L_GO, init=0),
                    }
                    if is_even:
                        locks.update({
                            L_H_PROD: aie.lock(ct[r], lock_id=L_H_PROD, init=2),
                            L_H_CONS: aie.lock(ct[r], lock_id=L_H_CONS, init=0),
                            L_QW0_PROD: aie.lock(ct[r], lock_id=L_QW0_PROD, init=2),
                            L_QW0_CONS: aie.lock(ct[r], lock_id=L_QW0_CONS, init=0),
                            L_QW1_PROD: aie.lock(ct[r], lock_id=L_QW1_PROD, init=2),
                            L_QW1_CONS: aie.lock(ct[r], lock_id=L_QW1_CONS, init=0),
                            L_Y_PROD: aie.lock(ct[r], lock_id=L_Y_PROD, init=4),
                            L_Y_CONS: aie.lock(ct[r], lock_id=L_Y_CONS, init=0),
                        })
                    emit_coretile_dma(ct[r], buf, locks, is_even)
                    ct_buf.append(buf)
                    ct_rtp.append(rtp)
                    ct_locks.append(locks)

                # Core bindings (pair 0: ct[0]<->ct[1], pair 1: ct[2]<->ct[3])
                make_core(ct[0], moe_entry_e, ct_buf[0], ct_buf[1], ct_rtp[0], "moe_e.o")
                make_core(ct[1], moe_entry_o, ct_buf[1], ct_buf[0], ct_rtp[1], "moe_o.o")
                make_core(ct[2], moe_entry_e, ct_buf[2], ct_buf[3], ct_rtp[2], "moe_e.o")
                make_core(ct[3], moe_entry_o, ct_buf[3], ct_buf[2], ct_rtp[3], "moe_o.o")

                # ---- Northbound flows (max 4 channels at any row boundary <= 6) ----
                packet_flow(PKT_IT_XE, (it, WireBundle.DMA, 0), [(mt, WireBundle.DMA, 4)])
                packet_flow(PKT_IT_QW0, (it, WireBundle.DMA, 0), [(ct[0], WireBundle.DMA, 0)])
                aie.flow(it, WireBundle.DMA, 1, ct[2], WireBundle.DMA, 0)
                packet_flow(
                    PKT_MT_XE,
                    (mt, WireBundle.DMA, 2),
                    [(ct[0], WireBundle.DMA, 1), (ct[2], WireBundle.DMA, 1)],
                )
                packet_flow(
                    PKT_MT_HE,
                    (mt, WireBundle.DMA, 4),
                    [(ct[0], WireBundle.DMA, 1), (ct[2], WireBundle.DMA, 1)],
                )
                packet_flow(
                    PKT_MT_XO,
                    (mt, WireBundle.DMA, 3),
                    [(ct[1], WireBundle.DMA, 1), (ct[3], WireBundle.DMA, 1)],
                )
                packet_flow(
                    PKT_MT_HO,
                    (mt, WireBundle.DMA, 5),
                    [(ct[1], WireBundle.DMA, 1), (ct[3], WireBundle.DMA, 1)],
                )

                # ---- Southbound flows (4 channels at row 2->1 <= 4; ALL circuit-switched) ----
                aie.flow(ct[0], WireBundle.DMA, 0, mt, WireBundle.DMA, 0)
                aie.flow(ct[2], WireBundle.DMA, 0, mt, WireBundle.DMA, 2)
                aie.flow(ct[0], WireBundle.DMA, 1, it, WireBundle.DMA, 0)
                aie.flow(ct[2], WireBundle.DMA, 1, it, WireBundle.DMA, 1)


    return ctx.module


if __name__ == "__main__":
    print(build_design())
