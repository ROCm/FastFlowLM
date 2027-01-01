# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""MLIR-AIE graph generator for the fused BERT encoder xclbins.

Variants (MODEL_TYPE):
  BERT_384_256  -- width 384, 32 compute cores, 256 tokens/dispatch (all-MiniLM, BGE-small short)
  BERT_384_512  -- width 384, 32 compute cores, 2x256=512 tokens slotted
  BERT_768_128  -- width 768, 16 compute cores (+16 north lender tiles), 128 tokens/dispatch (BGE-base short)
  BERT_768_512  -- width 768, 16 compute cores (+16 north lender tiles), 4x128=512 tokens slotted

Layer depth is supplied at runtime via RTP_depth_core_<row>_<col>[0], so one xclbin
per (width, max_tokens) serves every layer depth (e.g. 6-layer MiniLM and 12-layer BGE-small).
"""

import sys
import numpy as np
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from aie.dialects.aie import WireBundle
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.ext.scf import _for as range_

HSZ = 4096
NC = 8
NR = 4
STACK_SIZE = 0x900


def _build_memtile_broadcast(mt, name_prefix: str, in_ch: int, out_ch: int, lock_base: int):
    """Add a 2-deep 4096B broadcast FIFO on a MemTile; returns (bufs, prod_lock, cons_lock)."""
    ty = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    b0 = aie.buffer(mt, ty, name=f"{name_prefix}_b0")
    b1 = aie.buffer(mt, ty, name=f"{name_prefix}_b1")
    prod = aie.lock(mt, lock_id=lock_base, init=2)
    cons = aie.lock(mt, lock_id=lock_base + 1, init=0)
    return (b0, b1, prod, cons, in_ch, out_ch)


def _emit_memtile_dma(mt, bcast_cfg, join_cfgs):
    """Emit a single @aie.memtile_dma body handling optional broadcast + optional output joins."""
    # Build a flat list of DMA channel programs: (dir, ch, list_of_bds)
    # Each BD entry is (acq_lock, buf, offset, length, rel_lock)
    chans = []
    if bcast_cfg is not None:
        b0, b1, prod, cons, in_ch, out_ch = bcast_cfg
        chans.append((aie.DMAChannelDir.S2MM, in_ch, [
            (prod, b0, None, None, cons),
            (prod, b1, None, None, cons),
        ]))
        chans.append((aie.DMAChannelDir.MM2S, out_ch, [
            (cons, b0, None, None, prod),
            (cons, b1, None, None, prod),
        ]))
    for buf, osz, l0, l1, l2, s2mm_a, s2mm_b, mm2s_ch in join_cfgs:
        chans.append((aie.DMAChannelDir.S2MM, s2mm_a, [(l0, buf, 0, osz, l1)]))
        chans.append((aie.DMAChannelDir.S2MM, s2mm_b, [(l1, buf, osz, osz, l2)]))
        chans.append((aie.DMAChannelDir.MM2S, mm2s_ch, [(l2, buf, 0, 2 * osz, l0)]))

    if not chans:
        return

    @aie.memtile_dma(mt)
    def mt_dma(block):
        # Assign contiguous block indices: per channel, 1 start (except ch 0) + len(bds) BD blocks.
        cur = 0
        starts = []
        bd_lists = []
        for idx, (_, _, bds) in enumerate(chans):
            st_blk = cur
            cur += 1
            b_ids = list(range(cur, cur + len(bds)))
            cur += len(bds)
            starts.append(st_blk)
            bd_lists.append(b_ids)
        end_blk = cur

        for idx, (d, ch, bds) in enumerate(chans):
            nxt = starts[idx + 1] if idx + 1 < len(chans) else end_blk
            if idx == 0:
                aie.dma_start(channel_dir=d, channel_index=ch, dest=block[bd_lists[idx][0]], chain=block[nxt])
            else:
                with block[starts[idx]]:
                    aie.dma_start(channel_dir=d, channel_index=ch, dest=block[bd_lists[idx][0]], chain=block[nxt])
            for k, (acq, buf, off, ln, rel) in enumerate(bds):
                nxt_bd = bd_lists[idx][(k + 1) % len(bds)]
                with block[bd_lists[idx][k]]:
                    aie.use_lock(acq, aie.LockAction.AcquireGreaterEqual, value=1)
                    if off is None:
                        aie.dma_bd(buf)
                    else:
                        aie.dma_bd(buf, offset=off, len=ln)
                    aie.use_lock(rel, aie.LockAction.Release, value=1)
                    aie.next_bd(block[nxt_bd])
        with block[end_blk]:
            aie.EndOp()


def _emit_core_mem(ct, a0, a1, b0, b1, o_buf, a_prod, a_cons, b_prod, b_cons, o_prod, o_cons):
    """Standard 2-input ping/pong S2MM (ch 0, 1) + 1-output MM2S (ch 0) core DMA."""
    @aie.mem(ct)
    def mem_body(block):
        aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=0, dest=block[1], chain=block[3])
        with block[1]:
            aie.use_lock(a_prod, aie.LockAction.AcquireGreaterEqual, value=1)
            aie.dma_bd(a0)
            aie.use_lock(a_cons, aie.LockAction.Release, value=1)
            aie.next_bd(block[2])
        with block[2]:
            aie.use_lock(a_prod, aie.LockAction.AcquireGreaterEqual, value=1)
            aie.dma_bd(a1)
            aie.use_lock(a_cons, aie.LockAction.Release, value=1)
            aie.next_bd(block[1])

        with block[3]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.S2MM, channel_index=1, dest=block[4], chain=block[6])
        with block[4]:
            aie.use_lock(b_prod, aie.LockAction.AcquireGreaterEqual, value=1)
            aie.dma_bd(b0)
            aie.use_lock(b_cons, aie.LockAction.Release, value=1)
            aie.next_bd(block[5])
        with block[5]:
            aie.use_lock(b_prod, aie.LockAction.AcquireGreaterEqual, value=1)
            aie.dma_bd(b1)
            aie.use_lock(b_cons, aie.LockAction.Release, value=1)
            aie.next_bd(block[4])

        with block[6]:
            aie.dma_start(channel_dir=aie.DMAChannelDir.MM2S, channel_index=0, dest=block[7], chain=block[8])
        with block[7]:
            aie.use_lock(o_cons, aie.LockAction.AcquireGreaterEqual, value=1)
            aie.dma_bd(o_buf)
            aie.use_lock(o_prod, aie.LockAction.Release, value=1)
            aie.next_bd(block[7])
        with block[8]:
            aie.EndOp()


def build_narrow(slotted: bool):
    """Width 384 on 32 cores (256 tokens direct or 2x256=512 tokens slotted)."""
    osz = 12 * 576  # 6912 bytes
    link_obj = "bert_384_512.o" if slotted else "bert_384_256.o"
    fn_name = "bs_core_main" if slotted else "bf_core_main"

    H = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    O = np.ndarray[(osz,), np.dtype[np.uint8]]
    OC = np.ndarray[(2 * osz,), np.dtype[np.uint8]]
    X = np.ndarray[(3072,), np.dtype[np.float32]]
    Q = np.ndarray[(3072,), np.dtype[bfloat16]]
    P = np.ndarray[(768,), np.dtype[np.float32]]
    AQ = np.ndarray[(6144,), np.dtype[np.int8]]
    PAT = np.ndarray[(256,), np.dtype[np.int32]]
    ML = np.ndarray[(32,), np.dtype[np.float32]]
    ST = np.ndarray[(16,), np.dtype[np.int32]]
    RTP = np.ndarray[(16,), np.dtype[np.int32]]

    with mlir_mod_ctx() as mctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            if slotted:
                SEG = np.ndarray[(512,), np.dtype[np.int32]]
                BT = np.ndarray[(256,), np.dtype[bfloat16]]
                entry = aie.external_func(fn_name, inputs=[H, H, H, H, O, X, Q, P, AQ, PAT, ML, SEG, BT, ST, RTP])
            else:
                BIAS = np.ndarray[(2048,), np.dtype[bfloat16]]
                entry = aie.external_func(fn_name, inputs=[H, H, H, H, O, X, Q, P, AQ, PAT, ML, BIAS, ST, RTP])

            IT = [aie.tile(c, 0) for c in range(NC)]
            MT = [aie.tile(c, 1) for c in range(NC)]
            CT = [[aie.tile(c, 2 + r) for r in range(NR)] for c in range(NC)]

            # MemTiles: broadcast streams on MT[0,1,4,5] (ch 4) + 2-core joins on all MT[0..7] (S2MM 0..3 -> MM2S 0..1)
            bcast_cols = {0: "sa0", 1: "sb0", 4: "sa1", 5: "sb1"}
            for c in range(NC):
                bcfg = _build_memtile_broadcast(MT[c], bcast_cols[c], in_ch=4, out_ch=4, lock_base=6) if c in bcast_cols else None
                joins = []
                for part in range(2):
                    jbuf = aie.buffer(MT[c], OC, name=f"yo_{c}_{part}")
                    l0 = aie.lock(MT[c], lock_id=3 * part + 0, init=1)
                    l1 = aie.lock(MT[c], lock_id=3 * part + 1, init=0)
                    l2 = aie.lock(MT[c], lock_id=3 * part + 2, init=0)
                    joins.append((jbuf, osz, l0, l1, l2, 2 * part, 2 * part + 1, part))
                _emit_memtile_dma(MT[c], bcfg, joins)

            # Broadcast input flows: IT[0/1] -> MT[0/1] -> cols 0..3; IT[4/5] -> MT[4/5] -> cols 4..7
            for half, (ca, cb) in enumerate([(0, 1), (4, 5)]):
                aie.flow(IT[ca], WireBundle.DMA, 0, MT[ca], WireBundle.DMA, 4)
                aie.flow(IT[cb], WireBundle.DMA, 0, MT[cb], WireBundle.DMA, 4)
                for c in range(half * 4, half * 4 + 4):
                    for r in range(NR):
                        aie.flow(MT[ca], WireBundle.DMA, 4, CT[c][r], WireBundle.DMA, 0)
                        aie.flow(MT[cb], WireBundle.DMA, 4, CT[c][r], WireBundle.DMA, 1)

            # Output join flows: CT[c][0..3] -> MT[c] S2MM[0..3], MT[c] MM2S[0..1] -> IT[c] S2MM[0..1]
            for c in range(NC):
                for r in range(NR):
                    aie.flow(CT[c][r], WireBundle.DMA, 0, MT[c], WireBundle.DMA, r)
                aie.flow(MT[c], WireBundle.DMA, 0, IT[c], WireBundle.DMA, 0)
                aie.flow(MT[c], WireBundle.DMA, 1, IT[c], WireBundle.DMA, 1)

            # Compute cores
            for c in range(NC):
                for r in range(NR):
                    ct = CT[c][r]
                    row = 2 + r
                    core_id = c * NR + r
                    a0 = aie.buffer(ct, H, name=f"a0_{row}_{c}")
                    a1 = aie.buffer(ct, H, name=f"a1_{row}_{c}")
                    b0 = aie.buffer(ct, H, name=f"b0_{row}_{c}")
                    b1 = aie.buffer(ct, H, name=f"b1_{row}_{c}")
                    o_buf = aie.buffer(ct, O, name=f"o_{row}_{c}")
                    xv = aie.buffer(ct, X, name=f"xv_{row}_{c}")
                    q = aie.buffer(ct, Q, name=f"q_{row}_{c}")
                    par = aie.buffer(ct, P, name=f"par_{row}_{c}")
                    aq = aie.buffer(ct, AQ, name=f"aq_{row}_{c}")
                    pat = aie.buffer(ct, PAT, name=f"pat_{row}_{c}")
                    ml = aie.buffer(ct, ML, name=f"ml_{row}_{c}")
                    st_init = np.zeros(16, dtype=np.int32)
                    st_init[8] = core_id
                    st = aie.buffer(ct, ST, name=f"st_{row}_{c}", initial_value=st_init)
                    rtp = aie.buffer(ct, RTP, name=f"RTP_depth_core_{row}_{c}")

                    a_prod = aie.lock(ct, lock_id=0, init=2)
                    a_cons = aie.lock(ct, lock_id=1, init=0)
                    b_prod = aie.lock(ct, lock_id=2, init=2)
                    b_cons = aie.lock(ct, lock_id=3, init=0)
                    o_prod = aie.lock(ct, lock_id=4, init=1)
                    o_cons = aie.lock(ct, lock_id=5, init=0)

                    if slotted:
                        seg = aie.buffer(ct, SEG, name=f"seg_{row}_{c}")
                        bt = aie.buffer(ct, BT, name=f"bt_{row}_{c}")
                        @aie.core(ct, link_with=link_obj, stack_size=STACK_SIZE)
                        def core_body():
                            for _ in range_(0xFFFFFFFF):
                                entry(a0, a1, b0, b1, o_buf, xv, q, par, aq, pat, ml, seg, bt, st, rtp)
                    else:
                        bias = aie.buffer(ct, BIAS, name=f"bias_{row}_{c}")
                        @aie.core(ct, link_with=link_obj, stack_size=STACK_SIZE)
                        def core_body():
                            for _ in range_(0xFFFFFFFF):
                                entry(a0, a1, b0, b1, o_buf, xv, q, par, aq, pat, ml, bias, st, rtp)

                    _emit_core_mem(ct, a0, a1, b0, b1, o_buf, a_prod, a_cons, b_prod, b_cons, o_prod, o_cons)

        print(mctx.module)


def build_wide(slotted: bool):
    """Width 768 on 16 active cores + 16 north lender tiles (128 tokens direct or 4x128=512 slotted)."""
    D = 768
    HEADS = 12
    osz = HEADS * 1152  # 13824 bytes
    link_obj = "bert_768_512.o" if slotted else "bert_768_128.o"
    fn_name = "bws_core_main" if slotted else "bw_core_main"

    H = np.ndarray[(HSZ,), np.dtype[np.uint8]]
    O = np.ndarray[(osz,), np.dtype[np.uint8]]
    X = np.ndarray[(D * 8,), np.dtype[np.float32]]
    Q = np.ndarray[(D * 8,), np.dtype[bfloat16]]
    P = np.ndarray[(1024,), np.dtype[np.float32]]
    AQ = np.ndarray[(D * 16,), np.dtype[np.int8]]
    PAT = np.ndarray[(256,), np.dtype[np.int32]]
    ML = np.ndarray[(32,), np.dtype[np.float32]]
    ST = np.ndarray[(16,), np.dtype[np.int32]]
    PC = np.ndarray[(64,), np.dtype[np.uint8]]
    RTP = np.ndarray[(16,), np.dtype[np.int32]]

    with mlir_mod_ctx() as mctx:
        @aie.device(aie.AIEDevice.npu2)
        def device_body():
            if slotted:
                SEG = np.ndarray[(16,), np.dtype[np.int32]]
                BT = np.ndarray[(128,), np.dtype[bfloat16]]
                entry = aie.external_func(fn_name, inputs=[H, H, H, H, O, X, Q, P, AQ, PAT, ML, SEG, BT, ST, PC, RTP])
            else:
                BIAS = np.ndarray[(1024,), np.dtype[bfloat16]]
                entry = aie.external_func(fn_name, inputs=[H, H, H, H, O, X, Q, P, AQ, PAT, ML, BIAS, ST, PC, RTP])

            IT = [aie.tile(c, 0) for c in range(NC)]
            MT = [aie.tile(c, 1) for c in range(NC)]
            CT = [[aie.tile(c, 2 + r) for r in range(NR)] for c in range(NC)]

            # MemTiles: broadcast streams on MT[0,1,4,5] (ch 0)
            bcast_cols = {0: "sa0", 1: "sb0", 4: "sa1", 5: "sb1"}
            for c, prefix in bcast_cols.items():
                bcfg = _build_memtile_broadcast(MT[c], prefix, in_ch=0, out_ch=0, lock_base=0)
                _emit_memtile_dma(MT[c], bcfg, [])

            # Broadcast input flows to the 16 active compute cores (rows 2 and 4)
            for half, (ca, cb) in enumerate([(0, 1), (4, 5)]):
                aie.flow(IT[ca], WireBundle.DMA, 0, MT[ca], WireBundle.DMA, 0)
                aie.flow(IT[cb], WireBundle.DMA, 0, MT[cb], WireBundle.DMA, 0)
                for c in range(half * 4, half * 4 + 4):
                    for part in range(2):
                        r = 2 * part
                        aie.flow(MT[ca], WireBundle.DMA, 0, CT[c][r], WireBundle.DMA, 0)
                        aie.flow(MT[cb], WireBundle.DMA, 0, CT[c][r], WireBundle.DMA, 1)

            # Direct output flows: active cores (c, 2) -> IT[c] S2MM[0], (c, 4) -> IT[c] S2MM[1]
            for c in range(NC):
                for part in range(2):
                    aie.flow(CT[c][2 * part], WireBundle.DMA, 0, IT[c], WireBundle.DMA, part)

            # Active cores (rows 2 and 4) + north memory lenders (rows 3 and 5)
            for c in range(NC):
                for part in range(2):
                    r = 2 * part
                    row = 2 + r
                    ct = CT[c][r]
                    lend = CT[c][r + 1]
                    core_id = 2 * c + part

                    a0 = aie.buffer(ct, H, name=f"a0_{row}_{c}")
                    a1 = aie.buffer(ct, H, name=f"a1_{row}_{c}")
                    b0 = aie.buffer(ct, H, name=f"b0_{row}_{c}")
                    b1 = aie.buffer(ct, H, name=f"b1_{row}_{c}")
                    o_buf = aie.buffer(ct, O, name=f"o_{row}_{c}")
                    q = aie.buffer(ct, Q, name=f"q_{row}_{c}")
                    st_init = np.zeros(16, dtype=np.int32)
                    st_init[8] = core_id
                    st = aie.buffer(ct, ST, name=f"st_{row}_{c}", initial_value=st_init)
                    rtp = aie.buffer(ct, RTP, name=f"RTP_depth_core_{row}_{c}")

                    # Large buffers live in the north neighbor's 64 KB local memory
                    xv = aie.buffer(lend, X, name=f"xv_{row + 1}_{c}")
                    par = aie.buffer(lend, P, name=f"par_{row + 1}_{c}")
                    aq = aie.buffer(lend, AQ, name=f"aq_{row + 1}_{c}")
                    pat = aie.buffer(lend, PAT, name=f"pat_{row + 1}_{c}")
                    ml = aie.buffer(lend, ML, name=f"ml_{row + 1}_{c}")
                    pc = aie.buffer(lend, PC, name=f"pc_{row + 1}_{c}")

                    a_prod = aie.lock(ct, lock_id=0, init=2)
                    a_cons = aie.lock(ct, lock_id=1, init=0)
                    b_prod = aie.lock(ct, lock_id=2, init=2)
                    b_cons = aie.lock(ct, lock_id=3, init=0)
                    o_prod = aie.lock(ct, lock_id=4, init=1)
                    o_cons = aie.lock(ct, lock_id=5, init=0)

                    if slotted:
                        seg = aie.buffer(lend, SEG, name=f"seg_{row + 1}_{c}")
                        bt = aie.buffer(lend, BT, name=f"bt_{row + 1}_{c}")
                        @aie.core(ct, link_with=link_obj, stack_size=STACK_SIZE)
                        def core_body():
                            for _ in range_(0xFFFFFFFF):
                                entry(a0, a1, b0, b1, o_buf, xv, q, par, aq, pat, ml, seg, bt, st, pc, rtp)
                    else:
                        bias = aie.buffer(ct, BIAS, name=f"bias_{row}_{c}")
                        @aie.core(ct, link_with=link_obj, stack_size=STACK_SIZE)
                        def core_body():
                            for _ in range_(0xFFFFFFFF):
                                entry(a0, a1, b0, b1, o_buf, xv, q, par, aq, pat, ml, bias, st, pc, rtp)

                    _emit_core_mem(ct, a0, a1, b0, b1, o_buf, a_prod, a_cons, b_prod, b_cons, o_prod, o_cons)

        print(mctx.module)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 bert_fused_aie.py <BERT_384_256|BERT_384_512|BERT_768_128|BERT_768_512>")
    mt = sys.argv[1]
    if mt == "BERT_384_256":
        build_narrow(slotted=False)
    elif mt == "BERT_384_512":
        build_narrow(slotted=True)
    elif mt == "BERT_768_128":
        build_wide(slotted=False)
    elif mt == "BERT_768_512":
        build_wide(slotted=True)
    else:
        sys.exit(f"Unknown MODEL_TYPE: {mt}")
