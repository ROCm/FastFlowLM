# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

import os
import sys
# Add the parent directory to the path so we can import iron as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from ml_dtypes import bfloat16
import aie.dialects.aie as aie
from utils import AIE_MT_IP, comment_print


class kv_memtile(AIE_MT_IP):
    """K/V of the attention CUs whose stream comes from this column's shim: one slot per CU,
    each a K and a V stream with ping / pong buffers of lc rows. Slot s is written by S2MM
    2s (K) and 2s + 1 (V) and read by MM2S 2s (K) and 2s + 1 (V); each buffer has one writer
    and one reader. MT2 holds global CU0 and sliding CU1 (IT2's streams), MT4 sliding CU0 and
    global CU1 (IT4's): every shim stream goes straight up its own column, and only the
    memtile -> core circuits cross between columns. A sliding and a global slot never run in
    the same call.

    add_cu() per CU, then finalize() once to write the memtile's DMA program."""

    def __init__(self, tile):
        super().__init__(tile)
        self.slots = []

    def add_cu(self, name: str, lc: int, row: int, v_head: int = 0) -> int:
        """A CU reading lc x row K and V tiles ([row / 8 blocks][lc tokens][8], the layout the
        attention kernels walk). With v_head, V goes out token-major per head instead,
        [row / v_head heads][lc tokens][v_head] (the sliding kernel's elementwise S.V).
        Returns its slot."""
        s = len(self.slots)
        assert s < 3, "a memtile has 6 S2MM / MM2S channels"
        mem_ty = np.ndarray[(lc, row), np.dtype[bfloat16]]
        bufs = [[aie.buffer(self.mt, mem_ty, name = f"{name}_{kv}_mem_buffer_{p}_{self.mt_row}_{self.mt_col}") for p in range(2)]
                for kv in ("k", "v")]
        locks = [(aie.lock(self.mt, lock_id = 4 * s + 2 * i, init = 2), aie.lock(self.mt, lock_id = 4 * s + 2 * i + 1, init = 0))
                 for i in range(2)]
        k_order = [(row // 8, 8), (lc, row), (8, 1)]
        v_order = [(row // v_head, v_head), (lc, row), (v_head, 1)] if v_head else k_order
        comment_print(f"kv_memtile ({self.mt_row}, {self.mt_col}) slot {s}: {name}, lc {lc}, row {row}, K order {k_order}, V order {v_order}")
        self.slots.append((bufs, locks, (k_order, v_order), lc * row))
        return s

    def add_kvbfp(self, name: str, block_bytes: int) -> int:
        """A kvbfp pair reading raw 8-token blocks on two independent channels (no transpose)."""
        s = len(self.slots)
        assert s < 3, "a memtile has 6 S2MM / MM2S channels"
        mem_ty = np.ndarray[(block_bytes,), np.dtype[np.uint8]]
        bufs = [[aie.buffer(self.mt, mem_ty, name = f"{name}_{kv}_mem_buffer_{p}_{self.mt_row}_{self.mt_col}") for p in range(2)]
                for kv in ("s0", "s1")]
        locks = [(aie.lock(self.mt, lock_id = 4 * s + 2 * i, init = 2), aie.lock(self.mt, lock_id = 4 * s + 2 * i + 1, init = 0))
                 for i in range(2)]
        comment_print(f"kv_memtile ({self.mt_row}, {self.mt_col}) slot {s}: {name} kvbfp, {block_bytes} B/block")
        self.slots.append((bufs, locks, (None, None), None))
        return s

    def __call__(self):
        pass

    def finalize(self):
        # (direction, channel, [ping, pong], acquire, release, len, dims)
        chans = []
        for s, (bufs, locks, orders, ln) in enumerate(self.slots):
            for i in range(2):
                prod, cons = locks[i]
                chans.append((aie.DMAChannelDir.S2MM, 2 * s + i, bufs[i], prod, cons, None, None))
                chans.append((aie.DMAChannelDir.MM2S, 2 * s + i, bufs[i], cons, prod, ln, orders[i]))

        @aie.memtile_dma(self.mt)
        def memtile_dma_body(block):
            n = len(chans)
            end = 3 * n
            for idx, (d, ch, bb, acq, rel, l, dims) in enumerate(chans):
                start, b0, b1 = block[3 * idx], block[3 * idx + 1], block[3 * idx + 2]
                nxt = block[3 * idx + 3] if idx + 1 < n else block[end]
                if idx > 0:
                    with start:
                        aie.dma_start(channel_dir = d, channel_index = ch, dest = b0, chain = nxt)
                else:
                    aie.dma_start(channel_dir = d, channel_index = ch, dest = b0, chain = nxt)
                for k, (blk, other) in enumerate([(b0, b1), (b1, b0)]):
                    with blk:
                        aie.use_lock(acq, aie.LockAction.AcquireGreaterEqual, value = 1)
                        if l is None:
                            aie.dma_bd(bb[k])
                        else:
                            aie.dma_bd(bb[k], offset = 0, len = l, dimensions = dims)
                        aie.use_lock(rel, aie.LockAction.Release, value = 1)
                        aie.next_bd(other)
            with block[end]:
                aie.EndOp()

    def K_in(self, slot):
        return self.S2MM[2 * slot]

    def V_in(self, slot):
        return self.S2MM[2 * slot + 1]

    def K_out(self, slot):
        return self.MM2S[2 * slot]

    def V_out(self, slot):
        return self.MM2S[2 * slot + 1]
