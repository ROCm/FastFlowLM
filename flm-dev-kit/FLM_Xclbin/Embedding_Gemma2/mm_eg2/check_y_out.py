#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Post-build check for the host-programmed memtile y out (host/seq_gen.hpp mm_begin / mm_body).

The design leaves memtile MM2S1 (y out) without descriptors; the host writes BDs 46 / 47 on the 8 memtiles and
pushes their start queue on every mm. This verifies, in the CDO the build produced, that the design did not
take those BDs or push that queue, that the y locks start at the credits the host's BDs assume (producer 5 / 6
at 4, consumer 7 / 8 at 0), and that the y join descriptors (S2MM 1-4) write inside the pinned y buffers
(y_0 at 0, y_1 at 64 KB) with the lock ids the host's BDs use. The same for the weight ring (seq_gen.hpp MT_W_*):
the host writes BDs 45 / 22 / 23 / 43 / 44 and pushes S2MM5 / MM2S2 / MM2S3, so the design must leave them alone,
start lock free at the slot count and e / o at 0, use none of those locks, and keep its buffers out of the ring.

usage: check_y_out.py <aiecc project dir or its parent> [--dump]
"""
import glob, os, struct, sys

BD_BASE, BD_STRIDE = 0xA0000, 0x20
LOCK_BASE, LOCK_STRIDE = 0xC0000, 0x10
# keep in sync with host/seq_gen.hpp
Y_OUT_BDS, Y_OUT_QUEUE = (46, 47), 0xA063C     # MT_YOUT_BD, MT_MM2S1_QUEUE
Y_ADDR, Y_BYTES = (0, 65536), 65536           # MT_Y_ADDR, 64 m x 512 n bf16
Y_PROD, Y_CONS = (5, 6), (7, 8)               # MT_Y_PROD, MT_Y_CONS
MT_OWN_BASE_WORDS = 0x80000 // 4              # memtile own memory in the descriptor address space
MT_OWN_LOCK = 64                              # memtile own locks in the descriptor lock-id space
W_BDS = (45, 22, 23, 43, 44)                  # MT_WLOAD_BD, MT_WE_BD, MT_WO_BD
W_QUEUES = (0xA062C, 0xA0644, 0xA064C)        # MT_S2MM5_QUEUE, MT_MM2S2_QUEUE, MT_MM2S3_QUEUE
W_SLOTS, W_ADDR, W_SLOT_BYTES = 8, 131072, 37376   # MT_W_SLOTS, MT_W_ADDR, 2 x W16_HALF_BYTES
W_LOCKS = ((10, W_SLOTS), (11, 0), (12, 0))   # MT_W_FREE, MT_W_E, MT_W_O and their initial values


def commands(path):
    w = struct.unpack("<%dI" % (os.path.getsize(path) // 4), open(path, "rb").read())
    i = w[0] + 1
    while i < len(w):
        h = w[i]
        cid, ln = h & 0xFFFF, (h >> 16) & 0xFF
        extra = 0
        if ln == 0xFF:
            ln, extra = w[i + 1], 1
        yield cid, w[i + 1 + extra:i + 1 + extra + ln]
        i += 1 + extra + ln


def main():
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    root = paths[0] if paths else "."
    hits = glob.glob(os.path.join(root, "**", "main_aie_cdo_init.bin"), recursive=True) or \
           glob.glob(os.path.join(root, "**", "aie_cdo_init.bin"), recursive=True)
    if not hits:
        print("error: no (main_)aie_cdo_init.bin under", root)
        return 1
    bds, queues, locks = {}, {}, {}
    for cid, pay in commands(hits[0]):
        if cid == 0x105 and len(pay) >= 3:
            a, data = pay[1], pay[2:]
            col, row, off = (a >> 25) & 0x7F, (a >> 20) & 0x1F, a & 0xFFFFF
            if row == 1 and BD_BASE <= off < BD_BASE + 48 * BD_STRIDE and (off - BD_BASE) % BD_STRIDE == 0:
                bds[(col, (off - BD_BASE) // BD_STRIDE)] = data[:8]
        elif cid == 0x108 and len(pay) == 3:
            a, val = pay[1], pay[2]
            col, row, off = (a >> 25) & 0x7F, (a >> 20) & 0x1F, a & 0xFFFFF
            if row != 1:
                continue
            if 0xA0600 <= off < 0xA0700 and off % 8 == 4:
                queues[(col, off)] = val
            elif LOCK_BASE <= off < LOCK_BASE + 64 * LOCK_STRIDE and (off - LOCK_BASE) % LOCK_STRIDE == 0:
                locks[(col, (off - LOCK_BASE) // LOCK_STRIDE)] = val
    if "--dump" in sys.argv:
        for (col, b), d in sorted(bds.items()):
            if col == 0:
                print(f"bd {b:2d}: " + " ".join(f"{x:08x}" for x in d))
        for (col, off), v in sorted(queues.items()):
            if col == 0:
                print(f"start queue {off:#x} = {v:#x}")
        for (col, lk), v in sorted(locks.items()):
            if col == 0:
                print(f"lock {lk} init {v}")
    bad = 0

    def err(msg):
        nonlocal bad
        print("error: " + msg)
        bad += 1

    for col in range(8):
        for b in Y_OUT_BDS:
            if (col, b) in bds:
                err(f"memtile col {col} BD {b} is used by the design; the host writes it")
        if (col, Y_OUT_QUEUE) in queues:
            err(f"memtile col {col} start queue {Y_OUT_QUEUE:#x} is pushed by the design")
        for b in range(2):
            for lk, want in ((Y_PROD[b], 4), (Y_CONS[b], 0)):
                if locks.get((col, lk), 0) != want:
                    err(f"memtile col {col} y lock {lk} init {locks.get((col, lk), 0)}, expected {want}")
            # the y join descriptors of buffer b: acquire y_prod[b], release y_cons[b], base inside y_b
            lo = MT_OWN_BASE_WORDS + Y_ADDR[b] // 4
            joins = [d for (c, _), d in bds.items()
                     if c == col and (d[7] & 0xFF) == MT_OWN_LOCK + Y_PROD[b]]
            if len(joins) != 4:
                err(f"memtile col {col}: {len(joins)} descriptors acquire y lock {Y_PROD[b]}, expected 4")
            for d in joins:
                if (d[7] >> 16) & 0xFF != MT_OWN_LOCK + Y_CONS[b]:
                    err(f"memtile col {col}: a y_{b} join releases lock {((d[7] >> 16) & 0xFF) - MT_OWN_LOCK}")
                if not lo <= (d[1] & 0x7FFFF) < lo + Y_BYTES // 4:
                    err(f"memtile col {col}: a y_{b} join writes at {d[1] & 0x7FFFF:#x}, outside y_{b}")
        for b in W_BDS:
            if (col, b) in bds:
                err(f"memtile col {col} BD {b} is used by the design; the host writes it (weight ring)")
        for q in W_QUEUES:
            if (col, q) in queues:
                err(f"memtile col {col} start queue {q:#x} is pushed by the design (weight ring)")
        for lk, want in W_LOCKS:
            if locks.get((col, lk), 0) != want:
                err(f"memtile col {col} weight lock {lk} init {locks.get((col, lk), 0)}, expected {want}")
        ring_lo = MT_OWN_BASE_WORDS + W_ADDR // 4
        ring_hi = ring_lo + W_SLOTS * W_SLOT_BYTES // 4
        for (c, b), d in bds.items():
            if c != col or not d[7] >> 31:
                continue
            if (d[7] & 0xFF) in [MT_OWN_LOCK + lk for lk, _ in W_LOCKS] or \
               ((d[7] >> 16) & 0xFF) in [MT_OWN_LOCK + lk for lk, _ in W_LOCKS]:
                err(f"memtile col {col} BD {b} uses a weight ring lock")
            base = d[1] & 0x7FFFF
            if ring_lo <= base < ring_hi:
                err(f"memtile col {col} BD {b} addresses {base:#x}, inside the weight ring")
    if bad:
        return 1
    print(f"check_y_out: 8 memtiles leave BDs {Y_OUT_BDS} and queue {Y_OUT_QUEUE:#x} to the host; "
          f"y joins in y_0 / y_1 with locks {Y_PROD} / {Y_CONS}; weight ring BDs {W_BDS}, queues "
          f"{', '.join(hex(q) for q in W_QUEUES)} and {W_SLOTS} slots at {W_ADDR} free, locks {W_LOCKS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
