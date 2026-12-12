#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Post-build check for the fused block (iron/block_fused_aie.py): the host sequence (host/seq_gen.hpp) owns every
memtile descriptor, start queue and lock. This verifies, in the CDO the build produced, that the design wrote no
memtile descriptor and pushed no memtile start queue.

usage: check_memtile_bds.py <aiecc project dir or its parent> [--dump]
"""
import glob, os, struct, sys

BD_BASE, BD_STRIDE = 0xA0000, 0x20
LOCK_BASE, LOCK_STRIDE = 0xC0000, 0x10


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
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    dump = "--dump" in sys.argv
    hits = glob.glob(os.path.join(root, "**", "main_aie_cdo_init.bin"), recursive=True) or \
           glob.glob(os.path.join(root, "**", "aie_cdo_init.bin"), recursive=True)
    if not hits:
        print("error: no (main_)aie_cdo_init.bin under", root)
        return 1
    bds, queues, locks = {}, {}, {}
    for path in hits[:1]:
        for cid, pay in commands(path):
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
    if dump:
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
    for (col, b) in sorted(bds):
        print(f"error: memtile col {col} BD {b} is written by the design; the host owns all memtile BDs")
        bad += 1
    for (col, q), v in sorted(queues.items()):
        print(f"error: memtile col {col} start queue {q:#x} = {v:#x} is pushed by the design")
        bad += 1
    if bad:
        return 1
    print("check_memtile_bds: no memtile descriptor or start queue in the design; the host owns them all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
