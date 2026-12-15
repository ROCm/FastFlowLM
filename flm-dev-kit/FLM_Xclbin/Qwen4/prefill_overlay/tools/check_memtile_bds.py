# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Fail the build unless the dq / dqx ops' memtile configuration is what the host's re-arm assumes.

rtm_rearm (host/overlay_host.hpp) rewrites the lengths of the memtile x / y
descriptors for a dispatch of m rows per core row and the GLU, then puts them
back to m = 128; it does so by descriptor id, lock id and channel. This checks
those ids and values in the generated op table (each op as the switch loads it).
dqx differs only in its x lengths (bfp16 A tiles: 9 bytes per 8 k instead of 16).

    python3 check_memtile_bds.py host/op_configs.hpp
"""
import re
import sys

M = 128
# op -> descriptor ids -> word 0 (length) at m = 128
Y_LENGTHS = [((6, 7, 8, 9, 24, 25, 26, 27), M * 32), ((28, 29), M * 128)]
LENGTHS = {"dq": [((0, 1), M * 256), ((2, 3, 4, 5), M * 128)] + Y_LENGTHS,
           "dqx": [((0, 1), M * 144), ((2, 3, 4, 5), M * 72)] + Y_LENGTHS}
Y_S2MM, Y_MM2S = (6, 7, 8, 9, 24, 25, 26, 27), (28, 29)
# channel start queue register -> start descriptor
STARTS = {0xA0604: 0, 0xA060C: 24, 0xA0614: 6, 0xA061C: 26, 0xA0624: 8, 0xA0634: 2, 0xA063C: 28}
# lock id -> initial value
LOCKS = {0: 2, 1: 0, 2: 0, 3: 0, 4: 0, 5: 4, 6: 4, 7: 0, 8: 0}


def check(src, op):
    start = src.index(f"inline const op_config op_{op} ")
    end = src.find("inline const op_config", start + 1)
    dq = src[start:end if end >= 0 else len(src)]
    bds, locks, starts = {}, {}, {}
    for m in re.finditer(r"\{(\d+), 1, (0x[0-9A-F]+), (?:true|false), \{([^}]*)\}\}", dq):
        off = int(m.group(2), 16)
        if 0xA0000 <= off < 0xA0800:
            bds[(int(m.group(1)), (off - 0xA0000) // 0x20)] = [int(x, 16) for x in m.group(3).split(",")]
    for m in re.finditer(r"\{(\d+), 1, (0x[0-9A-F]+), (0x[0-9A-F]+|\d+)\}", dq):
        off = int(m.group(2), 16)
        if 0xC0000 <= off < 0xC0400:
            locks[(int(m.group(1)), (off - 0xC0000) // 0x10)] = int(m.group(3), 0)
    for m in re.finditer(r"\{(\d+), 1, (0x[0-9A-F]+), (0x[0-9A-F]+), (0x[0-9A-F]+), 1\}", dq):
        starts[(int(m.group(1)), int(m.group(3), 16))] = int(m.group(4), 16)

    errors = []
    cols = sorted({c for c, _ in bds})
    if len(cols) != 8:
        errors.append(f"memtile columns {cols}, want 8")
    for col in cols:
        for ids, want in LENGTHS[op]:
            for b in ids:
                d = bds.get((col, b))
                if d is None or d[0] != want:
                    errors.append(f"col {col} bd {b}: length {d and hex(d[0])}, want {hex(want)}")
        for b in Y_S2MM:
            d = bds.get((col, b))
            if d and d[4] != ((8 << 17) | 3):
                errors.append(f"col {col} bd {b}: word 4 {hex(d[4])}")
        for b in Y_MM2S:
            d = bds.get((col, b))
            if d and (d[2] != (32 << 17) or d[4] != ((M << 17) | 0x1F)):
                errors.append(f"col {col} bd {b}: words 2/4 {hex(d[2])} {hex(d[4])}")
        for q, bd in STARTS.items():
            if starts.get((col, q)) != bd:
                errors.append(f"col {col} start {hex(q)}: {starts.get((col, q))}, want {bd}")
        for lk, v in LOCKS.items():
            if locks.get((col, lk)) != v:
                errors.append(f"col {col} lock {lk}: {locks.get((col, lk))}, want {v}")
    for e in errors:
        print(f"check_memtile_bds: {op}:", e)
    if errors:
        return 1
    print(f"check_memtile_bds: {op}: {len(cols)} memtiles: descriptors, channel starts and locks as rtm_rearm assumes")
    return 0


def main(path):
    src = open(path).read()
    return max(check(src, op) for op in LENGTHS)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
