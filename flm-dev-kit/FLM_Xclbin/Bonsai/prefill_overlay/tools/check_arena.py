# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Check the base design's core memory: every matmul buffer where ../prefill_mm put it, the dispatcher
words where the layout says, and the program's own data (.data / .bss / .rodata) clear of every
buffer of both ops and of the words.

    python3 tools/check_arena.py BASE_ADDRESSES LAYOUT_JSON BASE_PRJ
"""
import glob
import json
import os
import re
import subprocess
import sys

DM_VIEW = 0x70000   # a core sees its own data memory at 0x70000 + address


def main():
    text = open(sys.argv[1]).read()
    layout = json.load(open(sys.argv[2]))
    found = {}
    for col, row, addr, name in re.findall(
            r'aie\.buffer\(%tile_(\d+)_(\d+)\) \{address = (\d+) : i32[^}]*sym_name = "([^"]+)"', text):
        col, row = int(col), int(row)
        if row >= 2:
            found[(col, row, name[: -len(f"_{row}_{col}")])] = int(addr)

    busy = [(layout["words"], layout["words"] + layout["words_bytes"], "dispatcher words")]
    for (a, n) in layout["attn"].values():
        busy.append((a, a + n, "attention buffer"))
    for col in range(8):
        for row in range(2, 6):
            table = layout["mm_even"] if row % 2 == 0 else layout["mm_odd"]
            for role, (a, _n) in table.items():
                got = found.get((col, row, role))
                assert got == a, f"core ({col}, {row}) {role} at {got}, ../prefill_mm has {a}"
            assert found.get((col, row, "ovl_words")) == layout["words"], f"core ({col}, {row}) words misplaced"
    for table in (layout["mm_even"], layout["mm_odd"]):
        for (a, n) in table.values():
            busy.append((a, a + n, "matmul buffer"))

    readelf = os.path.join(os.environ["PEANO_INSTALL_DIR"], "bin", "llvm-readelf")
    # Upstream aiecc writes BASE_ADDRESSES beside the xclbin and each core ELF
    # in <prj>/elfs_main_core_<col>_<row>/; the elfs_ prefix skips the probe ELFs.
    prj = sys.argv[3]
    elfs = sorted(glob.glob(os.path.join(prj, "elfs_*", "elfs_*.elf")))
    assert len(elfs) == 32, f"{len(elfs)} core ELFs"
    top = 0
    for elf in elfs:
        out = subprocess.run([readelf, "-S", "-W", elf], capture_output=True, text=True, check=True).stdout
        for name, addr, size in re.findall(r'\]\s+(\.\S+)\s+\S+\s+([0-9a-f]{8})\s+[0-9a-f]+\s+([0-9a-f]+)', out):
            a, n = int(addr, 16), int(size, 16)
            if n == 0 or not (DM_VIEW <= a < DM_VIEW + 0x10000):
                continue
            a -= DM_VIEW
            for lo, hi, what in busy:
                assert a + n <= lo or a >= hi, \
                    f"{os.path.basename(elf)}: {name} 0x{a:04X}+{n} overlaps a {what} at 0x{lo:04X}-0x{hi:04X}"
            top = max(top, a + n)
    print(f"matmul buffers as in ../prefill_mm and words at 0x{layout['words']:04X} on all 32 cores; "
          f"program data clear of both ops (ends at 0x{top:04X})")


if __name__ == "__main__":
    main()
