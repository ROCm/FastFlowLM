# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Read back the ELF that tests/test_elf.cpp wrote and compare it with what was put in.

test_elf writes mine.elf (made by the aiebu library from our assembly text) and expect.txt (the
instructions of every page of every instance). This script finds each instance through the symbol
table and the groups, decodes the instructions of its pages and compares them.

    python3 tests/test_elf.py BUILD_DIR       (after BUILD_DIR/test_elf OUTDIR)
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import elfsec  # noqa: E402

# Opcode -> encoded size (aiebu).
SIZE = {0x00: 8, 0x03: 16, 0x05: 12, 0x06: 8, 0x07: 4, 0x09: 4, 0x0B: 12, 0x0C: 8, 0x0E: 8, 0x14: 16, 0x16: 4, 0xFF: 4}


def decode(page):
    """The instructions of one page: (opcode, a, b, c) without uC-DMA and EOF. Same fields as expect.txt."""
    out = []
    p = 16
    while True:
        op = page[p]
        if op not in SIZE:
            raise ValueError("unknown opcode 0x%02x at %d" % (op, p))
        u16 = lambda at: struct.unpack_from("<H", page, p + at)[0]  # noqa: E731
        u32 = lambda at: struct.unpack_from("<I", page, p + at)[0]  # noqa: E731
        if op == 0xFF:
            return out
        if op == 0x00:
            out.append((op, u16(2), 0, 0))
        elif op == 0x03:
            out.append((op, u32(4), u32(8), u32(12)))
        elif op == 0x05:
            out.append((op, u32(4), u32(8), 0))
        elif op == 0x06:
            out.append((op, u16(2), page[p + 4], page[p + 6]))
        elif op == 0x07 or op == 0x16:  # END_JOB, NOP
            out.append((op, 0, 0, 0))
        elif op == 0x0B:  # WRITE_32_D flags, address, value
            out.append((op, page[p + 2], u32(4), u32(8)))
        elif op == 0x0C:  # READ_32 register, address
            out.append((op, page[p + 2], u32(4), 0))
        elif op == 0x0E:
            out.append((op, u16(4), u16(6), 0))
        elif op == 0x14:  # MASK_POLL_32 address, mask, value
            out.append((op, u32(4), u32(8), u32(12)))
        p += SIZE[op]


def main():
    build = sys.argv[1]
    out = os.path.join(build, "test_elf_out")
    os.makedirs(out, exist_ok=True)
    subprocess.run([os.path.join(build, "test_elf"), out], check=True)

    expect = {}
    for line in open(os.path.join(out, "expect.txt")):
        name, uc, page, op, a, b, c = line.split()
        expect.setdefault(name, {}).setdefault((int(uc), int(page)), []).append((int(op), int(a), int(b), int(c)))

    hdr, secs, _ = elfsec.read_elf(os.path.join(out, "mine.elf"))
    bad = 0

    def fail(*msg):
        nonlocal bad
        print(*msg)
        bad += 1

    if any(s["name"].startswith(".dump") for s in secs):
        fail("the ELF has a .dump section (disabledump)")
    # aiebu >= a06920d7 (#377) writes 269; older aiebu (XRT 2.26.0, e82e28cb) writes 1.
    if hdr["machine"] not in (1, 269) or hdr["osabi"] != 0x46:
        fail("header", hdr)

    # The instance symbols, in name order, after the kernel symbol.
    syms = elfsec.symbols(secs, ".symtab", ".strtab")
    kernel = syms[1][0]
    names = [s[0] for s in syms[2:]]
    if not kernel.startswith("_Z4main") or kernel.count("Pc") != 4:
        fail("kernel symbol", kernel)
    if names != sorted(names) or set(names) != set(expect):
        fail("instance symbols", names, "expected", sorted(expect))

    groups = [s for s in secs if s["name"].startswith(".group.")]
    if len(groups) != len(names):
        fail("groups", len(groups), "for", len(names), "instances")
    patches = 0
    for g in groups:
        words = struct.unpack("<%dI" % (len(g["data"]) // 4), g["data"])
        name = syms[g["info"]][0]  # sh_info = the symbol of the instance
        members = [secs[i] for i in words[1:]]
        texts = [m for m in members if m["name"].startswith(".ctrltext.")]
        if g["name"] != ".group.%d" % names.index(name):
            fail(g["name"], "is not the group of", name)
        pages = {}
        for t in texts:
            _, _, uc, p = t["name"].split(".")[:4]  # .ctrltext.<uc>.<page>.<g>
            pages[(int(uc), int(p))] = decode(t["data"])
        if sorted(pages) != sorted(expect[name]):
            fail(name, "pages", sorted(pages), "expected", sorted(expect[name]))
            continue
        for p in sorted(pages):
            if pages[p] != expect[name][p]:
                i = next((i for i in range(min(len(pages[p]), len(expect[name][p]))) if pages[p][i] != expect[name][p][i]), None)
                fail(name, "page", p, "differs at instruction", i, "of", len(pages[p]), len(expect[name][p]))
            patches += sum(1 for x in pages[p] if x[0] == 0x0E)

    rela = next(s for s in secs if s["name"] == ".rela.dyn")
    if rela["size"] != 12 * patches:
        fail(".rela.dyn has", rela["size"] // 12, "entries for", patches, "patches")

    print("instances %d, pages %d, patches %d, sections %d" % (len(names), sum(len(v) for v in expect.values()), patches, len(secs)))
    print("TEST_ELF_PY", "FAIL (%d)" % bad if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
