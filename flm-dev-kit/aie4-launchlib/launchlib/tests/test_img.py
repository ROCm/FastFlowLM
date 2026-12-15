# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Test of the core ELF -> .img step of tools/make_package.py and of the C++ reader.

A small ELF32 is built here with PT_LOAD segments that are the hard cases:
a PM segment that ends inside a word, a gap, DM segments with .bss (memsz > filesz),
two DM segments that join into one block with a word that is only partly valid,
a segment without content and a PT_NOTE that must be ignored. Then:

  1. extract_images() against a model that works byte by byte;
  2. write_img() and the C++ reader (build/test_img FILE) give the same blocks;
  3. the errors of extract_images().

    python3 tests/test_img.py BUILD_DIR      (BUILD_DIR/test_img is built by `make test`)
"""
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import make_package as mp  # noqa: E402

PT_LOAD, PT_NOTE = 1, 4
R, W, X = 4, 2, 1


def make_elf(segments, phoff=52):
    """ELF32 LE with the program headers `segments` = (type, vaddr, data, memsz, flags)."""
    data_at = phoff + 32 * len(segments)
    body = b""
    phdrs = b""
    for typ, vaddr, data, memsz, flags in segments:
        phdrs += struct.pack("<8I", typ, data_at + len(body), vaddr, vaddr, len(data), memsz, flags, 4)
        body += data
    ehdr = b"\x7fELF" + bytes([1, 1, 1, 0]) + bytes(8)
    ehdr += struct.pack("<HHIIIIIHHHHHH", 2, 0, 1, 0, phoff, 0, 0, 52, 32, len(segments), 40, 0, 0)
    return ehdr + phdrs + body


def model(segments):
    """The words of each space, byte by byte: {space: {word index: (value, valid mask)}}."""
    out = {mp.PM: {}, mp.DM: {}}
    for typ, vaddr, data, memsz, flags in segments:
        if typ != PT_LOAD or not memsz:
            continue
        space = mp.PM if flags & X else mp.DM
        base = vaddr if space == mp.PM else vaddr - mp.DM_VADDR
        for b in range(memsz):
            v = data[b] if b < len(data) else 0
            a = base + b
            val, mask = out[space].get(a // 4, (0, 0))
            out[space][a // 4] = (val | (v << (8 * (a % 4))), mask | (0xFF << (8 * (a % 4))))
    return out


def blocks_of(m):
    blocks = []
    for space in (mp.PM, mp.DM):
        cur = None
        for idx in sorted(m[space]):
            if cur and idx == cur[0] // 4 + len(cur[1]):
                cur[1].append(m[space][idx][0])
                cur[2].append(m[space][idx][1])
            else:
                if cur:
                    blocks.append((space, *cur))
                cur = [4 * idx, [m[space][idx][0]], [m[space][idx][1]]]
        if cur:
            blocks.append((space, *cur))
    return blocks


def main():
    build = sys.argv[1]
    bad = 0

    def fail(*msg):
        nonlocal bad
        print(*msg)
        bad += 1

    d = bytes(range(1, 200))
    segs = [
        (PT_NOTE, 0, b"note", 4, R),                      # not PT_LOAD: ignored
        (PT_LOAD, 0x0, d[:10], 10, R | X),                # PM, ends inside a word
        (PT_LOAD, 0x20, d[:16], 16, R | X),               # PM after a gap
        (PT_LOAD, 0x40, b"", 0, R | X),                   # no content: ignored
        (PT_LOAD, mp.DM_VADDR + 0x100, d[:6], 8, R | W),  # DM with .bss
        (PT_LOAD, mp.DM_VADDR + 0x108, d[:1], 1, R | W),  # 1 byte: a word that is partly valid
        (PT_LOAD, mp.DM_VADDR + 0x10C, d[:4], 4, R | W),  # next word: one block with the one before
        (PT_LOAD, mp.DM_VADDR + 0x2000, d[:8], 8, R | W), # a second DM block
    ]
    elf = make_elf(segs)
    got = mp.extract_images(elf, "synthetic")
    want = blocks_of(model(segs))
    if got != want:
        fail("extract_images differs from the model:\n got ", got, "\n want", want)
    # the facts that the model could share a mistake about
    if [(b[0], b[1], len(b[2])) for b in got] != [(0, 0, 3), (0, 0x20, 4), (1, 0x100, 4), (1, 0x2000, 2)]:
        fail("blocks", [(b[0], b[1], len(b[2])) for b in got])
    if got[0][3] != [0xFFFFFFFF, 0xFFFFFFFF, 0x0000FFFF]:
        fail("valid mask of the PM tail", [hex(x) for x in got[0][3]])
    if got[2][3] != [0xFFFFFFFF, 0xFFFFFFFF, 0x000000FF, 0xFFFFFFFF]:
        fail("valid mask of the DM block", [hex(x) for x in got[2][3]])
    if got[2][2][1] != 0x00000605:  # bytes 5, 6 from the file; the .bss bytes are 0
        fail("DM .bss", hex(got[2][2][1]))

    # The file, and the C++ reader.
    out = os.path.join(build, "test_img_out")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "core.img")
    mp.write_img(path, got)
    run = subprocess.run([os.path.join(build, "test_img"), path], check=True, capture_output=True, text=True)
    expect = "".join("%s %d %d %s\n" % ("pm" if s == mp.PM else "dm", o, len(w), " ".join(map(str, w)))
                     for s, o, w, _ in got)
    if run.stdout != expect:
        fail("C++ reader differs:\n got ", run.stdout, "\n want", expect)

    # Errors.
    def dies(what, elf_bytes, want):
        try:
            mp.extract_images(elf_bytes, "x")
        except SystemExit as e:
            if want not in str(e):
                fail(what, "message", e, "has no", want)
            return
        fail(what, "no error")

    dies("not an ELF", b"hello" * 20, "not an ELF32")
    dies("64 bit", elf[:4] + b"\x02" + elf[5:], "not an ELF32")
    dies("cut program headers", elf[:60], "cut file")
    dies("PM past the end", make_elf([(PT_LOAD, mp.MEM_SIZE[mp.PM] - 4, d[:8], 8, X)]), "passes the end of the PM")
    dies("DM below the base", make_elf([(PT_LOAD, 0x1000, d[:8], 8, W)]), "not in the DM")
    dies("DM past the end", make_elf([(PT_LOAD, mp.DM_VADDR + mp.MEM_SIZE[mp.DM], d[:8], 8, W)]), "not in the DM")
    dies("overlap", make_elf([(PT_LOAD, 0, d[:8], 8, X), (PT_LOAD, 4, d[:8], 8, X)]), "cover the same bytes")
    cut = make_elf([(PT_LOAD, 0, d[:8], 8, X)])[:-4]
    dies("segment past the end of the file", cut, "passes the end of the file")
    # Two segments in one word are fine (only the bytes may not overlap).
    two = mp.extract_images(make_elf([(PT_LOAD, 0, d[:1], 1, X), (PT_LOAD, 1, d[1:4], 3, X)]), "x")
    if two != [(mp.PM, 0, [0x04030201], [0xFFFFFFFF])]:
        fail("two segments in one word", two)

    print("blocks %d, C++ reader equal, errors checked" % len(got))
    print("TEST_IMG_PY", "FAIL (%d)" % bad if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
