# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Read the sections of a 32-bit little-endian ELF. Used by the golden tests.

    python3 elfsec.py FILE                list sections
    python3 elfsec.py A B [--skip-dump]   compare two ELFs section by section
"""
import struct
import sys


def read_elf(path):
    b = open(path, "rb").read()
    assert b[:4] == b"\x7fELF" and b[4] == 1 and b[5] == 1, "not ELF32 LE"
    (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags, e_ehsize,
     e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<HHIIIIIHHHHHH", b, 16)
    hdr = dict(osabi=b[7], abiver=b[8], type=e_type, machine=e_machine, phnum=e_phnum, shnum=e_shnum)
    secs = []
    for i in range(e_shnum):
        (name, typ, flags, addr, off, size, link, info, align, entsize) = struct.unpack_from(
            "<IIIIIIIIII", b, e_shoff + i * e_shentsize)
        secs.append(dict(name_off=name, type=typ, flags=flags, addr=addr, off=off, size=size,
                         link=link, info=info, align=align, entsize=entsize))
    stro = secs[e_shstrndx]["off"]
    for s in secs:
        end = b.index(b"\0", stro + s["name_off"])
        s["name"] = b[stro + s["name_off"]:end].decode()
        s["data"] = b[s["off"]:s["off"] + s["size"]] if s["type"] != 0 else b""
    phdrs = []
    for i in range(e_phnum):
        phdrs.append(struct.unpack_from("<IIIIIIII", b, e_phoff + i * e_phentsize))
    return hdr, secs, phdrs


def strtab(sec, off):
    d = sec["data"]
    return d[off:d.index(b"\0", off)].decode()


def symbols(secs, symname, strname):
    sym = next(s for s in secs if s["name"] == symname)
    st = next(s for s in secs if s["name"] == strname)
    out = []
    for i in range(0, sym["size"], 16):
        n, v, sz, info, other, shndx = struct.unpack_from("<IIIBBH", sym["data"], i)
        out.append((strtab(st, n) if n else "", v, sz, info, shndx))
    return out


def compare(pa, pb, skip_dump=True):
    ha, sa, pha = read_elf(pa)
    hb, sb, phb = read_elf(pb)
    bad = 0
    if ha != hb:
        print("header differs:", ha, hb)
        bad += 1
    na = {s["name"]: s for s in sa if not (skip_dump and s["name"].startswith(".dump"))}
    nb = {s["name"]: s for s in sb if not (skip_dump and s["name"].startswith(".dump"))}
    for n in sorted(set(na) | set(nb)):
        if n not in na or n not in nb:
            print("only in", "A" if n in na else "B", n)
            bad += 1
            continue
        a, b = na[n], nb[n]
        # the section index in link/info and the addresses can differ when .dump is skipped
        for k in ("type", "flags", "align", "entsize", "size"):
            if a[k] != b[k]:
                print("%s: %s differs %s vs %s" % (n, k, a[k], b[k]))
                bad += 1
        if a["data"] != b["data"] and n not in (".note.xrt.UID", ".shstrtab"):
            d = next((i for i in range(min(len(a["data"]), len(b["data"]))) if a["data"][i] != b["data"][i]), None)
            print("%s: data differs (first byte %s)" % (n, d))
            bad += 1
    print("sections A %d B %d, differences %d" % (len(na), len(nb), bad))
    return bad


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) == 1:
        h, secs, ph = read_elf(args[0])
        print(h)
        for i, s in enumerate(secs):
            print("%3d %-28s type %2d flags %x addr %08x off %06x size %6d link %2d info %3d" % (
                i, s["name"], s["type"], s["flags"], s["addr"], s["off"], s["size"], s["link"], s["info"]))
    else:
        sys.exit(1 if compare(args[0], args[1], "--keep-dump" not in sys.argv) else 0)
