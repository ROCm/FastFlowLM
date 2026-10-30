#!/usr/bin/env python3
"""Make the package of designs for the launch library (aie4-launchlib/launchlib).

    make_package.py -o PKG_DIR NAME=DESIGN_FOLDER [NAME=DESIGN_FOLDER ...]

DESIGN_FOLDER is what `make` leaves in an example folder (it has project/).
For each design the folder PKG_DIR/NAME/ gets:

    init.cdo                  project/cdo_main/main_aie_cdo_init.bin (copy)
    core_<c>_<r>_b0.img       PM and DM images of the core, linked at PM base 0x0000
    core_<c>_<r>_b1.img       the same, linked at PM base 0x4000
    manifest.txt              names and sizes (see below)

The designs are built with aiecc, by chess (`--xchesscc`) or by Peano
(`--peano`, the LLVM compiler of aietools; no chess license). Bank 0 is the
ELF of aiecc, linked again, so that all files come from one tool. The link is
the link command of aiecc for the tool that built the design (project/ has
main_core_<c>_<r>.bcf: chess; else ldScripts_main_core_<c>_<r>.ld.script:
Peano), with its link file changed so that the code is in the bank:

  chess   `xchesscc_wrapper aie4 ... +l <bcf>`; chess runs `bridge` with the
          license setup of aietools. Two lines of the BCF change:
          `_symbol _main_init <base>` and `_reserved PM` for the other bank
          (MEASURED: for the three fp32 designs the code bytes are the same at
          each base and only the jump table in the DM changes, by +base).
  Peano   `clang ... -fuse-ld=ld.lld <core .o> -Wl,-T,<linker script>`. Two
          places of the script change: the `program` memory is
          `ORIGIN = <base>, LENGTH = 16 KB`, and the `. = 0x0;` before `.text`
          is `. = <base>;`, so `__start` (crt0) is at the base, where the core
          starts (Core_PC).

Both banks are linked, not derived from one another: the code has absolute
addresses (calls, jumps).

The core ELFs stay in `work/<design>/<c>_<r>_b<bank>/core.elf`. The package has
only what the C++ library reads: the images. The ELF is read here, once
(`extract_images`), so the library has no ELF reader.

.img (little endian words):
    magic 'AIMG' (0x474D4941), number of blocks
    for each block: space (0 = PM, 1 = DM), byte offset in that memory,
                    number of words, then the words
The PM blocks come first, each space in ascending order, no overlap. A block
is a run of adjacent words; a segment that ends inside a word is padded with
zero bytes (the .bss of a segment, `memsz > filesz`, is zero bytes too).

The bank 0 images are checked against the elfs CDO of aiecc
(`project/cdo_main/main_aie_cdo_elfs.bin`): the same words at the same array
addresses, on the bytes that come from the ELF (the CDO loader of aiecc pads a
PM section with the next bytes of the file).

manifest.txt: one fact in each line, the C++ code does not parse MLIR:
    design NAME
    core COL ROW                    a core tile with a program (ROW is the design row)
    route ID COL ROW BUNDLE CHAN COL ROW BUNDLE CHAN
                                    one source -> dest pair of an `aie.packet_flow(ID)` of
                                    project/input_with_symbols.mlir (a flow with N dests gives N
                                    lines). COL and ROW are the logical column and row of the tile
                                    (ROW 0 = shim, 1 = mem tile, 2 and up = core tiles); BUNDLE is
                                    the MLIR name (DMAControl, TileControl, Control32, ...). The C++
                                    finds the ids of its control packets, answers and tokens here
                                    (Package::route_from / route_to). The tool checks the ids
                                    against the controller_id of the tiles: each flow to the
                                    TileControl of a mem or core tile, and each flow from Control32 of
                                    a shim to Controller32, has the controller_id of that tile (aiecc,
                                    AIEPlaceTiles.cpp emitAIE4ControlWiring, builds the shim routes
                                    with it; the *_placed.py designs write both by hand).
    buffer NAME COL ROW ADDRESS BYTES
    lock NAME COL ROW ID INIT       NAME is the sym_name of the lock, or its SSA name
                                    (`%lock_0_2_0` -> lock_0_2_0) if it has none
    trace 0|1
The facts come from the ops of the device (tiles, buffers, locks, trace). The
manifest does not read the runtime sequence of the design, so a design without
one gets a package too. What only the sequence knows is in the C++ sequence:
the element size of a kernel argument (`Arg::elem_bytes`) and the shim channel
of each transfer (`ShimChannel`; the `aie.shim_dma_allocation` names are not
in the manifest).
The link scripts and logs are in `--work DIR` (default: `work/` next to PKG_DIR).
Peano: `--peano DIR`, else $PEANO, else $AIETOOLS_ROOT/lnx64.o/tools/peano.
Chess: xchesscc_wrapper and xchesscc on PATH.
Environment: source util-scripts/setup-mlir-environment.sh and
mlir-aie/activate-env.sh first.
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BASES = {0: 0x0000, 1: 0x4000}
BANK_BYTES = 0x4000  # one bank = half the PM: a chain loads the next app in the other half
# Free bytes at the end of each bank. Found on the NPU: a bank-1 image whose
# code ends at 0x7FE0 (32 B before the end of the PM) hangs the core; the same
# code ending at 0x7EE0 runs. The core likely fetches past the end of the PM.
# Keep the same rule for bank 0, so both banks hold the same images.
BANK_TAIL_FREE = 0x100
PC_ALIGN = 16
LDSCRIPT = re.compile(r"^ldScripts_main_core_(\d+)_(\d+)\.ld\.script$")
BCF = re.compile(r"^main_core_(\d+)_(\d+)\.bcf$")
MAIN_INIT = re.compile(r"^_symbol _main_init .*$", re.M)
INCLUDE = re.compile(r"^_include\s+_file\s+(\S+)", re.M)
PROGRAM = re.compile(r"^(\s*program\s*\(RX\)\s*:\s*)ORIGIN\s*=\s*0\s*,\s*LENGTH\s*=\s*0x8000\s*$", re.M)
TEXT_START = re.compile(r"^(\s*)\.\s*=\s*0x0\s*;(\s*\n\s*\.text\s*:)", re.M)

IMG_MAGIC = 0x474D4941  # 'AIMG'
PM, DM = 0, 1
MEM_SIZE = {PM: 32 * 1024, DM: 128 * 1024}
DM_VADDR = 0xE0000  # vaddr of the DM in the core ELF
# Core tile (design row + 4 is the array row): the PM and DM ranges of hw_gen.hpp (hw::info).
CORE_ROW_SHIFT = 4
PM_ADDR = 0x80000


def die(msg):
    sys.exit("make_package: " + msg)


def rebase_ldscript(text, base):
    """The linker script of aiecc with the code in the bank at `base` (16 KB).
    The linker fails if the code does not fit."""
    if base % PC_ALIGN:
        die("PM base %#x is not a multiple of %d" % (base, PC_ALIGN))
    text, n = PROGRAM.subn(r"\g<1>ORIGIN = %#x, LENGTH = %#x" % (base, BANK_BYTES), text)
    if n != 1:
        die("linker script: no single 'program (RX) : ORIGIN = 0, LENGTH = 0x8000' line")
    text, n = TEXT_START.subn(r"\g<1>. = %#x;\g<2>" % base, text)
    if n != 1:
        die("linker script: no single '. = 0x0;' before '.text'")
    return text


def rebase_bcf(text, base):
    """The BCF of aiecc (chess) with the code in the bank at `base` (16 KB).
    The linker fails if the code does not fit."""
    if base % PC_ALIGN:
        die("PM base %#x is not a multiple of %d" % (base, PC_ALIGN))
    if not MAIN_INIT.search(text):
        die("BCF has no '_symbol _main_init' line")
    text = MAIN_INIT.sub("_symbol _main_init %s" % (hex(base) if base else "0"), text)
    if not text.endswith("\n"):
        text += "\n"
    if base:
        text += "_reserved PM 0x0 %#x // keep code out of the lower PM\n" % base
    else:
        text += "_reserved PM %#x %#x // keep code out of the upper PM (bank 1)\n" % (BANK_BYTES, BANK_BYTES)
    return text


def chess_link_command(objs, bcf, out_elf, workdir):
    """The link of aiecc (the `elfs_main_core_*` step of `aiecc -v --xchesscc`)."""
    if not shutil.which("xchesscc_wrapper"):
        die("xchesscc_wrapper is not on PATH (source the environment).")
    return ["xchesscc_wrapper", "aie4", "+w", os.path.join(workdir, "w"), "-d", "-f",
            *objs, "+l", bcf, "-o", out_elf]


def find_peano(arg):
    p = arg or os.environ.get("PEANO")
    if not p and os.environ.get("AIETOOLS_ROOT"):
        p = os.path.join(os.environ["AIETOOLS_ROOT"], "lnx64.o", "tools", "peano")
    if not p or not os.path.exists(os.path.join(p, "bin", "ld.lld")):
        die("Peano not found (use --peano DIR, or set PEANO or AIETOOLS_ROOT).")
    return os.path.realpath(p)


def link_command(peano, obj, script, out_elf):
    """The link of aiecc (the `elfs_main_core_*` step of `aiecc -v --peano`)."""
    return [os.path.join(peano, "bin", "clang"), "-O2", "--target=aie4-none-unknown-elf",
            "-fuse-ld=" + os.path.join(peano, "bin", "ld.lld"), obj,
            "-Wl,--gc-sections", "-Wl,--emit-relocs", "-Wl,--orphan-handling=error",
            "-Wl,-T," + script, "-o", out_elf]


# ---- the images of a core ELF ------------------------------------------------

def extract_images(elf, name="elf"):
    """The PM and DM blocks of a core ELF (ELF32, little endian) as a list of
    (space, byte offset, words, valid), PM first. `valid` has the mask of the
    bytes of each word that come from a segment (the others are zero padding).

    PT_LOAD segments only. A segment with flag X is PM (vaddr = PM address), the
    others are DM (offset = vaddr - 0xE0000). `memsz > filesz` is zero bytes."""
    if len(elf) < 52 or elf[:4] != b"\x7fELF" or elf[4] != 1 or elf[5] != 1:
        die("%s: not an ELF32 little-endian file" % name)
    phoff, = struct.unpack_from("<I", elf, 28)
    phentsize, phnum = struct.unpack_from("<HH", elf, 42)
    if phentsize != 32:
        die("%s: unexpected program header size" % name)
    if phoff + phnum * 32 > len(elf):
        die("%s: cut file (program headers)" % name)
    mem = {s: bytearray(n) for s, n in MEM_SIZE.items()}
    val = {s: bytearray(n) for s, n in MEM_SIZE.items()}
    for i in range(phnum):
        kind, off, vaddr, _, filesz, memsz, flags, _ = struct.unpack_from("<8I", elf, phoff + 32 * i)
        if kind != 1 or not memsz:  # PT_LOAD with content
            continue
        space = PM if flags & 1 else DM
        if space == PM:
            base = vaddr
            if vaddr + memsz > MEM_SIZE[PM]:
                die("%s: PM segment passes the end of the PM" % name)
        else:
            if vaddr < DM_VADDR or vaddr - DM_VADDR + memsz > MEM_SIZE[DM]:
                die("%s: data segment at %#x is not in the DM" % (name, vaddr))
            base = vaddr - DM_VADDR
        if off + filesz > len(elf):
            die("%s: segment passes the end of the file" % name)
        if any(val[space][base:base + memsz]):
            die("%s: two segments cover the same bytes (%s at %#x)" % (name, "PM" if space == PM else "DM", base))
        mem[space][base:base + filesz] = elf[off:off + filesz]
        val[space][base:base + memsz] = b"\xff" * memsz
    blocks = []
    for space in (PM, DM):
        cur = None  # [offset, words, valid]
        for w in range(MEM_SIZE[space] // 4):
            if not any(val[space][4 * w:4 * w + 4]):
                if cur:
                    blocks.append((space, *cur))
                    cur = None
                continue
            if cur is None:
                cur = [4 * w, [], []]
            cur[1].append(struct.unpack_from("<I", mem[space], 4 * w)[0])
            cur[2].append(struct.unpack_from("<I", val[space], 4 * w)[0])
        if cur:
            blocks.append((space, *cur))
    return blocks


def check_bank(blocks, base, name):
    """The PM blocks of a bank are in [base, base + 16 KB - BANK_TAIL_FREE)."""
    end = base + BANK_BYTES - BANK_TAIL_FREE
    for space, offset, words, _ in blocks:
        if space == PM and (offset < base or offset + 4 * len(words) > end):
            die("%s: PM %#x..%#x is not in %#x..%#x (16 KB bank, half the PM, "
                "minus %d free bytes at the end: see BANK_TAIL_FREE)" %
                (name, offset, offset + 4 * len(words), base, end, BANK_TAIL_FREE))


def write_img(path, blocks):
    out = bytearray(struct.pack("<II", IMG_MAGIC, len(blocks)))
    for space, offset, words, _ in blocks:
        out += struct.pack("<III", space, offset, len(words))
        out += struct.pack("<%dI" % len(words), *words)
    with open(path, "wb") as f:
        f.write(out)


# ---- check against the elfs CDO of aiecc -------------------------------------

def parse_cdo(data, name):
    """The writes of a CDO: (op, address, mask, words), op = write | mask | block.
    Same commands as launchlib/include/launch/formats/cdo.hpp (0x108, 0x107, 0x105, marker 0x111)."""
    if len(data) % 4 or len(data) < 20:
        die("%s: not a CDO (size %d)" % (name, len(data)))
    w = struct.unpack("<%dI" % (len(data) // 4), data)
    if w[1] != 0x4F4443:
        die("%s: no CDO signature" % name)
    out = []
    i = 5
    while i < len(w):
        cmd, n, hdr = w[i] & 0xFFFF, (w[i] >> 16) & 0xFF, 1
        if n == 0xFF:
            if i + 1 >= len(w):
                die("%s: cut command" % name)
            n, hdr = w[i + 1], 2
        if i + hdr + n > len(w):
            die("%s: command passes the end" % name)
        p = w[i + hdr:i + hdr + n]
        if cmd in (0x108, 0x107, 0x105):
            fixed = 4 if cmd == 0x107 else 3
            if n < fixed or (cmd != 0x105 and n != fixed) or p[0] != 0:
                die("%s: bad command %#x" % (name, cmd))
            if cmd == 0x108:
                out.append(("write", p[1], 0xFFFFFFFF, [p[2]]))
            elif cmd == 0x107:
                out.append(("mask", p[1], p[2], [p[3]]))
            else:
                out.append(("block", p[1], 0xFFFFFFFF, list(p[2:])))
        elif cmd != 0x111:
            die("%s: unknown CDO command %#x" % (name, cmd))
        i += hdr + n
    return out


def core_mem_address(addr):
    """True for an address in the PM or DM of a core tile (array row 6 and up)."""
    off = addr & 0xFFFFF
    return ((addr >> 20) & 0x1F) >= 6 and (off <= 0x1FFFF or PM_ADDR <= off <= PM_ADDR + 0x7FFF)


def array_address(col, row, offset):
    return (col << 25) | (row << 20) | offset


def add_bank0_words(elf_val, elf_mask, col, row, blocks):
    for space, offset, words, valid in blocks:
        first = array_address(col, row + CORE_ROW_SHIFT, offset + (PM_ADDR if space == PM else 0))
        for i, (w, v) in enumerate(zip(words, valid)):
            elf_val[first + 4 * i] = w
            elf_mask[first + 4 * i] = v


def check_against_cdo(name, project, elf_val, elf_mask):
    """The images of bank 0 equal the PM and DM writes of the elfs CDO of aiecc."""
    path = os.path.join(project, "cdo_main", "main_aie_cdo_elfs.bin")
    if not os.path.exists(path):
        die("missing " + path)
    cdo_val, cdo_mask = {}, {}
    for op, addr, mask, data in parse_cdo(open(path, "rb").read(), path):
        if op == "write":
            continue  # a register write of the loader
        if op == "mask":
            if not core_mem_address(addr):
                continue  # core control or DMA channel reset
            cdo_val[addr] = (cdo_val.get(addr, 0) & ~mask) | (data[0] & mask)
            cdo_mask[addr] = cdo_mask.get(addr, 0) | mask
            continue
        for i, w in enumerate(data):
            cdo_val[addr + 4 * i] = w
            cdo_mask[addr + 4 * i] = 0xFFFFFFFF
    bad = []
    for at, ev in elf_mask.items():
        cm = cdo_mask.get(at, 0)
        if ev & ~cm or (elf_val[at] & ev) != (cdo_val.get(at, 0) & ev & cm):
            bad.append("differs at %#010x: image %08x/%08x cdo %08x/%08x" %
                       (at, elf_val[at], ev, cdo_val.get(at, 0), cm))
    bad += ["cdo-only word at %#010x" % at for at in cdo_mask if at not in elf_mask]
    if bad:
        die("%s: the images of bank 0 are not the elfs CDO of aiecc (%d words):\n  %s" %
            (name, len(bad), "\n  ".join(bad[:5])))
    return len(elf_val)


def relink(root, col, row, base, workdir, peano):
    """Link the core at PM base `base`: with chess when `peano` is None (the
    BCF of aiecc), else with Peano (its linker script). Returns the path of
    the ELF in `workdir`."""
    project = os.path.join(root, "project")
    tag = "%d_%d" % (col, row)
    obj = os.path.join(project, "objects_main_core_%s" % tag, "objects_main_core_%s.o" % tag)
    if peano:
        text = open(os.path.join(project, "ldScripts_main_core_%s.ld.script" % tag)).read()
        # The script names the kernel objects with INPUT(<absolute path>).
        objs = [obj] + re.findall(r"^INPUT\((\S+)\)", text, re.M)
    else:
        text = open(os.path.join(project, "main_core_%s.bcf" % tag)).read()
        objs = [obj] + [os.path.realpath(os.path.join(root, m)) for m in INCLUDE.findall(text)]
    for o in objs:
        if not os.path.exists(o):
            die("missing object %s" % o)
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    out_elf = os.path.join(workdir, "core.elf")
    if peano:
        script = os.path.join(workdir, "main_core_%s.ld.script" % tag)
        open(script, "w").write(rebase_ldscript(text, base))
        cmd = link_command(peano, obj, script, out_elf)
    else:
        bcf = os.path.join(workdir, "main_core_%s.bcf" % tag)
        open(bcf, "w").write(rebase_bcf(text, base))
        cmd = chess_link_command(objs, bcf, out_elf, workdir)
    log = os.path.join(workdir, "link.log")
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    if rc:
        die("link failed for core %s base %#x. Log: %s\n%s" % (tag, base, log, "".join(open(log).readlines()[-15:])))
    return out_elf


MEMREF_BYTES = {"f32": 4, "i32": 4, "bf16": 2, "i16": 2, "i8": 1, "ui8": 1, "f16": 2, "i64": 8}


def memref_bytes(t):
    m = re.fullmatch(r"memref<((?:\d+x)*)(\w+)>", t.strip())
    if not m:
        die("unknown memref type %s" % t)
    n = 1
    for d in [x for x in m.group(1).split("x") if x]:
        n *= int(d)
    return n * MEMREF_BYTES[m.group(2)]


TILE_DEF = re.compile(r"%(\w+) = aie\.tile\((\d+), (\d+)\)"
                      r"(?: \{controller_id = #aie\.packet_info<pkt_type = \d+, pkt_id = (\d+)>\})?")
PACKET_FLOW = re.compile(r"aie\.packet_flow\((\d+)\) \{(.*?)\n\s*\}", re.S)
PACKET_END = re.compile(r"aie\.packet_(source|dest)<%(\w+), (\w+) : (\d+)>")


def routes(name, path):
    """The `route` lines of the packet flows in the MLIR at `path`, checked against the controller_ids."""
    text = open(path).read()
    tiles, cids = {}, {}
    for m in TILE_DEF.finditer(text):
        tiles[m.group(1)] = (int(m.group(2)), int(m.group(3)))
        if m.group(4):
            cids[tiles[m.group(1)]] = int(m.group(4))
    out = []
    for f in PACKET_FLOW.finditer(text):
        fid = int(f.group(1))
        ends = PACKET_END.findall(f.group(2))
        srcs = [e for e in ends if e[0] == "source"]
        if len(srcs) != 1 or len(ends) < 2:
            die("%s: aie.packet_flow(%d) has %d sources and %d dests, not 1 and 1 or more"
                % (name, fid, len(srcs), len(ends) - len(srcs)))
        for _, ssa, _, _ in ends:
            if ssa not in tiles:
                die("%s: aie.packet_flow(%d): %%%s is not an aie.tile" % (name, fid, ssa))
        (_, s_ssa, s_bundle, s_chan), = srcs
        sc, sr = tiles[s_ssa]
        for kind, d_ssa, d_bundle, d_chan in ends:
            if kind != "dest":
                continue
            dc, dr = tiles[d_ssa]
            # The controller_id of the tile is the id of its control route (to TileControl of a
            # mem/core tile, from Control32 of a shim to the uC).
            for (c, r), check in (((dc, dr), d_bundle == "TileControl" and dr > 0),
                                  ((sc, sr), s_bundle == "Control32" and sr == 0 and d_bundle == "Controller32")):
                if check and (c, r) in cids and cids[(c, r)] != fid:
                    die("%s: aie.packet_flow(%d) %s %s -> %s %s, but the tile (column %d, row %d) has controller_id %d. "
                        "The control route of a tile must use its controller_id."
                        % (name, fid, s_ssa, s_bundle, d_ssa, d_bundle, c, r, cids[(c, r)]))
            out.append("route %d %d %d %s %s %d %d %s %s" % (fid, sc, sr, s_bundle, s_chan, dc, dr, d_bundle, d_chan))
    return out


def manifest(name, root, cores):
    path = os.path.join(root, "project", "input_with_addresses.mlir")
    text = open(path).read()
    out = ["design " + name]
    out += routes(name, os.path.join(root, "project", "input_with_symbols.mlir"))
    for c, r in cores:
        out.append("core %d %d" % (c, r))
    tiles = {}
    for m in re.finditer(r"%(\w+) = aie\.tile\((\d+), (\d+)\)", text):
        tiles[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    for m in re.finditer(r"aie\.buffer\(%(\w+)\) \{address = (\d+) : i32,[^}]*sym_name = \"(\w+)\"\} : (memref<[^>]*>)", text):
        c, r = tiles[m.group(1)]
        out.append("buffer %s %d %d %s %d" % (m.group(3), c, r, m.group(2), memref_bytes(m.group(4))))
    for m in re.finditer(r"%(\w+) = aie\.lock\(%(\w+), (\d+)\)(?: \{([^}]*)\})?", text):
        c, r = tiles[m.group(2)]
        attrs = m.group(4) or ""
        sym = re.search(r'sym_name = "(\w+)"', attrs)
        init = re.search(r"init = (-?\d+) : i32", attrs)
        out.append("lock %s %d %d %s %d" % (sym.group(1) if sym else m.group(1), c, r, m.group(3),
                                             int(init.group(1)) if init else 0))
    out.append("trace %d" % (1 if re.search(r"aie\.trace\b|aiex\.npu\.trace|trace_start", text) else 0))
    return "\n".join(out) + "\n"


def make(name, folder, outdir, keep_elfs=False, workroot=None, jobs=1, peano=None):
    root = os.path.realpath(folder)
    project = os.path.join(root, "project")
    if not os.path.isdir(project):
        die("%s: no project/ folder. Run `make` in the design folder." % name)
    # chess leaves a BCF a core, Peano a linker script
    files = os.listdir(project)
    cores = sorted((int(m.group(1)), int(m.group(2))) for f in files if (m := BCF.match(f)))
    if cores:
        peano = None
    else:
        cores = sorted((int(m.group(1)), int(m.group(2))) for f in files if (m := LDSCRIPT.match(f)))
        if not cores:
            die("%s: no project/main_core_*.bcf (chess) or ldScripts_main_core_*.ld.script (Peano)" % name)
        peano = find_peano(peano)
    d = os.path.join(outdir, name)
    os.makedirs(d, exist_ok=True)
    cdo = os.path.join(project, "cdo_main", "main_aie_cdo_init.bin")
    if not os.path.exists(cdo):
        die("missing " + cdo)
    shutil.copy2(cdo, os.path.join(d, "init.cdo"))
    for f in os.listdir(d):  # nothing of an older package stays (the .elf files of the first version)
        if f.startswith("core_"):
            os.remove(os.path.join(d, f))
    if workroot is None:
        workroot = os.path.join(os.path.dirname(os.path.abspath(outdir)), "work")
    work = os.path.join(workroot, name)
    # The links are independent: run `jobs` at a time (each is one xchesscc or clang/lld process).
    def link(job):
        c, r, bank = job
        workdir = os.path.join(work, "%d_%d_b%d" % (c, r, bank))
        elf = os.path.join(workdir, "core.elf")
        if not (keep_elfs and os.path.exists(elf)):
            elf = relink(root, c, r, BASES[bank], workdir, peano)
        return elf
    todo = [(c, r, bank) for c, r in cores for bank in BASES]
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        elfs = dict(zip(todo, pool.map(link, todo)))
    elf_val, elf_mask = {}, {}
    pm_end = 0  # end of the largest bank-0 PM image
    for c, r in cores:
        for bank, base in BASES.items():
            elf = elfs[(c, r, bank)]
            tag = "%s core %d_%d bank %d" % (name, c, r, bank)
            blocks = extract_images(open(elf, "rb").read(), tag)
            check_bank(blocks, base, tag)
            if bank == 0:
                pm_end = max([pm_end] + [o + 4 * len(w) for s, o, w, _ in blocks if s == PM])
            write_img(os.path.join(d, "core_%d_%d_b%d.img" % (c, r, bank)), blocks)
            if bank == 0:
                add_bank0_words(elf_val, elf_mask, c, r, blocks)
    words = check_against_cdo(name, project, elf_val, elf_mask)
    open(os.path.join(d, "manifest.txt"), "w").write(manifest(name, root, cores))
    print("package %s: %d cores, bank 0 equals the elfs CDO of aiecc (%d words); "
          "largest PM image %d B, %d B free in the bank" %
          (name, len(cores), words, pm_end, BANK_BYTES - BANK_TAIL_FREE - pm_end))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--work", help="folder of the links (default: work/ next to the -o folder)")
    ap.add_argument("--peano", help="Peano install folder for Peano designs "
                    "(default: $PEANO, else $AIETOOLS_ROOT/lnx64.o/tools/peano)")
    ap.add_argument("--keep-elfs", action="store_true", help="do not link again a core ELF that exists in work/")
    ap.add_argument("-j", "--jobs", type=int, default=2, help="links to run at the same time (default 2)")
    ap.add_argument("designs", nargs="+", metavar="NAME=FOLDER")
    a = ap.parse_args()
    names = []
    for spec in a.designs:
        if "=" not in spec:
            die("bad design '%s': use NAME=FOLDER" % spec)
        name, folder = spec.split("=", 1)
        # The name is a folder name and an ELF instance name ([A-Za-z0-9_.-]+, cert/elf.hpp).
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) or name == "main":
            die("bad design name '%s': use letters, digits and '_', not 'main'" % name)
        if name in names:
            die("duplicate design name " + name)
        names.append(name)
        make(name, folder, a.out, a.keep_elfs, a.work, a.jobs, a.peano)


if __name__ == "__main__":
    main()
