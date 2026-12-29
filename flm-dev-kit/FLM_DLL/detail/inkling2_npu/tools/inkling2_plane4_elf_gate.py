#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Local-memory / program-memory gate of the Inkling2 plane4 layer builds (CPU only).

For every <unit>/build/**/from_iron/*.mlir.prj/*.elf of the unit directories given:
  .text <= 16384 B, and  stack + IRON buffers + .data + .bss <= 65536 B,
where the sum is over the core's local 64 KB data memory only: the window that
starts at _sp_start_value_DM_stack in the ELF's sibling <core>.ld.script. IRON
buffers placed below that window live in shared memory (another tile's DM) and
do not count against this core; .data/.bss count by their ELF section address.
The stack and the IRON buffers come from the ld script, .text/.data/.bss from
the ELF section headers. A unit with no built ELF is skipped with a note, and so
is an ELF with no sibling linker script (the formula cannot be computed).

Usage: inkling2_plane4_elf_gate.py <unit dir> [<unit dir> ...]   (exit 1 on a problem)
"""
import glob
import os
import re
import struct
import sys

TEXT_MAX = 16384
LOCAL_MAX = 65536
ELF_MAGIC = b"\x7fELF"
MAX_PRINTED = 20


def sections(path):
    """{name: (address, size)} of an ELF's sections (little endian, 32 or 64 bit)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != ELF_MAGIC:
        raise ValueError("not an ELF")
    if data[5] != 1:
        raise ValueError("not little endian")
    if data[4] == 1:  # ELF32
        shoff = struct.unpack_from("<I", data, 0x20)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x2E)
        hfmt, sfmt, size_at = "<IIIIII", "<I", 20
    elif data[4] == 2:  # ELF64
        shoff = struct.unpack_from("<Q", data, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
        hfmt, sfmt, size_at = "<IIQQQQ", "<Q", 32
    else:
        raise ValueError("unknown ELF class")
    secs = []
    for i in range(shnum):
        at = shoff + i * shentsize
        name, _t, _f, addr, _o = struct.unpack_from(hfmt, data, at)[:5]
        size = struct.unpack_from(sfmt, data, at + size_at)[0]
        secs.append((name, addr, size))
    out = {}
    if shstrndx < len(secs):
        afmt = "<I" if data[4] == 1 else "<Q"
        strtab_off = struct.unpack_from(afmt, data, shoff + shstrndx * shentsize + (16 if data[4] == 1 else 24))[0]
        strtab_size = secs[shstrndx][2]
        strtab = data[strtab_off:strtab_off + strtab_size]
        for name, addr, size in secs:
            end = strtab.find(b"\0", name)
            out[strtab[name:end].decode("latin-1") if end >= 0 else ""] = (addr, size)
    return out


STACK_SYM_RE = re.compile(r"^\s*_sp_start_value_DM_stack\s*=\s*\.\s*;")
STACK_RE = re.compile(r"\.\s*\+=\s*(0x[0-9A-Fa-f]+)\s*;\s*/\*\s*stack\s*\*/")
ADD_RE = re.compile(r"^\s*\.\s*\+=\s*(0x[0-9A-Fa-f]+)\s*;")
SET_RE = re.compile(r"^\s*\.\s*=\s*(0x[0-9A-Fa-f]+)\s*;")
SYM_RE = re.compile(r"^\s*(\w+)\s*=\s*\.\s*;\s*$")


def ld_usage(path):
    """(stack, local IRON buffers, shared IRON buffers, window start) of a linker script."""
    addr, sym, sym_addr = 0, None, 0
    stack = local = shared = 0
    win = None
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            m = SET_RE.match(line)
            if m:
                addr = int(m.group(1), 16)
                continue
            if STACK_SYM_RE.match(line):
                win = addr
                continue
            m = SYM_RE.match(line)
            if m:
                sym, sym_addr = m.group(1), addr
                continue
            m = ADD_RE.match(line)
            if not m:
                continue
            size = int(m.group(1), 16)
            if STACK_RE.search(line):
                stack += size
            elif sym is not None:
                start, end = sym_addr, sym_addr + size
                w0 = win if win is not None else 0
                w1 = w0 + LOCAL_MAX
                if start >= w0 and end <= w1:
                    local += size
                elif end <= w0:
                    shared += size
                else:
                    # straddles the window edge: count only the part inside
                    local += max(0, min(end, w1) - max(start, w0))
                    shared += size - max(0, min(end, w1) - max(start, w0))
            addr += size
            sym = None
    return stack, local, shared, win


def in_window(addr, size, win):
    w0 = win if win is not None else 0
    return max(0, min(addr + size, w0 + LOCAL_MAX) - max(addr, w0))


def check_elf(path, problems):
    sects = sections(path)
    text = sects.get(".text", (0, 0))[1]
    script = path[:-len(".elf")] + ".ld.script"
    if not os.path.isfile(script):
        return text, None
    stack, bufs, shared, win = ld_usage(script)
    data = in_window(*sects.get(".data", (0, 0)), win) + in_window(*sects.get(".bss", (0, 0)), win)
    local = stack + bufs + data
    if text > TEXT_MAX:
        problems.append(f"{path}: .text {text} B > {TEXT_MAX} B")
    if local > LOCAL_MAX:
        problems.append(f"{path}: stack {stack} + local IRON buffers {bufs} + .data/.bss {data} = {local} B > "
                        f"{LOCAL_MAX} B (shared-memory buffers {shared} B not counted)")
    return text, local


def main(argv):
    if len(argv) < 2:
        print("usage: inkling2_plane4_elf_gate.py <unit dir> [<unit dir> ...]", file=sys.stderr)
        return 2
    problems, checked, skipped_units, skipped_elfs = [], 0, 0, 0
    max_text = max_local = 0
    for unit in argv[1:]:
        elfs = sorted(glob.glob(os.path.join(unit, "build", "**", "from_iron", "*.mlir.prj", "*.elf"), recursive=True))
        if not elfs:
            print(f"  SKIP ELF gate {unit}: no build/**/from_iron/*.mlir.prj/*.elf (unit not built)")
            skipped_units += 1
            continue
        for e in elfs:
            try:
                text, local = check_elf(e, problems)
            except (ValueError, struct.error, OSError) as exc:
                problems.append(f"{e}: {exc}")
                continue
            checked += 1
            max_text = max(max_text, text)
            if local is None:
                skipped_elfs += 1
            else:
                max_local = max(max_local, local)
    print(f"  ELF gate: {checked} ELF(s), {skipped_units} unit(s) skipped, {skipped_elfs} ELF(s) without ld.script; "
          f"max .text {max_text} B (<= {TEXT_MAX}), max local {max_local} B (<= {LOCAL_MAX})")
    for p in problems[:MAX_PRINTED]:
        print("  FAIL " + p)
    if len(problems) > MAX_PRINTED:
        print(f"  FAIL ... {len(problems) - MAX_PRINTED} more")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
