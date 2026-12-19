# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Fail the build if either op's deepest call chain can overrun the stack that op was designed with.

The two ops never run at the same time, so each has its own stack limit (see ../README.md): the matmul
path must stay inside the base design's stack (the matmul's own), the attention path inside the
attention's own stack (its buffers start there; the bytes in between belong to the matmul's x_0, which
is not in use while the attention runs). The call graph is followed as in
../../../Hy_MT2_1.8B/prefill_overlay/tools/check_stack.py (`jl #addr` edges, `.L*` labels belong to the
enclosing function).

    python3 check_stack.py <llvm-objdump> LAYOUT_JSON core_*.elf
"""
import json
import os
import re
import subprocess
import sys

HEAD = re.compile(r"^([0-9a-f]+) <(.+)>:")
FRAME = re.compile(r"padd[a-z]*\s*\[sp\], #(-?0x[0-9a-f]+|-?\d+)")
CALL = re.compile(r"\bjl\s+(#0x[0-9a-f]+|r\d+|p\d+)")
MM_KERNELS = {"dequant_mm_e", "dequant_mm_o"}
ATTN_KERNELS = {"attn"}


def parse(objdump, elf):
    text = subprocess.run([objdump, "-d", "--no-show-raw-insn", elf],
                          capture_output=True, text=True, check=True).stdout
    starts, frames, calls = {}, {}, {}
    fn = None
    for line in text.splitlines():
        m = HEAD.match(line)
        if m and not m.group(2).startswith(".L"):
            fn = m.group(2)
            starts[int(m.group(1), 16)] = fn
            frames[fn], calls[fn] = 0, []
            continue
        if m or fn is None:
            continue
        m = FRAME.search(line)
        if m and int(m.group(1), 0) > 0:
            frames[fn] += int(m.group(1), 0)
        for target in CALL.findall(line):
            if not target.startswith("#"):
                raise RuntimeError(f"{elf}: indirect call in {fn}, the call graph is not known")
            calls[fn].append(int(target[1:], 16))
    return starts, frames, calls


def deepest(fn, starts, frames, calls, skip, seen=()):
    if fn in seen:
        raise RuntimeError(f"recursion through {fn}")
    below = [deepest(starts[a], starts, frames, calls, skip, seen + (fn,))
             for a in calls[fn] if a in starts and starts[a] not in skip]
    return frames[fn] + max(below, default=0)


def main():
    objdump = sys.argv[1]
    layout = json.load(open(sys.argv[2]))
    limits = dict(mm=layout["mm_stack"], attn=layout["attn_stack"])
    worst = dict(mm=0, attn=0)
    # A glob that matched nothing must fail, not print "stack OK".
    elfs = [e for e in sys.argv[3:] if os.path.isfile(e) and not os.path.basename(e).startswith("probeElfs")]
    if not elfs:
        print("error: check_stack.py: no core ELF given (did the glob match nothing?)")
        sys.exit(1)
    for elf in elfs:
        starts, frames, calls = parse(objdump, elf)
        found = set(frames)
        assert found & MM_KERNELS and found & ATTN_KERNELS, f"{elf}: both kernels must be linked"
        for op, skip in (("mm", ATTN_KERNELS), ("attn", MM_KERNELS)):
            need = max(deepest(f, starts, frames, calls, skip) for f in frames if f not in skip)
            worst[op] = max(worst[op], need)
            if need > limits[op]:
                print(f"error: {elf}: the {op} path needs {need} B of stack, only {limits[op]} B")
                sys.exit(1)
    print(f"stack OK: matmul path {worst['mm']} B of {limits['mm']} B, "
          f"attention path {worst['attn']} B of {limits['attn']} B")


if __name__ == "__main__":
    main()
