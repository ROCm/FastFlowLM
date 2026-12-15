# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""common/asmgen.py - shared framework to write hand-scheduled AIE4 (Peano) asm loops.

Import from std_ops/common/asmgen.py (do not copy per op). Skill:
.github/skills/aie4-peano-hand-asm/SKILL.md. Worked example (same code,
inlined): aie4-prototypes/Gate_Delta_Net_decode_single_tile/asm/gen_gdn_asm.py

IDEA
  You write a Python function that places every op of every iteration on an
  absolute cycle (a modulo schedule written out in full) and declares, for
  every register read, which write it must see. asmgen then
    1. checks every read against the exposed-pipeline timing model below
       (no interlocks for these: a read sees whatever has landed),
    2. finds the repeating block of L cycles and folds it into a
       zero-overhead loop (ZOL); cycles before = prologue, after = epilogue,
    3. emits a C-ABI function (ret lr + 5 delay slots, .stack_sizes entry),
    4. assembles with peano and pads the function start with nop bundles so
       the loop start and the loop-end bundle are 32-byte aligned.

LATENCY MODEL (measured from peano schedules, verified on HW, AIE4)
  vector register write lands at issue + VW (5): vlda, vldb, vmul.f, vmac.f,
    vmovb ss (stream read).
  vector register read at issue + RD[kind]: put (vmov ms) / vst +0,
    multiplicand ("src") +1, accumulator input ("acc") +2.
  scalar lda result usable at issue + SW (4).
  A read sees the newest write that has landed. A newer write that has not
  landed yet does not change what the read sees (so a register can be
  re-loaded while the old value is still being read).

USE
  from asmgen import Kernel, build
  def gen_foo():
      k = Kernel("foo")
      k.op(t, "a", "vlda\\ty0, [p0], #128"); tag = k.vwrite(t, "y0")
      k.op(t + 5, "v", "vmul.f\\ty1, y0, r0, r8"); k.vread(t + 5, "y0", "src", tag, "mul")
      ...
      k.check()
      return k, L          # L = loop period in cycles
  build([gen_foo], "foo.s", generator="gen_foo_asm.py")

SLOTS (keys of Kernel.op): "a" load A / lda / mova, "b" load B / vldb /
  vmovb ss, "s" store / vst / vmov ms / st, "xm" move (mov, movx, movxm),
  "v" vector (vmul.f, vmac.f, ...), "c" control (ret, j). Inside the ZOL
  body only a, b, s, v may be used (the body uses the 32-byte bundle form
  `nop ; A ; B ; S ; nopxm ; V ; nopv2`, which the assembler accepts for
  any mix of those slots). Outside the loop any legal mix may be written;
  the assembler picks the encoding (it errors if the mix is illegal).
"""
import os
import subprocess

PEANO = os.environ.get(
    "PEANO_BIN",
    os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))

VW = 5                                    # vector write lands at issue + VW
RD = {"put": 0, "vst": 0, "src": 1, "acc": 2, "mput": -1}   # mput: M-slot op reads a V-slot result
SW = 4                                    # scalar lda usable at issue + SW

# Nop bundles by size in bytes (measured with the assembler).
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"],
        10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"],
        18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]

# A loop bundle in the 32-byte format: slot -> nop name.
FULL_SLOTS = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"),
              ("xm", "nopxm"), ("v", "nopv"), ("v2", "nopv2")]


class Kernel:
    """One asm function. Cycles are absolute ints (negative = setup)."""

    def __init__(self, name, lc_reg="r25"):
        self.name = name
        self.lc_reg = lc_reg   # scratch reg for the ZOL trip count
        self.ops = {}          # cycle -> {slot: text}
        self.vw, self.vr, self.sw, self.sr = [], [], [], []
        self.ntag = 0
        self.restore = []      # texts for the last ret delay slot(s)
        self.end_extra = ()    # cycles that must be before the ret

    # -- placing ops ------------------------------------------------------
    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"{self.name}: slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text

    def vwrite(self, t, reg, lat=VW):
        """Vector write issued at t. Returns a tag for the reads."""
        self.ntag += 1
        self.vw.append((reg, t + lat, t, self.ntag))
        return self.ntag

    def vread(self, t, reg, kind, tag, what):
        """Vector read issued at t of kind RD[kind]; must see write `tag`."""
        self.vr.append((reg, t + RD[kind], t, tag, what))

    def swrite(self, t, reg, lat=SW):
        self.ntag += 1
        self.sw.append((reg, t + lat, t, self.ntag))
        return self.ntag

    def sread(self, t, reg, tag, what):
        self.sr.append((reg, t, t, tag, what))

    def arg(self, reg):
        """A register that holds a function argument at entry."""
        return self.swrite(-10**6, reg, 0)

    # -- timing check -----------------------------------------------------
    def check(self):
        for writes, reads, kind in ((self.vw, self.vr, "vector"),
                                    (self.sw, self.sr, "scalar")):
            for reg, rt, it, tag, what in reads:
                seen = [w for w in writes if w[0] == reg and w[1] <= rt]
                assert seen, f"{self.name}: {what} at {it} reads {reg} before any write"
                last = max(w[1] for w in seen)
                top = [w for w in seen if w[1] == last]
                assert len(top) == 1, f"{self.name}: two writes of {reg} land at {last}"
                assert top[0][3] == tag, (
                    f"{self.name}: {kind} {what} at cycle {it} reads {reg} at "
                    f"{rt}: sees write issued at {top[0][2]}, wants tag {tag}")

    # -- text -------------------------------------------------------------
    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if not full:
            return " ;\t".join(b.values()) if b else "nop"
        assert set(b) <= {"a", "b", "s", "v"}, f"{self.name}: loop bundle {t}: {b}"
        return " ;\t".join(b.get(s, n) for s, n in FULL_SLOTS)


def save_cfg(k, cfg, reg="r8", keep="r26", t=-8):
    """vmul.f / vmac.f (fp32) want their config word in r8..r15, which are
    callee-saved: keep the old value in `keep` and put it back at ret.
    Returns the write tag of the config register."""
    k.op(t, "xm", f"mov\t{keep}, {reg}")
    k.op(t + 2, "a", f"mova\t{reg}, #{cfg}")
    k.restore.append(f"mov\t{reg}, {keep}")
    return k.swrite(t + 2, reg, 1)


def find_loop(k, t0, t1, L):
    """Largest run (>= 2) of equal L-cycle blocks inside [t0, t1)."""
    best = None
    for s in range(t0, t1 - 2 * L + 1):
        blk = [k.bundle(t) for t in range(s, s + L)]
        n = 1
        while s + (n + 1) * L <= t1 and \
                [k.bundle(t) for t in range(s + n * L, s + (n + 1) * L)] == blk:
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    assert best, f"{k.name}: no repeating block of {L} cycles"
    return best


def emit(k, L, fill):
    """Text of function k with a ZOL of period L. fill: nop bytes at the
    start (alignment). Returns (lines, loop start cycle, trips)."""
    ts = sorted(k.ops)
    s, n = find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    # ZOL setup: ls/le >= 3 bundles before the loop; lc = trips.
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    k.op(-3, "xm", f"movx\t{k.lc_reg}, #{n + 1}")
    k.op(s - 1, "xm", f"add.nc\tlc, {k.lc_reg}, #-1")
    ts = sorted(k.ops)
    tmin, tend = ts[0], ts[-1]
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}",
           "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(tmin, s):
        out.append("\t" + k.bundle(t))
    out.append(f"{nm}_loop:")
    for t in range(s, s + L):
        if t == s + L - 1:
            out.append(f"{nm}_lend:")
        out.append("\t" + k.bundle(t, full=True))
    # Epilogue. ret has 5 delay slots; restores go in the last ones.
    e0 = s + n * L
    tret = max(tend - 5, e0, *k.end_extra)
    for i, r in enumerate(k.restore):
        k.op(tret + 5 - i, "xm", r)
    k.op(tret, "c", "ret\tlr")
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf",
                    "-c", src, "-o", obj], check=True)
    syms = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True,
                          capture_output=True, text=True).stdout
    return {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines()
            if len(l.split()) == 3}


def build(gens, out_s, generator, probe="/tmp/asmgen_probe.o"):
    """gens: functions returning (Kernel, L). Writes out_s with all of them,
    each loop 32-byte aligned. Re-runs the generators per try (emit adds
    ops to the Kernel)."""
    fills = [0] * len(gens)
    for _ in range(3):
        text, info = ["\t.text"], []
        for i, g in enumerate(gens):
            k, L = g()
            lines, s, n = emit(k, L, fills[i])
            text += lines
            info.append((k.name, s, n, L))
        txt = "\n".join(text) + "\n"
        syms = assemble(txt, probe)
        ok = True
        for i, (nm, s, n, L) in enumerate(info):
            off = syms[f"{nm}_loop"] - syms[nm]
            lend = syms[f"{nm}_lend"] - syms[nm]
            if off % 32 or lend % 32:
                fills[i] = (fills[i] + 32 - off % 32) % 32
                ok = False
        if ok:
            break
    assert ok, "loop alignment failed (is every loop bundle 32 bytes?)"
    with open(out_s, "w") as f:
        f.write(f"// Generated by {generator}. Do not edit.\n" + txt)
    for nm, s, n, L in info:
        print(f"{nm}: loop at cycle {s}, {n} trips x {L} cycles")
