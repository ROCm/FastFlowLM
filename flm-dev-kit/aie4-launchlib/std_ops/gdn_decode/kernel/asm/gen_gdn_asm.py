#!/usr/bin/env python3
##===- gen_gdn_asm.py - hand asm of the phase-B loops of gdn_decode ----===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
##===----------------------------------------------------------------------===##
"""Write ../gdn_asm.hpp: two asm functions (C ABI) as file-scope asm.

  void gdn_b_put(const float *S, const float *KF, const float *U, float a);
      Phase B of the last slab, 2 cycles per column:
      for j < DK: S'[:, j] = a S[:, j] + k[j] u, onto the output stream.
  void gdn_ab_put(const float *SB, const float *SA, const float *KF,
                  const float *QF, const float *U, float *WZ, float a);
      Phase B of slab s and phase A of slab s + 1, 4 cycles per column:
      B as above; WZ[0:LANES] = sum_j SA[:, j] k[j], WZ[LANES:] = sum_j SA[:, j] q[j].

U, WZ: 128-byte aligned. S, SA, SB: [k DK][v LANES] fp32. The order of the
fp32 ops is the order of the C loops they replace (bit-exact to them).
Peano does not pipeline a loop with put_ms (13 and 14 cycles per column),
see ../../NOTES.md. Copied from aie4-prototypes/Gate_Delta_Net_decode_single_tile
/asm/gen_gdn_asm.py (HW-verified there), without TLAST and without the _st/_ss
variants. Rerun after a change: python3 gen_gdn_asm.py [--dk N].

LATENCY MODEL (from Peano schedules, cycles after the issue):
  vector register write lands at +5 (vldb, vlda, vmul.f, vmac.f).
  vector register read: put (vmov ms) / vst +0, multiplicand +1, accumulator +2.
  Scalar lda result: usable 4 cycles after the issue.
"""
import argparse
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PEANO = os.path.join(os.environ.get("AIETOOLS_ROOT", "/opt/aietools"),
                     "lnx64.o/tools/peano/bin")

VW = 5                                    # vector write lands at issue + VW
RD = {"put": 0, "vst": 0, "src": 1, "acc": 2}
SW = 4                                    # scalar lda usable at issue + SW
LANES = 32                                # fp32 in a 1024-bit register (fixed by the asm)
CFG = 794                                 # fp32 vmul.f/vmac.f config word (from Peano)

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
        self.name, self.lc_reg = name, lc_reg
        self.ops = {}          # cycle -> {slot: text}
        self.vw, self.vr, self.sw, self.sr = [], [], [], []
        self.ntag = 0
        self.restore = []      # texts for the last ret delay slot(s)
        self.end_extra = ()    # cycles that must be before the ret

    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"{self.name}: slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text

    def vwrite(self, t, reg, lat=VW):
        self.ntag += 1
        self.vw.append((reg, t + lat, t, self.ntag))
        return self.ntag

    def vread(self, t, reg, kind, tag, what):
        self.vr.append((reg, t + RD[kind], t, tag, what))

    def swrite(self, t, reg, lat=SW):
        self.ntag += 1
        self.sw.append((reg, t + lat, t, self.ntag))
        return self.ntag

    def sread(self, t, reg, tag, what):
        self.sr.append((reg, t, t, tag, what))

    def arg(self, reg):
        return self.swrite(-10**6, reg, 0)

    def check(self):
        """Each read must see the newest landed write, and that write must be its tag."""
        for writes, reads, kind in ((self.vw, self.vr, "vector"), (self.sw, self.sr, "scalar")):
            for reg, rt, it, tag, what in reads:
                seen = [w for w in writes if w[0] == reg and w[1] <= rt]
                assert seen, f"{self.name}: {what} at {it} reads {reg} before any write"
                last = max(w[1] for w in seen)
                top = [w for w in seen if w[1] == last]
                assert len(top) == 1, f"{self.name}: two writes of {reg} land at {last}"
                assert top[0][3] == tag, (f"{self.name}: {kind} {what} at cycle {it} reads {reg} at "
                                          f"{rt}: sees write issued at {top[0][2]}, wants tag {tag}")

    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if not full:
            return " ;\t".join(b.values()) if b else "nop"
        assert set(b) <= {"a", "b", "s", "v"}, f"{self.name}: loop bundle {t}: {b}"
        return " ;\t".join(b.get(s, n) for s, n in FULL_SLOTS)


def save_cfg(k, reg="r8", keep="r26", t=-8):
    """The fp32 config word goes in r8 (callee-saved): keep the old value, put it back at ret."""
    k.op(t, "xm", f"mov\t{keep}, {reg}")
    k.op(t + 2, "a", f"mova\t{reg}, #{CFG}")
    k.restore.append(f"mov\t{reg}, {keep}")
    return k.swrite(t + 2, reg, 1)


def find_loop(k, t0, t1, L):
    """Largest run (>= 2) of equal L-cycle blocks inside [t0, t1)."""
    best = None
    for s in range(t0, t1 - 2 * L + 1):
        blk = [k.bundle(t) for t in range(s, s + L)]
        n = 1
        while s + (n + 1) * L <= t1 and [k.bundle(t) for t in range(s + n * L, s + (n + 1) * L)] == blk:
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    assert best, f"{k.name}: no repeating block of {L} cycles"
    return best


def emit(k, L, fill):
    """Text of k with a zero-overhead loop of period L; `fill` nop bytes align the loop."""
    ts = sorted(k.ops)
    s, n = find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    k.op(-3, "xm", f"movx\t{k.lc_reg}, #{n + 1}")
    k.op(s - 1, "xm", f"add.nc\tlc, {k.lc_reg}, #-1")
    ts = sorted(k.ops)
    tmin, tend = ts[0], ts[-1]
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}",
           "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\t" + k.bundle(t) for t in range(tmin, s)]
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
    out += ["\t" + k.bundle(t) for t in range(e0, tret + 6)]
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n


def col_out(k, t, Y, y, tv, c):
    """Column Y of S' onto the stream: 2 words."""
    k.op(t, "s", f"vmov\tms, x{2 * y}")
    k.op(t + 1, "s", f"vmov\tms, x{2 * y + 1}")
    k.vread(t, Y, "put", tv, f"put lo c{c}")
    k.vread(t + 1, Y, "put", tv, f"put hi c{c}")


def gen_b(dk):
    """gdn_b_put(S p0, KF p1, U p2, a r0): 7 rotating column registers."""
    k = Kernel("gdn_b_put")
    NB, U, A, CF, S, KF = 7, "y7", "r0", "r8", "p0", "p1"
    tu = k.vwrite(-7, U)
    k.op(-7, "a", f"vlda\t{U}, [p2, #0]")
    tc = save_cfg(k)
    ta = k.arg(A)
    for c in range(dk):
        t, y, rk = 2 * c, c % NB, f"r{1 + c % NB}"
        Y = f"y{y}"
        k.op(t, "b", f"vldb\t{Y}, [{S}], #128")
        tl = k.vwrite(t, Y)
        k.op(t, "a", f"lda\t{rk}, [{KF}], #4")
        tk = k.swrite(t, rk)
        k.op(t + 4, "v", f"vmul.f\t{Y}, {Y}, {A}, {CF}")
        k.vread(t + 4, Y, "src", tl, f"vmul c{c}")
        k.sread(t + 4, A, ta, "a"), k.sread(t + 4, CF, tc, "cfg")
        tm = k.vwrite(t + 4, Y)
        k.op(t + 7, "v", f"vmac.f\t{Y}, {Y}, {U}, {rk}, {CF}")
        k.vread(t + 7, Y, "acc", tm, f"vmac c{c}")
        k.vread(t + 7, U, "src", tu, f"vmac u c{c}")
        k.sread(t + 7, rk, tk, f"k c{c}"), k.sread(t + 7, CF, tc, "cfg")
        tv = k.vwrite(t + 7, Y)
        col_out(k, t + 12, Y, y, tv, c)
    k.check()
    return k, 2 * NB


def gen_ab(dk):
    """gdn_ab_put(SB p0, SA p1, KF p2, QF p3, U p4, WZ p5, a r0): 4 fp32 ops per column."""
    k = Kernel("gdn_ab_put")
    NB = 4
    YA, U, W, Z, A, CF = "y4", "y5", "y6", "y7", "r0", "r8"
    SB, SA, KF, QF = "p0", "p1", "p2", "p3"
    tu = k.vwrite(-7, U)
    k.op(-7, "a", f"vlda\t{U}, [p4, #0]")
    tc = save_cfg(k)
    ta = k.arg(A)
    tw = tz = None
    for c in range(dk):
        t, y = 4 * c, c % NB
        Y, rk, rq = f"y{y}", f"r{1 + c % 2}", f"r{3 + c % 2}"
        k.op(t, "b", f"vldb\t{Y}, [{SB}], #128")
        tl = k.vwrite(t, Y)
        k.op(t, "a", f"lda\t{rk}, [{KF}], #4")
        tk = k.swrite(t, rk)
        k.op(t + 1, "a", f"vlda\t{YA}, [{SA}], #128")
        tla = k.vwrite(t + 1, YA)
        k.op(t + 2, "a", f"lda\t{rq}, [{QF}], #4")
        tq = k.swrite(t + 2, rq)
        # phase B column
        k.op(t + 4, "v", f"vmul.f\t{Y}, {Y}, {A}, {CF}")
        k.vread(t + 4, Y, "src", tl, f"vmul c{c}")
        k.sread(t + 4, A, ta, "a"), k.sread(t + 4, CF, tc, "cfg")
        tm = k.vwrite(t + 4, Y)
        k.op(t + 7, "v", f"vmac.f\t{Y}, {Y}, {U}, {rk}, {CF}")
        k.vread(t + 7, Y, "acc", tm, f"vmac c{c}")
        k.vread(t + 7, U, "src", tu, f"vmac u c{c}")
        k.sread(t + 7, rk, tk, f"k c{c}")
        tv = k.vwrite(t + 7, Y)
        col_out(k, t + 12, Y, y, tv, c)
        # phase A column: w += col k[j], z += col q[j]
        for dt, ACC, rs, ts_, old in ((5, W, rk, tk, tw), (6, Z, rq, tq, tz)):
            if c == 0:
                k.op(t + dt, "v", f"vmul.f\t{ACC}, {YA}, {rs}, {CF}")
            else:
                k.op(t + dt, "v", f"vmac.f\t{ACC}, {ACC}, {YA}, {rs}, {CF}")
                k.vread(t + dt, ACC, "acc", old, f"acc {ACC} c{c}")
            k.vread(t + dt, YA, "src", tla, f"A col c{c}")
            k.sread(t + dt, rs, ts_, f"scalar c{c}")
            new = k.vwrite(t + dt, ACC)
            tw, tz = (new, tz) if ACC == W else (tw, new)
    tlast = 4 * (dk - 1)
    t1, t2 = tlast + 5 + VW, tlast + 6 + VW
    k.op(t1, "s", f"vst\t{W}, [p5, #0]")
    k.vread(t1, W, "vst", tw, "vst w")
    k.op(t2, "s", f"vst\t{Z}, [p5, #128]")
    k.vread(t2, Z, "vst", tz, "vst z")
    k.end_extra = (t2,)
    k.check()
    return k, 4 * NB


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj], check=True)
    syms = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True, capture_output=True, text=True).stdout
    return {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dk", type=int, default=128, help="DK of the config (columns of a slab)")
    ap.add_argument("-o", default=os.path.join(HERE, "..", "gdn_asm.hpp"))
    args = ap.parse_args()
    gens = (lambda: gen_b(args.dk), lambda: gen_ab(args.dk))
    fills = [0] * len(gens)
    for _ in range(3):  # pad until each loop start and end is 32-byte aligned
        text, info = ["\t.text"], []
        for i, g in enumerate(gens):
            k, L = g()
            lines, s, n = emit(k, L, fills[i])
            text += lines
            info.append((k.name, s, n, L))
        txt = "\n".join(text + ["\t.text"]) + "\n"
        syms = assemble(txt, "/tmp/gdn_asm_probe.o")
        ok = True
        for i, (nm, s, n, L) in enumerate(info):
            off, lend = syms[f"{nm}_loop"] - syms[nm], syms[f"{nm}_lend"] - syms[nm]
            if off % 32 or lend % 32:
                fills[i] = (fills[i] + 32 - off % 32) % 32
                ok = False
        if ok:
            break
    assert ok, "loop alignment failed (is every loop bundle 32 bytes?)"
    hdr = f"""// gdn_asm.hpp -- GENERATED by kernel/asm/gen_gdn_asm.py --dk {args.dk}. DO NOT EDIT.
// The phase-B loops of gdn_stream.hpp as hand asm (file-scope asm, C ABI).
#pragma once

namespace gdn_decode {{
/// DK and LANES of the asm: rerun the generator when the config changes them.
inline constexpr int ASM_DK = {args.dk}, ASM_LANES = {LANES};
}} // namespace gdn_decode

extern "C" void gdn_b_put(const float *S, const float *KF, const float *U, float a);
extern "C" void gdn_ab_put(const float *SB, const float *SA, const float *KF, const float *QF,
                           const float *U, float *WZ, float a);

asm(R"ASM(
{txt})ASM");
"""
    with open(args.o, "w") as f:
        f.write(hdr)
    for nm, s, n, L in info:
        print(f"{nm}: loop at cycle {s}, {n} trips x {L} cycles")


if __name__ == "__main__":
    main()
