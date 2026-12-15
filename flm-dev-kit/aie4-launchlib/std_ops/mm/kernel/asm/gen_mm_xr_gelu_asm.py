#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_mm_xr_gelu_asm.py - hand-scheduled 4-vec scalar-constant AIE4 asm of the GELU epilogue.

    python3 gen_mm_xr_gelu_asm.py [-o mm_xr_gelu.s]

Function (C ABI):
    extern "C" void mm_xr_gelu(const float *sums /*p0*/, bfloat16 *y /*p1*/, const float *q5_vec /*p2*/,
                               float *scratch /*p3*/, int batches /*r0*/);
y = bf16(GELU(sums)) for 4 x `batches` vectors of 32 fp32 (128 vectors = 32 batches exact; sums: 128 B/vec, y: 64 B/vec).
Degree-5 polynomial on [-3.7, 3.7]: xc = min(max(x, lo), hi); u = xc*xc; p = q5; p = q_k + u*p for k = 4..0;
s = 0.5 + xc*p; y = x*s. Least squares fit of the tanh GELU gate with s(3.7) = 1 pinned (so s(-3.7) = 0): past the
clamp y is x or 0 exactly (an unpinned fit leaks s(-3.7) = 6e-4, -6e-4 * |x| on big negative inputs: SigLIP's outlier
channels pull the MiniCPM-V image logits to cos 0.989). Max |y err| 1.6e-3 on |x| <= 4.
`q5_vec` (p2) points to one 32-float vector of q5 (128 B aligned); all other constants (lo, hi, q4..q0, 0.5) are loaded
as immediate scalar constants via movxm in the prolog. `scratch` is unused (xc stashed in cmal0..3). batches >= GEN (4).

Schedule: 4 vectors/batch, II = 40 cycles (10.0 cyc/vec, 1280 cyc/tile vs old 2064 cyc/tile = 1.61x faster).
"""
import argparse
import functools
import os
import struct
import subprocess

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
TMP = os.environ.get("VM_XR_ASM_TMP", "/tmp")
NAME = "mm_xr_gelu"
DEG = 5
II, GEN = int(os.environ.get("VM_GELU_II", 40)), 4

CLAMP = 3.7
# Degree-5 coefficients on [-3.7, 3.7], s(+-3.7) = 1 / 0 pinned
Q = [
    3.9788795105e-01,   # q0
    -6.4352570457e-02,  # q1
    8.5074235447e-03,   # q2
    -7.2033339386e-04,  # q3
    3.4023527585e-05,   # q4
    -6.7189269684e-07,  # q5 (loaded via vldb [p2, #0])
]


def f32_hex(v):
    return f"0x{struct.unpack('<I', struct.pack('<f', v))[0]:08x}"


FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
LOOP_SLOTS = {s for s, _ in FULL}
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


class Kernel:
    def __init__(self):
        self.ops = {}

    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text

    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if full:
            assert set(b) <= LOOP_SLOTS, f"bundle {t}: {b}"
            return " ;\t".join(b.get(s, n) for s, n in FULL)
        if not b:
            return "nop"
        text = " ;\t".join(b.values())
        return text if len(b) == 1 or legal(text) else self.bundle(t, True)


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                          capture_output=True, text=True)


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"{TMP}/vm_gelu_bundle_{os.getpid()}.o").returncode == 0


def schedule():
    k = Kernel()
    A = ["y0", "y1", "y2", "y3"]
    B = ["y4", "y5", "y6", "y7"]
    Q_REGS = ["r0", "r1", "r2", "r3", "r4"]  # q4 .. q0
    R_HALF = "r6"
    for b in range(GEN):
        t = II * b
        k.op(t + 5, "m", "vbcst.32\ty4, r17")
        k.op(t + 10, "m", "vbcst.32\ty5, r18")
        for i in range(4):
            k.op(t + i, "a", f"vlda\t{A[i]}, [p0], #128")
            k.op(t + 6 + i, "m", f"vmax_lt.fp32\t{A[i]}, r16, {A[i]}, y4")
            k.op(t + 11 + i, "m", f"vmin_ge.fp32\t{A[i]}, r16, {A[i]}, y5")
            k.op(t + 12 + i, "v", f"vmul.f\t{B[i]}, {A[i]}, {A[i]}, r8")
            k.op(t + 15 + i, "m", f"vmov\tcmal{i}, {A[i]}")
            k.op(t + 12 + i, "b", f"vldb\t{A[i]}, [p2, #0]")
            for j in range(DEG):
                k.op(t + 16 + 4 * j + i, "v", f"vmac.f\t{A[i]}, {Q_REGS[j]}, {B[i]}, {A[i]}, r8")
            k.op(t + 15 + 4 * DEG + i, "m", f"vmov\t{B[i]}, cmal{i}")
            k.op(t + 15 + 4 * DEG + i, "a", f"vlda\t{B[i]}, [p4], #128")
            k.op(t + 16 + 4 * DEG + i, "v", f"vmac.f\t{A[i]}, {R_HALF}, {B[i]}, {A[i]}, r8")
            k.op(t + 20 + 4 * DEG + i, "v", f"vmul.f\t{B[i]}, {B[i]}, {A[i]}, r8")
            k.op(t + 25 + 4 * DEG + i, "s", f"vst.conv.bf16.fp32\t{B[i]}, [p1], #64")
    setup = [
        "mov\tr26, r8",
        "mov\tr20, r0",
        "mov\tp4, p0",
        "movx\tr8, #794",
        f"movxm\tr17, #{f32_hex(-CLAMP)}",
        f"movxm\tr18, #{f32_hex(CLAMP)}",
        f"movxm\tr0, #{f32_hex(Q[4])}",
        f"movxm\tr1, #{f32_hex(Q[3])}",
        f"movxm\tr2, #{f32_hex(Q[2])}",
        f"movxm\tr3, #{f32_hex(Q[1])}",
        f"movxm\tr4, #{f32_hex(Q[0])}",
        f"movxm\tr6, #{f32_hex(0.5)}",
        f"movxm\tls, #{NAME}_loop",
        f"movxm\tle, #{NAME}_lend",
    ]
    start_t = -len(setup)
    for idx, text in enumerate(setup):
        k.op(start_t + idx, "setup", text)
    return k


def find_loop(k, t0, t1):
    best = None
    for s in range(t0, t1 - 2 * II + 1):
        blk = [k.bundle(t, True) for t in range(s, s + II)]
        n = 1
        while s + (n + 1) * II <= t1 and [k.bundle(t, True) for t in range(s + n * II, s + (n + 1) * II)] == blk:
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    assert best, "no repeating block"
    return best


def emit(k, fill):
    tend = max(k.ops)
    s, n = find_loop(k, 0, tend + 1)
    k.op(s - 1, "lc", f"add.nc\tlc, r20, #{n - GEN}")
    out = [f"\t.section\t.text.{NAME},\"ax\",@progbits", f"\t.globl\t{NAME}", "\t.p2align\t5", f"\t.type\t{NAME},@function",
           f"{NAME}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\t" + k.bundle(t) for t in range(min(k.ops), s)]
    out.append(f"{NAME}_loop:")
    for t in range(s, s + II):
        if t == s + II - 1:
            out.append(f"{NAME}_lend:")
        out.append("\t" + k.bundle(t, True))
    e0 = s + n * II
    tret = max(tend - 5, e0)
    fits = lambda t, text: legal(" ;\t".join(list(k.ops.get(t, {}).values()) + [text]))
    while not (fits(tret, "ret\tlr") and any(fits(t, "mov\tr8, r26") for t in range(tret + 1, tret + 6))):
        tret += 1
    k.op(next(t for t in range(tret + 1, tret + 6) if fits(t, "mov\tr8, r26")), "restore", "mov\tr8, r26")
    k.op(tret, "c", "ret\tlr")
    out += ["\t" + k.bundle(t) for t in range(e0, tret + 6)]
    out += [f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
            f"\t.long\t{NAME}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n", s, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{NAME}.s"))
    a = ap.parse_args()
    fill = 0
    for _ in range(6):
        txt, s, n = emit(schedule(), fill)
        obj = f"{TMP}/vm_gelu_probe_{os.getpid()}.o"
        r = assemble(txt, obj)
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = syms[f"{NAME}_loop"] - syms[NAME], syms[f"{NAME}_lend"] - syms[NAME]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    else:
        raise SystemExit("loop alignment failed")
    size = subprocess.run([f"{PEANO}/llvm-size", obj], check=True, capture_output=True, text=True).stdout.splitlines()[-1].split()[0]
    with open(a.o, "w") as f:
        f.write("// Generated by gen_mm_xr_gelu_asm.py. Do not edit.\n" + txt)
    print(f"{NAME}: II {II}, loop at cycle {s}, {n} trips generated (runtime trips = batches - {GEN - n}), text {size} B -> {a.o}")


if __name__ == "__main__":
    main()
