#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_sub_asm.py: writes sub_asm.s, the leaf gdn_sub_asm(float *xp, const float *g, int n) = `substitute` of
gdn_prefill_mxint8.cc: the same vmsc.f / vmac.f of each lane in the same order (bit-exact).

Rows i < n: u (y0, y1) and o (y2, y3) of row i in registers; trips of 2 j (ZOL body, 8 cycles, V slot full);
the loads of trip k + 1 go in the body of trip k. The tail (9 cycles) ends row i (o += dq u, stores) and loads
row i + 1; it jumps back to the body. Check: asmsim runs the code for n = 1..32 against the C order.
Usage: python3 gen_sub_asm.py [out.s]   (default: sub_asm.s beside this file)
"""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim  # noqa: E402

PEANO = os.environ.get("PEANO_BIN", "/opt/aietools/lnx64.o/tools/peano/bin")
NM = "gdn_sub_asm"
CHUNK, VC, ROW, LANES = 32, 64, 64, 32
RB = 4 * VC                     # bytes of a u / o row (and of a coefficient row, ROW = VC)
OOFF = CHUNK * RB               # o rows after the u rows; cq rows after the ca rows
DQOFF = OOFF + 4 * CHUNK        # cq[CHUNK] = the coefficient of u_i in o_i
assert ROW == VC


def trips(i):
    return max(2, (i + 1) >> 1)  # C: jn = i < 4 ? 4 : (i + 1) & ~1, 2 j a trip


# p0 xp (u_j base), p1 cq walk, p2 u row, p3 ca row, p4 u_j walk, p5 ca walk, p6 o row, p7 cq row
# r0 a, r1 m, r2 ab, r3 mb, r4 dq; r16 rows left, r17 row + 3, r20 trips of row + 2 (lc gets it in the next tail); r24 -1, r6 2; dj0 DQOFF; m0 OOFF
SETUP = [  # cycles -13 .. -1
    {"alu": "add\tr16, r0, #0", "xm": "mov\tr27, p6", "a": "mova\tr6, #2", "s": "movs\tp3, p1"},
    {"xm": "mov\tr28, p7", "a": "mova\tr24, #-1"},
    {"xm": f"movxm\tm0, #{OOFF}", "a": "mova\tr17, #2", "s": "movs\tp5, p1"},
    {"xm": "mov\tr26, r8", "b": "paddb\t[p1], m0", "a": "lda\tr0, [p5], #4"},
    {"a": "mova\tr8, #794", "s": "movs\tp7, p1", "b": "vldb\ty0, [p0, #0]", "alu": "add\tr20, r6, #0"},
    {"xm": "mov\tp6, p0", "a": "lda\tr2, [p5], #4", "b": "vldb\ty1, [p0, #128]"},
    {"xm": "mov\tp4, p0", "a": "lda\tr1, [p1], #4", "b": "paddb\t[p6], m0"},
    {"xm": f"movxm\tdj0, #{DQOFF}", "a": "lda\tr3, [p1], #4", "b": "vldb\ty2, [p6, #0]"},
    {"xm": "mov\tp2, p0", "b": "vldb\ty3, [p6, #128]"},
    {"xm": f"movxm\tls, #{NM}_loop", "b": "vldb\ty4, [p4], #128", "a": "lda\tr4, [p3, dj0]"},
    {"xm": f"movxm\tle, #{NM}_lend", "b": "vldb\ty5, [p4], #128"},
    {"b": "vldb\ty6, [p4], #128"},
    {"b": "vldb\ty7, [p4], #128", "alu": "add.nc\tlc, r6, #0"},
]
BODY = [  # trip of j, j + 1: a0 a1 = u_j (y4 y5), b0 b1 = u_j+1 (y6 y7)
    {"v": "vmsc.f\ty0, y0, y4, r0, r8", "b": "vldb\ty4, [p4], #128", "a": "lda\tr0, [p5], #4"},
    {"v": "vmsc.f\ty1, y1, y5, r0, r8", "b": "vldb\ty5, [p4], #128"},
    {"v": "vmac.f\ty2, y2, y4, r1, r8", "a": "lda\tr1, [p1], #4"},
    {"v": "vmac.f\ty3, y3, y5, r1, r8"},
    {"v": "vmsc.f\ty0, y0, y6, r2, r8", "b": "vldb\ty6, [p4], #128", "a": "lda\tr2, [p5], #4"},
    {"v": "vmsc.f\ty1, y1, y7, r2, r8", "b": "vldb\ty7, [p4], #128"},
    {"v": "vmac.f\ty2, y2, y6, r3, r8", "a": "lda\tr3, [p1], #4"},
    {"v": "vmac.f\ty3, y3, y7, r3, r8"},
]
TAIL = [  # row i ends, row i + 1 starts (the jump has 5 delay slots: bundles 4 .. 8)
    # lc is written before the jump (not in a delay slot): the trace walker needs the LC frame before the atom
    {"alu": "add\tr16, r16, #-1", "a": "padda\t[p3], #256", "b": "paddb\t[p7], #256", "xm": "mov\tp4, p0"},
    {"s": "vst\ty0, [p2], #128", "alu": "add.nc\tlc, r20, #0", "xm": "mov\tp5, p3"},
    {"v": "vmac.f\ty2, y2, y0, r4, r8", "s": "vst\ty1, [p2], #128", "a": "lda\tr0, [p5], #4",
     "xm": "mov\tp1, p7", "alu": "add\tr17, r17, #1"},
    {"v": "vmac.f\ty3, y3, y1, r4, r8", "b": "vldb\ty0, [p2, #0]", "a": "lda\tr2, [p5], #4",
     "c": f"jnz\tr16, #{NM}_loop"},
    {"b": "vldb\ty1, [p2, #128]", "a": "vlda\ty2, [p6, #256]", "alu": "lshl\tr20, r17, r24"},
    {"b": "vldb\ty4, [p4], #128", "a": "vlda\ty3, [p6, #384]", "alu": "maxu\tr20, r20, r6"},
    {"b": "vldb\ty5, [p4], #128", "a": "lda\tr1, [p1], #4"},
    {"b": "vldb\ty6, [p4], #128", "a": "lda\tr3, [p1], #4", "s": "vst\ty2, [p6], #128"},
    {"b": "vldb\ty7, [p4], #128", "a": "lda\tr4, [p3, dj0]", "s": "vst\ty3, [p6], #128"},
]
JNZ = 3
EXIT = [{"c": "ret\tlr"}, {"xm": "mov\tr8, r26"}, {"xm": "mov\tp6, r27"}, {"xm": "mov\tp7, r28"}, {}, {}]


def ref(xp, g, n):
    """The C loop of substitute(), fp32 fused mac/msc."""
    xp = xp.copy()
    for i in range(n):
        yi, oi, ca, cq = i * VC, (CHUNK + i) * VC, i * ROW, (CHUNK + i) * ROW
        u = [xp[yi:yi + 32].copy(), xp[yi + 32:yi + 64].copy()]
        o = [xp[oi:oi + 32].copy(), xp[oi + 32:oi + 64].copy()]
        dq = g[cq + CHUNK]
        for j in range(2 * trips(i)):
            a, m = g[ca + j], g[cq + j]
            for h in range(2):
                uj = xp[j * VC + 32 * h: j * VC + 32 * h + 32]
                u[h] = asmsim.fma32(u[h], uj, a, -1)
            for h in range(2):
                uj = xp[j * VC + 32 * h: j * VC + 32 * h + 32]
                o[h] = asmsim.fma32(o[h], uj, m, 1)
        xp[yi:yi + 64] = np.concatenate(u)
        xp[oi:oi + 32] = asmsim.fma32(o[0], u[0], dq, 1)
        xp[oi + 32:oi + 64] = asmsim.fma32(o[1], u[1], dq, 1)
    return xp


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    XP, G = 0x8000, 0x20000
    xp = rng.standard_normal(2 * CHUNK * VC).astype(np.float32)
    g = (rng.standard_normal(2 * CHUNK * ROW) * 0.1).astype(np.float32)
    s = asmsim.Sim()
    s.mem[XP // 4: XP // 4 + xp.size] = xp
    s.mem[G // 4: G // 4 + g.size] = g
    s.mem[(G + g.size * 4) // 4:] = 7.0  # garbage loads past the buffers
    for r, v in (("p0", XP), ("p1", G), ("r0", n), ("r8", 1234), ("p6", 0x66), ("p7", 0x77)):
        s.set(r, v, -10**6)
    t = -len(SETUP)
    for b in SETUP:
        s.bundle(b, t); t += 1
    for i in range(n):
        assert s.get("lc", t) == trips(i), f"n {n} row {i}: lc {s.get('lc', t)}"
        for _ in range(trips(i)):
            for b in BODY:
                s.bundle(b, t); t += 1
        for k, b in enumerate(TAIL):
            r = s.bundle(b, t); t += 1
            if k == JNZ:
                assert r[1] == (i < n - 1), f"n {n} row {i}: jnz {r}"
    for k, b in enumerate(EXIT):
        s.bundle(b, t); t += 1
    s.flush(t + 10)
    for r, v in (("r8", 1234), ("p6", 0x66), ("p7", 0x77)):
        assert s.get(r, t) == v, f"{r} not restored"
    got = s.mem[XP // 4: XP // 4 + xp.size]
    want = ref(xp, g, n)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"n {n}: {np.flatnonzero(got != want)[:8]}"
    return t


def emit(fill):
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5",
           f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in asmsim.FILL[fill]]
    out += ["\t" + asmsim.text(b) for b in SETUP]
    out.append(f"{NM}_loop:")
    for k, b in enumerate(BODY):
        if k == len(BODY) - 1:
            out.append(f"{NM}_lend:")
        out.append("\t" + asmsim.text(b, full=True))
    out += ["\t" + asmsim.text(b) for b in TAIL + EXIT]
    out += [f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"


def build(out_s):
    probe = "/tmp/gen_sub_asm_probe"
    fill = 0
    for _ in range(3):
        txt = emit(fill)
        with open(probe + ".s", "w") as f:
            f.write(txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe + ".s", "-o",
                        probe + ".o"], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe + ".o"], check=True, capture_output=True,
                              text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = sy[f"{NM}_loop"] - sy[NM], sy[f"{NM}_lend"] - sy[NM]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0 and lend % 32 == 0, "loop alignment"
    with open(out_s, "w") as f:
        f.write("// Generated by gen_sub_asm.py. Do not edit.\n" + txt)
    size = subprocess.run([f"{PEANO}/llvm-size", "-A", probe + ".o"], check=True, capture_output=True,
                          text=True).stdout
    print(f"{NM}: fill {fill} B, loop at {off}; " + " ".join(l for l in size.splitlines() if ".text" in l))


if __name__ == "__main__":
    for n in list(range(1, 33)):
        for seed in range(2):
            cyc = simulate(n, seed)
    print(f"{NM}: simulation bit-exact n = 1 .. 32; n = 32: {cyc + len(SETUP)} cycles")
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "sub_asm.s"))
