#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_coef_asm.py: gdn_coef_asm(float *g, const bf16 *onehot, const float *scr, int n), 6 cyc/row."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"
NM, P, LO = "gdn_coef_asm", 6, 3
CHUNK, ROW, LANES = 32, 64, 32
SCR_DECAY, SCR_BETA = 64, 96

STEP = [
    (0, "a", "vlda.conv.fp32.bf16\ty1, [p0], #64"),
    (2, "a", "lda\tr2, [p1], #4"),
    (3, "a", "lda\tr4, [p2], #4"),
    (5, "b", "vldb\ty3, [p4], m0"),
    (6, "b", "vldb\ty4, [p3], m0"),
    (7, "a", "lda\tr3, [p7], m1"),
    (7, "v", "vmul.f\ty2, y1, r2, r8"),
    (8, "x", "or\tr5, r2, r2"),
    (9, "v", "vmul.f\ty6, y0, r4, r8"),
    (10, "v", "vmul.f\ty5, y0, y3, r8"),
    (11, "v", "vmac.f\ty0, y2, y0, r5, r8"),
    (14, "s", "st\tr3, [p5, dj0]"),
    (14, "v", "vmul.f\ty7, y6, y4, r8"),
    (15, "s", "vst\ty5, [p5], m0"),
    (22, "s", "vst\ty7, [p6], m0"),
]
OMAX = max(o for o, _, _ in STEP)

SETUP = [
    {"a": "mova\tr1, #4", "m": "mov\tr18, p6", "x": "or\tr20, r8, r8"},
    {"x": "max\tr0, r0, r1", "m": "mov\tr19, p7", "a": "mova\tr6, #0", "s": "movs\tp3, p0"},
    {"m": "vbcst.32\ty0, r6", "a": "mova\tr8, #794", "s": "movs\tp4, p0"},
    {"x": "movxm\tm0, #256"},
    {"x": "movxm\tm1, #260"},
    {"x": "movxm\tm2, #8192"},
    {"x": "movxm\tm3, #384", "s": "movs\tp0, p1"},
    {"x": "movxm\tdj0, #128", "s": "movs\tp1, p2", "b": "paddb\t[p4], m2"},
    {"a": "padda\t[p1], m1", "b": "paddb\t[p2], m3", "m": "mov\tp6, p3", "s": "movs\tp5, p4"},
    {"x": f"movxm\tls, #{NM}_loop", "s": "movs\tp7, p4"},
    {"x": f"movxm\tle, #{NM}_lend"},
]

def flat(nn, lo, hi):
    cyc = [{} for _ in range(hi - lo)]
    for i in range(nn):
        for o, sl, op in STEP:
            if lo <= P * i + o < hi:
                assert sl not in cyc[P * i + o - lo], (i, o, sl)
                cyc[P * i + o - lo][sl] = op
    return cyc

def parts(nn=8):
    pro = flat(nn, 0, P * LO)
    pro[0]["x"] = "add.nc\tlc, r0, #-3"
    ker = flat(64, P * 10, P * 11)
    epi = flat(4, P * 4, P * 3 + OMAX + 1) + [{}]
    epi[12]["lng"] = "ret\tlr"
    epi[15]["x"] = "or\tr8, r20, r20"
    epi[17]["m"] = "mov\tp6, r18"
    epi[17]["s"] = "movs\tp7, r19"
    return pro, ker, epi

def ref(g, scr, n):
    g = g.copy(); nn = max(n, 4)
    e = np.zeros(32, np.float32)
    for i in range(nn):
        d, b = scr[SCR_DECAY + i], scr[SCR_BETA + i]
        ep = asmsim.fma32(np.zeros(32, np.float32), e, d, 1)
        oh = np.zeros(32, np.float32); oh[i] = 1.0
        e = asmsim.ftz32(ep + oh)
        a = asmsim.fma32(np.zeros(32, np.float32), ep, b, 1)
        gk, gq = i * ROW, (CHUNK + i) * ROW
        g[gq + CHUNK] = g[gq + i]
        g[gk:gk + 32] = asmsim.fma32(np.zeros(32, np.float32), a, g[gk:gk + 32], 1)
        g[gq:gq + 32] = asmsim.fma32(np.zeros(32, np.float32), ep, g[gq:gq + 32], 1)
    return g

def simulate(n, seed):
    rng = np.random.default_rng(seed)
    G, OH, SCR = 0x10000, 0x20000, 0x30000
    g = rng.standard_normal(2 * CHUNK * ROW).astype(np.float32)
    scr = rng.uniform(0.05, 0.99, 256).astype(np.float32)
    for k in range(max(n, 0), CHUNK): scr[SCR_DECAY + k] = 1.0; scr[SCR_BETA + k] = 0.0
    if n < CHUNK:
        for r in range(n, CHUNK): g[r * ROW:(r + 1) * ROW] = 0.0; g[(CHUNK + r) * ROW:(CHUNK + r + 1) * ROW] = 0.0
    oh = np.zeros((32, 32), np.uint16)
    for c in range(32): oh[c, c] = 0x3f80
    s = asmsim.Sim()
    s.mem[G // 4:G // 4 + g.size] = g
    s.mem[OH // 4:OH // 4 + oh.size // 2] = oh.reshape(-1).view(np.float32)
    s.mem[SCR // 4:SCR // 4 + scr.size] = scr
    for r, v in (("p0", G), ("p1", OH), ("p2", SCR), ("r0", n), ("r8", 999), ("p6", 0x66), ("p7", 0x77)): s.set(r, v, -10**6)
    pro, ker, epi = parts()
    t = -len(SETUP)
    for b in SETUP + pro: s.bundle(b, t); t += 1
    assert s.get("lc", t) == max(n, 4) - 3
    for _ in range(max(n, 4) - 3):
        for b in ker: s.bundle(b, t); t += 1
    for b in epi: s.bundle(b, t); t += 1
    s.flush(t + 10)
    for r, v in (("r8", 999), ("p6", 0x66), ("p7", 0x77)): assert s.get(r, t) == v
    got, want = s.mem[G // 4:G // 4 + g.size], ref(g, scr, n)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"n={n} diff={np.flatnonzero(got.view(np.uint32)!=want.view(np.uint32))[:8]}"
    return t + len(SETUP)

def emit(fill):
    pro, ker, epi = parts()
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5", f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in asmsim.FILL[fill]]
    out += ["\t" + asmsim.text8(b) for b in SETUP + pro]
    out.append(f"{NM}_loop:")
    for k, b in enumerate(ker):
        if k == len(ker) - 1: out.append(f"{NM}_lend:")
        out.append("\t" + asmsim.text8(b, full=True))
    out += ["\t" + asmsim.text8(b) for b in epi]
    out += [f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"

def build(out_s):
    probe = "/tmp/gen_coef_asm_probe"; fill = 0
    for _ in range(3):
        txt = emit(fill)
        open(probe + ".s", "w").write(txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe + ".s", "-o", probe + ".o"], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe + ".o"], check=True, capture_output=True, text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = sy[f"{NM}_loop"] - sy[NM], sy[f"{NM}_lend"] - sy[NM]
        if off % 32 == 0 and lend % 32 == 0: break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0 and lend % 32 == 0
    open(out_s, "w").write("// Generated by gen_coef_asm.py. Do not edit.\n" + txt)
    sz = subprocess.run([f"{PEANO}/llvm-size", "-A", probe + ".o"], check=True, capture_output=True, text=True).stdout
    print(f"{NM}: fill {fill} B, loop at {off}; " + " ".join(l for l in sz.splitlines() if ".text" in l))

if __name__ == "__main__":
    for n in range(1, 33):
        for seed in range(2): cyc = simulate(n, seed)
    print(f"{NM}: simulation bit-exact n = 1 .. 32; n = 32: {cyc} cycles")
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "coef_asm.s"))
