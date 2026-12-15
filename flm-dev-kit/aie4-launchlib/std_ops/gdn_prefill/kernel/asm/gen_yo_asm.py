#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_yo_asm.py: gdn_yo_asm(float *xp, const bf16 *vb, const float *scr, int n), 9 cyc/token (S0_PIECES=1)."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"
NM, P, LO = "gdn_yo_asm", 9, 3
CHUNK, VC, LANES = 32, 64, 32
SCR_BETA, SCR_G, SCR_BG = 96, 128, 160

STEP = [
    (0, "a", "vlda.conv.fp32.bf16\ty0, [p5], #64"),
    (0, "b", "vldb\ty4, [p1], #128"),
    (1, "a", "lda\tr4, [p4], #4"),
    (1, "b", "vldb\ty5, [p1], #128"),
    (2, "a", "vlda.conv.fp32.bf16\ty1, [p5], #64"),
    (3, "a", "lda\tr2, [p2], #4"),
    (5, "a", "lda\tr3, [p3], #4"),
    (5, "b", "vldb\ty2, [p0], #128"),
    (6, "b", "vldb\ty3, [p0], #128"),
    (6, "v", "vmul.f\ty4, y4, r4, r8"),
    (7, "v", "vmul.f\ty5, y5, r4, r8"),
    (8, "v", "vmul.f\ty6, y0, r2, r8"),
    (9, "v", "vmul.f\ty7, y1, r2, r8"),
    (11, "s", "vst\ty4, [p6], #128"),
    (12, "s", "vst\ty5, [p6], #128"),
    (13, "v", "vmsc.f\ty6, y6, y2, r3, r8"),
    (14, "v", "vmsc.f\ty7, y7, y3, r3, r8"),
    (18, "s", "vst\ty6, [p7], #128"),
    (19, "s", "vst\ty7, [p7], #128"),
]
OMAX = max(o for o, _, _ in STEP)

SETUP = [
    {"a": "mova\tr1, #4", "m": "mov\tr18, p6", "x": "or\tr20, r8, r8", "s": "movs\tp5, p1"},
    {"x": "max\tr0, r0, r1", "m": "mov\tr19, p7", "a": "mova\tr8, #794", "s": "movs\tp1, p0"},
    {"x": "movxm\tm0, #8192", "s": "movs\tp7, p0"},
    {"x": "movxm\tm1, #384", "s": "movs\tp3, p2"},
    {"x": "movxm\tm2, #640", "s": "movs\tp4, p2"},
    {"x": "movxm\tm3, #512"},
    {},
    {},
    {"b": "paddb\t[p1], m0", "a": "padda\t[p2], m1"},
    {"a": "padda\t[p3], m2", "b": "paddb\t[p4], m3"},
    {},
    {"x": f"movxm\tls, #{NM}_loop", "s": "movs\tp6, p1"},
    {"x": f"movxm\tle, #{NM}_lend"},
    {},
]

def flat(nn, lo, hi):
    cyc = [{} for _ in range(hi - lo)]
    for t in range(nn):
        for o, sl, op in STEP:
            if lo <= P * t + o < hi:
                assert sl not in cyc[P * t + o - lo], (t, o, sl)
                cyc[P * t + o - lo][sl] = op
    return cyc

def parts(nn=8):
    pro = flat(nn, 0, P * LO)
    pro[0]["x"] = "add.nc\tlc, r0, #-3"
    ker = flat(64, P * 10, P * 11)
    epi = flat(4, P * 4, P * 3 + OMAX + 1) + [{}]
    epi[6]["lng"] = "ret\tlr"
    epi[9]["x"] = "or\tr8, r20, r20"
    epi[11]["m"] = "mov\tp6, r18"
    epi[11]["s"] = "movs\tp7, r19"
    return pro, ker, epi

def ref(xp, vb_u16, scr, n):
    xp = xp.copy(); nn = max(n, 4)
    vf = (vb_u16.astype(np.uint32) << 16).view(np.float32)
    for t in range(nn):
        b, bg, g = scr[SCR_BETA + t], scr[SCR_BG + t], scr[SCR_G + t]
        for h in range(2):
            xo = t * VC + h * 32; po = (CHUNK + t) * VC + h * 32
            y = asmsim.fma32(np.zeros(32, np.float32), vf[xo:xo + 32], b, 1)
            xp[xo:xo + 32] = asmsim.fma32(y, xp[xo:xo + 32], bg, -1)
            xp[po:po + 32] = asmsim.fma32(np.zeros(32, np.float32), xp[po:po + 32], g, 1)
    return xp

def simulate(n, seed):
    rng = np.random.default_rng(seed)
    XP, VB, SCR = 0x10000, 0x20000, 0x30000
    xp = rng.standard_normal(2 * CHUNK * VC).astype(np.float32)
    vb = rng.standard_normal(CHUNK * VC).astype(np.float32)
    vb_u16 = ((vb.view(np.uint32) + 0x7fff + ((vb.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    scr = rng.standard_normal(256).astype(np.float32)
    s = asmsim.Sim()
    s.mem[XP // 4:XP // 4 + xp.size] = xp
    s.mem[VB // 4:VB // 4 + vb_u16.size // 2] = vb_u16.view(np.float32)
    s.mem[SCR // 4:SCR // 4 + scr.size] = scr
    for r, v in (("p0", XP), ("p1", VB), ("p2", SCR), ("r0", n), ("r8", 999), ("p6", 0x66), ("p7", 0x77)): s.set(r, v, -10**6)
    pro, ker, epi = parts()
    t = -len(SETUP)
    for b in SETUP + pro: s.bundle(b, t); t += 1
    assert s.get("lc", t) == max(n, 4) - 3
    for _ in range(max(n, 4) - 3):
        for b in ker: s.bundle(b, t); t += 1
    for b in epi: s.bundle(b, t); t += 1
    s.flush(t + 10)
    for r, v in (("r8", 999), ("p6", 0x66), ("p7", 0x77)): assert s.get(r, t) == v
    got, want = s.mem[XP // 4:XP // 4 + xp.size], ref(xp, vb_u16, scr, n)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"n={n}"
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
    probe = "/tmp/gen_yo_asm_probe"; fill = 0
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
    open(out_s, "w").write("// Generated by gen_yo_asm.py. Do not edit.\n" + txt)
    sz = subprocess.run([f"{PEANO}/llvm-size", "-A", probe + ".o"], check=True, capture_output=True, text=True).stdout
    print(f"{NM}: fill {fill} B, loop at {off}; " + " ".join(l for l in sz.splitlines() if ".text" in l))

if __name__ == "__main__":
    for n in range(1, 33):
        for seed in range(2): cyc = simulate(n, seed)
    print(f"{NM}: simulation bit-exact n = 1 .. 32; n = 32: {cyc} cycles")
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "yo_asm.s"))
