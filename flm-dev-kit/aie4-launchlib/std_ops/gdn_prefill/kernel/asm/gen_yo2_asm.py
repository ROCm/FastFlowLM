#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_yo2_asm.py: gdn_yo2_asm(float *xp /*p0*/, const float *gm /*p1*/, const bf16 *vb /*p2*/,
                               const float *scr /*p3*/, int n /*r0*/, float one /*r1*/).
11 cyc/token ZOL for S0_PIECES = 2 (bf16 init_yo: 10 fp32 V-slot ops/token = 91% V-slot bound, zero bank conflicts).
"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"
NM, P, LO = "gdn_yo2_asm", 15, 2
CHUNK, VC, LANES = 32, 64, 32
SCR_BETA, SCR_G, SCR_BG = 96, 128, 160

# Hardware-window verified schedule (P = 15, LO = 2, zero bank conflicts):
#   Pair B (P -> o) uses y4..y7; Pair A (X -> u) uses y0..y3.
STEP = [
    (0,  "a", "lda\tr3, [p3], m0"),
    (1,  "a", "lda\tr2, [p3], m0"),
    (2,  "a", "vlda.conv.fp32.bf16\ty0, [p2], #64"),
    (3,  "a", "vlda.conv.fp32.bf16\ty1, [p2], #64"),
    (4,  "a", "lda\tr4, [p3], m1"),
    (0,  "b", "vldb\ty6, [p5], #128"),
    (1,  "b", "vldb\ty7, [p5], #128"),
    (2,  "b", "vldb\ty4, [p4], #128"),
    (3,  "b", "vldb\ty5, [p4], #128"),
    (6,  "a", "vlda\ty2, [p0], #128"),
    (7,  "a", "vlda\ty3, [p0], #128"),
    (7,  "v", "vmac.f\ty4, y4, y6, r1, r8"),
    (8,  "v", "vmul.f\ty0, y0, r3, r8"),
    (9,  "v", "vmul.f\ty1, y1, r3, r8"),
    (10, "v", "vmac.f\ty5, y5, y7, r1, r8"),
    (12, "v", "vmul.f\ty4, y4, r2, r8"),
    (13, "b", "vldb\ty2, [p1], #128"),
    (14, "b", "vldb\ty3, [p1], #128"),
    (13, "v", "vmsc.f\ty0, y0, y2, r4, r8"),
    (14, "v", "vmsc.f\ty1, y1, y3, r4, r8"),
    (15, "v", "vmul.f\ty5, y5, r2, r8"),
    (18, "v", "vmsc.f\ty2, y0, y2, r4, r8"),
    (19, "v", "vmsc.f\ty3, y1, y3, r4, r8"),
    (19, "s", "vst\ty4, [p7], #128"),
    (20, "s", "vst\ty5, [p7], #128"),
    (24, "s", "vst\ty2, [p6], #128"),
    (25, "s", "vst\ty3, [p6], #128"),
]
OMAX = max(o for o, _, _ in STEP)

SETUP = [
    {"a": "mova\tr5, #4", "m": "mov\tr18, p6", "x": "or\tr20, r8, r8", "s": "movs\tp6, p0"},
    {"x": "max\tr0, r0, r5", "m": "mov\tr19, p7", "a": "mova\tr8, #794", "s": "movs\tp4, p0"},
    {"s": "movs\tp5, p1", "x": "movxm\tm2, #8192"},
    {"s": "movs\tp7, p0", "x": "movxm\tm3, #384"},
    {"x": "movxm\tm0, #128"},
    {"x": "movxm\tm1, #-252"},
    {},
    {"a": "padda\t[p4], m2", "b": "paddb\t[p5], m2"},
    {"a": "padda\t[p7], m2", "b": "paddb\t[p3], m3"},
    {"x": f"movxm\tls, #{NM}_loop"},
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


def parts():
    pro = flat(LO, 0, P * LO)
    pro[0]["x"] = f"add.nc\tlc, r0, #{-LO}"
    ker = flat(LO + 1, P * LO, P * (LO + 1))
    assert ker == flat(LO + 2, P * (LO + 1), P * (LO + 2))
    epi = flat(LO, P * LO, P * (LO - 1) + OMAX + 1) + [{}, {}]
    epi[-6]["c"] = "ret\tlr"
    epi[-2]["m"] = "mov\tp7, r19"
    epi[-1]["m"] = "mov\tp6, r18"
    epi[-1]["x"] = "or\tr8, r20, r20"
    return pro, ker, epi


def simulate(nn, seed):
    rng = np.random.default_rng(seed * 100 + nn)
    sim = asmsim.Sim()
    XP_A, GM_A, VB_A, SCR_A = 0x10000, 0x20000, 0x30000, 0x40000
    xp = rng.standard_normal((2, CHUNK, VC)).astype(np.float32)
    gm = rng.standard_normal((2, CHUNK, VC)).astype(np.float32)
    vbf = rng.standard_normal((CHUNK, VC)).astype(np.float32)
    vb = ((vbf.view(np.uint32) + 0x7fff + ((vbf.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    scr = np.zeros(512, np.float32)
    scr[SCR_BETA:SCR_BETA + CHUNK] = rng.uniform(0.1, 0.9, CHUNK).astype(np.float32)
    scr[SCR_G:SCR_G + CHUNK] = rng.uniform(0.5, 1.0, CHUNK).astype(np.float32)
    scr[SCR_BG:SCR_BG + CHUNK] = rng.uniform(0.1, 0.9, CHUNK).astype(np.float32)
    sim.mem[XP_A // 4: XP_A // 4 + xp.size] = xp.reshape(-1)
    sim.mem[GM_A // 4: GM_A // 4 + gm.size] = gm.reshape(-1)
    sim.mem[VB_A // 4: VB_A // 4 + vb.size // 2] = vb.reshape(-1).view(np.float32)
    sim.mem[SCR_A // 4: SCR_A // 4 + scr.size] = scr
    for r, v in (("p0", XP_A), ("p1", GM_A), ("p2", VB_A), ("p3", SCR_A),
                 ("r0", nn), ("r1", np.float32(1.0)), ("p6", 0x5555), ("p7", 0x6666), ("r8", 999)):
        sim.set(r, v, -10**6)
    pro, ker, epi = parts()
    t = -len(SETUP)
    for b in SETUP + pro:
        sim.bundle(b, t); t += 1
    assert sim.get("lc", t) == max(nn, 4) - LO
    for _ in range(max(nn, 4) - LO):
        for b in ker:
            sim.bundle(b, t); t += 1
    for b in epi:
        sim.bundle(b, t); t += 1
    sim.flush(t + 10)
    assert sim.get("p6", t) == 0x5555 and sim.get("p7", t) == 0x6666 and sim.get("r8", t) == 999
    nt = max(nn, 4)
    got = sim.mem[XP_A // 4: XP_A // 4 + xp.size].reshape(2, CHUNK, VC)
    vf = (vb.astype(np.uint32) << 16).view(np.float32)
    for i in range(nt):
        b, g, bg = scr[SCR_BETA + i], scr[SCR_G + i], scr[SCR_BG + i]
        y = asmsim.ftz32(vf[i] * b)
        y = asmsim.fma32(y, xp[0, i], bg, -1)
        y = asmsim.fma32(y, gm[0, i], bg, -1)
        ps = asmsim.fma32(xp[1, i], gm[1, i], np.float32(1.0), +1)
        po = asmsim.ftz32(ps * g)
        assert np.array_equal(got[0, i].view(np.uint32), y.view(np.uint32)), (nn, i, "y")
        assert np.array_equal(got[1, i].view(np.uint32), po.view(np.uint32)), (nn, i, "p")
    return t + len(SETUP)


def emit(fill):
    pro, ker, epi = parts()
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5", f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in asmsim.FILL[fill]]
    out += ["\t" + asmsim.text8(b) for b in SETUP + pro]
    out.append(f"{NM}_loop:")
    for k, b in enumerate(ker):
        if k == len(ker) - 1:
            out.append(f"{NM}_lend:")
        out.append("\t" + asmsim.text8(b, full=True))
    out += ["\t" + asmsim.text8(b) for b in epi]
    out += [f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"


def build(out_s):
    probe = f"/tmp/gyo2_{os.getpid()}"
    fill = 0
    for _ in range(3):
        txt = emit(fill)
        open(probe + ".s", "w").write(txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe + ".s", "-o", probe + ".o"], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe + ".o"], check=True, capture_output=True, text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = sy[f"{NM}_loop"] - sy[NM], sy[f"{NM}_lend"] - sy[NM]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0 and lend % 32 == 0
    open(out_s, "w").write("// Generated by gen_yo2_asm.py. Do not edit.\n" + txt)
    sz = subprocess.run([f"{PEANO}/llvm-size", "-A", probe + ".o"], check=True, capture_output=True, text=True).stdout
    os.remove(probe + ".s"); os.remove(probe + ".o")
    print(f"{NM}: fill {fill} B, loop at {off}; " + " ".join(l for l in sz.splitlines() if ".text" in l))


if __name__ == "__main__":
    for nn in range(1, 33):
        for seed in range(2):
            cyc = simulate(nn, seed)
    print(f"{NM}: simulation bit-exact n = 1 .. 32; n = 32: {cyc} cycles")
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "yo2_asm.s"))
