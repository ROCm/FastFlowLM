#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_upd1_asm.py: gdn_upd1_asm(float *lo /*p0*/, float *hi /*p1*/, const bf16 *kt /*p2*/, const bf16 *gm /*p3*/, float gl /*r0*/).
Stages gm ([64][32] bf16) into zb after setting crintmmode=#2, then updates all KB = 4 blocks (128 state rows) in place:
  [lo[b, i] | hi[b, i]] = gl * [lo[b, i] | hi[b, i]] + kt[b, i] @ gm,  b = 0..3, i = 0..31.
Uses ONLY dma0..7 (cmal0..7 / cmah0..7) with in-place mmac.f dma{r}, dma{r} (silicon-proven encoding) and zero L1 bank
conflicts: kt in Bank 0, lo in Bank 2 (even read / odd write), hi in Bank 3 (odd read / even write), P = 20 cyc / 8 rows.
"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"
NM = "gdn_upd1_asm"
P = 36


def strip_ops():
    ops = []
    for r in range(8):
        yl = "y6" if (r % 2 == 0) else "y2"
        yh = "y7" if (r % 2 == 0) else "y3"
        ops += [
            (2 * r,      "a",  "vlda\ty4, [p0], #128"),
            (2 * r + 1,  "b",  "vldb\ty5, [p1], #128"),
            (2 * r + 4,  "v",  f"vmul.f\t{yl}, y4, r0, r8"),
            (2 * r + 5,  "v",  f"vmul.f\t{yh}, y5, r0, r8"),
            (2 * r + 10, "m",  f"vmov\tcmal{r}, {yl}"),
            (2 * r + 11, "m",  f"vmov\tcmah{r}, {yh}"),
            (20 + r,     "a",  f"vlda\tx{r % 4}, [p2], #128"),
            (25 + r,     "v2", f"mmac.f\tdma{r}, dma{r}, x{r % 4}, zb, r9"),
            (38 + 2 * r, "s",  f"vst\tcmah{r}, [p4], #128"),
            (39 + 2 * r, "s",  f"vst\tcmal{r}, [p3], #128"),
        ]
    return ops


def flat(nstrips, lo, hi):
    ops = strip_ops()
    cyc = [{} for _ in range(hi - lo)]
    for s in range(nstrips):
        for o, sl, op in ops:
            c = P * s + o
            if lo <= c < hi:
                assert sl not in cyc[c - lo], (s, o, sl, cyc[c - lo])
                cyc[c - lo][sl] = op
    return cyc


def build_bundles():
    S = [
        {"a": "mova\tr8, #794", "xm": "mov\tr3, r8", "s": "movs\tp5, p3"},
        {"a": "mova\tr9, #0", "xm": "mov\tr4, r9", "s": "movs\tp3, p0"},
        {"a": "mova\tr1, #4", "x": "movx\tcrintmmode, #2", "s": "movs\tp4, p1"},
        {"xm": "movxm\tr2, #-4032"},
        {"xm": "movxm\tr5, #-64"},
        {"s": "movs\tm0, r2"},
    ]
    for j in range(7):
        S.append({"x": f"movx\ti{j}, #{j}"})
    S += [{}, {}, {}]
    for k in range(32):
        d = {"b": f"vldb\tza[i{k % 7}], [p5], #128"}
        if k + 7 < 32:
            d["x"] = f"movx\ti{(k + 7) % 7}, #{k + 7}"
        S.append(d)
    S += [{}, {}, {}, {}, {}]
    S.append({"m": "vmov\tzb, za"})
    S += [{}, {}, {}, {}, {}, {}]

    # One 32-row block = 4 strips of 8 rows: last vst is at 3 * 36 + 53 = 161
    BLK = flat(4, 0, 168)
    BLK[160]["alu"] = "add\tr1, r1, #-1"
    BLK[162] = {"c": f"jnz\tr1, #{NM}_blk", "a": "padda\t[p2], m0"}
    BLK[163] = {"xm": "mov\tr6, r2"}
    BLK[164] = {"xm": "mov\tr2, r5", "s": "movs\tm0, r5"}
    BLK[165] = {"xm": "mov\tr5, r6"}

    EPI = [
        {"c": "ret\tlr"},
        {},
        {},
        {},
        {"xm": "mov\tr8, r3"},
        {"xm": "mov\tr9, r4"},
    ]
    return S, BLK, EPI


def simulate():
    S, BLK, EPI = build_bundles()
    rng = np.random.default_rng(7)
    sim = asmsim.Sim(mem_bytes=1 << 20)
    LO_A, HI_A, KT_A, GM_A = 0x10000, 0x20000, 0x30000, 0x40000
    lo = rng.standard_normal((4, 32, 32)).astype(np.float32)
    hi = rng.standard_normal((4, 32, 32)).astype(np.float32)
    ktf = (rng.standard_normal((2, 32, 64)) * 0.5).astype(np.float32)
    mf = (rng.standard_normal((64, 32)) * 0.5).astype(np.float32)
    ktb = ((ktf.view(np.uint32) + 0x7fff + ((ktf.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    mb = ((mf.view(np.uint32) + 0x7fff + ((mf.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    gl = np.float32(0.9125)
    sim.mem[LO_A // 4: LO_A // 4 + lo.size] = lo.reshape(-1)
    sim.mem[HI_A // 4: HI_A // 4 + hi.size] = hi.reshape(-1)
    sim.mem[KT_A // 4: KT_A // 4 + ktb.size // 2] = ktb.reshape(-1).view(np.float32)
    sim.mem[GM_A // 4: GM_A // 4 + mb.size // 2] = mb.reshape(-1).view(np.float32)
    for r, v in (("p0", LO_A), ("p1", HI_A), ("p2", KT_A), ("p3", GM_A), ("r0", gl), ("r8", 777), ("r9", 888)):
        sim.set(r, v, -10**6)
    orig = sim.run_op
    def run_ext(tx, t):
        if tx.startswith(("vlda\tx", "vldb\tx")):
            reg, addr = [x.strip() for x in tx.split("\t", 1)[1].split(",", 1)]
            sim.set(reg, sim.load(sim.addr(addr, t), 16, t).view(np.uint16).copy(), t + 5)
            return None
        return orig(tx, t)
    sim.run_op = run_ext
    t = 0
    for d in S:
        sim.bundle(d, t); t += 1
    for trip in range(4):
        for d in BLK:
            r = sim.bundle(d, t); t += 1
            if "c" in d:
                assert r == ("jnz", trip < 3)
    for d in EPI:
        sim.bundle(d, t); t += 1
    sim.flush(t + 10)
    assert sim.get("r8", t) == 777 and sim.get("r9", t) == 888
    got_lo = sim.mem[LO_A // 4: LO_A // 4 + lo.size].reshape(4, 32, 32)
    got_hi = sim.mem[HI_A // 4: HI_A // 4 + hi.size].reshape(4, 32, 32)
    for b_idx in range(4):
        for r in range(32):
            acc = np.concatenate([asmsim.ftz32(lo[b_idx, r] * gl), asmsim.ftz32(hi[b_idx, r] * gl)])
            kv = ktb[b_idx // 2, r, (b_idx % 2) * 32: ((b_idx % 2) + 1) * 32]
            want = asmsim.mmac_bf16(kv, mb, acc)
            assert np.array_equal(got_lo[b_idx, r].view(np.uint32), want[:32].view(np.uint32)), (b_idx, r, "lo")
            assert np.array_equal(got_hi[b_idx, r].view(np.uint32), want[32:].view(np.uint32)), (b_idx, r, "hi")
    return t


def emit(fill=0):
    S, BLK, EPI = build_bundles()
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5", f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in asmsim.FILL[fill]]
    out += ["\t" + (" ;\t".join(d.values()) if d else "nop") for d in S] + [f"{NM}_blk:"]
    out += ["\t" + (" ;\t".join(d.values()) if d else "nop") for d in BLK]
    out += ["\t" + (" ;\t".join(d.values()) if d else "nop") for d in EPI]
    out += ["\t.p2align\t5", f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"


if __name__ == "__main__":
    cyc = simulate()
    out_s = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "upd1_asm.s")
    probe = f"/tmp/gupd1_{os.getpid()}.o"
    fill = 0
    for _ in range(4):
        txt = emit(fill)
        open(out_s, "w").write("// Generated by gen_upd1_asm.py. Do not edit.\n" + txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", out_s, "-o", probe], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe], check=True, capture_output=True, text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off = sy[f"{NM}_blk"] - sy[NM]
        if off % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0, off
    sz = subprocess.run([f"{PEANO}/llvm-size", "-A", probe], check=True, capture_output=True, text=True).stdout
    os.remove(probe)
    print(f"{NM}: bit-exact OK, {cyc} cyc/128 rows; blk aligned at {off:#x}; " +
          " ".join(l for l in sz.splitlines() if ".text" in l))
