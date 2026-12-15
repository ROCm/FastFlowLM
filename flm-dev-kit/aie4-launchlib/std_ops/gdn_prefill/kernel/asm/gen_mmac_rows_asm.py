#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Hand asm leaf gdn_mmac_rows_asm(vec p0, m p1, out p2): out [64][64] fp32 = sum_{b=0..3} vec[b] @ m[b]^T.
import os, subprocess, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim

PEANO = os.environ.get("PEANO", os.environ.get("AIETOOLS_ROOT", "/opt/aietools") + "/lnx64.o/tools/peano") + "/bin"
NM = "gdn_mmac_rows_asm"

def acc_half(idx):
    r, lo = idx // 2, (idx % 2 == 0)
    return (f"cmal{r}" if lo else f"cmah{r}") if r < 32 else (f"cmbl{r-32}" if lo else f"cmbh{r-32}")

def mmac_op(c):
    return f"mmac.f\tdma{c}, dma{c}, x{c % 8}, zb, r8" if c < 32 else f"mmac.f\tdmb{c-32}, dmb{c-32}, x{c % 8}, zb, r8"

def build_bundles():
    B = [{"a": "mova\tr8, #1", "xm": "mov\tr3, r8"}, {"a": "mova\tr1, #3", "x": "movx\tcrintmmode, #2"}]
    for j in range(7): B.append({"x": f"movx\ti{j}, #{j}"})
    B += [{}, {}, {}, {}]
    for k in range(32):
        d = {"b": f"vldb\tza[i{k % 7}], [p1], #128"}
        if k >= 24: d["a"] = f"vlda\tx{k - 24}, [p0], #64"
        if k + 7 < 32: d["x"] = f"movx\ti{(k + 7) % 7}, #{k + 7}"
        B.append(d)
    B += [{}, {}, {}, {}, {"m": "vmov\tzb, za", "x": "movx\ti0, #0"}]
    for j in range(1, 7): B.append({"x": f"movx\ti{j}, #{j}"})
    MID = []
    for c in range(64):
        d = {"a": f"vlda\tx{c % 8}, [p0], #64", "v2": mmac_op(c)}
        if 2 <= c < 34:
            k = c - 2; d["b"] = f"vldb\tza[i{k % 7}], [p1], #128"
            if k + 7 < 32: d["x"] = f"movx\ti{(k + 7) % 7}, #{k + 7}"
        elif 50 <= c < 57: d["x"] = f"movx\ti{c - 50}, #{c - 50}"
        elif c == 58: d["alu"] = "add\tr1, r1, #-1"
        MID.append(d)
    MID += [{}, {}, {}, {}, {}, {}, {"a": "mova\tr8, #0", "m": "vmov\tzb, za"}, {"c": "jnz\tr1, #gdn_mmac_rows_asm_mid"}, {}, {}, {}, {}, {}]
    LAST, st_idx = [], 0
    for c in range(64):
        d = {"v2": mmac_op(c)}
        if c < 56: d["a"] = f"vlda\tx{c % 8}, [p0], #64"
        if c >= 34: d["s"] = f"vst\t{acc_half(st_idx)}, [p2], #128"; st_idx += 1
        LAST.append(d)
    rem = 128 - st_idx
    for i in range(rem):
        d = {"s": f"vst\t{acc_half(st_idx)}, [p2], #128"}; st_idx += 1
        if i == rem - 6: d["c"] = "ret\tlr"
        elif i == rem - 1: d["xm"] = "mov\tr8, r3"
        LAST.append(d)
    return B, MID, LAST

def emit(fill=0):
    PRO, MID, LAST = build_bundles()
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5", f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in asmsim.FILL[fill]]
    out += ["\t" + (" ;\t".join(d.values()) if d else "nop") for d in PRO] + [f"{NM}_mid:"]
    out += ["\t" + (" ;\t".join(d.values()) if d else "nop") for d in MID] + [".Lmm_last:"]
    out += ["\t" + (" ;\t".join(d.values()) if d else "nop") for d in LAST]
    out += [f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"

def simulate():
    rng = np.random.default_rng(42); s = asmsim.Sim(mem_bytes=1 << 20); VEC, M, OUT = 0x10000, 0x20000, 0x30000
    vf = (rng.standard_normal((4, 64, 32)) * 0.5).astype(np.float32); mf = (rng.standard_normal((4, 64, 32)) * 0.5).astype(np.float32)
    vb = ((vf.view(np.uint32) + 0x7fff + ((vf.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    mb = ((mf.view(np.uint32) + 0x7fff + ((mf.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
    s.mem[VEC // 4: VEC // 4 + vb.size // 2] = vb.reshape(-1).view(np.float32); s.mem[M // 4: M // 4 + mb.size // 2] = mb.reshape(-1).view(np.float32)
    for r, v in (("p0", VEC), ("p1", M), ("p2", OUT), ("r8", 999)): s.set(r, v, -10**6)
    orig = s.run_op
    def run_ext(tx, t):
        if tx.startswith("vlda\tx"):
            reg, addr = [x.strip() for x in tx.split("\t", 1)[1].split(",", 1)]
            s.set(reg, s.load(s.addr(addr, t), 16, t).view(np.uint16).copy(), t + 5); return None
        if tx.startswith("mmac.f\tdmb"):
            ar = [x.strip() for x in tx.split("\t", 1)[1].split(",")]
            k, zc, xv = int(ar[0][3:]), s.get(ar[4], t, t + 1), s.get(ar[2], t + 1, t + 2)
            acc64 = None if zc == 1 else np.concatenate([s.get(f"cmbl{k}", t + 1, t + 2), s.get(f"cmbh{k}", t + 1, t + 2)])
            res = asmsim.mmac_bf16(xv, s.zb, acc64); s.set(f"cmbl{k}", res[:32].copy(), t + 13, clobber=t + 2); s.set(f"cmbh{k}", res[32:].copy(), t + 13, clobber=t + 2); return None
        return orig(tx, t)
    s.run_op = run_ext; PRO, MID, LAST = build_bundles(); t = 0
    for d in PRO: s.bundle(d, t); t += 1
    for trip in range(3):
        for k, d in enumerate(MID):
            r = s.bundle(d, t); t += 1
            if k == 71: assert r == ("jnz", trip < 2)
    for d in LAST: s.bundle(d, t); t += 1
    s.flush(t + 10); assert s.get("r8", t) == 999
    got = s.mem[OUT // 4: OUT // 4 + 4096].reshape(64, 64); want = np.zeros((64, 64), np.float32)
    for r in range(64):
        for b in range(4): want[r] = asmsim.mmac_bf16(vb[b, r], mb[b], want[r] if b else None)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), f"mismatch {np.flatnonzero(got != want)[:8]}"
    print(f"{NM}: bit-exact OK, {t} cyc (vs 504 C++ cyc = -{504 - t} cyc/call)")

if __name__ == "__main__":
    simulate(); out_s = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "mmac_rows_asm.s")
    probe = f"/tmp/gmmr_{os.getpid()}.o"; fill = 0
    for _ in range(4):
        txt = emit(fill); open(out_s, "w").write("// Generated by gen_mmac_rows_asm.py. Do not edit.\n" + txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", out_s, "-o", probe], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe], check=True, capture_output=True, text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off = sy[f"{NM}_mid"] - sy[NM]
        if off % 32 == 0: break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0, off
    print(f"{NM}: mid aligned at {off:#x} (fill {fill} B)")
    print(subprocess.run([f"{PEANO}/llvm-size", probe], check=True, capture_output=True, text=True).stdout.strip()); os.remove(probe)
