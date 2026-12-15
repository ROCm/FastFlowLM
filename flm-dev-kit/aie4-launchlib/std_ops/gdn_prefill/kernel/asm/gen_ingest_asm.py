#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Hand asm leaf gdn_ingest_norm_asm(q p0, k p1, siq p2, sik p3, kr p4, nn r0, qk_tail_bytes r1): II=13 2-stage ZOL.
import os, subprocess, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmsim

PEANO = os.environ.get("PEANO", os.environ.get("AIETOOLS_ROOT", "/opt/aietools") + "/lnx64.o/tools/peano") + "/bin"
NM = "gdn_ingest_norm_asm"
II = 13

def color_regs():
    # [clobber, last_read] inclusive on circle mod 13; reserve y7={x14,x15} and y6={x12,x13} for qr0..3
    ivs = [("q0",7,10),("q1",8,11),("q2",9,12),("q3",10,13),("k0",11,14),("k1",12,15),("k2",13,16),("k3",14,17),
           ("qf0",13,14),("qf1",14,15),("qf2",15,16),("qf3",16,17),("kf0",17,18),("kf1",18,19),("kf2",19,20),("kf3",20,21),
           ("qo0",21,22),("qo1",22,23),("qo2",23,24),("qo3",24,25)]
    reg = {}
    for nm, a0, a1 in ivs:
        for r in range(6):
            if all(not any(max(a0, b0+II*k) <= min(a1, b1+II*k) for k in range(-3,4)) for n2, b0, b1 in ivs if reg.get(n2)==f"y{r}"):
                reg[nm] = f"y{r}"; break
        assert nm in reg, nm
    return reg

R = color_regs()
QR = ["x12", "x13", "x14", "x15"]
TOKEN = [
    (0, "a", "lda\tr1, [p2], #4"), (1, "a", "lda\tr2, [p3], #4"),
    (2, "a", f"vlda.conv.fp32.bf16\t{R['q0']}, [p0], #64"), (3, "a", f"vlda.conv.fp32.bf16\t{R['q1']}, [p0], #64"),
    (4, "a", f"vlda.conv.fp32.bf16\t{R['q2']}, [p0], #64"), (5, "a", f"vlda.conv.fp32.bf16\t{R['q3']}, [p0], m2"),
    (6, "a", f"vlda.conv.fp32.bf16\t{R['k0']}, [p1], #64"), (7, "a", f"vlda.conv.fp32.bf16\t{R['k1']}, [p1], #64"),
    (8, "a", f"vlda.conv.fp32.bf16\t{R['k2']}, [p1], #64"), (9, "a", f"vlda.conv.fp32.bf16\t{R['k3']}, [p1], m2"),
    (8, "v", f"vmul.f\t{R['qf0']}, {R['q0']}, r1, r8"), (9, "v", f"vmul.f\t{R['qf1']}, {R['q1']}, r1, r8"),
    (10, "v", f"vmul.f\t{R['qf2']}, {R['q2']}, r1, r8"), (11, "v", f"vmul.f\t{R['qf3']}, {R['q3']}, r1, r8"),
    (12, "v", f"vmul.f\t{R['kf0']}, {R['k0']}, r2, r8"), (13, "v", f"vmul.f\t{R['kf1']}, {R['k1']}, r2, r8"),
    (14, "v", f"vmul.f\t{R['kf2']}, {R['k2']}, r2, r8"), (15, "v", f"vmul.f\t{R['kf3']}, {R['k3']}, r2, r8"),
    (13, "s", f"vconv.bf16.fp32\t{QR[0]}, {R['qf0']}"), (14, "s", f"vconv.bf16.fp32\t{QR[1]}, {R['qf1']}"),
    (15, "s", f"vconv.bf16.fp32\t{QR[2]}, {R['qf2']}"), (16, "s", f"vconv.bf16.fp32\t{QR[3]}, {R['qf3']}"),
    (16, "v", f"vmul.f\t{R['qo0']}, {QR[0]}, r4, r9"), (17, "v", f"vmul.f\t{R['qo1']}, {QR[1]}, r4, r9"),
    (18, "v", f"vmul.f\t{R['qo2']}, {QR[2]}, r4, r9"), (19, "v", f"vmul.f\t{R['qo3']}, {QR[3]}, r4, r9"),
    (17, "s", f"vst.conv.bf16.fp32\t{R['kf0']}, [p4], m0"), (18, "s", f"vst.conv.bf16.fp32\t{R['kf1']}, [p4], m0"),
    (19, "s", f"vst.conv.bf16.fp32\t{R['kf2']}, [p4], m0"), (20, "s", f"vst.conv.bf16.fp32\t{R['kf3']}, [p4], m1"),
    (21, "s", f"vst.conv.bf16.fp32\t{R['qo0']}, [p5], m0"), (22, "s", f"vst.conv.bf16.fp32\t{R['qo1']}, [p5], m0"),
    (23, "s", f"vst.conv.bf16.fp32\t{R['qo2']}, [p5], m0"), (24, "s", f"vst.conv.bf16.fp32\t{R['qo3']}, [p5], m1"),
]

SETUP = [
    {"xm": "mov\tr26, r8", "a": "mova\tr8, #794", "s": "movs\tm2, r1"},
    {"xm": "mov\tr27, r9", "a": "mova\tr9, #874"},
    {"xm": "movxm\tm0, #4096"},
    {"xm": "movxm\tm1, #-12224"},
    {"xm": "movxm\tr4, #0x3db5"},
    {"xm": f"movxm\tls, #{NM}_loop"},
    {"xm": f"movxm\tle, #{NM}_lend"},
    {"alu": "add.nc\tlc, r0, #-1"},
]

def win(nn, lo, hi):
    res = [{} for _ in range(hi - lo)]
    for t in range(nn):
        for o, sl, op in TOKEN:
            c = II * t + o
            if lo <= c < hi:
                assert sl not in res[c - lo], (c, sl); res[c - lo][sl] = op
    return res

PRO = win(4, 0, II)
BODY = win(4, II, 2 * II)
EPI = win(2, 2 * II, 2 * II + 12) # cycles 26..37 of nn=2 == cycles II*nn .. II*nn+11 (last op at II*(nn-1)+24 = II*nn+11)!
EXIT = [] # fold ret lr into EPI[-6]!
EPI[-6]["c"] = "ret\tlr"
EPI[-2]["xm"] = "mov\tr8, r26"
EPI[-1]["xm"] = "mov\tr9, r27"

def bf(u32): return ((u32 + 0x7fff + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)
def fb(u16): return (u16.astype(np.uint32) << 16).view(np.float32)

def simulate(nn, tail_b=320):
    rng = np.random.default_rng(100 + nn); s = asmsim.Sim(mem_bytes=1 << 20)
    TQ, SIQ, KR = 0x10000, 0x20000, 0x30000
    stride_bf = (192 + tail_b) // 2; tqf = (rng.standard_normal((16, stride_bf)) * 0.7).astype(np.float32)
    tqb = bf(tqf.view(np.uint32))
    iqk = rng.uniform(0.5, 2.0, 32).astype(np.float32)
    s.mem[TQ // 4: TQ // 4 + tqb.size // 2] = tqb.reshape(-1).view(np.float32)
    s.mem[SIQ // 4: SIQ // 4 + 32] = iqk
    # Poison memory right after token nn-1 in TQ to PROVE zero out-of-bounds reads past token nn-1!
    if nn == 16: s.mem[(TQ + 16 * (192 + tail_b)) // 4: (TQ + 18 * (192 + tail_b)) // 4] = np.nan
    for r, v in (("p0", TQ), ("p1", TQ + 256), ("p2", SIQ), ("p3", SIQ + 64), ("p4", KR), ("p5", KR + 2048), ("r0", nn), ("r1", tail_b), ("r8", 111), ("r9", 222)):
        s.set(r, v, -10**6)
    orig = s.run_op
    def run_ext(tx, t):
        if tx.startswith("vconv.bf16.fp32"):
            d, src = [x.strip() for x in tx.split("\t", 1)[1].split(",")]
            v = s.get(src, t, t + 1); s.set(d, bf(v.view(np.uint32)), t + 4); return None
        if tx.startswith("vst.conv.bf16.fp32"):
            src, addr = [x.strip() for x in tx.split("\t", 1)[1].split(",", 1)]
            v = bf(s.get(src, t, t + 1).view(np.uint32))
            s.store(s.addr(addr, t), v.view(np.float32), t, align=64); return None
        if tx.startswith("vmul.f") and ", x" in tx:
            d, x, rsc, rcfg = [x.strip() for x in tx.split("\t", 1)[1].split(",")]
            assert s.get(rcfg, t, t + 1) == 874
            xv = fb(s.get(x, t + 1, t + 2)); sv = fb(np.uint16(s.get(rsc, t, t + 1) & 0xffff))
            s.set(d, asmsim.ftz32(xv * sv), t + 5); return None
        return orig(tx, t)
    s.run_op = run_ext; t = 0
    for d in SETUP + PRO: s.bundle(d, t); t += 1
    assert s.get("lc", t) == nn - 1
    for _ in range(nn - 1):
        for d in BODY: s.bundle(d, t); t += 1
    for d in EPI: s.bundle(d, t); t += 1
    s.flush(t + 10); assert s.get("r8", t) == 111 and s.get("r9", t) == 222
    kr_got = s.mem[KR // 4: KR // 4 + 4 * 64 * 16].view(np.uint16).reshape(4, 64, 32)
    QSC = fb(np.uint16(0x3db5))
    for tok in range(nn):
        for b in range(4):
            qf = fb(tqb[tok, b*32:(b+1)*32]); kf = fb(tqb[tok, 128+b*32:128+(b+1)*32])
            kw = bf(asmsim.ftz32(kf * iqk[16 + tok]).view(np.uint32))
            qr = fb(bf(asmsim.ftz32(qf * iqk[tok]).view(np.uint32)))
            qw = bf(asmsim.ftz32(qr * QSC).view(np.uint32))
            assert np.array_equal(kr_got[b, tok], kw), f"nn={nn} tok={tok} b={b} k"
            assert np.array_equal(kr_got[b, 32 + tok], qw), f"nn={nn} tok={tok} b={b} q"
    return t

def emit(fill):
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5", f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in asmsim.FILL[fill]]
    out += ["\t" + asmsim.text(d) for d in SETUP + PRO] + [f"{NM}_loop:"]
    for k, d in enumerate(BODY):
        if k == len(BODY) - 1: out.append(f"{NM}_lend:")
        out.append("\t" + asmsim.text(d, full=True))
    out += ["\t" + asmsim.text(d) for d in EPI]
    out += [f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"

if __name__ == "__main__":
    for tb in (320, 832):
        for nn in range(4, 17): cyc = simulate(nn, tb)
    print(f"{NM}: simulation 100% bit-exact for nn = 4..16; nn = 16: {cyc} cyc (vs 524 C++ cyc = -{524 - cyc} cyc/call!)")
    out_s = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "ingest_asm.s")
    probe = f"/tmp/ging_{os.getpid()}"; fill = 0
    for _ in range(4):
        txt = emit(fill); open(probe + ".s", "w").write(txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe + ".s", "-o", probe + ".o"], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe + ".o"], check=True, capture_output=True, text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = sy[f"{NM}_loop"] - sy[NM], sy[f"{NM}_lend"] - sy[NM]
        if off % 32 == 0 and lend % 32 == 0: break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0 and lend % 32 == 0
    open(out_s, "w").write("// Generated by gen_ingest_asm.py. Do not edit.\n" + txt)
    print(subprocess.run([f"{PEANO}/llvm-size", probe + ".o"], check=True, capture_output=True, text=True).stdout.strip())
    os.remove(probe + ".s"); os.remove(probe + ".o")
