#!/usr/bin/env python3
"""gen_conv_asm.py - hand-scheduled conv loops of conv1d (bf16 x bf16 -> fp32).

    struct ConvArgs { float *s0, *s1; const bf16 *w, *x0, *x1, *x2, *x3, *x4; };
    extern "C" void cv_conv2(const ConvArgs *a, int32_t n);                        // 2 rows, II = 8
    extern "C" void cv_conv4(const ConvArgs *a0, const ConvArgs *a1, int32_t n);   // 4 rows, II = 16 (single ZOL)

cv_conv4 computes 4 output rows (s0..s3, stride s1 - s0) in a single 16-cycle ZOL pass over n 32-channel blocks,
loading w0..w3 once in A-slot (Bank 2) and x0..x6 once in B-slot (Bank 1) with zero L1 bank conflicts.
Callee-saved p6, p7, r8 and modifier registers m0..m3 are preserved in caller-saved scalar registers (zero stack).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os
import sys

import asmgen  # noqa: E402
from asmgen import FILL, Kernel, assemble, save_cfg  # noqa: E402

II = 8
II4 = 16
N_SIM = 8
CFG = 874        # 0x36a: bf16 x bf16 -> fp32 config word of vmul.f / vmac.f
NAME = "cv_conv2"
NAME4 = "cv_conv4"

ARG_S0, ARG_S1, ARG_W, ARG_X = 0, 4, 8, 12   # x0..x4 at 12..28

PS0, PS1, PW = "p0", "p1", "p2"
PX = ["p3", "p4", "p5", "p6", "p7"]
WR = ["x0", "x1", "x2", "x3"]
XR = ["x4", "x5", "x6", "x7", "x8"]
YA, YB = "y6", "y7"

LOADS = [
    (-5, "a", "x", 0), (-4, "b", "w", 0), (-3, "a", "w", 1), (-2, "b", "x", 1), (-1, "b", "w", 2),
    (0, "a", "x", 2), (1, "b", "x", 3), (2, "a", "w", 3), (5, "b", "x", 4),
]
CHAINS = {"A": (0, YA, 0), "B": (4, YB, 1)}
STORES = {"A": 14, "B": 18}

# Single-ZOL 4-row schedule (II4 = 16): all w loads in A-slot (Bank 2), all x loads in B-slot (Bank 1).
LOADS4 = [
    (-5, "a", "x0", "p1", "#64", "w", 0),
    (-4, "b", "x4", "p2", "#64", "x", 0),
    (-3, "b", "x5", "p3", "#64", "x", 1),
    (-2, "b", "x6", "p4", "#64", "x", 2),
    (-1, "a", "x1", "p1", "#64", "w", 1),
    (-1, "b", "x7", "p5", "#64", "x", 3),
    ( 2, "b", "x4", "p6", "#64", "x", 4),
    ( 3, "a", "x2", "p1", "#64", "w", 2),
    ( 6, "b", "x5", "p7", "m2",  "x", 5),
    ( 7, "a", "x3", "p1", "#64", "w", 3),
    (10, "b", "x6", "p7", "m3",  "x", 6),
]
XREG4 = ["x4", "x5", "x6", "x7", "x4", "x5", "x6"]
WREG4 = ["x0", "x1", "x2", "x3"]
YACC4 = ["y4", "y5", "y6", "y7"]


def gen2():
    k = Kernel(NAME)
    tcfg = save_cfg(k, CFG, t=-8)
    k.op(-19, "xm", "mov\tr28, p6")
    k.op(-17, "xm", "mov\tr29, p7")
    k.restore.extend(["mov\tp6, r28", "mov\tp7, r29"])
    tp = {}
    for i, (reg, off) in enumerate([(PW, ARG_W)] + [(PX[j], ARG_X + 4 * j) for j in range(5)] + [(PS1, ARG_S1), (PS0, ARG_S0)]):
        t = -18 + i
        k.op(t, "a", f"lda\t{reg}, [p0, #{off}]")
        tp[reg] = k.swrite(t, reg)
    for i in range(N_SIM):
        B = II * i
        wtag, xtag = {}, {}
        for tau, slot, kind, idx in LOADS:
            t = B + tau
            reg, ptr, tagd = (WR[idx], PW, wtag) if kind == "w" else (XR[idx], PX[idx], xtag)
            k.op(t, slot, f"vld{slot}\t{reg}, [{ptr}], #64")
            tagd[idx] = k.vwrite(t, reg)
            if i == 0:
                k.sread(t, ptr, tp[ptr], f"pointer {ptr}")
        for ch, (t0, acc, r0) in CHAINS.items():
            prev = None
            for s in range(4):
                t = B + t0 + 3 * s
                xs, ws = XR[r0 + s], WR[s]
                if s == 0:
                    k.op(t, "v", f"vmul.f\t{acc}, {xs}, {ws}, r8")
                else:
                    k.op(t, "v", f"vmac.f\t{acc}, {acc}, {xs}, {ws}, r8")
                    k.vread(t, acc, "acc", prev, f"mac {ch}{s} trip {i}")
                k.vread(t, xs, "src", xtag[r0 + s], f"x row {r0 + s} for {ch}{s} trip {i}")
                k.vread(t, ws, "src", wtag[s], f"w {s} for {ch}{s} trip {i}")
                k.sread(t, "r8", tcfg, "cfg")
                prev = k.vwrite(t, acc)
            tst = B + STORES[ch]
            sp = PS0 if ch == "A" else PS1
            k.op(tst, "s", f"vst\t{acc}, [{sp}], #128")
            k.vread(tst, acc, "vst", prev, f"store {ch} trip {i}")
            if i == 0:
                k.sread(tst, sp, tp[sp], f"store ptr {sp}")
    k.check()
    return k, II


def emit_rt2(k, L, fill):
    ts = sorted(k.ops)
    s, n = asmgen.find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    K = N_SIM - n
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    k.op(s - 1, "xm", f"add.nc\tlc, r0, #-{K}")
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
    e0 = s + n * L
    tret = max(tend - 5, e0)
    for i, r in enumerate(k.restore):
        k.op(tret + 5 - i, "xm", r)
    k.op(tret, "c", "ret\tlr")
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))
    out += ["\t.p2align\t5",
            f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, K


def gen4():
    k = Kernel(NAME4)
    tcfg = save_cfg(k, CFG, t=-8)
    k.op(-31, "xm", "mov\tr28, p6")
    k.op(-30, "xm", "mov\tr29, p7")
    # lda rX -> scalar ALU needs 5 cycles on AIE4 (use lat=6 for safety margin)
    k.op(-31, "a",  "lda\tr4, [p0, #0]");  tr4 = k.swrite(-31, "r4", 6)
    k.op(-30, "a",  "lda\tr5, [p0, #4]");  tr5 = k.swrite(-30, "r5", 6)
    k.op(-29, "a",  "lda\tr2, [p1, #24]"); tr2 = k.swrite(-29, "r2", 6)
    k.op(-28, "a",  "lda\tr3, [p1, #28]"); tr3 = k.swrite(-28, "r3", 6)

    tp = {}
    k.op(-27, "a", "lda\tp7, [p1, #24]"); tp["p7"] = k.swrite(-27, "p7")
    k.op(-26, "a", "lda\tp1, [p0, #8]");  tp["p1"] = k.swrite(-26, "p1")
    k.op(-25, "a", "lda\tp2, [p0, #12]"); tp["p2"] = k.swrite(-25, "p2")
    k.op(-24, "a", "lda\tp3, [p0, #16]"); tp["p3"] = k.swrite(-24, "p3")
    k.op(-24, "xm", "sub\tr5, r5, r4");   k.sread(-24, "r4", tr4, "s0"); k.sread(-24, "r5", tr5, "s1")
    tr5d = k.swrite(-24, "r5", 1)

    k.op(-23, "a", "lda\tp4, [p0, #20]"); tp["p4"] = k.swrite(-23, "p4")
    k.op(-23, "xm", "mov\tm0, r5");       k.sread(-23, "r5", tr5d, "m0"); tm0 = k.swrite(-23, "m0", 6)

    k.op(-22, "a", "lda\tp5, [p0, #24]"); tp["p5"] = k.swrite(-22, "p5")
    k.op(-22, "xm", "sub\tr3, r3, r2");   k.sread(-22, "r2", tr2, "x5"); k.sread(-22, "r3", tr3, "x6")
    tr3d = k.swrite(-22, "r3", 1)

    k.op(-21, "a", "lda\tp6, [p0, #28]"); tp["p6"] = k.swrite(-21, "p6")
    k.op(-21, "xm", "mov\tm2, r3");       k.sread(-21, "r3", tr3d, "m2"); tm2 = k.swrite(-21, "m2", 6)

    k.op(-20, "a", "lda\tp0, [p0, #0]");  tp["p0"] = k.swrite(-20, "p0")
    k.op(-20, "xm", "movx\tr2, #64");     tr2_64 = k.swrite(-20, "r2", 1)

    k.op(-19, "xm", "sub\tr2, r2, r3");   k.sread(-19, "r2", tr2_64, "64"); k.sread(-19, "r3", tr3d, "dx")
    tr2_m3 = k.swrite(-19, "r2", 1)
    k.op(-18, "xm", "mov\tm3, r2");       k.sread(-18, "r2", tr2_m3, "m3"); tm3 = k.swrite(-18, "m3", 6)

    k.op(-17, "xm", "add\tr4, r5, r5");   k.sread(-17, "r5", tr5d, "2m0"); tr4_2 = k.swrite(-17, "r4", 1)
    k.op(-16, "xm", "add\tr4, r4, r5");   k.sread(-16, "r4", tr4_2, "2m0"); k.sread(-16, "r5", tr5d, "m0"); tr4_3 = k.swrite(-16, "r4", 1)
    k.op(-15, "xm", "movx\tr2, #128");    tr2_128 = k.swrite(-15, "r2", 1)
    k.op(-14, "xm", "sub\tr2, r2, r4");   k.sread(-14, "r2", tr2_128, "128"); k.sread(-14, "r4", tr4_3, "3m0"); tr2_m1 = k.swrite(-14, "r2", 1)
    k.op(-13, "xm", "mov\tm1, r2");       k.sread(-13, "r2", tr2_m1, "m1"); tm1 = k.swrite(-13, "m1", 6)
    mtags = {"m0": tm0, "m1": tm1, "m2": tm2, "m3": tm3}

    for i in range(N_SIM):
        B = II4 * i
        wtag, xtag = {}, {}
        for tau, slot, reg, ptr, mod, kind, idx in LOADS4:
            t = B + tau
            k.op(t, slot, f"vld{slot}\t{reg}, [{ptr}], {mod}")
            (wtag if kind == "w" else xtag)[idx] = k.vwrite(t, reg)
            if i == 0:
                k.sread(t, ptr, tp[ptr], f"ptr {ptr}")
                if mod in mtags:
                    k.sread(t, mod, mtags[mod], f"mod {mod}")
        for r in range(4):
            acc = YACC4[r]
            prev = None
            for s in range(4):
                t = B + r + 4 * s
                xs, ws = XREG4[r + s], WREG4[s]
                if s == 0:
                    k.op(t, "v", f"vmul.f\t{acc}, {xs}, {ws}, r8")
                else:
                    k.op(t, "v", f"vmac.f\t{acc}, {acc}, {xs}, {ws}, r8")
                    k.vread(t, acc, "acc", prev, f"mac r{r} s{s} trip {i}")
                k.vread(t, xs, "src", xtag[r + s], f"x{r + s} r{r} s{s} trip {i}")
                k.vread(t, ws, "src", wtag[s], f"w{s} r{r} s{s} trip {i}")
                k.sread(t, "r8", tcfg, "cfg")
                prev = k.vwrite(t, acc)
            tst = B + 17 + r
            ms = "m0" if r < 3 else "m1"
            k.op(tst, "s", f"vst\t{acc}, [p0], {ms}")
            k.vread(tst, acc, "vst", prev, f"vst r{r} trip {i}")
            if i == 0:
                k.sread(tst, "p0", tp["p0"], "p0")
                k.sread(tst, ms, mtags[ms], ms)
    k.check()
    return k, II4


def emit_rt4(k, L, fill):
    ts = sorted(k.ops)
    s, n = asmgen.find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    K = N_SIM - n
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    k.op(s - 3, "xm", f"add.nc\tlc, r0, #-{K}")
    ts = sorted(k.ops)
    tmin, tend = ts[0], ts[-1]
    e0 = s + n * L
    tret = max(tend - 5, e0)
    k.op(tret, "c", "ret\tlr")
    k.op(tret + 3, "xm", "mov\tp6, r28")
    k.op(tret + 4, "xm", "mov\tp7, r29")
    k.op(tret + 5, "xm", "mov\tr8, r26")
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
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))
    out += ["\t.p2align\t5",
            f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, K


def align_fn(gen_fn, emit_fn, name, probe):
    fill = 0
    for _ in range(3):
        k, L = gen_fn()
        lines, s, n, K = emit_fn(k, L, fill)
        syms = assemble("\t.text\n" + "\n".join(lines) + "\n", probe)
        off = syms[f"{name}_loop"] - syms[name]
        lend = syms[f"{name}_lend"] - syms[name]
        if off % 32 == 0 and lend % 32 == 0:
            return lines, s, n, K
        fill = (fill + 32 - off % 32) % 32
    raise SystemExit(f"{name} loop alignment failed")


def build(out_s, probe="/tmp/cv_asm_probe.o"):
    lines2, s2, n2, K2 = align_fn(gen2, emit_rt2, NAME, probe)
    lines4, s4, n4, K4 = align_fn(gen4, emit_rt4, NAME4, probe)
    with open(out_s, "w") as f:
        f.write("// Generated by gen_conv_asm.py. Do not edit.\n\t.text\n" + "\n".join(lines2 + lines4) + "\n")
    print(f"{NAME}: loop at {s2} (II={II}, lc=n-{K2}); {NAME4}: loop at {s4} (II={II4}, lc=n-{K4})")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "cv_conv2.s"))
