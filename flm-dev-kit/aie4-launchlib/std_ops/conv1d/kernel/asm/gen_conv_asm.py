#!/usr/bin/env python3
"""gen_conv_asm.py - hand-scheduled conv loop of conv1d (2 rows, 4 taps, bf16 x bf16 -> fp32), II = 8 cycles a trip.

    struct ConvArgs { float *s0, *s1; const bf16 *w, *x0, *x1, *x2, *x3, *x4; };
    extern "C" void cv_conv2(const ConvArgs *a, int n);

For n trips (n >= 12): s0[32 i + j] = sum_k w[i][k][j] x_k[32 i + j]            k = 0..3  (rows x0..x3)
                       s1[32 i + j] = sum_k w[i][k][j] x_{k+1}[32 i + j]
w is [n][4][32] bf16 (64 B a tap), the x rows are bf16, s0, s1 are fp32 (128 B a trip). The C loop it replaced
(Peano: 13 cycles a trip, HW 2026-11-10: bit for bit the same y hash as this asm):

    for (int i = 0; i < n; i++) {
      w0..w3 = load_v<32>(w + 0, 32, 64, 96); a1, a2, a3 = load_v<32>(x1, x2, x3);
      acc0 = mul(load_v<32>(x0), w0); acc0 = mac(acc0, a1, w1); acc0 = mac(acc0, a2, w2); acc0 = mac(acc0, a3, w3);
      store_v(s0, acc0);
      acc1 = mul(a1, w0); acc1 = mac(acc1, a2, w1); acc1 = mac(acc1, a3, w2); acc1 = mac(acc1, load_v<32>(x4), w3);
      store_v(s1, acc1);
      x0..x4 += 32; w += 128; s0 += 32; s1 += 32;
    }

Regenerate: PEANO_BIN=<peano>/bin python3 gen_conv_asm.py cv_conv2.s   (asmgen.py is a copy of the skill's
templates/asmgen.py; the Makefile (makefiles/op.mk) assembles and links kernel/asm/*.s, it does not run Python).
Timing rules used: aie4-peano-hand-asm skill section 2 (vector write lands +5; multiplicand read +1; accumulator
read +2; vst read +0). The check() of asmgen proves every read sees the write it wants.

Schedule (modulo, II = 8; one V op a cycle, the V slot is full): trip i starts at B = 8 i.

  V  tau 0 3 6 9   chain A: yA = x0 w0, += x1 w1, += x2 w2, += x3 w3        (reads of an accumulator: +3 apart)
  V  tau 4 7 10 13 chain B: yB = x1 w0, += x2 w1, += x3 w2, += x4 w3        (the residues mod 8 of both chains differ)
  S  tau 14, 18    vst yA, vst yB (the result lands 5 cycles after the last mac)

Every value of a chain is read at the cycle it lands, so one accumulator register a chain is enough (the check()
of asmgen proves it). The 9 loads are placed so that no register is overwritten before its last read and every
slot has at most 1 load a cycle (A and B slot), the w loads come in order of a walking pointer.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmgen  # noqa: E402
from asmgen import FILL, Kernel, assemble, save_cfg  # noqa: E402

II = 8
N_SIM = 8        # trips simulated to find the steady state (the runtime count is the argument r0)
CFG = 874        # 0x36a: bf16 x bf16 -> fp32 config word of vmul.f / vmac.f (from Peano's pass_conv2)
NAME = "cv_conv2"

# Argument struct: word offsets (bytes) of the pointers
ARG_S0, ARG_S1, ARG_W, ARG_X = 0, 4, 8, 12   # x0..x4 at 12, 16, 20, 24, 28

# pointer registers
PS0, PS1, PW = "p0", "p1", "p2"
PX = ["p3", "p4", "p5", "p6", "p7"]          # p6, p7 are callee-saved: the function saves them
# vector registers: w taps x0..x3, x rows x4..x8, accumulators y6 (x12, x13), y7 (x14, x15)
WR = ["x0", "x1", "x2", "x3"]
XR = ["x4", "x5", "x6", "x7", "x8"]
YA, YB = "y6", "y7"

# loads: (tau, slot, kind, index): w tap k or x row k
LOADS = [
    (-5, "a", "x", 0), (-4, "b", "w", 0), (-3, "a", "w", 1), (-2, "b", "x", 1), (-1, "b", "w", 2),
    (0, "a", "x", 2), (1, "b", "x", 3), (2, "a", "w", 3), (5, "b", "x", 4),
]
# V ops: (tau, chain, step): chain A rows x_k * w_k, chain B rows x_{k+1} * w_k
CHAINS = {"A": (0, YA, 0), "B": (4, YB, 1)}   # start tau, accumulator, first row
STORES = {"A": 14, "B": 18}


def gen():
    k = Kernel(NAME)
    tcfg = save_cfg(k, CFG, t=-8)
    # --- stack frame: p6, p7 are callee-saved (the pointers of the rows 3 and 4 live in them) ---
    k.op(-26, "xm", "paddxm\t[sp], #0x80")
    k.op(-25, "s", "st\tp7, [sp, #-124]")
    k.op(-24, "s", "st\tp6, [sp, #-128]")
    k.restore_ptr = ["lda\tp7, [sp, #-124]", "lda\tp6, [sp, #-128]"]
    # --- pointers from the argument struct (p0), the last one is p0 itself ---
    tp = {}
    for i, (reg, off) in enumerate([(PW, ARG_W)] + [(PX[j], ARG_X + 4 * j) for j in range(5)] + [(PS1, ARG_S1), (PS0, ARG_S0)]):
        t = -18 + i
        k.op(t, "a", f"lda\t{reg}, [p0, #{off}]")
        tp[reg] = k.swrite(t, reg)

    ntrip = N_SIM
    last_ptr_use = {}
    for i in range(ntrip):
        B = II * i
        wtag, xtag = {}, {}
        for tau, slot, kind, idx in LOADS:
            t = B + tau
            if kind == "w":
                reg, ptr, tagd = WR[idx], PW, wtag
                k.op(t, slot, f"vld{slot}\t{reg}, [{PW}], #64")
            else:
                reg, ptr, tagd = XR[idx], PX[idx], xtag
                k.op(t, slot, f"vld{slot}\t{reg}, [{PX[idx]}], #64")
            tagd[idx] = k.vwrite(t, reg)
            if i == 0:  # the pointer was loaded from the struct and must have landed
                k.sread(t, ptr, tp[ptr], f"pointer {ptr}")
            last_ptr_use[ptr] = t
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
    # --- restore p6, p7 (after the last load that uses them) ---
    t_end = max(k.ops)
    t_rest = max(last_ptr_use["p6"], last_ptr_use["p7"]) + 1
    k.op(t_rest, "a", k.restore_ptr[0])
    k.op(t_rest + 1, "a", k.restore_ptr[1])
    k.op(t_rest + 2, "xm", "paddxm\t[sp], #-0x80")
    assert t_rest + 6 <= t_end - 5 + 1, "restore must be done before the ret"
    # pointer register reads by loads after the pointer loads landed
    k.check()
    return k, II


def emit_rt(k, L, fill):
    """Like asmgen.emit, but the trip count of the loop is r0 - K (r0 = the argument n)."""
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
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t128", ""]
    return out, s, n, K


def build(out_s, probe="/tmp/cv_asm_probe.o"):
    fill = 0
    for _ in range(3):
        k, L = gen()
        lines, s, n, K = emit_rt(k, L, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        syms = assemble(txt, probe)
        off = syms[f"{NAME}_loop"] - syms[NAME]
        lend = syms[f"{NAME}_lend"] - syms[NAME]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    else:
        raise SystemExit("loop alignment failed")
    with open(out_s, "w") as f:
        f.write("// Generated by gen_conv_asm.py. Do not edit.\n" + txt)
    print(f"{NAME}: loop at cycle {s}, {n} simulated trips folded, lc = r0 - {K}, L = {L}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "conv_asm.s")
