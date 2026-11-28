"""gen_rcy_asm.py - hand-scheduled rc + r1y + MX put loop of conv1d_mxint8 (silu), II = 6 cycles a vector of 32 channels.
    extern "C" void rcy_put(const float *s, const float *d, int32_t n);   // n >= 6 vectors (lc = n - 5)
For each vector i (32 fp32 lanes): r0 = bits(RCP_MAGIC - bits(d)); c = 1 - d r0; q = c + c c; r = r0 + r0 q;
y = s r (fp32); put y on the core out stream as MXINT8 (crf2bconvebs = 2: 33 B a block). No bf16 step (2026-11-26). It replaces the Peano passes
rc, rc2 and r1y (the same instructions, operand order and config words, so the same bits; C form: comment on rcy_put in the kernel).
d is loaded 2 times (r0 is made again for r): that keeps the live registers at 7 of the 8 y registers.
Regenerate: PEANO_BIN=<peano>/bin python3 gen_rcy_asm.py rcy_put.s (the Makefile only assembles the .s).
Timing is checked with windows, not points (HW 2026-11-23): each multiplicand and the acc of vmsc/vmac/vmul may be read
at +1 or +2, vsub.32 may land at +1 or +2. Point models (a +2, b +1 and others) passed the checker and failed on HW
at II 6 and 12; this window model passed bit-exact. Writes: V ops and vldb +5; vsub.32 and vmov ms read at +0.
Slots: vsub.32 in M, vmov ms in S.
Schedule (vector i starts at B = 6 i; y1 = 1.0, x12 = RCP_MAGIC):
  b  0 vldb d -> y0     m  5, 6 vsub r0 -> x6, x7    v  7 vmsc c -> y2      b  8 vldb d -> y5
  v 11 vmac q -> y3     m 13,14 vsub r0 -> x4, x5    v 15 vmac r -> y4      b 16 vldb s -> y5
  v 20 vmul p -> y4     s 25 vmov.conv ms (y4)
HW rule (r1y_put, 2026-11-23): a vconv.bf16.fp32 1 cycle after a vmov.conv.mxint8 gives wrong mantissas. The
bf16 step (vconv.bf16 at 25, vconv.fp32 at 33, put at 34) was removed on 2026-11-26: no vconv is left.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asmgen  # noqa: E402
from asmgen import FILL, Kernel, assemble, save_cfg  # noqa: E402

II = 6
N_SIM_DEQ = 5    # deq: periods of 4 vectors simulated
N_SIM = 12       # vectors simulated to find the steady state (the runtime count is the argument r0)
CFG = 794        # 0x31a: fp32 config word of vmsc.f / vmac.f / vmul.f (Peano's pass_rc2 and r1y_put)
ONE_BITS, MAGIC_BITS = 0x3F800000, 0x7EF311C7
NAME = "rcy_put"
PS, PD1 = "p0", "p1"
# rcy_deq_put(s p0, d p1, nq r0, xs p2, xd p3): rcy_put of 4 nq vectors, and in the same loop (II 24 = 4 vectors) nq
# units of the MX36 row xs (144 B: 128 values) to bf16 at xd (identity MMAC in V2, the Peano reset -> fill -> pop
# pattern of deq_row, as gdn_prefill_mxint8 gen_deq_asm.py). d moves to y7 and p5: the pop writes mxi_y0 (x0, x1) and uses p1.
DEQ_NAME, DEQ_OFF, DEQ_CFG = "rcy_deq_put", 4, 777  # 777: the MMAC zeroes its acc
# cvt_deq_put (ACT_NONE): the same arguments and deq, but y = MX(s): vldb s at B, put at B + 7 (d is not read).
CVT_NAME = "cvt_deq_put"


def halves(reg):
    return [f"x{2 * int(reg[1:])}", f"x{2 * int(reg[1:]) + 1}"] if reg[0] == "y" else [reg]


class K2(Kernel):
    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if not full:
            return " ;\t".join(b.values()) if b else "nop"
        assert set(b) <= {"a", "b", "s", "x", "m", "v", "v2"}, f"{self.name}: loop bundle {t}: {b}"
        return " ;\t".join(b.get(s, n) for s, n in
                           [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"),
                            ("m", "nopm"), ("v", "nopv"), ("v2", "nopv2")])


# Window check: each read may happen anywhere in its window, each write may land anywhere in its window.
RW = {"src": (1, 2), "srcb": (1, 2), "acc": (1, 2), "m": (0, 0), "put": (0, 0)}


def gen(deq=False, cvt=False):
    k = K2(CVT_NAME if cvt else DEQ_NAME if deq else NAME)
    D0, PD2, nsim = ("y7", "p4", 4 * N_SIM_DEQ) if deq else ("y0", "p2", N_SIM)
    d0, d1 = halves(D0)
    PD1 = "p5" if deq else "p1"            # deq: p1 is the FIFO pointer (lf1 goes with p1)
    W, R = [], []                        # (reg, lo, hi, issue, tag) / (reg, lo, hi, issue, tag, what)

    def w(t, reg, lat=(5, 5)):
        tags = {}
        for h in halves(reg):
            k.ntag += 1
            W.append((h, t + lat[0], t + lat[1], t, k.ntag))
            tags[h] = k.ntag
        return tags

    def r(t, reg, kind, tags, what):
        for h in halves(reg):
            R.append((h, t + RW[kind][0], t + RW[kind][1], t, tags[h], what))

    k.op(-12, "xm", "mov\tr1, r0")          # n: r0 must be 0 for vmov.conv
    k.op(-11, "a", "mova\tr0, #0")
    k.op(-20, "xm", f"movxm\tr2, #{ONE_BITS}")
    k.op(-19, "v", "vbcst.32\ty1, r2")
    k.op(-18, "xm", f"movxm\tr3, #{MAGIC_BITS}")
    k.op(-17, "v", "vbcst.32\ty6, r3")
    k.op(-16, "xm", f"mov\t{PD2}, p1")
    one, magic = w(-19, "y1"), w(-17, "y6")
    tcfg = save_cfg(k, CFG, t=-8)            # xm -8, a -6
    k.op(-7, "xm", "movx\tcrf2bconvebs, #0x2")
    VS = (1, 2)
    for i in range(nsim if cvt else 0):
        B = II * i
        k.op(B, "b", f"vldb\ty5, [{PS}], #128")
        ts = w(B, "y5")
        k.op(B + 7, "s", "vmov.conv.mxint8.fp32\tms, y5, r0")   # +7: the S slot phase of rcy (deq uses S at +5)
        r(B + 7, "y5", "put", ts, f"out {i}")
    for i in range(0 if cvt else nsim):
        B = II * i
        # y0 d | y3 r0, q | y2 c, r0' | y5 d2, s | y4 r, p (out)
        k.op(B, "b", f"vldb\t{D0}, [{PD1}], #128")
        td = w(B, D0)
        k.op(B + 5, "m", f"vsub.32\tx6, x12, {d0}")
        r(B + 5, d0, "m", td, f"d lo {i}"); r(B + 5, "x12", "m", magic, "magic")
        tr0 = w(B + 5, "x6", VS)
        k.op(B + 6, "m", f"vsub.32\tx7, x12, {d1}")
        r(B + 6, d1, "m", td, f"d hi {i}"); r(B + 6, "x12", "m", magic, "magic")
        tr0.update(w(B + 6, "x7", VS))
        k.op(B + 7, "v", f"vmsc.f\ty2, y1, y3, {D0}, r8")       # c = 1 - r0 d
        r(B + 7, "y1", "acc", one, "one"); r(B + 7, "y3", "src", tr0, f"r0 a {i}")
        r(B + 7, D0, "srcb", td, f"d b {i}")
        k.sread(B + 7, "r8", tcfg, "cfg")
        tc = w(B + 7, "y2")
        k.op(B + 8, "b", f"vldb\ty5, [{PD2}], #128")
        td2 = w(B + 8, "y5")
        k.op(B + 11, "v", "vmac.f\ty3, y2, y2, y2, r8")      # q = c + c c
        r(B + 11, "y2", "acc", tc, f"c acc {i}"); r(B + 11, "y2", "src", tc, f"c a {i}")
        r(B + 11, "y2", "srcb", tc, f"c b {i}")
        tq = w(B + 11, "y3")
        k.op(B + 13, "m", "vsub.32\tx4, x12, x10")
        r(B + 13, "x10", "m", td2, f"d2 lo {i}"); r(B + 13, "x12", "m", magic, "magic")
        tr1 = w(B + 13, "x4", VS)
        k.op(B + 14, "m", "vsub.32\tx5, x12, x11")
        r(B + 14, "x11", "m", td2, f"d2 hi {i}"); r(B + 14, "x12", "m", magic, "magic")
        tr1.update(w(B + 14, "x5", VS))
        k.op(B + 15, "v", "vmac.f\ty4, y2, y3, y2, r8")      # r = r0 + q r0
        r(B + 15, "y2", "acc", tr1, f"r0 acc {i}"); r(B + 15, "y3", "src", tq, f"q a {i}")
        r(B + 15, "y2", "srcb", tr1, f"r0 b {i}")
        tr = w(B + 15, "y4")
        k.op(B + 16, "b", f"vldb\ty5, [{PS}], #128")
        ts = w(B + 16, "y5")
        k.op(B + 20, "v", "vmul.f\ty4, y5, y4, r8")          # p = s r
        r(B + 20, "y5", "src", ts, f"s a {i}"); r(B + 20, "y4", "srcb", tr, f"r b {i}")
        tp = w(B + 20, "y4")
        k.op(B + 25, "s", "vmov.conv.mxint8.fp32\tms, y4, r0")
        r(B + 25, "y4", "put", tp, f"out {i}")
    if deq:
        k.op(-26, "xm", "mov\tr27, r9")
        k.op(-22, "xm", f"mov\t{PD1}, p1")
        k.restore.append("mov\tr9, r27")
        k.op(-25, "a", f"mova\tr9, #{DEQ_CFG}")
        tcfg2 = k.swrite(-25, "r9", 1)
        k.op(-24, "a", "mova\tm4, #144")
        k.op(-23, "a", "mova\tm0, #0")
        k.op(-21, "s", "movs\tdn0, m0")
        k.op(-15, "s", "movs\tdj0, m0")
        k.op(-14, "s", "movs\tdc1, m0")
        for u in range(N_SIM_DEQ):
            A = 4 * II * u + DEQ_OFF
            k.op(A, "x", "movx\tr25, #0"); k.op(A, "m", "mov\tp1, p2")
            k.op(A + 1, "b", "vldb.fill\t[p1, lf1, r25]"); k.op(A + 1, "a", "padda\t[p2], m4")
            k.op(A + 1, "s", "movs\tdc0, dc1")
            k.op(A + 2, "a", "vlda.pop.ebs8.2d\tmxi_y0, [p1, lf1, r25, d0]")
            tx = w(A + 2, "y0", (5, 6))
            k.op(A + 8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r9")
            r(A + 8, "x0", "src", tx, f"mx lo {u}"); k.sread(A + 8, "r9", tcfg2, "cfg2")
            k.op(A + 9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r9")
            r(A + 9, "x1", "src", tx, f"mx hi {u}")
            k.op(A + 14, "s", "vst.conv.bf16.fp32\tdma1, [p3], #128")
            k.op(A + 16, "s", "vst.conv.bf16.fp32\tdma2, [p3], #128")
    for reg, lo, hi, it, tag, what in R:
        mine = [x for x in W if x[4] == tag]
        assert len(mine) == 1 and mine[0][0] == reg, (what, reg)
        _, wl, wh, wi, _ = mine[0]
        assert wh <= lo, f"{what} at {it}: {reg} read from {lo}, write issued {wi} lands up to {wh}"
        for o in W:
            if o[0] == reg and o[4] != tag:
                assert o[2] < wl or o[1] > hi, f"{what} at {it} [{lo},{hi}]: {reg} write issued {o[3]} lands [{o[1]},{o[2]}]"
    k.check()                                 # scalar reads (cfg)
    return k, 4 * II if deq else II


def emit_rt(k, L, fill):
    """asmgen.emit with a runtime trip count: the loop runs r1 - K times (r1 = the argument n)."""
    ts = sorted(k.ops)
    s, n = asmgen.find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    K = (N_SIM_DEQ if L > II else N_SIM) - n
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    assert s - 1 > -4
    k.op(s - 1, "xm" if "xm" not in k.ops.get(s - 1, {}) else "a", f"add.nc\tlc, r1, #-{K}")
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
        k.op(tret + 5 - i, "xm" if "xm" not in k.ops.get(tret + 5 - i, {}) else "a", r)
    k.op(tret, "c", "ret\tlr")
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, K


def build(out_s, deq=False, cvt=False, probe="/tmp/rcy_asm_probe.o"):
    fill, name = 0, CVT_NAME if cvt else DEQ_NAME if deq else NAME
    for _ in range(3):
        k, L = gen(deq, cvt)
        lines, s, n, K = emit_rt(k, L, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        syms = assemble(txt, probe)
        off = syms[f"{name}_loop"] - syms[name]
        lend = syms[f"{name}_lend"] - syms[name]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    else:
        raise SystemExit("loop alignment failed")
    with open(out_s, "w") as f:
        f.write("// Generated by gen_rcy_asm.py. Do not edit.\n" + txt)
    print(f"{name}: loop at cycle {s}, {n} simulated trips folded, lc = n - {K}, L = {L}")


if __name__ == "__main__":
    build("rcy_put.s")
    build("rcy_deq_put.s", deq=True)
    build("cvt_deq_put.s", deq=True, cvt=True)
