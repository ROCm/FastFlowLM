"""gen_rcy_asm.py - hand-scheduled rc + r1y + MX put loops of conv1d_mxint8.

  extern "C" void rcy_put(const float *s, const float *d, int32_t nq);
  extern "C" void rcy_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd);
  extern "C" void cvt_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd);

Each ZOL trip processes 1 unit = 4 vectors of 32 fp32 channels (128 channels):
  - rcy_put:     L = 21 cycles / 4 vectors (5.25 cycles/vector; lc = nq - 1, nq >= 2)
  - rcy_deq_put: L = 21 cycles / 4 vectors + 1 MX36->bf16 deq unit (5.25 cycles/vector; lc = nq - 1, nq >= 2)
  - cvt_deq_put: L = 10 cycles / 4 vectors + 1 MX36->bf16 deq unit (2.50 cycles/vector; lc = nq - 1, nq >= 2)

For each vector i (32 fp32 lanes): r0 = bits(RCP_MAGIC - bits(d)); c = 1 - r0 * d; q = c + c * c; r = r0 + q * r0;
p = s * r; vmov.conv.mxint8.fp32 ms, p, r0 (crf2bconvebs = 2: 33 B a block). Same instructions, operand order and
config words as the original II=6/24 loops, so bit-identical output on HW.
All 12 vector loads per 4-vector unit use 1024-bit vldb in B-slot, keeping A-slot dedicated to the MX36 FIFO pop
(vlda.pop.ebs8.2d mxi_y0) with y0, y1 (1.0f), and y6 (RCP_MAGIC) untouched and d2 converted to r0' in place.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os
import sys

import asmgen  # noqa: E402
from asmgen import FILL, Kernel, assemble, save_cfg  # noqa: E402

L_RCY = 21
L_CVT = 10
N_SIM = 6
CFG = 794        # 0x31a: fp32 config word of vmsc.f / vmac.f / vmul.f
DEQ_CFG = 777    # 0x309: MMAC zeroes its acc
ONE_BITS, MAGIC_BITS = 0x3F800000, 0x7EF311C7
NAME, DEQ_NAME, CVT_NAME = "rcy_put", "rcy_deq_put", "cvt_deq_put"

# 4-vector B-only 1024b schedule (L = 21): (td1, m0, tc, td2, m2, tq, tr, ts, tp, tput)
SCHED_RCY = [
    (0,  5,  7,  8,  13, 11, 15, 15, 19, 24),
    (3,  8,  10, 13, 18, 14, 20, 20, 24, 29),
    (5,  10, 12, 14, 20, 16, 22, 22, 26, 31),
    (10, 15, 17, 18, 23, 21, 25, 25, 29, 34),
]
# Register assignment (y2..y5, y7; y0 = mxi_y0, y1 = 1.0f, y6 = RCP_MAGIC):
# (d1, r0, c, q, d2r1, r, s, p)
REGS_RCY = [
    (2, 4, 3, 7, 2, 7, 5, 5),
    (3, 2, 4, 3, 4, 5, 4, 7),
    (4, 5, 7, 5, 2, 7, 5, 5),
    (3, 5, 7, 4, 3, 7, 5, 7),
]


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


# Window check: asmgen.py read stages (put/m +0, src +1, acc +2) with +4 early-clobber window on vldb and (1, 2) on vsub.32.
RW = {"src": (1, 1), "srcb": (1, 1), "acc": (2, 2), "m": (0, 0), "put": (0, 0)}


def gen(deq=False, cvt=False):
    k = K2(CVT_NAME if cvt else DEQ_NAME if deq else NAME)
    L = L_CVT if cvt else L_RCY
    PS = "p0"
    PD1 = "p5" if deq else "p1"
    PD2 = "p4" if deq else "p2"
    W, R = [], []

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

    k.op(-12, "xm", "mov\tr1, r0")
    k.op(-11, "a", "mova\tr0, #0")
    tcfg = save_cfg(k, CFG, t=-8)
    k.op(-7, "xm", "movx\tcrf2bconvebs, #0x2")

    if not cvt:
        k.op(-20, "xm", f"movxm\tr2, #{ONE_BITS}")
        k.op(-19, "v", "vbcst.32\ty1, r2")
        k.op(-18, "xm", f"movxm\tr3, #{MAGIC_BITS}")
        k.op(-17, "v", "vbcst.32\ty6, r3")
        k.op(-16, "xm", f"mov\t{PD2}, p1")
        one, magic = w(-19, "y1"), w(-17, "y6")

    if deq:
        k.op(-26, "xm", "mov\tr27, r9")
        if not cvt:
            k.op(-22, "xm", f"mov\t{PD1}, p1")
        k.restore.append("mov\tr9, r27")
        k.op(-25, "a", f"mova\tr9, #{DEQ_CFG}")
        tcfg2 = k.swrite(-25, "r9", 1)
        k.op(-24, "a", "mova\tm4, #144")
        k.op(-23, "a", "mova\tm0, #0")
        k.op(-21, "s", "movs\tdn0, m0")
        k.op(-15, "s", "movs\tdj0, m0")
        k.op(-14, "s", "movs\tdc1, m0")

    VS = (1, 2)
    VLD_LAT = (4, 5)
    if cvt:
        for u in range(N_SIM):
            B = L * u
            for i, (tb, tput, yr) in enumerate([(0, 5, "y2"), (2, 7, "y3"), (3, 8, "y4"), (4, 9, "y5")]):
                k.op(B + tb, "b", f"vldb\t{yr}, [{PS}], #128")
                ts = w(B + tb, yr, VLD_LAT)
                k.op(B + tput, "s", f"vmov.conv.mxint8.fp32\tms, {yr}, r0")
                r(B + tput, yr, "put", ts, f"cvt out {u}.{i}")
            A = B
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
    else:
        for u in range(N_SIM):
            B = L * u
            for i in range(4):
                td1, m0, tc, td2, m2, tq, tr, ts_off, tp, tput = SCHED_RCY[i]
                rd1, rr0, rc, rq, rd2r1, rr, rs, rp = [f"y{x}" for x in REGS_RCY[i]]
                d1_lo, d1_hi = halves(rd1)
                r0_lo, r0_hi = halves(rr0)
                d2_lo, d2_hi = halves(rd2r1)

                k.op(B + td1, "b", f"vldb\t{rd1}, [{PD1}], #128")
                td = w(B + td1, rd1, VLD_LAT)

                k.op(B + m0, "m", f"vsub.32\t{r0_lo}, x12, {d1_lo}")
                r(B + m0, d1_lo, "m", td, f"d lo {u}.{i}"); r(B + m0, "x12", "m", magic, "magic")
                tr0 = w(B + m0, r0_lo, VS)
                k.op(B + m0 + 1, "m", f"vsub.32\t{r0_hi}, x12, {d1_hi}")
                r(B + m0 + 1, d1_hi, "m", td, f"d hi {u}.{i}"); r(B + m0 + 1, "x12", "m", magic, "magic")
                tr0.update(w(B + m0 + 1, r0_hi, VS))

                k.op(B + tc, "v", f"vmsc.f\t{rc}, y1, {rr0}, {rd1}, r8")
                r(B + tc, "y1", "acc", one, "one"); r(B + tc, rr0, "src", tr0, f"r0 {u}.{i}")
                r(B + tc, rd1, "srcb", td, f"d1 {u}.{i}"); k.sread(B + tc, "r8", tcfg, "cfg")
                tc_w = w(B + tc, rc)

                k.op(B + td2, "b", f"vldb\t{rd2r1}, [{PD2}], #128")
                td2_w = w(B + td2, rd2r1, VLD_LAT)

                k.op(B + tq, "v", f"vmac.f\t{rq}, {rc}, {rc}, {rc}, r8")
                r(B + tq, rc, "acc", tc_w, f"c acc {u}.{i}"); r(B + tq, rc, "src", tc_w, f"c a {u}.{i}")
                r(B + tq, rc, "srcb", tc_w, f"c b {u}.{i}")
                tq_w = w(B + tq, rq)

                k.op(B + m2, "m", f"vsub.32\t{d2_lo}, x12, {d2_lo}")
                r(B + m2, d2_lo, "m", td2_w, f"d2 lo {u}.{i}"); r(B + m2, "x12", "m", magic, "magic")
                tr1 = w(B + m2, d2_lo, VS)
                k.op(B + m2 + 1, "m", f"vsub.32\t{d2_hi}, x12, {d2_hi}")
                r(B + m2 + 1, d2_hi, "m", td2_w, f"d2 hi {u}.{i}"); r(B + m2 + 1, "x12", "m", magic, "magic")
                tr1.update(w(B + m2 + 1, d2_hi, VS))

                k.op(B + tr, "v", f"vmac.f\t{rr}, {rd2r1}, {rq}, {rd2r1}, r8")
                r(B + tr, rd2r1, "acc", tr1, f"r1 acc {u}.{i}"); r(B + tr, rq, "src", tq_w, f"q {u}.{i}")
                r(B + tr, rd2r1, "srcb", tr1, f"r1 b {u}.{i}")
                tr_w = w(B + tr, rr)

                k.op(B + ts_off, "b", f"vldb\t{rs}, [{PS}], #128")
                ts_w = w(B + ts_off, rs, VLD_LAT)

                k.op(B + tp, "v", f"vmul.f\t{rp}, {rs}, {rr}, r8")
                r(B + tp, rs, "src", ts_w, f"s {u}.{i}"); r(B + tp, rr, "srcb", tr_w, f"r {u}.{i}")
                tp_w = w(B + tp, rp)

                k.op(B + tput, "s", f"vmov.conv.mxint8.fp32\tms, {rp}, r0")
                r(B + tput, rp, "put", tp_w, f"out {u}.{i}")

            if deq:
                A = B + 1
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
                k.op(A + 15, "s", "vst.conv.bf16.fp32\tdma2, [p3], #128")

    for reg, lo, hi, it, tag, what in R:
        mine = [x for x in W if x[4] == tag]
        assert len(mine) == 1 and mine[0][0] == reg, (what, reg)
        _, wl, wh, wi, _ = mine[0]
        assert wh <= lo, f"{what} at {it}: {reg} read from {lo}, write issued {wi} lands up to {wh}"
        for o in W:
            if o[0] == reg and o[4] != tag:
                assert o[2] < wl or o[1] > hi, f"{what} at {it} [{lo},{hi}]: {reg} write issued {o[3]} lands [{o[1]},{o[2]}]"
    k.check()
    return k, L


def emit_rt(k, L, fill):
    """asmgen.emit with a runtime trip count: the loop runs r1 - K times (r1 = the argument nq)."""
    ts = sorted(k.ops)
    s, n = asmgen.find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    K = N_SIM - n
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
    print(f"{name}: loop at cycle {s}, {n} simulated trips folded, lc = nq - {K}, L = {L}")


if __name__ == "__main__":
    d = os.path.dirname(os.path.abspath(__file__))
    build(os.path.join(d, "rcy_put.s"))
    build(os.path.join(d, "rcy_deq_put.s"), deq=True)
    build(os.path.join(d, "cvt_deq_put.s"), deq=True, cvt=True)
