# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_rcy_asm.py - hand-scheduled ZOL epilogue + MX33 dequant/stream loops for conv1d and conv1d_mxint8.

Generates (using only y0..y7 valid on AIE4 npu3):
  - rcy_bf16.s:    rcy_bf16(const float *s, const float *d, bf16 *y, int32_t npairs)
                   2*npairs fp32 vecs -> SiLU -> bf16 (L = 10 = 5.00 cyc/vec)
  - rcy_put.s:     rcy_put(const float *s, const float *d, int32_t nq)
                   4*nq fp32 vecs -> SiLU -> MX33 on MS0 (L = 21 = 5.25 cyc/vec)
                   + deq_mx33_row(bf16 *xd, const int8_t *xs, int32_t nq)
                   nq 132-B MX33 units (128 ch) -> bf16 (L = 5 = 1.25 cyc/vec, nq >= 4)
  - rcy_deq_put.s: rcy_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd)
                   4*nq fp32 vecs -> SiLU -> MX33 on MS0 + fused nq MX33->bf16 deq (L = 21 = 5.25 cyc/vec)
  - cvt_deq_put.s: cvt_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd)
                   4*nq fp32 vecs -> MX33 on MS0 + fused nq MX33->bf16 deq (L = 10 = 2.50 cyc/vec)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os

import asmgen  # noqa: E402
from asmgen import FILL, Kernel, assemble, save_cfg  # noqa: E402

CFG = 794        # 0x31a: fp32 config word of vmsc.f / vmac.f / vmul.f
DEQ_CFG = 777    # 0x309: MMAC zeroes its acc, E=127 identity eye -> exact fp32
ONE_BITS, MAGIC_BITS = 0x3F800000, 0x7EF311C7

L_RCY = 21
L_CVT = 10
N_SIM = 6

# 4-vector B-only 1024b schedule (L = 21) for MX33 MS0 + fused A-slot 132B vlda.pop deq:
SCHED_RCY4 = [
    (0,  5,  7,  8,  13, 11, 15, 15, 19, 24),
    (3,  8,  10, 13, 18, 14, 20, 20, 24, 29),
    (5,  10, 12, 14, 20, 16, 22, 22, 26, 31),
    (10, 15, 17, 18, 23, 21, 25, 25, 29, 34),
]
REGS_RCY4 = [
    (2, 4, 3, 7, 2, 7, 5, 5),
    (3, 2, 4, 3, 4, 5, 4, 7),
    (4, 5, 7, 5, 2, 7, 5, 5),
    (3, 5, 7, 4, 3, 7, 5, 7),
]

# 2-vector schedule (L = 10, 5.00 cyc/vec) for bf16 conv1d: A-slot loads s (Bank 0), B-slot loads d (Bank 3), S-slot writes y (Bank 3).
SCHED_RCY2 = [
    (4,  9,  11, 11, 16, 15, 19, 19, 23, 28),
    (9,  14, 16, 16, 21, 20, 24, 24, 28, 33),
]
REGS_RCY2 = [
    (7, 3, 5, 5, 0, 5, 0, 2),
    (7, 2, 5, 5, 1, 5, 1, 3),
]

FULL8 = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"),
         ("x", "nopx"), ("m", "nopm"), ("v", "nopv"), ("v2", "nopv2")]

RW = {"src": (1, 1), "srcb": (1, 1), "acc": (2, 2), "m": (0, 0), "put": (0, 0)}


def halves(reg):
    return [f"x{2 * int(reg[1:])}", f"x{2 * int(reg[1:]) + 1}"] if reg.startswith("y") else [reg]


class K8(Kernel):
    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if not full:
            return " ;\t".join(b.values()) if b else "nop"
        assert set(b) <= {"a", "b", "s", "x", "m", "v", "v2"}, f"{self.name}: loop bundle {t}: {b}"
        return " ;\t".join(b.get(s, n) for s, n in FULL8)


def check_windows(k, W, R):
    for reg, lo, hi, it, tag, what in R:
        mine = [x for x in W if x[4] == tag]
        assert len(mine) == 1 and mine[0][0] == reg, (what, reg)
        _, wl, wh, wi, _ = mine[0]
        assert wh <= lo, f"{k.name}: {what} at {it}: {reg} read from {lo}, write issued {wi} lands up to {wh}"
        for o in W:
            if o[0] == reg and o[4] != tag:
                assert o[2] < wl or o[1] > hi, (
                    f"{k.name}: {what} at {it} [{lo},{hi}]: {reg} write issued {o[3]} lands [{o[1]},{o[2]}]"
                )
    k.check()


def gen_rcy_bf16(n_sim=8):
    k = K8("rcy_bf16")
    L = 10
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

    k.op(-14, "xm", "mov\tr1, r0")
    k.op(-11, "xm", f"movxm\tr2, #{ONE_BITS}")
    k.op(-10, "v", "vbcst.32\ty4, r2")
    k.op(-9, "xm", f"movxm\tr3, #{MAGIC_BITS}")
    k.op(-8, "v", "vbcst.32\ty6, r3")
    tcfg = save_cfg(k, CFG, keep="r28", t=-21)
    k.op(-7, "xm", "mov\tp4, p1")
    one, magic = w(-10, "y4"), w(-8, "y6")

    VS, VLD_LAT = (1, 2), (4, 5)
    for u in range(n_sim):
        B = L * u
        for i in range(2):
            td1, m0, tc, td2, m2, tq, tr, ts_off, tp, tput = SCHED_RCY2[i]
            rd1, rr0, rc, rq, rd2r1, rr, rs, rp = [f"y{x}" for x in REGS_RCY2[i]]
            d1_lo, d1_hi = halves(rd1)
            r0_lo, r0_hi = halves(rr0)
            d2_lo, d2_hi = halves(rd2r1)

            k.op(B + td1, "b", f"vldb\t{rd1}, [p1], #128")
            td = w(B + td1, rd1, VLD_LAT)

            k.op(B + m0, "m", f"vsub.32\t{r0_lo}, x12, {d1_lo}")
            r(B + m0, d1_lo, "m", td, f"d lo {u}.{i}"); r(B + m0, "x12", "m", magic, "magic")
            tr0 = w(B + m0, r0_lo, VS)
            k.op(B + m0 + 1, "m", f"vsub.32\t{r0_hi}, x12, {d1_hi}")
            r(B + m0 + 1, d1_hi, "m", td, f"d hi {u}.{i}"); r(B + m0 + 1, "x12", "m", magic, "magic")
            tr0.update(w(B + m0 + 1, r0_hi, VS))

            k.op(B + tc, "v", f"vmsc.f\t{rc}, y4, {rr0}, {rd1}, r8")
            r(B + tc, "y4", "acc", one, "one"); r(B + tc, rr0, "src", tr0, f"r0 {u}.{i}")
            r(B + tc, rd1, "srcb", td, f"d1 {u}.{i}"); k.sread(B + tc, "r8", tcfg, "cfg")
            tc_w = w(B + tc, rc)

            k.op(B + td2, "b", f"vldb\t{rd2r1}, [p4], #128")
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

            k.op(B + ts_off, "a", f"vlda\t{rs}, [p0], #128")
            ts_w = w(B + ts_off, rs, VLD_LAT)

            k.op(B + tp, "v", f"vmul.f\t{rp}, {rs}, {rr}, r8")
            r(B + tp, rs, "src", ts_w, f"s {u}.{i}"); r(B + tp, rr, "srcb", tr_w, f"r {u}.{i}")
            tp_w = w(B + tp, rp)

            k.op(B + tput, "s", f"vst.conv.bf16.fp32\t{rp}, [p2], #64")
            r(B + tput, rp, "put", tp_w, f"vst {u}.{i}")

    check_windows(k, W, R)
    return k, L, n_sim


def gen_mx33(deq=False, cvt=False):
    name = "cvt_deq_put" if cvt else "rcy_deq_put" if deq else "rcy_put"
    k = K8(name)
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
        k.op(-24, "a", "mova\tm4, #132")
        k.op(-23, "a", "mova\tr6, #0")
        k.op(-21, "v", "vbcst.32\ty7, r6")
        k.op(-15, "m", "vmov\tcmal0, y7")
        k.op(-14, "m", "vmov\tcmah0, y7")

    VS, VLD_LAT = (1, 2), (4, 5)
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
            k.op(A + 2, "a", "vlda.pop\tmxi_y0, [p1, lf1, r25]")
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
                td1, m0, tc, td2, m2, tq, tr, ts_off, tp, tput = SCHED_RCY4[i]
                rd1, rr0, rc, rq, rd2r1, rr, rs, rp = [f"y{x}" for x in REGS_RCY4[i]]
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
                k.op(A + 2, "a", "vlda.pop\tmxi_y0, [p1, lf1, r25]")
                tx = w(A + 2, "y0", (5, 6))
                k.op(A + 8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r9")
                r(A + 8, "x0", "src", tx, f"mx lo {u}"); k.sread(A + 8, "r9", tcfg2, "cfg2")
                k.op(A + 9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r9")
                r(A + 9, "x1", "src", tx, f"mx hi {u}")
                k.op(A + 14, "s", "vst.conv.bf16.fp32\tdma1, [p3], #128")
                k.op(A + 15, "s", "vst.conv.bf16.fp32\tdma2, [p3], #128")

    check_windows(k, W, R)
    return k, L, N_SIM


def gen_deq_mx33_row(n_sim=8):
    """deq_mx33_row(bfloat16 *xd /*p0*/, const int8_t *xs /*p1*/, int32_t nq /*r0*/):
    nq 132-B MX33 units (128 ch each, nq >= 4) -> bf16 at L = 5 cycles/unit (1.25 cyc/vec)."""
    k = K8("deq_mx33_row")
    L = 5
    W, R = [], []

    def w(t, reg, lat):
        tags = {}
        for h in halves(reg):
            k.ntag += 1
            W.append((h, t + lat[0], t + lat[1], t, k.ntag))
            tags[h] = k.ntag
        return tags

    def r(t, reg, kind, tags, what):
        for h in halves(reg):
            R.append((h, t + RW[kind][0], t + RW[kind][1], t, tags[h], what))

    tcfg = save_cfg(k, DEQ_CFG, keep="r28", t=-16)
    k.op(-14, "xm", "mov\tr1, r0")
    k.op(-13, "a", "mova\tr6, #0")
    k.op(-12, "v", "vbcst.32\ty2, r6")
    k.op(-11, "a", "mova\tm4, #132")
    k.op(-8, "m", "mov\tp2, p1")
    k.op(-7, "m", "vmov\tcmal0, y2")
    k.op(-6, "m", "vmov\tcmah0, y2")

    for u in range(n_sim):
        B = L * u
        k.op(B + 0, "x", "movx\tr25, #0")
        k.op(B + 0, "m", "mov\tp1, p2")
        k.op(B + 1, "b", "vldb.fill\t[p1, lf1, r25]")
        k.op(B + 1, "a", "padda\t[p2], m4")
        k.op(B + 2, "a", "vlda.pop\tmxi_y0, [p1, lf1, r25]")
        tx = w(B + 2, "y0", (5, 6))
        k.op(B + 8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r8")
        r(B + 8, "x0", "src", tx, f"mx lo {u}"); k.sread(B + 8, "r8", tcfg, "deq_cfg")
        td1 = w(B + 8, "dma1", (5, 5))
        k.op(B + 9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r8")
        r(B + 9, "x1", "src", tx, f"mx hi {u}")
        td2 = w(B + 9, "dma2", (5, 5))
        k.op(B + 14, "s", "vst.conv.bf16.fp32\tdma1, [p0], #128")
        r(B + 14, "dma1", "put", td1, f"vst lo {u}")
        k.op(B + 16, "s", "vst.conv.bf16.fp32\tdma2, [p0], #128")
        r(B + 16, "dma2", "put", td2, f"vst hi {u}")

    check_windows(k, W, R)
    return k, L, n_sim


def emit_fn(k, L, n_sim, fill):
    ts = sorted(k.ops)
    s, n = asmgen.find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    K = n_sim - n
    assert s - 1 > -4
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    lc_slot = "xm" if ("xm" not in k.ops.get(s - 1, {}) and "x" not in k.ops.get(s - 1, {})
                        and "m" not in k.ops.get(s - 1, {})) else "a"
    assert lc_slot not in k.ops.get(s - 1, {}), f"{nm}: no slot for lc at {s - 1}: {k.ops.get(s - 1)}"
    k.op(s - 1, lc_slot, f"add.nc\tlc, r1, #-{K}")
    ts = sorted(k.ops)
    tmin, tend = ts[0], ts[-1] + 1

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
    tret = max(tend - 6, e0)
    for i, rst in enumerate(k.restore):
        tc = tret + 5 - i
        slot = "xm" if "xm" not in k.ops.get(tc, {}) else "a"
        k.op(tc, slot, rst)
    k.op(tret, "c", "ret\tlr")
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))

    out += [
        "\t.p2align\t5",
        f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
        f"\t.long\t{nm}", "\t.byte\t0", "",
    ]
    return out, s, n, K


def build_multi(out_s, make_fns, probe="/tmp/rcy_asm_probe.o"):
    fills = [0] * len(make_fns)
    for _ in range(6):
        all_lines = []
        meta = []
        for idx, fn in enumerate(make_fns):
            k, L, n_sim = fn()
            lines, s, n, K = emit_fn(k, L, n_sim, fills[idx])
            all_lines.extend(lines)
            meta.append((k.name, L, K))
        txt = "\t.text\n" + "\n".join(all_lines) + "\n"
        syms = assemble(txt, probe)
        ok = True
        for idx, (nm, L, K) in enumerate(meta):
            off = syms[f"{nm}_loop"] - syms[nm]
            lend = syms[f"{nm}_lend"] - syms[nm]
            assert lend - off == (L - 1) * 32, (nm, off, lend, L)
            if off % 32 != 0 or lend % 32 != 0:
                fills[idx] = (fills[idx] + 32 - off % 32) % 32
                ok = False
        if ok:
            with open(out_s, "w") as f:
                f.write("// Generated by gen_rcy_asm.py. Do not edit.\n" + txt)
            for idx, (nm, L, K) in enumerate(meta):
                off = syms[f"{nm}_loop"] - syms[nm]
                lend = syms[f"{nm}_lend"] - syms[nm]
                print(f"{nm} -> {os.path.basename(out_s)}: loop=0x{off:x}..0x{lend:x}, L={L}, lc=arg-{K}, fill={fills[idx]} B")
            return
    raise SystemExit(f"{out_s}: loop alignment failed")


if __name__ == "__main__":
    d = os.path.dirname(os.path.abspath(__file__))
    build_multi(os.path.join(d, "rcy_bf16.s"), [gen_rcy_bf16])
    build_multi(os.path.join(d, "rcy_put.s"), [lambda: gen_mx33(deq=False, cvt=False), gen_deq_mx33_row])
    build_multi(os.path.join(d, "rcy_deq_put.s"), [lambda: gen_mx33(deq=True, cvt=False)])
    build_multi(os.path.join(d, "cvt_deq_put.s"), [lambda: gen_mx33(deq=True, cvt=True)])
