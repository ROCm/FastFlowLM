#!/usr/bin/env python3
"""gen_qnr_mx_asm.py -- hand-scheduled AIE4 asm leaves of qk_norm_rope_mx (qnr_mx.s).

C ABI:
  extern "C" void qnr_deq36_asm(bfloat16 *o /*p0*/, const uint8_t *mx /*p1*/,
                                int32_t pairs /*r0*/, int32_t step /*r1*/);
  extern "C" void qnr_put_mx33_asm(const bfloat16 *x /*p0*/, int32_t blocks /*r0*/,
                                   int32_t tlast_last /*r1*/);
  extern "C" void qnr_v_deq36_put_asm(const uint8_t *mx /*p0*/, int32_t heads /*r0*/,
                                      int32_t step /*r1*/, int32_t tlast_last /*r2*/);

1. qnr_deq36_asm: decodes `pairs` (even, >= 4) steps of 2 x 144-B MX36 pops (256 values) into bf16 `o`,
   stepping `mx += step` B and `o += 256` bf16 per step, at II = 8 cycles/pair (NB = 2 pairs = 16-cycle ZOL,
   100% V2 MMAC slot bound; identity matrix pre-staged in mxi_zb).
2. qnr_put_mx33_asm: streams `blocks` (multiple of 4, >= 8) 32-lane bf16 blocks from `x` onto `ms` as
   33-B MXINT8 blocks (crf2bconvebs = 2), at II = 2 cycles/block (NB = 4 blocks = 8-cycle ZOL), asserting
   TLAST = `tlast_last` on the final block.
3. qnr_v_deq36_put_asm: fused MX36 -> MX33 stream output for `heads` (>= 3) 256-lane V heads without L1
   bf16 round-trip, at II = 12 cycles/head (NB = 1 head = 12-cycle ZOL), asserting TLAST = `tlast_last`
   on the final block of the final head.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common"))
from asmgen import FILL, Kernel, assemble, find_loop  # noqa: E402

FULL8 = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"),
         ("x", "nopx"), ("m", "nopm"), ("v", "nopv"), ("v2", "nopv2")]


class K8(Kernel):
    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if not full:
            if not b:
                return "nop"
            if len(b) == 1 or ("xm" in b and len(b) <= 2) or ("c" in b and len(b) == 1):
                return " ;\t".join(b.values())
            return " ;\t".join(b.get(s, n) for s, n in FULL8)
        assert set(b) <= {"a", "b", "s", "x", "m", "v", "v2"}, f"{self.name}: loop bundle {t}: {b}"
        return " ;\t".join(b.get(s, n) for s, n in FULL8)


def halves(reg):
    return [f"x{2 * int(reg[1:])}", f"x{2 * int(reg[1:]) + 1}"] if reg[0] == "y" else [reg]


class WinChecker:
    def __init__(self):
        self.W, self.R, self.ntag = [], [], 0

    def w(self, t, reg, lat):
        tags = {}
        for h in halves(reg):
            self.ntag += 1
            self.W.append((h, t + lat[0], t + lat[1], t, self.ntag))
            tags[h] = self.ntag
        return tags

    def r(self, t, reg, rw, tags, what):
        for h in halves(reg):
            self.R.append((h, t + rw[0], t + rw[1], t, tags[h], what))

    def check(self, name):
        for reg, lo, hi, it, tag, what in self.R:
            mine = [x for x in self.W if x[4] == tag]
            assert len(mine) == 1 and mine[0][0] == reg, (name, what, reg)
            _, wl, wh, wi, _ = mine[0]
            assert wh <= lo, f"{name}: {what} @{it}: {reg} read [{lo},{hi}], write @{wi} lands [{wl},{wh}]"
            for o in self.W:
                if o[0] == reg and o[4] != tag:
                    assert o[2] < wl or o[1] > hi, (
                        f"{name}: WAR {what} @{it} [{lo},{hi}]: {reg} clobbered by write @{o[3]} [{o[1]},{o[2]}]")


def gen_deq36():
    """qnr_deq36_asm(o p0, mx p1, pairs r0, step r1): II=8, NB=2 (L=16), pairs % 2 == 0, pairs >= 4."""
    II, NB, NSIM = 8, 2, 10
    L = II * NB
    k = K8("qnr_deq36_asm")
    wc = WinChecker()

    tr0 = k.swrite(-20, "r0", 0)
    tr1 = k.swrite(-20, "r1", 0)
    k.op(-19, "xm", "mov\tr27, r8")
    k.op(-19, "a", "mova\tr8, #777")
    tcfg = k.swrite(-19, "r8", 1)
    k.op(-18, "a", "mova\tr3, #-144")
    tr3 = k.swrite(-18, "r3", 1)
    k.op(-17, "x", "add\tr3, r1, r3")
    k.sread(-17, "r1", tr1, "step")
    k.sread(-17, "r3", tr3, "m144")
    tr3b = k.swrite(-17, "r3", 1)
    k.op(-17, "a", "mova\tr2, #-1")
    tr2 = k.swrite(-17, "r2", 1)
    k.op(-16, "m", "mov\tm5, r3")
    k.sread(-16, "r3", tr3b, "step_rem")
    k.op(-16, "x", "lshl\tr1, r0, r2")
    k.sread(-16, "r0", tr0, "pairs")
    k.sread(-16, "r2", tr2, "sh1")
    k.op(-16, "a", "mova\tm0, #0")
    k.op(-15, "m", "mov\tp2, p0")
    k.op(-15, "a", "mova\tr4, #0")
    k.op(-14, "m", "mov\tp4, p1")
    k.op(-14, "a", "mova\tm4, #144")
    k.op(-12, "m", "vbcst.32\ty2, r4")
    k.op(-11, "s", "movs\tdn0, m0")
    k.op(-10, "s", "movs\tdj0, m0")
    k.op(-9, "s", "movs\tdc1, m0")
    k.op(-8, "m", "vmov\tcmal0, y2")
    k.op(-7, "m", "vmov\tcmah0, y2")
    k.restore.append("mov\tr8, r27")

    for u in range(NSIM):
        B = II * u
        dm4 = "dma4" if (u % 2 == 0) else "dma5"
        k.op(B + 0, "x", "movx\tr24, #0")
        k.op(B + 0, "m", "mov\tp0, p4")
        k.op(B + 1, "b", "vldb.fill\t[p0, lf0, r24]")
        k.op(B + 1, "a", "padda\t[p4], m4")
        k.op(B + 1, "s", "movs\tdc0, dc1")
        k.op(B + 2, "a", "vlda.pop.ebs8.2d\tmxi_y0, [p0, lf0, r24, d0]")
        tx0 = wc.w(B + 2, "y0", (5, 6))

        k.op(B + 2, "x", "movx\tr25, #0")
        k.op(B + 2, "m", "mov\tp1, p4")
        k.op(B + 3, "b", "vldb.fill\t[p1, lf1, r25]")
        k.op(B + 3, "a", "padda\t[p4], m5")
        k.op(B + 3, "s", "movs\tdc0, dc1")
        k.op(B + 4, "a", "vlda.pop.ebs8.2d\tmxi_y1, [p1, lf1, r25, d0]")
        tx1 = wc.w(B + 4, "y1", (5, 6))

        k.op(B + 8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r8")
        wc.r(B + 8, "x0", (1, 2), tx0, f"x0 {u}")
        k.sread(B + 8, "r8", tcfg, "cfg")
        k.op(B + 9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r8")
        wc.r(B + 9, "x1", (1, 2), tx0, f"x1 {u}")
        k.op(B + 10, "v2", "mmac.f\tdma3, dma0, mxi_x2, mxi_zb, r8")
        wc.r(B + 10, "x2", (1, 2), tx1, f"x2 {u}")
        k.op(B + 11, "v2", f"mmac.f\t{dm4}, dma0, mxi_x3, mxi_zb, r8")
        wc.r(B + 11, "x3", (1, 2), tx1, f"x3 {u}")

        k.op(B + 14, "s", "vst.conv.bf16.fp32\tdma1, [p2], #128")
        k.op(B + 15, "s", "vst.conv.bf16.fp32\tdma2, [p2], #128")
        k.op(B + 16, "s", "vst.conv.bf16.fp32\tdma3, [p2], #128")
        k.op(B + 18, "s", f"vst.conv.bf16.fp32\t{dm4}, [p2], #128")

    wc.check(k.name)
    k.check()
    return k, L, NSIM // NB, "r1"


def gen_put_mx33():
    """qnr_put_mx33_asm(x p0, blocks r0, tlast_last r1): II=2, NB=4 (L=8), blocks % 4 == 0, blocks >= 8."""
    II, NB, NSIM = 2, 4, 20
    L = II * NB
    k = K8("qnr_put_mx33_asm")
    wc = WinChecker()

    tr0 = k.swrite(-14, "r0", 0)
    tr1 = k.swrite(-14, "r1", 0)
    k.op(-12, "m", "mov\tr28, r1")
    k.sread(-12, "r1", tr1, "tlast")
    k.op(-12, "a", "mova\tr2, #-2")
    tr2 = k.swrite(-12, "r2", 1)
    k.op(-11, "x", "lshl\tr3, r0, r2")
    k.sread(-11, "r0", tr0, "blocks")
    k.sread(-11, "r2", tr2, "sh2")
    k.op(-10, "a", "mova\tr0, #0")
    k.op(-8, "xm", "movx\tcrf2bconvebs, #0x2")

    for i in range(NSIM):
        B = II * i
        yr = f"y{2 + (i % 4)}"
        k.op(B + 0, "a", f"vlda.conv.fp32.bf16\t{yr}, [p0], #64")
        ty = wc.w(B + 0, yr, (5, 6))
        if i < NSIM - 1:
            k.op(B + 7, "s", f"vmov.conv.mxint8.fp32\tms, {yr}, r0")
        else:
            k.op(B + 7, "s", f"vmov.conv.mxint8.fp32\tms, {yr}, r0, r28")
        wc.r(B + 7, yr, (0, 2), ty, f"put {i}")

    wc.check(k.name)
    k.check()
    return k, L, NSIM // NB, "r3"


def gen_v_deq36_put():
    """qnr_v_deq36_put_asm(mx p0, heads r0, step r1, tlast_last r2): II=12, NB=1 (L=12), heads >= 3."""
    II, NB, NSIM = 12, 1, 6
    L = II * NB
    k = K8("qnr_v_deq36_put_asm")
    wc = WinChecker()

    tr0 = k.swrite(-20, "r0", 0)
    tr1 = k.swrite(-20, "r1", 0)
    tr2 = k.swrite(-20, "r2", 0)
    k.op(-19, "xm", "mov\tr27, r8")
    k.op(-19, "a", "mova\tr8, #777")
    tcfg = k.swrite(-19, "r8", 1)
    k.op(-18, "m", "mov\tr28, r2")
    k.sread(-18, "r2", tr2, "tlast")
    k.op(-18, "a", "mova\tr4, #-144")
    tr4 = k.swrite(-18, "r4", 1)
    k.op(-17, "x", "add\tr4, r1, r4")
    k.sread(-17, "r1", tr1, "step")
    k.sread(-17, "r4", tr4, "m144")
    tr4b = k.swrite(-17, "r4", 1)
    k.op(-16, "m", "mov\tm5, r4")
    k.sread(-16, "r4", tr4b, "step_rem")
    k.op(-16, "a", "mova\tm0, #0")
    k.op(-16, "x", "or\tr3, r0, r0")
    k.sread(-16, "r0", tr0, "heads")
    k.op(-15, "a", "mova\tr0, #0")
    k.op(-14, "m", "mov\tp4, p0")
    k.op(-14, "a", "mova\tm4, #144")
    k.op(-12, "m", "vbcst.32\ty2, r0")
    k.op(-11, "s", "movs\tdn0, m0")
    k.op(-10, "s", "movs\tdj0, m0")
    k.op(-9, "s", "movs\tdc1, m0")
    k.op(-8, "m", "vmov\tcmal0, y2")
    k.op(-8, "x", "movx\tcrf2bconvebs, #0x2")
    k.op(-7, "m", "vmov\tcmah0, y2")
    k.restore.append("mov\tr8, r27")

    for u in range(NSIM):
        B = II * u
        k.op(B + 0, "x", "movx\tr24, #0")
        k.op(B + 0, "m", "mov\tp0, p4")
        k.op(B + 1, "b", "vldb.fill\t[p0, lf0, r24]")
        k.op(B + 1, "a", "padda\t[p4], m4")
        k.op(B + 1, "s", "movs\tdc0, dc1")
        k.op(B + 2, "a", "vlda.pop.ebs8.2d\tmxi_y0, [p0, lf0, r24, d0]")
        tx0 = wc.w(B + 2, "y0", (5, 6))

        k.op(B + 2, "x", "movx\tr25, #0")
        k.op(B + 2, "s", "movs\tp1, p4")
        k.op(B + 3, "b", "vldb.fill\t[p1, lf1, r25]")
        k.op(B + 3, "a", "padda\t[p4], m5")
        k.op(B + 3, "s", "movs\tdc0, dc1")
        k.op(B + 4, "a", "vlda.pop.ebs8.2d\tmxi_y1, [p1, lf1, r25, d0]")
        tx1 = wc.w(B + 4, "y1", (5, 6))

        k.op(B + 8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r8")
        wc.r(B + 8, "x0", (1, 2), tx0, f"x0 {u}")
        k.sread(B + 8, "r8", tcfg, "cfg")
        k.op(B + 9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r8")
        wc.r(B + 9, "x1", (1, 2), tx0, f"x1 {u}")
        k.op(B + 10, "v2", "mmac.f\tdma3, dma0, mxi_x2, mxi_zb, r8")
        wc.r(B + 10, "x2", (1, 2), tx1, f"x2 {u}")
        k.op(B + 11, "v2", "mmac.f\tdma4, dma0, mxi_x3, mxi_zb, r8")
        wc.r(B + 11, "x3", (1, 2), tx1, f"x3 {u}")

        # 8 blocks moved from cmal1..cmah4 into y2..y7 (never y0,y1 = mxi_y0,mxi_y1!) and put in strict order
        blks = [
            (14, 17, "y2", "cmal1"), (15, 18, "y3", "cmah1"),
            (16, 19, "y4", "cmal2"), (17, 20, "y5", "cmah2"),
            (18, 21, "y6", "cmal3"), (19, 22, "y7", "cmah3"),
            (20, 23, "y2", "cmal4"), (21, 24, "y3", "cmah4"),
        ]
        for bi, (tm, ts, yr, cma) in enumerate(blks):
            k.op(B + tm, "m", f"vmov\t{yr}, {cma}")
            ty = wc.w(B + tm, yr, (1, 2))
            if u == NSIM - 1 and bi == 7:
                k.op(B + ts, "s", f"vmov.conv.mxint8.fp32\tms, {yr}, r0, r28")
            else:
                k.op(B + ts, "s", f"vmov.conv.mxint8.fp32\tms, {yr}, r0")
            wc.r(B + ts, yr, (0, 1), ty, f"put {u}.{bi}")

    wc.check(k.name)
    k.check()
    return k, L, NSIM // NB, "r3"


def emit_rt(k, L, sim_trips, cnt_reg, fill):
    ts = sorted(k.ops)
    s, n = find_loop(k, 0, ts[-1] + 1, L)
    nm = k.name
    K = sim_trips - n
    k.op(-5, "xm", f"movxm\tls, #{nm}_loop")
    k.op(-4, "xm", f"movxm\tle, #{nm}_lend")
    assert s - 1 > -4
    k.op(-6, "xm", f"add.nc\tlc, {cnt_reg}, #-{K}")
    e0 = s + n * L
    ts = sorted(k.ops)
    tret = max(ts[-1] - 5, e0, *k.end_extra)
    while tret in k.ops:
        tret += 1
    for idx, r in enumerate(k.restore):
        td = tret + 5 - idx
        sl = "xm" if ("xm" not in k.ops.get(td, {}) and "x" not in k.ops.get(td, {}) and "m" not in k.ops.get(td, {})) else "m"
        k.op(td, sl, r)
    k.op(tret, "c", "ret\tlr")
    ts = sorted(k.ops)
    tmin, tend = ts[0], max(ts[-1], tret + 5)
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
    for t in range(e0, tend + 1):
        out.append("\t" + k.bundle(t))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, K


def build_all(out_s):
    gens = [gen_deq36, gen_put_mx33, gen_v_deq36_put]
    fills = [0] * len(gens)
    probe = f"/tmp/qnr_asm_probe_{os.getpid()}.o"
    for _ in range(6):
        text, info = ["\t.text"], []
        for idx, g in enumerate(gens):
            k, L, sim_trips, cnt_reg = g()
            lines, s, n, K = emit_rt(k, L, sim_trips, cnt_reg, fills[idx])
            text += lines
            info.append((k.name, s, n, L, K))
        txt = "\n".join(text) + "\n"
        syms = assemble(txt, probe)
        ok = True
        for idx, (nm, s, n, L, K) in enumerate(info):
            lo = syms[f"{nm}_loop"] - syms[nm]
            le = syms[f"{nm}_lend"] - syms[nm]
            if lo % 32 or le % 32:
                fills[idx] = (fills[idx] + (32 - lo % 32)) % 32
                ok = False
        if ok:
            break
    assert ok, "ZOL alignment failed"
    hdr = ["// Generated by gen_qnr_mx_asm.py. Do not edit."]
    for nm, s, n, L, K in info:
        hdr.append(f"// {nm}: loop @{s}, {n} sim trips x {L} cycles, lc = trips - {K}")
        print(f"{nm}: loop @{s}, {n} sim trips x {L} cycles, lc = trips - {K}, fill {fills}")
    with open(out_s, "w") as f:
        f.write("\n".join(hdr) + "\n" + txt)
    print(f"wrote {out_s}")


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "qnr_mx.s")
    build_all(out_path)
