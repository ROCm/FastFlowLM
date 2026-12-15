#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_rms_gated_mx_asm.py -- hand-scheduled AIE4 asm leaves of rms_gated_mxint8 (rms_gated_mx.s).

C ABI:
  extern "C" void rgm_deq_xz_asm(const int8_t *x /*p0*/, const int8_t *z /*p1*/,
                                 bfloat16 *xb /*p2*/, bfloat16 *zb /*p3*/, int32_t units /*r0*/);
  extern "C" void rgm_gate_asm(const bfloat16 *xb /*p0*/, const bfloat16 *zb /*p1*/,
                               const bfloat16 *wb /*p2*/, const float *sc /*p3*/, int32_t nvec /*r0*/);

1. rgm_deq_xz_asm: decodes `units` (>= 8, even) MX33 132-B units (128 values each) of x and z into bf16
   xb = x/2 and zb = z/2 using the pre-staged E=126 identity matrix in mxi_zb (exact: 7-bit int8 fits bf16).
   Modulo schedule at II = 8 cycles/unit (NB = 2 units = 16-cycle ZOL).

2. rgm_gate_asm: over `nvec` (multiple of 4, >= 24) 32-lane vectors at II = 5 cycles/vector (NB = 4 vectors =
   20-cycle ZOL, 80% V-slot utilization):
     xw  = fp32(xb[i] * wb[i])                (vmul.f bf16, cfg 874)
     zh  = fp32(zb[i])                        (vlda.conv.fp32.bf16)
     xz  = xw * zh                            (vmul.f fp32, cfg 794)
     tf  = fp32(vtanh(zh))                    (vtanh + vconv.fp32.bf16)
     q   = xz * sc[i]                         (vmul.f fp32 x scalar; sc = 2 / rms(x))
     yv  = q + q * tf                         (vmac.f fp32)
     stream MX33(yv) on MS0                   (vmov.conv.mxint8.fp32[.tlast] ms, yv, r0)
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
            if len(b) == 1 or "c" in b or "xm" in b:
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


def gen_deq_xz():
    """rgm_deq_xz_asm(x p0, z p1, xb p2, zb p3, units r0): II=8, NB=2 (L=16), units % 2 == 0, units >= 8."""
    II, NB, NSIM = 8, 2, 10
    L = II * NB
    k = K8("rgm_deq_xz_asm")
    wc = WinChecker()

    k.op(-18, "xm", "mov\tr27, r8")
    k.op(-18, "a", "mova\tr8, #777")
    tcfg = k.swrite(-18, "r8", 1)
    k.op(-17, "a", "mova\tr2, #-1")
    k.op(-15, "x", "lshl\tr1, r0, r2")
    k.op(-15, "m", "mov\tp4, p0")
    k.op(-15, "a", "mova\tr3, #0")
    k.op(-14, "m", "mov\tp5, p1")
    k.op(-14, "a", "mova\tm4, #132")
    k.op(-12, "m", "vbcst.32\ty2, r3")
    k.op(-8, "m", "vmov\tcmal0, y2")
    k.op(-7, "m", "vmov\tcmah0, y2")
    k.restore.append("mov\tr8, r27")

    for u in range(NSIM):
        B = II * u
        dm4 = "dma4" if (u % 2 == 0) else "dma5"
        k.op(B - 1, "m", "mov\tp0, p4")
        k.op(B + 0, "x", "movx\tr24, #0")
        k.op(B + 0, "a", "padda\t[p4], m4")
        k.op(B + 1, "b", "vldb.fill\t[p0, lf0, r24]")
        k.op(B + 1, "m", "mov\tp1, p5")
        k.op(B + 2, "a", "vlda.pop\tmxi_y0, [p0, lf0, r24]")
        tx = wc.w(B + 2, "y0", (5, 6))

        k.op(B + 2, "x", "movx\tr25, #0")
        k.op(B + 3, "a", "padda\t[p5], m4")
        k.op(B + 3, "b", "vldb.fill\t[p1, lf1, r25]")
        k.op(B + 4, "a", "vlda.pop\tmxi_y1, [p1, lf1, r25]")
        tz = wc.w(B + 4, "y1", (5, 6))

        k.op(B + 8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r8")
        wc.r(B + 8, "x0", (1, 2), tx, f"x0 {u}")
        k.sread(B + 8, "r8", tcfg, "cfg")
        k.op(B + 9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r8")
        wc.r(B + 9, "x1", (1, 2), tx, f"x1 {u}")
        k.op(B + 10, "v2", "mmac.f\tdma3, dma0, mxi_x2, mxi_zb, r8")
        wc.r(B + 10, "x2", (1, 2), tz, f"z0 {u}")
        k.op(B + 11, "v2", f"mmac.f\t{dm4}, dma0, mxi_x3, mxi_zb, r8")
        wc.r(B + 11, "x3", (1, 2), tz, f"z1 {u}")

        k.op(B + 14, "s", "vst.conv.bf16.fp32\tdma1, [p2], #128")
        k.op(B + 15, "s", "vst.conv.bf16.fp32\tdma2, [p2], #128")
        k.op(B + 16, "s", "vst.conv.bf16.fp32\tdma3, [p3], #128")
        k.op(B + 18, "s", f"vst.conv.bf16.fp32\t{dm4}, [p3], #128")

    wc.check(k.name)
    k.check()
    return k, L, NSIM // NB, "r1"


def gen_gate():
    """rgm_gate_asm(xb p0, zb p1, wb p2, sc p3, nvec r0): II=5, NB=4 (L=20), nvec % 4 == 0, nvec >= 24."""
    II, NB, NSIM = 5, 4, 24
    L = II * NB
    k = K8("rgm_gate_asm")
    wc = WinChecker()

    tr0_in = k.swrite(-16, "r0", 0)
    k.op(-15, "xm", "mov\tr27, r8")
    k.op(-15, "a", "mova\tr8, #874")
    tcfg8 = k.swrite(-15, "r8", 1)
    k.op(-14, "xm", "mov\tr28, r9")
    k.op(-14, "a", "mova\tr9, #794")
    tcfg9 = k.swrite(-14, "r9", 1)
    k.op(-13, "a", "mova\tr2, #-2")
    tr2 = k.swrite(-13, "r2", 1)
    k.op(-12, "x", "lshl\tr1, r0, r2")
    k.sread(-12, "r0", tr0_in, "nvec")
    k.sread(-12, "r2", tr2, "sh2")
    k.op(-10, "a", "mova\tr0, #0")
    k.op(-8, "xm", "movx\tcrf2bconvebs, #0x2")
    k.restore.extend(["mov\tr8, r27", "mov\tr9, r28"])

    ASG = {
        ("yv", 0): "y1", ("yv", 1): "y0", ("yv", 2): "y1", ("yv", 3): "y0",
        ("tf", 0): "y2", ("tf", 1): "y3", ("tf", 2): "y2", ("tf", 3): "y3",
        ("xz", 0): "y2", ("xz", 1): "y3", ("xz", 2): "y2", ("xz", 3): "y3",
        ("zh", 0): "y4", ("zh", 1): "y4", ("zh", 2): "y4", ("zh", 3): "y4",
        ("xw", 0): "y5", ("xw", 1): "y5", ("xw", 2): "y5", ("xw", 3): "y5",
        ("q",  0): "y6", ("q",  1): "y6", ("q",  2): "y6", ("q",  3): "y6",
        ("xx", 0): "x2", ("wx", 0): "x3", ("xx", 1): "x0", ("wx", 1): "x1",
        ("xx", 2): "x2", ("wx", 2): "x3", ("xx", 3): "x0", ("wx", 3): "x1",
        ("tb", 0): "x14", ("tb", 1): "x15", ("tb", 2): "x14", ("tb", 3): "x15",
    }

    for i in range(NSIM):
        B = II * i
        p = i % NB
        R = {v: ASG[(v, p)] for v in ("yv", "tf", "xz", "zh", "xw", "q", "xx", "wx", "tb")}
        rs = f"r{3 + p}"

        k.op(B + 0, "a", f"vlda\t{R['xx']}, [p0], #64")
        txx = wc.w(B + 0, R["xx"], (5, 5))
        k.op(B + 0, "b", f"vldb\t{R['wx']}, [p2], #64")
        twx = wc.w(B + 0, R["wx"], (5, 5))

        k.op(B + 4, "a", f"vlda.conv.fp32.bf16\t{R['zh']}, [p1], #64")
        tzh = wc.w(B + 4, R["zh"], (5, 6))

        k.op(B + 5, "v", f"vmul.f\t{R['xw']}, {R['xx']}, {R['wx']}, r8")
        wc.r(B + 5, R["xx"], (1, 2), txx, f"xw xx {i}")
        wc.r(B + 5, R["wx"], (1, 2), twx, f"xw wx {i}")
        k.sread(B + 5, "r8", tcfg8, "cfg8")
        txw = wc.w(B + 5, R["xw"], (5, 5))

        k.op(B + 8, "a", f"lda\t{rs}, [p3], #4")
        trs = k.swrite(B + 8, rs, 5)

        k.op(B + 11, "v", f"vmul.f\t{R['xz']}, {R['xw']}, {R['zh']}, r9")
        wc.r(B + 11, R["xw"], (1, 2), txw, f"xz xw {i}")
        wc.r(B + 11, R["zh"], (1, 2), tzh, f"xz zh {i}")
        k.sread(B + 11, "r9", tcfg9, "cfg9")
        txz = wc.w(B + 11, R["xz"], (5, 5))

        k.op(B + 12, "m", f"vtanh\t{R['tb']}, {R['zh']}")
        wc.r(B + 12, R["zh"], (-1, 1), tzh, f"th zh {i}")
        ttb = wc.w(B + 12, R["tb"], (1, 2))

        k.op(B + 17, "v", f"vmul.f\t{R['q']}, {R['xz']}, {rs}, r9")
        wc.r(B + 17, R["xz"], (1, 2), txz, f"q xz {i}")
        k.sread(B + 17, rs, trs, f"q rs {i}")
        tq = wc.w(B + 17, R["q"], (5, 5))

        k.op(B + 19, "m", f"vconv.fp32.bf16\t{R['tf']}, {R['tb']}")
        wc.r(B + 19, R["tb"], (0, 1), ttb, f"tf tb {i}")
        ttf = wc.w(B + 19, R["tf"], (1, 2))

        k.op(B + 23, "v", f"vmac.f\t{R['yv']}, {R['q']}, {R['q']}, {R['tf']}, r9")
        wc.r(B + 23, R["q"], (1, 2), tq, f"yv q {i}")
        wc.r(B + 23, R["tf"], (1, 2), ttf, f"yv tf {i}")
        tyv = wc.w(B + 23, R["yv"], (5, 5))

        mnem = "vmov.conv.mxint8.fp32.tlast" if i == NSIM - 1 else "vmov.conv.mxint8.fp32"
        k.op(B + 28, "s", f"{mnem}\tms, {R['yv']}, r0")
        wc.r(B + 28, R["yv"], (0, 1), tyv, f"put yv {i}")

    last_ms = II * (NSIM - 1) + 28
    k.end_extra = (last_ms + 1,)

    wc.check(k.name)
    k.check()
    return k, L, NSIM // NB, "r1"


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
    out += ["\t.p2align\t5", f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, K


def build_all(out_s):
    gens = [gen_deq_xz, gen_gate]
    fills = [0] * len(gens)
    probe = f"/tmp/rgm_asm_probe_{os.getpid()}.o"
    for _ in range(5):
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
    hdr = ["// Generated by gen_rms_gated_mx_asm.py. Do not edit."]
    for nm, s, n, L, K in info:
        hdr.append(f"// {nm}: loop @{s}, {n} sim trips x {L} cycles, lc = trips - {K}")
        print(f"{nm}: loop @{s}, {n} sim trips x {L} cycles, lc = trips - {K}, fill {fills}")
    with open(out_s, "w") as f:
        f.write("\n".join(hdr) + "\n" + txt)
    print(f"wrote {out_s}")


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "rms_gated_mx.s")
    build_all(out_path)
