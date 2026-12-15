#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_rms_gated_asm.py -- the gate loop of rms_gated as a modulo-scheduled asm leaf (rms_gated_gate.s).

    extern "C" void rg_gate_asm(bf16 *y, const bf16 *x, const bf16 *z, const bf16 *w, const float *s,
                                float *tab, int n);      p0 p1 p2 p3 p4 p5, r0

For each of n vectors of 32 values (i = 0 .. n-1):
    zf  = z[i] (fp32)
    e   = exp2(clamp(bias - zf log2e))          (VEXP2.fp32, bias folded in the clamp constants)
    d   = 1 + e,  r = 1 / d  (bit-trick seed + 2 Newton steps)
    y[i] = bf16(((x[i] w[i]) s[i]) zf r)
The math is that of gate_chunk() in rms_gated.cc (same operations, same order).

tab (a float array, 128-byte aligned, written by the C caller): 5 constant vectors (bias, hi, lo, magic,
one: 128 B each), then the spill ring of zf (n vectors of 128 B).

The loop is one iteration per II cycles (modulo schedule, one register assignment: no unrolling).
Every op has an offset; the generator places the n iterations on an absolute time line, checks every
register read against the exposed-pipeline model (asmgen.Kernel.check) and folds the steady state into
a zero-overhead loop. Latencies: vector load / vec op (vmul.f, vmac.f, vmsc.f, vadd.f) land at +5,
mv-slot ops (vmin, vmax, vexp2, vsub.32) at +1, lda at +4. A read sees the newest write that has landed.
Read time: put / vst +0, src +1, acc +2.

Run: python3 gen_rms_gated_asm.py [out.s]     (PEANO_BIN: the Peano bin dir)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asmgen import FILL, Kernel, find_loop  # noqa: E402

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
II = int(os.environ.get("RG_II", "14"))   # 14: right on HW (2026-11-11); 12 and 16 are WRONG (one read time of the model is off)
NREF = 14            # iterations on the time line (more than the stages of the pipeline)
NAME = "rg_gate_asm"
CFG_BF16, CFG_FP32, CFG_ADD = 874, 794, 0   # config words of vmul.f (bf16 x bf16), vmul.f (fp32), vadd.f
ONE_BF16 = 0x3f80
NEG_LOG2E = -0x404755c5                      # float32 -1.44269504 as movxm immediate
TAB_BIAS, TAB_HI, TAB_LO, TAB_MAGIC, TAB_ONE, TAB_RING = 0, 128, 256, 384, 512, 640

LAND = {"vld": 5, "vec": 5, "mv": 1, "lda": 4}   # result lands at issue + LAND
MPUT = os.environ.get("RG_MPUT", "mput")          # probe: "put" = the old model
READ = {"put": 0, "vst": 0, "src": 1, "acc": 2, "mput": -1}   # read at issue + READ
SLACK = int(os.environ.get("RG_SLACK", "1"))      # extra cycles on every mv -> consumer hop (not trusted yet)
ALIAS = int(os.environ.get("RG_ALIAS", "0"))      # 1: t2, e, d in the same register (Peano's pattern)


class Op:
    def __init__(self, name, unit, slots, texts, reads=(), writes=(), alap=False, minoff=0, deps=()):
        self.name, self.unit, self.slots, self.texts = name, unit, slots, texts   # slots: tuple of alternatives
        self.reads = list(reads)       # (value, kind)
        self.writes = list(writes)     # (value, half)  half: 'all', 'lo', 'hi'
        self.alap, self.minoff, self.deps = alap, minoff, list(deps)   # deps: (op name, min distance)
        self.t = None
        self.slot = None


OPS = []
CLS = {}   # value -> 'y' | 'x'
PROD = {}  # value -> [ops]


def op(name, unit, slots, texts, reads=(), writes=(), **kw):
    o = Op(name, unit, slots, texts, reads, writes, **kw)
    OPS.append(o)
    for w in o.writes:
        PROD.setdefault(w[0], []).append(o)
    return o


def wlat(o, v):
    """Landing latency of the write of value v by op o."""
    for w in o.writes:
        if w[0] == v and len(w) > 2:
            return w[2]
    return LAND[o.unit]


def wlat_min(o, v):
    """Earliest landing of the write of value v by op o (the register is guarded from then on)."""
    for w in o.writes:
        if w[0] == v and len(w) > 3:
            return w[3]
    return wlat(o, v)


def define():
    OPS.clear()
    CLS.clear()
    PROD.clear()
    for v in "zf bias t0 hi t1 lo t2 e d magic r0 c1 r1v c2 r2v xw xs zf2 q yv".split():
        CLS[v] = "y"
    for v in "zx xx wx".split():
        CLS[v] = "x"
    A, B, V, S, M = "a", "b", "v", "s", "m"
    ld = ((A,), (B,))
    op("LZ", "vld", ld, ["{ld}\t{zx}, [p2], #64"], [], [("zx", "all")])
    op("CZ", "vec", ((V,),), ["vmul.f\t{zf}, {zx}, r1, r8"], [("zx", "src")], [("zf", "all")])
    op("LBIAS", "vld", ld, [f"{{ld}}\t{{bias}}, [p5, #{TAB_BIAS}]"], [], [("bias", "all")], alap=True)
    op("TM", "vec", ((V,),), ["vmac.f\t{t0}, {bias}, {zf}, r2, r9"], [("bias", "acc"), ("zf", "src")],
       [("t0", "all")])
    op("STZF", "vst", ((S,),), ["vst\t{zf}, [p6], #128"], [("zf", "vst")], [])
    op("LHI", "vld", ld, [f"{{ld}}\t{{hi}}, [p5, #{TAB_HI}]"], [], [("hi", "all")], alap=True)
    op("MN", "mv", ((M,),), ["vmin_ge.fp32\t{t1}, r16, {t0}, {hi}"], [("t0", MPUT), ("hi", "put")],
       [("t1", "all")])
    op("LLO", "vld", ld, [f"{{ld}}\t{{lo}}, [p5, #{TAB_LO}]"], [], [("lo", "all")], alap=True)
    op("MX", "mv", ((M,),), ["vmax_lt.fp32\t{t2}, r16, {t1}, {lo}"], [("t1", "put"), ("lo", "put")],
       [("t2", "all")])
    # exp2 and the add in one bundle: the vadd reads the vexp2 result of the same bundle (as Peano does)
    # P2 (rowops probe): Peano puts the vadd one bundle AFTER the vexp2 it reads (conv1d pass_d prologue).
    ELAT = int(os.environ.get("RG_ELAT", "2"))
    op("EXP", "mv", ((M,),), ["vexp2.fp32\t{e}, {t2}"], [("t2", "put")], [("e", "all", ELAT, 1)])
    op("ADD", "vec", ((V,),), ["vadd.f\t{d}, {one}, {e}, r10"],
       [("one", "src"), ("one", "acc"), ("e", "src")], [("d", "all")])
    op("LMAGIC", "vld", ld, [f"{{ld}}\t{{magic}}, [p5, #{TAB_MAGIC}]"], [], [("magic", "all")], alap=True)
    # vsub.32 lands at +5: Peano puts the vmsc that reads its result exactly 4 cycles after it (pass B of the
    # split-loop test); the 4th element is the earliest landing we guard the register for.
    op("M1", "mv", ((M,),), ["vsub.32\t{r0_lo}, {magic_lo}, {d_lo}"], [("magic", "put"), ("d", MPUT)],
       [("r0", "lo", 2, 1)])
    op("M2", "mv", ((M,),), ["vsub.32\t{r0_hi}, {magic_hi}, {d_hi}"], [("magic", "put"), ("d", MPUT)],
       [("r0", "hi", 2, 1)])
    op("N1", "vec", ((V,),), ["vmsc.f\t{c1}, {one}, {d}, {r0}, r9"],
       [("one", "acc"), ("d", "src"), ("r0", "src")], [("c1", "all")])
    op("N2", "vec", ((V,),), ["vmac.f\t{r1v}, {r0}, {r0}, {c1}, r9"],
       [("r0", "acc"), ("r0", "src"), ("c1", "src")], [("r1v", "all")])
    # Newton: 1 - d r1 = (1 - d r0)^2 = c1^2, so the second step does not need d again
    op("N3", "vec", ((V,),), ["vmul.f\t{c2}, {c1}, {c1}, r9"], [("c1", "src")], [("c2", "all")])
    op("N4", "vec", ((V,),), ["vmac.f\t{r2v}, {r1v}, {r1v}, {c2}, r9"],
       [("r1v", "acc"), ("r1v", "src"), ("c2", "src")], [("r2v", "all")])
    dbg = os.environ.get("RG_DBG", "")   # debug variants: y = <value> instead of the result (bisect on HW)
    if dbg:
        v = {"zf2": "zf2", "xw": "xw", "r2v": "r2v", "q": "q", "xs": "xs"}[dbg]
        op("Y", "vec", ((V,),), [f"vmul.f\t{{yv}}, {{{v}}}, {{one}}, r9"],
           [("q", "src"), ("r2v", "src"), ("one", "src")] + ([] if v in ("q", "r2v") else [(v, "src")]),
           [("yv", "all")])
    else:
        op("Y", "vec", ((V,),), ["vmul.f\t{yv}, {q}, {r2v}, r9"], [("q", "src"), ("r2v", "src")],
           [("yv", "all")])
    op("STY", "vst", ((S,),), ["vst.conv.bf16.fp32\t{yv}, [p0], #64"], [("yv", "vst")], [])
    # the x w s z chain, placed as late as possible (it ends at Y)
    op("Q", "vec", ((V,),), ["vmul.f\t{q}, {xs}, {zf2}, r9"], [("xs", "src"), ("zf2", "src")], [("q", "all")],
       alap=True)
    op("XS", "vec", ((V,),), ["vmul.f\t{xs}, {xw}, r3, r9"], [("xw", "src")], [("xs", "all")], alap=True)
    op("XW", "vec", ((V,),), ["vmul.f\t{xw}, {xx}, {wx}, r8"], [("xx", "src"), ("wx", "src")], [("xw", "all")],
       alap=True)
    op("LX", "vld", ld, ["{ld}\t{xx}, [p1], #64"], [], [("xx", "all")], alap=True)
    op("LW", "vld", ld, ["{ld}\t{wx}, [p3], #64"], [], [("wx", "all")], alap=True)
    op("LS", "lda", (("a",),), ["lda\tr3, [p4], #4"], [], [], alap=True)
    op("LZF", "vld", ld, ["{ld}\t{zf2}, [p7], #128"], [], [("zf2", "all")], alap=True)


# ---------------------------------------------------------------- schedule
def landing(o):
    return o.t + LAND[o.unit]


def dep_lat(prod, value):
    """cycles from the issue of prod to the earliest consumer read (value landed): land time."""
    lat = wlat(prod, value)
    return lat + (SLACK if lat == 1 else 0)




def consumers(value):
    return [(o, kind) for o in OPS for v, kind in o.reads if v == value]


def producer_of(value, half=None):
    return PROD.get(value, [])


def schedule():
    by = {o.name: o for o in OPS}
    use = {s: [None] * II for s in "abvsm"}

    def free(o, t, slots):
        return all(use[s][t % II] is None for s in slots)

    def place(o, t):
        for alt in o.slots:
            if free(o, t, alt):
                for s in alt:
                    use[s][t % II] = o.name
                o.t, o.slot = t, alt
                return True
        return False

    def ready(o):
        t = o.minoff
        for v, kind in o.reads:
            for p in PROD.get(v, []):
                if p.t is None:
                    continue
                t = max(t, p.t + dep_lat(p, v) - READ[kind])
        for name, dist in o.deps:
            t = max(t, by[name].t + dist)
        return t

    forward = ["LZ", "CZ", "TM", "STZF", "MN", "MX", "EXP", "ADD", "M1", "M2", "N1", "N2", "N3", "N4", "Y", "STY"]
    for name in forward:
        o = by[name]
        t = ready(o)
        while not place(o, t):
            t += 1
    # ALAP ops: latest start with all consumers satisfied, searched downwards
    alap_order = ["Q", "XS", "XW", "LX", "LW", "LS", "LZF", "LBIAS", "LHI", "LLO", "LMAGIC"]
    for name in alap_order:
        o = by[name]
        dl = 10 ** 6
        for w in o.writes:
            v = w[0]
            for c, kind in consumers(v):
                if c.t is not None:
                    dl = min(dl, c.t + READ[kind] - dep_lat(o, v))
        if o.name == "LS":   # scalar r3: read by XS at issue
            dl = by["XS"].t - LAND["lda"]
        t = dl
        while not place(o, t):
            t -= 1
        assert o.t is not None
    # Y needs Q: check (Q was placed against Y.t)
    shift = -min(o.t for o in OPS)
    for o in OPS:
        o.t += shift
    # the free slot table is not used later


# ---------------------------------------------------------------- registers
def halves(reg):
    return [f"x{2 * int(reg[1:])}", f"x{2 * int(reg[1:]) + 1}"] if reg[0] == "y" else [reg]


def intervals():
    iv = {}
    for v, cls in CLS.items():
        ps = PROD[v]
        land = min(p.t + wlat_min(p, v) for p in ps)
        last = max(c.t + READ[kind] for c, kind in consumers(v))
        g0, g1 = (int(x) for x in os.environ.get("RG_GUARD", "0,0").split(","))   # probe: hold registers longer
        iv[v] = (land - g0, last + g1)
    if ALIAS:   # t2, e and d are one register: vexp2 yK, yK ; vadd.f yK, ONE, yK as Peano does
        a = [iv.pop("t2"), iv.pop("e"), iv["d"]]
        iv["d"] = (min(x[0] for x in a), max(x[1] for x in a))
    for o in sorted(OPS, key=lambda o: o.t):
        print(f"  {o.t:3d} {''.join(o.slot)} {o.name}", file=sys.stderr)
    bad = {v: (a, b) for v, (a, b) in iv.items() if b - a + 1 > II}
    assert not bad, f"values live longer than II {II}: {bad}"
    return iv


def allocate(iv):
    """value -> register; arcs mod II on the 16 x halves (y = two halves); y7 (x14, x15) holds ONE."""
    occ = [[False] * II for _ in range(16)]
    for h in (14, 15):
        occ[h] = [True] * II
    order = sorted(iv, key=lambda v: -(iv[v][1] - iv[v][0]))
    asg = {}

    def cells(v):
        a, b = iv[v]
        return [t % II for t in range(a, b + 1)]

    def fits(hs, v):
        return all(not occ[h][c] for h in hs for c in cells(v))

    def mark(hs, v, val):
        for h in hs:
            for c in cells(v):
                occ[h][c] = val

    def rec(i):
        if i == len(order):
            return True
        v = order[i]
        # A bf16 value (x) also reserves the whole y register: a 512-bit load may clobber the other half
        # (unverified, tried because the first HW runs lost lanes).
        cands = [[2 * k, 2 * k + 1] for k in range(7)]
        for hs in cands:
            if fits(hs, v):
                mark(hs, v, True)
                asg[v] = hs
                if rec(i + 1):
                    return True
                mark(hs, v, False)
        return False

    assert rec(0), "register allocation failed"
    return asg


def reg_name(hs, cls="y"):
    return f"y{hs[0] // 2}" if cls == "y" else f"x{hs[0]}"


# ---------------------------------------------------------------- the time line
def build_kernel():
    define()
    schedule()
    iv = intervals()
    resv = allocate(iv)
    if ALIAS:
        resv["t2"] = resv["e"] = resv["d"]
    asg = {v: ([h[0]] if CLS[v] == "x" else h) for v, h in resv.items()}   # the halves a value uses
    reg = {v: reg_name(h, CLS[v]) for v, h in resv.items()}
    reg["one"] = "y7"

    def text(o, k):
        out = {}
        for slot_i, tx in enumerate(o.texts):
            m = {"ld": "vlda" if o.slot == ("a",) else "vldb"}
            for v, r in reg.items():
                m[v] = r
                if r[0] == "y":
                    hs = halves(r)
                    m[v + "_lo"], m[v + "_hi"] = hs
            out[slot_i] = tx.format(**m)
        return out

    k = Kernel(NAME, lc_reg="r26")
    # ---- setup (negative cycles): config words, constants, pointers, ONE
    T0 = -14
    k.op(T0 + 0, "xm", "mov\tr27, r8")
    k.op(T0 + 0, "a", f"mova\tr8, #{CFG_BF16}")
    k.op(T0 + 1, "xm", "mov\tr28, r9")
    k.op(T0 + 1, "a", f"mova\tr9, #{CFG_FP32}")
    k.op(T0 + 2, "xm", "mov\tr29, r10")
    k.op(T0 + 2, "a", f"mova\tr10, #{CFG_ADD}")
    k.op(T0 + 3, "xm", "mov\tr30, p6")
    k.op(T0 + 4, "xm", "mov\tr31, p7")
    k.op(T0 + 5, "xm", f"movxm\tr1, #{ONE_BF16}")
    k.op(T0 + 7, "xm", f"movxm\tr2, #{NEG_LOG2E}")
    k.op(T0 + 9, "xm", "mov\tp6, p5")
    k.op(T0 + 10, "a", f"padda\t[p6], #{TAB_RING // 2}")
    k.op(T0 + 11, "a", f"padda\t[p6], #{TAB_RING // 2}")
    k.op(T0 + 12, "xm", "mov\tp7, p6")
    k.op(T0 + 8, "b", f"vldb\ty7, [p5, #{TAB_ONE}]")
    tag_one = k.vwrite(T0 + 8, "x14", 5), k.vwrite(T0 + 8, "x15", 5)
    tag_r1 = k.swrite(T0 + 5, "r1", 2)
    tag_r2 = k.swrite(T0 + 7, "r2", 2)
    tag_r8 = k.swrite(T0 + 0, "r8", 1)
    tag_r9 = k.swrite(T0 + 1, "r9", 1)
    tag_r10 = k.swrite(T0 + 2, "r10", 1)

    def write_tags(i, o, t0):
        tags = {}
        for w in o.writes:
            v, half = w[0], w[1]
            hs = asg[v]
            hlist = hs if half == "all" else ([hs[0]] if half == "lo" else [hs[1]])
            lat = wlat(o, v)
            tgs = {}
            for h in hlist:
                tgs[h] = k.vwrite(t0 + o.t, f"x{h}", lat)
            tags.setdefault(v, {}).update(tgs)
        return tags

    iters = []
    for i in range(NREF):
        t0 = i * II
        tags = {}
        for o in OPS:
            tx = text(o, k)
            for si, slot in enumerate(o.slot):
                k.op(t0 + o.t, slot, tx[si])
        for o in OPS:
            for v, tg in write_tags(i, o, t0).items():
                tags.setdefault(v, {}).update(tg)
        iters.append(tags)
        for o in OPS:
            for v, kind in o.reads:
                if v == "one":
                    for h in (14, 15):
                        k.vread(t0 + o.t, f"x{h}", kind, tag_one[h - 14], f"{o.name} one")
                    continue
                for h in asg[v]:
                    if o.name in ("M1", "M2"):
                        if v in ("magic", "d") and ((h % 2 == 0) != (o.name == "M1")):
                            continue   # vsub.32 lo / hi reads one half
                    if v not in tags or h not in tags[v]:
                        raise AssertionError(f"{o.name} reads {v} half {h}: no writer in the iteration")
                    k.vread(t0 + o.t, f"x{h}", kind, tags[v][h], f"{o.name} {v} it{i}")
        # scalars
        ls = next(o for o in OPS if o.name == "LS")
        k.sw.append(("r3", t0 + ls.t + LAND["lda"], t0 + ls.t, 1000 + i))
        for oname in ("XS",):
            o = next(x for x in OPS if x.name == oname)
            k.sr.append(("r3", t0 + o.t, t0 + o.t, 1000 + i, f"{oname} s it{i}"))
        for o in OPS:
            if o.unit == "vec":
                for rg, tg in (("r8", tag_r8), ("r9", tag_r9), ("r10", tag_r10)):
                    if rg in o.texts[0].replace(",", " ").split() or rg in (o.texts[0] + " ").replace(",", " ").split():
                        k.sread(t0 + o.t, rg, tg, f"{o.name} cfg")
                if "r1," in o.texts[0]:
                    k.sread(t0 + o.t, "r1", tag_r1, "r1")
                if "r2," in o.texts[0]:
                    k.sread(t0 + o.t, "r2", tag_r2, "r2")
    k.check()
    return k, II, iv, asg


# ---------------------------------------------------------------- emit
def assemble(text, obj="/tmp/rg_gate_probe.o"):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    r = subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[:2000])
    out = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True, capture_output=True, text=True).stdout
    return {l.split()[2]: int(l.split()[0], 16) for l in out.splitlines() if len(l.split()) == 3}


def probe_size(text):
    """Size in bytes of one bundle (assembled alone)."""
    syms = assemble("\t.text\n\t.p2align 5\nb0:\n\t" + text + "\nb1:\n\tnop\n", "/tmp/rg_gate_bundle.o")
    return syms["b1"] - syms["b0"]


def emit(k, L, fill, pad):
    """pad: {body index: extra nop slots text} appended to the bundle."""
    ts = sorted(k.ops)
    s0, n0 = find_loop(k, 0, ts[-1] + 1, L)
    nm = NAME
    # The last bundle of the loop body is a full 32-byte bundle (as Peano does): it needs no mv-slot op.
    # Rotate the loop start inside the steady state until it holds.
    for r in range(L):
        if set(k.ops.get(s0 + r + L - 1, {})) <= {"a", "b", "s", "v"}:
            break
    else:
        raise AssertionError("no loop rotation with a plain last bundle")
    s, n = s0 + r, n0 - (1 if r else 0)
    assert n >= 2
    trips_const = NREF - n
    k.op(1, "xm", f"movxm\tls, #{nm}_loop")
    k.op(3, "xm", f"movxm\tle, #{nm}_lend")
    k.op(s - 1, "xm", f"add.nc\tlc, r0, #-{trips_const}")
    ts = sorted(k.ops)
    tmin, tend = ts[0], ts[-1]
    # restores in the delay slots of ret
    e0 = s + n * L
    tret = max(tend - 5, e0)
    for i, r in enumerate(["mov\tr8, r27", "mov\tr9, r28", "mov\tr10, r29", "mov\tp6, r30", "mov\tp7, r31"]):
        k.op(tret + 1 + i, "xm", r)
    k.op(tret, "c", "ret\tlr")
    ts = sorted(k.ops)
    tend = ts[-1]
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}", "\t.p2align\t5", f"\t.type\t{nm},@function",
           f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(tmin, s):
        out.append("\t" + k.bundle(t))
    out.append(f"{nm}_loop:")
    for j, t in enumerate(range(s, s + L)):
        if j == L - 1:
            out.append(f"{nm}_lend:")
        out.append(f"{nm}_b{j}:")
        b = k.bundle(t, full=(j == L - 1))
        if j in pad:
            b += " ;\t" + pad[j]
        out.append("\t" + b)
    for t in range(e0, max(tend, tret + 5) + 1):
        out.append("\t" + k.bundle(t))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}", f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n


def build(out_s):
    best = None
    k, L, iv, asg = build_kernel()
    fill, pad = 0, {}
    for attempt in range(6):
        k, L, iv, asg = build_kernel()
        lines, s, n = emit(k, L, fill, pad)
        text = "\t.text\n" + "\n".join(lines) + "\n"
        syms = assemble(text)
        off = syms[f"{NAME}_loop"] - syms[NAME]
        body = syms[f"{NAME}_lend"] - syms[f"{NAME}_loop"]
        if off % 32:
            fill = (fill + 32 - off % 32) % 32
            continue
        if body % 32:
            sizes = [syms[f"{NAME}_b{j + 1}"] - syms[f"{NAME}_b{j}"] for j in range(L - 1)]
            need = (32 - body % 32) % 32
            # try one or two bundles with an extra nop slot
            cands = {}
            for j in range(L - 1):
                bj = k.bundle(s + j)
                for extra in ("nopxm", "nopa", "nopb", "nops", "nopv", "nopv2", "nop"):
                    if extra in bj:
                        continue
                    try:
                        sz = probe_size(bj + " ;\t" + extra)
                    except RuntimeError:
                        continue
                    if sz != sizes[j]:
                        cands.setdefault(j, []).append((sz - sizes[j], extra))
            found = None
            for j, lst in cands.items():
                for d, extra in lst:
                    if (d - need) % 32 == 0:
                        found = {j: extra}
                        break
                if found:
                    break
            if not found:
                js = sorted(cands)
                for a in js:
                    for b in js:
                        if a < b:
                            for da, ea in cands[a]:
                                for db, eb in cands[b]:
                                    if (da + db - need) % 32 == 0:
                                        found = {a: ea, b: eb}
                                        break
                                if found:
                                    break
                        if found:
                            break
                    if found:
                        break
            assert found, f"cannot align the loop end (body {body} B, need +{need} B); cands {cands}"
            pad = found
            continue
        break
    else:
        raise AssertionError("alignment did not converge")
    with open(out_s, "w") as f:
        f.write(f"// Generated by gen_rms_gated_asm.py. Do not edit.\n" + text)
    print(f"{NAME}: II {II}, loop at cycle {s}, {n} trips of {NREF} x {L} cycles, runtime trips = n_arg - {NREF - n}")
    for o in sorted(OPS, key=lambda o: o.t):
        print(f"  {o.t:3d} {o.slot} {o.name}")
    print("  registers:", {v: reg_name(h) for v, h in asg.items()})
    print("  intervals:", {v: iv[v] for v in iv})
    print("  loop body pad:", pad)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "rms_gated_gate.s")
