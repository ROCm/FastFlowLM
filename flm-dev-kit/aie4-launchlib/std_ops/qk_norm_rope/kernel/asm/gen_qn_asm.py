#!/usr/bin/env python3
"""gen_qn_asm.py - the q head loop of qk_norm_rope_mxint8 (step 3 of norm_rope<Q_HEADS>) as a modulo-scheduled asm leaf.

    extern "C" void qn_heads_asm(bf16 *x /*p0*/, const bf16 *w /*p1*/, int8_t *mx /*p2*/, const float *inv /*p3*/,
                                 const bf16 *cs /*p4*/, int32_t pairs /*r0*/);   // heads = 2 pairs; HEAD_DIM 256, ROPE_DIM 64

For each head h (8 chunks of 32 values; x row, w = q_norm, r = inv[h]):
    n_i = bf16(fp32(x_i w_i) r)                     vmul.f (bf16, cfg 874), vmul.f (fp32 x scalar, cfg 794), vst.conv.bf16.fp32
    lo = bf16(n0 c - n1 s), hi = bf16(n1 c + n0 s)  vldb n0 / n1 (bf16), vmul.f / vmsc.f / vmac.f (cfg 874), vst.conv.bf16.fp32
    push MX36(fp32(lo)), MX36(fp32(hi)), MX36(fp32(n_i)) i = 2..7     vlda.conv.fp32.bf16, vst.push.288.conv.mxint8.fp32
The same operations and rounding as the C loop (stage1() / rope() of norm_rope), so the same bits. The bf16 values go
through the x row in L1 (in place, as in the C loop): memory holds the values that wait for their push, not registers.
c, s = cs[0..64). The fifo (p2, sf, r26, r0 = 0) starts empty (r26 = 0) and is flushed at the end.
Address streams (each post-increments, the generator simulates them): p0 x loads, p5 n stores, p4 n0 / n1 loads,
p6 lo / hi stores, p7 conv loads (m0 = 448). A random search places the ops (modulo II a head, NB heads a loop trip) and
gives the registers; a checker tests every register read against windows (src / acc read at +1..+2, V and load write
+5, vlda.conv +5..+7) and every L1 reload against MEMLAT cycles after its store.
HW rule (conv1d_mxint8 r1y_put): no bf16 conversion 1 or 2 cycles after a conv push (also kept for vst.conv).
Regenerate: python3 gen_qn_asm.py [qn_heads.s] [--seed S --tries N]   (the Makefile only assembles the .s)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asmgen import FILL, assemble  # noqa: E402

II = int(os.environ.get("QN_II", "24"))
NB = 2                      # heads a loop trip (register rotation)
L = NB * II
N_SIM = 16                  # heads on the time line
MEMLAT = int(os.environ.get("QN_MEMLAT", "8"))    # store -> load of the same L1 address, cycles
NAME = "qn_heads_asm"
CH = 8                      # chunks of 32 a head (HEAD_DIM 256)
HB = 512                    # bytes a head
LAND = {"ld": (5, 5), "v": (5, 5), "cf": (1, 2), "lda": (4, 4)}
READ = {"src": (1, 2), "acc": (1, 2), "st": (0, 1), "sc": (0, 1), "cf": (0, 0)}
XC, XS = "x14", "x15"       # cos, sin: constant
HAZ = tuple(int(v) for v in os.environ.get("QN_HAZ", "1,2").split(","))   # no conversion at push + HAZ
PTR = {"X": "p0", "SN": "p5", "LB": "p4", "SR": "p6", "C": "p7"}


class Op:
    def __init__(self, name, slots, fmt, writes, reads, mem=None):
        self.name, self.slots, self.fmt, self.writes, self.reads, self.mem = name, slots, fmt, writes, reads, mem
        self.t = self.slot = None


def ops_of_head():
    """name -> Op. writes: [(value, cls, land)], reads: [(value, kind)]; mem: (stream, chunk, post-inc text)."""
    o = {}

    def add(name, slots, fmt, writes, reads, mem=None):
        o[name] = Op(name, slots, fmt, writes, reads, mem)
    add("LR", "a", "lda\t{r}, [p3], #4", [("r", "r", "lda")], [])
    for i in range(CH):
        add(f"LX{i}", "ab", f"vld{{S}}\t{{X{i}}}, [p0], #64", [(f"X{i}", "x", "ld")], [], ("X", i))
        add(f"LW{i}", "ab", f"vld{{S}}\t{{W{i}}}, [p1, #{64 * i}]", [(f"W{i}", "x", "ld")], [])
        add(f"M1{i}", "v", f"vmul.f\t{{A{i}}}, {{X{i}}}, {{W{i}}}, r8", [(f"A{i}", "y", "v")],
            [(f"X{i}", "src"), (f"W{i}", "src")])
        add(f"M2{i}", "v", f"vmul.f\t{{N{i}}}, {{A{i}}}, {{r}}, r9", [(f"N{i}", "y", "v")], [(f"A{i}", "src"), ("r", "sc")])
        add(f"SN{i}", "s", f"vst.conv.bf16.fp32\t{{N{i}}}, [p5], #64", [], [(f"N{i}", "st")], ("SN", i))
        add(f"CL{i}", "ab", f"vld{{S}}\t{{D{i}}}, [p7], #64", [(f"D{i}", "x", "ld")], [], ("C", i))
        add(f"CF{i}", "m", f"vconv.fp32.bf16\t{{C{i}}}, {{D{i}}}", [(f"C{i}", "y", "cf")], [(f"D{i}", "cf")])
        add(f"PU{i}", "s", f"vst.push.288.conv.mxint8.fp32\t{{C{i}}}, r0, [p2, sf, r26]", [], [(f"C{i}", "st")])
    add("LB0", "ab", "vld{S}\t{B0}, [p4], #64", [("B0", "x", "ld")], [], ("LB", 0))
    add("LB1", "ab", "vld{S}\t{B1}, [p4], m0", [("B1", "x", "ld")], [], ("LB", 1))
    add("R1", "v", "vmul.f\t{L1}, {B0}, {c}, r8", [("L1", "y", "v")], [("B0", "src"), ("c", "src")])
    add("R3", "v", "vmul.f\t{H1}, {B1}, {c}, r8", [("H1", "y", "v")], [("B1", "src"), ("c", "src")])
    add("R2", "v", "vmsc.f\t{L2}, {L1}, {B1}, {s}, r8", [("L2", "y", "v")], [("L1", "acc"), ("B1", "src"), ("s", "src")])
    add("R4", "v", "vmac.f\t{H2}, {H1}, {B0}, {s}, r8", [("H2", "y", "v")], [("H1", "acc"), ("B0", "src"), ("s", "src")])
    add("SR0", "s", "vst.conv.bf16.fp32\t{L2}, [p6], #64", [], [("L2", "st")], ("SR", 0))
    add("SR1", "s", "vst.conv.bf16.fp32\t{H2}, [p6], m0", [], [("H2", "st")], ("SR", 1))
    return o


# memory order: (later op, earlier op, least distance)
MEMDEP = [(f"LB{i}", f"SN{i}", MEMLAT) for i in range(2)] + [(f"SR{i}", f"LB{i}", 1) for i in range(2)] + \
    [(f"CL{i}", f"SR{i}", MEMLAT) for i in range(2)] + [(f"CL{i}", f"SN{i}", MEMLAT) for i in range(2, CH)]
CONV = {"SR0", "SR1"} | {f"SN{i}" for i in range(CH)}


FAILS = {}


def fail(k):
    FAILS[k] = FAILS.get(k, 0) + 1
    return None


def schedule(rng):
    """One random modulo schedule (offsets in one head) or None."""
    o = ops_of_head()
    res = {}
    P = rng.randrange(II)                     # S slot: pushes at P .. P+7, conversions after P+9 (HAZ)
    SPUSH = {(P + k) % II for k in range(CH)}
    SCONV = {(P + k) % II for k in range(CH + max(HAZ), II)}

    def fits(name, t):
        if name.startswith("PU") and t % II not in SPUSH:
            return None
        if name in CONV and t % II not in SCONV:
            return None
        for s in o[name].slots:
            if (s, t % II) not in res:
                return s
        return None

    def haz_ok(name, t):
        if name in CONV:
            return all((t - o[p].t) % II not in HAZ for p in o if p.startswith("PU") and o[p].t is not None)
        if name.startswith("PU"):
            return all((o[c].t - t) % II not in HAZ for c in CONV if o[c].t is not None)
        return True

    def put(name, t):
        s = fits(name, t)
        res[(s, t % II)] = name
        o[name].t, o[name].slot = t, s

    def ready(name):
        t = -10**9
        for val, kind in o[name].reads:
            for p in o.values():
                if p.t is not None and any(w[0] == val for w in p.writes):
                    land = [w for w in p.writes if w[0] == val][0][2]
                    t = max(t, p.t + LAND[land][1] - READ[kind][0])
        for a, b, d in MEMDEP:
            if a == name and o[b].t is not None:
                t = max(t, o[b].t + d)
        return t

    def asap(name, t0):
        t = t0
        while fits(name, t) is None or not haz_ok(name, t):
            t += 1
        put(name, t)

    t = 0
    for i in range(CH):                       # M1 in chunk order (x loads post-increment)
        t = max(t + 1 if i else 0, rng.randint(0, II // 2) if i >= 2 else 0)
        while fits(f"M1{i}", t) is None:
            t += 1
        put(f"M1{i}", t)
        for kind in ("X", "W"):
            u = t - 4
            while fits(f"L{kind}{i}", u) is None:
                u -= 1
            put(f"L{kind}{i}", u)
    if o[f"M1{CH - 1}"].t - o["M10"].t >= II:
        return fail(3)
    for i in [0, 1] + rng.sample(range(2, CH), CH - 2):
        asap(f"M2{i}", ready(f"M2{i}"))
    tr = min(o[f"M2{i}"].t for i in range(CH)) - 4
    while fits("LR", tr) is None:
        tr -= 1
    put("LR", tr)
    if max(o[f"M2{i}"].t for i in range(CH)) - tr > L - 6:
        return fail(4)
    ts = -10**9
    for i in range(CH):                        # n stores: in chunk order
        asap(f"SN{i}", max(ready(f"SN{i}"), ts + 1))
        ts = o[f"SN{i}"].t
    if o[f"SN{CH - 1}"].t - o["SN0"].t >= II:
        return fail(5)
    asap("LB0", ready("LB0"))
    asap("LB1", max(ready("LB1"), o["LB0"].t + 1))
    for name in rng.sample(["R1", "R3"], 2) + rng.sample(["R2", "R4"], 2):
        asap(name, ready(name))
    asap("SR0", ready("SR0"))
    asap("SR1", max(ready("SR1"), o["SR0"].t + 1))
    # pushes in order; CF 2 before the push, the bf16 reload 5 before CF, as late as possible (reloads in order)
    tp, tc = -10**9, -10**9
    for i in range(CH):
        t = max(tp + 1, ready(f"CL{i}") + 7, tc + 8)
        while True:
            if fits(f"PU{i}", t) and haz_ok(f"PU{i}", t):
                cf = [u for u in range(t - 2, t - 4, -1) if fits(f"CF{i}", u)]
                if cf:
                    cl = [u for u in range(cf[0] - 5, max(ready(f"CL{i}"), tc + 1) - 1, -1) if fits(f"CL{i}", u)]
                    if cl:
                        break
            t += 1
            if t > 500:
                return fail(0)
        put(f"PU{i}", t)
        put(f"CF{i}", cf[0])
        put(f"CL{i}", cl[0])
        tp, tc = t, cl[0]
    if o[f"PU{CH - 1}"].t - o["PU0"].t >= II or o[f"CL{CH - 1}"].t - o["CL0"].t >= II:
        return fail(6)
    for i in range(1, CH):
        if o[f"LX{i}"].t <= o[f"LX{i - 1}"].t:
            return fail(1)
    if o[f"LX{CH - 1}"].t - o["LX0"].t >= II:
        return fail(7)
    return o


def arcs(o):
    a = {}
    for op in o.values():
        for val, cls, land in op.writes:
            a[val] = [cls, op.t + LAND[land][0], op.t + LAND[land][1]]
    for op in o.values():
        for val, kind in op.reads:
            if val in a:
                a[val][2] = max(a[val][2], op.t + READ[kind][1])
    return a


def allocate(o, rng):
    """Registers for (value, head % NB): circular arcs mod L."""
    a = arcs(o)
    items = []
    for val, (cls, t0, t1) in a.items():
        if t1 - t0 + 1 > L - 1:
            return None
        for p in range(NB):
            b = (t0 + II * p) // L * L          # arcs start in [0, L)
            items.append((val, p, cls, t0 + II * p - b, t1 + II * p - b))
    rng.shuffle(items)
    items.sort(key=lambda it: -(it[4] - it[3] + 1) * (2 if it[2] == "y" else 1))
    occ = {}

    def overlap(u, t0, t1):
        return any(not (t1 < s0 + k * L or t0 > s1 + k * L) for s0, s1 in occ.get(u, []) for k in (-1, 0, 1))
    reg = {}
    for val, p, cls, t0, t1 in items:
        if cls == "r":
            units = [[f"r{i}"] for i in range(1, 8)]
        elif cls == "x":
            units = [[f"x{i}"] for i in range(14)]
        else:
            units = [[f"x{2 * i}", f"x{2 * i + 1}"] for i in range(7)]
        rng.shuffle(units)
        for us in units:
            if not any(overlap(u, t0, t1) for u in us):
                for u in us:
                    occ.setdefault(u, []).append((t0, t1))
                reg[(val, p)] = us[0] if cls != "y" else f"y{int(us[0][1:]) // 2}"
                break
        else:
            return None
    return reg


def halves(r):
    return [f"x{2 * int(r[1:])}", f"x{2 * int(r[1:]) + 1}"] if r[0] == "y" else [r]


def timeline(o, reg):
    """All ops of N_SIM heads: t -> {slot: text}; checks registers, L1 order and address streams."""
    tl, W, R, mem = {}, [], [], []
    for h in range(N_SIM):
        B = II * h
        nm = {v: r for (v, p), r in reg.items() if p == h % NB}
        nm["c"], nm["s"] = XC, XS
        for op in o.values():
            t = B + op.t
            b = tl.setdefault(t, {})
            assert op.slot not in b, (t, op.slot, b, op.name)
            b[op.slot] = op.fmt.format(S=op.slot, **nm)
            for val, cls, land in op.writes:
                for u in halves(nm[val]):
                    W.append((u, t + LAND[land][0], t + LAND[land][1], (h, val), t))
            for val, kind in op.reads:
                for u in halves(nm[val]):
                    R.append((u, t + READ[kind][0], t + READ[kind][1], (h, val), t, op.name))
            if op.mem:
                mem.append((t, op.mem[0], h, op.mem[1], b[op.slot]))
    for u, lo, hi, key, it, what in R:
        if key[1] in ("c", "s"):
            continue
        mine = [w for w in W if w[3] == key and w[0] == u]
        assert len(mine) == 1, (what, key, u)
        assert mine[0][2] <= lo, f"{what} at {it}: {u} read from {lo}, {key} lands up to {mine[0][2]}"
        for w in W:
            if w[0] == u and w[3] != key:
                assert w[2] < mine[0][1] or w[1] > hi, f"{what} {key} at {it}: {u} [{lo},{hi}] hit by {w}"
    for s in PTR:                              # address streams: in order, one op a cycle, address = 512 h + 64 i
        ev = sorted((t, h, i, txt) for t, st, h, i, txt in mem if st == s)
        addr, tprev = 0, None
        for t, h, i, txt in ev:
            assert t != tprev, (s, t)
            assert addr == HB * h + 64 * i, (s, t, h, i, addr)
            addr += 448 if txt.endswith("m0") else 64
            tprev = t
    for h in range(N_SIM):                     # L1 order inside a head (the schedule is the same for every head)
        for a, b, d in MEMDEP:
            assert o[a].t - o[b].t >= d, (a, b, d)
    return tl


SETUP = [  # (t, slot, text) before the first head
    (-16, "b", f"vldb\t{XC}, [p4, #0]"), (-15, "b", f"vldb\t{XS}, [p4, #64]"),
    (-16, "xm", "mov\tr27, r8"), (-15, "xm", "mov\tr28, r9"), (-14, "xm", "mov\tr29, p6"), (-13, "xm", "mov\tr30, p7"),
    (-12, "xm", "mov\tr24, r0"), (-11, "xm", "movx\tcrf2bconvebs, #0x2"), (-10, "xm", "mov\tp4, p0"),
    (-9, "xm", "mov\tp5, p0"), (-8, "xm", "mov\tp6, p0"), (-7, "xm", "mov\tp7, p0"),
    (-14, "a", "mova\tr8, #874"), (-13, "a", "mova\tr9, #794"), (-12, "a", "mova\tr26, #0"), (-11, "a", "mova\tm0, #448"),
    (-10, "a", "mova\tr0, #0"),
]
RESTORE = ["mov\tr8, r27", "mov\tr9, r28", "mov\tp6, r29", "mov\tp7, r30"]
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]


def bundle(b, full):
    if not full:
        return " ;\t".join(b.values()) if b else "nop"
    assert set(b) <= {"a", "b", "s", "m", "v"}, b
    return " ;\t".join(b.get(s, n) for s, n in FULL)


def emit(tl, fill):
    tend = max(tl)
    blk = lambda s: [bundle(tl.get(t, {}), False) for t in range(s, s + L)]  # noqa: E731
    best = None
    for s in range(0, tend - 2 * L + 2):
        n = 1
        while s + (n + 1) * L <= tend + 1 and blk(s + n * L) == blk(s):
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    s, n = best
    K = N_SIM // NB - n                       # runtime trips = pairs - K
    tl = {t: dict(b) for t, b in tl.items()}
    for t, slot, text in SETUP + [(-6, "xm", f"movxm\tls, #{NAME}_loop"), (-5, "xm", f"movxm\tle, #{NAME}_lend")]:
        b = tl.setdefault(t, {})
        assert slot not in b, (t, slot, b)
        b[slot] = text
    assert s - 1 > -5 and min(t for t in tl if t >= 0) >= 0
    b = tl.setdefault(s - 1, {})
    assert "xm" not in b and "m" not in b, b
    b["xm"] = f"add.nc\tlc, r24, #-{K}"
    lastpush = max(t for t, b in tl.items() if any("vst.push" in x for x in b.values()))
    e0 = s + n * L
    tfl = lastpush + int(os.environ.get("QN_FLUSHD", "4"))   # flush distance after the last push
    assert "s" not in tl.get(tfl, {})
    tl.setdefault(tfl, {})["s"] = "vst.flush\t[p2, sf, r26]"
    tret = max(max(tl) - 5 + 1, e0)
    tl.setdefault(tret, {})["c"] = "ret\tlr"
    for i, r in enumerate(RESTORE):
        b = tl.setdefault(tret + 5 - i, {})
        assert "xm" not in b and "m" not in b, b
        b["xm"] = r
    out = [f"\t.section\t.text.{NAME},\"ax\",@progbits", f"\t.globl\t{NAME}", "\t.p2align\t5",
           f"\t.type\t{NAME},@function", f"{NAME}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(min(tl), s):
        out.append("\t" + bundle(tl.get(t, {}), False))
    out.append(f"{NAME}_loop:")
    for t in range(s, s + L):
        if t == s + L - 1:
            out.append(f"{NAME}_lend:")
        out.append("\t" + bundle(tl.get(t, {}), True))
    for t in range(e0, tret + 6):
        out.append("\t" + bundle(tl.get(t, {}), False))
    out += [f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}", f"\t.long\t{NAME}", "\t.byte\t0", ""]
    return out, s, n, K


def search(seed, tries):
    rng = random.Random(seed)
    best = None
    for _ in range(tries):
        o = schedule(rng)
        if o is None:
            continue
        span = max(op.t for op in o.values()) - min(op.t for op in o.values())
        if best is not None and span >= best[0]:
            continue
        for _k in range(20):
            reg = allocate(o, rng)
            if reg is not None:
                best = (span, o, reg)
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "qn_heads.s"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tries", type=int, default=3000)
    a = ap.parse_args()
    if II == 24:                               # the hand schedule; the search finds none that fits the registers
        o = hand(HAND24)
        rng = random.Random(a.seed)
        reg = next(r for r in (allocate(o, rng) for _ in range(1000)) if r)
        span = max(op.t for op in o.values()) - min(op.t for op in o.values())
    else:
        best = search(a.seed, a.tries)
        assert best, f"no schedule at II {II}"
        span, o, reg = best
    tl = timeline(o, reg)
    fill = 0
    for _ in range(4):
        lines, s, n, K = emit(tl, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        syms = assemble(txt, f"/tmp/qn_asm_probe_{os.getpid()}.o")
        lo, le = syms[f"{NAME}_loop"] - syms[NAME], syms[f"{NAME}_lend"] - syms[NAME]
        if lo % 32 == 0 and le % 32 == 0:
            break
        fill = (fill + 32 - lo % 32) % 32
    else:
        raise SystemExit("no ZOL alignment")
    hdr = [f"// Generated by gen_qn_asm.py --seed {a.seed} --tries {a.tries} (II {II}, NB {NB}, MEMLAT {MEMLAT}). Do not edit.",
           f"// span {span}, loop at {s}, {n} trips folded, lc = pairs - {K} (pairs >= {K + 1})",
           "// " + " ".join(f"{k}@{o[k].t}" for k in sorted(o, key=lambda k: o[k].t))]
    with open(a.out, "w") as f:
        f.write("\n".join(hdr) + "\n" + txt)
    print(f"wrote {a.out}: II {II} span {span} loop @{s} trips {n} K {K} fill {fill}")



def peak(o):
    """Most x units live at one cycle (steady state)."""
    live = [0] * II
    for cls, t0, t1 in arcs(o).values():
        if cls == "r":
            continue
        for t in range(t0, t1 + 1):
            live[t % II] += 2 if cls == "y" else 1
    return max(live)


# Hand schedule at II 24 (head-local cycles). V: M1 0..3, 8..11; M2 = M1 + 4; rope 40 41 44 45 (16 17 20 21).
# S: n stores 9..12, 17..20; rope stores 49 50 (1 2); pushes 69 70 75..78 85 86 (21 22 3..6 13 14): no store at push + 1, + 2.
HAND24 = {"LR": 0}
for _i, _m in enumerate([0, 1, 2, 3, 8, 9, 10, 11]):
    HAND24.update({f"LX{_i}": _m - 4, f"LW{_i}": _m - 4, f"M1{_i}": _m, f"M2{_i}": _m + 4, f"SN{_i}": _m + 9})
HAND24.update({"LB0": 36, "LB1": 37, "R1": 40, "R3": 41, "R2": 44, "R4": 45, "SR0": 49, "SR1": 50})
for _i, (_p, _c) in enumerate(zip([69, 70, 75, 76, 77, 78, 85, 86], [62, 63, 64, 65, 66, 67, 74, 75])):
    HAND24.update({f"PU{_i}": _p, f"CF{_i}": _p - 2, f"CL{_i}": _c})


def hand(table):
    o = ops_of_head()
    res = {}
    for name in sorted(table, key=lambda n: table[n]):
        t = table[name]
        free = [s for s in o[name].slots if (s, t % II) not in res]
        assert free, f"{name} at {t}: slot busy {[(s, res.get((s, t % II))) for s in o[name].slots]}"
        res[(free[0], t % II)] = name
        o[name].t, o[name].slot = t, free[0]
    assert set(table) == set(o), set(o) ^ set(table)
    return o


if __name__ == "__main__":
    main()
