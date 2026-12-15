#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_cvt_asm.py - hand-scheduled AIE4 asm of the Q4_K -> MXINT8 W36 convert of dqmm_mxint8 (mx_cvt.s).

    python3 gen_cvt_asm.py [-o mx_cvt.s] [--seed S] [--tries N]

C ABI: extern "C" void mx_cvt(uint8 *W /*p0*/, const uint8 *qs /*p1*/, const bf16 *a2 /*p2*/, const float *c2 /*p3*/);
qs = the chunk's 4 bit codes (chunk + 1280). a2 = bf16 a [it 64][rr 4][g 2], c2 = fp32 off [it 64][g 2][rr 4]; pass a2 + 7 and c2 + 6.
W = 18432 B, [step 4][row 64][group 2][36 B], one continuous store-FIFO stream (p2, sf, r26; r0 = 0).
Iteration i: block b = i / 8 (step s = b / 2, half H = b % 2), j = i % 8: rows 32 H + 4 j + rr, groups 2 s + g.
Word (g, e) = qs + s 2048 + g 1024 + (2 j + e) 64 holds 4 rows; vshuffle mode 28 + H picks the half H bytes,
modes 0x62 / 0x63 zip them with 0x43 into bf16 128 + q. w = RN32(off + (128 + q) a), then a conv push per 32 k.
Per iteration: b 4 vldb.unpack.2x; m 4 U + 8 SH + nS vbcst; v 8 vmac + (8 - nS) vmul; a 12 lda; s 8 push + movs.
Registers: fifo p2 / sf / r26 / r0 are fixed by the ISA; vmac / vmul scalars r1..r7; configs r8 / r9;
sel.eqz condition r27. r8..r15 are saved on the stack.
"""
import argparse, os, random, subprocess, functools, itertools

PEANO = os.environ.get("PEANO_BIN", "/opt/aietools/lnx64.o/tools/peano/bin")
NAME = "mx_cvt"
II = int(os.environ.get("CV_II", "14"))
NS = int(os.environ.get("CV_NS", "2"))
N_ITER = 64
LAND = {"vld": (5, 5), "M": (1, 2), "V": (5, 5), "lda": (4, 4), "alu": (1, 1), "movs": (1, 3)}
READ = {"Mv": (0, 1), "Ms": (-1, 1), "Vm": (0, 1), "Va": (2, 2), "Vs": (0, 1), "st": (0, 1), "alu": (0, 0), "mr": (0, 0)}
GAP = int(os.environ.get("CV_GAP", "1"))
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]
VECS = [(rr, g) for rr in range(4) for g in range(2)]          # push order
VN = [f"{rr}{g}" for rr, g in VECS]
WORDS = [(g, e) for g in range(2) for e in range(2)]
FIX = {"zero": "r0", "cf32": "r8", "cbf": "r9", "m62": "r16", "m63": "r17", "mode": "r18", "m28": "r19", "m29": "r20",
       "seven": "r21", "eight": "r22", "s64": "r23", "n960": "r24", "p1088": "r25", "t2": "r27", "t1": "r27",
       "cnt": "r28", "v1": "r29", "mv": "r30", "m0": "m0", "t3": "r31", "h3": "r31", "d3": "r31"}
CONST = {"zero", "cf32", "cbf", "m62", "m63", "m28", "m29", "seven", "eight", "s64", "n960", "p1088", "bias", "ones"}
INIT = {"cnt"}                                         # values with a setup value for i + dl < 0
X_BIAS, ONES_REG = 15, "cmbl31"
POOL = {"Y": [0, 1, 2, 3, 4, 5, 6], "X": list(range(15)), "RlowM": list(range(10, 16)) + list(range(1, 8)), "Rpair": [2, 4, 6], "RpairM": [10, 12, 14, 2, 4, 6],
        "Rlow": [1, 2, 3, 4, 5, 6, 7]}
PA_POS = {f"{rr}{g}": 2 * rr + g for rr in range(4) for g in range(2)}  # a2 order in an iteration (anchor 31 = 7)
PC_BYTE = {"o0_0": 0, "o0_1": 4, "o0_2": 8, "o0_3": 12, "o10": 16, "o11": 24}
ANCH = {"pa": 7, "pc": 24}  # the caller passes a2 + 7 and c2 + 6: the anchor loads post-increment, the rest use offsets
PTR = {"pq0": "p0", "pq1": "p1", "pa": "p3", "pc": "p4"}


class Op:
    def __init__(self, key, slot, cls, fmt, writes, reads, mem=None):
        self.key, self.slot, self.cls, self.fmt, self.writes, self.reads, self.mem = key, slot, cls, fmt, writes, reads, mem
        self.t = None


def template(srows):
    ops, vcls = {}, {}

    def add(*a, **k):
        o = Op(*a, **k)
        ops[o.key] = o

    for g, e in WORDS:
        w = f"{g}{e}"
        p = "pq0" if g == 0 else "pq1"
        mod = "#64" if e == 0 else "m0"
        rd = [] if e == 0 else [("m0", "mr", None, 0)]
        add(f"LDQ{w}", "b", "vld", f"vldb.unpack.2x\t{{Yq{w}}}, unpacksign0, [{PTR[p]}], {mod}", [(f"Yq{w}", None)], rd,
            mem=(p, e))
        vcls[f"Yq{w}"] = "Y"
        add(f"U{w}", "m", "M", f"vshuffle\t{{u{w}}}, {{Yq{w}.lo}}, {{Yq{w}.hi}}, {FIX['mode']}", [(f"u{w}", None)],
            [(f"Yq{w}", "Mv", None, 0), ("mode", "Ms", None, 0)])
        vcls[f"u{w}"] = "X"
        for h in range(2):
            rr = 2 * e + h
            v = f"{rr}{g}"
            add(f"SH{v}", "m", "M", f"vshuffle\t{{x{v}}}, {{u{w}}}, x{X_BIAS}, {FIX['m63' if h else 'm62']}",
                [(f"x{v}", None)], [(f"u{w}", "Mv", None, 0), ("bias", "Mv", None, 0), ("m63" if h else "m62", "Ms", None, 0)])
            vcls[f"x{v}"] = "X"
    for rr in range(4):
        o, bo = f'o0_{rr}', PC_BYTE[f'o0_{rr}']
        vcls[o] = 'RlowM' if f'{rr}0' in srows else 'Rlow'
        add(f'LO0_{rr}', 'a', 'lda', f'lda\t{{{o}}}, [{PTR["pc"]}, #{bo - 24}]', [(o, None)], [], mem=('pc', bo))
    for pr in range(2):
        o, bo = f'o1{pr}', PC_BYTE[f'o1{pr}']
        vcls[o] = 'RpairM' if {f'{2 * pr}1', f'{2 * pr + 1}1'} <= set(srows) else 'Rpair'
        adr = f'[{PTR["pc"]}], #32' if bo == 24 else f'[{PTR["pc"]}, #{bo - 24}]'
        add(f'LO1{pr}', 'a', 'lda', f'lda\t{{{o}}}, {adr}', [(o, None)], [], mem=('pc', bo))
    for rr, g in VECS:
        v = f"{rr}{g}"
        o, half, osuf = (f'o0_{rr}', None, '') if g == 0 else (f'o1{rr // 2}', ('lo' if rr % 2 == 0 else 'hi'), '.' + ('lo' if rr % 2 == 0 else 'hi'))
        pos = PA_POS[v]
        adr = f"[{PTR['pa']}], m2" if pos == 7 else f"[{PTR['pa']}, #{2 * pos - 14}]"
        add(f"LA{v}", "a", "lda", f"lda.s16\t{{a{v}}}, {adr}", [(f"a{v}", None)], [], mem=("pa", pos))
        vcls[f"a{v}"] = "Rlow"
        vcls[f"acc{v}"] = "Y"
        vcls[f"res{v}"] = "Y"
        if v in srows:
            add(f"VU{v}", "m", "M", f"vbcst.32\t{{acc{v}}}, {{{o}{osuf}}}", [(f"acc{v}", None)], [(o, "Ms", half, 0)])
        else:
            add(f"VU{v}", "v", "V", f"vmul.f\t{{acc{v}}}, {ONES_REG}, {{{o}{osuf}}}, {FIX['cf32']}", [(f"acc{v}", None)],
                [("ones", "Vm", None, 0), (o, "Vs", half, 0), ("cf32", "Vs", None, 0)])
        add(f"VM{v}", "v", "V", f"vmac.f\t{{res{v}}}, {{acc{v}}}, {{x{v}}}, {{a{v}}}, {FIX['cbf']}", [(f"res{v}", None)],
            [(f"acc{v}", "Va", None, 0), (f"x{v}", "Vm", None, 0), (f"a{v}", "Vs", None, 0), ("cbf", "Vs", None, 0)])
        add(f"ST{v}", "s", "st", f"vst.push.288.conv.mxint8.fp32\t{{res{v}}}, r0, [p2, sf, r26]", [],
            [(f"res{v}", "st", None, 0), ("zero", "st", None, 0)], mem=("pw", VN.index(v)))
    F = FIX
    add("ADD", "x", "alu", f"add\t{F['cnt']}, {F['cnt']}, #1", [("cnt", None)], [("cnt", "alu", None, -1)])
    add("ANDA", "x", "alu", f"and\t{F['t2']}, {F['cnt']}, {F['eight']}", [("t2", None)],
        [("cnt", "alu", None, 0), ("eight", "alu", None, 0)])
    add("SEL1", "x", "alu", f"sel.eqz\t{F['v1']}, {F['p1088']}, {F['n960']}, {F['t2']}", [("v1", None)],
        [("t2", "alu", None, 0), ("p1088", "alu", None, 0), ("n960", "alu", None, 0)])
    add("DEC", "x", "alu", f"add\t{F['d3']}, {F['cnt']}, #-1", [("d3", None)], [("cnt", "alu", None, 0)])
    add("AND3", "x", "alu", f"and\t{F['t3']}, {F['d3']}, {F['eight']}", [("t3", None)],
        [("d3", "alu", None, 0), ("eight", "alu", None, 0)])
    add("EQ", "x", "alu", f"eq\t{F['h3']}, {F['t3']}, {F['eight']}", [("h3", None)],
        [("t3", "alu", None, 0), ("eight", "alu", None, 0)])
    add("MADD", "x", "alu", f"add\t{F['mode']}, {F['h3']}, {F['m28']}", [("mode", None)],
        [("h3", "alu", None, 0), ("m28", "alu", None, 0)])
    add("ANDB", "x", "alu", f"and\t{F['t1']}, {F['cnt']}, {F['seven']}", [("t1", None)],
        [("cnt", "alu", None, 0), ("seven", "alu", None, 0)])
    add("SEL2", "x", "alu", f"sel.eqz\t{F['mv']}, {F['v1']}, {F['s64']}, {F['t1']}", [("mv", None)],
        [("t1", "alu", None, 0), ("v1", "alu", None, 0), ("s64", "alu", None, 0)])
    add("MS", "s", "movs", f"movs\tm0, {F['mv']}", [("m0", None)], [("mv", "alu", None, 0)])
    return ops, vcls


def lat(w_op, r_kind):
    return LAND[w_op.cls][1] - READ[r_kind][0]


def schedule(srows, rng):
    ops, vcls = template(srows)
    used = {s: set() for s in "abmsvx"}

    def take(slot, t):
        assert t % II not in used[slot]
        used[slot].add(t % II)

    def latest(slot, d):
        for t in range(d, d - II, -1):
            if t % II not in used[slot]:
                return t
        return None

    def earliest(slot, d):
        for t in range(d, d + II):
            if t % II not in used[slot]:
                return t
        return None

    pos = sorted(rng.sample(range(II), 8))
    for k, v in enumerate(VN):
        ops[f"VM{v}"].t = pos[k]
        take("v", pos[k])
    for v in VN:
        if v not in srows:
            t = latest("v", ops[f"VM{v}"].t - lat(ops[f"VU{v}"], "Va"))
            if t is None:
                return None
            ops[f"VU{v}"].t = t
            take("v", t)
    # pushes in order
    tp = -10 ** 9
    for v in VN:
        t = earliest("s", max(ops[f"VM{v}"].t + LAND["V"][1], tp + 1))
        if t is None:
            return None
        ops[f"ST{v}"].t = t
        take("s", t)
        tp = t
    if ops[f"ST{VN[-1]}"].t - ops[f"ST{VN[0]}"].t >= II:
        return None
    cons = {}
    for o in ops.values():
        for v, kind, part, dl in o.reads:
            cons.setdefault(v, []).append((o, kind))

    def deadline(o):
        d = 10 ** 9
        for wv, _ in o.writes:
            for c, kind in cons.get(wv, []):
                if c.t is None:
                    return None
                d = min(d, c.t - lat(o, kind))
        return d

    for slot, keys in (("m", [k for k, o in ops.items() if o.slot == "m"]), ("b", [f"LDQ{g}{e}" for g, e in WORDS])):
        left = set(keys)
        while left:
            best = None
            for k in sorted(left):
                if slot == "b" and k.endswith("0") and k[:-1] + "1" in left:
                    continue
                d = deadline(ops[k])
                if d is None:
                    continue
                if slot == "b" and k.endswith("0"):
                    d = min(d, ops[k[:-1] + "1"].t - 1)
                if best is None or d > best[0]:
                    best = (d, k)
            if best is None:
                return None
            t = latest(slot, best[0])
            if t is None:
                return None
            ops[best[1]].t = t
            take(slot, t)
            left.remove(best[1])
    for g in range(2):
        if ops[f"LDQ{g}1"].t - ops[f"LDQ{g}0"].t >= II:
            return None
    for anchor, rest in (("LA31", [f"LA{v}" for v in VN if v != "31"]), ("LO11", ["LO0_0", "LO0_1", "LO0_2", "LO0_3", "LO10"])):
        t = latest("a", deadline(ops[anchor]))
        if t is None:
            return None
        ops[anchor].t = t
        take("a", t)
    left = {f"LA{v}" for v in VN if v != "31"} | {"LO0_0", "LO0_1", "LO0_2", "LO0_3", "LO10"}
    while left:
        best = None
        for k in sorted(left):
            d = min(deadline(ops[k]), ops["LA31" if k.startswith("LA") else "LO11"].t - 1)
            if best is None or d > best[0]:
                best = (d, k)
        t = latest("a", best[0])
        if t is None or t <= ops["LA31" if best[1].startswith("LA") else "LO11"].t - II:
            return None
        ops[best[1]].t = t
        take("a", t)
        left.remove(best[1])
    # m0: movs lands <= first e1 load, after the previous iteration's e1 loads
    e1 = [ops["LDQ01"].t, ops["LDQ11"].t]
    t = latest("s", min(e1) - LAND["movs"][1])
    if t is None or t + LAND["movs"][0] <= max(e1) - II:
        return None
    ops["MS"].t = t
    take("s", t)
    us = [ops[f"U{g}{e}"].t for g, e in WORDS]
    # alu chain, latest first
    def put(k, d):
        t = latest("x", d)
        if t is None:
            return False
        ops[k].t = t
        take("x", t)
        return True
    if not put("SEL2", ops["MS"].t - 1):
        return None
    if not put("ANDB", ops["SEL2"].t - 1):
        return None
    if not put("SEL1", min(ops["ANDB"].t - 1, ops["SEL2"].t - 1)):
        return None
    if not put("ANDA", ops["SEL1"].t - 1):
        return None
    if not put("ADD", ops["ANDA"].t - 1):
        return None
    lo, hi = max(us) - II + 1, min(us) - 2
    t = latest("x", hi)
    if t is None or t < lo:
        return None
    ops["MADD"].t = t
    take("x", t)
    if not put("EQ", t - 1) or not put("AND3", ops["EQ"].t - 1) or not put("DEC", ops["AND3"].t - 1):
        return None
    if ops["DEC"].t <= ops["ADD"].t or ops["DEC"].t > ops["ADD"].t + II - 1:
        return None
    if ops["SEL2"].t - ops["ADD"].t >= II:
        return None
    t0 = min(o.t for o in ops.values())
    for o in ops.values():
        o.t -= t0
    return ops, vcls


def allocate(ops, vcls):
    life = {}
    for o in ops.values():
        for wv, _ in o.writes:
            if wv in vcls:
                life[wv] = [o.t + LAND[o.cls][0], o.t + LAND[o.cls][1]]
    for o in ops.values():
        for v, kind, part, dl in o.reads:
            if v in life:
                life[v][1] = max(life[v][1], o.t + READ[kind][1])
    for v, (a, b) in life.items():
        if b - a + 1 > II:
            return None

    def clash(u, v):
        a1, b1 = life[u]
        a2, b2 = life[v]
        g = GAP if (u.startswith("Yq") or v.startswith("Yq")) else 0
        return any(a1 + k * II <= b2 + g and a2 <= b1 + g + k * II for k in range(-4, 5))

    units = {"Y": lambda i: [("x", 2 * i), ("x", 2 * i + 1)], "X": lambda i: [("x", i)],
             "Rpair": lambda i: [("r", i), ("r", i + 1)], "RpairM": lambda i: [("r", i), ("r", i + 1)],
             "Rlow": lambda i: [("r", i)], "RlowM": lambda i: [("r", i)]}
    taken, reg = {}, {}
    for v in sorted(life, key=lambda v: (-(life[v][1] - life[v][0]), v)):
        for i in POOL[vcls[v]]:
            us = units[vcls[v]](i)
            if all(all(not clash(v, u) for u in taken.get(x, [])) for x in us):
                reg[v] = i
                for x in us:
                    taken.setdefault(x, []).append(v)
                break
        else:
            return None
    return reg


def regname(vcls, reg, v, part):
    c, i = vcls[v], reg[v]
    if c == "Y":
        return {None: f"y{i}", "lo": f"x{2 * i}", "hi": f"x{2 * i + 1}"}[part]
    if c == "X":
        return f"x{i}"
    if c.startswith("Rpair"):
        return {None: f"r{i + 1}:r{i}", "lo": f"r{i}", "hi": f"r{i + 1}"}[part]
    return f"r{i}"


def text_of(o, vcls, reg):
    out = o.fmt
    for v in vcls:
        for part, suf in ((None, ""), ("lo", ".lo"), ("hi", ".hi")):
            tag = "{" + v + suf + "}"
            if tag in out:
                out = out.replace(tag, regname(vcls, reg, v, part))
    assert "{" not in out, out
    return out


def phys_units(vcls, reg, v, part):
    if v == "bias":
        return [f"x{X_BIAS}"]
    if v == "ones":
        return [ONES_REG]
    if v in FIX:
        return [FIX[v]]
    n = regname(vcls, reg, v, part)
    if n.startswith("y"):
        i = int(n[1:])
        return [f"x{2 * i}", f"x{2 * i + 1}"]
    return n.split(":")


def flat(ops, vcls, reg):
    ev = []
    for i in range(N_ITER):
        for o in ops.values():
            ev.append((o.t + i * II, i, o, text_of(o, vcls, reg)))
    return ev


def check(ops, vcls, reg):
    ev = flat(ops, vcls, reg)
    slots = {}
    for t, i, o, txt in ev:
        k = (t, o.slot)
        assert k not in slots, f"slot clash {k}: {slots[k]} / {txt}"
        slots[k] = txt
    W = {}
    for v in CONST | INIT:
        for u in phys_units(vcls, reg, v, None):
            W.setdefault(u, []).append((-99, -99, (v, None)))
    for t, i, o, txt in ev:
        for wv, part in o.writes:
            for u in phys_units(vcls, reg, wv, part):
                W.setdefault(u, []).append((t + LAND[o.cls][0], t + LAND[o.cls][1], (wv, i)))
    for t, i, o, txt in ev:
        for v, kind, part, dl in o.reads:
            vid = (v, None) if v in CONST else (v, i + dl)
            if v in INIT and i + dl < 0:
                vid = (v, None)
            r0, r1 = t + READ[kind][0], t + READ[kind][1]
            for u in phys_units(vcls, reg, v, part):
                mine = [x for x in W[u] if x[2] == vid]
                assert len(mine) == 1, f"{txt} @{t}: value {vid} in {u}: {mine}"
                lo, hi, _ = mine[0]
                assert hi <= r0, f"RAW {txt} @{t} it{i}: {vid} lands {hi} > read {r0}"
                for a, b_, other in W[u]:
                    if other != vid and not (b_ < lo or a > r1):
                        raise AssertionError(f"WAR {txt} @{t} it{i}: {vid} in {u} [{lo},{r1}] hit by {other} [{a},{b_}]")
    # memory: pointer simulation and push order
    ptr = {"pq0": 0, "pq1": 1024, "pa": 0, "pc": 0}
    last, tpush = {}, -1
    for t, i, o, txt in sorted([e for e in ev if e[2].mem], key=lambda e: (e[0], e[2].slot)):
        p, which = o.mem
        b, j = divmod(i, 8)
        s = b // 2
        if p == "pw":
            assert (t, i, which) > (tpush, -1, -1) and t > tpush, f"push order {txt} it{i} @{t}"
            assert (i, which) == divmod(getattr(check, "_n", 0), 8), f"push sequence {txt} it{i} v{which}"
            check._n = getattr(check, "_n", 0) + 1
            tpush = t
            continue
        assert last.get(p, -99) < t, f"two uses of {p} at {t}"
        last[p] = t
        if p in ("pq0", "pq1"):
            exp = s * 2048 + (1024 if p == "pq1" else 0) + (2 * j + which) * 64
            assert ptr[p] == exp, f"{txt} it{i}: addr {ptr[p]} != {exp}"
            if which == 0:
                ptr[p] += 64
            else:
                i2 = i + 1
                b2, j2 = divmod(i2, 8)
                nxt = (b2 // 2) * 2048 + (1024 if p == "pq1" else 0) + 2 * j2 * 64
                step = nxt - ptr[p]
                want = 64 if (i + 1) % 8 else (-960 if (i // 8) % 2 == 0 else 1088)
                assert step == want, f"m0 step it{i}: {step} != {want}"
                ptr[p] = nxt
        elif p in ("pa", "pc"):
            sz = 16 if p == "pa" else 32
            exp = i * sz + (which * 2 if p == "pa" else which)
            assert ptr[p] + (exp - i * sz) == exp and ptr[p] == i * sz, f"{txt} it{i}: base {ptr[p]} != {i * sz}"
            if which == ANCH[p]:
                ptr[p] += sz
    assert check._n == 8 * N_ITER
    check._n = 0
    return True


def build(seed, tries):
    rng = random.Random(seed)
    best = None
    combos = [frozenset(c) for c in itertools.combinations(VN, NS)]
    for _ in range(tries):
        srows = rng.choice(combos)
        s = schedule(srows, rng)
        if s is None:
            continue
        ops, vcls = s
        reg = allocate(ops, vcls)
        if reg is None:
            continue
        span = max(o.t for o in ops.values()) + 1
        score = (-(-span // II), span)
        if best is None or score < best[0]:
            best = (score, srows, ops, vcls, reg)
    assert best, "no schedule"
    return best


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                          capture_output=True, text=True)


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"/tmp/cv_asm_bundle_{os.getpid()}.o").returncode == 0


def bundle_text(ops_at, full):
    if full:
        return " ;\t".join(ops_at.get(s, n) for s, n in FULL)
    if not ops_at:
        return "nop"
    t = " ;\t".join(ops_at.values())
    if legal(t):
        return t
    t = " ;\t".join(ops_at.get(s, n) for s, n in FULL)
    if legal(t):
        return t
    raise AssertionError(f"no legal bundle for {ops_at}")


def pack(seq):
    """Greedy bundles of a list of (text, [(index, min distance)])."""
    at, bl = [], []
    for txt, deps in seq:
        assert legal(txt), f"ILLEGAL: {txt}"
        t = max([at[j] + d for j, d in deps] + [0])
        while True:
            while len(bl) <= t:
                bl.append([])
            if len(bl[t]) < 3 and legal(" ;\t".join(bl[t] + [txt])):
                break
            t += 1
        bl[t].append(txt)
        at.append(t)
    return [" ;\t".join(b) if b else "nop" for b in bl]


def setup_lines(trips):
    F = FIX
    seq = [("paddxm\t[sp], #256", [])]
    for k in range(8):
        seq.append((f"st\tr{8 + k}, [sp, #{-192 + 4 * k}]", [(0, 2)]))
    sv = list(range(1, 9))
    seq += [("mov\tp4, p3", []), ("mov\tp3, p2", [(9, 1)]), ("mov\tp2, p0", [(10, 1)]), ("mov\tp0, p1", [(11, 1)]),
            ("movxm\tm1, #1024", []), ("movxm\tm2, #16", [])]
    seq.append(("padda\t[p1], m1", [(13, 3), (12, 1)]))
    assert seq[13][0].startswith("movxm\tm1") and seq[12][0] == "mov\tp0, p1"
    cons = [("mova\tr0, #0", []), (f"mova\t{F['cf32']}, #0x31a", [(sv[0], 1)]), (f"mova\t{F['cbf']}, #0x36a", [(sv[1], 1)]),
            (f"mova\t{F['m62']}, #0x62", []), (f"mova\t{F['m63']}, #0x63", []), (f"mova\t{F['mode']}, #28", []),
            (f"mova\t{F['m28']}, #28", []), (f"mova\t{F['seven']}, #7", []),
            (f"mova\t{F['eight']}, #8", []), (f"mova\t{F['s64']}, #64", []), (f"movxm\t{F['n960']}, #-960", []),
            (f"movxm\t{F['p1088']}, #1088", []), ("mova\tr26, #0", []), (f"mova\t{F['cnt']}, #0", []),
            ("movxm\tr10, #0x43434343", [(3, 1)]), ("movxm\tr11, #0x3f800000", [(4, 1)]),
            ("movx\tcrunpacksize, #0x0", []), ("movx\tcrf2bconvebs, #0x2", []),
            (f"mova\t{F['mv']}, #{trips}", []), (f"movxm\tls, #{NAME}_loop", []), (f"movxm\tle, #{NAME}_lend", [])]
    n0 = len(seq)
    seq += cons
    idx = {c[0].split(",")[0]: n0 + k for k, c in enumerate(cons)}
    seq.append((f"vbcst.32\tx{X_BIAS}, r10", [(idx["movxm\tr10"], 4)]))
    vc_i = len(seq)
    seq.append((f"vst\t{ONES_REG}, [sp, #-128]", [(0, 2)]))
    bc_i = len(seq)
    seq.append(("vbcst.32\ty6, r11", [(idx["movxm\tr11"], 4)]))
    seq.append((f"vmov\t{ONES_REG}, y6", [(vc_i, 3), (bc_i, 3)]))
    seq.append((f"add.nc\tlc, {F['mv']}, #0", [(idx[f"mova\t{F['mv']}"], 3)]))
    lines = pack(seq)
    return lines + ["nop"] * 6


def emit(ops, vcls, reg, fill, trips):
    span = max(o.t for o in ops.values()) + 1
    S = -(-span // II)
    tl = {}
    for t, i, o, txt in flat(ops, vcls, reg):
        tl.setdefault(t, {})[o.slot] = txt
    k0 = (S - 1) * II
    for m in range(trips):
        for c in range(II):
            assert tl.get(k0 + m * II + c, {}) == tl.get(k0 + c, {}), f"kernel window {m} cycle {c} differs"
    out = [f"\t.section\t.text.{NAME},\"ax\",@progbits", f"\t.globl\t{NAME}", "\t.p2align\t5", f"\t.type\t{NAME},@function",
           f"{NAME}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\t" + l for l in setup_lines(trips)]
    for t in range(0, k0):
        out.append("\t" + bundle_text(tl.get(t, {}), False))
    out.append(f"{NAME}_loop:")
    for c in range(II):
        if c == II - 1:
            out.append(f"{NAME}_lend:")
        out.append("\t" + bundle_text(tl.get(k0 + c, {}), True))
    e0 = k0 + trips * II
    tend = max(tl)
    for t in range(e0, tend + 1):
        out.append("\t" + bundle_text(tl.get(t, {}), False))
    out += ["\tnop"] * 6 + ["\tvst.flush\t[p2, sf, r26]", f"\tvlda\t{ONES_REG}, [sp, #-128]"]
    for k in range(8):
        out.append(f"\tlda\tr{8 + k}, [sp, #{-192 + 4 * k}]")
    out += ["\tpaddxm\t[sp], #-256", "\tret\tlr"] + ["\tnop"] * 5
    out += [f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}", ""]
    return out, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tries", type=int, default=25000)
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mx_cvt.s"))
    a = ap.parse_args()
    score, srows, ops, vcls, reg = build(a.seed, a.tries)
    check(ops, vcls, reg)
    span = max(o.t for o in ops.values()) + 1
    S = -(-span // II)
    trips = N_ITER - S + 1
    fill = 0
    for _ in range(20):
        lines, S = emit(ops, vcls, reg, fill, trips)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        obj = f"/tmp/cv_asm_probe_{os.getpid()}.o"
        r = assemble(txt, obj)
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        lo, le = syms[f"{NAME}_loop"] - syms[NAME], syms[f"{NAME}_lend"] - syms[NAME]
        if lo % 32 == 0 and le % 32 == 0:
            break
        fill = (fill + (32 - lo % 32)) % 32
    else:
        raise AssertionError("no ZOL alignment")
    hdr = [f"// Generated by gen_cvt_asm.py --seed {a.seed} --tries {a.tries} (II {II}, nS {NS}). Do not edit.",
           f"// stages {S}, lc {trips}, S rows {sorted(srows)}",
           "// " + " ".join(f"{k}@{ops[k].t}" for k in sorted(ops, key=lambda k: ops[k].t))]
    with open(a.o, "w") as f:
        f.write("\n".join(hdr) + "\n" + txt)
    print(f"wrote {a.o}: II {II} stages {S} lc {trips} loop @{lo} lend @{le} fill {fill} S rows {sorted(srows)}")


if __name__ == "__main__":
    main()
