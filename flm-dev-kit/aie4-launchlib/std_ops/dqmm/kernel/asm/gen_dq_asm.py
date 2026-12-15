#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_dq_asm.py - hand-scheduled AIE4 asm leaf of the Q4_K -> bf16 dequant word loop of dqmm (dq_words.s).

    python3 gen_dq_asm.py [-o dq_words.s] [--seed S] [--tries N]

Function (C ABI):  extern "C" void dq_words(bf16 *W /*p0*/, const uint8 *qs /*p1*/, const bf16 *a_s /*p2*/,
                                             const float *c_s /*p3*/);
One call = the 128 words of a chunk (64 rows x 256 k). qs = the chunk's 4 bit codes (already + CHUNK_QS_OFF),
a_s / c_s = the scales of chunk_scales (a bf16 [h][g][32], off = c - 128 a fp32 at a_s + 1024 B).
Word v of group g (64 B) holds rows A = 2v (lo nibble), C = 2v + 32 (hi nibble) in bytes 0..31 and B, D in 32..63.
w = bf16(RN32(off + (128 + q) * a)): the data byte (0x4300 | q) is the bf16 128 + q; the product with the bf16 a
is exact in fp32, so the result is the same bits as the C loop (half_rows) for all rows.

Per iteration (2 words = 8 rows, II = 13 cycles = 6.5 cycles a word; C loop: 8):
  b: 2 x vldb.unpack.2x                        (both nibbles of a word into one y: lo = [A,C..], hi = [B,D..])
  m: 2 x (vsel A, vsel B, vshuffle C|D, 2 x zip-with-0x43) + nS x vbcst.32 acc, off  = 10 + nS
  v: 8 x vmac.f(res = acc + data * a scalar) + nR x vmul.f(acc = 1.0 x off)           = 8 + nR
  An S row puts its fp32 off accumulator in slot m (vbcst.32), an R row in slot v (vmul.f): same bits.
  With nS = 3, nR = 5: M 13 / 13, V 13 / 13. a: 8 x lda.s16 a + 4 x lda off pair = 12 / 13. s: 8 vst + 2 movs.
The W pointers step 256 B an iteration, 2304 B at a group end (counter, and + sel.eqz r27, movs m0/m1).
HW rule (2026-11-17): a vldb.unpack.2x y must not share its register with a value that lands or is live 1 cycle
next to it (GAP = 1 for pairs with a Yq value). With GAP 0 the steady-state w = 0 rows were wrong on HW.

Timing model (cycles from issue; a write lands in [Lmin, Lmax], a read samples in [Rmin, Rmax]):
  lands: vldb 5, M op 1..2, V op 5, lda 4, alu 1, movs 1..3.
  reads: M vector 0..1, M scalar -1..1, V mult 0..1, V acc 2, V X_R_Y scalar 0..1, X_X_R acc 1..2, vst 0..1.
  RAW: t_w + Lmax <= t_r + Rmin.  A register is busy from its write's Lmin to its last read's Rmax; no 2 values
  share a register in an overlapping window (modulo II). Measured in the Peano code: lda -> vmul scalar 4,
  lda -> X_X_R acc 3, vldb -> M 5, M -> V 1, vmul -> vmac acc 3, V -> vst 5, movs -> use 3.
A check() pass simulates the emitted program (setup + prologue + kernel x lc + epilogue) cycle by cycle:
slots, RAW / WAR of every register, and the address of every load and store over all 64 iterations.
"""
import argparse
import functools
import os
import random
import subprocess

PEANO = os.environ.get("PEANO_BIN", "/opt/aietools/lnx64.o/tools/peano/bin")
NAME = "dq_words"
II = int(os.environ.get("DQ_II", "13"))
N_ITER = 64
ROWS = ["A0", "B0", "C0", "D0", "A1", "B1", "C1", "D1"]
LAND = {"vld": (5, 5), "M": (1, 2), "V": (5, 5), "lda": (4, 4), "alu": (1, 1), "movs": (1, 3), "set": (1, 3)}
READ = {"Mv": (0, 1), "Ms": (-1, 1), "Vm": (0, 1), "Va": (2, 2), "Vs": (0, 1), "Vsa": (1, 2), "st": (0, 1),
        "alu": (0, 0), "mr": (0, 0)}
GAP = int(os.environ.get("DQ_GAP", "1"))   # free cycles next to a Yq value in one reg; 1 is required on HW
PAD = int(os.environ.get("DQ_PAD", "0"))   # debug: later vector lands / reads by PAD cycles
for _k in ("vld", "M", "V"):
    LAND[_k] = (LAND[_k][0], LAND[_k][1] + PAD)
for _k in ("Mv", "Vm", "Va", "st"):
    READ[_k] = (READ[_k][0], READ[_k][1] + PAD)
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]
# fixed registers: cfg fp32 / bf16, constants, counter
R_CF32, R_CBF, R_MASK, R_M1D, R_M62, R_M63 = "r8", "r9", ("r28", "r29"), "r19", "r20", "r21"
R_SEVEN, R_SMALL, R_BIG, R_CNT, R_T, R_MV = "r23", "r24", "r25", "r26", "r27", "r22"
X_BIAS, Y_ONES = 13, 7                                  # x13 = 0x43 bytes, y7 = x14:x15 = 1.0f
SAVE = [("r30", "r8"), ("r31", "r9"), ("r18", "p6")]    # callee-saved regs kept in caller-saved ones
PTR = {"pw0": "p0", "pq": "p1", "pa0": "p2", "pc0": "p3", "pa1": "p4", "pc1": "p5", "pw1": "p6"}
ROW_ADDR = {"A0": 0, "B0": 64, "A1": 128, "B1": 192, "C0": 2048, "D0": 2112, "C1": 2176, "D1": 2240}
POOL = {"Y": [0, 1, 2, 3, 4, 5], "X": list(range(13)), "Rpair": [0, 2, 4, 6], "Rlow": list(range(8)),
        "Rany": [16, 17] + list(range(8)), "RpairM": [16, 0, 2, 4, 6]}


class Op:
    """One instruction of the iteration template. reads: (value, kind, part, iter_delta); writes: (value, part)."""

    def __init__(self, key, slot, cls, fmt, writes, reads, mem=None):
        self.key, self.slot, self.cls, self.fmt, self.writes, self.reads, self.mem = key, slot, cls, fmt, writes, reads, mem
        self.t = None


def template(srows):
    ops = {}

    def add(*a, **k):
        o = Op(*a, **k)
        ops[o.key] = o

    vcls = {}
    for w in (0, 1):
        vcls[f"Yq{w}"] = "Y"
        add(f"LDQ{w}", "b", "vld", f"vldb.unpack.2x\t{{Yq{w}}}, unpacksign0, [p1], #0x40", [(f"Yq{w}", None)], [],
            mem=("pq", w))
        add(f"SELA{w}", "m", "M", f"vsel.8\t{{xA{w}}}, x{X_BIAS}, {{Yq{w}.lo}}, {R_MASK[1]}:{R_MASK[0]}",
            [(f"xA{w}", None)], [(f"Yq{w}", "Mv", "lo", 0), ("mask", "Ms", None, 0), ("bias", "Mv", None, 0)])
        add(f"SELB{w}", "m", "M", f"vsel.8\t{{xB{w}}}, x{X_BIAS}, {{Yq{w}.hi}}, {R_MASK[1]}:{R_MASK[0]}",
            [(f"xB{w}", None)], [(f"Yq{w}", "Mv", "hi", 0), ("mask", "Ms", None, 0), ("bias", "Mv", None, 0)])
        add(f"U{w}", "m", "M", f"vshuffle\t{{u{w}}}, {{Yq{w}.lo}}, {{Yq{w}.hi}}, {R_M1D}",
            [(f"u{w}", None)], [(f"Yq{w}", "Mv", None, 0), ("m1d", "Ms", None, 0)])
        add(f"SHC{w}", "m", "M", f"vshuffle\t{{xC{w}}}, {{u{w}}}, x{X_BIAS}, {R_M62}",
            [(f"xC{w}", None)], [(f"u{w}", "Mv", None, 0), ("bias", "Mv", None, 0), ("m62", "Ms", None, 0)])
        add(f"SHD{w}", "m", "M", f"vshuffle\t{{xD{w}}}, {{u{w}}}, x{X_BIAS}, {R_M63}",
            [(f"xD{w}", None)], [(f"u{w}", "Mv", None, 0), ("bias", "Mv", None, 0), ("m63", "Ms", None, 0)])
        for v in ("xA", "xB", "u", "xC", "xD"):
            vcls[f"{v}{w}"] = "X"
        for p, pc in (("AB", "pc0"), ("CD", "pc1")):
            # a pair read only by vbcst.32 (both rows S rows) can use r17:r16
            vcls[f"o{p}{w}"] = "RpairM" if {f"{p[0]}{w}", f"{p[1]}{w}"} <= set(srows) else "Rpair"
            add(f"LO{p}{w}", "a", "lda", f"lda\t{{o{p}{w}}}, [{PTR[pc]}], #8", [(f"o{p}{w}", None)], [], mem=(pc, w))
    for r in ROWS:
        w, k = int(r[1]), r[0]
        pa = "pa0" if k in "AB" else "pa1"
        pair = f"o{'AB' if k in 'AB' else 'CD'}{w}"
        half = "lo" if k in "AC" else "hi"
        add(f"LA{r}", "a", "lda", f"lda.s16\t{{a{r}}}, [{PTR[pa]}], #2", [(f"a{r}", None)], [],
            mem=(pa, w * 2 + (k in "BD")))
        vcls[f"a{r}"] = "Rlow"
        vcls[f"res{r}"] = "Y"
        vcls[f"acc{r}"] = "Y"
        if r in srows:  # S row: the off broadcast in slot m (vbcst.32 y, r: the Peano form), not a vmul.f in slot v
            add(f"VU{r}", "m", "M", f"vbcst.32\t{{acc{r}}}, {{{pair}.{half}}}",
                [(f"acc{r}", None)], [(pair, "Ms", half, 0)])
        else:
            add(f"VU{r}", "v", "V", f"vmul.f\t{{acc{r}}}, y{Y_ONES}, {{{pair}.{half}}}, {R_CF32}",
                [(f"acc{r}", None)], [("ones", "Vm", None, 0), (pair, "Vs", half, 0), ("cf32", "Vs", None, 0)])
        add(f"VM{r}", "v", "V", f"vmac.f\t{{res{r}}}, {{acc{r}}}, {{x{k}{w}}}, {{a{r}}}, {R_CBF}",
            [(f"res{r}", None)], [(f"acc{r}", "Va", None, 0), (f"x{k}{w}", "Vm", None, 0), (f"a{r}", "Vs", None, 0),
                                  ("cbf", "Vs", None, 0)])
        add(f"ST{r}", "s", "st", None, [], [(f"res{r}", "st", None, 0)], mem=("pw0" if k in "AB" else "pw1", r))
    add("ADD", "x", "alu", f"add\t{R_CNT}, {R_CNT}, #1", [("cnt", None)], [("cnt", "alu", None, -1)])
    add("AND", "x", "alu", f"and\t{R_T}, {R_CNT}, {R_SEVEN}", [("t", None)], [("cnt", "alu", None, 0), ("seven", "alu", None, 0)])
    add("SEL", "x", "alu", f"sel.eqz\t{R_MV}, {R_BIG}, {R_SMALL}, {R_T}", [("mv", None)],
        [("t", "alu", None, 0), ("big", "alu", None, 0), ("small", "alu", None, 0)])
    add("MS0", "s", "movs", f"movs\tm0, {R_MV}", [("m0", None)], [("mv", "alu", None, 0)])
    add("MS1", "s", "movs", f"movs\tm1, {R_MV}", [("m1", None)], [("mv", "alu", None, 0)])
    return ops, vcls


def lat(w_op, r_kind):
    return LAND[w_op.cls][1] - READ[r_kind][0]


def schedule(srows, rng):
    """Modulo schedule of one iteration. V ops back to back, producers ALAP, stores ASAP. None if it fails."""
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

    order = ROWS[:]
    rng.shuffle(order)
    cur = 0
    for r in order:
        if r in srows:  # its vbcst.32 is placed with the m ops
            t = earliest("v", cur)
            ops[f"VM{r}"].t = t
            take("v", t)
        else:
            t = earliest("v", cur)
            ops[f"VU{r}"].t = t
            take("v", t)
            t2 = earliest("v", t + LAND["V"][1] - READ["Va"][0] + rng.choice([0, 0, 1]))
            ops[f"VM{r}"].t = t2
            take("v", t2)
        cur = t + 1
    # consumers of each value
    cons = {}
    for o in ops.values():
        for v, kind, part, dl in o.reads:
            cons.setdefault(v, []).append((o, kind))
    prod = {wv: o for o in ops.values() for wv, _ in o.writes}

    def deadline(o):
        d = 10 ** 9
        for wv, _ in o.writes:
            for c, kind in cons.get(wv, []):
                if c.t is None:
                    return None
                d = min(d, c.t - lat(o, kind))
        return d

    # M ops (and their vldb / lda.s16 producers later): pick the ready op with the latest deadline
    for slot, keys in (("m", [k for k, o in ops.items() if o.slot == "m"]), ("b", ["LDQ0", "LDQ1"])):
        left = set(keys)
        while left:
            best = None
            for k in sorted(left):
                if slot == "b" and k == "LDQ0" and "LDQ1" in left:
                    continue
                d = deadline(ops[k])
                if d is None:
                    continue
                if slot == "b" and k == "LDQ0":
                    d = min(d, ops["LDQ1"].t - 2)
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
    # lda: chains keep their address order
    chains = [["LAA0", "LAB0", "LAA1", "LAB1"], ["LAC0", "LAD0", "LAC1", "LAD1"], ["LOAB0", "LOAB1"], ["LOCD0", "LOCD1"]]
    nxt = {c[i]: c[i + 1] for c in chains for i in range(len(c) - 1)}
    left = {k for c in chains for k in c}
    while left:
        best = None
        for k in sorted(left):
            if nxt.get(k) in left:
                continue
            d = deadline(ops[k])
            if k in nxt:
                d = min(d, ops[nxt[k]].t - 1)
            if best is None or d > best[0]:
                best = (d, k)
        t = latest("a", best[0])
        if t is None:
            return None
        ops[best[1]].t = t
        take("a", t)
        left.remove(best[1])
    for c in chains:
        if ops[c[-1]].t - ops[c[0]].t >= II:
            return None
    # stores ASAP
    for r in sorted(ROWS, key=lambda r: ops[f"VM{r}"].t):
        t = earliest("s", ops[f"VM{r}"].t + LAND["V"][1])
        ops[f"ST{r}"].t = t
        take("s", t)
    pm = {}
    for g, rows in (("pw0", ["A0", "B0", "A1", "B1"]), ("pw1", ["C0", "D0", "C1", "D1"])):
        ts = [ops[f"ST{r}"].t for r in rows]
        if max(ts) - min(ts) > II - 2:
            return None
        pm[g] = max(rows, key=lambda r: ops[f"ST{r}"].t)
    # counter: movs >= 3 before its pm store and landing after the previous pm store
    for g, ms in (("pw0", "MS0"), ("pw1", "MS1")):
        tp = ops[f"ST{pm[g]}"].t
        t = latest("s", tp - 3)
        if t is None or t + LAND["movs"][0] <= tp - II:
            return None
        ops[ms].t = t
        take("s", t)
    for k, d in (("SEL", min(ops["MS0"].t, ops["MS1"].t) - 1),):
        ops[k].t = latest("x", d)
        take("x", ops[k].t)
    ops["AND"].t = latest("x", ops["SEL"].t - 1)
    take("x", ops["AND"].t)
    ops["ADD"].t = latest("x", ops["AND"].t - 1)
    take("x", ops["ADD"].t)
    if max(ops["MS0"].t, ops["MS1"].t) - ops["SEL"].t >= II or ops["SEL"].t - ops["ADD"].t >= II:
        return None
    t0 = min(o.t for o in ops.values())
    for o in ops.values():
        o.t -= t0
    for r in ROWS:
        g = "pw0" if r[0] in "AB" else "pw1"
        o = ops[f"ST{r}"]
        if r == pm[g]:
            mr = "m0" if g == "pw0" else "m1"
            o.fmt = f"vst.conv.bf16.fp32\t{{res{r}}}, [{PTR[g]}], {mr}"
            o.reads = o.reads + [(mr, "mr", None, 0)]
        else:
            o.fmt = f"vst.conv.bf16.fp32\t{{res{r}}}, [{PTR[g]}, #{ROW_ADDR[r] - ROW_ADDR[pm[g]]}]"
    return ops, vcls, pm


def allocate(ops, vcls):
    """Circular-interval coloring of the renamed values. Returns {value: reg index} or None."""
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
             "Rpair": lambda i: [("r", i), ("r", i + 1)], "RpairM": lambda i: [("r", i), ("r", i + 1)], "Rlow": lambda i: [("r", i)], "Rany": lambda i: [("r", i)]}
    taken = {}
    reg = {}
    for v in sorted(life, key=lambda v: -(life[v][1] - life[v][0])):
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
    """Physical register units of a value (vector regs in x halves)."""
    fixed = {"cnt": [R_CNT], "t": [R_T], "mv": [R_MV], "m0": ["m0"], "m1": ["m1"], "mask": list(R_MASK),
             "m1d": [R_M1D], "m62": [R_M62], "m63": [R_M63], "seven": [R_SEVEN], "big": [R_BIG], "small": [R_SMALL],
             "cf32": [R_CF32], "cbf": [R_CBF], "bias": [f"x{X_BIAS}"], "ones": [f"x{2 * Y_ONES}", f"x{2 * Y_ONES + 1}"]}
    if v in fixed:
        return fixed[v]
    n = regname(vcls, reg, v, part)
    if n.startswith("y"):
        i = int(n[1:])
        return [f"x{2 * i}", f"x{2 * i + 1}"]
    return n.split(":")


def setup_ops(pm, trips):
    """Setup before the prologue: (cycle, text, writes [(value, unit list)], cls). Cycles are relative, < 0."""
    m0off = ROW_ADDR[pm["pw0"]]
    m1off = ROW_ADDR[pm["pw1"]]
    # (text, [(index of an earlier op, min distance)]); greedy packing into legal bundles
    seq = [
        (f"mov\t{SAVE[0][0]}, r8", []), (f"mov\t{SAVE[1][0]}, r9", []), (f"mov\t{SAVE[2][0]}, p6", []),  # 0 1 2
        ("movxm\tr16, #0x43434343", []), ("movxm\tr17, #0x3f800000", []), (f"mova\t{R_MV}, #{trips}", []),  # 3 4 5
        ("mov\tp4, p2", []), ("mov\tp5, p3", []), ("mov\tp6, p0", [(2, 1)]),                              # 6 7 8
        ("movxm\tm0, #0x200", []), ("movxm\tm1, #0x400", []), ("movxm\tm2, #%d" % m1off, []),             # 9 10 11
        ("padda\t[p4], m0", [(6, 3), (9, 3)]), ("padda\t[p5], m1", [(7, 3), (10, 3)]),                    # 12 13
        ("padda\t[p6], m2", [(8, 3), (11, 3)]), (f"padda\t[p0], #{m0off}", [(8, 1)]),                     # 14 15
        (f"vbcst.32\tx{X_BIAS}, r16", [(3, 4)]), (f"vbcst.32\ty{Y_ONES}, r17", [(4, 4)]),                 # 16 17
        (f"mova\t{R_CF32}, #0x31a", [(0, 1)]), (f"mova\t{R_CBF}, #0x36a", [(1, 1)]),                      # 18 19
        (f"movxm\t{R_MASK[0]}, #0x55555555", []), (f"movxm\t{R_MASK[1]}, #0x55555555", []),
        (f"mova\t{R_M1D}, #0x1d", []), (f"mova\t{R_M62}, #0x62", []), (f"mova\t{R_M63}, #0x63", []),
        (f"mova\t{R_SEVEN}, #7", []), (f"mova\t{R_SMALL}, #0x100", []), (f"movxm\t{R_BIG}, #0x900", []),
        (f"mova\t{R_CNT}, #0", []), ("movx\tcrunpacksize, #0x0", []),
        (f"movxm\tls, #{NAME}_loop", []), (f"movxm\tle, #{NAME}_lend", []),
        (f"add.nc\tlc, {R_MV}, #0", [(5, 3)]),
    ]
    at, bl = [], []
    for txt, deps in seq:
        t = max([at[j] + d for j, d in deps] + [0])
        while True:
            while len(bl) <= t:
                bl.append([])
            if len(bl[t]) < 3 and legal(" ;\t".join(bl[t] + [txt])):
                break
            t += 1
        bl[t].append(txt)
        at.append(t)
    n = len(bl) + 4          # pointer writes land before the prologue (+ 4 empty bundles of margin at most)
    last_ptr = max(at[i] for i in range(6, 16))
    n = max(len(bl), last_ptr + 4)
    b = bl + [[] for _ in range(n - len(bl))]
    consts = {f"vbcst.32\tx{X_BIAS}": ("bias", [f"x{X_BIAS}"], "M"),
              f"vbcst.32\ty{Y_ONES}": ("ones", [f"x{2 * Y_ONES}", f"x{2 * Y_ONES + 1}"], "M"),
              f"mova\t{R_CF32}": ("cf32", [R_CF32], "set"), f"mova\t{R_CBF}": ("cbf", [R_CBF], "set"),
              f"movxm\t{R_MASK[0]}": ("mask", [R_MASK[0]], "set"), f"movxm\t{R_MASK[1]}": ("mask", [R_MASK[1]], "set"),
              f"mova\t{R_M1D}": ("m1d", [R_M1D], "set"), f"mova\t{R_M62}": ("m62", [R_M62], "set"),
              f"mova\t{R_M63}": ("m63", [R_M63], "set"), f"mova\t{R_SEVEN}": ("seven", [R_SEVEN], "set"),
              f"mova\t{R_SMALL}": ("small", [R_SMALL], "set"), f"movxm\t{R_BIG}": ("big", [R_BIG], "set"),
              f"mova\t{R_CNT}": ("cnt", [R_CNT], "set"),
              "movxm\tr16": ("tmp16", ["r16"], "set"), "movxm\tr17": ("tmp17", ["r17"], "set"),
              "movxm\tm0": ("tm0", ["m0"], "set"), "movxm\tm1": ("tm1", ["m1"], "set"),
              f"mova\t{R_MV}": ("trips", [R_MV], "set")}
    out = []
    n = len(b)
    for i, bl in enumerate(b):
        for txt in bl:
            key = txt.split(",")[0]
            w = consts.get(key)
            out.append((i - n, txt, w))
    return out, n


def flat(ops, vcls, reg, pm, S):
    """Absolute timeline of all N_ITER iterations: list of (t, iteration, op, text)."""
    ev = []
    for i in range(N_ITER):
        for o in ops.values():
            ev.append((o.t + i * II, i, o, text_of(o, vcls, reg)))
    return ev


def check(ops, vcls, reg, pm, setup, S):
    """Independent check of the whole program timeline. Raises AssertionError on a violation."""
    ev = flat(ops, vcls, reg, pm, S)
    slots = {}
    for t, i, o, txt in ev:
        k = (t, o.slot)
        assert k not in slots, f"slot clash {k}: {slots[k]} / {txt}"
        slots[k] = txt
    # writes per unit: (land_lo, land_hi, value id)
    W = {}
    for t, txt, w in setup:
        if w:
            name, us, cls = w
            for u in us:
                W.setdefault(u, []).append((t + LAND[cls][0], t + LAND[cls][1], (name, None)))
    W.setdefault("r30", []).append((-99, -99, ("save8", None)))
    for t, i, o, txt in ev:
        for wv, part in o.writes:
            for u in phys_units(vcls, reg, wv, part):
                W.setdefault(u, []).append((t + LAND[o.cls][0], t + LAND[o.cls][1], (wv, i)))
    # setup reads of r16 / r17 (vbcst) are covered by the land rule of the later writes
    const_vals = {"mask", "m1d", "m62", "m63", "seven", "big", "small", "cf32", "cbf", "bias", "ones"}
    for t, i, o, txt in ev:
        for v, kind, part, dl in o.reads:
            vid = (v, None) if v in const_vals else (v, i + dl)
            if v == "cnt" and i + dl < 0:
                vid = ("cnt", None)
            r0, r1 = t + READ[kind][0], t + READ[kind][1]
            for u in phys_units(vcls, reg, v, part):
                mine = [x for x in W[u] if x[2] == vid]
                assert len(mine) == 1, f"{txt} @{t}: value {vid} in {u}: {mine}"
                lo, hi, _ = mine[0]
                assert hi <= r0, f"RAW {txt} @{t} it{i}: {vid} lands {hi} > read {r0}"
                for a, b_, other in W[u]:
                    if other != vid and not (b_ < lo or a > r1):
                        raise AssertionError(f"WAR {txt} @{t} it{i}: {vid} in {u} [{lo},{r1}] hit by {other} [{a},{b_}]")
    # setup: r16 / r17 read by the vbcst; their later writers must land after
    for t, txt, w in setup:
        if txt.startswith("vbcst"):
            src = txt.split(",")[1].strip()
            for a, b_, other in W.get(src, []):
                if other[1] is not None:
                    assert a > t + 1, f"setup {txt}: {src} overwritten at {a}"
    # addresses: simulate the pointers
    ptr = {"pw0": ROW_ADDR[pm["pw0"]], "pw1": ROW_ADDR[pm["pw1"]], "pq": 0, "pa0": 0, "pa1": 512, "pc0": 0, "pc1": 1024}
    last = {}
    mem_ev = sorted([e for e in ev if e[2].mem], key=lambda e: e[0])
    tt = [e[0] for e in mem_ev]
    for t, i, o, txt in mem_ev:
        p, which = o.mem
        assert last.get(p, -99) < t, f"two uses of {p} in one cycle at {t}"
        if p in ("pw0", "pw1"):
            assert t - last.get(p, -99) >= 1
            g, v0 = divmod(2 * i, 16)
            exp = g * 4096 + v0 * 128 + ROW_ADDR[which]
            if "], m" in txt:
                addr = ptr[p]
                assert addr == exp, f"{txt} it{i}: addr {addr} != {exp}"
                ptr[p] += 2304 if (i + 1) % 8 == 0 else 256
                last[p] = t + 1        # the post-modified pointer is used from t + 2 on
            else:
                off = int(txt.split("#")[1].rstrip("]"))
                assert ptr[p] + off == exp, f"{txt} it{i}: addr {ptr[p] + off} != {exp}"
                last[p] = t
        else:
            word = 2 * i + (which % 2 if p in ("pa0", "pa1") and False else 0)
            if p == "pq":
                exp = (2 * i + which) * 64
                step = 64
            elif p in ("pa0", "pa1"):
                exp = (512 if p == "pa1" else 0) + (2 * i + which // 2) * 4 + 2 * (which % 2)
                step = 2
            else:
                exp = (1024 if p == "pc1" else 0) + (2 * i + which) * 8
                step = 8
            assert ptr[p] == exp, f"{txt} it{i}: addr {ptr[p]} != {exp}"
            ptr[p] += step
            last[p] = t
    # setup slack: pointer setup lands before the first use
    first = min(tt)
    assert first >= 0
    return True


def build(seed, tries):
    rng = random.Random(seed)
    best = None
    combos = [frozenset(c) for c in __import__("itertools").combinations(ROWS, 3)]
    for _ in range(tries):
        srows = rng.choice(combos)
        s = schedule(srows, rng)
        if s is None:
            continue
        ops, vcls, pm = s
        reg = allocate(ops, vcls)
        if reg is None:
            continue
        span = max(o.t for o in ops.values()) + 1
        S = -(-span // II)
        score = (S, span)
        if best is None or score < best[0]:
            best = (score, srows, ops, vcls, pm, reg)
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
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"/tmp/dq_asm_bundle_{os.getpid()}.o").returncode == 0


def bundle_text(ops_at, full):
    if full:
        return " ;\t".join(ops_at.get(s, n) for s, n in FULL)
    if not ops_at:
        return "nop"
    t = " ;\t".join(ops_at.values())
    if legal(t):
        return t
    if set(ops_at) <= {s for s, _ in FULL}:
        t = " ;\t".join(ops_at.get(s, n) for s, n in FULL)
        if legal(t):
            return t
    raise AssertionError(f"no legal bundle for {ops_at}")


def emit(ops, vcls, reg, pm, fill, setup):
    span = max(o.t for o in ops.values()) + 1
    S = -(-span // II)
    trips = N_ITER - S + 1
    tl = {}
    for t, i, o, txt in flat(ops, vcls, reg, pm, S):
        tl.setdefault(t, {})[o.slot] = txt
    # kernel = window [(S-1) II, S II) of the timeline; check that it repeats
    k0 = (S - 1) * II
    for m in range(trips):
        for c in range(II):
            assert tl.get(k0 + m * II + c, {}) == tl.get(k0 + c, {}), f"kernel window {m} cycle {c} differs"
    stup, n = setup
    out = [f"\t.section\t.text.{NAME},\"ax\",@progbits", f"\t.globl\t{NAME}", "\t.p2align\t5", f"\t.type\t{NAME},@function",
           f"{NAME}:"]
    out += ["\t" + f for f in FILL[fill]]
    sb = {}
    for t, txt, w in stup:
        sb.setdefault(t, []).append(txt)
    for t in range(-n, 0):
        tx = " ;\t".join(sb.get(t, [])) or "nop"
        assert legal(tx), f"setup bundle illegal: {tx}"
        out.append("\t" + tx)
    for t in range(0, k0):
        out.append("\t" + bundle_text(tl.get(t, {}), False))
    out.append(f"{NAME}_loop:")
    for c in range(II):
        if c == II - 1:
            out.append(f"{NAME}_lend:")
        out.append("\t" + bundle_text(tl.get(k0 + c, {}), True))
    e0 = N_ITER * II + (S - 1) * II - (S - 1) * II  # epilogue starts after the last kernel window
    e0 = k0 + trips * II
    tend = max(tl)
    restore = [f"mov\tr8, {SAVE[0][0]}", f"mov\tr9, {SAVE[1][0]}", f"mov\tp6, {SAVE[2][0]}"]
    last_v = max(t for t in tl if "v" in tl[t])
    last_s = max(t for t in tl if "s" in tl[t])
    rmin = max(last_v + 3, last_s + 2)
    tret = max(tend - 5, e0)
    ep = {t: dict(tl.get(t, {})) for t in range(e0, tend + 1)}

    def fits(t, text):
        b = list(ep.get(t, {}).values()) + [text]
        return legal(" ;\t".join(b))

    base = {t: dict(b) for t, b in ep.items()}
    while True:
        ep = {t: dict(b) for t, b in base.items()}
        ok = fits(tret, "ret\tlr")
        if ok:
            ep.setdefault(tret, {})["c"] = "ret\tlr"
            for j, r in enumerate(restore):
                for t in range(max(tret + 1, rmin), tret + 6):
                    if fits(t, r):
                        ep.setdefault(t, {})[f"rs{j}"] = r
                        break
                else:
                    ok = False
        if ok:
            break
        tret += 1
    for t in range(e0, tret + 6):
        b = ep.get(t, {})
        tx = " ;\t".join(b.values()) if b else "nop"
        out.append("\t" + (tx if legal(tx) else bundle_text(b, False)))
    out += [f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}", f"\t.long\t{NAME}", "\t.byte\t0", ""]
    return out, S, trips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tries", type=int, default=4000)
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dq_words.s"))
    a = ap.parse_args()
    score, srows, ops, vcls, pm, reg = build(a.seed, a.tries)
    span = max(o.t for o in ops.values()) + 1
    S = -(-span // II)
    setup = setup_ops(pm, N_ITER - S + 1)
    check(ops, vcls, reg, pm, setup[0], S)
    fill = 0
    for _ in range(20):
        lines, S, trips = emit(ops, vcls, reg, pm, fill, setup)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        obj = f"/tmp/dq_asm_probe_{os.getpid()}.o"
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
    hdr = [f"// Generated by gen_dq_asm.py --seed {a.seed} --tries {a.tries}. Do not edit.",
           f"// II {II}, stages {S}, lc {trips}, S rows {sorted(srows)}, pm rows {pm}",
           "// " + " ".join(f"{k}@{ops[k].t}" for k in sorted(ops, key=lambda k: ops[k].t))]
    with open(a.o, "w") as f:
        f.write("\n".join(hdr) + "\n" + txt)
    print(f"wrote {a.o}: II {II} stages {S} lc {trips} loop @{lo} lend @{le} fill {fill} S rows {sorted(srows)}")


if __name__ == "__main__":
    main()
