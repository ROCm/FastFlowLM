#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_scales_asm.py - hand-scheduled AIE4 asm of the convert scales of dqmm_mxint8 (mx_scales.s).

    python3 gen_scales_asm.py [-o mx_scales.s]

C ABI: extern "C" void mx_scales(const uint8 *qw /*p0*/, bf16 *a2 /*p1*/, float *c2 /*p2*/, const bf16 *pick /*p3*/,
                                 uint8 *spill /*p4*/);
Same result as the C chunk_scales it replaces: a = bf16(S s), c = bf16(M m), c' = fp32(c - 128 a) for 8 groups x 64 rows,
a2 [b][rr][g] (zip 1), c2 [b][g][rr] (zip 4 of fp32), b = 2 s + h. The 16 staging rows of the scale bytes go to zb; one
one-hot MMAC per (h, group, s|m) picks 32 rows (the pick rows are stored in the order of use, see make_pick).
Only 4 accumulators are used (dmb28..31): they are saved to `spill` (1 KiB, 128 B aligned, not live) first and loaded
back at the end, so the fp32 sums of the leaf stay in the accumulators over the convert.
A greedy list scheduler places the ops in program order at the first cycle that meets the land / read windows;
X/Y registers come from a pool with liveness (a register is reused after the last read of its value).
"""
import argparse, os, re, subprocess, sys

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
NAME = "mx_scales"
II, ZIPD, SMD, PRIO0 = 8, 20, 10, 20
LD_DIST, LD_LAG = 2, -3
BEST = (8, 8, 0, 3, 0)  # II, ZIPD, SMD, LD_DIST, LD_LAG found by --search (230 cycles)  # pick load j not before MMAC j - LD_DIST + LD_LAG  # list order: block (h, s) at PRIO0 + II (4 h + s), its zips ZIPD later
DM = [f"dmb{28 + k}" for k in range(4)]
# land windows (first, last cycle a write can show) and read windows (cycles of a read after issue)
# HW bisect 2026-11-26: M land 2 gives wrong scales (M write shows late); V land 5 lets an M read see the old value. M (1,3) + V (6,6) is exact.
LAND = {"vld": (5, 5), "vldc": (5, 7), "mmac": (4, 8), "V": (6, 6), "S": (4, 4), "M": (1, 3), "za": (3, 3),
        "zb": (6, 6), "alu": (1, 1), "ptr": (1, 1)}
RD = {"V": (1, 2), "S": (0, 1), "M": (0, 1), "st": (0, 1), "mmac": (0, 1), "zb": (0, 0), "alu": (0, 0), "ptr": (0, 0)}
GUARD = int(os.environ.get("SC_GUARD", "1"))
for _kv in filter(None, os.environ.get("SC_OVR", "").split(";")):  # HW bisect knob: SC_OVR="LAND.M=1,3;RD.mmac=0,3"
    _k, _v = _kv.split("=")
    _t, _n = _k.split(".")
    {"LAND": LAND, "RD": RD}[_t][_n] = tuple(int(x) for x in _v.split(","))
FIXED_IN = {"p0_0", "p3_0", "p4", "p1", "p2"}


class Op:
    prio = 0

    def __init__(self, text, slots, land, dsts, srcs):
        self.prio = Op.prio
        self.text, self.slots = text, slots
        self.dsts = [d if len(d) == 3 else (d[0], d[1], land) for d in dsts]
        self.srcs = srcs
        self.after = []
        self.t = self.slot = None


def program(plain=False):
    ops, cls = [], {}
    Op.prio = 0

    def op(text, slots, land, dsts=(), srcs=()):
        ops.append(Op(text, slots, land, list(dsts), list(srcs)))

    consts = [("c_mm", "r8", "mova r8, #1", "a"), ("c_mul", "r10", "movx r10, #794", "x"),
              ("c_msc", "r12", "mova r12, #874", "a"), ("k8192", "r0", "movxm r0, #0x46000000", "xm"),
              ("k128", "r1", "movxm r1, #17152", "xm"), ("cr1", "crunpacksize", "movx crunpacksize, #1", "x"),
              ("cr2", "crintmmode", "movx crintmmode, #2", "x")]
    if not plain:
        consts += [("m52", "r2", "mova r2, #82", "a"), ("m53", "r3", "movx r3, #83", "x"),
                   ("m22", "r4", "mova r4, #34", "a"), ("m23", "r5", "movx r5, #35", "x")]
    for v, r, txt, sl in consts:
        cls[v] = r
        op(txt, (sl,), "alu", [(v, None)])
    for i in range(8):
        cls[f"i{i}_0"] = f"i{i}"
        op(f"movs i{i}, #{i}", ("s",), "alu", [(f"i{i}_0", None)])
    for k, d in enumerate(DM):  # spill dmb28..31
        cls[f"dm{k}_old"] = d
        for hh, nm in enumerate(("h", "l")):
            op(f"vst cmb{nm}{28 + k}, [p4, #{256 * k + 128 * hh}]", ("s",), None, [], [(f"dm{k}_old", None, "st")])
    cls["p0_0"] = "p0"
    for r in range(16):  # staging: 16 rows of 64 B -> 16 bit, inserted in za, then zb
        u = f"U{r}"
        cls[u], cls[f"p0_{r + 1}"] = "Y", "p0"
        op(f"vldb.unpack.2x {{{u}}}, unpacksign0, [p0], #64", ("b",), "vld", [(u, None), (f"p0_{r + 1}", None, "ptr")],
           [(f"p0_{r}", None, "ptr"), ("cr1", None, "alu")])
        iv = f"i{r % 8}_{r // 8}"
        cls[f"za{r}"] = "za"
        op(f"vmov za[i{r % 8}], {{{u}}}", ("m",), "za", [(f"za{r}", None)], [(u, None, "M"), (iv, None, "alu")])
        if r < 8:
            cls[f"i{r}_1"] = f"i{r}"
            op(f"add i{r}, i{r}, #8", ("x",), "alu", [(f"i{r}_1", None)], [(iv, None, "alu")])
    cls["zbv"] = "zb"
    op("vmov zb, za", ("m",), "zb", [("zbv", None)], [(f"za{r}", None, "zb") for r in range(16)])
    cls["m0v"], cls["p5_0"], cls["p5_1"] = "m0", "p5", "p5"
    op("movxm m0, #1024", ("xm",), "alu", [("m0v", None)])
    op("mov p5, p2", ("m",), "alu", [("p5_0", None)])
    op("padda [p5], m0", ("a",), "alu", [("p5_1", None)], [("p5_0", None, "alu"), ("m0v", None, "alu")])
    j, mm_ops = 0, []
    cls["p3_0"] = "p3"
    for h in range(2):
        Op.prio = PRIO0 + 4 * h * II - SMD
        for nm, off in (("S", 64 * h), ("M", 128 + 64 * h)):  # S13 = fp32(S) 2^13, M13 = fp32(M) 2^13 of half h
            raw, v = f"{nm}raw{h}", f"{nm}13_{h}"
            cls[raw], cls[v] = "Y", "Y"
            op(f"vlda.conv.fp32.bf16 {{{raw}}}, [p0, #{off}]", ("a",), "vldc", [(raw, None)], [("p0_16", None, "ptr")])
            op(f"vmul.f {{{v}}}, {{{raw}}}, r0, r10", ("v",), "V", [(v, None)],
               [(raw, None, "V"), ("k8192", None, "alu"), ("c_mul", None, "alu")])
        for s in range(4):
            b = 2 * s + h
            for g in range(2):
                for kind in ("a", "c"):
                    k = j % 4
                    Op.prio = PRIO0 + (4 * h + s) * II + 2 * g + (kind == "c")
                    x, dmv, sc = f"pk{j}", f"P{j}", ("S" if kind == "a" else "M") + f"13_{h}"
                    cls[x], cls[dmv], cls[f"p3_{j + 1}"] = "X", DM[k], "p3"
                    op(f"VLD {{{x}}}, [p3], #64", ("a", "b"), "vld", [(x, None), (f"p3_{j + 1}", None, "ptr")],
                       [(f"p3_{j}", None, "ptr")])
                    if j >= LD_DIST:
                        ops[-1].after.append((mm_ops[j - LD_DIST], LD_LAG))
                    op(f"mmac.f {DM[k]}, {DM[k]}, {{{x}}}, zb, r8", ("mm",), "mmac", [(dmv, None)],
                       [(x, None, "mmac"), ("zbv", None, "zb"), ("c_mm", None, "alu"), ("cr2", None, "alu")])
                    mm_ops.append(ops[-1])
                    f, bv = f"{kind}f{h}{s}{g}", f"{kind}b{h}{s}{g}"
                    cls[f], cls[bv] = "Y", "X"
                    op(f"vmul.f {{{f}}}, cmbl{28 + k}, {{{sc}}}, r10", ("v",), "V", [(f, None)],
                       [(dmv, None, "V"), (sc, None, "V"), ("c_mul", None, "alu")])
                    op(f"vconv.bf16.fp32 {{{bv}}}, {{{f}}}", ("s",), "S", [(bv, None)], [(f, None, "S")])
                    if kind == "c":
                        cf, cv = f"cbf{h}{s}{g}", f"c{h}{s}{g}"
                        cls[cf], cls[cv] = "Y", "Y"
                        op(f"vconv.fp32.bf16 {{{cf}}}, {{{bv}}}", ("m",), "M", [(cf, None)], [(bv, None, "M")])
                        op(f"vmsc.f {{{cv}}}, {{{cf}}}, {{ab{h}{s}{g}}}, r1, r12", ("v",), "V", [(cv, None)],
                           [(cf, None, "V"), (f"ab{h}{s}{g}", None, "V"), ("k128", None, "alu"),
                            ("c_msc", None, "alu")])
                    j += 1
            Op.prio = PRIO0 + (4 * h + s) * II + ZIPD
            if plain:
                for g in range(2):
                    g_idx = 2 * s + g
                    av, cv = f"ab{h}{s}{g}", f"c{h}{s}{g}"
                    op(f"vst {{{av}}}, [p1, #{(8 * h + g_idx - 8) * 64}]", ("s",), None, [], [(av, None, "st")])
                    ptr, off = ("p2", g_idx * 128) if h == 0 else ("p5", g_idx * 128)
                    op(f"vst {{{cv}}}, [{ptr}, #{off}]", ("s",), None, [],
                       [(cv, None, "st")] + ([("p5_1", None, "alu")] if h == 1 else []))
            else:
                za = f"zA{h}{s}"
                cls[za] = "Y"
                a0, a1 = f"ab{h}{s}0", f"ab{h}{s}1"
                for part, mode, mv in (("lo", "r2", "m52"), ("hi", "r3", "m53")):
                    op(f"vshuffle {{{za}.{part}}}, {{{a0}}}, {{{a1}}}, {mode}", ("m",), "M", [(za, part)],
                       [(a0, None, "M"), (a1, None, "M"), (mv, None, "alu")])
                op(f"vst {{{za}}}, [p1, #{128 * b}]", ("s",), None, [], [(za, None, "st")])
                c0, c1 = f"c{h}{s}0", f"c{h}{s}1"
                for q in range(2):
                    zc, src = f"zc{q}{h}{s}", ("lo" if q == 0 else "hi")
                    cls[zc] = "Y"
                    for part, mode, mv in (("lo", "r4", "m22"), ("hi", "r5", "m23")):
                        op(f"vshuffle {{{zc}.{part}}}, {{{c0}.{src}}}, {{{c1}.{src}}}, {mode}", ("m",), "M", [(zc, part)],
                           [(c0, src, "M"), (c1, src, "M"), (mv, None, "alu")])
                    ptr, off = ("p2", 256 * b + 128 * q) if b < 4 else ("p5", 256 * b + 128 * q - 1024)
                    op(f"vst {{{zc}}}, [{ptr}, #{off}]", ("s",), None, [],
                       [(zc, None, "st")] + ([("p5_1", None, "alu")] if b >= 4 else []))
    Op.prio = 10 ** 6
    for k, d in enumerate(DM):  # load dmb28..31 back after the last read of each
        for hh, nm in enumerate(("h", "l")):
            cls[f"dm{k}_new{hh}"] = d
            op(f"vlda cmb{nm}{28 + k}, [p4, #{256 * k + 128 * hh}]", ("a",), "vld", [(f"dm{k}_new{hh}", None)], [])
    return ops, cls


def parts_of(reg):
    if reg.startswith("y"):
        n = int(reg[1:])
        return [f"x{2 * n}", f"x{2 * n + 1}"]
    return [reg]


def schedule(ops, cls, t0):
    reads_left = {}
    for o in ops:
        for v, part, rc in o.srcs:
            reads_left[v] = reads_left.get(v, 0) + 1
    busy, landed, reg_of, last_read = set(), {}, {}, {}
    xfree = {f"x{i}": True for i in range(16)}

    def phys(v, part):
        r = reg_of[v]
        return r if part is None else f"x{2 * int(r[1:]) + (part == 'hi')}"

    def war_ok(reg, t, lo):  # a new write must land GUARD cycles after the last read of the old value
        return all(last_read.get(x, -99) + GUARD < t + lo for x in parts_of(reg))

    for o in sorted(ops, key=lambda o: o.prio):
        t = t0
        for a, off in o.after:
            if a.t is None:
                sys.exit("after: op not placed")
            t = max(t, a.t + off)
        for v, part, rc in o.srcs:
            if v in landed:
                t = max(t, landed[v] - RD[rc][0])
            elif not (v in FIXED_IN or v.endswith("_old")):
                sys.exit(f"{o.text}: source {v} not produced")
        chosen = []
        for v, part, ld in o.dsts:
            c = cls[v]
            if v in reg_of:
                chosen.append(reg_of[v])
            elif c == "Y" or c == "X":
                if c == "Y":
                    cands = [f"y{n}" for n in range(8) if xfree[f"x{2 * n}"] and xfree[f"x{2 * n + 1}"]]
                else:
                    cands = [f"x{n}" for n in range(16) if xfree[f"x{n}"]]
                cands = [r for r in cands if r not in chosen]
                if not cands:
                    sys.exit(f"{o.text}: no free {c} register")

                def tmin(reg):
                    tt = t
                    while not war_ok(reg, tt, LAND[ld][0]):
                        tt += 1
                    return tt
                chosen.append(min(cands, key=lambda reg: (tmin(reg), int(reg[1:]))))
            else:
                chosen.append(c)
        while True:
            ok = all(war_ok(reg, t, LAND[ld][0]) for reg, (v, part, ld) in zip(chosen, o.dsts))
            if ok:
                if o.slots == ("xm",):
                    if (t, "x") not in busy and (t, "m") not in busy:
                        busy |= {(t, "x"), (t, "m")}
                        o.slot = "xm"
                        break
                else:
                    free = [s for s in o.slots if (t, s) not in busy]
                    if free:
                        o.slot = free[0]
                        busy.add((t, o.slot))
                        break
            t += 1
        o.t = t
        for (v, part, ld), reg in zip(o.dsts, chosen):
            if v not in reg_of:
                reg_of[v] = reg
                for x in parts_of(reg):
                    if x in xfree:
                        xfree[x] = False
            landed[v] = max(landed.get(v, 0), t + LAND[ld][1])
        for v, part, rc in o.srcs:
            regs = parts_of(reg_of[v]) if (v in reg_of and part is None) else \
                [phys(v, part)] if v in reg_of else [cls[v]]
            for x in regs:
                last_read[x] = max(last_read.get(x, -99), t + RD[rc][1])
            reads_left[v] -= 1
            if reads_left[v] == 0 and v in reg_of and cls[v] in ("X", "Y"):
                for x in parts_of(reg_of[v]):
                    xfree[x] = True
    return reg_of


def render(o, reg_of):
    s = o.text
    if s.startswith("VLD"):
        s = ("vlda" if o.slot == "a" else "vldb") + s[3:]

    def rep(m):
        name = m.group(1)
        if "." in name:
            v, part = name.split(".")
            return f"x{2 * int(reg_of[v][1:]) + (part == 'hi')}"
        return reg_of[name]
    return re.sub(r"\{([A-Za-z0-9_.]+)\}", rep, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mx_scales.s"))
    ap.add_argument("--plain", action="store_true", help="emit dq_scales (linear a_s[h][g][32], c_s[h][g][32] for dq_words.s)")
    ap.add_argument("--search", action="store_true", help="search the list order knobs (slow) instead of the best known")
    args = ap.parse_args()
    global NAME, II, ZIPD, SMD, LD_DIST, LD_LAG
    if args.plain:
        NAME = "dq_scales"
    best = None
    import itertools
    space = itertools.product(range(4, 17), range(8, 40, 4), (0, 10), (1, 2, 3, 4), (-4, -2, 0)) if args.search else [BEST]
    for II, ZIPD, SMD, LD_DIST, LD_LAG in space:
            if True:
                ops, cls = program(plain=args.plain)
                try:
                    schedule(ops, cls, t0=0)
                except SystemExit:
                    continue
                T = max(o.t for o in ops) + 1
                if best is None or T < best[0]:
                    best = (T, II, ZIPD, SMD, LD_DIST, LD_LAG)
    T, II, ZIPD, SMD, LD_DIST, LD_LAG = best
    print(f"best order: II {II} ZIPD {ZIPD} SMD {SMD} LD {LD_DIST} {LD_LAG}: {T} cycles", file=sys.stderr)
    ops, cls = program(plain=args.plain)
    reg_of = schedule(ops, cls, t0=0)
    T = max(o.t for o in ops) + 1
    bundles = [[] for _ in range(T)]
    for o in ops:
        bundles[o.t].append(render(o, reg_of))
    # entry: save the callee-saved config registers before the constants overwrite them (r8, r10, r12)
    align_dir = "\t.p2align\t5" if args.plain else "\t.p2align\t4"
    end_align = ["\t.p2align\t5"] if args.plain else []
    out = [f"// Generated by gen_scales_asm.py. Do not edit.", "\t.text", f"\t.section\t.text.{NAME},\"ax\",@progbits",
           f"\t.globl\t{NAME}", align_dir, f"\t.type\t{NAME},@function", f"{NAME}:",
           "\tmov\tr27, r8", "\tmov\tr28, r10", "\tmov\tr29, r12"]
    out += ["\t" + (" ; ".join(b) if b else "nop") for b in bundles]
    out += ["\tret\tlr", "\tnop", "\tnop", "\tmov\tr8, r27", "\tmov\tr10, r28", "\tmov\tr12, r29"] + end_align + [
            f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}", f"\t.long\t{NAME}", "\t.byte\t0", ""]
    open(args.o, "w").write("\n".join(out))
    cnt = {}
    for o in ops:
        cnt[o.slot] = cnt.get(o.slot, 0) + 1
    print(f"{NAME}: {T} scheduled cycles + 3 entry + 6 ret; slot use {cnt}", file=sys.stderr)
    obj = args.o[:-2] + ".o"
    r = subprocess.run([os.path.join(PEANO, "clang"), "--target=aie4-none-unknown-elf", "-c", args.o, "-o", obj],
                       capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[:3000])
    os.remove(obj)


if __name__ == "__main__":
    main()
