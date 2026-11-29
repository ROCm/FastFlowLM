#!/usr/bin/env python3
"""gen_glu_asm.py - hand-scheduled AIE4 asm of the GLU tail of dqmm_mxint8 (glu_asm.s).

    python3 gen_glu_asm.py [-o glu_asm.s] [--seed S] [--tries N]

C ABI: extern "C" void mx_glu(const float *acc /*p0*/, const float *tbl /*p1*/, int8_t *y /*p2*/, int rows /*r0*/);
       extern "C" void mx_glus(bf16 *y /*p0*/, const float *tbl /*p1*/, int rows /*r0*/);
mx_glu: fp32 rows of 256 B [g 32 | u 32], g and u are rounded to bf16 first. mx_glus: bf16 rows of 128 B, in place.
tbl = fp32 [4][32], 128-B aligned: 24/17, 2.0, 1.0, -0.0. Row: e = 2^-|g log2e| (vbor with the -0.0 sign mask), d = e + 1, r = (c0 - d c1)(2 - d (c0 - d c1)),
sig = g < -0.0 ? e r : r (e = 1 at g = +-0, so this is bit-exact), h = bf16(bf16(g sig) u) as glu_tile in dqmm_mx.cc; then 1 conv push of fp32(h) (row [h36], 36 B).
Modulo schedule of one row (II), NB rows a ZOL trip with rotating registers. rows: a multiple of NB, >= P + NB (header).
Registers: r0 rows (read once, then r0 = 0), r2 log2e, r3 exp2 bias, r5 1.0, r7 c1, cfg r8 fp32 / r9 bf16 / r10 add; masks r17..r25. g is kept in cm for g sig, sel(1, e) in cm for its multiply (V ops read cm as the first multiplicand).
r8..r10 are kept in r27..r29. Fifo: p2 / sf / r26, r0 = 0.
HW rules (verified 2026-11-26, HW run; else the output is not bit-exact): a vst.push.conv reads its source up to
6 cycles late (GLU_STR=6); no S-slot vconv 1..6 cycles after a conv push (GLU_PW=6); no CH in the bundle of a push
(GLU_CH0=1). Default command: python3 gen_glu_asm.py (mx_glu II 14, mx_glus II 13).
"""
import argparse, os, random, subprocess, functools

PEANO = os.environ.get("PEANO_BIN", "/opt/aietools/lnx64.o/tools/peano/bin")
LAND = {"vld": (5, 5), "vldc": (5, 7), "M": (1, 2), "V": (5, 5), "S": (4, 4), "st": (0, 0)}
READ = {"Vm": (1, 2), "Va": (1, 2), "Mv": (0, 1), "Ms": (-1, 1), "Sv": (0, 1), "st": (0, int(os.environ.get("GLU_STR", "6")))}
EARLY = {"V", "vld", "vldc"}  # an M op reads a vector or load result 1 cycle early (V -> M gap 6)
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]
ALLOC_TRIES = 30
SCONV = {"CBG", "CBU", "CS", "CHB"}
CH0 = int(os.environ.get("GLU_CH0", "1"))  # no CH conv in the bundle of a push
PUMIN = int(os.environ.get("GLU_PUMIN", "0"))
PUD = int(os.environ.get("GLU_PUD", "99"))
PW = range(1, int(os.environ.get("GLU_PW", "6")) + 1)  # S conv not 1..PW cycles after a conv push
CONSTS = [("r2", "#0x3fb8aa3b"), ("r3", "#0x445fc010"), ("r5", "#0x3f800000"),
          ("r7", "#0x3ef0f0f1")]


class Op:
    def __init__(self, key, slot, cls, fmt, writes, reads, alap=False):
        self.key, self.slot, self.cls, self.fmt, self.writes, self.reads, self.alap = key, slot, cls, fmt, writes, reads, alap
        self.t, self.u = None, None


def template(mode):
    ops, vc = [], {}

    def add(key, slot, cls, fmt, w, r, alap=False, c="Y"):
        ops.append(Op(key, slot, cls, fmt, w, r, alap))
        for v in w:
            vc[v] = c

    if mode == "acc":
        add("LG", "ab", "vld", "{L}\t{gr}, [p0], #256", ["gr"], [])
        add("CBG", "s", "S", "vconv.bf16.fp32\t{gb}, {gr}", ["gb"], [("gr", "Sv")], c="X")
        add("CG", "m", "M", "vconv.fp32.bf16\t{g}, {gb}", ["g"], [("gb", "Mv")])
        add("LU", "ab", "vld", "{L}\t{ur}, [p4], #256", ["ur"], [], alap=True)
        add("CBU", "s", "S", "vconv.bf16.fp32\t{u}, {ur}", ["u"], [("ur", "Sv")], alap=True, c="X")
    else:
        add("LG", "a", "vldc", "vlda.conv.fp32.bf16\t{g}, [p0], #128", ["g"], [])
        add("LU", "ab", "vld", "{L}\t{u}, [p4], #128", ["u"], [], alap=True, c="X")
    add("MN", "v", "V", "vmul.f\t{a}, {g}, r2, r8", ["a"], [("g", "Vm")])
    add("LS", "ab", "vld", "{L}\t{sg}, [p1, #384]", ["sg"], [], alap=True)
    add("VBOR", "m", "M", "vbor\t{mn}, {a}, {sg}", ["mn"], [("a", "Mv"), ("sg", "Mv")])
    add("LZ", "ab", "vld", "{L}\t{z}, [p1, #384]", ["z"], [], alap=True)
    add("VLT", "m", "M", "vlt.fp32\t{mk}, {g}, {z}", ["mk"], [("g", "Mv"), ("z", "Mv")], c="K")
    add("SPG", "m", "M", "vmov\t{cg}, {g}", ["cg"], [("g", "Mv")], c="C")
    add("BIAS", "v", "V", "vadd.f\t{b}, {mn}, r3, r10", ["b"], [("mn", "Vm")])
    add("EXP", "m", "M", "vexp2.fp32\t{e}, {b}", ["e"], [("b", "Mv")])
    add("LONE", "ab", "vld", "{L}\t{one}, [p1, #256]", ["one"], [], alap=True)
    add("SEL", "m", "M", "vsel.32\t{f}, {one}, {e}, {mk}", ["f"], [("one", "Mv"), ("e", "Mv"), ("mk", "Ms")])
    add("SPL", "m", "M", "vmov\t{cf}, {f}", ["cf"], [("f", "Mv")], c="C")
    add("ADD1", "v", "V", "vadd.f\t{d}, {e}, r5, r10", ["d"], [("e", "Vm")])
    add("LC0", "ab", "vld", "{L}\t{c0}, [p1, #0]", ["c0"], [], alap=True)
    add("MSC1", "v", "V", "vmsc.f\t{rv0}, {c0}, {d}, r7, r8", ["rv0"], [("c0", "Va"), ("d", "Vm")])
    add("L2", "ab", "vld", "{L}\t{two}, [p1, #128]", ["two"], [], alap=True)
    add("MSC2", "v", "V", "vmsc.f\t{t}, {two}, {d}, {rv0}, r8", ["t"], [("two", "Va"), ("d", "Vm"), ("rv0", "Vm")])
    add("MUL", "v", "V", "vmul.f\t{rv}, {rv0}, {t}, r8", ["rv"], [("rv0", "Vm"), ("t", "Vm")])
    add("MULF", "v", "V", "vmul.f\t{sig}, {cf}, {rv}, r8", ["sig"], [("cf", "Vm"), ("rv", "Vm")])
    add("GS", "v", "V", "vmul.f\t{sp}, {cg}, {sig}, r8", ["sp"], [("cg", "Vm"), ("sig", "Vm")])
    add("CS", "s", "S", "vconv.bf16.fp32\t{s}, {sp}", ["s"], [("sp", "Sv")], c="X")
    add("SU", "v", "V", "vmul.f\t{h}, {s}, {u}, r9", ["h"], [("s", "Vm"), ("u", "Vm")])
    add("CHB", "s", "S", "vconv.bf16.fp32\t{hb}, {h}", ["hb"], [("h", "Sv")], c="X")
    add("CH", "m", "M", "vconv.fp32.bf16\t{hf}, {hb}", ["hf"], [("hb", "Mv")])
    add("PU0", "s", "st", "vst.push.288.conv.mxint8.fp32\t{hf}, r0, [p2, sf, r26]", [], [("hf", "st")])
    return ops, vc


def gap(w, kind):
    return LAND[w.cls][1] - READ[kind][0] + (1 if kind == "Mv" and w.cls in EARLY else 0)


def schedule(mode, II, rng):
    ops, vc = template(mode)
    prod = {v: o for o in ops for v in o.writes}
    cons = {}
    for o in ops:
        for v, kind in o.reads:
            cons.setdefault(v, []).append((o, kind))
    used = set()

    def haz(o, t):
        if o.key in SCONV:
            return any((t - p.t) % II in PW for p in ops if p.cls == "st" and p.t is not None)
        if o.key == "CH" and CH0:
            return any((t - p.t) % II == 0 for p in ops if p.cls == "st" and p.t is not None)
        if o.cls == "st":
            return any((c.t - t) % II in PW for c in ops if c.key in SCONV and c.t is not None) or (
                CH0 and any((c.t - t) % II == 0 for c in ops if c.key == "CH" and c.t is not None))
        return False

    def free(o, t):
        sl = ["a", "b"] if o.slot == "ab" else [o.slot]
        rng.shuffle(sl)
        for s in sl:
            if (s, t % II) not in used and not haz(o, t):
                return s
        return None

    def put(o, t, s):
        o.t, o.u = t, s
        used.add((s, t % II))

    for o in ops:  # forward: the chain
        if o.alap:
            continue
        t = 0
        for v, kind in o.reads:
            w = prod[v]
            if not w.alap:
                t = max(t, w.t + gap(w, kind))
        if o.key == "PU0":
            t += PUMIN
        if rng.random() < 0.15 and o.key != "PU0":
            t += rng.randint(1, 2)
        for d in range(II if o.key != "PU0" else PUD + 1):
            s = free(o, t + d)
            if s:
                put(o, t + d, s)
                break
        else:
            return None
    for o in reversed(ops):  # backward: the late loads and converts
        if not o.alap:
            continue
        dl = min(c.t - gap(o, kind) for v in o.writes for c, kind in cons[v])
        lb = max([prod[v].t + gap(prod[v], kind) for v, kind in o.reads if prod[v].t is not None] + [-99])
        if rng.random() < 0.15:
            dl -= rng.randint(1, 2)
        for d in range(II):
            if dl - d < lb:
                return None
            s = free(o, dl - d)
            if s:
                put(o, dl - d, s)
                break
        else:
            return None
    t0 = min(o.t for o in ops)
    for o in ops:
        o.t -= t0
    return ops, vc


def life_of(ops):
    life = {}
    for o in ops:
        for v in o.writes:
            life[v] = [o.t + LAND[o.cls][0], o.t + LAND[o.cls][1]]
    for o in ops:
        for v, kind in o.reads:
            life[v][1] = max(life[v][1], o.t + READ[kind][1])
    return life


UNITS = {"Y": [[f"x{2 * i}", f"x{2 * i + 1}"] for i in range(8)], "X": [[f"x{i}"] for i in range(16)],
         "K": [[f"r{i}"] for i in range(17, 26)], "C": [[f"cmal{i}"] for i in range(16)]}
NAMES = {"Y": [f"y{i}" for i in range(8)], "X": [f"x{i}" for i in range(16)], "K": [f"r{i}" for i in range(17, 26)], "C": [f"cmal{i}" for i in range(16)]}


def allocate(ops, vc, II, NB, rng):
    L = NB * II
    life = life_of(ops)
    if any(b - a + 1 > L for a, b in life.values()):
        return None
    arcs = {(v, k): (a + k * II, b + k * II) for v, (a, b) in life.items() for k in range(NB)}

    def clash(p, q):
        (a1, b1), (a2, b2) = arcs[p], arcs[q]
        return any(a1 <= b2 + m * L and a2 + m * L <= b1 for m in range(-3, 4))

    order = sorted(arcs, key=lambda p: (vc[p[0]] != "Y", -(arcs[p][1] - arcs[p][0]) + rng.random() * 3))
    taken, reg = {}, {}
    for p in order:
        cand = list(range(len(UNITS[vc[p[0]]])))
        rng.shuffle(cand)
        for i in cand:
            us = UNITS[vc[p[0]]][i]
            if all(not clash(p, q) for u in us for q in taken.get(u, [])):
                reg[p] = i
                for u in us:
                    taken.setdefault(u, []).append(p)
                break
        else:
            return None
    return reg


def text_of(o, vc, reg, NB, h):
    out = o.fmt.replace("{L}", "vlda" if o.u == "a" else "vldb")
    for v in set(o.writes) | {v for v, _ in o.reads}:
        out = out.replace("{" + v + "}", NAMES[vc[v]][reg[(v, h % NB)]])
    assert "{" not in out, out
    return out


def units_of(vc, reg, v, NB, h):
    return UNITS[vc[v]][reg[(v, h % NB)]]


def flat(ops, vc, reg, II, NB, n):
    return [(o.t + h * II, h, o, text_of(o, vc, reg, NB, h)) for h in range(n) for o in ops]


def check(ops, vc, reg, II, NB, n):
    ev = flat(ops, vc, reg, II, NB, n)
    slots = {}
    for t, h, o, txt in ev:
        k = (t, o.u)
        assert k not in slots, f"slot clash {k}: {slots[k]} / {txt}"
        slots[k] = (txt, o)
    for t, h, o, txt in ev:  # no S conversion 1..PW cycles after a conv push
        if o.cls == "st":
            for d in PW:
                x = slots.get((t + d, "s"))
                assert not x or x[1].key not in SCONV, f"push hazard {txt} @{t} / {x[0]}"
            x = slots.get((t, "m"))
            assert not CH0 or not x or x[1].key != "CH", f"push/CH hazard {txt} @{t} / {x[0]}"
    prod = {v: o for o in ops for v in o.writes}
    W = {}
    for t, h, o, txt in ev:
        for v in o.writes:
            for u in units_of(vc, reg, v, NB, h):
                W.setdefault(u, []).append((t + LAND[o.cls][0], t + LAND[o.cls][1], (v, h)))
    for t, h, o, txt in ev:
        for v, kind in o.reads:
            r0, r1 = t + READ[kind][0], t + READ[kind][1]
            early = 1 if kind == "Mv" and prod[v].cls in EARLY else 0
            for u in units_of(vc, reg, v, NB, h):
                mine = [x for x in W[u] if x[2] == (v, h)]
                assert len(mine) == 1, f"{txt} @{t}: {(v, h)} in {u}: {mine}"
                lo, hi, _ = mine[0]
                assert hi + early <= r0, f"RAW {txt} @{t} row {h}: {v} lands {hi} > read {r0}"
                for a, b, other in W[u]:
                    assert other == (v, h) or b < lo or a > r1, f"WAR {txt} @{t} row {h}: {v} in {u} [{lo},{r1}] hit by {other} [{a},{b}]"
    pushes = [(t, h, o.key) for t, h, o, txt in sorted(ev, key=lambda e: e[0]) if o.cls == "st"]
    assert len({t for t, _, _ in pushes}) == n
    assert [(h, k) for _, h, k in pushes] == [(h, "PU0") for h in range(n)], "push order"


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                          capture_output=True, text=True)


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"/tmp/glu_asm_bundle_{os.getpid()}.o").returncode == 0


def bundle_text(at, full):
    if full:
        return " ;\t".join(at.get(s, n) for s, n in FULL)
    if not at:
        return "nop"
    t = " ;\t".join(at.values())
    if legal(t):
        return t
    t = " ;\t".join(at.get(s, n) for s, n in FULL)
    assert legal(t), f"no legal bundle for {at}"
    return t


def pack(seq):
    """Greedy bundles of a list of (text, [(index, min distance)])."""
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
    return [" ;\t".join(b) if b else "nop" for b in bl]


def setup_lines(name, mode, NB, P):
    seq = [(f"mova\tr25, #-{NB.bit_length() - 1}", []), ("lshl\tr24, r0, r25", [(0, 1)]),
           (f"add.nc\tlc, r24, #-{P // NB}", [(1, 1)])]
    for k in range(3):
        seq.append((f"mov\tr{27 + k}, r{8 + k}", []))
    seq += [("mova\tr8, #0x31a", [(3, 1)]), ("mova\tr9, #0x36a", [(4, 1)]), ("mova\tr10, #0", [(5, 1)])]
    seq += [(f"movxm\t{r}, {v}", [(1, 1)]) for r, v in CONSTS]
    seq += [("mova\tr0, #0", [(1, 1)]), ("mova\tr26, #0", []), ("movx\tcrf2bconvebs, #0x2", []), ("mov\tp3, p0", []),
            ("mov\tp4, p0", [])]
    seq.append((f"padda\t[p4], #{128 if mode == 'acc' else 64}", [(len(seq) - 1, 2)]))
    if mode != "acc":
        seq.append(("mov\tp2, p0", []))
    seq += [(f"movxm\tls, #{name}_loop", []), (f"movxm\tle, #{name}_lend", [])]
    return pack(seq)


def emit(name, mode, ops, vc, reg, II, NB, fill):
    span = max(o.t for o in ops) + 1
    S = -(-span // II)
    P = -(-(S - 1) // NB) * NB
    L = NB * II
    n = P + 2 * NB
    tl = {}
    for t, h, o, txt in flat(ops, vc, reg, II, NB, n):
        tl.setdefault(t, {})[o.u] = txt
    k0 = P * II
    for c in range(L):
        assert tl.get(k0 + c, {}) == tl.get(k0 + L + c, {}), f"kernel window cycle {c} differs"
    out = [f"\t.section\t.text.{name},\"ax\",@progbits", f"\t.globl\t{name}", "\t.p2align\t5",
           f"\t.type\t{name},@function", f"{name}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\t" + l for l in setup_lines(name, mode, NB, P)]
    out += ["\tnop"] * max(0, 6 - k0)
    for t in range(0, k0):
        out.append("\t" + bundle_text(tl.get(t, {}), False))
    out.append(f"{name}_loop:")
    for c in range(L):
        if c == L - 1:
            out.append(f"{name}_lend:")
        out.append("\t" + bundle_text(tl.get(k0 + c, {}), True))
    tend = max(tl)
    for t in range(k0 + 2 * L, tend + 1):
        out.append("\t" + bundle_text(tl.get(t, {}), False))
    out += ["\tnop"] * 4 + ["\tvst.flush\t[p2, sf, r26]", "\tret\tlr"]
    out += [f"\tmov\tr{8 + k}, r{27 + k}" for k in range(3)] + ["\tnop"] * 2
    out += [f".L{name}_end:", f"\t.size\t{name}, .L{name}_end-{name}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{name}", f"\t.long\t{name}", "\t.byte\t0", ""]
    return out, S, P


def build(mode, seed, tries, iis, nbs):
    rng = random.Random(seed)
    for II in iis:
        best = None
        for _ in range(tries):
            s = schedule(mode, II, rng)
            if s is None:
                continue
            ops, vc = s
            span = max(o.t for o in ops) + 1
            for NB in nbs:
                reg = next((r for r in (allocate(ops, vc, II, NB, rng) for _ in range(ALLOC_TRIES)) if r), None)
                if reg is None:
                    continue
                S = -(-span // II)
                P = -(-(S - 1) // NB) * NB
                score = (NB, P, span)
                if best is None or score < best[0]:
                    best = (score, [(o.key, o.t, o.u) for o in ops], vc, reg, NB)
                break
        if best:
            ops, _ = template(mode)
            pos = {k: (t, u) for k, t, u in best[1]}
            for o in ops:
                o.t, o.u = pos[o.key]
            return II, (best[0], ops, best[2], best[3], best[4])
    raise AssertionError("no schedule")


def gen(name, mode, seed, tries, iis, nbs):
    II, (score, ops, vc, reg, NB) = build(mode, seed, tries, iis, nbs)
    span = score[2]
    check(ops, vc, reg, II, NB, 40)
    fill = 0
    for _ in range(20):
        lines, S, P = emit(name, mode, ops, vc, reg, II, NB, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        obj = f"/tmp/glu_asm_probe_{os.getpid()}.o"
        r = assemble(txt, obj)
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        lo, le = syms[f"{name}_loop"] - syms[name], syms[f"{name}_lend"] - syms[name]
        if lo % 32 == 0 and le % 32 == 0:
            break
        fill = (fill + (32 - lo % 32)) % 32
    else:
        raise AssertionError("no ZOL alignment")
    hdr = [f"// {name}: II {II}, NB {NB} rows a trip, span {span}, P {P}: rows % {NB} == 0, rows >= {P + NB}.",
           "// " + " ".join(f"{o.key}@{o.t}{o.u}" for o in sorted(ops, key=lambda o: o.t))]
    print(f"{name}: II {II} NB {NB} span {span} P {P} loop @{lo} lend @{le} fill {fill}")
    return hdr, lines



def emit_plain(name, fill):
    out = [f"\t.section\t.text.{name},\"ax\",@progbits", f"\t.globl\t{name}", "\t.p2align\t5", f"\t.type\t{name},@function", f"{name}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\tmov\tp2, p1 ;\tmova\tr2, #-2", "\tlshl\tr1, r0, r2 ;\tmova\tr26, #0", "\tmovx\tcrf2bconvebs, #2",
            f"\tmova\tr0, #0 ;\tmovxm\tls, #{name}_loop", "\tadd.nc\tlc, r1, #-1", f"\tmovxm\tle, #{name}_lend"]
    for k in range(5): out.append(f"\tvlda\ty{k}, [p0], #128")
    out.append(f"{name}_loop:")
    for c in range(8):
        if c == 7: out.append(f"{name}_lend:")
        out.append("\t" + bundle_text({"a": f"vlda\ty{(5 + c) % 8}, [p0], #128", "s": f"vst.push.288.conv.mxint8.fp32\ty{c}, r0, [p2, sf, r26]"}, True))
    for e in range(3): out.append(f"\tvlda\ty{5 + e}, [p0], #128 ;\tvst.push.288.conv.mxint8.fp32\ty{e}, r0, [p2, sf, r26]")
    for e in range(3, 8): out.append(f"\tvst.push.288.conv.mxint8.fp32\ty{e}, r0, [p2, sf, r26]")
    out += ["\tnop"] * 6 + ["\tvst.flush\t[p2, sf, r26]", "\tret\tlr"] + ["\tnop"] * 5 + [f".L{name}_end:", f"\t.size\t{name}, .L{name}_end-{name}", ""]
    return out

def emit_rows(name, fill):
    out = [f"\t.section\t.text.{name},\"ax\",@progbits", f"\t.globl\t{name}", "\t.p2align\t5", f"\t.type\t{name},@function", f"{name}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\tmov\tp2, p0 ;\tmova\tr2, #-2", "\tlshl\tr1, r0, r2 ;\tmova\tr26, #0", "\tmovx\tcrf2bconvebs, #2",
            f"\tmova\tr0, #0 ;\tmovxm\tls, #{name}_loop", "\tadd.nc\tlc, r1, #-1", f"\tmovxm\tle, #{name}_lend"]
    for k in range(7): out.append(f"\tvlda.conv.fp32.bf16\ty{k}, [p0], #64")
    out.append(f"{name}_loop:")
    for c in range(9):
        if c == 8: out.append(f"{name}_lend:")
        ops_at = {}
        if c == 0: ops_at["a"] = "vlda.conv.fp32.bf16\ty7, [p0], #64"
        elif c >= 2: ops_at["a"] = f"vlda.conv.fp32.bf16\ty{c - 2}, [p0], #64"
        if c < 8: ops_at["s"] = f"vst.push.288.conv.mxint8.fp32\ty{c}, r0, [p2, sf, r26]"
        out.append("\t" + bundle_text(ops_at, True))
    out.append("\tvlda.conv.fp32.bf16\ty7, [p0], #64 ;\tvst.push.288.conv.mxint8.fp32\ty0, r0, [p2, sf, r26]")
    for e in range(1, 8): out.append(f"\tvst.push.288.conv.mxint8.fp32\ty{e}, r0, [p2, sf, r26]")
    out += ["\tnop"] * 6 + ["\tvst.flush\t[p2, sf, r26]", "\tret\tlr"] + ["\tnop"] * 5 + [f".L{name}_end:", f"\t.size\t{name}, .L{name}_end-{name}", ""]
    return out

def gen_simple(name, fn):
    fill = 0
    for _ in range(20):
        lines = fn(name, fill)
        r = assemble("\t.text\n" + "\n".join(lines) + "\n", f"/tmp/glu_s_{os.getpid()}.o")
        assert r.returncode == 0, r.stderr[:2000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", f"/tmp/glu_s_{os.getpid()}.o"], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        lo, le = syms[f"{name}_loop"] - syms[name], syms[f"{name}_lend"] - syms[name]
        if lo % 32 == 0 and le % 32 == 0:
            print(f"{name}: loop @{lo} lend @{le} fill {fill}")
            return [f"// {name}: loop @{lo} lend @{le}"], lines
        fill = (fill + (32 - lo % 32)) % 32
    raise AssertionError("no ZOL alignment")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tries", type=int, default=6000)
    ap.add_argument("--ii", default="13,14")
    ap.add_argument("--nb", default="2,4")
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "glu_asm.s"))
    ap.add_argument("-s", default=None)
    a = ap.parse_args()
    so = a.s or os.path.join(os.path.dirname(os.path.abspath(a.o)), "glus_asm.s")
    iis = [int(x) for x in a.ii.split(",")]
    nbs = [int(x) for x in a.nb.split(",")]
    ban = f"// Generated by gen_glu_asm.py --seed {a.seed} --tries {a.tries} --ii {a.ii} --nb {a.nb}. Do not edit."
    h1, l1 = gen("mx_glu", "acc", a.seed, a.tries, [x for x in iis if x >= 14] or iis, nbs)
    hp, lp = gen_simple("mx_plain", emit_plain)
    open(a.o, "w").write("\n".join([ban] + h1 + hp + ["\t.text"] + l1 + lp) + "\n")
    h2, l2 = gen("mx_glus", "bf16", a.seed, min(a.tries, 2000), iis, nbs)
    hr, lr = gen_simple("mx_rows_asm", emit_rows)
    open(so, "w").write("\n".join([ban] + h2 + hr + ["\t.text"] + l2 + lr) + "\n")
    print(f"wrote {a.o} and {so}")

if __name__ == "__main__":
    main()
