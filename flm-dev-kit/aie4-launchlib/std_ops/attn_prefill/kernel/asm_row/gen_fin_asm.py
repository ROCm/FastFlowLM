#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_fin_asm.py -- the gate finalize of attn_prefill_row as a modulo-scheduled asm leaf (fin_asm.s).

    extern "C" void attn_fin_asm(bfloat16 *g, const float *y, const float *l, int n);     p0 p1 p2, r0

For each row i = 0 .. n-1 (one vector of 32 lanes a row; g rows are HEAD_DIM bf16 = 512 B apart, y rows 64 fp32):
    z = g[i] (-log2e hi) + g[i] (-log2e lo)          (bf16 products, as finalize() in C)
    e = exp2(min(z, 64)),  d = (1 + e) l[i]
    r = 1 / d  (seed 0x7EF311C7 - bits(d), 2 Newton steps: c1 = 1 - d r0, r1 = r0 + r0 c1, r2 = r1 + r1 c1^2)
    g[i] = bf16(y[i] r)                               (in place)
The C caller makes 8 calls a chunk (4 d tiles x 2 halves of 32 lanes).

No prologue and no epilogue: the loop runs n + S trips of the whole body (S = the stage of the store).
The trips before iteration 0 store garbage; the store pointer stays on row 0 for them (the step of the store
comes from a table: M0_ZEROS zeros, then 512), and row 0 was loaded before. The y and l loads of a late stage start
before the row block (their pointers start S_LY and S_LS rows early: they read only). The last trips read
rows after the block (no store).

Model (as gen_rms_gated_asm.py, HW-verified there): vector load and vec op (vmul.f, vmac.f, vmsc.f, vadd.f)
land at +5; mv-slot ops (vmin, vexp2, vsub.32) land at +1 or +2 (+1 slack); an mv op that reads a vec result
reads 1 cycle early (gap 6); lda +4. A read sees the newest write that has landed.
HW 2026-11-17: an `lda m0` 4 cycles before the vst that post-modifies by m0 is too late (the vst used the old
m0: each row got the next row). 6 cycles (M0_MARGIN 2) is right. vexp2.fp32 needs the input + 0x445fc010 (as Peano).
Run: python3 gen_fin_asm.py [out.s]     (PEANO_BIN: the Peano bin dir)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../../common"))
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from asmgen import FILL, Kernel  # noqa: E402

PEANO = os.environ.get("PEANO_BIN", "/opt/aietools/lnx64.o/tools/peano/bin")
II = int(os.environ.get("FIN_II", "9"))    # 9: HW PASS (2026-11-17); the v-slot bound is 9 (9 vec ops a row)
NREF = 12             # real iterations on the time line of the check
NMAX = 64             # largest n (the step table)
NAME = "attn_fin_asm"
CFG_BF16, CFG_FP32, CFG_ADD = 874, 794, 0
HI_BF16, LO_BF16 = -0x4047, 0x3b2c          # bf16 -1.4453125 and -1.4426950408889634 + 1.4453125
ONE_F = 0x3f800000
G_STEP, Y_STEP = 512, 256                   # bytes from a row to the next: g (HEAD_DIM bf16), y (64 fp32)
TAB_HI, TAB_MAGIC, TAB_ONE, TAB_BIAS = 0, 128, 256, 384
# VEXP2.fp32 reads its input as a fixed-point word: Peano adds BIAS (fp32 895.0009765625) after the clamp.
# Here the bias is the accumulator of the first product, and the clamp is 64 + BIAS.
BIAS_F, CLAMP_F = 0x445fc010, 0x446fc010

LAND = {"vld": 5, "vec": 5, "mv": 1, "lda": 4, "vst": 0}
READ = {"put": 0, "vst": 0, "src": 1, "acc": 2, "mput": -1}
SLACK = 1
M0_MARGIN = int(os.environ.get("FIN_M0_MARGIN", "2"))   # extra cycles from lda m0 to the vst that adds it (AGU)


class Op:
    def __init__(self, name, unit, slots, text, reads=(), writes=(), alap=False):
        self.name, self.unit, self.slots, self.text = name, unit, slots, text
        self.reads, self.writes, self.alap = list(reads), list(writes), alap
        self.t = self.slot = None


OPS, CLS, PROD = [], {}, {}


def op(name, unit, slots, text, reads=(), writes=(), **kw):
    o = Op(name, unit, slots, text, reads, writes, **kw)
    OPS.append(o)
    for w in o.writes:
        PROD.setdefault(w[0], []).append(o)
    return o


def wlat(o, v):
    for w in o.writes:
        if w[0] == v and len(w) > 2:
            return w[2]
    return LAND[o.unit]


def wlat_min(o, v):
    for w in o.writes:
        if w[0] == v and len(w) > 3:
            return w[3]
    return wlat(o, v)


def define():
    OPS.clear(), CLS.clear(), PROD.clear()
    for v in "bias t0 t1 hi t2 e e1 d magic r0 c1 r1v c2 r2v yf yv".split():
        CLS[v] = "y"
    CLS["gx"] = "x"
    A, B, V, S, M = "a", "b", "v", "s", "m"
    ld = ((A,), (B,))
    op("LG", "vld", ld, "{ld}\t{gx}, [p0], m1", [], [("gx", "all")])
    op("LBIAS", "vld", ld, f"{{ld}}\t{{bias}}, [p5, #{TAB_BIAS}]", [], [("bias", "all")], alap=True)
    op("CZ", "vec", ((V,),), "vmac.f\t{t0}, {bias}, {gx}, r1, r8", [("bias", "acc"), ("gx", "src")],
       [("t0", "all")])
    op("TM", "vec", ((V,),), "vmac.f\t{t1}, {t0}, {gx}, r2, r8", [("t0", "acc"), ("gx", "src")], [("t1", "all")])
    op("LHI", "vld", ld, f"{{ld}}\t{{hi}}, [p5, #{TAB_HI}]", [], [("hi", "all")], alap=True)
    op("MN", "mv", ((M,),), "vmin_ge.fp32\t{t2}, r16, {t1}, {hi}", [("t1", "mput"), ("hi", "put")], [("t2", "all")])
    op("EXP", "mv", ((M,),), "vexp2.fp32\t{e}, {t2}", [("t2", "put")], [("e", "all", 2, 1)])
    op("A1", "vec", ((V,),), "vadd.f\t{e1}, {e}, r4, r10", [("e", "src"), ("e", "acc")], [("e1", "all")])
    op("DL", "vec", ((V,),), "vmul.f\t{d}, {e1}, r3, r9", [("e1", "src")], [("d", "all")])
    op("LMAGIC", "vld", ld, f"{{ld}}\t{{magic}}, [p5, #{TAB_MAGIC}]", [], [("magic", "all")], alap=True)
    op("M1", "mv", ((M,),), "vsub.32\t{r0_lo}, {magic_lo}, {d_lo}", [("magic", "put"), ("d", "mput")],
       [("r0", "lo", 2, 1)])
    op("M2", "mv", ((M,),), "vsub.32\t{r0_hi}, {magic_hi}, {d_hi}", [("magic", "put"), ("d", "mput")],
       [("r0", "hi", 2, 1)])
    op("N1", "vec", ((V,),), "vmsc.f\t{c1}, {one}, {d}, {r0}, r9", [("one", "acc"), ("d", "src"), ("r0", "src")],
       [("c1", "all")])
    op("N2", "vec", ((V,),), "vmac.f\t{r1v}, {r0}, {r0}, {c1}, r9", [("r0", "acc"), ("r0", "src"), ("c1", "src")],
       [("r1v", "all")])
    op("N3", "vec", ((V,),), "vmul.f\t{c2}, {c1}, {c1}, r9", [("c1", "src")], [("c2", "all")])
    op("N4", "vec", ((V,),), "vmac.f\t{r2v}, {r1v}, {r1v}, {c2}, r9",
       [("r1v", "acc"), ("r1v", "src"), ("c2", "src")], [("r2v", "all")])
    op("LY", "vld", ld, f"{{ld}}\t{{yf}}, [p1], #{Y_STEP}", [], [("yf", "all")], alap=True)
    op("Y", "vec", ((V,),), "vmul.f\t{yv}, {yf}, {r2v}, r9", [("yf", "src"), ("r2v", "src")], [("yv", "all")])
    op("STY", "vst", ((S,),), "vst.conv.bf16.fp32\t{yv}, [p4], m0", [("yv", "vst")], [])
    op("LS", "lda", ((A,),), "lda\tr3, [p2], #4", [], [], alap=True)      # l[i] for DL
    op("LM0", "lda", ((A,),), f"lda\tm0, [p3], #4", [], [], alap=True)   # the store step for STY


def dep_lat(prod, v):
    lat = wlat(prod, v)
    return lat + (SLACK if lat == 1 else 0)


def consumers(v):
    return [(o, kind) for o in OPS for w, kind in o.reads if w == v]


def schedule():
    by = {o.name: o for o in OPS}
    use = {s: [None] * II for s in "abvsm"}
    use["m"][II - 1] = "LAST"      # the last loop bundle is the 32-byte form: no mv-slot op

    def place(o, t):
        for alt in o.slots:
            if all(use[s][t % II] is None for s in alt):
                for s in alt:
                    use[s][t % II] = o.name
                o.t, o.slot = t, alt
                return True
        return False

    def ready(o):
        t = 0
        for v, kind in o.reads:
            for p in PROD.get(v, []):
                if p.t is not None:
                    t = max(t, p.t + dep_lat(p, v) - READ[kind])
        return t

    for name in "LG CZ TM MN EXP A1 DL M1 M2 N1 N2 N3 N4 Y STY".split():
        o = by[name]
        t = ready(o)
        while (name == "STY" and t % II < 2) or not place(o, t):
            t += 1
    for name in "LY LS LM0 LHI LMAGIC LBIAS".split():
        o = by[name]
        if name == "LS":
            dl = by["DL"].t - LAND["lda"]
        elif name == "LM0":
            dl = by["STY"].t - LAND["lda"] - M0_MARGIN
        else:
            dl = min(c.t + READ[kind] - dep_lat(o, v) for v, *_ in o.writes for c, kind in consumers(v))
        t = dl
        while not place(o, t):
            t -= 1
    shift = -min(o.t for o in OPS)
    for o in OPS:
        o.t += shift
    assert by["LG"].t == 0, "LG must be the first op (stage 0, offset 0)"


def intervals():
    iv = {}
    for v in CLS:
        land = min(p.t + wlat_min(p, v) for p in PROD[v])
        last = max(c.t + READ[kind] for c, kind in consumers(v))
        if v == "yv":
            last += 1      # the source of a vst.conv keeps its value one cycle after the store (skill rule)
        iv[v] = (land, last)
    bad = {v: (a, b) for v, (a, b) in iv.items() if b - a + 1 > II}
    assert not bad, f"values live longer than II {II}: {bad}"
    return iv


def allocate(iv):
    """value -> the x halves; arcs mod II on the 16 halves; y7 (x14, x15) holds ONE."""
    occ = [[False] * II for _ in range(16)]
    occ[14] = occ[15] = [True] * II
    order = sorted(iv, key=lambda v: -(iv[v][1] - iv[v][0]))
    asg = {}

    def cells(v):
        a, b = iv[v]
        return [t % II for t in range(a, b + 1)]

    def rec(i):
        if i == len(order):
            return True
        v = order[i]
        for k in range(7):
            hs = [2 * k, 2 * k + 1]     # an x value also takes the whole y register (as gen_rms_gated_asm.py)
            if all(not occ[h][c] for h in hs for c in cells(v)):
                for h in hs:
                    for c in cells(v):
                        occ[h][c] = True
                asg[v] = hs
                if rec(i + 1):
                    return True
                for h in hs:
                    for c in cells(v):
                        occ[h][c] = False
        return False

    assert rec(0), "register allocation failed"
    return asg


def build_kernel():
    define()
    schedule()
    iv = intervals()
    asg = allocate(iv)
    reg = {v: (f"x{h[0]}" if CLS[v] == "x" else f"y{h[0] // 2}") for v, h in asg.items()}
    reg["one"] = "y7"
    by = {o.name: o for o in OPS}
    stage = {o.name: o.t // II for o in OPS}
    S = stage["STY"]
    assert S == max(stage.values()), "the store must be in the last stage"
    assert by["STY"].t % II >= 2, "a garbage store of trip 0 must come after the load of row 0"
    # the STY of iteration i adds the m0 of the LM0 of iteration i - DM0 (the newest that has landed);
    # that LM0 runs in trip i - DM0 + stage(LM0) and reads steps[that trip]: zeros for the trips of i < 0
    m0lat = LAND["lda"] + M0_MARGIN
    dm0 = 0
    while (-dm0) * II + by["LM0"].t + m0lat > by["STY"].t:
        dm0 += 1
    global M0_SHIFT, M0_ZEROS
    M0_SHIFT, M0_ZEROS = dm0, stage["LM0"] - dm0
    assert M0_ZEROS >= 0, (M0_SHIFT, stage["LM0"])

    def text(o):
        m = {"ld": "vlda" if o.slot == ("a",) else "vldb", "one": "y7"}
        for v, r in reg.items():
            m[v] = r
            if r[0] == "y":
                m[v + "_lo"], m[v + "_hi"] = f"x{2 * int(r[1:])}", f"x{2 * int(r[1:]) + 1}"
        return o.text.format(**m)

    k = Kernel(NAME)
    body = {}
    for o in OPS:
        body.setdefault(o.t % II, {})[o.slot[0]] = text(o)
    # setup: config words (r8..r10 are callee-saved: kept in r27..r29), scalars, pointers, ONE, ZOL
    T0 = -15
    setup = [
        (0, "xm", "mov\tr27, r8"), (0, "a", f"mova\tr8, #{CFG_BF16}"),
        (1, "xm", "mov\tr28, r9"), (1, "a", f"mova\tr9, #{CFG_FP32}"),
        (2, "xm", "mov\tr29, r10"), (2, "a", f"mova\tr10, #{CFG_ADD}"),
        (3, "xm", f"movxm\tp5, #{NAME}_tab"), (3, "a", "mova\tm0, #0"),
        (4, "xm", f"movxm\tr1, #{HI_BF16}"), (4, "a", f"mova\tm1, #{G_STEP}"),
        (5, "xm", f"movxm\tr2, #{LO_BF16}"),
        (6, "xm", f"movxm\tr4, #{ONE_F}"),
        (7, "xm", f"movxm\tm2, #{-Y_STEP * stage['LY']}"), (7, "b", f"vldb\ty7, [p5, #{TAB_ONE}]"),
        (8, "xm", f"movxm\tm3, #{-4 * stage['LS']}"),
        (9, "xm", f"movxm\tp3, #{NAME}_steps"), (9, "a", "padda\t[p1], m2"),
        (10, "xm", f"movxm\tls, #{NAME}_loop"), (10, "a", "padda\t[p2], m3"),
        (11, "xm", f"movxm\tle, #{NAME}_lend"),
        (12, "xm", "mov\tp4, p0"),
        (14, "xm", f"add.nc\tlc, r0, #{S}"),
    ]
    for t, sl, tx in setup:
        k.op(T0 + t, sl, tx)
    zol = []
    tags = {"r1": k.swrite(T0 + 4, "r1", 2), "r2": k.swrite(T0 + 5, "r2", 2), "r4": k.swrite(T0 + 6, "r4", 2),
            "r8": k.swrite(T0 + 0, "r8", 1), "r9": k.swrite(T0 + 1, "r9", 1), "r10": k.swrite(T0 + 2, "r10", 1)}
    tag_one = [k.vwrite(T0 + 7, "x14"), k.vwrite(T0 + 7, "x15")]
    # the time line: trips 0 .. NT-1 hold every op; iterations -S .. NREF-1 (negative: garbage)
    NT = NREF + S
    wr = {}
    for i in range(-S, NT):
        for o in OPS:
            t = i * II + o.t
            if not 0 <= t < NT * II:
                continue
            k.op(t, o.slot[0], text(o))
            for w in o.writes:
                v, half = w[0], w[1]
                hs = asg[v] if half == "all" else [asg[v][0] if half == "lo" else asg[v][1]]
                if CLS[v] == "x":
                    hs = hs[:1]
                for h in hs:
                    wr[(i, v, h)] = k.vwrite(t, f"x{h}", wlat(o, v))
            if o.name == "LS":
                wr[(i, "r3")] = k.swrite(t, "r3", LAND["lda"])
            if o.name == "LM0":
                wr[(i, "m0")] = k.swrite(t, "m0", m0lat)
    for i in range(NREF):
        for o in OPS:
            t = i * II + o.t
            for v, kind in o.reads:
                if v == "one":
                    for h, tg in zip((14, 15), tag_one):
                        k.vread(t, f"x{h}", kind, tg, f"{o.name} one")
                    continue
                hs = asg[v] if CLS[v] == "y" else asg[v][:1]
                if o.name in ("M1", "M2") and v in ("magic", "d"):
                    hs = hs[:1] if o.name == "M1" else hs[1:]
                for h in hs:
                    k.vread(t, f"x{h}", kind, wr[(i, v, h)], f"{o.name} {v} it{i}")
            if o.name == "DL":
                k.sread(t, "r3", wr[(i, "r3")], f"DL l it{i}")
            if o.name == "STY":
                k.sread(t, "m0", wr[(i - M0_SHIFT, "m0")], f"STY step it{i}")
            if o.unit == "vec":
                for r in ("r1", "r2", "r4", "r8", "r9", "r10"):
                    if r in o.text.replace(",", " ").split():
                        k.sread(t, r, tags[r], f"{o.name} {r}")
    k.check()
    return k, body, zol, S, stage, iv, reg, T0


def emit(k, body, zol, S, T0, fill, pad):
    nm = NAME
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}", "\t.p2align\t5", f"\t.type\t{nm},@function",
           f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(T0, 0):
        out.append("\t" + k.bundle(t))
    out.append(f"{nm}_loop:")
    for j in range(II):
        b = body.get(j, {})
        if j == II - 1:
            out.append(f"{nm}_lend:")
            assert set(b) <= {"a", "b", "s", "v"}, b
            from asmgen import FULL_SLOTS
            txt = " ;\t".join(b.get(s, n) for s, n in FULL_SLOTS)
        else:
            txt = " ;\t".join(b.values()) if b else "nop"
            if j in pad:
                txt += " ;\t" + pad[j]
        out.append(f"{nm}_b{j}:")
        out.append("\t" + txt)
    # after the loop: ret (5 delay slots), the callee-saved config registers back in the last ones
    out += ["\tret\tlr", "\tnop", "\tnop", "\tmov\tr8, r27", "\tmov\tr9, r28", "\tmov\tr10, r29"]
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}", f"\t.long\t{nm}", "\t.byte\t0"]
    # constants: 64.0, magic, 1.0 (32 lanes each), then the store steps (S zeros, then G_STEP)
    out += [f"\t.section\t.rodata.{nm}_tab,\"a\",@progbits", "\t.p2align\t7", f"{nm}_tab:"]
    out += [f"\t.long\t{CLAMP_F:#x}"] * 32 + ["\t.long\t0x7ef311c7"] * 32 + [f"\t.long\t{ONE_F:#x}"] * 32
    out += [f"\t.long\t{BIAS_F:#x}"] * 32
    out += [f"{nm}_steps:"] + ["\t.long\t0"] * M0_ZEROS + [f"\t.long\t{G_STEP}"] * (NMAX + S)
    return out


def assemble(text, obj="/tmp/fin_probe.o"):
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
    syms = assemble("\t.text\n\t.p2align 5\nb0:\n\t" + text + "\nb1:\n\tnop\n", "/tmp/fin_bundle.o")
    return syms["b1"] - syms["b0"]


def build(out_s):
    fill, pad = 0, {}
    for _ in range(8):
        k, body, zol, S, stage, iv, reg, T0 = build_kernel()
        text = "\t.text\n" + "\n".join(emit(k, body, zol, S, T0, fill, pad)) + "\n"
        syms = assemble(text)
        off = syms[f"{NAME}_loop"] - syms[NAME]
        size = syms[f"{NAME}_lend"] - syms[f"{NAME}_loop"]
        if off % 32:
            fill = (fill + 32 - off % 32) % 32
            continue
        if size % 32:
            need = (32 - size % 32) % 32
            found = None
            for j in range(II - 1):
                bj = " ;\t".join(body.get(j, {}).values()) or "nop"
                base = probe_size(bj)
                for extra in ("nopxm", "nopa", "nopb", "nops", "nopv", "nopm", "nop"):
                    if extra in bj.split():
                        continue
                    try:
                        if (probe_size(bj + " ;\t" + extra) - base - need) % 32 == 0:
                            found = {j: extra}
                            break
                    except RuntimeError:
                        continue
                if found:
                    break
            assert found, f"cannot align the loop end (body {size} B, need +{need} B)"
            pad = found
            continue
        break
    else:
        raise AssertionError("alignment did not converge")
    with open(out_s, "w") as f:
        f.write("// Generated by gen_fin_asm.py. Do not edit.\n" + text)
    print(f"{NAME}: II {II}, S {S}, trips = n + {S}, function {syms['.L' + NAME + '_end'] - syms[NAME] if '.L' + NAME + '_end' in syms else '?'} B")
    for o in sorted(OPS, key=lambda o: o.t):
        print(f"  {o.t:3d} {''.join(o.slot)} st{o.t // II} {o.name}")
    print("  registers:", reg)
    print("  intervals:", iv)
    print("  pad:", pad, "fill:", fill)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "fin_asm.s"))
