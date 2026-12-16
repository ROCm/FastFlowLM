#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""gen_q4k_groups_asm.py - hand-scheduled AIE4 asm for the q groups of one chunk.

Writes q4k_groups.s next to this file. Rerun after a change:
    python3 moe/kernel/asm/gen_q4k_groups_asm.py
(A copy of mvm/kernel/asm/gen_q4k_groups_asm.py: the chunk format is the same.)

Function (C ABI, called from chunk() in ../q4k_l1.hpp):

  extern "C" void q4k_groups(const uint8_t *q,    // p0: q of the chunk, TILES x 16 x 64 B
                             const bfloat16 *xs,  // p1: bf16(x 2^k), TILE_K per group
                             const float *s,      // p2: per group s_lo_j (32), s_hi_j (32)
                             float *a);           // p3: out a_lo, a_hi, a_x (32 each)

Group j (j = 0..TILES-1): P_j = xs_j . q_j (one MMAC, q_j staged in za),
a_lo += s_lo_j P_lo, a_hi += s_hi_j P_hi, a_x += s_hi_j P_lo (as the C code did),
and stage q_{j+1}: load v, byte = lo | hi << 4 -> za[v] = lo, za[16 + v] = raw.
The asm stages q_0 itself (tile -1). It does not touch za after the last group.

Modulo schedule, one group per II cycles, T = II * j = cycle of `vmov zb, za`:

  slot | ops per group
  b    | 32 vunpack.2x (za-direct)              <- bound: 32 per group
  a    | 16 vlda q + vlda xs + 2 vlda s
  m    | 16 vband + vmov zb, za
  v    | 3 vmac.f
  v2   | mmac

Timing model and HW rules: see the skill aie4-peano-hand-asm and
aie4-prototypes/Q4_K_bf16_MVM_single_tile/asm/gen_q4k_asm.py (same Kernel class).
  vlda                    W5..7 (old value may go from +5, new value from +7)
  vmac.f                  W5, src (y or cm) R1, acc R2
  vband x, x, x           R1, W3
  vunpack.2x za[i], x     R5, W6      vmov zb, za      R6, W7
  mmac.f                  R1 (x, zb), W6
  vbcst                   W5          vst              R0
HW rules: za writes of the next group issue in [T + 2, T + II - 5] (II = 38);
last za write >= 10 bundles before return.
"""
import functools
import os
import subprocess

PEANO = os.environ.get(
    "PEANO_BIN",
    os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "q4k_groups"
TILES = 8        # groups per chunk (CHUNK_K / TILE_K); C static_asserts it
READS = 16       # 64-B q loads per group (Q_GROUP_READS)

FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"),
        ("x", "nopx"), ("m", "nopm"), ("v", "nopv"), ("v2", "nopv2")]
LOOP_SLOTS = {s for s, _ in FULL}
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"],
        10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"],
        18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


def atoms(reg):
    """Registers that alias: yN = x2N + x2N+1, dmaN = cmalN + cmahN."""
    if reg.startswith("y"):
        n = int(reg[1:])
        return [f"x{2 * n}", f"x{2 * n + 1}"]
    if reg.startswith("dma"):
        n = int(reg[3:])
        return [f"cmal{n}", f"cmah{n}"]
    return [reg]


class Kernel:
    def __init__(self, name):
        self.name = name
        self.ops = {}       # cycle -> {slot: text}
        self.w = {}         # atom -> [(land, issue, value)]
        self.r = []         # (atom, read time, issue, value, what)
        self.restore = []
        self.full_ok = set()
        self.clob = []      # (atom, from, to, value, what)

    def op(self, t, slot, text, w=(), r=()):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text
        for reg, lat, val in w:
            lo, lat = lat if isinstance(lat, tuple) else (lat, lat)
            for a in atoms(reg):
                self.w.setdefault(a, []).append((t + lat, t, val))
                if lo < lat:
                    self.clob.append((a, t + lo, t + lat, val, text))
        for reg, rd, val in r:
            for a in atoms(reg):
                self.r.append((a, t + rd, t, val, text))

    def arg(self, reg, val):
        self.w.setdefault(reg, []).append((-10**6, -10**6, val))

    def check(self):
        for a, lo, hi, val, what in self.clob:
            for ra, rt, it, rv, rwhat in self.r:
                assert not (ra == a and lo <= rt < hi and rv != val), \
                    (f"at {it}: '{rwhat}' reads {a} at +{rt - it}, but '{what}' "
                     f"may overwrite it {lo - rt} cycles later")
        for a, ws in self.w.items():
            lands = [l for l, _, _ in ws]
            assert len(lands) == len(set(lands)), f"two writes of {a} land together"
        for a, rt, it, val, what in self.r:
            seen = [w for w in self.w.get(a, []) if w[0] <= rt]
            assert seen, f"'{what}' at {it} reads {a} before any write"
            last = max(seen)
            assert last[2] == val, (f"'{what}' at {it} reads {a} at {rt}: sees "
                                    f"{last[2]} (issued {last[1]}), wants {val}")

    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if full or t in self.full_ok:
            assert set(b) <= LOOP_SLOTS, f"bundle {t}: {b}"
            return " ;\t".join(b.get(s, n) for s, n in FULL)
        return " ;\t".join(b.values()) if b else "nop"


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
II = 38
ZA_WIN = (2, II - 5)
# q word v of the group staged in tile j: vlda at c = T - 1 + 2v (odd),
# vband at c + 6, vunpack hi (raw) at c + 3, lo at c + 4: the 32 unpacks fill
# [T + 2, T + 33] = ZA_WIN, one per cycle.
O = dict(ql=-1, sp=2, band=6, uhi=3, ulo=4,
         xs=0, mm=7, slo=6, shi=8, alo=14, ahi=15, ax=16)

MASK, XS = "x0", "x1"
XA = ["x2", "x3"]                 # q words (rotate by 2)
XB = ["x4", "x5"]                 # lo nibbles (rotate by 2)
ALO, AHI, AX = "y3", "y4", "y5"   # accumulators
SLO, SHI = "y6", "y7"
RZ, RM = "r1", "r2"               # zero, nibble mask
CMM, CF32 = "r8", "r9"            # configs: mmac, fp32 vmac (callee-saved)
PQ, PXS, PS, PA = "p0", "p1", "p2", "p3"


def stage(k, j):
    """Tile j stages group j + 1 (j = -1 stages group 0)."""
    T = II * j
    g = j + 1
    for v in range(READS):
        c = T + O["ql"] + O["sp"] * v
        xa, xb, val = XA[v % 2], XB[v % 2], f"q{g}_{v}"
        k.op(c, "a", f"vlda\t{xa}, [{PQ}], #64", w=[(xa, (5, 7), val)])
        k.op(c + O["band"], "m", f"vband\t{xb}, {xa}, {MASK}",
             w=[(xb, 3, "lo" + val)], r=[(xa, 1, val), (MASK, 1, "mask")])
        for t_u in (c + O["ulo"], c + O["uhi"]):
            assert ZA_WIN[0] <= t_u - T <= ZA_WIN[1], \
                f"vunpack at T+{t_u - T} outside ZA_WIN {ZA_WIN}"
        k.op(c + O["uhi"], "b", f"vunpack.2x\tza{READS + v}, {xa}, unpacksign0",
             w=[(f"za{READS + v}", 6, f"za{READS + v}_{g}")], r=[(xa, 5, val)])
        k.op(c + O["ulo"], "b", f"vunpack.2x\tza{v}, {xb}, unpacksign0",
             w=[(f"za{v}", 6, f"za{v}_{g}")], r=[(xb, 5, "lo" + val)])


def group(k, j):
    T = II * j
    k.op(T + O["xs"], "a", f"vlda\t{XS}, [{PXS}], #64", w=[(XS, (5, 7), f"xs{j}")])
    k.op(T, "m", "vmov\tzb, za", w=[("zb", 7, f"zb{j}")],
         r=[(f"za{i}", 6, f"za{i}_{j}") for i in range(2 * READS)])
    k.op(T + O["mm"], "v2", f"mmac.f\tdma3, dma0, {XS}, zb, {CMM}",
         w=[("dma3", 6, f"P{j}")], r=[(XS, 1, f"xs{j}"), ("zb", 1, f"zb{j}"),
                                      (CMM, 1, "cmm")])
    k.op(T + O["slo"], "a", f"vlda\t{SLO}, [{PS}], #128", w=[(SLO, (5, 7), f"slo{j}")])
    k.op(T + O["shi"], "a", f"vlda\t{SHI}, [{PS}], #128", w=[(SHI, (5, 7), f"shi{j}")])
    for o, acc, cm, src in (("alo", ALO, "cmal3", SLO), ("ahi", AHI, "cmah3", SHI),
                            ("ax", AX, "cmal3", SHI)):
        k.op(T + O[o], "v", f"vmac.f\t{acc}, {acc}, {cm}, {src}, {CF32}",
             w=[(acc, 5, f"{o}{j}")],
             r=[(acc, 2, f"{o}{j - 1}"), (cm, 1, f"P{j}"),
                (src, 1, f"{'slo' if src == SLO else 'shi'}{j}"), (CF32, 1, "c32")])
    return T + O["ax"] + 5


def gen():
    k = Kernel(NAME)
    for r in (PQ, PXS, PS, PA):
        k.arg(r, r)
    stage(k, -1)
    for j in range(TILES):
        if j + 1 < TILES:
            stage(k, j)
        tend = group(k, j)

    placed = {}
    setup0 = -II + O["ql"] - 2

    def put(name, slot, text, after=(), before=None, w=(), r=()):
        t = max([setup0] + [placed[a] + 1 for a in after])
        while not (slot not in k.ops.get(t, {})
                   and legal(" ;\t".join(list(k.ops.get(t, {}).values()) + [text]))):
            t += 1
        assert before is None or t < before, f"{name} at {t}, needs < {before}"
        k.op(t, slot, text, w=w, r=r)
        placed[name] = t

    # the first vband (-II + 5) reads the mask: place it first
    put("rm", "s8", f"mova\t{RM}, #15", w=[(RM, 1, "rm")])
    put("mask", "s12", f"vbcst.8\t{MASK}, {RM}", after=["rm"],
        w=[(MASK, 5, "mask")], r=[(RM, 1, "rm")])
    put("cru", "s10", "movx\tcrunpacksize, #1", before=-II + 2)
    put("ls", "s1", f"movxm\tls, #{NAME}_loop", before=-4)
    put("le", "s2", f"movxm\tle, #{NAME}_lend", before=-4)
    put("lc", "s3", "movxm\tlc, #1", before=-1)     # trip count patched in emit()
    put("r8", "s4", "mov\tr26, r8")
    put("r9", "s5", "mov\tr27, r9")
    put("cmm", "s6", f"mova\t{CMM}, #1", after=["r8"], w=[(CMM, 1, "cmm")])
    put("c32", "s7", f"mova\t{CF32}, #794", after=["r9"], w=[(CF32, 1, "c32")])
    put("rz", "s9", f"mova\t{RZ}, #0", w=[(RZ, 1, "rz")])
    put("cri", "s11", "movx\tcrintmmode, #2", before=O["mm"])
    for i, acc in enumerate((ALO, AHI, AX)):
        put(f"z{i}", f"s{13 + i}", f"vbcst.32\t{acc}, {RZ}", after=["rz"],
            w=[(acc, 5, f"{('alo', 'ahi', 'ax')[i]}-1")], r=[(RZ, 1, "rz")])
    t_lc = placed["lc"]
    t_setup = max(placed.values())
    t_za = max(t for t, b in k.ops.items() if "vunpack" in b.get("b", ""))
    tend = max(tend, t_za + 10)
    for i, (acc, nm) in enumerate(((ALO, "alo"), (AHI, "ahi"), (AX, "ax"))):
        k.op(tend + i, "s", f"vst\t{acc}, [{PA}, #{128 * i}]",
             r=[(acc, 0, f"{nm}{TILES - 1}"), (PA, 0, PA)])
    k.check()
    k.restore = ["mov\tr8, r26", "mov\tr9, r27"]
    return k, t_lc, t_setup


def find_loop(k, t0, t1, L):
    best = None
    for s in range(t0, t1 - 2 * L + 1):
        blk = [k.bundle(t, True) for t in range(s, s + L)]
        n = 1
        while s + (n + 1) * L <= t1 and \
                [k.bundle(t, True) for t in range(s + n * L, s + (n + 1) * L)] == blk:
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    assert best, "no repeating block"
    return best


def emit(k, t_lc, t_setup, fill):
    ts = sorted(k.ops)
    s, n = find_loop(k, t_setup + 1, ts[-1] + 1, II)
    assert t_lc < s - 1 and max(t for t in ts if "s1" in k.ops[t] or "s2" in k.ops[t]) <= s - 4
    k.ops[t_lc]["s3"] = f"movxm\tlc, #{n}"
    ts = sorted(k.ops)
    tmin, tend = ts[0], ts[-1]
    nm = k.name
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}",
           "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(tmin, s):
        out.append("\t" + k.bundle(t))
    out.append(f"{nm}_loop:")
    for t in range(s, s + II):
        if t == s + II - 1:
            out.append(f"{nm}_lend:")
        out.append("\t" + k.bundle(t, True))
    e0 = s + n * II
    tret = max(tend - 5, e0)
    while True:
        def fits(t, text):
            b = list(k.ops.get(t, {}).values()) + [text]
            return legal(" ;\t".join(b))
        if fits(tret, "ret\tlr"):
            free = [t for t in range(tret + 1, tret + 6) if fits(t, "mov\tr8, r26")]
            if len(free) >= len(k.restore):
                break
        tret += 1
    k.op(tret, "c", "ret\tlr")
    for t, r in zip(free, k.restore):
        k.op(t, "xm", r)
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, tret - tmin + 6


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf",
                           "-c", src, "-o", obj], capture_output=True, text=True)


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", "/tmp/q4kg_bundle.o").returncode == 0


def main():
    fill = 0
    full_ok = set()
    for _ in range(4):
        k, t_lc, t_setup = gen()
        k.full_ok = full_ok
        for t, b in k.ops.items():
            if set(b) <= LOOP_SLOTS and len(b) > 1 and t not in full_ok:
                if not legal(" ;\t".join(b.values())):
                    full_ok.add(t)
        lines, s, n, cyc = emit(k, t_lc, t_setup, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        r = assemble(txt, "/tmp/q4kg_probe.o")
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", "/tmp/q4kg_probe.o"],
                              check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines()
                if len(l.split()) == 3}
        off = syms[f"{NAME}_loop"] - syms[NAME]
        lend = syms[f"{NAME}_lend"] - syms[NAME]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    else:
        raise SystemExit("loop alignment failed")
    out = os.path.join(HERE, f"{NAME}.s")
    with open(out, "w") as f:
        f.write(f"// Generated by gen_{NAME}_asm.py. Do not edit.\n" + txt)
    print(f"{NAME}: II={II}, loop at cycle {s}, {n} trips, {cyc} cycles per call, "
          f"{len(full_ok)} bundles in 32-byte form -> {out}")


if __name__ == "__main__":
    main()
