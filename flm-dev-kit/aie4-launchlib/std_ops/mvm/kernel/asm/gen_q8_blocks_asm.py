#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_q8_blocks_asm.py - hand-scheduled AIE4 asm for the Q8_0 blocks of one chunk (mvm design q8w).

Writes q8_blocks.s next to this file. Rerun after a change (after source ~/setup.sh):
    python3 mvm/kernel/asm/gen_q8_blocks_asm.py

Function (C ABI, called from q8_chunk() in ../mvm_core.hpp):

  extern "C" void q8_blocks(const uint8_t *q,     // p0: q of the chunk, int8 [BLOCKS][64 rows][32 k]
                            const bfloat16 *xs,   // p1: bf16(x 2^k) of the chunk, 32 per block
                            const uint8_t *d,     // p2: d of the chunk, fp16 [BLOCKS][64 rows]
                            const float *cneg,    // p3: -2^-126 sum of xs over each block
                            float *y);            // p4: y[64] fp32, read and written

Block b: stage u = q ^ 0x80 = q + 128 as bf16 0x00uu = u 2^-133 (exact; 32 vunpack.2x into za, one a row pair),
P' = xs_b . u 2^-133 (one MMAC from zero), then y += d_b P' + d_b cneg_b (lanes 0..31 rows 0..31, 32..63 rows
32..63). P' + cneg_b = 2^-133 xs_b . q exactly up to the fp32 sums.

Modulo schedule, one block per II cycles, T = II * b = cycle of `vmov zb, za`:

  slot | ops per block
  b    | 32 vunpack.2x (za-direct)              <- bound: 32 per block
  a    | 32 vlda q + vlda xs + 2 vlda.conv d + lda cneg
  m    | 32 vbxor + vmov zb, za
  v    | 4 vmac.f
  v2   | mmac

Timing model and HW rules as gen_q4k_groups_asm.py (same Kernel class, copied):
  vlda                    W5..7          vbxor x, x, x           R1, W3
  vunpack.2x za[i], x     R5, W6         vmov zb, za             R6, W7
  mmac.f                  R1, W6         vmac.f                  src R1, acc R2, W5
  lda                     W4             vst                     R0
HW rules: za writes of the next block issue in [T + 2, T + II - 5] (II = 38); last za write >= 10 bundles
before return.
"""
import functools
import os
import subprocess

PEANO = os.environ.get(
    "PEANO_BIN",
    os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "q8_blocks"
BLOCKS = 8       # blocks per chunk (CHUNK_K / TILE_K); C static_asserts it
ROWS = 32        # 64-B q loads (za rows) per block

TMP = os.environ.get("ASM_TMP", HERE)  # scratch objects of the legality probes
PROBE = os.path.join(TMP, "q8b_probe.o")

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
# row v of block j + 1, staged in period j: vlda at c = T - 2 + v, vunpack at c + 4 (reads the vbxor result at
# c + 9), vbxor at c + 6: the 32 unpacks fill [T + 2, T + 33] = ZA_WIN, one per cycle.
O = dict(ql=-2, unp=4, xor=6, xs=-8, dlo=-7, dhi=-6, cn=-5, mm=7, vlo=13, vhi=14, clo=16, chi=17)

MASK, XS = "x0", "x1"
XQ = ["x2", "x3", "x4", "x5", "x6", "x7"]   # q rows (rotate by 6)
YLO, YHI = "y4", "y5"                       # y accumulators
DLO, DHI = "y6", "y7"
RC, RM = "r1", "r2"                         # cneg_b, the 0x80 byte
CMM, CF32 = "r8", "r9"                      # configs: mmac, fp32 vmac (callee-saved)
PQ, PXS, PD, PC, PY = "p0", "p1", "p2", "p3", "p4"


def stage(k, j):
    """Period j stages block j + 1 (j = -1 stages block 0)."""
    T = II * j
    g = j + 1
    for v in range(ROWS):
        c = T + O["ql"] + v
        xq, val = XQ[v % len(XQ)], f"q{g}_{v}"
        k.op(c, "a", f"vlda\t{xq}, [{PQ}], #64", w=[(xq, (5, 7), val)])
        k.op(c + O["xor"], "m", f"vbxor\t{xq}, {xq}, {MASK}",
             w=[(xq, 3, "u" + val)], r=[(xq, 1, val), (MASK, 1, "mask")])
        t_u = c + O["unp"]
        assert ZA_WIN[0] <= t_u - T <= ZA_WIN[1], f"vunpack at T+{t_u - T} outside ZA_WIN {ZA_WIN}"
        k.op(t_u, "b", f"vunpack.2x\tza{v}, {xq}, unpacksign0",
             w=[(f"za{v}", 6, f"za{v}_{g}")], r=[(xq, 5, "u" + val)])


def group(k, j):
    T = II * j
    k.op(T + O["xs"], "a", f"vlda\t{XS}, [{PXS}], #64", w=[(XS, (5, 7), f"xs{j}")])
    k.op(T + O["dlo"], "a", f"vlda.conv.fp32.fp16\t{DLO}, [{PD}], #64", w=[(DLO, (5, 7), f"dlo{j}")])
    k.op(T + O["dhi"], "a", f"vlda.conv.fp32.fp16\t{DHI}, [{PD}], #64", w=[(DHI, (5, 7), f"dhi{j}")])
    k.op(T + O["cn"], "a", f"lda\t{RC}, [{PC}], #4", w=[(RC, 4, f"c{j}")])
    k.op(T, "m", "vmov\tzb, za", w=[("zb", 7, f"zb{j}")],
         r=[(f"za{i}", 6, f"za{i}_{j}") for i in range(ROWS)])
    k.op(T + O["mm"], "v2", f"mmac.f\tdma3, dma0, {XS}, zb, {CMM}",
         w=[("dma3", 6, f"P{j}")], r=[(XS, 1, f"xs{j}"), ("zb", 1, f"zb{j}"), (CMM, 1, "cmm")])
    for o, acc, cm, dv in (("vlo", YLO, "cmal3", DLO), ("vhi", YHI, "cmah3", DHI)):
        nm = "lo" if acc == YLO else "hi"
        k.op(T + O[o], "v", f"vmac.f\t{acc}, {acc}, {cm}, {dv}, {CF32}",
             w=[(acc, 5, f"p{nm}{j}")],
             r=[(acc, 2, f"c{nm}{j - 1}"), (cm, 1, f"P{j}"), (dv, 1, f"d{nm}{j}"), (CF32, 1, "c32")])
    for o, acc, dv in (("clo", YLO, DLO), ("chi", YHI, DHI)):
        nm = "lo" if acc == YLO else "hi"
        k.op(T + O[o], "v", f"vmac.f\t{acc}, {acc}, {dv}, {RC}, {CF32}",
             w=[(acc, 5, f"c{nm}{j}")],
             r=[(acc, 2, f"p{nm}{j}"), (dv, 1, f"d{nm}{j}"), (RC, 1, f"c{j}"), (CF32, 1, "c32")])
    return T + O["chi"] + 5


def gen():
    k = Kernel(NAME)
    for r in (PQ, PXS, PD, PC, PY):
        k.arg(r, r)
    stage(k, -1)
    for j in range(BLOCKS):
        if j + 1 < BLOCKS:
            stage(k, j)
        tend = group(k, j)

    placed = {}
    setup0 = -II + O["ql"] - 4

    def put(name, slot, text, after=(), before=None, w=(), r=()):
        t = max([setup0] + [placed[a] + 1 for a in after])
        while not (slot not in k.ops.get(t, {})
                   and legal(" ;\t".join(list(k.ops.get(t, {}).values()) + [text]))):
            t += 1
        assert before is None or t < before, f"{name} at {t}, needs < {before}"
        k.op(t, slot, text, w=w, r=r)
        placed[name] = t

    put("rm", "s8", f"mova\t{RM}, #128", w=[(RM, 1, "rm")])
    put("mask", "s12", f"vbcst.8\t{MASK}, {RM}", after=["rm"], w=[(MASK, 5, "mask")], r=[(RM, 1, "rm")])
    put("cru", "s10", "movx\tcrunpacksize, #1", before=-II + 2)
    put("ls", "s1", f"movxm\tls, #{NAME}_loop", before=-4)
    put("le", "s2", f"movxm\tle, #{NAME}_lend", before=-4)
    put("lc", "s3", "movxm\tlc, #1", before=-1)     # trip count patched in emit()
    put("r8", "s4", "mov\tr26, r8")
    put("r9", "s5", "mov\tr27, r9")
    put("cmm", "s6", f"mova\t{CMM}, #1", after=["r8"], w=[(CMM, 1, "cmm")])
    put("c32", "s7", f"mova\t{CF32}, #794", after=["r9"], w=[(CF32, 1, "c32")])
    put("cri", "s11", "movx\tcrintmmode, #2", before=O["mm"])
    put("ylo", "s13", f"vlda\t{YLO}, [{PY}, #0]", w=[(YLO, (5, 7), "clo-1")])
    put("yhi", "s14", f"vlda\t{YHI}, [{PY}, #128]", w=[(YHI, (5, 7), "chi-1")])
    t_lc = placed["lc"]
    t_setup = max(placed.values())
    t_za = max(t for t, b in k.ops.items() if "vunpack" in b.get("b", ""))
    tend = max(tend, t_za + 10)
    k.op(tend, "s", f"vst\t{YLO}, [{PY}, #0]", r=[(YLO, 0, f"clo{BLOCKS - 1}"), (PY, 0, PY)])
    k.op(tend + 1, "s", f"vst\t{YHI}, [{PY}, #128]", r=[(YHI, 0, f"chi{BLOCKS - 1}"), (PY, 0, PY)])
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
    return assemble(f"\t.text\nf:\n\t{bundle}\n", os.path.join(TMP, "q8b_bundle.o")).returncode == 0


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
        r = assemble(txt, PROBE)
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", PROBE],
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
