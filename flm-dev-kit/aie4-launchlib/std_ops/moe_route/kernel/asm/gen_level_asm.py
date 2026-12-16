#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""gen_level_asm.py - hand-scheduled AIE4 asm for one level of the moe_route top-k.

Writes moe_route_level.s next to this file. Rerun after a change:
    python3 moe_route/kernel/asm/gen_level_asm.py

Function (C ABI, called from level_first() / level_next() in ../moe_route.cc):

  extern "C" void moe_route_level(const bf16 *xs,    // p0: the LAST element: vectors of 64 bf16, going down (pairs: b = 1, 0)
                                  const int16_t *xis, // p1: the experts of the last element
                                  bf16 *xo,           // p2: where the last dropped value goes (can be xs)
                                  int16_t *xio,       // p3: its expert (can be xis)
                                  bf16 *v_out,        // p4: the level state, v[b = 0], v[b = 1]
                                  int16_t *at_out,    // p5: its experts
                                  int trips);         // r0: word pairs / 2 (an even number of word pairs)

The elements go from the highest expert down. Level state of row set b: (v_b, at_b), the largest value
seen and its expert. An element (x, xi) of row set b: lt = x < v_b; v_b = max(v_b, x); the dropped one is
(lt ? x : v, lt ? xi : at); at = lt ? at : xi. On equal values x goes up (x has a lower expert than
all the elements that the level has seen, and a displaced element goes above an equal one below it).
4 M-slot ops an element:

  t0 + 0  vmax_lt  H, M, X, V        H = max(X, V), M = (X < V)
  t0 + 1  vsel.16  X, V, X, M        lo (value)
  t0 + 2  vsel.16  V, AT, XI, M      lo (expert), into the register of the old state (dead)
  t0 + 3  vsel.16  AT, XI, AT, M     new expert of the level
  stores: lo at t0 + 2, lo expert at t0 + 3; loads: x at t0 - 5, xi at t0 - 3.

One element each 4 cycles (II = 4 per element, 8 per word pair: the M slot is the bound). The state
registers alternate (V, H) each word pair: the loop body is 2 word pairs, 16 cycles.
vmax_lt dst, mask, a, b: dst = max(a, b), mask = a < b.
Registers: b = 0: y0, y1 (v), y2 (at); b = 1: y3, y4, y5; x: y6; xi: y7. Mask r17:r16.

HW timing rules used (from the Peano schedules, see the skill aie4-peano-hand-asm):
  vldb / vlda land at +5, M-slot ops (vmax_lt, vsel) at +1, vst reads at +0.
"""
import functools
import os
import subprocess

PEANO = os.environ.get(
    "PEANO_BIN",
    os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "moe_route_level"
N0 = 32          # word pairs of the model schedule (the loop count is patched to the argument)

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
    """Registers that alias: yN = x2N + x2N+1; r17:r16 = r16, r17."""
    if reg.startswith("y"):
        n = int(reg[1:])
        return [f"x{2 * n}", f"x{2 * n + 1}"]
    if ":" in reg:
        return reg.split(":")
    return [reg]


class Kernel:
    def __init__(self, name):
        self.name = name
        self.ops = {}       # cycle -> {slot: text}
        self.w = {}         # atom -> [(land, issue, value)]
        self.r = []         # (atom, read time, issue, value, what)
        self.restore = []

    def op(self, t, slot, text, w=(), r=()):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text
        for reg, lat, val in w:
            for a in atoms(reg):
                self.w.setdefault(a, []).append((t + lat, t, val))
        for reg, rd, val in r:
            for a in atoms(reg):
                self.r.append((a, t + rd, t, val, text))

    def arg(self, reg, val):
        self.w.setdefault(reg, []).append((-10**6, -10**6, val))

    def check(self):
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
        if full:
            assert set(b) <= LOOP_SLOTS, f"bundle {t}: {b}"
            return " ;\t".join(b.get(s, n) for s, n in FULL)
        return " ;\t".join(b.values()) if b else "nop"


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
S = [["y0", "y1"], ["y3", "y4"]]      # level value state of b = 0, 1 (alternating each word pair)
AT = ["y2", "y5"]                     # level expert state
X, XI = "y6", "y7"
M = "r17:r16"


def gen():
    k = Kernel(NAME)
    for r in ("p0", "p1", "p2", "p3", "p4", "p5", "r0"):
        k.arg(r, r)
    # state: -inf (0xff80), expert 0; value written at -20 .. -10 (before the first use)
    k.op(-14, "xm", "movxm\tr2, #0xff80", w=[("r2", 1, "ninf")])
    k.op(-13, "xm", "movx\tr4, #0", w=[("r4", 1, "zero")])
    k.op(-12, "v", "vbcst.16\ty0, r2", w=[("y0", 5, "S00_0")], r=[("r2", 1, "ninf")])
    k.op(-11, "v", "vbcst.16\ty3, r2", w=[("y3", 5, "S10_0")], r=[("r2", 1, "ninf")])
    k.op(-10, "v", "vbcst.16\ty2, r4", w=[("y2", 5, "AT0_-1")], r=[("r4", 1, "zero")])
    k.op(-9, "v", "vbcst.16\ty5, r4", w=[("y5", 5, "AT1_-1")], r=[("r4", 1, "zero")])
    for e in range(2 * N0):
        pair, i = divmod(e, 2)
        b = 1 - i                      # the vectors go down: b = 1 (the higher address) then b = 0
        t0 = 4 * e
        par = pair % 2
        V, H = S[b][par], S[b][1 - par]
        a = AT[b]
        key = f"e{e}"
        # state values by name: the value of V before this element
        vname = f"S{b}{par}_{pair}"
        hname = f"S{b}{1 - par}_{pair + 1}"
        anm_in, anm_out = f"AT{b}_{pair - 1}", f"AT{b}_{pair}"
        k.op(t0 - 5, "b", f"vldb\t{X}, [p0], #-128", w=[(X, 5, f"x{e}")])
        k.op(t0 - 3, "a", f"vlda\t{XI}, [p1], #-128", w=[(XI, 5, f"xi{e}")])
        k.op(t0, "m", f"vmax_lt.bf16\t{H}, {M}, {X}, {V}",
             w=[(H, 1, hname), (M, 1, f"lt{e}")], r=[(V, 0, vname), (X, 0, f"x{e}")])
        k.op(t0 + 1, "m", f"vsel.16\t{X}, {V}, {X}, {M}", w=[(X, 1, f"lo{e}")],
             r=[(X, 0, f"x{e}"), (V, 0, vname), (M, 0, f"lt{e}")])
        k.op(t0 + 2, "m", f"vsel.16\t{V}, {a}, {XI}, {M}", w=[(V, 1, f"loi{e}")],
             r=[(XI, 0, f"xi{e}"), (a, 0, anm_in), (M, 0, f"lt{e}")])
        k.op(t0 + 2, "s", f"vst\t{X}, [p2], #-128", r=[(X, 0, f"lo{e}")])
        k.op(t0 + 3, "m", f"vsel.16\t{a}, {XI}, {a}, {M}", w=[(a, 1, anm_out)],
             r=[(a, 0, anm_in), (XI, 0, f"xi{e}"), (M, 0, f"lt{e}")])
        k.op(t0 + 3, "s", f"vst\t{V}, [p3], #-128", r=[(V, 0, f"loi{e}")])
    # the final state (N0 even: the last pair has par = 1, H = S[b][0])
    last = 2 * N0 - 1
    tend = 4 * last + 3
    for i, (reg, ptr, off, nm) in enumerate((
            (S[0][0], "p4", 0, f"S0{0}_{N0}"), (S[1][0], "p4", 128, f"S1{0}_{N0}"),
            (AT[0], "p5", 0, f"AT0_{N0 - 1}"), (AT[1], "p5", 128, f"AT1_{N0 - 1}"))):
        k.op(tend + 1 + i, "s", f"vst\t{reg}, [{ptr}, #{off}]", r=[(reg, 0, nm)])
    k.check()
    return k, tend + 1 + 4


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


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", "/tmp/mrlevel_bundle.o").returncode == 0


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf",
                           "-c", src, "-o", obj], capture_output=True, text=True)


L = 16   # the loop body: 2 word pairs


def emit(k, tlast, fill):
    ts = sorted(k.ops)
    s, n = find_loop(k, -9, tlast, L)
    d = N0 // 2 - n                      # trips of the model that are not in the loop
    # ZOL: ls / le >= 3 bundles before the loop start, lc = trips - d (argument r0 = trips)
    k.op(s - 5, "xm", f"movxm\tls, #{NAME}_loop")
    k.op(s - 4, "xm", f"movxm\tle, #{NAME}_lend")
    k.op(s - 1, "xm", f"add.nc\tlc, r0, #{-d}")
    ts = sorted(k.ops)
    tmin = ts[0]
    nm = k.name
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}",
           "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(tmin, s):
        out.append("\t" + k.bundle(t))
    out.append(f"{nm}_loop:")
    for t in range(s, s + L):
        if t == s + L - 1:
            out.append(f"{nm}_lend:")
        out.append("\t" + k.bundle(t, True))
    e0 = s + n * L
    tend = ts[-1]
    tret = max(tend - 5, e0)
    while not legal(" ;\t".join(list(k.ops.get(tret, {}).values()) + ["ret\tlr"])):
        tret += 1
    k.op(tret, "c", "ret\tlr")
    for t in range(e0, max(tend, tret + 5) + 1):
        out.append("\t" + k.bundle(t))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    return out, s, n, d


def main():
    fill = 0
    for _ in range(4):
        k, tlast = gen()
        lines, s, n, d = emit(k, tlast, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        r = assemble(txt, "/tmp/mrlevel_probe.o")
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", "/tmp/mrlevel_probe.o"],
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
        f.write(f"// Generated by gen_level_asm.py. Do not edit.\n" + txt)
    print(f"{NAME}: loop at cycle {s}, {n} trips of the model's {N0 // 2}, lc = trips - {d} -> {out}")


if __name__ == "__main__":
    main()
