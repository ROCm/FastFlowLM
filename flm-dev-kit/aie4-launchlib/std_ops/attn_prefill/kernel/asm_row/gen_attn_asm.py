#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_attn_asm.py - hand-scheduled AIE4 asm leaves of attn_prefill_row (copied from mm_stream/kernel/asm/gen_mm_asm.py).

    python3 gen_attn_asm.py [-o attn_asm.s]

All leaves keep the 64 fp32 accumulators dma0..31 / dmb0..31 (64 rows x 64 lanes) in registers between calls.

  void attn_pv(const bfloat16 *x /*p0*/, const void *port /*p1*/, const float *yl /*p2*/, float *ys /*p3*/,
               int steps /*r0*/, int cfg0 /*r1*/, int store /*r2*/);
  void attn_mm(... same arguments ...);  // a second entry of attn_pv, 32 B aligned
      One tile = `steps` MMAC steps (64 rows x 32 k x 64 lanes). cfg0 = 1: the accumulators start from zero;
      cfg0 = 0: the steps add to the accumulators. attn_pv first loads yl (fp32 [64][64], 128 x `vlda cm half`
      in the free a slots before and during the staging of step 0); attn_mm skips the loads before its setup.
      store != 0: the accumulators go to ys (fp32 [64][64]) after the last MMAC; store == 0: return early.
      QK: attn_mm(q, K, Pb, Pb, STEPS, 1, b == 0). PV: attn_pv(P, V, y, y, 2 PASS, 0, 1) (attn_mm, cfg0 1: pass 0).
      x: [steps][64 rows][32] bf16 in L1 (`vlda` of 128 B = 2 rows on the odd cycles). Matrix images: stream port `port`
      (0 or 1, given as a pointer value: it is the register of `ss[p1]`),
      [steps][64 lanes][32 k] bf16 (1024 bit reads on the even cycles). The leaf stages the image of step 0 itself;
      the last step stages nothing. 64 cycles a step. QK: x = q block, images = K rows. PV: x = P, images = V^T.
  void attn_mm2(const bfloat16 *x /*p0*/, const void *port /*p1*/, int unused /*r0*/, int cfg0 /*r1*/);
      The same with exactly 2 steps, straight code (attn_mm needs steps >= 4): the V transposer.
  void attn_exp(bfloat16 *P /*p0*/, const bfloat16 *xb /*p1*/, const bfloat16 *img /*p2*/, bfloat16 *P1 /*p3*/,
                float c /*r0*/);
      (1) bias step: image `img` from L1 (4 KiB), x rows `xb` [64][32]: acc += xb . img (row bias and causal mask).
      (2) P = 2^(c * acc - 895) as bf16: `vmul.f y, cm half, r0` -> `vexp2.bf16` -> `vst`; half 0 of the rows to P,
          half 1 to P1 = P + 4 KiB ([half][row][32 keys]).
  void attn_l(const bfloat16 *P /*p0*/, float *ones_l /*p1*/);
      l[row] += sum of the 64 P of the row: 2 MMACs with x = ones against the two P half blocks staged from L1.
      ones_l: 32 bf16 ones, 64 B pad, then l[64] fp32. It uses accumulator 0 only.
  void attn_vt(bfloat16 *vt /*p0*/);
      Store the accumulators as bf16 [64 rows][64 lanes] (`vst.conv`): the V transposer (x = one-hot rows, images = natural
      V rows: row a of the tile = V^T row d = a, lanes = the 64 keys).
  void attn_hdr(int32_t *dst /*p0*/, const void *port /*p1*/, int pairs /*r0*/);
      Read 2 + 2 pairs words of 128 B from the stream port; store the first one at dst (the header block of a launch).

Timing rules (HW, bisected; T = the cycle of `vmov zb, za`):
  mmac of row r at T + 6 + r; x pair m at T + 1 + 2 m (lands + 5); stream image row k of the NEXT step at
  T - 4 + 2 k, insert `vmov za[i0++]` >= T + 4 and <= T + 63.
  An accumulator is read (cm half) only after the last MMAC of the tile + 7.
  `vadd.f` / `vmul.f y, cm half` -> `vexp2.bf16`: 6 .. 5 + k cycles with a ring of k registers.
  `vexp2.bf16` -> `vst`: 1 .. k cycles with a ring of k registers.
  `movs i0, #0` >= 3 bundles before the first insert.
  Never `vldb` x next to `vmovb ss[p1]` stream reads: the core hangs (HW bisect, 2026 try 4). x loads use vlda.
  A `vadd.f` merge tail (y = acc + y_old after the MMAC) is 642 B larger than the PM allows.
"""
import argparse
import functools
import os
import subprocess

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))

FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
LOOP_SLOTS = {s for s, _ in FULL}
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]

II = 64          # cycles a MMAC step
ACC_GAP = 7      # last MMAC issue -> first read of an accumulator half
SUM_EXP = 7      # vmul.f / vadd.f (cm half) -> vexp2.bf16, ring of 3 sum registers (window 6..8)
EXP_ST = 2       # vexp2.bf16 -> vst, ring of 4 x registers (window 1..4)
ZA_LOAD = 8      # last `vldb za[i0++], [p]` -> `vmov zb, za`


class Kernel:
    def __init__(self, name):
        self.name, self.ops, self.restore, self.full_ok = name, {}, [], set()
        self.entry2 = self.qret = None

    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"{self.name}: slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text

    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if full or t in self.full_ok:
            assert set(b) <= LOOP_SLOTS, f"bundle {t}: {b}"
            return " ;\t".join(b.get(s, n) for s, n in FULL)
        return " ;\t".join(b.values()) if b else "nop"


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                          capture_output=True, text=True)


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"/tmp/attn_asm_bundle_{os.getpid()}.o").returncode == 0


def acc(r):
    return f"dma{r}" if r < 32 else f"dmb{r - 32}"


def half(r, h):
    return f"cma{'lh'[h]}{r}" if r < 32 else f"cmb{'lh'[h]}{r - 32}"


def xhalf(r):  # the x register of row r: rows 2 m, 2 m + 1 are the halves of y(m % 4)
    return f"x{2 * ((r // 2) % 4) + r % 2}"


def mmac_step(k, T, cfg, xptr, xslot="a"):
    """64 MMACs against the committed image; x pairs from L1 through the y0..y3 ring."""
    k.op(T, "m", "vmov\tzb, za")
    for m in range(32):
        k.op(T + 1 + 2 * m, xslot, f"vld{xslot}\ty{m % 4}, [{xptr}], #128")
    for r in range(64):
        k.op(T + 6 + r, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, {xhalf(r)}, zb, {cfg}")


def save_regs(k, t, regs):
    """Callee-saved r registers that the leaf uses: (reg, value). Saved in r24.. ; restored in the ret delay slots."""
    for i, (r, v) in enumerate(regs):
        k.op(t + i, "setup", f"mov\tr{24 + i}, {r}")
        k.op(t + len(regs) + i, "setup", f"mov\t{r}, {v}" if isinstance(v, str) else f"mova\t{r}, #{v}")
        k.restore.append(f"mov\t{r}, r{24 + i}")
    return t + 2 * len(regs)


def mm_kernel(steps_gen, name="attn_mm", c0=-4, zlo=4, merge=False, qret=66):
    """Absolute-cycle schedule of `steps_gen` explicit steps (T = 64 j).
    merge: the attn_pv form: loads of [p2] before, entry attn_mm at -79, jz r2 at T_L + qret, then the stores to [p3]."""
    k = Kernel(name)
    WY = [f"y{4 + i}" for i in range(4)]
    zc, used = [], set()
    for kk in range(32):  # insert cycles: as early as the row has landed and the m slot is free
        t = max(c0 + 2 * kk + 5, zlo)
        while t in used or t == 0:
            t += 1
        used.add(t)
        zc.append(t)
    for j in range(steps_gen):
        T = II * j
        mmac_step(k, T, "r9" if j == 0 else "r10", "p0")
        if j < steps_gen - 1:  # the image of step j + 1; the last step stages nothing
            for kk in range(32):
                y, tb = WY[kk % 4], T + c0 + 2 * kk
                k.op(tb, "b", f"vmovb\t{y}, ss[p1]")
                assert zlo <= zc[kk] <= II - 1 and tb + 5 <= T + zc[kk] <= tb + 8, kk
                k.op(T + zc[kk], "m", f"vmov\tza[i0++], {y}")
            k.op(T + 1, "s", "movs\ti0, #0")
    k.op(-67, "s", "movs\ti0, #0")  # the image of step 0: 32 rows at the cadence of the port
    for kk in range(32):
        k.op(-68 + 2 * kk, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        k.op(-63 + 2 * kk, "m", f"vmov\tza[i0++], {WY[kk % 4]}")
    t = save_regs(k, -79, [("r9", "r1"), ("r10", 0)])  # r9: cfg of step 0 (argument: 1 zero start, 0 accumulate)
    k.op(t, "setup", "movx\tcrintmmode, #2")
    assert t < -71
    TL = II * (steps_gen - 1)
    k.op(TL + 6 + 63 + ACC_GAP, "x", "nopx")  # the caller can read the accumulators after the return
    if not merge:
        return k
    # load: half i into its accumulator in a free a slot (no stream read in the bundle; never vldb, see NOTES),
    # landed (+5) >= 3 cycles before the first MMAC of row i // 2 (6 + r). Entry attn_mm (-79) skips the early loads.
    t_ld = 0
    for i in reversed(range(128)):
        t_ld = min(t_ld - 1, i // 2 - 2)
        while -80 <= t_ld <= -69 or "a" in k.ops.get(t_ld, {}) or any("ss[" in o for o in k.ops.get(t_ld, {}).values()):
            t_ld -= 1
        k.op(t_ld, "a", f"vlda\t{half(i // 2, i % 2)}, [p2], #128")
    k.entry2 = ("attn_mm", -79)
    tj = TL + qret  # store == 0: return >= last MMAC + ACC_GAP; the stores start after the jz delay slots
    assert TL + 6 + 63 + ACC_GAP <= tj + 12
    k.op(tj, "c", f"jz\tr2, #{name}_qret")
    k.qret = tj
    for i in range(128):
        assert tj + 6 + i >= TL + 6 + i // 2 + ACC_GAP
        k.op(tj + 6 + i, "s", f"vst\t{half(i // 2, i % 2)}, [p3], #128")
    return k


def exp_kernel():
    k = Kernel("attn_exp")
    t = save_regs(k, -10, [("r10", 0), ("r11", 794)])
    k.op(t, "setup", "movs\ti0, #0")
    assert t <= -3
    # (1) bias step: image from L1, commit, 64 MMACs (accumulate)
    for i in range(32):
        k.op(i, "b", "vldb\tza[i0++], [p2], #128")
    T = 31 + ZA_LOAD
    mmac_step(k, T, "r10", "p1")
    # (2) P = 2^(c acc - 895): one half row a cycle; half 0 of a row to [p0], half 1 to [p3]
    E = T + 6 + 63 + ACC_GAP
    YS, XE = ["y4", "y5", "y6"], ["x0", "x1", "x2", "x3"]
    for r in range(64):
        for h in range(2):
            i = 2 * r + h
            k.op(E + i, "v", f"vmul.f\t{YS[i % 3]}, {half(r, h)}, r0, r11")
            k.op(E + i + SUM_EXP, "m", f"vexp2.bf16\t{XE[i % 4]}, {YS[i % 3]}")
            k.op(E + i + SUM_EXP + EXP_ST, "s", f"vst\t{XE[i % 4]}, [{'p0' if h == 0 else 'p3'}], #64")
    return k


def l_kernel():
    """attn_l: l += P . ones: image h = the P half block [row][32 keys] from L1 (insert i = rows 2 i, 2 i + 1)."""
    k = Kernel("attn_l")
    t = save_regs(k, -10, [("r9", 1), ("r10", 0)])
    k.op(t, "setup", "movs\ti0, #0")
    assert t <= -3
    for i in range(32):
        k.op(i, "b", "vldb\tza[i0++], [p0], #128")
    T1 = 31 + ZA_LOAD
    k.op(T1 - 6, "a", "vlda\tx8, [p1], #128")  # ones; then p1 = l
    k.op(T1, "m", "vmov\tzb, za")
    k.op(T1 + 6, "v2", "mmac.f\tdma0, dma0, x8, zb, r9")
    k.op(T1 + 1, "s", "movs\ti0, #0")
    for i in range(32):
        k.op(T1 + 4 + i, "b", "vldb\tza[i0++], [p0], #128")
    T2 = T1 + 4 + 31 + ZA_LOAD
    k.op(T2, "m", "vmov\tzb, za")
    k.op(T2 + 6, "v2", "mmac.f\tdma0, dma0, x8, zb, r10")
    k.op(T2, "a", "vlda\ty1, [p1], #128")
    k.op(T2 + 1, "a", "vlda\ty2, [p1], #-128")
    k.op(T2 + 6 + 2 * ACC_GAP, "v", "vadd.f\ty5, cmal0, y1, r10")
    k.op(T2 + 7 + 2 * ACC_GAP, "v", "vadd.f\ty6, cmah0, y2, r10")
    k.op(T2 + 6 + 2 * ACC_GAP + 10, "s", "vst\ty5, [p1], #128")
    k.op(T2 + 7 + 2 * ACC_GAP + 10, "s", "vst\ty6, [p1], #128")
    return k


def s_kernel():
    k = Kernel("attn_s")
    for r in range(64):
        for h in range(2):
            k.op(2 * r + h, "s", f"vst\t{half(r, h)}, [p0], #128")
    return k


def vt_kernel():
    k = Kernel("attn_vt")
    for r in range(64):
        k.op(r, "s", f"vst.conv.bf16.fp32\t{acc(r)}, [p0], #128")
    return k


def ld_kernel():
    """attn_ld: the accumulators = fp32 [64 rows][64 lanes] from L1 (then attn_mm with cfg0 = 0 adds to them)."""
    k = Kernel("attn_ld")
    for r in range(64):
        for h in range(2):
            k.op(2 * r + h, "a", f"vlda\t{half(r, h)}, [p0], #128")
    k.op(127 + 6, "x", "nopx")
    return k


def hdr_text():
    """attn_hdr: 2 reads, then a zero-overhead loop of 2 reads a trip (4 full bundles)."""
    full = lambda b: " ;\t".join(b.get(sl, n) for sl, n in FULL)
    for fill in range(0, 32, 2):
        out = ["\t.section\t.text.attn_hdr,\"ax\",@progbits", "\t.globl\tattn_hdr", "\t.p2align\t5", "\t.type\tattn_hdr,@function",
               "attn_hdr:"] + ["\t" + f for f in FILL[fill]]
        out += ["\tvmovb\ty0, ss[p1]", "\tmovxm\tls, #attn_hdr_loop", "\tvmovb\ty1, ss[p1]", "\tmovxm\tle, #attn_hdr_lend", "\tnop", "\tnop",
                "\tvst\ty0, [p0], #128", "\tnop", "\tadd.nc\tlc, r0, #0", "attn_hdr_loop:"]
        out += ["\t" + full({"b": "vmovb\ty1, ss[p1]"}), "\t" + full({}), "\t" + full({"b": "vmovb\ty1, ss[p1]"}), "attn_hdr_lend:", "\t" + full({})]
        out += ["\tret\tlr", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", ".Lattn_hdr_end:", "\t.size\tattn_hdr, .Lattn_hdr_end-attn_hdr",
                "\t.section\t.stack_sizes,\"o\",@progbits,.text.attn_hdr", "\t.long\tattn_hdr", "\t.byte\t0", ""]
        txt = "\n".join(out) + "\n"
        tag = f"/tmp/attn_asm_hdr_{os.getpid()}"
        r = assemble("\t.text\n" + txt, tag + ".o")
        assert r.returncode == 0, r.stderr[:2000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", tag + ".o"], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[-1]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        if (syms["attn_hdr_loop"] - syms["attn_hdr"]) % 32 == 0 and (syms["attn_hdr_lend"] - syms["attn_hdr"]) % 32 == 0:
            print(f"attn_hdr: fill {fill}")
            return txt
    raise SystemExit("attn_hdr: loop alignment failed")


def find_loop(k, t0, t1, L):
    best = None
    for s in range(t0, t1 - 2 * L + 1):
        blk = [k.ops.get(t, {}) for t in range(s, s + L)]
        n = 1
        while s + (n + 1) * L <= t1 and [k.ops.get(t, {}) for t in range(s + n * L, s + (n + 1) * L)] == blk:
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    assert best, "no repeating block"
    return best


def emit(k, steps_gen, fill):
    """Function text. steps_gen: the leaf has a zero-overhead loop over the repeating steps (None: straight code)."""
    nm = k.name
    ts = sorted(k.ops)
    s = n = None
    if steps_gen:
        s, n = find_loop(k, 0, ts[-1] + 1, II)
        k.op(s - 1, "setup4", f"add.nc\tlc, r0, #{n - steps_gen}")
        k.op(-71, "setup2", f"movxm\tls, #{nm}_loop")
        k.op(-70, "setup3", f"movxm\tle, #{nm}_lend")
        ts = sorted(k.ops)
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}", "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    if not k.entry2:  # a call target is 32 B aligned (as all peano branch targets): the fill goes after attn_mm
        out += ["\t" + f for f in FILL[fill]]
    tend = ts[-1]
    e0 = ts[0]
    if steps_gen:
        for t in range(ts[0], s):
            if k.entry2 and t == k.entry2[1]:
                out += ["\t.p2align\t5", f"\t.globl\t{k.entry2[0]}", f"\t.type\t{k.entry2[0]},@function",
                        f"{k.entry2[0]}:"] + ["\t" + f for f in FILL[fill]]  # the pad nops only delay the loads
            out.append("\t" + k.bundle(t))
        out.append(f"{nm}_loop:")
        for t in range(s, s + II):
            if t == s + II - 1:
                out.append(f"{nm}_lend:")
            out.append("\t" + k.bundle(t, True))
        e0 = s + n * II
    tret = max(tend - 5, e0)

    def fits(t, text):
        return legal(" ;\t".join(list(k.ops.get(t, {}).values()) + [text]))

    while True:
        if fits(tret, "ret\tlr"):
            free = [t for t in range(tret + 1, tret + 6) if not k.restore or fits(t, k.restore[0])]
            if len(free) >= len(k.restore):
                break
        tret += 1
    for t, r in zip(free, k.restore):
        k.op(t, "restore", r)
    k.op(tret, "c", "ret\tlr")
    for t in range(e0, tret + 6):
        out.append("\t" + k.bundle(t))
    if k.qret is not None:
        out += ["\t.p2align\t5", f"{nm}_qret:", "\tret\tlr"] + ["\t" + r for r in k.restore] + ["\tnop"] * (5 - len(k.restore))
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
    if k.entry2:
        e = k.entry2[0]
        out += [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.size\t{e}, .L{nm}_end-{e}",
                f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}", f"\t.long\t{e}", "\t.byte\t0", ""]
    return out, s, n


def build(make, steps_gen):
    """Text of one leaf; a leaf with a loop is padded until the loop start and end are 32 B aligned."""
    fill, full_ok = 0, set()
    tag = f"/tmp/attn_asm_probe_{os.getpid()}"
    for _ in range(8):
        k = make()
        k.full_ok = full_ok
        for t, b in k.ops.items():
            if len(b) > 1 and t not in full_ok and not legal(" ;\t".join(b.values())):
                full_ok.add(t)
        lines, s, n = emit(k, steps_gen, fill)
        txt = "\n".join(lines) + "\n"
        r = assemble("\t.text\n" + txt, tag + ".o")
        assert r.returncode == 0, f"{k.name}: {r.stderr[:3000]}"
        syms = subprocess.run([f"{PEANO}/llvm-nm", "-S", tag + ".o"], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[-1]: l.split() for l in syms.splitlines()}
        size = int(syms[k.name][1], 16) if len(syms[k.name]) == 4 else 0
        if not steps_gen:
            print(f"{k.name}: {len(lines) - 10} bundles, {size} B")
            return txt
        off = int(syms[f"{k.name}_loop"][0], 16) - int(syms[k.name][0], 16)
        lend = int(syms[f"{k.name}_lend"][0], 16) - int(syms[k.name][0], 16)
        for e in ([k.entry2[0]] if k.entry2 else []) + ([f"{k.name}_qret"] if k.qret is not None else []):
            assert (int(syms[e][0], 16) - int(syms[k.name][0], 16)) % 32 == 0, f"{e}: branch target not 32 B aligned"
        if off % 32 == 0 and lend % 32 == 0:
            print(f"{k.name}: loop at cycle {s}, {n} trips generated (runtime trips = steps - {steps_gen - n}), {size} B")
            return txt
        fill = (fill + 32 - off % 32) % 32
    raise SystemExit(f"{k.name}: loop alignment failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=5, help="explicit MMAC steps of attn_mm (runtime steps >= gen - 1)")
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_asm.s"))
    a = ap.parse_args()
    txt = build(lambda: mm_kernel(a.gen, "attn_pv", merge=True), a.gen) + build(lambda: mm_kernel(2, "attn_mm2"), None) + build(exp_kernel, None) + build(l_kernel, None) + build(vt_kernel, None) + hdr_text()
    with open(a.o, "w") as f:
        f.write("// Generated by gen_attn_asm.py. Do not edit.\n\t.text\n" + txt)
    print(f"-> {a.o}")


if __name__ == "__main__":
    main()
