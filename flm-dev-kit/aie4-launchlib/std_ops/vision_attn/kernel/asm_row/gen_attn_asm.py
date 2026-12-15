#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_attn_asm.py - hand-scheduled AIE4 asm leaves of vision_attn_row.

A dedicated copy of attn_prefill/bench_row/gen_attn_asm.py (2026-11-11; its leaves passed their data checks on
hardware: attn_prefill/NOTES.md). Changes here: attn_qk (attn_mm with exactly 3 steps, straight code), attn_expn (the
exp leaf without the bias step), attn_merge (y in L1 += the accumulators); no attn_mm2 / attn_l / attn_vt / attn_ld.

    python3 gen_attn_asm.py [-o attn_asm.s]

All leaves keep the 64 fp32 accumulators dma0..31 / dmb0..31 (64 rows x 64 lanes) in registers between calls.

  void attn_bias(const void *unused, const bfloat16 *xb /*p1*/, const bfloat16 *img /*p2*/);
      The bias step of attn_exp alone: acc += xb . img (image `img` from L1, x rows `xb` [64][32]).
  void attn_expn(bfloat16 *P /*p0*/, const void *unused1, const void *unused2, bfloat16 *P1 /*p3*/, float c /*r0*/);
      attn_exp without the bias step: P = 2^(c * acc - 895). (attn_exp itself is not in the output: PM.)
  void attn_merge(const float *y /*p0*/, uint32_t *lmax /*p1*/, float *out /*p2*/);
      out = y + the accumulators, [64 rows][64 lanes] fp32 in L1 (`vadd.f y, cm half, y` -> `vst` 7 later); out can
      be y. lmax[32] = the maximum over the 64 rows of the new lanes 0..31 (the softmax sum l is one of these lanes).
  void attn_mm(const bfloat16 *x /*p0*/, const void *port /*p1*/, int steps /*r0*/, int cfg0 /*r1*/);
      One tile = `steps` MMAC steps (64 rows x 32 k x 64 lanes). cfg0 = 1: the accumulators start from zero;
      cfg0 = 0: the steps add to the accumulators (after attn_ld).
      x: [steps][64 rows][32] bf16 in L1 (`vlda` of 128 B = 2 rows on the odd cycles). Matrix images: stream port `port`
      (0 or 1, given as a pointer value: it is the register of `ss[p1]`),
      [steps][64 lanes][32 k] bf16 (1024 bit reads on the even cycles). The leaf stages the image of step 0 itself;
      the last step stages nothing. 64 cycles a step. QK: x = q block, images = K rows. PV: x = P, images = V^T.
  void attn_mm2(const bfloat16 *x /*p0*/, const void *port /*p1*/, int unused /*r0*/, int cfg0 /*r1*/);
      The same with exactly 2 steps, straight code (attn_mm needs steps >= 4): the V transposer.
  void attn_s(float *S /*p0*/, uint32_t *lmax /*p1*/, float one /*r0*/);
      Store the accumulators as fp32 [64 rows][64 lanes]. lmax[32] = the maximum over the 64 rows of the lanes
      0..31 (the softmax sum l is one of these lanes). `one` must be 1.0.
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
  void attn_ld(const float *y /*p0*/);
      The accumulators = y [64 rows][64 lanes] fp32 from L1 (128 x `vlda cm half`). PV of a later pass: attn_ld,
      attn_mm(cfg0 = 0), attn_s. (A `vadd.f` merge leaf is 1 KiB larger: the PM is full.)

Timing rules (HW, bisected; T = the cycle of `vmov zb, za`):
  mmac of row r at T + 6 + r; x pair m at T + 1 + 2 m (lands + 5); stream image row k of the NEXT step at
  T - 4 + 2 k, insert `vmov za[i0++]` >= T + 4 and <= T + 63.
  An accumulator is read (cm half) only after the last MMAC of the tile + 7.
  `vadd.f` / `vmul.f y, cm half` -> `vexp2.bf16`: 6 .. 5 + k cycles with a ring of k registers.
  `vexp2.bf16` -> `vst`: 1 .. k cycles with a ring of k registers.
  `movs i0, #0` >= 3 bundles before the first insert.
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
VM_GAP = 6       # V-slot result -> M-slot read (skill aie4-peano-hand-asm, section 10)


class Kernel:
    def __init__(self, name):
        self.name, self.ops, self.restore, self.full_ok = name, {}, [], set()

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


def mmac_step(k, T, cfg, xptr):
    """64 MMACs against the committed image; x pairs from L1 through the y0..y3 ring."""
    k.op(T, "m", "vmov\tzb, za")
    for m in range(32):
        k.op(T + 1 + 2 * m, "a", f"vlda\ty{m % 4}, [{xptr}], #128")
    for r in range(64):
        k.op(T + 6 + r, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, {xhalf(r)}, zb, {cfg}")


def save_regs(k, t, regs):
    """Callee-saved r registers that the leaf uses: (reg, value). Saved in r24.. ; restored in the ret delay slots."""
    for i, (r, v) in enumerate(regs):
        k.op(t + i, "setup", f"mov\tr{24 + i}, {r}")
        k.op(t + len(regs) + i, "setup", f"mov\t{r}, {v}" if isinstance(v, str) else f"mova\t{r}, #{v}")
        k.restore.append(f"mov\t{r}, r{24 + i}")
    return t + 2 * len(regs)


def mm_kernel(steps_gen, name="attn_mm", c0=-4, zlo=4):
    """attn_mm: absolute-cycle schedule of `steps_gen` explicit steps (T = 64 j)."""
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
    k.op(II * (steps_gen - 1) + 6 + 63 + ACC_GAP, "x", "nopx")  # the caller can read the accumulators after the return
    return k


def merge_kernel():
    """attn_merge: [p2] = [p0] + the accumulators. The schedule of the HW-verified leaf of attn_prefill bench build r4d.
    y7 = the maximum over the rows of the new lanes 0..31 (half 0): `vmax_lt.fp32` in the m slot, VM_GAP after the
    vadd.f (an M-slot op reads a V-slot result after 6 cycles), one each 2 cycles; stored at [p1] at the end.
    (`vmax_lt.fp32` does not take an accumulator half as a source: attn_s cannot have the maximum.)"""
    k = Kernel("attn_merge")
    save_regs(k, -6, [("r10", 0)])
    for i in range(128):
        k.op(i, "a", f"vlda\ty{i % 3}, [p0], #128")
        k.op(i + 5, "v", f"vadd.f\ty{3 + i % 4}, {half(i // 2, i % 2)}, y{i % 3}, r10")
        k.op(i + 12, "s", f"vst\ty{3 + i % 4}, [p2], #128")
        if i % 2 == 0:  # the sum register holds row i / 2 from i + 10 to i + 13
            k.op(i + 5 + VM_GAP, "m", f"vmax_lt.fp32\ty7, r16, {'y7' if i else 'y3'}, y{3 + i % 4}")
    k.op(127 + 13, "s", "vst\ty7, [p1, #0]")
    return k


def bias_kernel():
    """attn_bias: the bias step of attn_exp alone (acc += xb . img, image from L1); then attn_expn. Saves 1.5 KiB of PM."""
    k = Kernel("attn_bias")
    t = save_regs(k, -10, [("r10", 0)])
    k.op(t, "setup", "movs\ti0, #0")
    assert t <= -3
    for i in range(32):
        k.op(i, "b", "vldb\tza[i0++], [p2], #128")
    T = 31 + ZA_LOAD
    mmac_step(k, T, "r10", "p1")
    k.op(T + 6 + 63 + ACC_GAP, "x", "nopx")  # the caller can read the accumulators after the return
    return k


def qk_expn_kernel(c0=-4, zlo=4):
    """attn_qk_expn: 3-step MMAC s = q K^T (x = [p0], K stream ss[p1]) fused directly into P = 2^(c * s - 895)
    (half 0 -> [p2], half 1 -> [p3], c = r0). Step 2's dma{r} finishes at 128 + 6 + r + ACC_GAP = 141 + r, so
    vmul.f + vexp2.bf16 + vst starts at E = 142 (slots v, m, s; regs y4..y6, x14..x17) overlapped with step 2's
    remaining vlda + mmac.f (slots a, v2; regs y0..y3 = x0..x7). Saves ~92 cycles per 64x64 key block."""
    k = Kernel("attn_qk_expn")
    WY = [f"y{4 + i}" for i in range(4)]
    zc, used = [], set()
    for kk in range(32):
        t = max(c0 + 2 * kk + 5, zlo)
        while t in used or t == 0:
            t += 1
        used.add(t)
        zc.append(t)
    for j in range(3):
        T = II * j
        if j < 2:
            mmac_step(k, T, "r9" if j == 0 else "r10", "p0")
        else:
            k.op(T, "m", "vmov\tzb, za")
            for m in range(32):
                k.op(T + 1 + 2 * m, "a", f"vlda\ty{m % 3}, [p0], #128")
            for r in range(64):
                k.op(T + 6 + r, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, x{2 * ((r // 2) % 3) + r % 2}, zb, r10")
        if j < 2:
            for kk in range(32):
                y, tb = WY[kk % 4], T + c0 + 2 * kk
                k.op(tb, "b", f"vmovb\t{y}, ss[p1]")
                assert zlo <= zc[kk] <= II - 1 and tb + 5 <= T + zc[kk] <= tb + 8, kk
                k.op(T + zc[kk], "m", f"vmov\tza[i0++], {y}")
            k.op(T + 1, "s", "movs\ti0, #0")
    k.op(-67, "s", "movs\ti0, #0")
    for kk in range(32):
        k.op(-68 + 2 * kk, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        k.op(-63 + 2 * kk, "m", f"vmov\tza[i0++], {WY[kk % 4]}")
    t = save_regs(k, -81, [("r9", 1), ("r10", 0), ("r11", 794)])
    k.op(t, "setup", "movx\tcrintmmode, #2")
    assert t < -71
    E = 2 * II + 6 + 32 + ACC_GAP  # 173: mmac on dmb while vmul.f reads cma
    YS, XE = ["y3", "y4", "y5"], ["x12", "x13", "x14", "x15"]
    for r in range(64):
        for h in range(2):
            i = 2 * r + h
            k.op(E + i, "v", f"vmul.f\t{YS[i % 3]}, {half(r, h)}, r0, r11")
            k.op(E + i + SUM_EXP, "m", f"vexp2.bf16\t{XE[i % 4]}, {YS[i % 3]}")
            k.op(E + i + SUM_EXP + EXP_ST, "s", f"vst\t{XE[i % 4]}, [{'p2' if h == 0 else 'p3'}], #64")
    return k


def exp_kernel(bias=True):
    k = Kernel("attn_exp" if bias else "attn_expn")
    t = save_regs(k, -10, [("r10", 0), ("r11", 794)])
    k.op(t, "setup", "movs\ti0, #0")
    assert t <= -3
    E = 0
    if bias:
        # (1) bias step: image from L1, commit, 64 MMACs (accumulate)
        for i in range(32):
            k.op(i, "b", "vldb\tza[i0++], [p2], #128")
        T = 31 + ZA_LOAD
        mmac_step(k, T, "r10", "p1")
        E = T + 6 + 63 + ACC_GAP
    # (2) P = 2^(c acc - 895): one half row a cycle; half 0 of a row to [p0], half 1 to [p3]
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
    """attn_s: store the accumulators. y7 = the maximum over the rows of lanes 0..31, stored at [p1] at the end, as
    attn_merge. `vmax_lt.fp32` does not take an accumulator half: `vmul.f y, cm half, r0` (r0 = 1.0, the read of
    attn_expn) in the v slot, the maximum VM_GAP later in the m slot."""
    k = Kernel("attn_s")
    save_regs(k, -8, [("r11", 794)])
    for r in range(64):
        for h in range(2):
            k.op(2 * r + h, "s", f"vst\t{half(r, h)}, [p0], #128")
        k.op(2 * r, "v", f"vmul.f\ty{4 + r % 3}, {half(r, 0)}, r0, r11")
        k.op(2 * r + VM_GAP, "m", f"vmax_lt.fp32\ty7, r16, {'y7' if r else 'y4'}, y{4 + r % 3}")
    k.op(126 + VM_GAP + 3, "s", "vst\ty7, [p1, #0]")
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
        blk = [k.bundle(t, True) for t in range(s, s + L)]
        n = 1
        while s + (n + 1) * L <= t1 and [k.bundle(t, True) for t in range(s + n * L, s + (n + 1) * L)] == blk:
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
    out += ["\t" + f for f in FILL[fill]]
    tend = ts[-1]
    e0 = ts[0]
    if steps_gen:
        for t in range(ts[0], s):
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
    out += [f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
            f"\t.long\t{nm}", "\t.byte\t0", ""]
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
        if off % 32 == 0 and lend % 32 == 0:
            print(f"{k.name}: loop at cycle {s}, {n} trips generated (runtime trips = steps - {steps_gen - n}), {size} B")
            return txt
        fill = (fill + 32 - off % 32) % 32
    raise SystemExit(f"{k.name}: loop alignment failed")



def mm_half_kernel(steps_gen, name="attn_mm_half"):
    """attn_mm_half: same as attn_mm, but reads only 16 x 128 B (half-0: lanes 0..31) per step into za[0..15]."""
    k = Kernel(name)
    WY = [f"y{4 + i}" for i in range(4)]
    for j in range(steps_gen):
        T = II * j
        mmac_step(k, T, "r9" if j == 0 else "r10", "p0")
        if j < steps_gen - 1:
            k.op(T + 1, "s", "movs\ti0, #0")
            for kk in range(16):
                tb = T + 4 + 2 * kk
                k.op(tb, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
                k.op(tb + 5, "m", f"vmov\tza[i0++], {WY[kk % 4]}")
    k.op(-39, "s", "movs\ti0, #0")
    for kk in range(16):
        k.op(-38 + 2 * kk, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        k.op(-33 + 2 * kk, "m", f"vmov\tza[i0++], {WY[kk % 4]}")
    t = save_regs(k, -79, [("r9", "r1"), ("r10", 0)])
    k.op(t, "setup", "movx\tcrintmmode, #2")
    assert t < -71
    k.op(II * (steps_gen - 1) + 6 + 63 + ACC_GAP, "x", "nopx")
    return k


def _xhalf3(r):
    return f"x{2 * ((r // 2) % 3) + r % 2}"


def _place_mmac3(k, T, cfg, xptr="p0"):
    k.op(T, "m", "vmov\tzb, za")
    for m in range(32):
        k.op(T + 1 + 2 * m, "a", f"vlda\ty{m % 3}, [{xptr}], #128")
    for r in range(64):
        k.op(T + 6 + r, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, {_xhalf3(r)}, zb, {cfg}")


def _stage_full(k, T, c0=-4, zlo=4, skip_m=None):
    WY = ["y4", "y5", "y6", "y7"]
    used = set(skip_m or ())
    k.op(T + 1, "s", "movs\ti0, #0")
    for kk in range(32):
        tb = T + c0 + 2 * kk
        k.op(tb, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        t = max(c0 + 2 * kk + 5, zlo)
        while t in used or t == 0:
            t += 1
        used.add(t)
        assert zlo <= t <= 63 and tb + 5 <= T + t <= tb + 8, (kk, t, tb - T)
        k.op(T + t, "m", f"vmov\tza[i0++], {WY[kk % 4]}")


def _stage_half(k, T, c0=4, skip_first=0):
    WY = ["y4", "y5", "y6", "y7"]
    k.op(T + 1, "s", "movs\ti0, #0")
    for kk in range(16):
        tb = T + c0 + 2 * kk
        if kk >= skip_first:
            k.op(tb, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        tm = tb + 5
        assert tm != T
        k.op(tm, "m", f"vmov\tza[i0++], {WY[kk % 4]}")


def _emit_labeled(k, labels, multi_ret=False):
    nm = k.name
    for t, b in k.ops.items():
        if len(b) > 1 and not legal(" ;\t".join(b.values())):
            k.full_ok.add(t)
    ts = sorted(k.ops)
    if not multi_ret:
        tret = max(ts[-1] + 1, max(labels.keys(), default=ts[0]) + 1)
        k.op(tret, "c", "ret\tlr")
        for i, r in enumerate(k.restore):
            k.op(tret + 1 + i, "restore", r)
        tend = tret + 5
    else:
        tend = ts[-1]
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}", "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    for t in range(ts[0], tend + 1):
        if t in labels:
            out.append(f"{labels[t]}:")
        out.append("\t" + k.bundle(t))
    out += ["\t.p2align\t5", f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}", f"\t.long\t{nm}", "\t.byte\t0", ""]
    txt = "\n".join(out) + "\n"
    tag = f"/tmp/attn_asm_fast_{nm}_{os.getpid()}"
    r = assemble("\t.text\n" + txt, tag + ".o")
    assert r.returncode == 0, f"{nm}: {r.stderr[:3000]}"
    syms = subprocess.run([f"{PEANO}/llvm-nm", "-S", tag + ".o"], check=True, capture_output=True, text=True).stdout
    syms = {l.split()[-1]: l.split() for l in syms.splitlines()}
    sz = int(syms[nm][1], 16)
    print(f"{nm}: {tend + 1 - ts[0]} bundles, {sz} B")
    return txt


def build_qk_expn_pass():
    """attn_qk_expn_pass(q p0, port p1, p0_out p2, p1_out p3, float c r0, int nb r1):
    Runs nb >= 1 consecutive 3-step q K^T + P = 2^(c * s - 895) blocks in a compressed jnz loop (331 cyc/blk).
    Stages the next block's K0 during step 2; on block nb - 1 stages Tile 0 Step 0 V^T into za for attn_pv_2tile."""
    k = Kernel("attn_qk_expn_pass")
    t = save_regs(k, -89, [("r9", 1), ("r10", 0), ("r11", 794)])
    k.op(t, "setup", "mov\tr27, m0")
    k.restore.append("mov\tm0, r27")
    k.op(t + 1, "setup", "movxm\tm0, #4096")
    k.op(t + 2, "setup", "mov\tp4, p0")
    k.op(t + 3, "setup", "movx\tcrintmmode, #2")
    assert t + 3 < -77
    k.op(-77, "s", "movs\ti0, #0")
    WY = ["y4", "y5", "y6", "y7"]
    for kk in range(32):
        k.op(-76 + 2 * kk, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        k.op(-71 + 2 * kk, "m", f"vmov\tza[i0++], {WY[kk % 4]}")
    for j in range(3):
        T = II * j
        _place_mmac3(k, T, "r9" if j == 0 else "r10", "p0")
        _stage_full(k, T)
    k.op(192, "x", "mov\tp0, p4")
    E = 186
    YS, XE = ["y3", "y4", "y5"], ["x12", "x13", "x14", "x15"]
    for r in range(64):
        for h in range(2):
            i = 2 * r + h
            k.op(E + i, "v", f"vmul.f\t{YS[i % 3]}, {half(r, h)}, r0, r11")
            k.op(E + i + SUM_EXP, "m", f"vexp2.bf16\t{XE[i % 4]}, {YS[i % 3]}")
            k.op(E + i + SUM_EXP + EXP_ST, "s", f"vst\t{XE[i % 4]}, [{'p2' if h == 0 else 'p3'}], #64")
    k.op(315, "x", "add\tr1, r1, #-1")
    k.op(321, "lng", "jnz\tr1, #attn_qk_expn_pass_loop")
    k.op(325, "a", "padda\t[p2], m0")
    k.op(325, "b", "paddb\t[p3], m0")
    k.op(326, "x", "nopx")
    return _emit_labeled(k, {-4: "attn_qk_expn_pass_loop"})


def build_pv_2tile():
    """attn_pv_2tile(p p0, port p1, y0 p2, y1 p3, lmax p4, int steps r0, float one_or_zero r1):
    Assumes Tile 0 Step 0 V^T is already in za (from attn_qk_expn_pass). steps >= 4 (2 * nb >= 4).
    - 2-step structure per tile (Step 0 folded into Loop using dynamic r11 = r9 -> r10): saves ~1.3 KB PM, 0 extra cyc!
    - Early M0 at 108 (overlaps Tile 0 Final Step dmb tail) and M1 at TL+64.
    - Uses y0, y1 for P vlda -> frees y2..y7 for M0/M1 overlap and y0/y1 for M1 lmax.
    """
    def _mmac2(k, T, cfg, xptr="p0", cfg_first2=None):
        k.op(T, "m", "vmov	zb, za")
        for m in range(32):
            y = m & 1
            k.op(T + 2 * m + 1, "a", f"vlda	y{y}, [{xptr}], #128")
            for h in range(2):
                r = 2 * m + h
                c = cfg_first2 if (cfg_first2 is not None and r < 2) else cfg
                k.op(T + 6 + r, "v2", f"mmac.f	{acc(r)}, {acc(r)}, x{2 * y + h}, zb, {c}")

    k = Kernel("attn_pv_2tile")
    t = save_regs(k, -39, [("r9", 1), ("r10", 0), ("r11", 1)])
    k.op(t, "setup", "mov	r29, p6")
    k.op(t + 1, "setup", "mov	r28, p7")
    k.op(t + 2, "setup", "mov	r22, m0")
    k.op(t + 3, "setup", "mov	r23, m1")
    k.op(t + 4, "setup", "mov	p6, p2")
    k.op(t + 5, "setup", "mov	p7, p3")
    k.op(t + 6, "setup", "mov	p5, p0")
    k.op(t + 7, "setup", "or	r27, r1, r1")    # sel.eqz cond reg in r24..r31 (r29 caller-saved)
    k.op(t + 8, "setup", "mov	r4, p4")
    k.op(t + 9, "setup", "mova	r7, #128")
    k.op(t + 10, "setup", "add	r4, r4, r7")   # r4 = lmax + 128 = zero128
    k.op(t + 11, "setup", "mov	r5, p2")
    k.op(t + 12, "setup", "mov	r6, p3")
    k.op(t + 13, "setup", "sel.eqz	r5, r4, r5, r27")
    k.op(t + 14, "setup", "sel.eqz	r6, r4, r6, r27")
    k.op(t + 15, "setup", "mov	p2, r5")
    k.op(t + 16, "setup", "mov	p3, r6")
    k.op(t + 17, "setup", "mova	r4, #128")
    k.op(t + 18, "setup", "mova	r5, #256")
    k.op(t + 19, "setup", "mova	r6, #0")
    k.op(t + 20, "setup", "sel.eqz	r4, r6, r4, r27")
    k.op(t + 21, "setup", "sel.eqz	r5, r6, r5, r27")
    k.op(t + 22, "setup", "mov	m0, r4")
    k.op(t + 23, "setup", "mov	m1, r5")
    k.op(t + 24, "setup", "add	r2, r0, #-1")  # steps - 1 loop iterations (Steps 0 .. steps-2)
    k.op(t + 25, "setup", "add	r3, r0, #-1")
    k.op(t + 26, "setup", "movx	crintmmode, #2")
    assert t + 26 < -4

    # ---- Tile 0: Loop Step (T=0, r11, cut [8..71]) + Final Step (T=64, r10) ----
    _mmac2(k, 0, "r11", "p0")
    _stage_full(k, 0)
    _mmac2(k, 64, "r10", "p0")
    # Stage Tile 1 Step 0 (16 reads total): kk=0..5 match _stage_full(64) inside [60..70], kk=6..15 finish by 95!
    WY = ["y4", "y5", "y6", "y7"]
    k.op(65, "s", "movs	i0, #0")
    for kk in range(16):
        tb = 60 + 2 * kk
        tm = 68 + kk if kk < 4 else tb + 5
        k.op(tb, "b", f"vmovb	{WY[kk % 4]}, ss[p1]")
        k.op(tm, "m", f"vmov	za[i0++], {WY[kk % 4]}")
    k.op(60, "x", "add	r2, r2, #-1")
    k.op(66, "lng", "jnz	r2, #attn_pv_2tile_t0")
    k.op(70, "x", "or	r11, r10, r10")  # after r=63 (69), 2 cyc before loop entry r=2 (72)

    M0 = 108
    k.op(M0 - 2, "x", "movx	r11, #794")
    k.op(M0 + 20, "x", "mov	p0, p5")
    k.op(M0 + 136, "x", "or	r11, r9, r9")
    for i in range(128):
        yl = f"y{2 + i % 3}"
        ya = f"y{5 + i % 3}"
        k.op(M0 + i, "b", f"vldb	{yl}, [p2], m0")
        k.op(M0 + i + 5, "v", f"vadd.f	{ya}, {half(i // 2, i % 2)}, {yl}, r11")
        k.op(M0 + i + 12, "s", f"vst	{ya}, [p6], #128")

    T1 = M0 + 140
    _mmac2(k, T1, "r11", "p0")
    _stage_half(k, T1, c0=8)
    _mmac2(k, T1 + 64, "r10", "p0")
    k.op(T1 + 65, "s", "movs	i0, #0")
    k.op(T1 + 60, "x", "add	r3, r3, #-1")
    k.op(T1 + 66, "lng", "jnz	r3, #attn_pv_2tile_t1")
    k.op(T1 + 70, "x", "or	r11, r10, r10")

    # Tile 1 Merge (M1) + lmax inline at TL + 59 (yd writes y0/y1 at TL+70 > last Tile 1 mmac at TL+69!).
    TL = T1 + 64
    M1S = TL + 59
    k.op(M1S, "x", "movx	r11, #794")  # FP32_CFG for M1 vadd.f (5 cyc before M1S+5)
    for r in range(64):
        yl = f"y{2 + r % 3}"
        ya = f"y{5 + r % 3}"
        yd = "y1" if (r & 1) else "y0"
        k.op(M1S + r, "b", f"vldb	{yl}, [p3], m1")
        k.op(M1S + r + 5, "v", f"vadd.f	{ya}, {half(r, 0)}, {yl}, r11")
        k.op(M1S + r + 12, "s", f"vst	{ya}, [p7], #256")
        k.op(M1S + r + 5 + VM_GAP, "m", f"vmax_lt.fp32	{yd}, r16, {yd if r >= 2 else ya}, {ya}")
    k.op(M1S + 63 + 5 + VM_GAP + 2, "m", "vmax_lt.fp32	y0, r16, y0, y1")
    k.op(M1S + 63 + 5 + VM_GAP + 3, "m", "mov	m0, r22")
    k.op(M1S + 63 + 5 + VM_GAP + 4, "m", "mov	m1, r23")
    k.op(M1S + 63 + 5 + VM_GAP + 5, "s", "vst	y0, [p4, #0]")
    k.op(M1S + 63 + 5 + VM_GAP + 5, "m", "mov	p6, r29")
    k.op(M1S + 63 + 5 + VM_GAP + 6, "m", "mov	p7, r28")

    # Strict assertions on stream read counts & loop invariants!
    def cnt(a, b):
        return sum(1 for t in range(a, b) if "vmovb" in k.ops.get(t, {}).get("b", ""))
    assert cnt(-39, 8) == 6, f"t0 pre={cnt(-39, 8)}"
    assert cnt(8, 72) == 32, f"t0 loop={cnt(8, 72)}"
    assert cnt(72, 108) == 10, f"t0 post={cnt(72, 108)}"
    assert cnt(T1, T1 + 8) == 0 and cnt(T1 + 8, T1 + 72) == 16 and cnt(T1 + 72, TL + 44) == 0
    labels = {8: "attn_pv_2tile_t0", T1 + 8: "attn_pv_2tile_t1"}
    return _emit_labeled(k, labels, multi_ret=False)



def _emit_raw(nm, body_lines):
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}", "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    out += body_lines
    out += ["\t.p2align\t5", f".L{nm}_end:", f"\t.size\t{nm}, .L{nm}_end-{nm}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}", f"\t.long\t{nm}", "\t.byte\t0", ""]
    txt = "\n".join(out) + "\n"
    tag = f"/tmp/attn_asm_fast_{nm}_{os.getpid()}"
    r = assemble("\t.text\n" + txt, tag + ".o")
    assert r.returncode == 0, f"{nm}: {r.stderr[:3000]}"
    syms = subprocess.run([f"{PEANO}/llvm-nm", "-S", tag + ".o"], check=True, capture_output=True, text=True).stdout
    syms = {l.split()[-1]: l.split() for l in syms.splitlines()}
    sz = int(syms[nm][1], 16)
    print(f"{nm}: {sz} B")
    return txt


def build_put_buf():
    """attn_put_buf(const void *src p0, int n r0):
    1.00 cyc/vec contiguous 64B stream output (8-bundle ZOL + compact rem loop). Zero over-read."""
    L = [
        "\tmova\tr2, #-3",
        "\tmova\tr4, #7",
        "\tlshl\tr3, r0, r2",
        "\tand\tr0, r0, r4",
        "\tnop",
        "\tjz\tr3, #.Lapb_rem",
        "\tmovxm\tls, #.Lapb_loop",
        "\tmovxm\tle, #.Lapb_lend",
        "\tadd\tr3, r3, #-1",
        "\tnop",
        "\tnop",
        "\tvldb\tx0, [p0], #64",
        "\tvldb\tx1, [p0], #64",
        "\tvldb\tx2, [p0], #64",
        "\tvldb\tx3, [p0], #64",
        "\tvldb\tx4, [p0], #64",
        "\tjz\tr3, #.Lapb_epi",
        "\tadd.nc\tlc, r3, #0",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\t.p2align\t5",
        ".Lapb_loop:",
        "\tnop ;\tnopa ;\tvldb\tx5, [p0], #64 ;\tvmov\tms, x0 ;\tnopxm ;\tnopv ;\tnopv2",
        "\tvldb\tx6, [p0], #64 ;\tvmov\tms, x1",
        "\tvldb\tx7, [p0], #64 ;\tvmov\tms, x2",
        "\tvldb\tx0, [p0], #64 ;\tvmov\tms, x3",
        "\tvldb\tx1, [p0], #64 ;\tvmov\tms, x4",
        "\tnop ;\tnopa ;\tvldb\tx2, [p0], #64 ;\tvmov\tms, x5 ;\tnopxm ;\tnopv ;\tnopv2",
        "\tnop ;\tnopa ;\tvldb\tx3, [p0], #64 ;\tvmov\tms, x6 ;\tnopxm ;\tnopv ;\tnopv2",
        "\t.p2align\t5",
        ".Lapb_lend:",
        "\tnop ;\tnopa ;\tvldb\tx4, [p0], #64 ;\tvmov\tms, x7 ;\tnopxm ;\tnopv ;\tnopv2",
        ".Lapb_epi:",
        "\tvldb\tx5, [p0], #64 ;\tvmov\tms, x0",
        "\tvldb\tx6, [p0], #64 ;\tvmov\tms, x1",
        "\tvldb\tx7, [p0], #64 ;\tvmov\tms, x2",
        "\tvmov\tms, x3",
        "\tvmov\tms, x4",
        "\tvmov\tms, x5",
        "\tvmov\tms, x6",
        "\tvmov\tms, x7",
        ".Lapb_rem:",
        "\tjz\tr0, #.Lapb_done",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\t.p2align\t2",
        ".Lapb_rloop:",
        "\tvldb\tx0, [p0], #64 ;\tadd\tr0, r0, #-1",
        "\tnop",
        "\tjnz\tr0, #.Lapb_rloop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tvmov\tms, x0",
        "\tnop",
        ".Lapb_done:",
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return _emit_raw("attn_put_buf", L)




def _zol_full(b):
    """Format a 32-byte full bundle dict (keys in FULL) for ZOL start/end."""
    return "\t" + " ;\t".join(b.get(sl, n) for sl, n in FULL)



def build_drain_kv():
    """attn_drain_kv(int n_vecs r0): drain n_vecs (even, >= 2) from SS port 1 at 1.0 cyc/vec."""
    L = [
        "\tmova\tp0, #1",
        "\tmova\tr2, #-1",
        "\tlshl\tr3, r0, r2",
        "\tmovxm\tls, #.Ladk_loop",
        "\tmovxm\tle, #.Ladk_lend",
        "\tadd.nc\tlc, r3, #0",
        "\tnop",
        "\tnop",
        "\t.p2align\t5",
        ".Ladk_loop:",
        _zol_full({"x": "vmovx\tx0, ss[p0]"}),
        "\t.p2align\t5",
        ".Ladk_lend:",
        _zol_full({"x": "vmovx\tx0, ss[p0]"}),
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return _emit_raw("attn_drain_kv", L)


def build_put_rep():
    """attn_put_rep(const void *vec_ptr p0, int n r0):
    1.00 cyc/vec stream output of n copies of *(v16int32*)p0 (n >= 1). Uses 2-bundle ZOL + odd tail."""
    L = [
        "\tvldb\tx0, [p0, #0]",
        "\tmova\tr2, #-1",
        "\tmova\tr4, #1",
        "\tlshl\tr3, r0, r2",
        "\tand\tr0, r0, r4",
        "\tjz\tr3, #.Lapr_odd",
        "\tmovxm\tls, #.Lapr_loop",
        "\tmovxm\tle, #.Lapr_lend",
        "\tadd.nc\tlc, r3, #0",
        "\tnop",
        "\tnop",
        "\t.p2align\t5",
        ".Lapr_loop:",
        _zol_full({"s": "vmov\tms, x0"}),
        "\t.p2align\t5",
        ".Lapr_lend:",
        _zol_full({"s": "vmov\tms, x0"}),
        ".Lapr_odd:",
        "\tjz\tr0, #.Lapr_done",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tvmov\tms, x0",
        ".Lapr_done:",
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return _emit_raw("attn_put_rep", L)


def build_put_stride3():
    """attn_put_stride3(const void *src p0, int n r0, const void *k_tail p1, uint32_t k_mask r1):
    Stream n (>= 1) vectors from p0 with stride 192 B (3 x 64 B), applying vsel.16(k_tail, v, k_mask).
    Pipelined 1.0 cyc/vec for n >= 7? Even simpler: non-overlapped 8-cyc ZOL? Wait: 64*8=512 cyc!
    Better: 2.0 cyc/vec pipelined 6-stage ZOL (n >= 1): 64*2 = 128 cyc (0.11 us/step = 0.32 us/block), ~224 B!
    Wait: 1.0 cyc/vec pipelined with 6-vec prologue/epilogue for n >= 6 (plus scalar tail for n < 6):
    64*1 = 64 cyc (0.05 us/step = 0.16 us/block)!"""
    # Use simple 8-cyc non-overlapped ZOL for n < 8 (or just always 2-cyc/vec? Let's do 2-cyc pipelined?
    # Even cleaner: 1-cyc/vec! vldb->vsel.16 = +5, vsel.16->vmov ms = +1 -> 6-cycle latency!
    # Unroll 2-bundle loop? No, 1-vec/cyc needs 6 rotating regs x0..x5 (6-bundle ZOL for n >= 12) OR
    # 7-cycle non-overlapped ZOL: 64 * 7 = 448 cyc/step = 1344 cyc/block (too slow).
    # 2-cyc/vec needs 4 rotating regs (x0..x3) -> 4*2 = 8 cycles -> 64 * 2 = 128 cyc/step = 384 cyc = 0.32 us/blk!
    # Look how tiny 4-reg 2-cyc/vec is (handles ANY n >= 4, and for n < 4 simple loop!):
    # Wait: vldb -> vsel.16 is +5 cycles, vsel.16 -> vmov ms is +1 cycle!
    # With 4 regs (x0,x1,x2,x3) at 2 cyc/vec (8 cyc per 4 vecs):
    #   c0: vldb x0, [p0], m0 ; vsel.16 x1, x11, x1, r16  (x1 loaded 6 cyc ago -> +6 >= +5!)
    #   c1: vmov ms, x1                                    (x1 sel'd 1 cyc ago -> +1!)
    #   c2: vldb x1, [p0], m0 ; vsel.16 x2, x11, x2, r16
    #   c3: vmov ms, x2
    #   c4: vldb x2, [p0], m0 ; vsel.16 x3, x11, x3, r16
    #   c5: vmov ms, x3
    #   c6: vldb x3, [p0], m0 ; vsel.16 x0, x11, x0, r16
    #   c7: vmov ms, x0
    # Wait: prologue loads x1, x2, x3 (3 loads, 6 cycles!). Then loop runs k = (n - 3) // 4 times (if n >= 7)!
    # Wait: x1, x2, x3 = 3 in-flight loads, so loop starts with load #4 (x0), sel #1 (x1), put #1 (x1)!
    # At end of loop, 3 vecs remain in x1, x2, x3 (epilogue) + rem = (n - 3) % 4!
    # Even simpler: load x0, x1, x2 (3 loads) -> loop loads x3, x0, x1, x2 (4 loads) and outputs x0, x1, x2, x3!
    # Check ages inside loop (8 cycles per 4 vecs):
    #   prolog:
    #     p0: vldb x0, [p0], m0  (t=-6)
    #     p1: nop
    #     p2: vldb x1, [p0], m0  (t=-4)
    #     p3: nop
    #     p4: vldb x2, [p0], m0  (t=-2)
    #     p5: nop
    #   loop (runs (n-3)>>2 times):
    #     c0: vldb x3, [p0], m0 ; vsel.16 x0, x11, x0, r16  (x0 loaded at -6 -> +6 ✓)
    #     c1: vmov ms, x0                                    (+1 ✓)
    #     c2: vldb x0, [p0], m0 ; vsel.16 x1, x11, x1, r16  (x1 loaded at -4 -> +6 ✓)
    #     c3: vmov ms, x1                                    (+1 ✓)
    #     c4: vldb x1, [p0], m0 ; vsel.16 x2, x11, x2, r16  (x2 loaded at -2 -> +6 ✓)
    #     c5: vmov ms, x2                                    (+1 ✓)
    #     c6: vldb x2, [p0], m0 ; vsel.16 x3, x11, x3, r16  (x3 loaded at c0 -> +6 ✓)
    #     c7: vmov ms, x3                                    (+1 ✓)
    #   epilog (outputs the 3 remaining loaded vecs x0, x1, x2):
    #     e0: vsel.16 x0, x11, x0, r16  (x0 loaded at c2 -> +6 ✓)
    #     e1: vmov ms, x0
    #     e2: vsel.16 x1, x11, x1, r16  (x1 loaded at c4 -> +6 ✓)
    #     e3: vmov ms, x1
    #     e4: vsel.16 x2, x11, x2, r16  (x2 loaded at c6 -> +6 ✓)
    #     e5: vmov ms, x2
    #   rem loop (0..3 remaining vecs, 8 cyc/vec):
    #     runs for n < 7 too!
    L = [
        "\tmov\tr27, m0",
        "\tmova\tm0, #192",
        "\tvldb\tx11, [p1, #0]",
        "\tor\tr16, r1, r1",
        "\tadd\tr2, r0, #-3",
        "\tmova\tr3, #-2",
        "\tmova\tr4, #4",
        "\tlt\tr4, r2, r4",
        "\tjnz\tr4, #.Lps3_rem_chk",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tlshl\tr5, r2, r3",
        "\tmova\tr6, #3",
        "\tand\tr0, r2, r6",
        "\tmovxm\tls, #.Lps3_loop",
        "\tmovxm\tle, #.Lps3_lend",
        "\tvldb\tx0, [p0], m0",
        "\tnop",
        "\tvldb\tx1, [p0], m0",
        "\tadd.nc\tlc, r5, #0",
        "\tvldb\tx2, [p0], m0",
        "\tnop",
        "\t.p2align\t5",
        ".Lps3_loop:",
        _zol_full({"b": "vldb\tx3, [p0], m0", "m": "vsel.16\tx0, x11, x0, r16"}),
        "\tvmov\tms, x0",
        "\tvldb\tx0, [p0], m0 ;\tvsel.16\tx1, x11, x1, r16",
        "\tvmov\tms, x1",
        "\tvldb\tx1, [p0], m0 ;\tvsel.16\tx2, x11, x2, r16",
        "\tvmov\tms, x2",
        "\tvldb\tx2, [p0], m0 ;\tvsel.16\tx3, x11, x3, r16",
        "\t.p2align\t5",
        ".Lps3_lend:",
        _zol_full({"s": "vmov\tms, x3"}),
        "\tvsel.16\tx0, x11, x0, r16",
        "\tvmov\tms, x0",
        "\tvsel.16\tx1, x11, x1, r16",
        "\tvmov\tms, x1",
        "\tvsel.16\tx2, x11, x2, r16",
        "\tvmov\tms, x2",
        ".Lps3_rem_chk:",
        "\tjz\tr0, #.Lps3_done",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        ".Lps3_rloop:",
        "\tvldb\tx0, [p0], m0",
        "\tadd\tr0, r0, #-1",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tvsel.16\tx0, x11, x0, r16",
        "\tjnz\tr0, #.Lps3_rloop",
        "\tvmov\tms, x0",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        ".Lps3_done:",
        "\tmov\tm0, r27",
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return _emit_raw("attn_put_stride3", L)


def _build_transpose_v_oct(name, to_stream):
    """Transpose nocts octets of [32 rows x 8 bf16] -> [8 dims x 32 rows] masked by kbits.
    vrec8 layout: octet stride = 1024 B (half 0 = 512 B, half 1 = 512 B).
    - attn_transpose_v_oct_ms(const void *src p0, uint32_t kbits r0, int nocts r1): streams directly to MS 0!
    - attn_transpose_v_oct_st(void *dst p0, const void *src p1, uint32_t kbits r0, int nocts r1): stores to dst!
    3-stage hardware vshuffle: T16_8x8 (54/55) -> T128_2x4 (34/35) -> T256_2x2 (18/19)."""
    src = "p0" if to_stream else "p1"
    lbl = "tvom" if to_stream else "tvos"
    def emit_out(reg):
        return f"vmov\tms, {reg}" if to_stream else f"vst\t{reg}, [p0], #64"
    L = [
        "	mov	r27, m0 ;	mova	m0, #512",
        "	mov	r16, r0 ;	mova	r28, #0",
        f"	mova	r2, #54 ;	movxm	ls, #.L{lbl}_loop",
        f"	mova	r3, #55 ;	movxm	le, #.L{lbl}_lend",
        "	mova	r4, #34 ;	add.nc	lc, r1, #0",
        "	mova	r5, #35 ;	vbcst.16	x15, r28",
        "	mova	r6, #18",
        "	mova	r7, #19",
        "	.p2align	5",
        f".L{lbl}_loop:",
        _zol_full({"b": f"vldb	x0, [{src}], #64"}),
        f"	vldb	x1, [{src}], #64",
        f"	vldb	x2, [{src}], #64",
        f"	vldb	x3, [{src}], #64",
        f"	vldb	x4, [{src}], #64",
        f"	vldb	x5, [{src}], #64",
        f"	vldb	x6, [{src}], #64 ;	vshuffle	x8, x0, x1, r2",
        f"	vldb	x7, [{src}], #64 ;	vshuffle	x12, x0, x1, r3",
        f"	padda	[{src}], m0 ;	vshuffle	x9, x2, x3, r2",
        "	vshuffle	x13, x2, x3, r3",
        "	vshuffle	x10, x4, x5, r2",
        "	vshuffle	x14, x4, x5, r3",
        "	vshuffle	x11, x6, x7, r2",
        "	vshuffle	x0, x6, x7, r3",
        # Stage 2: T128_2x4
        "	vshuffle	x1, x8, x9, r4",
        "	vshuffle	x2, x8, x9, r5",
        "	vshuffle	x3, x10, x11, r4",
        "	vshuffle	x4, x10, x11, r5",
        "	vshuffle	x5, x12, x13, r4",
        "	vshuffle	x6, x12, x13, r5",
        "	vshuffle	x7, x14, x0, r4",
        "	vshuffle	x8, x14, x0, r5",
        # Stage 3: T256_2x2 -> o0..o7 (x9..x14, x0, x1)
        "	vshuffle	x9, x1, x3, r6",
        "	vshuffle	x10, x1, x3, r7",
        "	vshuffle	x11, x2, x4, r6",
        "	vshuffle	x12, x2, x4, r7",
        "	vshuffle	x13, x5, x7, r6",
        "	vshuffle	x14, x5, x7, r7",
        "	vshuffle	x0, x6, x8, r6",
        "	vshuffle	x1, x6, x8, r7",
        # Mask valid keys (vsel.16) + emit (vmov ms or vst)
        "	vsel.16	x9, x15, x9, r16",
        f"	vsel.16	x10, x15, x10, r16 ;	{emit_out('x9')}",
        f"	vsel.16	x11, x15, x11, r16 ;	{emit_out('x10')}",
        f"	vsel.16	x12, x15, x12, r16 ;	{emit_out('x11')}",
        f"	vsel.16	x13, x15, x13, r16 ;	{emit_out('x12')}",
        f"	vsel.16	x14, x15, x14, r16 ;	{emit_out('x13')}",
        f"	vsel.16	x0, x15, x0, r16 ;	{emit_out('x14')}",
        f"	vsel.16	x1, x15, x1, r16 ;	{emit_out('x0')}",
        "	.p2align	5",
        f".L{lbl}_lend:",
        _zol_full({"s": emit_out("x1")}),
        "	mov	m0, r27",
        "	ret	lr",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
    ]
    return _emit_raw(name, L)


def build_transpose_v_oct_ms():
    return _build_transpose_v_oct("attn_transpose_v_oct_ms", True)


def build_transpose_v_oct_st():
    return _build_transpose_v_oct("attn_transpose_v_oct_st", False)






def build_transpose_v_oct_ms_full():
    """attn_transpose_v_half_full(void *d1 p0, const void *vh p1):
    Full-mask (kbits == ~0u) fused half-block V transpose for HEAD_DIM == 72 (8 MS octets + 1 ST octet + ones row):
    - Prolog + 7x 24-cyc ZOL streams octets 0..7 to MS 0 AND preloads octet 8 into x0..x7!
    - Epilog transposes octet 8 in x0..x7 -> stores 8 vecs to [p0] + 1 ones vec (0x3f80) to [p0] while streaming o4..o7 of octet 7!
    Total ~238 cycles/half = 476 cycles/block for ALL Tile 0 MS + Tile 1 ST + ones!"""
    L = [
        "	mov	r27, m0 ;	mova	m0, #512 ;	vldb	x0, [p1], #64",
        "	mova	r0, #7 ;	vldb	x1, [p1], #64 ;	movxm	ls, #.Ltvf_loop",
        "	mova	r2, #54 ;	vldb	x2, [p1], #64 ;	movxm	le, #.Ltvf_lend",
        "	mova	r3, #55 ;	vldb	x3, [p1], #64",
        "	mova	r4, #34 ;	vldb	x4, [p1], #64",
        "	mova	r5, #35 ;	vldb	x5, [p1], #64",
        "	vldb	x6, [p1], #64 ;	vshuffle	x8, x0, x1, r2",
        "	vldb	x7, [p1], #64 ;	vshuffle	x9, x0, x1, r3",
        "	padda	[p1], m0 ;	vshuffle	x10, x2, x3, r2",
        "	mova	r6, #18 ;	vshuffle	x11, x2, x3, r3",
        "	mova	r7, #19 ;	vshuffle	x12, x4, x5, r2",
        "	vshuffle	x13, x4, x5, r3",
        "	vshuffle	x14, x6, x7, r2",
        "	vshuffle	x15, x6, x7, r3",
        # Stage 2 of octet 0 + setup lc=7
        "	add.nc	lc, r0, #0 ;	vshuffle	x0, x8, x10, r4",
        "	vshuffle	x1, x8, x10, r5",
        "	vshuffle	x2, x12, x14, r4",
        "	vshuffle	x3, x12, x14, r5",
        "	vshuffle	x4, x9, x11, r4",
        "	vshuffle	x5, x9, x11, r5",
        "	vshuffle	x6, x13, x15, r4",
        "	vshuffle	x7, x13, x15, r5",
        # Stage 3 of octet 0 + load octet 1 + stream o0..o3
        "	vldb	x0, [p1], #64 ;	vshuffle	x8, x0, x2, r6",
        "	vldb	x1, [p1], #64 ;	vshuffle	x9, x0, x2, r7 ;	vmov	ms, x8",
        "	vldb	x2, [p1], #64 ;	vshuffle	x10, x1, x3, r6",
        "	vldb	x3, [p1], #64 ;	vshuffle	x11, x1, x3, r7 ;	vmov	ms, x9",
        "	vldb	x4, [p1], #64 ;	vshuffle	x12, x4, x6, r6",
        "	vldb	x5, [p1], #64 ;	vshuffle	x13, x4, x6, r7 ;	vmov	ms, x10",
        "	vldb	x6, [p1], #64 ;	vshuffle	x14, x5, x7, r6",
        "	vldb	x7, [p1], #64 ;	vshuffle	x15, x5, x7, r7 ;	vmov	ms, x11",
        # 7x ZOL: octets 1..7 to MS 0, preloading octets 2..8 into x0..x7!
        "	.p2align	5",
        ".Ltvf_loop:",
        _zol_full({"a": "padda	[p1], m0", "m": "vshuffle	x8, x0, x1, r2"}),
        "	vshuffle	x9, x0, x1, r3 ;	vmov	ms, x12",
        "	vshuffle	x10, x2, x3, r2",
        "	vshuffle	x11, x2, x3, r3 ;	vmov	ms, x13",
        "	vshuffle	x12, x4, x5, r2",
        "	vshuffle	x13, x4, x5, r3 ;	vmov	ms, x14",
        "	vshuffle	x14, x6, x7, r2",
        "	vshuffle	x15, x6, x7, r3 ;	vmov	ms, x15",
        "	vshuffle	x0, x8, x10, r4",
        "	vshuffle	x1, x8, x10, r5",
        "	vshuffle	x2, x12, x14, r4",
        "	vshuffle	x3, x12, x14, r5",
        "	vshuffle	x4, x9, x11, r4",
        "	vshuffle	x5, x9, x11, r5",
        "	vshuffle	x6, x13, x15, r4",
        "	vshuffle	x7, x13, x15, r5",
        "	vldb	x0, [p1], #64 ;	vshuffle	x8, x0, x2, r6",
        "	vldb	x1, [p1], #64 ;	vshuffle	x9, x0, x2, r7 ;	vmov	ms, x8",
        "	vldb	x2, [p1], #64 ;	vshuffle	x10, x1, x3, r6",
        "	vldb	x3, [p1], #64 ;	vshuffle	x11, x1, x3, r7 ;	vmov	ms, x9",
        "	vldb	x4, [p1], #64 ;	vshuffle	x12, x4, x6, r6",
        "	vldb	x5, [p1], #64 ;	vshuffle	x13, x4, x6, r7 ;	vmov	ms, x10",
        "	vldb	x6, [p1], #64 ;	vshuffle	x14, x5, x7, r6",
        "	.p2align	5",
        ".Ltvf_lend:",
        _zol_full({"b": "vldb	x7, [p1], #64", "m": "vshuffle	x15, x5, x7, r7", "s": "vmov	ms, x11"}),
        # Epilog: octet 8 is ALREADY in x0..x7! Transpose it while streaming o4..o7 of octet 7, then store 8 vecs + ones to [p0]!
        "	vshuffle	x8, x0, x1, r2",
        "	vshuffle	x9, x0, x1, r3 ;	vmov	ms, x12",
        "	vshuffle	x10, x2, x3, r2",
        "	vshuffle	x11, x2, x3, r3 ;	vmov	ms, x13",
        "	vshuffle	x12, x4, x5, r2",
        "	vshuffle	x13, x4, x5, r3 ;	vmov	ms, x14",
        "	vshuffle	x14, x6, x7, r2",
        "	vshuffle	x15, x6, x7, r3 ;	vmov	ms, x15",
        "	movxm	r1, #0x3f80",
        "	vshuffle	x0, x8, x10, r4",
        "	vshuffle	x1, x8, x10, r5",
        "	vshuffle	x2, x12, x14, r4",
        "	vshuffle	x3, x12, x14, r5",
        "	vshuffle	x4, x9, x11, r4",
        "	vshuffle	x5, x9, x11, r5",
        "	vshuffle	x6, x13, x15, r4",
        "	vshuffle	x7, x13, x15, r5",
        "	vbcst.16	x15, r1",
        "	vshuffle	x8, x0, x2, r6",
        "	vshuffle	x9, x0, x2, r7 ;	vst	x8, [p0], #64",
        "	vshuffle	x10, x1, x3, r6 ;	vst	x9, [p0], #64",
        "	vshuffle	x11, x1, x3, r7 ;	vst	x10, [p0], #64",
        "	vshuffle	x12, x4, x6, r6 ;	vst	x11, [p0], #64",
        "	vshuffle	x13, x4, x6, r7 ;	vst	x12, [p0], #64",
        "	vshuffle	x14, x5, x7, r6 ;	vst	x13, [p0], #64",
        "	vshuffle	x0, x5, x7, r7 ;	vst	x14, [p0], #64",
        "	vst	x0, [p0], #64 ;	mov	m0, r27",
        "	vst	x15, [p0], #64 ;	ret	lr",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
    ]
    return _emit_raw("attn_transpose_v_half_full", L)


def build_put_vt1():
    """attn_put_vt1(const void *t1_blk p0, int nhalves r0):
    For each half (nhalves = 2*nb): streams 9 stored VT1 vecs + 23 zero vecs to MS 0 at 2 cyc/vec (128 cyc/blk!)."""
    L = [
        "	mova	r1, #0",
        "	vbcst.16	x15, r1",
        "	movxm	ls, #.Lvt1_zloop",
        "	movxm	le, #.Lvt1_zlend",
        ".Lvt1_half:",
        "	vldb	x0, [p0], #64",
        "	nop",
        "	vldb	x1, [p0], #64",
        "	nop",
        "	vldb	x2, [p0], #64",
        "	nop",
        "	vldb	x3, [p0], #64 ;	vmov	ms, x0",
        "	nop",
        "	vldb	x4, [p0], #64 ;	vmov	ms, x1",
        "	nop",
        "	vldb	x5, [p0], #64 ;	vmov	ms, x2",
        "	nop",
        "	vldb	x6, [p0], #64 ;	vmov	ms, x3",
        "	nop",
        "	vldb	x7, [p0], #64 ;	vmov	ms, x4",
        "	nop",
        "	vldb	x8, [p0], #64 ;	vmov	ms, x5",
        "	mova	r2, #23",
        "	vmov	ms, x6",
        "	add.nc	lc, r2, #0",
        "	vmov	ms, x7",
        "	add	r0, r0, #-1",
        "	vmov	ms, x8",
        "	nop",
        "	.p2align	5",
        ".Lvt1_zloop:",
        _zol_full({"s": "vmov	ms, x15"}),
        "	.p2align	5",
        ".Lvt1_zlend:",
        _zol_full({}),
        "	jnz	r0, #.Lvt1_half",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	ret	lr",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
    ]
    return _emit_raw("attn_put_vt1", L)

def build_zero_y():
    """attn_zero_y(void *y p0): zero the 128 v32f of Tile 0 (stride 128 B) + 64 v32f of Tile 1 (stride 256 B).
    192 cycles total (2.7x faster than 512-cycle v32bf fill_v32!)."""
    L = [
        "	mova	r0, #0",
        "	vbcst.32	y0, r0",
        "	mova	r1, #128",
        "	movxm	ls, #.Lzy0_loop",
        "	movxm	le, #.Lzy0_loop",
        "	add.nc	lc, r1, #0",
        "	nop",
        "	nop",
        "	.p2align	5",
        ".Lzy0_loop:",
        _zol_full({"s": "vst	y0, [p0], #128"}),
        "	mova	r1, #64",
        "	movxm	ls, #.Lzy1_loop",
        "	movxm	le, #.Lzy1_loop",
        "	add.nc	lc, r1, #0",
        "	nop",
        "	nop",
        "	.p2align	5",
        ".Lzy1_loop:",
        _zol_full({"s": "vst	y0, [p0], #256"}),
        "	ret	lr",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
    ]
    return _emit_raw("attn_zero_y", L)


def build_pack_q():
    """attn_pack_q(bf16 *q_packed p0, const bf16 *q_raw p1, const bf16 *k0 p2, int pairs r0, uint32_t tail_mask r1, uint32_t bias0 r2):
    2-row interleaved software-pipelined ZOL at II=8 cycles/row (16 cycles/pair -> 512 cyc for 64 rows vs 2112 cyc in Peano!).
    Processes `pairs` (= (valid_q + 1) / 2 >= 1) row pairs (2 * pairs rows)."""
    # Emit the exact verified sequence (p0..p23, ZOL t=8..15 + t=0..7 for pairs-2 iters, epi0 for pairs=1, epi1 for pairs>=2):
    L = [
        "	mov	r27, r8 ;	mova	r6, #16 ;	vldb	x2, [p2], #64",
        "	mov	r28, m0 ;	mova	r8, #794 ;	vldb	x4, [p2], #64",
        "	mov	r16, r1 ;	mova	r19, #0 ;	vldb	x6, [p2, #0]",
        "	mov	r4, r2",
        "	mov	p3, p0",
        "	vbcst.16	x0, r19",
        "	mov	p4, p0",
        "	movxm	m0, #4096",
        "	padda	[p3], m0 ;	movxm	r5, #0x3f80",
        "	padda	[p4], m0 ;	movxm	r7, #-0x8000",
        "	padda	[p4], m0 ;	movxm	ls, #.Lpq2_loop",
        "	mov	p5, p4",
        "	mova	m0, #20 ;	movxm	le, #.Lpq2_lend",
        "	padda	[p5], m0",
        "	mova	m0, #64",
        "	vsel.16	x6, x0, x6, r16",
        # Prolog pair 0 (p0..p15):
        "	vldb	x8, [p1], #64",                                                        # p0
        "	vldb	x10, [p1], #64",                                                       # p1
        "	vldb	x12, [p1], #64",                                                       # p2
        "	add	r0, r0, #-1",                                                           # p3: r0 = pairs - 1
        "	nop",                                                                        # p4
        "	vmul.f	y7, x8, x2, r8 ;	vst	x8, [p0], #64",                               # p5
        "	nop",                                                                        # p6
        "	vsel.16	x1, x0, x12, r16",                                                  # p7
        "	vldb	x9, [p1], #64 ;	vmac.f	y7, y7, x10, x4, r8 ;	vst	x1, [p4], #64",   # p8
        "	vldb	x11, [p1], #64 ;	vst	x10, [p3], #64",                                # p9
        "	vldb	x13, [p1], #64 ;	jz	r0, #.Lpq2_epi0",                                # p10 (delay p11..p15)
        "	nopa ;	nopb ;	vmac.f	y7, y7, x1, x6, r8",                                                 # p11
        "	add	r0, r0, #-1",                                                           # p12: r0 = pairs - 2
        "	vmul.f	y6, x9, x2, r8 ;	vst	x9, [p0], #64",                               # p13
        "	nop",                                                                        # p14
        "	vsel.16	x15, x0, x13, r16",                                                 # p15
        # Prolog pair 1 even half (p16..p23, finishes pair 0 odd vmac + starts pair 0 even vaddr..vconv):
        "	vldb	x8, [p1], #64 ;	vmac.f	y6, y6, x11, x4, r8 ;	vst	x15, [p4], #64",  # p16 (t=0)
        "	vldb	x10, [p1], #64 ;	vaddr.f	r3, y7 ;	vst	x11, [p3], #64",             # p17 (t=1)
        "	vldb	x12, [p1], #64 ;	jz	r0, #.Lpq2_epi1",                                # p18 (t=2, delay p19..p23)
        "	vmac.f	y6, y6, x15, x6, r8",                                                # p19 (t=3)
        "	add.nc	lc, r0, #0",                                                         # p20 (t=4)
        "	vmul.f	y7, x8, x2, r8 ;	vst	x8, [p0], #64 ;	vinsert.32	x3, x0, #0, r3", # p21 (t=5)
        "	vconv.bf16.fp32	wl5, x3",                                                   # p22 (t=6)
        "	vsel.16	x1, x0, x12, r16",                                                  # p23 (t=7)
        # ===== Main 16-cycle ZOL (pairs - 2 iterations: t=8..15, then t=0..7) =====
        "	.p2align	5",
        ".Lpq2_loop:",
        _zol_full({"b": "vldb	x9, [p1], #64", "v": "vmac.f	y7, y7, x10, x4, r8", "s": "vst	x1, [p4], #64"}), # t=8
        "	vldb	x11, [p1], #64 ;	vaddr.f	r19, y6 ;	vst	x10, [p3], #64",            # t=9
        "	vldb	x13, [p1], #64 ;	vextract.16	r18, x5, #0, vaddsign1",                # t=10
        "	vmac.f	y7, y7, x1, x6, r8",                                                 # t=11
        "	xor	r18, r18, r7 ;	st.s16	r5, [p5, #-4]",                                 # t=12
        "	vmul.f	y6, x9, x2, r8 ;	vst	x9, [p0], #64 ;	vinsert.32	x7, x0, #0, r19 ;	lshl	r18, r18, r6", # t=13
        "	vconv.bf16.fp32	wl14, x7 ;	or	r18, r18, r4",                              # t=14
        "	vsel.16	x15, x0, x13, r16 ;	st	r18, [p5], m0",                            # t=15
        "	vldb	x8, [p1], #64 ;	vmac.f	y6, y6, x11, x4, r8 ;	vst	x15, [p4], #64",  # t=0
        "	vldb	x10, [p1], #64 ;	vaddr.f	r3, y7 ;	vst	x11, [p3], #64",             # t=1
        "	vldb	x12, [p1], #64 ;	vextract.16	r20, x14, #0, vaddsign1",               # t=2
        "	vmac.f	y6, y6, x15, x6, r8",                                                # t=3
        "	xor	r20, r20, r7 ;	st.s16	r5, [p5, #-4]",                                 # t=4
        "	vmul.f	y7, x8, x2, r8 ;	vst	x8, [p0], #64 ;	vinsert.32	x3, x0, #0, r3 ;	lshl	r20, r20, r6", # t=5
        "	vconv.bf16.fp32	wl5, x3 ;	or	r20, r20, r4",                               # t=6
        "	.p2align	5",
        ".Lpq2_lend:",
        _zol_full({"m": "vsel.16	x1, x0, x12, r16", "s": "st	r20, [p5], m0"}),         # t=7
        # ===== Epilog 1 (pairs >= 2): finish last pair odd + store prev even/odd + last even/odd =====
        ".Lpq2_epi1:",
        "	vldb	x9, [p1], #64 ;	vmac.f	y7, y7, x10, x4, r8 ;	vst	x1, [p4], #64",   # e8
        "	vldb	x11, [p1], #64 ;	vaddr.f	r19, y6 ;	vst	x10, [p3], #64",            # e9
        "	vldb	x13, [p1], #64 ;	vextract.16	r18, x5, #0, vaddsign1",                # e10
        "	vmac.f	y7, y7, x1, x6, r8",                                                 # e11
        "	xor	r18, r18, r7 ;	st.s16	r5, [p5, #-4]",                                 # e12
        "	vmul.f	y6, x9, x2, r8 ;	vst	x9, [p0], #64 ;	vinsert.32	x7, x0, #0, r19 ;	lshl	r18, r18, r6", # e13
        "	vconv.bf16.fp32	wl14, x7 ;	or	r18, r18, r4",                              # e14
        "	vsel.16	x15, x0, x13, r16 ;	st	r18, [p5], m0",                            # e15
        "	vmac.f	y6, y6, x11, x4, r8 ;	vst	x15, [p4], #64",                         # e16
        "	vaddr.f	r3, y7 ;	vst	x11, [p3], #64",                                     # e17
        "	vextract.16	r20, x14, #0, vaddsign1",                                       # e18
        "	vmac.f	y6, y6, x15, x6, r8",                                                # e19
        "	xor	r20, r20, r7 ;	st.s16	r5, [p5, #-4]",                                 # e20
        "	vinsert.32	x3, x0, #0, r3 ;	lshl	r20, r20, r6",                           # e21
        "	vconv.bf16.fp32	wl5, x3 ;	or	r20, r20, r4",                               # e22
        "	st	r20, [p5], m0",                                                          # e23
        "	nop",                                                                        # e24
        ".Lpq2_tail:",
        "	vaddr.f	r19, y6",                                                           # e25 (+6 after e19)
        "	vextract.16	r18, x5, #0, vaddsign1",                                        # e26 (+4 after e22)
        "	nop",                                                                        # e27
        "	xor	r18, r18, r7 ;	st.s16	r5, [p5, #-4]",                                 # e28
        "	vinsert.32	x7, x0, #0, r19 ;	lshl	r18, r18, r6",                          # e29 (+4 after e25)
        "	vconv.bf16.fp32	wl14, x7 ;	or	r18, r18, r4",                              # e30
        "	st	r18, [p5], m0",                                                          # e31
        "	nop",                                                                        # e32
        "	nop",                                                                        # e33
        "	vextract.16	r20, x14, #0, vaddsign1",                                       # e34 (+4 after e30)
        "	nop",                                                                        # e35
        "	xor	r20, r20, r7 ;	st.s16	r5, [p5, #-4]",                                 # e36
        "	lshl	r20, r20, r6",                                                         # e37
        "	or	r20, r20, r4",                                                           # e38
        "	st	r20, [p5], m0",                                                          # e39
        "	mov	r8, r27",
        "	mov	m0, r28",
        "	ret	lr",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        "	nop",
        # ===== Epilog 0 (pairs == 1): jumped from p10 after p11..p15 =====
        ".Lpq2_epi0:",
        "	vmac.f	y6, y6, x11, x4, r8 ;	vst	x15, [p4], #64",                         # q0
        "	vaddr.f	r3, y7 ;	vst	x11, [p3], #64",                                     # q1 (+6 after p11)
        "	nop",                                                                        # q2
        "	vmac.f	y6, y6, x15, x6, r8 ;	j	#.Lpq2_tail",                              # q3 (5 delay slots q4..q8 -> lands at .Lpq2_tail = +6!)
        "	nop",                                                                        # q4
        "	vinsert.32	x3, x0, #0, r3",                                                 # q5 (+4 after q1)
        "	vconv.bf16.fp32	wl5, x3",                                                   # q6
        "	nop",                                                                        # q7
        "	nop",                                                                        # q8 (lands at .Lpq2_tail: q9=e25!)
    ]
    return _emit_raw("attn_pack_q", L)


def build_gather_l():
    """void attn_gather_l(const float *yl, float *l) — 64 rows stride 256B -> contiguous 64 floats at II=1!
    p0=yl, p1=l. lda writes +5 cycles; 5-reg ring r0..r4 so st writes r(t%5) loaded at t-5."""
    # Emit 64 iterations cleanly: t=0..68.
    # For t in [0..63]: lda r(t%5), [p0], #256
    # For t in [5..68]: st  r((t-5)%5), [p1], #4
    # Loop body of 5 cycles (t=5..59 = 11 iters = 55 rows), prolog t=0..4 (5 loads), epilog t=60..68 (4 loads + 9 stores).
    L = [
        "       mova    m0, #256",
        "       mova    r5, #11",
        "       movxm   ls, #.Lgl_loop",
        "       movxm   le, #.Lgl_end",
        "       mov     lc, r5",
        "       lda     r0, [p0], m0",              # t=0
        "       lda     r1, [p0], m0",              # t=1
        "       lda     r2, [p0], m0",              # t=2
        "       lda     r3, [p0], m0",              # t=3
        "       lda     r4, [p0], m0",              # t=4
        "       .p2align 5",
        ".Lgl_loop:",
        "       lda     r0, [p0], m0 ;  st      r0, [p1], #4",
        "       lda     r1, [p0], m0 ;  st      r1, [p1], #4",
        "       lda     r2, [p0], m0 ;  st      r2, [p1], #4",
        "       lda     r3, [p0], m0 ;  st      r3, [p1], #4",
        ".Lgl_end:",
        _zol_full({"a": "lda     r4, [p0], m0", "s": "st      r4, [p1], #4"}),
        # After 11*5=55 loop cycles: 60 loads done (0..59), 55 stores done (0..54).
        # Remaining 4 loads (60..63 -> r0..r3) and 9 stores (55..63 -> r0..r4, r0..r3).
        "       lda     r0, [p0], m0 ;  st      r0, [p1], #4",  # ld 60, st 55
        "       lda     r1, [p0], m0 ;  st      r1, [p1], #4",  # ld 61, st 56
        "       lda     r2, [p0], m0 ;  st      r2, [p1], #4",  # ld 62, st 57
        "       lda     r3, [p0], m0 ;  st      r3, [p1], #4",  # ld 63, st 58
        "       st      r4, [p1], #4 ;  ret     lr",            # st 59 (5 delay slots follow!)
        "       st      r0, [p1], #4",                          # d1: st 60
        "       st      r1, [p1], #4",                          # d2: st 61
        "       st      r2, [p1], #4",                          # d3: st 62
        "       st      r3, [p1], #4",                          # d4: st 63
        "       nop",                                           # d5
    ]
    return _emit_raw("attn_gather_l", L)


def build_finalize_scale():
    """void attn_finalize_scale(const float *y0, const float *y1, const float *inv, bf16 *o)
    64 rows, 96 bf16/row * inv[r] -> bf16 at exact II=3 (6 cyc / 2 rows) using ONLY y0..y5 + r0,r1!
    Row i (starts at t=3i, r=r0 if i even else r1):
      t+0:  vldb y0,[p0],#128   (wr +5)
      t+1:  vldb y1,[p0],#128 ; lda r,[p2],#4   (wr +5)
      t+2:  vlda y2,[p1],#256   (wr +5)
      t+5:  vmul.f y3,y0,r,r8   (rd y0,r at +1=t+6; wr y3 at +6=t+11)
      t+6:  vmul.f y4,y1,r,r8   (rd y1,r at +1=t+7; wr y4 at +6=t+12)
      t+7:  vmul.f y5,y2,r,r8   (rd y2,r at +1=t+8; wr y5 at +6=t+13)
      t+11: vst.conv.bf16.fp32 y3,[p3],#64  (rd +0=t+11)
      t+12: vst.conv.bf16.fp32 y4,[p3],#64  (rd +0=t+12)
      t+13: vst.conv.bf16.fp32 y5,[p3],#64  (rd +0=t+13)"""
    # Build exact cycle table for 64 rows (t = 0 .. 3*63+13 = 202), verify loop periodicity!
    N = 64
    T_END = 3 * (N - 1) + 14  # 203 cycles (0..202)
    cyc = [{} for _ in range(T_END)]
    for i in range(N):
        t = 3 * i
        r = "r0" if (i & 1) == 0 else "r1"
        cyc[t + 0]["b"] = "vldb    y0, [p0], #128"
        cyc[t + 1]["b"] = "vldb    y1, [p0], #128"
        cyc[t + 1]["a"] = f"lda     {r}, [p2], #4"
        cyc[t + 2]["a"] = "vlda    y2, [p1], #256"
        cyc[t + 5]["v"] = f"vmul.f  y3, y0, {r}, r8"
        cyc[t + 6]["v"] = f"vmul.f  y4, y1, {r}, r8"
        cyc[t + 7]["v"] = f"vmul.f  y5, y2, {r}, r8"
        cyc[t + 11]["s"] = "vst.conv.bf16.fp32      y3, [p3], #64"
        cyc[t + 12]["s"] = "vst.conv.bf16.fp32      y4, [p3], #64"
        cyc[t + 13]["s"] = "vst.conv.bf16.fp32      y5, [p3], #64"
    # Verify steady-state periodicity: t=12..191 = 30 identical 6-cycle iterations!
    for k in range(30):
        for c in range(6):
            assert cyc[12 + 6 * k + c] == cyc[12 + c], f"period mismatch at k={k} c={c}"
    fmt = lambda b: ("       " + " ;        ".join(b[k] for k in ("a", "b", "s", "v") if k in b)) if b else "       nop"
    L = [
        "       mov     r27, r8 ;       mova    r2, #30",
        "       mova    r8, #794 ;      movxm   ls, #.Lfs_loop",
        "       movxm   le, #.Lfs_end",
        "       mov     lc, r2",
    ]
    for t in range(12):
        L.append(fmt(cyc[t]))
    L.append("       .p2align 5")
    L.append(".Lfs_loop:")
    for c in range(5):
        L.append(fmt(cyc[12 + c]))
    L.append(".Lfs_end:")
    L.append(_zol_full(cyc[17]))
    # Epilog: t=192..202 (11 cycles; put ret lr at t=197 with 5 delay slots t=198..202!)
    for t in range(192, 197):
        L.append(fmt(cyc[t]))
    L.append(fmt(cyc[197]) + " ;        ret     lr")
    for t in range(198, 202):
        L.append(fmt(cyc[t]))
    L.append(fmt(cyc[202]) + " ;        mov     r8, r27")
    return _emit_raw("attn_finalize_scale", L)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=5, help="explicit MMAC steps of attn_mm (runtime steps >= gen - 1)")
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_asm.s"))
    a = ap.parse_args()
    hdr = hdr_text()
    txt = (build(lambda: mm_kernel(a.gen), a.gen) + build(lambda: mm_half_kernel(a.gen), a.gen)
           + build(lambda: exp_kernel(False), None) + build(s_kernel, None) + build(merge_kernel, None) + hdr)
    with open(a.o, "w") as f:
        f.write("// Generated by gen_attn_asm.py. Do not edit.\n\t.text\n" + txt)
    print(f"-> {a.o}")
    fast_o = os.path.join(os.path.dirname(a.o), "attn_asm_fast.s")
    fast_txt = (".ifndef ATTN_PACK_ONLY\n" + build_qk_expn_pass() + build_pv_2tile() + ".endif\n"
                + ".ifdef ATTN_FUSED_COMMON\n" + build_drain_kv() + build_pack_q() + build_gather_l() + build_finalize_scale() + ".endif\n"
                + ".ifdef ATTN_K_PACK_HELPERS\n" + build_put_buf() + build_put_rep() + build_put_stride3() + ".endif\n"
                + ".ifdef ATTN_V_PACK_HELPERS\n" + build_put_vt1() + build_transpose_v_oct_ms() + build_transpose_v_oct_ms_full() + build_transpose_v_oct_st() + ".endif\n"
                + ".ifndef NO_ATTN_HDR\n" + hdr + ".endif\n\t.text\n")
    with open(fast_o, "w") as f:
        f.write("// Generated by gen_attn_asm.py. Do not edit.\n\t.text\n" + fast_txt)
    print(f"-> {fast_o}")


if __name__ == "__main__":
    main()
