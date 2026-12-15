#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_mm_xr_f32_asm.py - hand-scheduled AIE4 asm of the one-tile stream-fed bf16 MMAC leaf of the GELU programs of mm_xr.

    python3 gen_mm_xr_f32_asm.py [-o mm_xr_tile_f32.s]    (the defaults are the numbers of the checked-in mm_xr_tile_f32.s)

A copy of mm_stream/kernel/asm/gen_mm_asm.py (through mm_stream/exp/vision_port, 2026-11-10) with the fp32 tail. C ABI:

    extern "C" void mm_xr_tile_f32(float *sums /*p0*/, int steps /*r0*/);     sums: 64 x 64 fp32, row major

One tile = `steps` MMAC steps (64 rows x 32 k x 64 n); step 0 zeroes the accumulators (the bias step of the streams is
step 0: the leaf does not know it). The leaf stages the W matrix of step 0 itself, then a step is 64 MMACs in 64 cycles.
The 64 fp32 accumulators stay in registers; the last step stages nothing (the leaf reads exactly steps x 4096 B from each
port). Tail: 2 x vst (cmalR, cmahR) a row after the last MMAC: 128 cycles (one store slot a cycle: the fp32 stores do not
fit the 64-cycle window under the next tile, so the tile is one call and the GELU epilogue follows it).

Streams: x on core stream port 0 and W on port 1, both with 1024 bit reads (`vmovb yK, ss[pN]`, one every 2 cycles).
Timing (T = the cycle of `vmov zb, za` of a step; II = 64 cycles a step), bisected on HW in mm_stream/bench:
  commit  vmov zb, za            T
  mmac r  mmac.f dmaR ... zb     T + 6 + r  (cfg r9 = 1 zeroes the accumulators: step 0)
  x m     vmovb y[m % 4]         T + 1 + 2 m
  W k     vmovb y[4 + k % 4]     T - 4 + 2 k (for step + 1), vmov za[k] at T + ZC[k], the first insert >= T + 4
  stores  from T_last + 75 on, after the last MMAC (T_last + 69)
"""
import argparse
import functools
import os
import subprocess

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
TMP = os.environ.get("VM_XR_ASM_TMP", "/tmp")

XBASE, WBASE, MSTRIDE, SSTRIDE, SSTART, STAGE0, S0SHIFT, LASTW = 0, 4, 1, 2, 13, True, 0, False
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
LOOP_SLOTS = {s for s, _ in FULL}
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


class Kernel:
    def __init__(self, name):
        self.name, self.ops, self.restore, self.full_ok = name, {}, [], set()

    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"slot {slot} busy at {t}: {b} + {text}"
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
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"{TMP}/vm_f32_bundle_{os.getpid()}.o").returncode == 0


def acc_name(r):
    return f"dma{r}" if r < 32 else f"dmb{r - 32}"


def build_schedule(name, II, steps_gen, c0, zc, zlo, zhi, x_off, w_regs, stage0=True):
    """Absolute-cycle schedule of `steps_gen` explicit steps (step 0 zeroes the accumulators). Returns the kernel."""
    k = Kernel(name)
    XP = [f"y{XBASE // 2 + i}" for i in range(4)]          # pairs of x rows (1024 bit reads = 2 rows), 4 y registers
    WY = [f"y{WBASE + i}" for i in range(w_regs)]          # W rows
    assert w_regs <= 4

    def xhalf(r):                                          # the x register of row r (half of its pair register)
        return f"x{2 * (XBASE // 2 + (r // 2) % 4) + r % 2}"

    for j in range(steps_gen):
        T = II * j
        cfg = "r9" if j == 0 else "r10"
        k.op(T, "m", "vmov\tzb, za")
        for r in range(64):
            k.op(T + 6 + MSTRIDE * r, "v2", f"mmac.f\t{acc_name(r)}, {acc_name(r)}, {xhalf(r)}, zb, {cfg}")
        # the port does one access in 2 cycles whatever its width: x in 1024 bit reads (2 rows) every 2 cycles
        for m in range(32):
            k.op(T + x_off + 2 * MSTRIDE * m, "b", f"vmovb\t{XP[m % 4]}, ss[p2]")
        for kk in range(32 if (j < steps_gen - 1 or LASTW) else 0):  # the last step stages nothing: the stream ends with the panel
            y = WY[kk % len(WY)]
            tb = T + c0 + 2 * kk
            k.op(tb, "b", f"vmovb\t{y}, ss[p3]")
            assert zlo <= zc[kk] <= II - zhi, (kk, zc[kk], "outside the za window")
            assert tb + 5 <= T + zc[kk] <= tb + 2 * len(WY), (kk, "y ring: read before it landed or after it was overwritten")
            k.op(T + zc[kk], "m", f"vmov\tza[i0++], {y}")
        if j < steps_gen - 1 or LASTW:
            k.op(T + 1, "s", "movs\ti0, #0")  # the index of the inserts of this step (before the first insert at zc[0])
    if stage0:
        # the matrix of step 0: 32 rows at the cadence of the port, the last insert one cycle before the commit
        k.op(-67 - S0SHIFT, "s", "movs\ti0, #0")
        for kk in range(32):
            y = WY[kk % len(WY)]
            k.op(-68 - S0SHIFT + 2 * kk, "b", f"vmovb\t{y}, ss[p3]")
            k.op(-63 - S0SHIFT + 2 * kk, "m", f"vmov\tza[i0++], {y}")
    return k


def gen(name, store, II, c0, zlo, zhi, steps_gen, x_off, w_regs):
    # insert cycles of the 32 rows: as early as the row has landed and the m slot is free, never before zlo
    zc, used = [], set()
    for kk in range(32):
        t = max(c0 + 2 * kk + 5, zlo)
        while t in used or t == 0:
            t += 1
        used.add(t)
        zc.append(t)
    k = build_schedule(name, II, steps_gen, c0, zc, zlo, zhi, x_off, w_regs, STAGE0)
    Tl = II * (steps_gen - 1)
    if store == "bf16":
        # y stores: row r lands at T + 6 + r + 6; store at +12 + r, post-incrementing p0
        for r in range(64):
            k.op(Tl + SSTART + SSTRIDE * r, "s", f"vst.conv.bf16.fp32\t{acc_name(r)}, [p0], #128")
    else:
        # fp32 sums: row r is two 1024 bit stores, cmal (columns 0..31) and cmah (32..63), 256 B a row
        for r in range(64):
            lo, hi = (f"cmal{r}", f"cmah{r}") if r < 32 else (f"cmbl{r - 32}", f"cmbh{r - 32}")
            k.op(Tl + SSTART + 2 * r, "s", f"vst\t{lo}, [p0], #128")
            k.op(Tl + SSTART + 2 * r + 1, "s", f"vst\t{hi}, [p0], #128")
    # setup, one op a bundle before the first W read (cycle c0): ports, control, config words (r9 = zero the
    # accumulators, r10 = accumulate); the callee-saved r9, r10 are kept in r26, r27
    t = -78 - S0SHIFT if STAGE0 else -20
    for text in ("mov\tr26, r9", "mov\tr27, r10", "mova\tp2, #0", "mova\tp3, #1", "mova\tr9, #1", "mova\tr10, #0",
                 "movx\tcrintmmode, #2"):
        k.op(t, "setup", text)
        t += 1
    assert t < (-68 - S0SHIFT if STAGE0 else c0)
    k.restore = ["mov\tr9, r26", "mov\tr10, r27"]
    return k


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


def emit(k, II, steps_gen, fill):
    ts = sorted(k.ops)
    s, n = find_loop(k, 0, ts[-1] + 1, II)
    nm = k.name
    # ZOL: ls / le >= 3 bundles before the loop. lc = r0 (steps) - steps_gen + n
    k.op(s - 1, "setup4", f"add.nc\tlc, r0, #{n - steps_gen}")
    k.op(-71 - S0SHIFT if STAGE0 else -13, "setup2", f"movxm\tls, #{nm}_loop")
    k.op(-70 - S0SHIFT if STAGE0 else -12, "setup3", f"movxm\tle, #{nm}_lend")
    ts = sorted(k.ops)
    tmin = ts[0]
    out = [f"\t.section\t.text.{nm},\"ax\",@progbits", f"\t.globl\t{nm}", "\t.p2align\t5", f"\t.type\t{nm},@function", f"{nm}:"]
    out += ["\t" + f for f in FILL[fill]]
    for t in range(tmin, s):
        out.append("\t" + k.bundle(t))
    out.append(f"{nm}_loop:")
    for t in range(s, s + II):
        if t == s + II - 1:
            out.append(f"{nm}_lend:")
        out.append("\t" + k.bundle(t, True))
    e0 = s + n * II
    tend = ts[-1]
    tret = max(tend - 5, e0)

    def fits(t, text):
        return legal(" ;\t".join(list(k.ops.get(t, {}).values()) + [text]))

    while True:
        if fits(tret, "ret\tlr"):
            free = [t for t in range(tret + 1, tret + 6) if fits(t, k.restore[0])]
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


def make_function(a, name, store):
    fill, full_ok = 0, set()
    for _ in range(6):
        k = gen(name, store, a.ii, a.c0, a.zlo, a.zhi, a.gen, a.xoff, a.wregs)
        k.full_ok = full_ok
        for t, b in k.ops.items():
            if len(b) > 1 and t not in full_ok and not legal(" ;\t".join(b.values())):
                full_ok.add(t)
        lines, s, n = emit(k, a.ii, a.gen, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        r = assemble(txt, f"{TMP}/vm_f32_probe_{os.getpid()}.o")
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", f"{TMP}/vm_f32_probe_{os.getpid()}.o"], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off = syms[f"{name}_loop"] - syms[name]
        lend = syms[f"{name}_lend"] - syms[name]
        if off % 32 == 0 and lend % 32 == 0:
            return lines, s, n
        fill = (fill + 32 - off % 32) % 32
    raise SystemExit("loop alignment failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ii", type=int, default=64)
    ap.add_argument("--c0", type=int, default=-4)
    ap.add_argument("--zlo", type=int, default=4)
    ap.add_argument("--zhi", type=int, default=0)
    ap.add_argument("--xoff", type=int, default=1)
    ap.add_argument("--wregs", type=int, default=4)
    ap.add_argument("--gen", type=int, default=5)
    ap.add_argument("--mstride", type=int, default=1)
    ap.add_argument("--sstride", type=int, default=1)
    ap.add_argument("--sstart", type=int, default=75)
    ap.add_argument("--nostage0", action="store_true")
    ap.add_argument("--s0shift", type=int, default=0)
    ap.add_argument("--lastw", action="store_true")
    ap.add_argument("--xbase", type=int, default=0)
    ap.add_argument("--wbase", type=int, default=4)
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mm_xr_tile_f32.s"))
    a = ap.parse_args()
    global XBASE, WBASE, MSTRIDE, SSTRIDE, SSTART, STAGE0, S0SHIFT, LASTW
    XBASE, WBASE, MSTRIDE, SSTRIDE, SSTART = a.xbase, a.wbase, a.mstride, a.sstride, a.sstart
    STAGE0 = not a.nostage0
    S0SHIFT = a.s0shift
    LASTW = a.lastw
    text = "// Generated by gen_mm_xr_f32_asm.py. Do not edit.\n\t.text\n"
    for name, store in (("mm_xr_tile_f32", "f32"),):
        lines, s, n = make_function(a, name, store)
        text += "\n".join(lines) + "\n"
        print(f"{name}: II={a.ii}, loop at cycle {s}, {n} trips generated -> {a.o}")
    with open(a.o, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
