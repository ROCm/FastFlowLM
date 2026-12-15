#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_mm_asm.py - hand-scheduled AIE4 asm for the stream-fed bf16 MMAC panel loop of mm_stream.

    python3 gen_mm_asm.py [-o mm_steps.s]        (the defaults are the numbers of the checked-in mm_steps.s)

Function (C ABI):  extern "C" void mm_steps(bfloat16 *y /*p0*/, int steps /*r0*/);
One panel = `steps` MMAC steps (64 rows x 32 k x 64 n). The leaf stages the W matrix of step 0 itself, then a
step is 64 MMACs (one a row of x against the staged 32 x 64 W matrix) in 64 cycles: 100 % of the MMAC slot.
The 64 fp32 accumulators dma0..31 / dmb0..31 stay in registers; the last step stages nothing (the stream of the
panel ends there: nothing is read past the panel, so a launch can end after any panel) and 64 x
vst.conv.bf16.fp32 after the last MMAC write y (64 rows of 64 bf16).

Streams: x on core stream port 0 and W on port 1, both with 1024 bit reads (`vmovb yK, ss[pN]`, one every 2
cycles = the 64 B a cycle of a port; a 512 bit `vmovx` every cycle does not work: the data is wrong from the
6th read on). The x reads are on the odd cycles of the B slot, the W reads on the even ones.
x: 2 rows a read (y0..y3 ring, x regs x0..x7 for the MMACs); W: 1 staging row a read (y4..y7 ring), then
`vmov za[i0++], yK`.

Timing (T = the cycle of `vmov zb, za` of a step; II = 64 cycles a step), all bisected on HW (bench/):
  commit  vmov zb, za            T          (zb lands at T + 7)
  mmac r  mmac.f dmaR ... zb     T + 6 + r  (the MMAC every cycle; cfg r9 = 1 zeroes the accumulators: step 0)
  x m     vmovb y[m % 4]         T + 1 + 2 m
  W k     vmovb y[4 + k % 4]     T + C0 + 2 k    (C0 = -4: for step + 1)
          vmov za[k]             T + ZC[k]       (the first insert >= T + 4: T + 3 corrupts the matrix that the
                                 commit is reading; the last one up to T + II - 1)
  stores  vst.conv ... [p0], #128  from T_last + 75 on, after the last MMAC (T_last + 69): a store while MMACs
          run corrupts the rows (HW, bench/: rows 5.. of each bank wrong; stride 1 after the last MMAC is exact)
  movs i0, #0 must be >= 3 bundles before the first insert (scalar writes land late).
Nothing relies on a write that has not landed (a stall of the core on a stream cannot break the schedule).
"""
import argparse
import functools
import os
import subprocess

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))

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
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"/tmp/mm_asm_bundle_{os.getpid()}.o").returncode == 0


def build_schedule(II, steps_gen, c0, zc, zlo, zhi, x_off, w_regs, stage0=True):
    """Absolute-cycle schedule of `steps_gen` explicit steps. Returns (kernel, t_lc)."""
    k = Kernel("mm_steps")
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
            acc = f"dma{r}" if r < 32 else f"dmb{r - 32}"
            k.op(T + 6 + MSTRIDE * r, "v2", f"mmac.f\t{acc}, {acc}, {xhalf(r)}, zb, {cfg}")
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


def gen(II, c0, zlo, zhi, steps_gen, x_off, w_regs):
    # insert cycles of the 32 rows: as early as the row has landed and the m slot is free, never before zlo
    zc, used = [], set()
    for kk in range(32):
        t = max(c0 + 2 * kk + 5, zlo)
        while t in used or t == 0:
            t += 1
        used.add(t)
        zc.append(t)
    k = build_schedule(II, steps_gen, c0, zc, zlo, zhi, x_off, w_regs, STAGE0)
    # y stores: row r lands at T + 6 + r + 6; store at +12 + r, post-incrementing p0
    Tl = II * (steps_gen - 1)
    for r in range(64):
        acc = f"dma{r}" if r < 32 else f"dmb{r - 32}"
        k.op(Tl + SSTART + SSTRIDE * r, "s", f"vst.conv.bf16.fp32\t{acc}, [p0], #128")
    # setup, one op a bundle before the first W read (cycle c0): ports, control, config words (r9 = zero the
    # accumulators, r10 = accumulate); the callee-saved r9, r10 are kept in r26, r27
    t = -78 - S0SHIFT if STAGE0 else -20
    for text in ("mov\tr26, r9", "mov\tr27, r10", "mova\tp2, #1", "mova\tp3, #0", "mova\tr9, #1", "mova\tr10, #0",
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
    # ZOL: ls / le >= 3 bundles before the loop, lc = r0 (steps) + (found - steps_gen) - 0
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
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "mm_steps.s"))
    a = ap.parse_args()
    global XBASE, WBASE, MSTRIDE, SSTRIDE, SSTART, STAGE0, S0SHIFT, LASTW
    XBASE, WBASE, MSTRIDE, SSTRIDE, SSTART = a.xbase, a.wbase, a.mstride, a.sstride, a.sstart
    STAGE0 = not a.nostage0
    S0SHIFT = a.s0shift
    LASTW = a.lastw
    fill, full_ok = 0, set()
    for _ in range(6):
        k = gen(a.ii, a.c0, a.zlo, a.zhi, a.gen, a.xoff, a.wregs)
        k.full_ok = full_ok
        for t, b in k.ops.items():
            if len(b) > 1 and t not in full_ok and not legal(" ;\t".join(b.values())):
                full_ok.add(t)
        lines, s, n = emit(k, a.ii, a.gen, fill)
        txt = "\t.text\n" + "\n".join(lines) + "\n"
        r = assemble(txt, f"/tmp/mm_asm_probe_{os.getpid()}.o")
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", f"/tmp/mm_asm_probe_{os.getpid()}.o"], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off = syms["mm_steps_loop"] - syms["mm_steps"]
        lend = syms["mm_steps_lend"] - syms["mm_steps"]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    else:
        raise SystemExit("loop alignment failed")
    with open(a.o, "w") as f:
        f.write("// Generated by gen_mm_asm.py. Do not edit.\n" + txt)
    print(f"mm_steps: II={a.ii}, loop at cycle {s}, {n} trips generated (runtime trips = steps - {a.gen - n}) -> {a.o}")


if __name__ == "__main__":
    main()
