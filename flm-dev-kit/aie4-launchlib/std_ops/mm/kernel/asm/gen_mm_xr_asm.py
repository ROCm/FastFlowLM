#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_mm_xr_asm.py - hand-scheduled AIE4 asm of the multi-tile stream-fed bf16 MMAC leaf of mm_xr.

    python3 gen_mm_xr_asm.py [-o mm_xr_tiles.s]     (the defaults are the numbers of the checked-in mm_xr_tiles.s)

Function (C ABI):
    extern "C" void mm_xr_tiles(bfloat16 *y_now /*p0*/, bfloat16 *y_next /*p1*/, int steps /*r0*/, int tiles /*r1*/,
                                int lock_prod /*r2*/, int lock_cons /*r3*/);
`tiles` output tiles (64 rows x 64 n) in one call, each `steps` MMAC steps (64 MMACs = 64 cycles a step: 100 % of the
MMAC slot). x comes on core stream port 0 and W on port 1 (1024 bit `vmovb`, x on the odd cycles, W on the even ones).
The 64 fp32 accumulators hold the tile for its whole K loop. The next tile starts in the next step (zero-init MMACs)
and the old tile is stored to its L1 y slot under these MMACs (accumulator r 2 cycles before its first new MMAC; HW
probe redesign/matmul_dense/probes/epilogue). The y slots are y_now, y_next, y_now, ...: before the stores of a tile the
leaf takes lock_prod (1), after them it gives lock_cons (1) (core lock ids as the core sees them). The leaf reads exactly tiles x steps x 4096 B from each port.
steps >= 5, tiles >= 1.

Code regions (tau = cycle in a tile, step j commits at 64 j, E = 64 steps, S0 = 96, D = E - 68):
    PRO    setup, the W matrix of step 0 of tile 0
    H0     tile 0, tau [0, S0), then a jump to LOOP
    TA     the end of a tile that has a next tile and the start of that tile: tau [D, E + S0): W of step 0 of the next
           tile, the y slot lock, the 64 stores under the zero-init MMACs, the release
    LOOP   ZOL, 64 bundles, steps - 3 trips: tau [S0, S0 + 64 (steps - 3))
    POST   tau [E - 96, D): tiles--, the jump back to TA when tiles are left
    FINAL  the last step of the last tile (it reads no W: the stream ends there), the stores after the last MMAC, ret

Timing rules (T = the cycle of `vmov zb, za` of a step), bisected on HW in mm_stream/bench and the epilogue probe:
    mmac r           T + 6 + r      (cfg r9 = 1 zero-init in step 0 of a tile, r10 = 0 else)
    x pair m         T + 1 + 2 m    (vmovb, 2 rows)
    W row k          T - 4 + 2 k    (for step + 1), vmov za[i0++] at T + ZC[k], first insert >= T + 4
    store of acc r   E + 4 + r (+ 1 for r >= 61) of the old tile; FINAL: T_last + 75 + r
    scalar writes (movs i0, mov p) are used >= 6 bundles later.
"""
import argparse
import os
import re
import subprocess

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
TMP = os.environ.get("MM_XR_ASM_TMP", "/tmp")
NAME = "mm_xr_tiles"
II, S0, SG = 64, 96, 5          # cycles a step, loop start in a tile, steps of a generated tile
E, D = II * SG, II * SG - 68
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
LOOP_SLOTS = {s for s, _ in FULL}
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


def assemble(text, tag):
    src = f"{TMP}/mm_xr_asm_{tag}_{os.getpid()}.s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", src[:-2] + ".o"],
                          capture_output=True, text=True), src[:-2] + ".o"


LEGAL = {}


def legal_many(bundles):
    """Fill LEGAL for the bundles: one assembler run, the lines with an error are not legal."""
    todo = sorted(set(bundles) - set(LEGAL))
    if not todo:
        return
    r, _ = assemble("\t.text\nf:\n" + "".join(f"\t{b}\n" for b in todo), "legal")
    bad = {int(m.group(1)) for m in re.finditer(r"\.s:(\d+):\d+: error", r.stderr)}
    assert r.returncode == 0 or bad, r.stderr[:2000]
    for i, b in enumerate(todo):
        LEGAL[b] = (i + 3) not in bad


def legal(bundle):
    legal_many([bundle])
    return LEGAL[bundle]


class Kernel:
    def __init__(self):
        self.ops = {}

    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text

    def text(self, t):
        return " ;\t".join(self.ops.get(t, {}).values())

    def place(self, t, text, exact=False):
        """An extra op (its own slot name) at the first cycle >= t where the bundle assembles."""
        while not legal(" ;\t".join(list(self.ops.get(t, {}).values()) + [text])):
            assert not exact, f"{text} does not fit at {t}: {self.text(t)}"
            t += 1
        self.ops.setdefault(t, {})[f"extra{len(self.ops.get(t, {}))}"] = text
        return t

    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if full:
            assert set(b) <= LOOP_SLOTS, f"bundle {t}: {b}"
            return " ;\t".join(b.get(s, n) for s, n in FULL)
        if not b:
            return "nop"
        if len(b) == 1 or legal(self.text(t)):
            return self.text(t)
        return self.bundle(t, True)


def acc(r):
    return f"dma{r}" if r < 32 else f"dmb{r - 32}"


def tile_ops(k, t0, zc, first, final):
    """The ops of one tile of SG steps that starts (commit of step 0) at t0."""
    XP, WY = [f"y{i}" for i in range(4)], [f"y{4 + i}" for i in range(4)]
    for j in range(SG):
        T = t0 + II * j
        k.op(T, "m", "vmov\tzb, za")
        for r in range(64):
            k.op(T + 6 + r, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, x{2 * ((r // 2) % 4) + r % 2}, zb, {'r9' if j == 0 else 'r10'}")
        for m in range(32):
            k.op(T + 1 + 2 * m, "b", f"vmovb\t{XP[m % 4]}, ss[p2]")
        if j == SG - 1 and final:
            continue
        for kk in range(32):  # the matrix of step j + 1 (of step 0 of the next tile in the last step)
            tb = T - 4 + 2 * kk
            k.op(tb, "b", f"vmovb\t{WY[kk % 4]}, ss[p3]")
            assert 4 <= zc[kk] <= II and tb + 5 <= T + zc[kk] <= tb + 8, (kk, zc[kk])
            k.op(T + zc[kk], "m", f"vmov\tza[i0++], {WY[kk % 4]}")
        k.op(T + 1, "s", "movs\ti0, #0")
    if first:  # the matrix of step 0: the last insert one cycle before the commit
        k.op(t0 - 67, "s", "movs\ti0, #0")
        for kk in range(32):
            k.op(t0 - 68 + 2 * kk, "b", f"vmovb\t{WY[kk % 4]}, ss[p3]")
            k.op(t0 - 63 + 2 * kk, "m", f"vmov\tza[i0++], {WY[kk % 4]}")
    else:      # the old tile: accumulator r 2 cycles (1 for r >= 61) before its first zero-init MMAC
        for r in range(64):
            k.op(t0 + 4 + r + (r >= 61), "s", f"vst.conv.bf16.fp32\t{acc(r)}, [p0], #128")


def build():
    zc, used = [], set()
    for kk in range(32):  # insert cycles: as early as the row has landed and the m slot is free, never before T + 4
        t = max(2 * kk + 1, 4)
        while t in used:
            t += 1
        used.add(t)
        zc.append(t)
    k = Kernel()
    tile_ops(k, 0, zc, True, False)
    tile_ops(k, E, zc, False, False)
    tile_ops(k, 2 * E, zc, False, False)
    legal_many([k.text(t) for t in k.ops if len(k.ops[t]) > 1])
    n = SG - 3
    loop = [k.bundle(t, True) for t in range(E + S0, E + S0 + II)]
    for i in range(n):  # the regions that one piece of code serves are the same
        assert [k.bundle(t, True) for t in range(S0 + II * i, S0 + II * (i + 1))] == loop
        assert [k.bundle(t, True) for t in range(E + S0 + II * i, E + S0 + II * (i + 1))] == loop
    assert [k.text(t) for t in range(S0 + II * n, D)] == [k.text(t) for t in range(E + S0 + II * n, E + D)]
    assert [k.text(t) for t in range(D, E + S0)] == [k.text(t) for t in range(E + D, 2 * E + S0)]
    # PRO: ports, config words, lock values, the y slots (p4 = the slot of this tile, p5 = of the next one)
    t = -86
    for text in ("mov\tp4, p0", "mov\tp5, p1", "mov\tr26, r9", "mov\tr27, r10", "mova\tp2, #0", "mova\tp3, #1", "mova\tr9, #1",
                 "mova\tr10, #0", "mova\tr4, #-1", "mova\tr5, #1", "movx\tcrintmmode, #2", f"movxm\tls, #{NAME}_loop",
                 f"movxm\tle, #{NAME}_lend"):
        k.op(t, "setup", text)
        t += 1
    assert t <= -68
    # H0: to the loop
    k.place(S0 - 6, f"j\t#{NAME}_loop", True)
    k.place(S0 - 1, f"add.nc\tlc, r0, #{-3}", True)
    # POST (the copy of tile 1): the tile count, the slot of the stores, back to TA when a tile follows
    P = E + S0 + II * n
    k.place(P, "add\tr1, r1, #-1")
    k.place(P + 2, "mov\tp0, p4")
    k.place(E + D - 6, f"jnz\tr1, #{NAME}_ta", True)
    # TA (the copy between tile 1 and tile 2): swap the slots, the lock of the slot, the release after the stores
    T2 = 2 * E
    k.place(T2 - 64, "mov\tp1, p4")
    k.place(T2 - 54, "mov\tp4, p5")
    k.place(T2 - 44, "mov\tp5, p1")
    k.place(T2 - 30, "acq\tr2, r4")
    k.place(T2 + 76, "rel\tr3, r5")
    k.place(T2 + S0 - 1, f"add.nc\tlc, r0, #{-3}", True)
    # FINAL: the last step of a tile with no next tile, the stores after the last MMAC
    kf = Kernel()
    tile_ops(kf, 0, zc, True, True)
    legal_many([kf.text(t) for t in kf.ops if len(kf.ops[t]) > 1])
    assert [kf.text(t) for t in range(S0 + II * n, D)] == [k.text(t) for t in range(S0 + II * n, D)]
    Tl = E - II
    kf.place(Tl + 40, "acq\tr2, r4")
    for r in range(64):
        kf.op(Tl + 75 + r, "s", f"vst.conv.bf16.fp32\t{acc(r)}, [p0], #128")
    tend = kf.place(Tl + 75 + 64 + 6, "rel\tr3, r5")
    tret = kf.place(tend - 4, "ret\tlr")
    kf.place(tret + 1, "mov\tr9, r26")
    assert kf.place(tret + 2, "mov\tr10, r27") <= tret + 5
    return k, kf, loop, tret + 5


def emit(k, kf, loop, tlast, fill):
    n = SG - 3
    out = [f"\t.section\t.text.{NAME},\"ax\",@progbits", f"\t.globl\t{NAME}", "\t.p2align\t5", f"\t.type\t{NAME},@function",
           f"{NAME}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\t" + k.bundle(t) for t in range(min(k.ops), S0)]                  # PRO, H0
    out.append(f"{NAME}_ta:")
    out += ["\t" + k.bundle(t) for t in range(E + D, 2 * E + S0)]               # TA
    out.append(f"{NAME}_loop:")
    out += ["\t" + b for b in loop[:-1]] + [f"{NAME}_lend:", "\t" + loop[-1]]   # LOOP
    out += ["\t" + k.bundle(t) for t in range(E + S0 + II * n, E + D)]          # POST
    out += ["\t" + kf.bundle(t) for t in range(D, tlast + 1)]                   # FINAL
    out += [f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
            f"\t.long\t{NAME}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{NAME}.s"))
    a = ap.parse_args()
    k, kf, loop, tlast = build()
    fill = 0
    for _ in range(6):
        txt = emit(k, kf, loop, tlast, fill)
        r, obj = assemble(txt, "probe")
        assert r.returncode == 0, r.stderr[:3000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", obj], check=True, capture_output=True, text=True).stdout
        syms = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = syms[f"{NAME}_loop"] - syms[NAME], syms[f"{NAME}_lend"] - syms[NAME]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    else:
        raise SystemExit("loop alignment failed")
    size = subprocess.run([f"{PEANO}/llvm-size", obj], check=True, capture_output=True, text=True).stdout.splitlines()[-1].split()[0]
    with open(a.o, "w") as f:
        f.write("// Generated by gen_mm_xr_asm.py. Do not edit.\n" + txt)
    print(f"{NAME}: loop at byte {off}, text {size} B, fill {fill} -> {a.o}")


if __name__ == "__main__":
    main()
