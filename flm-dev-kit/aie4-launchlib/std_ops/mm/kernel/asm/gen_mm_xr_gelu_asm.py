#!/usr/bin/env python3
"""gen_mm_xr_gelu_asm.py - hand-scheduled AIE4 asm of the GELU epilogue of the mm_xr GELU programs.

    python3 gen_mm_xr_gelu_asm.py [-o mm_xr_gelu.s]      (the defaults are the numbers of the checked-in mm_xr_gelu.s)

Function (C ABI):
    extern "C" void mm_xr_gelu(const float *sums /*p0*/, bfloat16 *y /*p1*/, const float *consts /*p2*/,
                               float *scratch /*p3*/, int batches /*r0*/);
y = bf16(GELU(sums)) for 3 x `batches` vectors of 32 fp32 (sums: 128 B a vector, y: 64 B a vector; both walk up).
GELU as the old kernel (kernel/vision_mm_panel.hpp epilogue_gelu), the same instructions in the same order for each
vector, so the same bits: xc = min(max(x, lo), hi); u = xc xc; p = q7; p = q_k + u p for k = 6 .. 0; s = half + xc p;
y = x s. The constants are 11 vectors of 32 equal fp32, 128 B apart: lo, hi, q7, q6, .., q0, half; `consts` points at the
6th (q4). `scratch`: 3 vectors (xc of the batch in flight). batches >= GEN (4).

Schedule: a batch = 3 vectors, II = 48 cycles (16 cycles a vector; the C loop: 28). The Horner chain is latency bound
(4 cycles a step: `vmac.f` result -> multiplicand), so 3 vectors share a step (3 of 4 V slots) and ONE constant register.
Registers (8 y): A0..2 = y0..2 (x -> xc -> p -> s), B0..2 = y3..5 (u, then xc again from scratch, then x again from
sums, then y), C = y6 (the constant of the stage: lo, q6 .. q0, half), D = y7 (hi, loaded one time).
Offsets in a batch that starts at t (i = vector 0..2); latencies from the Peano schedule of the C loop (load -> use 5,
load -> multiplicand 4, vmax -> vmin 2, vmin -> vmul 1, vmul / vmac -> multiplicand 4, vmul -> vst 5):
    t - 1          vldb  C <- lo
    t + i          vlda  A_i <- sums (pointer p0)
    t + 5 + i      vmax  A_i <- max(A_i, C)
    t + 8 + i      vmin  A_i <- min(A_i, D)
    t + 10 + i     vmul  B_i <- A_i A_i
    t + 11 + i     vst   scratch[i] <- A_i (xc)
    t + 12 + i     vlda  A_i <- q7
    t + 14 + 4 j   vldb  C <- q(6 - j)               j = 0 .. 6
    t + 18 + 4 j + i  vmac  A_i <- C + B_i A_i
    t + 40 + i     vlda  B_i <- scratch[i] (xc)
    t + 42         vldb  C <- half
    t + 44 + i     vlda  B_i <- sums again (x, pointer p4)
    t + 46 + i     vmac  A_i <- C + B_i A_i          (s; B_i is xc here: the x lands at t + 49 + i)
    t + 50 + i     vmul  B_i <- B_i A_i              (y)
    t + 55 + i     vst.conv.bf16.fp32  y <- B_i
HW rule found here (2026-11-12): the register of a `vst.conv` must not get a new value 1 cycle after the store issues
(y in A_i with the next x landing at t + 56 + i gave the NEXT x in y: cosine 0.002; 6 cycles later is exact). So y is in
B_i: its next write (u of the next batch) lands at t + II + 15 + i. The next batch loads A_i at t + II + i: it lands
after the last read of s (t + 51 + i).
"""
import argparse
import functools
import os
import subprocess

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin"))
TMP = os.environ.get("VM_XR_ASM_TMP", "/tmp")
NAME = "mm_xr_gelu"
II, GEN = int(os.environ.get("VM_GELU_II", 48)), 4   # cycles a batch (>= 47), batches of the generated schedule
# byte offsets of the constants from `consts` (it points at the 6th vector: a load offset has the range -1024 .. 1023)
CONST = {name: 128 * (i - 5) for i, name in enumerate(["lo", "hi", "q7", "q6", "q5", "q4", "q3", "q2", "q1", "q0", "half"])}
FULL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", "nopm"), ("v", "nopv"),
        ("v2", "nopv2")]
LOOP_SLOTS = {s for s, _ in FULL}
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
        14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"], 18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
        20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


class Kernel:
    def __init__(self):
        self.ops = {}

    def op(self, t, slot, text):
        b = self.ops.setdefault(t, {})
        assert slot not in b, f"slot {slot} busy at {t}: {b} + {text}"
        b[slot] = text

    def bundle(self, t, full=False):
        b = self.ops.get(t, {})
        if full:
            assert set(b) <= LOOP_SLOTS, f"bundle {t}: {b}"
            return " ;\t".join(b.get(s, n) for s, n in FULL)
        if not b:
            return "nop"
        text = " ;\t".join(b.values())
        return text if len(b) == 1 or legal(text) else self.bundle(t, True)


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                          capture_output=True, text=True)


@functools.lru_cache(maxsize=None)
def legal(bundle):
    return assemble(f"\t.text\nf:\n\t{bundle}\n", f"{TMP}/vm_gelu_bundle_{os.getpid()}.o").returncode == 0


def schedule():
    k = Kernel()
    A, B, C, D = ["y0", "y1", "y2"], ["y3", "y4", "y5"], "y6", "y7"
    for b in range(GEN):
        t = II * b
        k.op(t - 1, "b", f"vldb\t{C}, [p2, #{CONST['lo']}]")
        for i in range(3):
            k.op(t + i, "a", f"vlda\t{A[i]}, [p0], #128")
            k.op(t + 5 + i, "m", f"vmax_lt.fp32\t{A[i]}, r16, {A[i]}, {C}")
            k.op(t + 8 + i, "m", f"vmin_ge.fp32\t{A[i]}, r16, {A[i]}, {D}")
            k.op(t + 10 + i, "v", f"vmul.f\t{B[i]}, {A[i]}, {A[i]}, r8")
            k.op(t + 11 + i, "s", f"vst\t{A[i]}, [p3, #{128 * i}]")
            k.op(t + 12 + i, "a", f"vlda\t{A[i]}, [p2, #{CONST['q7']}]")
            for j in range(7):
                k.op(t + 18 + 4 * j + i, "v", f"vmac.f\t{A[i]}, {C}, {B[i]}, {A[i]}, r8")
            k.op(t + 40 + i, "a", f"vlda\t{B[i]}, [p3, #{128 * i}]")
            k.op(t + 44 + i, "a", f"vlda\t{B[i]}, [p4], #128")
            k.op(t + 46 + i, "v", f"vmac.f\t{A[i]}, {C}, {B[i]}, {A[i]}, r8")
            k.op(t + 50 + i, "v", f"vmul.f\t{B[i]}, {B[i]}, {A[i]}, r8")
            k.op(t + 55 + i, "s", f"vst.conv.bf16.fp32\t{B[i]}, [p1], #64")
        for j in range(7):
            k.op(t + 14 + 4 * j, "b", f"vldb\t{C}, [p2, #{CONST[f'q{6 - j}']}]")
        k.op(t + 42, "b", f"vldb\t{C}, [p2, #{CONST['half']}]")
    # setup, one op a bundle: hi, the second sums pointer, the fp32 config word (r8 is callee-saved: kept in r26)
    for t, text in enumerate(("mov\tr26, r8", f"vlda\t{D}, [p2, #{CONST['hi']}]", "mov\tp4, p0", "movx\tr8, #794",
                              f"movxm\tls, #{NAME}_loop", f"movxm\tle, #{NAME}_lend"), -9):
        k.op(t, "setup", text)
    return k


def find_loop(k, t0, t1):
    best = None
    for s in range(t0, t1 - 2 * II + 1):
        blk = [k.bundle(t, True) for t in range(s, s + II)]
        n = 1
        while s + (n + 1) * II <= t1 and [k.bundle(t, True) for t in range(s + n * II, s + (n + 1) * II)] == blk:
            n += 1
        if n >= 2 and (best is None or n > best[1]):
            best = (s, n)
    assert best, "no repeating block"
    return best


def emit(k, fill):
    tend = max(k.ops)
    s, n = find_loop(k, 0, tend + 1)
    k.op(s - 1, "lc", f"add.nc\tlc, r0, #{n - GEN}")  # the loop runs batches - (GEN - n) times
    out = [f"\t.section\t.text.{NAME},\"ax\",@progbits", f"\t.globl\t{NAME}", "\t.p2align\t5", f"\t.type\t{NAME},@function",
           f"{NAME}:"]
    out += ["\t" + f for f in FILL[fill]]
    out += ["\t" + k.bundle(t) for t in range(min(k.ops), s)]
    out.append(f"{NAME}_loop:")
    for t in range(s, s + II):
        if t == s + II - 1:
            out.append(f"{NAME}_lend:")
        out.append("\t" + k.bundle(t, True))
    e0 = s + n * II
    tret = max(tend - 5, e0)
    fits = lambda t, text: legal(" ;\t".join(list(k.ops.get(t, {}).values()) + [text]))
    while not (fits(tret, "ret\tlr") and any(fits(t, "mov\tr8, r26") for t in range(tret + 1, tret + 6))):
        tret += 1
    k.op(next(t for t in range(tret + 1, tret + 6) if fits(t, "mov\tr8, r26")), "restore", "mov\tr8, r26")
    k.op(tret, "c", "ret\tlr")
    out += ["\t" + k.bundle(t) for t in range(e0, tret + 6)]
    out += [f".L{NAME}_end:", f"\t.size\t{NAME}, .L{NAME}_end-{NAME}", f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
            f"\t.long\t{NAME}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n", s, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{NAME}.s"))
    a = ap.parse_args()
    fill = 0
    for _ in range(6):
        txt, s, n = emit(schedule(), fill)
        obj = f"{TMP}/vm_gelu_probe_{os.getpid()}.o"
        r = assemble(txt, obj)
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
        f.write("// Generated by gen_mm_xr_gelu_asm.py. Do not edit.\n" + txt)
    print(f"{NAME}: II {II}, loop at cycle {s}, {n} trips generated (runtime trips = batches - {GEN - n}), text {size} B -> {a.o}")


if __name__ == "__main__":
    main()
