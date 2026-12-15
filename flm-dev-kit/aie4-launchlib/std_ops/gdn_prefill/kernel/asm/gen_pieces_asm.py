# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Hand asm leaf gdn_pieces_asm(sl p0, sh p1, d p2, n r0): the k loop of make_pieces (S0_PIECES 1), n >= 3 steps.
# Step: a = 32 fp32 of sl, b = 32 fp32 of sh; e = even lanes of a | b, o = odd lanes (4 vshuffle); bf16 e to d,
# o to d + MAT (2 vst.conv). Modulo schedule, 4 cycles a step (the shuffle bound), zero-overhead loop of 1 step.
# Usage: python3 gen_pieces_asm.py [out.s]
import os
import subprocess
import sys

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"
NM = "gdn_pieces_asm"
P = 4
MAT_BYTES = 4096  # 2 MAT (bf16): e at d, o at d + MAT (the C side asserts MAT == 2048, LANES == 32)
# (offset, slot, op) of a step: a -> y0, b -> y1, e -> y2, o -> y3. A load lands +5; a shuffle +1 (Peano's
# schedule); a vst reads at +0. The next step reloads y0, y1 (land +9, +10) after the last read (+7, +8) and
# rewrites e, o (+9, +11) after their stores (+7, +10).
STEP = [(0, "a", "vlda\ty0, [p0], #128"), (1, "b", "vldb\ty1, [p1], #128"),
        (5, "m", "vshuffle\tx4, x0, x1, r4"), (6, "m", "vshuffle\tx5, x2, x3, r4"),     # e: mode 0x18 (even)
        (7, "m", "vshuffle\tx6, x0, x1, r5"), (8, "m", "vshuffle\tx7, x2, x3, r5"),     # o: mode 0x19 (odd)
        (7, "s", f"vst.conv.bf16.fp32\ty2, [p2], m4"), (10, "s", f"vst.conv.bf16.fp32\ty3, [p2], m5")]
OMAX = max(o for o, _, _ in STEP)
# loop window w: cycles [P w, P w + P), w = 2 .. n - 1 (n - 2 trips); prologue: cycles 0 .. 7
LO = 2
SETUP = [{"a": "mova\tr4, #24"}, {"a": "mova\tr5, #25", "xm": "movxm\tm4, #%d" % MAT_BYTES},
         {"xm": "movxm\tm5, #%d" % (64 - MAT_BYTES)}, {"xm": f"movxm\tls, #{NM}_loop"}, {"xm": f"movxm\tle, #{NM}_lend"}]


def flat(nn, lo, hi):
    cyc = [{} for _ in range(hi - lo)]
    for t in range(nn):
        for o, sl, op in STEP:
            if lo <= P * t + o < hi:
                assert sl not in cyc[P * t + o - lo], (t, o, sl)
                cyc[P * t + o - lo][sl] = op
    return cyc


def check():
    ker = flat(64, P * 20, P * 21)
    for nn in range(3, 41):
        seq = flat(nn, 0, P * LO)
        for w in range(LO, nn):
            assert flat(nn, P * w, P * w + P) == ker, (nn, w)
            seq += ker
        e = flat(nn, P * nn, P * (nn - 1) + OMAX + 1)
        assert e == flat(3, P * 3, P * 2 + OMAX + 1)
        assert seq + e == flat(nn, 0, P * (nn - 1) + OMAX + 1), nn
    assert flat(3, 0, P * LO) == flat(40, 0, P * LO)
    return ker


SL = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"), ("x", "nopx"), ("m", None), ("v", "nopv"),
      ("v2", "nopv2")]
FILL = {0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"], 10: ["nopa ; nopxm"],
        12: ["nopxm ; nopv"], 14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"],
        18: ["nopa ; nopb ; nops ; nopxm ; nopv"], 20: ["nopa ; nops ; nopxm ; nopv ; nopv2"]}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


def text(ops, full=False):
    if full:  # 32-byte form (the ZOL body): every bundle has a shuffle
        return " ;\t".join(ops.get(s, n) for s, n in SL)
    return " ;\t".join(ops.values()) if ops else "nop"


def emit(fill, ker):
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5",
           f"\t.type\t{NM},@function", f"{NM}:"]
    out += ["\t" + f for f in FILL[fill]]
    pro = flat(8, 0, P * LO)
    pro[0]["alu"] = "add.nc\tlc, r0, #-2"  # after the le write: the trace reader needs ls/le first
    out += ["\t" + text(b) for b in SETUP + pro]
    out.append(f"{NM}_loop:")
    for k, b in enumerate(ker):
        if k == len(ker) - 1:
            out.append(f"{NM}_lend:")
        out.append("\t" + text(b, full=True))
    e = flat(3, P * 3, P * 2 + OMAX + 1)
    r = max(len(e) - 6, 0)
    e += [{} for _ in range(r + 6 - len(e))]
    e[r]["ret"] = "ret\tlr"
    out += ["\t" + text(b) for b in e]
    out += [f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n", len(SETUP) + P * LO, len(e)


def build(out_s, ker):
    probe = "/tmp/gen_pieces_asm_probe"
    fill = 0
    for _ in range(3):
        txt, npro, nepi = emit(fill, ker)
        with open(probe + ".s", "w") as f:
            f.write(txt)
        subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe + ".s", "-o",
                        probe + ".o"], check=True)
        syms = subprocess.run([f"{PEANO}/llvm-nm", probe + ".o"], check=True, capture_output=True,
                              text=True).stdout
        sy = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        off, lend = sy[f"{NM}_loop"] - sy[NM], sy[f"{NM}_lend"] - sy[NM]
        if off % 32 == 0 and lend % 32 == 0:
            break
        fill = (fill + 32 - off % 32) % 32
    assert off % 32 == 0 and lend % 32 == 0, "loop alignment"
    with open(out_s, "w") as f:
        f.write("// Generated by gen_pieces_asm.py. Do not edit.\n" + txt)
    size = subprocess.run([f"{PEANO}/llvm-size", "-A", probe + ".o"], check=True, capture_output=True,
                          text=True).stdout
    print(f"{NM}: schedule check n 3 .. 40 ok; fill {fill} B; setup + prologue {npro}, loop {P} (n - 2 trips), "
          f"epilogue {nepi} bundles; " + " ".join(l for l in size.splitlines() if ".text" in l))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "pieces_asm.s"), check())
