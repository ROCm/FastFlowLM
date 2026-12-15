# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Hand asm leaf gdn_deq_asm(qk p0, vm p1, nn r0, tq p2, vr p3, qk_k_off r1, v_step r2): the token loop of deq_block
# (MX33 -> bf16 with the identity MX MMAC, staged by the C caller). Per token: q, k (2 FIFO restarts on lf1) and v
# (lf0, 132 B pop; odd v half starts at +66 B and reads mxi_x2), 5 MMAC (config 777: zero acc) and 5 vst.conv.
# Modulo schedule, period 6, jnz loop; generic for GROUP = 1 or 2.
# Usage: python3 gen_deq_asm.py [out.s]
import os
import subprocess
import sys

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"
NM = "gdn_deq_asm"
P = 6
# (offset in the token, op); a pop lands 6 cycles later; an MMAC result is stored 4 cycles later (as Peano)
TOKEN = [
    (-1, "movs\tp0, p5"), (-1, "movx\tr24, #0"),
    (0, "movx\tr25, #0"), (0, "mov\tp1, p4"),
    (1, "vldb.fill\t[p1, lf1, r25]"), (1, "padda\t[p4], m4"),
    (2, "vlda.pop\tmxi_y0, [p1, lf1, r25]"), (2, "vldb.fill\t[p0, lf0, r24]"),       # q -> y0 (lands 8)
    (3, "vlda.pop\tmxi_y1, [p0, lf0, r24]"), (3, "paddb\t[p5], m5"),                 # v -> y1 (lands 9)
    (3, "movx\tr25, #0"), (3, "mov\tp1, p4"),
    (4, "vldb.fill\t[p1, lf1, r25]"), (4, "padda\t[p4], m6"),
    (5, "vlda.pop\tmxi_y0, [p1, lf1, r25]"),                                          # k -> y0 (lands 11)
    (8, "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r8"), (9, "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r8"),
    (10, "mmac.f\tdma3, dma0, mxi_x2, mxi_zb, r8"),
    (11, "mmac.f\tdma4, dma0, mxi_x0, mxi_zb, r8"), (12, "mmac.f\tdma5, dma0, mxi_x1, mxi_zb, r8"),
    (12, "vst.conv.bf16.fp32\tdma1, [p2], #128"), (13, "vst.conv.bf16.fp32\tdma2, [p2], #128"),
    (14, "vst.conv.bf16.fp32\tdma3, [p3], #128"),
    (15, "vst.conv.bf16.fp32\tdma4, [p2], #128"), (16, "vst.conv.bf16.fp32\tdma5, [p2], #128"),
]
OMIN, OMAX = min(o for o, _ in TOKEN), max(o for o, _ in TOKEN)
W0 = 1  # loop window w: cycles [P w + W0, P w + W0 + P); the jnz is in its first bundle (5 delay slots)
WLO = (OMAX - W0) // P  # first generic window (holds token w - WLO)
WUP = -((OMIN - W0) // P)  # window w holds token w + WUP
SETUP = [
    ["mov\tr26, r8", "movs\tp5, p1"],
    ["movs\tm4, r1"],
    ["mova\tr8, #777", "mov\tp4, p0", "add\tr20, r0, #-4", "movs\tm6, r1"],
    ["mov\tm5, r2"],
]


def flat(nn, lo, hi):
    # the ops of tokens 0 .. nn - 1 at cycles lo .. hi - 1
    cyc = [[] for _ in range(hi - lo)]
    for t in range(nn):
        for o, op in TOKEN:
            c = P * t + o
            if lo <= c < hi:
                cyc[c - lo].append(op)
    return cyc


PRO_LO, PRO_HI = OMIN, P * WLO + W0
KER = flat(64, P * 20 + W0, P * 20 + W0 + P)
KER[0].append("jnz\tr20, #" + NM + "_loop")
KER[1].append("add\tr20, r20, #-1")


def epi(nn):
    lo = P * (nn - WUP) + W0
    return flat(nn, lo, P * (nn - 1) + OMAX + 1), lo


def check():
    # prologue + (nn - 3) loop windows + epilogue == the flat schedule of nn tokens
    for nn in range(4, 13):
        wh = nn - 1 - WUP
        assert wh - WLO + 1 == nn - 3, (nn, WLO, wh)
        seq = flat(nn, PRO_LO, PRO_HI)
        ker = flat(64, P * 20 + W0, P * 20 + W0 + P)
        for w in range(WLO, wh + 1):
            assert flat(nn, P * w + W0, P * w + W0 + P) == ker, (nn, w)
            seq += ker
        e, lo = epi(nn)
        assert lo == P * (wh + 1) + W0
        seq += e
        assert seq == flat(nn, PRO_LO, P * (nn - 1) + OMAX + 1), nn
    assert all(epi(nn)[0] == epi(4)[0] for nn in range(4, 13))
    assert flat(3, PRO_LO, PRO_HI) == flat(12, PRO_LO, PRO_HI)


def emit():
    b = lambda ops: "\t" + (" ;\t".join(ops) if ops else "nop")
    out = [f"\t.section\t.text.{NM},\"ax\",@progbits", f"\t.globl\t{NM}", "\t.p2align\t5",
           f"\t.type\t{NM},@function", f"{NM}:"]
    out += [b(x) for x in SETUP]
    out += [b(x) for x in flat(8, PRO_LO, PRO_HI)]
    out.append(f"{NM}_loop:")
    out += [b(x) for x in KER]
    e, _ = epi(8)
    # ret: not with an MMAC; its 5 delay slots end the epilogue; r8 back in the last slot
    r = max(i for i, x in enumerate(e) if any(o.startswith("mmac") for o in x)) + 1
    r = max(r, len(e) - 6)
    e += [[] for _ in range(r + 6 - len(e))]
    e[r].append("ret\tlr")
    e[r + 5].append("mov\tr8, r26")
    out += [b(x) for x in e]
    out += ["\t.p2align\t5", f".L{NM}_end:", f"\t.size\t{NM}, .L{NM}_end-{NM}",
            f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NM}", f"\t.long\t{NM}", "\t.byte\t0", ""]
    return "\t.text\n" + "\n".join(out) + "\n", len(SETUP) + PRO_HI - PRO_LO, len(e)


if __name__ == "__main__":
    check()
    txt, npro, nepi = emit()
    out_s = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "deq_asm.s")
    probe = "/tmp/gen_deq_asm_probe"
    with open(probe + ".s", "w") as f:
        f.write(txt)
    subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe + ".s", "-o", probe + ".o"],
                   check=True)
    with open(out_s, "w") as f:
        f.write("// Generated by gen_deq_asm.py. Do not edit.\n" + txt)
    size = subprocess.run([f"{PEANO}/llvm-size", "-A", probe + ".o"], check=True, capture_output=True,
                          text=True).stdout
    os.remove(probe + ".s")
    os.remove(probe + ".o")
    print(f"{NM}: schedule check nn 4 .. 12 ok; setup + prologue {npro}, loop {P}, epilogue {nepi} bundles; "
          f"cycles {npro + nepi} + {P} (nn - 3); " + " ".join(l for l in size.splitlines() if ".text" in l))
