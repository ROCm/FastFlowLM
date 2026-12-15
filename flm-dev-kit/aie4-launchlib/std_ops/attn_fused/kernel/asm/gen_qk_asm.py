# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Hand asm QK leaf: qk_half(k p0, q p1, sc p2). Raw fp32 scores of 32 keys (one key half jh) for the 8 groups:
# sc[g * 64 + 0..31] = E[2j] + O[2j + 1]. k = the block + 32 jh rows (132 B a row; half m at + m HALF 8448 B),
# q = MXINT8 q in the [m][g][2 units of 72 B] layout. Pass m (0, 1):
#   1. 32 MX pops of the k rows (half m) into the staging, copy to the matrix register;
#   2. 8 MX pops of q (half m) -> MMAC E (dma{2g}) += unit 2m, O (dma{2g+1}) += unit 2m + 1.
# Tail: after last_mm + 7, filter_even(E) + filter_odd(O) directly from cmal/cmah -> [p2], #256 (no 4 KB stack eo).
# Usage: python3 gen_qk_asm.py out.s
import sys
import os
LA, D, ZP, E, IS, PS = 6, 7, 6, 2, 3, 3
WAR = int(os.environ.get("QK_WAR", -5))   # q pop into a register >= its last MMAC read + WAR
ZG = int(os.environ.get("QK_ZG", 1))      # first za write (fill) of pass 1 >= copy + ZG
ops = {}
def put(t, slot, text):
    b = ops.setdefault(t, {})
    assert slot not in b, (t, slot, b, text)
    b[slot] = text
def free(t, slot):
    return slot not in ops.get(t, {})
def first_free(t, slot):
    while not free(t, slot): t += 1
    return t
ik = [0]
def iset(t_use, val):
    k = ik[0] % 4; ik[0] += 1
    ts = t_use - IS
    while not free(ts, "x"): ts -= 1
    put(ts, "x", f"movx\ti{k}, #{val}")
    return k
tb = 0
ta = 0
last_read = {0: -99, 1: -99}
copy_t = None
last_mm = -99
for m in range(2):
    tset = tb + 4
    put(first_free(tset, "st"), "st", f"movs\tp0, p{5 if m == 0 else 4}")
    tr = first_free(tset, "a"); put(tr, "a", "mova\tr24, #0x0"); ta = max(ta, tr)
    tb = max(tb + 1, tset + PS, (copy_t + ZG) if copy_t is not None else 0)
    put(tb, "b", "vldb.fill\t[p0, lf0, r24]")
    for n in range(32):
        tb += 1
        put(tb, "b", f"vldb.pop\tmxi_za[i{iset(tb, n)}], [p0, lf0, r24]")
    copy_t = max(tb + ZP, last_mm + E)
    while not free(copy_t, "mv"): copy_t += 1
    put(copy_t, "mv", "vmov\tmxi_zb, mxi_za")
    tq = first_free(max(ta + 4, last_mm - 20, 0), "st")
    put(tq, "st", "movs\tp1, p3")
    tq2 = tq + PS
    if m:
        tq2 = first_free(tq2, "a"); put(tq2, "a", "padda\t[p1], m2"); tq2 += PS
    ta = first_free(max(ta + 1, tq2), "a"); put(ta, "a", "mova\tr25, #0x0")
    fills = 0
    cfg = "r8" if m == 0 else "r9"
    for g in range(8):
        while fills < g + 1:
            ta = first_free(ta + 1, "a"); put(ta, "a", "vlda.fill\t[p1, lf1, r25]"); fills += 1
        reg = g % 2
        t = max(ta + 1, last_read[reg] + WAR)
        while not free(t, "a"): t += 1
        put(t, "a", f"vlda.pop.ebs8\tmxi_y{reg}, [p1, lf1, r25]"); ta = t
        tm = max(t + LA, copy_t + D, last_mm + 1)
        while not free(tm, "v"): tm += 1
        put(tm, "v", f"mmac.f\tdma{2 * g}, dma{2 * g}, mxi_x{2 * reg}, mxi_zb, {cfg}")
        tm2 = first_free(tm + 1, "v")
        put(tm2, "v", f"mmac.f\tdma{2 * g + 1}, dma{2 * g + 1}, mxi_x{2 * reg + 1}, mxi_zb, {cfg}")
        last_mm = tm2; last_read[reg] = tm2

# Direct E/O filter + fp32 add after all MMACs finish (ACC_GAP = 7)
T0 = max(last_mm + 7, max(ops) + 1)
for g in range(8):
    base = T0 + 8 * g
    ye, yo = (4, 5) if g % 2 == 0 else (6, 7)
    put(base + 0, "mv", f"vmov\ty0, cmal{2 * g}")
    put(base + 1, "mv", f"vmov\ty1, cmah{2 * g}")
    put(base + 2, "mv", f"vmov\ty2, cmal{2 * g + 1}")
    put(base + 3, "mv", f"vmov\ty3, cmah{2 * g + 1}")
    put(base + 4, "mv", f"vshuffle\tx{2 * ye}, x0, x1, r10")
    put(base + 5, "mv", f"vshuffle\tx{2 * ye + 1}, x2, x3, r10")
    put(base + 6, "mv", f"vshuffle\tx{2 * yo}, x4, x5, r11")
    put(base + 7, "mv", f"vshuffle\tx{2 * yo + 1}, x6, x7, r11")
    put(base + 10, "v", f"vadd.f\ty{ye}, y{ye}, y{yo}, r12")
    put(base + 15, "st", f"vst\ty{ye}, [p2], #0x100")

R = max(ops) + 1
body = []
for t in range(R):
    b = [ops[t][s] for s in ("a", "b", "v", "st", "mv", "x") if s in ops.get(t, {})]
    body.append("\t" + (" ; ".join(b) if b else "nop"))
out = ["\t.text", "\t.section\t.text.qk_half,\"ax\",@progbits", "\t.globl\tqk_half", "\t.p2align\t5",
       "\t.type\tqk_half,@function", "qk_half:",
       "\tmov\tr26, r8", "\tmov\tr27, r9", "\tmov\tr28, r10", "\tmov\tr29, r11", "\tmov\tr30, r12",
       "\tmovx\tr8, #0x309", "\tmovx\tr9, #0x308", "\tmovx\tr10, #0x18", "\tmovx\tr11, #0x19", "\tmovx\tr12, #0x0",
       "\tmovxm\tm1, #8448", "\tmovxm\tm2, #1152",
       "\tmov\tp5, p0", "\tmov\tp4, p0", "\tmov\tp3, p1", "\tnop", "\tpadda\t[p4], m1", "\tnop", "\tnop"] + body
out += ["\tnop", "\tret\tlr", "\tmov\tr8, r26", "\tmov\tr9, r27", "\tmov\tr10, r28", "\tmov\tr11, r29", "\tmov\tr12, r30",
        ".Lqk_half_end:", "\t.size\tqk_half, .Lqk_half_end-qk_half", "\t.section\t.stack_sizes,\"o\",@progbits,.text.qk_half", "\t.long\tqk_half", "\t.byte\t0", ""]
open(sys.argv[1], "w").write("\n".join(out))
print(f"qk_half: {R} body cycles (incl E/O merge+store); last MMAC {last_mm}", file=sys.stderr)
