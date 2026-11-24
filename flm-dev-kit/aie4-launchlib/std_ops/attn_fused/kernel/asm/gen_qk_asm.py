# Hand asm QK leaf: qk_half(k p0, q p1, eo p2). Scores of 32 keys (one key half jh) for the 8 groups, before the
# even/odd merge: eo[g][E 64, O 64] (fp32). k = the block + 32 jh rows (132 B a row; half m at + m HALF 8448 B),
# q = MXINT8 q in the store layout ([g][4 units of 72 B]). Pass m (0, 1):
#   1. 32 MX pops of the k rows (half m) into the staging, copy to the matrix register;
#   2. the q FIFO starts at q + 144 m: pop 2g = units 2m, 2m + 1 of group g; pop 2g + 1 (the other half of the
#      next group) goes to a free register and is not used; MMAC E += unit 2m, O += unit 2m + 1.
# E[2j] + O[2j + 1] is the score of key j (the caller merges).
# Usage: python3 gen_qk_asm.py out.s
import sys
import os
LA, D, ZP, E, IS, PS = 6, 7, 6, 2, 3, 3
WAR = int(os.environ.get('QK_WAR', -5))   # q pop into a register >= its last MMAC read + WAR
ZG = int(os.environ.get('QK_ZG', 1))      # first za write (fill) of pass 1 >= copy + ZG  # pop->MMAC, copy->MMAC, last pop->copy, MMAC->copy, i set->use, ptr set->use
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
tb = 0           # last slot-b time
ta = 0           # last slot-a time
last_read = {0: -99, 1: -99}  # mxi_y register -> last MMAC that reads it
copy_t = None
last_mm = -99
mm = []
for m in range(2):
    # k FIFO: p0 = k + m HALF (p5 / p4), then one fill and 32 pops
    tset = tb + 4  # after the last pop of the FIFO (it updates p0)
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
    # q FIFO: p1 = q (p3) + m 1152 B (m2); q is [m][g][2 units of 72 B]
    tq = first_free(max(ta + 4, last_mm - 20, 0), "st")  # after the last q pop (it updates p1)
    put(tq, "st", "movs\tp1, p3")
    tq2 = tq + PS
    if m:
        tq2 = first_free(tq2, "a"); put(tq2, "a", "padda\t[p1], m2"); tq2 += PS
    ta = first_free(max(ta + 1, tq2), "a"); put(ta, "a", "mova\tr25, #0x0")
    npop = 8  # pop g = units 2m, 2m + 1 of g
    fills = 0
    cfg = "r8" if m == 0 else "r9"
    for n in range(npop):
        while fills < n + 1:  # one fill before each pop (as Peano)
            ta = first_free(ta + 1, "a"); put(ta, "a", "vlda.fill\t[p1, lf1, r25]"); fills += 1
        useful = True
        g = n
        reg = (g % 2) if useful else None
        if not useful:
            # a pop that is not used: to the register of the next useful pop (free once its last MMAC read it)
            reg = (((n + 1) // 2) % 2)
        t = max(ta + 1, last_read[reg] + WAR)
        while not free(t, "a"): t += 1
        put(t, "a", f"vlda.pop.ebs8\tmxi_y{reg}, [p1, lf1, r25]"); ta = t
        if useful:
            tm = max(t + LA, copy_t + D, last_mm + 1)
            while not free(tm, "v"): tm += 1
            put(tm, "v", f"mmac.f\tdma{2 * g}, dma{2 * g}, mxi_x{2 * reg}, mxi_zb, {cfg}")
            tm2 = first_free(tm + 1, "v")
            put(tm2, "v", f"mmac.f\tdma{2 * g + 1}, dma{2 * g + 1}, mxi_x{2 * reg + 1}, mxi_zb, {cfg}")
            last_mm = tm2; last_read[reg] = tm2
R = max(ops) + 1
body = []
for t in range(R):
    b = [ops[t][s] for s in ("a", "b", "v", "st", "mv", "x") if s in ops.get(t, {})]
    body.append("\t" + (" ; ".join(b) if b else "nop"))
out = ["\t.text", "\t.section\t.text.qk_half,\"ax\",@progbits", "\t.globl\tqk_half", "\t.p2align\t5",
       "\t.type\tqk_half,@function", "qk_half:",
       "\tmov\tr26, r8", "\tmov\tr27, r9", "\tmovx\tr8, #0x309", "\tmovx\tr9, #0x308", "\tmovxm\tm1, #8448", "\tmovxm\tm2, #1152",
       "\tmov\tp5, p0", "\tmov\tp4, p0", "\tmov\tp3, p1", "\tnop", "\tpadda\t[p4], m1", "\tnop", "\tnop"] + body
out += ["\tnop"] * 5
for q in range(16):
    out += [f"\tvst\tcmah{q}, [p2, #0x80]", f"\tvst\tcmal{q}, [p2], #0x100"]
out += ["\tret\tlr", "\tmov\tr8, r26", "\tmov\tr9, r27", "\tnop", "\tnop", "\tnop",
        ".Lqk_half_end:", "\t.size\tqk_half, .Lqk_half_end-qk_half", ""]
open(sys.argv[1], "w").write("\n".join(out))
print(f"qk_half: {R} cycles + 37 (stores, ret); last MMAC {last_mm}", file=sys.stderr)
