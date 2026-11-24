# Hand asm FV leaf: fv_tile(v p0, eye p1, p p2, t p3). One d tile (64 d) of y = p V for one 64-key block:
# t[g][64] (fp32) = sum over 2 key halves jh of p[g][32 jh ..] V^T. Each half (one loop pass):
#   1. 32 MX pops (132 B, key rows of v) into the staging, copy to the matrix register;
#   2. 32 eye rows (16 pops of 2 rows from eye): MX MMAC, to bf16, unzip (2 shuffles), insert as staging row i;
#   3. copy the staging to the matrix register; 8 bf16 MMACs acc[g] (dma0..7) += p[g] V^T (zero acc in pass 0).
# The v FIFO runs over both halves (rows 32..63 follow rows 0..31). The eye FIFO restarts each pass.
# Usage: python3 gen_fv_asm.py out.s
import sys
LA, D, ZP, E, PL, IS = 6, 7, 6, 2, 7, 3   # pop->MMAC, copy->MMAC, last pop->copy, MMAC->copy, load->MMAC, i set->use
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
# 1. v pops (slot b): one fill, then 32 pops
put(3, "b", "vldb.fill\t[p0, lf0, r24]")
for n in range(32):
    t = 4 + n
    put(t, "b", f"vldb.pop\tmxi_za[i{iset(t, n)}], [p0, lf0, r24]")
last_pop = 4 + 31
V = last_pop + ZP
put(V, "mv", "vmov\tmxi_zb, mxi_za")
# 2. eye rows: MMAC r at m_r = V + D + 3 r (the mv slot takes 3 ops a row: 2 shuffles + 1 insert)
m0 = V + D
put(0, "a", "mova\tr25, #0x0")
put(1, "a", "vlda.fill\t[p1, lf1, r25]")
for r in range(32):
    m = m0 + 3 * r
    if r % 2 == 0:
        put(m - LA, "a", f"vlda.pop\tmxi_y{(r // 2) % 2}, [p1, lf1, r25]")
    acc = f"dma{16 + r % 4}"
    put(m, "v", f"mmac.f\t{acc}, {acc}, mxi_x{2 * ((r // 2) % 2) + r % 2}, mxi_zb, r8")
    yc, ys = 2 + r % 2, 4 + r % 2
    put(m + 4, "st", f"vconv.bf16.fp32\ty{yc}, {acc}")
    put(m + 8, "mv", f"vshuffle\tx{2 * ys}, x{2 * yc}, x{2 * yc + 1}, r10")
    put(m + 9, "mv", f"vshuffle\tx{2 * ys + 1}, x{2 * yc}, x{2 * yc + 1}, r11")
    put(m + 10, "mv", f"vmov\tza[i{iset(m + 10, r)}], y{ys}")
last_mm = m0 + 93
last_ins = m0 + 93 + 10
last_shuf = last_ins - 1
put(first_free(V + 1, "x"), "x", "movx\tcrintmmode, #0x2")
# 3. bf16: copy, then 8 MMACs. p[g] for g < 4 in x12..x15 (loaded early), g >= 4 in x4..x7 (after the last shuffle).
C = max(last_ins + 2, last_mm + E)
put(C, "mv", "vmov\tzb, za")
preg = {}
tl = {}
for g in range(8):
    sl = "a" if g < 4 else "b"   # vlda from p2 (g < 4), vldb from p4 = p2 + 512 B (g >= 4)
    if g < 4:
        t = first_free(2 + g + 4, sl); preg[g] = 12 + g
    else:
        t = first_free(last_shuf + 1, sl); preg[g] = g
    off = 128 * g
    put(t, sl, f"vlda\tx{preg[g]}, [p2, #{hex(off)}]" if g < 4 else f"vldb\tx{preg[g]}, [p4, #{hex(off - 0x200)}]")
    tl[g] = t
tm = C + D
for g in range(8):
    t = max(tm, tl[g] + PL)
    while not free(t, "v"): t += 1
    put(t, "v", f"mmac.f\tdma{g}, dma{g}, x{preg[g]}, zb, r9"); tm = t + 1
last_bf = tm - 1
put(first_free(last_bf + 1, "x"), "x", "movx\tr9, #0x0")
# loop tail: p2, p4 += 64 B; eye FIFO back to the start (p5)
R = max(ops) + 1
R = max(R, 13)
put(first_free(R - 12, "alu"), "alu", "add\tr22, r22, #-1")
# pointer updates go after the last use of each pointer
def late(slot, text, after):
    put(first_free(after + 1, slot), slot, text)
late("a", "padda\t[p2], m2", max(tl.values()))
late("b", "paddb\t[p4], m2", max(tl.values()))
late("st", "movs\tp1, p5", m0 + 90 - LA + 4)
R = max(R, max(ops) + 1)
put(R - 6, "j", "jnz\tr22, #.Lfv_body")
body = []
for t in range(R):
    b = [ops[t][s] for s in ("a", "b", "v", "st", "mv", "x", "alu", "j") if s in ops.get(t, {})]
    body.append("\t" + (" ; ".join(b) if b else "nop"))
out = ["\t.text", "\t.section\t.text.fv_tile,\"ax\",@progbits", "\t.globl\tfv_tile", "\t.p2align\t5",
       "\t.type\tfv_tile,@function", "fv_tile:",
       "\tmov\tr26, r8", "\tmov\tr27, r9", "\tmov\tr28, r10", "\tmov\tr29, r11",
       "\tmovx\tr8, #0x309", "\tmovx\tr9, #0x1", "\tmovx\tr10, #0x1a", "\tmovx\tr11, #0x1b",
       "\tmovx\tr22, #0x2", "\tmovx\tr24, #0x0", "\tmov\tp5, p1", "\tmovxm\tm2, #64",
       "\tmov\tp4, p2", "\tnop", "\tpadda\t[p4], #0x100", "\tpadda\t[p4], #0x100", "\tnop", "\tnop",
       "\t.p2align\t5", ".Lfv_body:"] + body
# t[g] = acc[g]: last MMAC + 6 before the first store
out += ["\tnop"] * 5
for g in range(8):
    out += [f"\tvst\tcmah{g}, [p3, #0x80]", f"\tvst\tcmal{g}, [p3], #0x100"]
out += ["\tret\tlr", "\tmov\tr8, r26", "\tmov\tr9, r27", "\tmov\tr10, r28", "\tmov\tr11, r29", "\tnop",
        ".Lfv_tile_end:", "\t.size\tfv_tile, .Lfv_tile_end-fv_tile", ""]
open(sys.argv[1], "w").write("\n".join(out))
print(f"fv_tile: body {R} cycles a pass (v copy {V}, eye MMAC {m0}..{last_mm}, bf16 copy {C}, MMAC ..{last_bf})", file=sys.stderr)
