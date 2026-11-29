#!/usr/bin/env python3
import argparse
import functools
import os
import re
import subprocess
import sys

_cand = os.path.join(os.environ.get("AIETOOLS_ROOT", ""), "lnx64.o/tools/peano/bin")
PEANO = os.environ.get("PEANO_BIN", _cand if os.path.exists(f"{_cand}/clang++") else "/opt/aietools/lnx64.o/tools/peano/bin")

SLOT_ORDER = ("a", "b", "s", "x", "m", "v", "v2", "alu", "j")


def assemble(text, obj):
    src = obj[:-2] + ".s"
    with open(src, "w") as f:
        f.write(text)
    return subprocess.run(
        [f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
        capture_output=True,
        text=True,
    )


def _canon(bundle):
    s = re.sub(r"\bdm([ab])\d+\b", lambda m: f"dm{m.group(1)}0", bundle)
    s = re.sub(r"\bcm([ab][lh])\d+\b", lambda m: f"cm{m.group(1)}0", s)
    s = re.sub(r"#\.L\w+", "#.Lfv_body", s)
    return s


@functools.lru_cache(maxsize=None)
def _legal_canon(cb):
    tag = f"/tmp/ap_mx_legal_{os.getpid()}.o"
    return assemble(f"\t.text\n.Lfv_body:\nf:\n\t{cb}\n", tag).returncode == 0


def legal(bundle):
    return _legal_canon(_canon(bundle))


class Sched:
    def __init__(self, name):
        self.name = name
        self.ops = {}

    def free(self, t, slot):
        return slot not in self.ops.get(t, {})

    def can_put(self, t, slot, text):
        b = self.ops.get(t, {})
        if slot in b:
            return False
        cand = [b[s] for s in SLOT_ORDER if s in b] + [text]
        return len(cand) == 1 or legal(" ;\t".join(cand))

    def put(self, t, slot, text):
        assert self.can_put(t, slot, text), f"{self.name}: illegal bundle at {t} ({slot}): {self.ops.get(t)} + {text}"
        self.ops.setdefault(t, {})[slot] = text

    def first_ok(self, t, slot, text):
        t0 = t
        while not self.can_put(t, slot, text):
            t += 1
            assert t - t0 < 128, f"{self.name}: stuck placing {text} from {t0}"
        self.put(t, slot, text)
        return t

    def render(self, t0=None, tend=None):
        if not self.ops:
            return []
        lo = min(self.ops) if t0 is None else t0
        hi = max(self.ops) if tend is None else tend
        out = []
        for t in range(lo, hi + 1):
            b = self.ops.get(t, {})
            items = [b[s] for s in SLOT_ORDER if s in b]
            out.append("\t" + (" ;\t".join(items) if items else "nop"))
        return out


def wrap_fn(name, lines):
    out = [
        f"\t.section\t.text.{name},\"ax\",@progbits",
        f"\t.globl\t{name}",
        "\t.p2align\t5",
        f"\t.type\t{name},@function",
        f"{name}:",
    ]
    out += lines
    out += [
        f".L{name}_end:",
        f"\t.size\t{name}, .L{name}_end-{name}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{name}",
        f"\t.long\t{name}",
        "\t.byte\t0",
        "",
    ]
    return "\n".join(out)


def acc(r):
    return f"dma{r}" if r < 32 else f"dmb{r - 32}"


def half(r, h):
    return f"cma{'lh'[h]}{r}" if r < 32 else f"cmb{'lh'[h]}{r - 32}"


def gen_qk_mx64():
    """qk_mx64(const int8_t *q /*p0*/, const int8_t *kv0 /*p1*/, const int8_t *kv1 /*p2*/)"""
    LA, D, ZP, E, ZN = 6, 7, 6, 2, 2
    use_i0_inc = legal("vldb.pop.ebs8\tmxi_za[i0++], [p0, lf0, r24]")
    sc = Sched("qk_mx64")
    sc.put(0, "s", "movs\tp5, p1")
    sc.put(0, "a", "mova\tr25, #0")
    tb = 1
    ta = 1
    fb = 0
    last_mm = -99
    last_read = {0: -99, 1: -99}
    V = {}

    for u in range(2):
        if use_i0_inc:
            ti0 = sc.first_ok(max(tb - 2, V.get(u - 1, -99) + ZN - 3, 1), "s", "movs\ti0, #0")
        for j in range(32):
            n = u * 32 + j
            while fb < -(-(n + 1) // 8):
                tb = sc.first_ok(tb + 1, "b", "vldb.fill\t[p0, lf0, r24]")
                fb += 1
            if use_i0_inc:
                tb = sc.first_ok(max(tb + 1, V.get(u - 1, -99) + ZN, ti0 + 3), "b",
                                 "vldb.pop.ebs8\tmxi_za[i0++], [p0, lf0, r24]")
            else:
                t = max(tb + 1, V.get(u - 1, -99) + ZN, 4)
                while not sc.can_put(t - 3, "s", f"movs\ti{j % 4}, #{j}") or not sc.can_put(
                    t, "b", f"vldb.pop.ebs8\tmxi_za[i{j % 4}], [p0, lf0, r24]"
                ):
                    t += 1
                sc.put(t - 3, "s", f"movs\ti{j % 4}, #{j}")
                sc.put(t, "b", f"vldb.pop.ebs8\tmxi_za[i{j % 4}], [p0, lf0, r24]")
                tb = t
        v = sc.first_ok(max(tb + ZP, last_mm + E), "m", "vmov\tmxi_zb, mxi_za")
        V[u] = v

        if u == 1:
            tset = sc.first_ok(ta + 4, "s", "movs\tp1, p5")
            trst = sc.first_ok(tset + 3, "a", "mova\tr25, #0")
            ta = trst
        fa = 0
        cfg = "r8" if u == 0 else "r9"
        for k in range(64):
            while fa < -(-(k + 1) // 32):
                ta = sc.first_ok(ta + 1, "a", "vlda.fill\t[p1, lf1, r25]")
                fa += 1
            reg = k % 2
            tp = sc.first_ok(max(ta + 1, last_read[reg] - 3), "a", f"vlda.pop\tmxi_y{reg}, [p1, lf1, r25]")
            ta = tp
            x_op = f"mxi_x{2 * reg + u}"
            tm = sc.first_ok(
                max(tp + LA, V[u] + D, last_mm + 1),
                "v2",
                f"mmac.f\t{acc(k)}, {acc(k)}, {x_op}, mxi_zb, {cfg}",
            )
            assert tm >= tp + LA and tm >= V[u] + D
            last_mm = tm
            last_read[reg] = tm

    tp_next = sc.first_ok(ta + 4, "s", "movs\tp1, p2")
    tr_next = sc.first_ok(last_mm + 1, "x", "movx\tr8, #776")
    R = max(max(sc.ops) + 1, tp_next + 4, tr_next + 2, last_mm + 8)
    while not sc.can_put(R - 10, "alu", "add\tr21, r21, #-1") or not sc.can_put(R - 6, "j", "jnz\tr21, #.Lqk_body"):
        R += 1
    sc.put(R - 10, "alu", "add\tr21, r21, #-1")
    sc.put(R - 6, "j", "jnz\tr21, #.Lqk_body")

    lines = [
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmovx\tr8, #777",
        "\tmovx\tr9, #776",
        "\tmovx\tcrintmmode, #2",
        "\tmovx\tr24, #0",
        "\tmovx\tr21, #2",
        "\tnop",
        "\t.p2align\t5",
        ".Lqk_body:",
    ]
    lines += sc.render(0, R - 1)
    lines += [
        "\tnop",
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("qk_mx64", lines)

def gen_st_ld_ab():
    """attn_st_ab and attn_ld_ab: store/load dma0..31 (which_b=0) or dmb0..31 (which_b=1)."""
    st_lines = ["\tjnz\tr0, #.Lst_ab_hi"] + ["\tnop"] * 5
    for k in range(32):
        st_lines += [f"\tvst\tcmal{k}, [p0], #128", f"\tvst\tcmah{k}, [p0], #128"]
    st_lines += ["\tnop", "\tret\tlr"] + ["\tnop"] * 5 + [".Lst_ab_hi:"]
    for k in range(32):
        st_lines += [f"\tvst\tcmbl{k}, [p0], #128", f"\tvst\tcmbh{k}, [p0], #128"]
    st_lines += ["\tnop", "\tret\tlr"] + ["\tnop"] * 5

    ld_lines = ["\tjnz\tr0, #.Lld_ab_hi"] + ["\tnop"] * 5
    for k in range(32):
        ld_lines += [f"\tvlda\tcmal{k}, [p0], #128", f"\tvlda\tcmah{k}, [p0], #128"]
    ld_lines += ["\tnop"] * 6 + ["\tret\tlr"] + ["\tnop"] * 5 + [".Lld_ab_hi:"]
    for k in range(32):
        ld_lines += [f"\tvlda\tcmbl{k}, [p0], #128", f"\tvlda\tcmbh{k}, [p0], #128"]
    ld_lines += ["\tnop"] * 6 + ["\tret\tlr"] + ["\tnop"] * 5

    return wrap_fn("attn_st_ab", st_lines) + wrap_fn("attn_ld_ab", ld_lines)


def gen_attn_exp():
    """attn_exp(bfloat16 *Pb /*p0*/, const float *bias_f /*p1*/, float scale /*r0*/)"""
    has_vmac_cm = legal("vmac.f\ty4, y7, cmal0, r0, r8")
    sc = Sched("attn_exp")
    t_cur = 0
    last_st = 0

    for rh in range(2):
        t_lb = sc.first_ok(t_cur, "a", "vlda\ty7, [p1], #128")
        t0 = t_lb + 6
        if has_vmac_cm:
            YS, XE = ["y4", "y5", "y6"], ["x0", "x1", "x2", "x3"]
            for k in range(64):
                tm = t0 + k
                sc.put(tm, "v", f"vmac.f\t{YS[k % 3]}, y7, {half(k, rh)}, r0, r8")
                sc.put(tm + 7, "m", f"vexp2.bf16\t{XE[k % 4]}, {YS[k % 3]}")
                sc.put(tm + 9, "s", f"vst\t{XE[k % 4]}, [p0], #64")
            t_cur = t0 + 64
            last_st = t0 + 63 + 9
        else:
            YS0, YS1, XE = ["y1", "y2", "y3"], ["y4", "y5", "y6"], ["x0", "x1"]
            for k in range(64):
                tm0 = t0 + 2 * k
                sc.put(tm0, "v", f"vmul.f\t{YS0[k % 3]}, {half(k, rh)}, r0, r8")
                sc.put(tm0 + 7, "v", f"vadd.f\t{YS1[k % 3]}, {YS0[k % 3]}, y7, r9")
                sc.put(tm0 + 14, "m", f"vexp2.bf16\t{XE[k % 2]}, {YS1[k % 3]}")
                sc.put(tm0 + 16, "s", f"vst\t{XE[k % 2]}, [p0], #64")
            t_cur = t0 + 128 + 7
            last_st = t0 + 126 + 16

    lines = [
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmova\tr8, #794",
        "\tmova\tr9, #0",
        "\tnop",
        "\tnop",
    ]
    lines += sc.render(0, last_st + 2)
    lines += [
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("attn_exp", lines)


def gen_attn_tr():
    """attn_tr(bfloat16 *Pb /*p0*/, const bfloat16 *one_hot32 /*p1*/)"""
    sc = Sched("attn_tr")
    sc.put(0, "s", "movs\ti0, #0")
    for i in range(32):
        sc.put(3 + i, "b", "vldb\tza[i0++], [p4], #128")
    tv = 34 + 8
    sc.put(tv, "m", "vmov\tzb, za")
    for m in range(16):
        t_ld = tv + 2 * m
        sc.put(t_ld, "a", f"vlda\ty{m % 4}, [p1], #128")
    t_mm0 = tv + 7
    prev_mm = {}
    for r in range(32):
        m = r // 2
        if m >= 4 and r % 2 == 0:
            assert (tv + 2 * m) + 5 > prev_mm[m % 4]
        xh = f"x{2 * (m % 4) + (r % 2)}"
        sc.put(t_mm0 + r, "v2", f"mmac.f\tdma{r}, dma{r}, {xh}, zb, r10")
        prev_mm[m % 4] = t_mm0 + r
    sc.put(tv + 30 + 4, "s", "movs\tp1, p5")
    t_st0 = t_mm0 + 31 + 8
    for r in range(32):
        sc.put(t_st0 + r, "s", f"vst.conv.bf16.fp32\tdma{r}, [p0], #128")
    R = t_st0 + 32 + 2
    while not sc.can_put(R - 10, "alu", "add\tr21, r21, #-1") or not sc.can_put(R - 6, "j", "jnz\tr21, #.Ltr_body"):
        R += 1
    sc.put(R - 10, "alu", "add\tr21, r21, #-1")
    sc.put(R - 6, "j", "jnz\tr21, #.Ltr_body")

    lines = [
        "\tmov\tr26, r10",
        "\tmova\tr10, #1",
        "\tmovx\tcrintmmode, #2",
        "\tmov\tp4, p0",
        "\tmov\tp5, p1",
        "\tmovx\tr21, #2",
        "\tnop",
        "\t.p2align\t5",
        ".Ltr_body:",
    ]
    lines += sc.render(0, R - 1)
    lines += [
        "\tnop",
        "\tret\tlr",
        "\tmov\tr10, r26",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("attn_tr", lines)


def gen_fv_pv64_m():
    """fv_pv64_m(const int8_t *v_half /*p0*/, const int8_t *eye_ih /*p1*/, const bfloat16 *P_blk /*p2*/,
                 float *save_1k /*p3*/, int zero_init /*r0*/)"""
    LA, D, ZP, E, PL = 6, 7, 6, 2, 7
    sc = Sched("fv_pv64_m")

    # 0. Reset i0 and save dmb28..31 to save_1k [p3, #0..#0x380] before eye MMACs clobber dmb28..31
    sc.put(0, "s", "movs\ti0, #0")
    t_sv = 1
    for i in range(4):
        t_sv = sc.first_ok(t_sv, "s", f"vst\tcmbl{28 + i}, [p3, #{hex(256 * i)}]") + 1
        t_sv = sc.first_ok(t_sv, "s", f"vst\tcmbh{28 + i}, [p3, #{hex(256 * i + 128)}]") + 1

    # 1. Stage 32 MX33 V rows (132 B each) into mxi_zb
    sc.put(3, "b", "vldb.fill\t[p0, lf0, r24]")
    for n in range(32):
        sc.put(4 + n, "b", "vldb.pop\tmxi_za[i0++], [p0, lf0, r24]")
    V = 35 + ZP
    sc.put(V, "m", "vmov\tmxi_zb, mxi_za")

    # 2. 32 eye rows -> dmb28..31 -> bf16 -> unzip -> za[0..31]
    m0 = V + D
    sc.put(0, "a", "mova\tr25, #0")
    sc.put(1, "a", "vlda.fill\t[p1, lf1, r25]")
    sc.put(m0 + 5, "s", "movs\ti0, #0")
    for r in range(32):
        m = m0 + 3 * r
        if r % 2 == 0:
            sc.put(m - LA, "a", f"vlda.pop\tmxi_y{(r // 2) % 2}, [p1, lf1, r25]")
        dm = f"dmb{28 + r % 4}"
        sc.put(m, "v2", f"mmac.f\t{dm}, {dm}, mxi_x{2 * ((r // 2) % 2) + r % 2}, mxi_zb, r8")
        yc, ys = 2 + r % 2, 4 + r % 2
        sc.put(m + 4, "s", f"vconv.bf16.fp32\ty{yc}, {dm}")
        sc.put(m + 8, "m", f"vshuffle\tx{2 * ys}, x{2 * yc}, x{2 * yc + 1}, r10")
        sc.put(m + 9, "m", f"vshuffle\tx{2 * ys + 1}, x{2 * yc}, x{2 * yc + 1}, r11")
        sc.put(m + 10, "m", f"vmov\tza[i0++], y{ys}")
    last_eye_pop = m0 + 3 * 30 - LA
    last_eye_mm = m0 + 3 * 31
    last_ins = m0 + 3 * 31 + 10

    # Reset p1 back to saved p5 (eye_ih) after eye pops finish (exact for any alignment)
    tp1 = sc.first_ok(last_eye_pop + 4, "s", "movs\tp1, p5")

    # Restore dmb28..31 from save_1k after dmb28..31 vconv reads finish (last vconv at last_eye_mm + 4)
    t_rest = last_eye_mm + 6
    for i in range(4):
        t_rest = sc.first_ok(t_rest + (1 if i else 0), "a", f"vlda\tcmbl{28 + i}, [p3, #{hex(256 * i)}]")
        t_rest = sc.first_ok(t_rest + 1, "a", f"vlda\tcmbh{28 + i}, [p3, #{hex(256 * i + 128)}]")
    last_rest = t_rest

    # 3. Commit zb and issue 64 bf16 MMACs (P_blk [64][64] bf16 on b slot, stride 128 B per row)
    C = sc.first_ok(max(last_ins + 3, last_eye_mm + E), "m", "vmov\tzb, za")
    tm = C + D
    t_ld_prev = max(38, C - 8)
    last_p_ld = t_ld_prev
    prev_mm = {}
    for r in range(64):
        xreg = f"x{r % 8}"
        min_tl = max(t_ld_prev + 1, tm - PL, prev_mm.get(r % 8, -99) - 3)
        tl = sc.first_ok(min_tl, "b", f"vldb\t{xreg}, [p2], #128")
        if r >= 8:
            assert tl + 5 > prev_mm[r % 8]
        t_ld_prev = tl
        last_p_ld = tl
        req = max(tm, tl + PL, (last_rest + 7) if r >= 60 else 0)
        t_m = sc.first_ok(req, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, {xreg}, zb, r9")
        prev_mm[r % 8] = t_m
        tm = t_m + 1
    last_bf = tm - 1

    # Loop tail: r9 = 0 for jh=1, p2 += -8128 B (moves from P_blk + 8192 to P_blk + 64), loop counter r21--
    sc.first_ok(last_bf + 1, "x", "movx\tr9, #0")
    tp2 = sc.first_ok(last_p_ld + 3, "b", "paddb\t[p2], m2")
    R = max(max(sc.ops) + 1, tp1 + 4, tp2 + 4, last_bf + 8, 14)
    while not sc.can_put(R - 10, "alu", "add\tr21, r21, #-1") or not sc.can_put(R - 6, "j", "jnz\tr21, #.Lfv_body"):
        R += 1
    sc.put(R - 10, "alu", "add\tr21, r21, #-1")
    sc.put(R - 6, "j", "jnz\tr21, #.Lfv_body")

    lines = [
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tr28, r10",
        "\tmov\tr29, r11",
        "\tmov\tr23, m2",
        "\tmov\tp5, p1",
        "\tmov\tr9, r0",
        "\tmovx\tr8, #0x309",
        "\tmovx\tr10, #0x1a",
        "\tmovx\tr11, #0x1b",
        "\tmovx\tcrintmmode, #2",
        "\tmovx\tr21, #2",
        "\tmovx\tr24, #0",
        "\tmovxm\tm2, #-8128",
        "\tnop",
        "\t.p2align\t5",
        ".Lfv_body:",
    ]
    lines += sc.render(0, R - 1)
    lines += [
        "\tmov\tm2, r23",
        "\tnop",
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\tmov\tr10, r28",
        "\tmov\tr11, r29",
        "\tnop",
    ]
    return wrap_fn("fv_pv64_m", lines)



def gen_deq_gate():
    """deq_mx_gate_asm(bfloat16 *o /*p0*/, const uint8_t *mx /*p1*/, const int8_t *eye /*p2*/)
    Stages 64x64 MX33 eye into mxi_zb, then decodes 32 pairs (64 x 144 B pops) at mx -> 64x128 bf16 at o.
    Uses per-pop FIFO reset (qnr_deq36_asm HW pattern) and zeroed dma0.
    """
    sp = Sched("deq_gate_pop8")
    for n in range(8):
        sp.put(n, "b", "vldb.pop\tmxi_za[i0++], [p0, lf0, r24]")
    sp.put(0, "alu", "add\tr22, r22, #-1")
    sp.put(4, "j", "jnz\tr22, #.Ldg_eye")

    sc = Sched("deq_gate_pair")
    sc.put(0, "x", "movx\tr24, #0")
    sc.put(0, "m", "mov\tp0, p4")
    sc.put(1, "b", "vldb.fill\t[p0, lf0, r24]")
    sc.put(1, "a", "padda\t[p4], m4")
    sc.put(1, "s", "movs\tdc0, dc1")
    sc.put(2, "a", "vlda.pop.ebs8.2d\tmxi_y0, [p0, lf0, r24, d0]")
    sc.put(2, "x", "movx\tr25, #0")
    sc.put(2, "m", "mov\tp1, p4")
    sc.put(3, "b", "vldb.fill\t[p1, lf1, r25]")
    sc.put(3, "a", "padda\t[p4], m4")
    sc.put(3, "s", "movs\tdc0, dc1")
    sc.put(4, "a", "vlda.pop.ebs8.2d\tmxi_y1, [p1, lf1, r25, d0]")
    sc.put(8, "v2", "mmac.f\tdma1, dma0, mxi_x0, mxi_zb, r8")
    sc.put(9, "v2", "mmac.f\tdma2, dma0, mxi_x1, mxi_zb, r8")
    sc.put(10, "v2", "mmac.f\tdma3, dma0, mxi_x2, mxi_zb, r8")
    sc.put(11, "v2", "mmac.f\tdma4, dma0, mxi_x3, mxi_zb, r8")
    sc.put(16, "s", "vst.conv.bf16.fp32\tdma1, [p3], #128")
    sc.put(17, "s", "vst.conv.bf16.fp32\tdma2, [p3], #128")
    sc.put(18, "s", "vst.conv.bf16.fp32\tdma3, [p3], #128")
    sc.put(19, "s", "vst.conv.bf16.fp32\tdma4, [p3], #128")
    R = 22
    sc.put(R - 10, "alu", "add\tr21, r21, #-1")
    sc.put(R - 6, "j", "jnz\tr21, #.Ldg_loop")

    lines = [
        "\tmov\tr26, r8",
        "\tmov\tr29, m4",
        "\tmov\tr30, m0",
        "\tmov\tp3, p0",
        "\tmov\tp4, p1",
        "\tmov\tp0, p2",
        "\tmova\tr8, #777",
        "\tmovx\tcrintmmode, #2",
        "\tmova\tr4, #0",
        "\tmova\tm0, #0",
        "\tmova\tm4, #144",
        "\tmovx\tr24, #0",
        "\tmovx\tr21, #32",
        "\tmovx\tr22, #4",
        "\tmovs\ti0, #0",
        "\tvbcst.32\ty2, r4",
        "\tmovs\tdn0, m0",
        "\tmovs\tdj0, m0",
        "\tmovs\tdn1, m0",
        "\tmovs\tdj1, m0",
        "\tmovs\tdc1, m0",
        "\tvldb.fill\t[p0, lf0, r24]",
        "\tvmov\tcmal0, y2",
        "\tvmov\tcmah0, y2",
        "\t.p2align\t5",
        ".Ldg_eye:",
    ] + sp.render(0, 9) + [
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\tvmov\tmxi_zb, mxi_za",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\t.p2align\t5",
        ".Ldg_loop:",
    ] + sc.render(0, R - 1) + [
        "\tmov\tm4, r29",
        "\tmov\tm0, r30",
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("deq_mx_gate_asm", lines)


def gen_quant_out():
    """quant_out_asm(bfloat16 *P /*p0*/): 256 blocks of 32 bf16 -> MX36 in place (9 cycles / 8 blocks, compact bundles)."""
    sc = Sched("quant_out_body")
    for c in range(9):
        if c == 0:
            sc.put(c, "a", "vlda.conv.fp32.bf16\ty7, [p0], #64")
        elif c >= 2 and c < 8:
            sc.put(c, "a", f"vlda.conv.fp32.bf16\ty{c - 2}, [p0], #64")
        elif c == 8:
            sc.put(c, "a", "vlda.conv.fp32.bf16\ty6, [p0], #64")
        if c < 8:
            sc.put(c, "s", f"vst.push.288.conv.mxint8.fp32\ty{c}, r0, [p2, sf, r26]")
    sc.put(0, "alu", "add\tr1, r1, #-1")
    sc.put(4, "j", "jnz\tr1, #.Lqo_loop")

    lines = [
        "\tmov\tp2, p0",
        "\tmova\tr1, #31",
        "\tmova\tr26, #0",
        "\tmova\tr0, #0",
        "\tmovx\tcrf2bconvebs, #2",
    ]
    for k in range(7):
        lines.append(f"\tvlda.conv.fp32.bf16\ty{k}, [p0], #64")
    lines += [
        "\t.p2align\t5",
        ".Lqo_loop:",
    ] + sc.render(0, 9) + [
        "\tvlda.conv.fp32.bf16\ty7, [p0], #64 ;\tvst.push.288.conv.mxint8.fp32\ty0, r0, [p2, sf, r26]",
    ]
    for e in range(1, 8):
        lines.append(f"\tvst.push.288.conv.mxint8.fp32\ty{e}, r0, [p2, sf, r26]")
    lines += [
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\tvst.flush\t[p2, sf, r26]",
        "\tret\tlr",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
    ]
    return wrap_fn("quant_out_asm", lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_asm_s.s"))
    a = ap.parse_args()
    parts = [gen_qk_mx64(), gen_st_ld_ab(), gen_attn_exp(), gen_attn_tr(), gen_fv_pv64_m(), gen_deq_gate(), gen_quant_out()]
    full_txt = "// Generated by gen_attn_asm_s.py. Do not edit.\n\t.text\n" + "".join(parts)
    tag = f"/tmp/ap_mx_s_full_{os.getpid()}.o"
    r = assemble(full_txt, tag)
    if r.returncode != 0:
        raise SystemExit(f"Assembly failed:\n{r.stderr[:4000]}")
    syms = subprocess.run([f"{PEANO}/llvm-nm", "-S", tag], check=True, capture_output=True, text=True).stdout
    total = 0
    for line in syms.splitlines():
        cols = line.split()
        if len(cols) == 4 and cols[2] in ("T", "t"):
            sz = int(cols[1], 16)
            total += sz
            print(f"  {cols[3]}: {sz} B")
    print(f"total asm_s .text: {total} B -> {a.o}")
    os.remove(tag)
    os.remove(tag[:-2] + ".s")
    with open(a.o, "w") as f:
        f.write(full_txt)


if __name__ == "__main__":
    main()
