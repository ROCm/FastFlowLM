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


def gen_qk_mx_half():
    """qk_mx_half(const int8_t *q_half /*p0*/, const int8_t *kv_half /*p1*/, int zero_init /*r0*/)
    Computes 64x64 QK^T partial/full scores for one 128-element K half (2 steps of 64 K).
    Runs at 1.0 cycle/MMAC (vlda.pop mxi_y lands at +6; next pop at tm - 4 lands at tm + 2).
    """
    LA, D, ZP, E, ZN = 6, 7, 6, 2, 2
    use_i0_inc = legal("vldb.pop.ebs8\tmxi_za[i0++], [p0, lf0, r24]")
    sc = Sched("qk_mx_half")
    tb = 0
    ta = 0
    fb = 0
    last_mm = -99
    last_read = {0: -99, 1: -99}
    V = {}

    for u in range(2):
        if use_i0_inc:
            ti0 = sc.first_ok(max(tb - 2, V.get(u - 1, -99) + ZN - 3, 0), "s", "movs\ti0, #0")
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

        if u == 0:
            ta = max(ta, v + D - LA - 3)
        else:
            tset = sc.first_ok(ta + 4, "s", "movs\tp1, p5")
            trst = sc.first_ok(tset + 3, "a", "mova\tr25, #0")
            ta = max(trst, v + D - LA - 3)
        fa = 0
        cfg = "r8" if u == 0 else "r9"
        for k in range(64):
            while fa < -(-(k + 1) // 32):
                ta = sc.first_ok(ta + 1, "a", "vlda.fill\t[p1, lf1, r25]")
                fa += 1
            reg = k % 2
            tp = sc.first_ok(max(ta + 1, last_read[reg] - 4), "a", f"vlda.pop\tmxi_y{reg}, [p1, lf1, r25]")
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

    end_t = max(max(sc.ops) + 1, last_mm + 7)
    lines = [
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmovx\tr8, #776",
        "\tmovx\tr9, #776",
        "\tadd\tr8, r8, r0",
        "\tmovx\tcrintmmode, #2",
        "\tmovx\tr24, #0",
        "\tmova\tr25, #0",
        "\tmovs\tp5, p1",
        "\tnop",
        "\tnop",
        "\tnop",
    ] + sc.render(0, end_t) + [
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("qk_mx_half", lines)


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


def gen_attn_tr_split():
    """attn_tr_split(bfloat16 *Pb /*p0*/, const bfloat16 *one_hot32 /*p1*/, bfloat16 *Pb_hi /*p2*/)
    Compact 2-trip loop: stages rh=0 before loop, stages rh=1 at start of trip 0 before any vst touches Pb!
    """
    # Pre-loop: stage rh=0 (Pb + 0..4095) into za, advancing p4 -> Pb + 4096
    pre = Sched("attn_tr_split_pre")
    pre.put(0, "s", "movs\ti0, #0")
    for i in range(32):
        pre.put(3 + i, "b", "vldb\tza[i0++], [p4], #128")

    # 2-trip body: commits zb, stages next 4 KB from p4 (rh=1 on trip 0, harmless re-read of p0 on trip 1),
    # runs 32 bf16 MMACs, and split-stores 32 rows to [p0], #64 and [p2], #64 starting at t >= 42 (after vldb finishes at 34!)
    sc = Sched("attn_tr_split")
    sc.put(0, "m", "vmov\tzb, za")
    sc.put(0, "s", "movs\ti0, #0")
    for i in range(32):
        sc.put(3 + i, "b", "vldb\tza[i0++], [p4], #128")
    # Reset p4 = p3 (saved Pb base) after vldb finishes so trip 1 stays in bounds of Pb!
    sc.put(37, "s", "movs\tp4, p3")

    for m in range(16):
        sc.put(2 * m, "a", f"vlda\ty{m % 4}, [p1], #128")
    t_mm0 = 7
    for r in range(32):
        m = r // 2
        xh = f"x{2 * (m % 4) + (r % 2)}"
        sc.put(t_mm0 + r, "v2", f"mmac.f\tdma{r}, dma{r}, {xh}, zb, r10")

    sc.put(34, "s", "movs\tp1, p5")

    # Start vconv at t=18: for all r, vst [p2] at tc+5 >= 23+3*r is >= 20 cycles after vldb i=r//2 at 3+r//2.
    tc_cur = 18
    last_st = 0
    for r in range(32):
        tc = max(tc_cur, (t_mm0 + r) + 8)
        u = r % 4
        while not (sc.free(tc, "s") and sc.free(tc + 4, "s") and sc.free(tc + 5, "s")):
            tc += 1
        sc.put(tc, "s", f"vconv.bf16.fp32\ty{4 + u}, dma{r}")
        sc.put(tc + 4, "s", f"vst\tx{8 + 2 * u}, [p0], #64")
        sc.put(tc + 5, "s", f"vst\tx{9 + 2 * u}, [p2], #64")
        tc_cur = tc + 3
        last_st = tc + 5

    R = last_st + 3
    while not sc.can_put(R - 10, "alu", "add\tr21, r21, #-1") or not sc.can_put(R - 6, "j", "jnz\tr21, #.Ltrs_body"):
        R += 1
    sc.put(R - 10, "alu", "add\tr21, r21, #-1")
    sc.put(R - 6, "j", "jnz\tr21, #.Ltrs_body")

    lines = [
        "\tmov\tr26, r10",
        "\tmova\tr10, #1",
        "\tmovx\tcrintmmode, #2",
        "\tmov\tp3, p0",
        "\tmov\tp4, p0",
        "\tmov\tp5, p1",
        "\tmovx\tr21, #2",
        "\tnop",
    ]
    lines += pre.render(0, 34 + 8 - 1)
    lines += ["\t.p2align\t5", ".Ltrs_body:"]
    lines += sc.render(0, R - 1)
    lines += [
        "\tret\tlr",
        "\tmov\tr10, r26",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("attn_tr_split", lines)


def gen_deq_vt_half():
    """deq_vt_half(const int8_t *v_half /*p0*/, const int8_t *eye /*p1*/,
                   bfloat16 *out_even /*p2*/, bfloat16 *out_odd /*p3*/)
    Outer 2-trip loop (kh=0..1), inner 4-trip 16-row loop (4 * 16 = 64 eye rows). ~580 B total!
    """
    LA, D, ZP = 6, 7, 6

    # Outer header per kh: stage 32 MX33 V rows -> mxi_zb and prime lf1 on eye
    sh = Sched("deq_vt_outer")
    sh.put(0, "s", "movs\ti0, #0")
    sh.put(0, "a", "mova\tr25, #0")
    sh.put(1, "a", "vlda.fill\t[p1, lf1, r25]")
    sh.put(2, "x", "movx\tr22, #4")
    sh.put(3, "b", "vldb.fill\t[p0, lf0, r24]")
    for n in range(32):
        sh.put(4 + n, "b", "vldb.pop\tmxi_za[i0++], [p0, lf0, r24]")
    V = 35 + ZP
    sh.put(V, "m", "vmov\tmxi_zb, mxi_za")

    # Inner 4-trip loop: 16 eye rows (8 pops of 132 B ebs32 -> 16 MMACs -> 16 vconv+vshuffle+vst)
    si = Sched("deq_vt_inner")
    m0 = LA
    for r in range(16):
        if r % 2 == 0:
            si.put(m0 + r - LA, "a", f"vlda.pop\tmxi_y{(r // 2) % 2}, [p1, lf1, r25]")
        si.put(m0 + r, "v2", f"mmac.f\tdma{r}, dma{r}, mxi_x{2 * ((r // 2) % 2) + (r % 2)}, mxi_zb, r8")
    t_c0 = m0 + 16
    last_st = 0
    for r in range(16):
        tc = t_c0 + 4 * r
        u = r % 2
        yc, xe, xo = 2 + u, 8 + 2 * u, 9 + 2 * u
        si.put(tc, "s", f"vconv.bf16.fp32\ty{yc}, dma{r}")
        si.put(tc + 4, "m", f"vshuffle\tx{xe}, x{2 * yc}, x{2 * yc + 1}, r10")
        si.put(tc + 5, "m", f"vshuffle\tx{xo}, x{2 * yc}, x{2 * yc + 1}, r11")
        si.put(tc + 6, "s", f"vst\tx{xe}, [p2], m2")
        si.put(tc + 7, "s", f"vst\tx{xo}, [p3], m2")
        last_st = tc + 7
    Ri = last_st + 3
    while not si.can_put(Ri - 10, "alu", "add\tr22, r22, #-1") or not si.can_put(Ri - 6, "j", "jnz\tr22, #.Ldvt_inner"):
        Ri += 1
    si.put(Ri - 10, "alu", "add\tr22, r22, #-1")
    si.put(Ri - 6, "j", "jnz\tr22, #.Ldvt_inner")

    lines = [
        "\tmov\tr26, r8",
        "\tmov\tr27, r10",
        "\tmov\tr28, r11",
        "\tmov\tr29, m2",
        "\tmov\tr30, m3",
        "\tmov\tp5, p1",
        "\tmovx\tr8, #0x309",
        "\tmovx\tr10, #0x1a",
        "\tmovx\tr11, #0x1b",
        "\tmovx\tcrintmmode, #2",
        "\tmovx\tr21, #2",
        "\tmovx\tr24, #0",
        "\tmovxm\tm2, #128",
        "\tmovxm\tm3, #-8128",
        "\tnop",
        "\t.p2align\t5",
        ".Ldvt_outer:",
    ]
    lines += sh.render(0, V + D - 1)
    lines += ["\t.p2align\t5", ".Ldvt_inner:"]
    lines += si.render(0, Ri - 1)
    lines += [
        "\tmovs\tp1, p5",
        "\tpadds\t[p2], m3",
        "\tpadds\t[p3], m3",
        "\tadd\tr21, r21, #-1",
        "\tjnz\tr21, #.Ldvt_outer",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tmov\tm2, r29",
        "\tmov\tm3, r30",
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr10, r27",
        "\tmov\tr11, r28",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("deq_vt_half", lines)


def gen_pv_bf16_pass():
    """pv_bf16_pass(const bfloat16 *P /*p0*/, const void *port /*p1*/, float *yt /*p2*/, int zero_init /*r0*/)
    4-step bf16 PV at II = 64 cycles/step. When zero_init != 0, skips early vlda cm loads and zero-starts step 0.
    """
    def xhalf(r):
        return f"x{2 * ((r // 2) % 4) + (r % 2)}"

    sc = Sched("pv_bf16_pass")
    WY = [f"y{4 + i}" for i in range(4)]
    zc, used = [], set()
    for kk in range(32):
        t = max(-4 + 2 * kk + 5, 4)
        while t in used or t == 0:
            t += 1
        used.add(t)
        zc.append(t)

    for j in range(4):
        T = 64 * j
        sc.put(T, "m", "vmov\tzb, za")
        for m in range(32):
            sc.put(T + 1 + 2 * m, "a", f"vlda\ty{m % 4}, [p0], #128")
        for r in range(64):
            t_mm = T + 6 + r
            cfg = "r9" if (t_mm < 70 or 124 <= t_mm < 134) else "r10"
            sc.put(t_mm, "v2", f"mmac.f\t{acc(r)}, {acc(r)}, {xhalf(r)}, zb, {cfg}")
        if j < 3:
            for kk in range(32):
                y, tb = WY[kk % 4], T - 4 + 2 * kk
                sc.put(tb, "b", f"vmovb\t{y}, ss[p1]")
                sc.put(T + zc[kk], "m", f"vmov\tza[i0++], {y}")
            sc.put(T + 1, "s", "movs\ti0, #0")

    sc.put(70, "alu", "mova\tr9, #0")
    sc.put(134, "alu", "mova\tr9, #0")

    sc.put(-67, "s", "movs\ti0, #0")
    for kk in range(32):
        sc.put(-68 + 2 * kk, "b", f"vmovb\t{WY[kk % 4]}, ss[p1]")
        sc.put(-63 + 2 * kk, "m", f"vmov\tza[i0++], {WY[kk % 4]}")

    t_ld = 60
    for i in reversed(range(128)):
        t_ld = min(t_ld - 1, i // 2 - 2, 59)
        while (-75 <= t_ld <= -69) or not sc.free(t_ld, "a") or any("ss[" in o for o in sc.ops.get(t_ld, {}).values()):
            t_ld -= 1
        sc.put(t_ld, "a", f"vlda\t{half(i // 2, i % 2)}, [p2], #128")

    assert [sc.ops.get(t, {}) for t in range(60, 124)] == [sc.ops.get(t, {}) for t in range(124, 188)]
    for ta in range(116, 105, -1):
        if sc.can_put(ta, "alu", "add\tr21, r21, #-1"):
            sc.put(ta, "alu", "add\tr21, r21, #-1")
            break
    sc.put(118, "j", "jnz\tr21, #.Lpvp_mid")

    FILL = {
        0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ;\tnopb"], 8: ["nopxm"], 10: ["nopa ;\tnopxm"],
        12: ["nopxm ;\tnopv"], 14: ["nopa ;\tnops ;\tnopxm"], 16: ["nopa ;\tnopv ;\tnopv2"],
        18: ["nopa ;\tnopb ;\tnops ;\tnopxm ;\tnopv"], 20: ["nopa ;\tnops ;\tnopxm ;\tnopv ;\tnopv2"],
    }
    for _d in range(22, 32, 2):
        FILL[_d] = FILL[20] + FILL[_d - 20]
    tag = f"/tmp/ap_pv_align_{os.getpid()}"
    for fill in range(0, 32, 2):
        out = [
            "\t.section\t.text.pv_bf16_pass,\"ax\",@progbits",
            "\t.globl\tpv_bf16_pass",
            "\t.p2align\t5",
            "\t.type\tpv_bf16_pass,@function",
            "pv_bf16_pass:",
        ] + ["\t" + f for f in FILL[fill]] + [
            "\tjnz\tr0, #.Lpvp_go",
            "\tmov\tr28, r9",
            "\tmov\tr27, r10",
            "\tmov\tp3, p2",
            "\tmov\tr9, r0",
            "\tmova\tr10, #0",
        ]
        out += sc.render(t_ld, -76)
        out += [
            ".Lpvp_go:",
            "\tmovx\tcrintmmode, #2",
            "\tmovx\tr21, #2",
        ]
        out += sc.render(-68, 59)
        out.append(".Lpvp_mid:")
        out += sc.render(60, 123)
        out += sc.render(188, 261)
        out += [
            "\tmov\tr10, r27",
            "\tmov\tr9, r28",
            "\tmov\tp0, p3",
            "\tnop",
            "\t.globl\tattn_st_all",
            "\t.type\tattn_st_all,@function",
            "attn_st_all:",
        ]
        for i in range(128):
            out.append(f"\tvst\t{half(i // 2, i % 2)}, [p0], #128")
        out += [
            "\tnop",
            "\tret\tlr",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            ".Lpv_bf16_pass_end:",
            "\t.size\tpv_bf16_pass, .Lpv_bf16_pass_end-pv_bf16_pass",
            "\t.size\tattn_st_all, .Lpv_bf16_pass_end-attn_st_all",
            "\t.section\t.stack_sizes,\"o\",@progbits,.text.pv_bf16_pass",
            "\t.long\tpv_bf16_pass",
            "\t.byte\t0",
            "\t.long\tattn_st_all",
            "\t.byte\t0",
            "",
        ]
        txt = "\n".join(out)
        r = assemble("\t.text\n" + txt, tag + ".o")
        assert r.returncode == 0, r.stderr[:1000]
        syms = subprocess.run([f"{PEANO}/llvm-nm", tag + ".o"], check=True, capture_output=True, text=True).stdout
        os.remove(tag + ".o")
        os.remove(tag + ".s")
        mp = {l.split()[2]: int(l.split()[0], 16) for l in syms.splitlines() if len(l.split()) == 3}
        if (mp[".Lpvp_mid"] - mp["pv_bf16_pass"]) % 32 == 0:
            return txt
    raise SystemExit("pv_bf16_pass alignment failed")


def gen_vec_helpers():
    """copy_vec32(void *dst /*p0*/, const void *src /*p1*/, int nvecs /*r0, mult of 4*/)
    zero_vec32(void *dst /*p0*/, int nvecs /*r0 >= 2*/)
    """
    return "\n".join([
        "\t.section\t.text.copy_vec32,\"ax\",@progbits",
        "\t.globl\tcopy_vec32",
        "\t.p2align\t2",
        "\t.type\tcopy_vec32,@function",
        "copy_vec32:",
        "\tnop",
        ".Lcv_loop:",
        "\tvlda\ty0, [p1], #128\t;\tadd\tr0, r0, #-4",
        "\tvlda\ty1, [p1], #128",
        "\tvlda\ty2, [p1], #128",
        "\tvlda\ty3, [p1], #128",
        "\tjnz\tr0, #.Lcv_loop",
        "\tnop",
        "\tvst\ty0, [p0], #128",
        "\tvst\ty1, [p0], #128",
        "\tvst\ty2, [p0], #128",
        "\tvst\ty3, [p0], #128",
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        ".Lcopy_vec32_end:",
        "\t.size\tcopy_vec32, .Lcopy_vec32_end-copy_vec32",
        "\t.section\t.stack_sizes,\"o\",@progbits,.text.copy_vec32",
        "\t.long\tcopy_vec32",
        "\t.byte\t0",
        "\t.section\t.text.zero_vec32,\"ax\",@progbits",
        "\t.globl\tzero_vec32",
        "\t.p2align\t5",
        "\t.type\tzero_vec32,@function",
        "zero_vec32:",
        "\tmova\tr20, #0\n\tvbcst.32\ty0, r20",
        "\tmovxm\tls, #.Lzv_body",
        "\tmovxm\tle, #.Lzv_end",
        "\tmov\tlc, r0",
        "\tnop",
        "\t.p2align\t5",
        ".Lzv_body:",
        ".Lzv_end:",
        "\tnopa\t;\tnopb\t;\tvst\ty0, [p0], #128\t;\tnopxm\t;\tnopv\t;\tnopv2",
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        ".Lzero_vec32_end:",
        "\t.size\tzero_vec32, .Lzero_vec32_end-zero_vec32",
        "\t.section\t.stack_sizes,\"o\",@progbits,.text.zero_vec32",
        "\t.long\tzero_vec32",
        "\t.byte\t0",
        "",
    ])


def gen_attn_l():
    """attn_l(const bfloat16 *Pb /*p0*/, float *ones_l /*p1*/): l[0..63] += sum_k Pb_tr[r, k] via 2 bf16 MMACs."""
    sb = Sched("attn_l_body")
    sb.put(0, "s", "movs\ti0, #0")
    for i in range(32):
        sb.put(3 + i, "b", "vldb\tza[i0++], [p0], #128")
    T = 34 + 8
    sb.put(T, "m", "vmov\tzb, za")
    sb.put(T + 6, "v2", "mmac.f\tdma0, dma0, x8, zb, r9")
    sb.put(T + 7, "x", "movx\tr9, #0")
    R = T + 6 + 8
    while not sb.can_put(R - 10, "alu", "add\tr21, r21, #-1") or not sb.can_put(R - 6, "j", "jnz\tr21, #.Ll_body"):
        R += 1
    sb.put(R - 10, "alu", "add\tr21, r21, #-1")
    sb.put(R - 6, "j", "jnz\tr21, #.Ll_body")

    lines = [
        "\tmov\tr26, r9",
        "\tmov\tr27, r10",
        "\tmova\tr9, #1",
        "\tmova\tr10, #0",
        "\tmovx\tcrintmmode, #2",
        "\tvlda\tx8, [p1], #128",
        "\tmovx\tr21, #2",
        "\tnop",
        "\t.p2align\t5",
        ".Ll_body:",
    ] + sb.render(0, R - 1) + [
        "\tvlda\ty1, [p1], #128",
        "\tvlda\ty2, [p1], #-128",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\tvadd.f\ty5, cmal0, y1, r10",
        "\tvadd.f\ty6, cmah0, y2, r10",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\tvst\ty5, [p1], #128",
        "\tvst\ty6, [p1], #128",
        "\tnop",
        "\tret\tlr",
        "\tmov\tr9, r26",
        "\tmov\tr10, r27",
        "\tnop", "\tnop", "\tnop",
    ]
    return wrap_fn("attn_l", lines)


def gen_drain_v_pass():
    """drain_v_pass(const void *port /*p0*/): pop all 512 x 1024-bit stream words of an invisible 2-block pass."""
    lines = [
        "\tmovx\tr21, #64",
        "\tnop",
        "\t.p2align\t5",
        ".Ldrain_v_loop:",
        "\tvmovb\ty4, ss[p0]",
        "\tnop",
        "\tvmovb\ty4, ss[p0]",
        "\tnop",
        "\tvmovb\ty4, ss[p0]",
        "\tnop",
        "\tvmovb\ty4, ss[p0] ;\tadd\tr21, r21, #-1",
        "\tnop",
        "\tvmovb\ty4, ss[p0]",
        "\tnop",
        "\tvmovb\ty4, ss[p0] ;\tjnz\tr21, #.Ldrain_v_loop",
        "\tnop",
        "\tvmovb\ty4, ss[p0]",
        "\tnop",
        "\tvmovb\ty4, ss[p0]",
        "\tnop",
        "\tret\tlr",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    return wrap_fn("drain_v_pass", lines)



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
    ap.add_argument("-o", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_asm.s"))
    a = ap.parse_args()
    parts = [
        gen_qk_mx_half(),
        gen_attn_exp(),
        gen_attn_tr_split(),
        gen_deq_vt_half(),
        gen_attn_l(),
        gen_pv_bf16_pass(),
        gen_drain_v_pass(),
        gen_deq_gate(),
        gen_quant_out(),
        gen_vec_helpers(),
    ]
    full_txt = "// Generated by gen_attn_asm.py. Do not edit.\n\t.text\n" + "".join(parts)
    tag = f"/tmp/ap_mx_v_full_{os.getpid()}.o"
    r = assemble(full_txt, tag)
    if r.returncode != 0:
        raise SystemExit(f"Assembly failed:\n{r.stderr[:4000]}")
    syms = subprocess.run([f"{PEANO}/llvm-nm", "-S", tag], check=True, capture_output=True, text=True).stdout
    total = 0
    for line in syms.splitlines():
        cols = line.split()
        if len(cols) == 4 and cols[2] in ("T", "t") and cols[3] != "attn_st_all":
            sz = int(cols[1], 16)
            total += sz
            print(f"  {cols[3]}: {sz} B")
    print(f"total asm .text: {total} B -> {a.o}")
    os.remove(tag)
    os.remove(tag[:-2] + ".s")
    with open(a.o, "w") as f:
        f.write(full_txt)


if __name__ == "__main__":
    main()
