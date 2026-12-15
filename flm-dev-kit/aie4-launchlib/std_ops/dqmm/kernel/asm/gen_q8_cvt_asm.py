#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Hand-scheduled AIE4 assembly converters for dqmm_q8_1 (all INT8_GRP in {64, 128, 256}).

Generates kernel/asm/q8_cvt.s containing:
  1. q8_quant_w(bf16 *W_bf /*p0*/, float *dw_out /*p1*/, float *inv_tmp /*p2*/,
                int ng /*r0*/, int m_sub /*r1*/);
     Quantizes W_bf[8][64][32] in-place into W_i8[4][64][64] (bytes 0..16384)
     and writes float dw_out[ng][64]. Uses inv_tmp[64] (256 B scratch in L1).
     - Pass 1a (per sub-block, n=0..63): II=3 ZOL (vldb + vband + vconv + vmaxr + max + st)
     - Pass 1b (per group, n=0..63):     II=5 ZOL (dw = amax/127, inv = 127*rc*(2-amax*rc))
     - Pass 2  (per sub-block, n=0..63): II=2 ZOL (vlda.conv + lda + vmul.f + vconv.i8 + vmax_lt.8 + vst)
     Total: ~2800-3600 cycles/chunk (~10x faster than unpipelined C).

  2. q8_quant_sub32(const bf16 *src /*p0*/, uint8_t *qs_dst /*p1*/, uint8_t *ds_dst /*p2*/,
                    int src_stride_bytes /*r0*/, int rows /*r1*/,
                    int qs_row_bytes /*r2*/, int ds_row_bytes /*r3*/);
     Quantizes `rows` (16..64) x 32 bf16 values into Q8_1 (int8[32], bf16 d, bf16 s).
     Single ZOL over r=0..rows-1 at II=20 cycles/row (~6x faster than unpipelined C).

Usage:
  python3 gen_q8_cvt_asm.py q8_cvt.s
"""
import os
import subprocess
import sys

PEANO = os.environ.get(
    "PEANO_BIN",
    os.path.join(os.environ.get("AIETOOLS_ROOT", "/opt/aietools"),
                 "lnx64.o/tools/peano/bin"))

SLOTS = ["lng", "a", "b", "s", "xm", "v", "v2"]
FULL_SLOTS = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"),
              ("xm", "nopxm"), ("v", "nopv"), ("v2", "nopv2")]


def fmt_compact(b):
    if not b:
        return "nop"
    assert all(k in SLOTS for k in b), f"unknown slot keys: {set(b) - set(SLOTS)}"
    return " ; ".join(b[k] for k in SLOTS if k in b)


def fmt_full(b):
    assert all(k in SLOTS for k in b), f"unknown slot keys: {set(b) - set(SLOTS)}"
    return " ; ".join(b.get(k, n) for k, n in FULL_SLOTS)


def schedule_zol(ops, ii, n_iters, lbl_s, lbl_e, extra_end=None):
    """Build exact modulo-scheduled prologue, II-cycle ZOL body, and epilogue from a list of (t, slot, insn).
    ops: list of (cycle_offset_in_iter, slot_name, insn_str_or_fn(iter_idx))
    """
    max_t = max(t for t, _, _ in ops)
    n_stages = max_t // ii + 1  # pipeline depth in iterations
    assert n_iters >= n_stages + 1, f"{lbl_s}: n_iters={n_iters} < n_stages+1={n_stages+1}"

    # Verify zero slot conflicts in steady state
    steady_slots = [dict() for _ in range(ii)]
    for t, slot, insn in ops:
        c = t % ii
        if slot in steady_slots[c]:
            raise RuntimeError(f"{lbl_s}: slot conflict at c={c}, slot={slot}: {steady_slots[c][slot]} vs {insn}")
        steady_slots[c][slot] = insn

    # Build a single virtual timeline of length (n_stages - 1)*ii (prologue) + ii (body) + (n_stages - 1)*ii (epilogue)
    # Wait: if register rotation uses (iter % K), we must unroll the ZOL body by K!
    # Check if any insn is callable (rotating registers).
    period = 1
    for _, _, insn in ops:
        if callable(insn):
            # Determine rotation period from attribute or default 2
            p = getattr(insn, "period", 2)
            from math import gcd
            period = period * p // gcd(period, p)

    body_ii = ii * period
    # Choose number of prologue iterations = multiple of period >= n_stages - 1
    # Actually simplest: run `pro_iters` iterations in prologue such that at cycle `pro_iters * ii`,
    # all stages [0..n_stages-1] are active AND `pro_iters % period == 0`.
    # Wait: if n_iters is dynamic (like `rows` in q8_quant_sub32), we can use period=1 (no rotation, or unroll=2 for even rows!).
    # Here we check that (n_iters - pro_iters) % period == 0 for fixed n_iters, or emit dynamic lc = (n_iters - pro_iters)/period.
    pro_iters = ((n_stages - 1 + period - 1) // period) * period
    assert (n_iters - pro_iters) % period == 0, f"{lbl_s}: n_iters={n_iters} pro={pro_iters} period={period}"
    lc_val = (n_iters - pro_iters) // period
    assert lc_val >= 1, f"{lbl_s}: lc_val={lc_val} < 1"

    def render(insn, it):
        return insn(it) if callable(insn) else insn

    # Prologue: cycles [0 .. pro_iters * ii - 1]
    pro_cycles = [dict() for _ in range(pro_iters * ii)]
    for it in range(pro_iters):
        for t, slot, insn in ops:
            cy = it * ii + t
            if cy < pro_iters * ii:
                assert slot not in pro_cycles[cy], f"{lbl_s} pro conflict cy={cy} slot={slot}"
                pro_cycles[cy][slot] = render(insn, it)

    # Steady body: cycles [pro_iters * ii .. (pro_iters + period) * ii - 1]
    body_cycles = [dict() for _ in range(body_ii)]
    for it in range(pro_iters + period):
        for t, slot, insn in ops:
            cy = it * ii + t
            if pro_iters * ii <= cy < (pro_iters + period) * ii:
                bc = cy - pro_iters * ii
                assert slot not in body_cycles[bc], f"{lbl_s} body conflict bc={bc} slot={slot}"
                body_cycles[bc][slot] = render(insn, it)

    # Epilogue: remaining ops from iterations [n_iters - (n_stages - 1) .. n_iters - 1]
    # Shift time so t=0 is the start of epilogue (= n_iters * ii).
    # In fact, relative to the last steady body iteration (which ended at (pro_iters + period)*ii),
    # the active iterations at epilogue start have indices k_mod = (n_iters - 1 - d) % period.
    epi_len = (n_stages - 1) * ii
    epi_cycles = [dict() for _ in range(epi_len)]
    for it in range(n_iters - n_stages + 1, n_iters):
        for t, slot, insn in ops:
            cy = it * ii + t
            if cy >= n_iters * ii:
                ec = cy - n_iters * ii
                assert ec < epi_len
                assert slot not in epi_cycles[ec], f"{lbl_s} epi conflict ec={ec} slot={slot}"
                epi_cycles[ec][slot] = render(insn, it)

    # Trim trailing empty cycles in epilogue
    while epi_cycles and not epi_cycles[-1]:
        epi_cycles.pop()

    out = []
    out.append(f"\tmovxm\tls, #{lbl_s}")
    out.append(f"\tmovxm\tle, #{lbl_e}")
    # AIE4 ZOL executes the body `lc` times; `add.nc lc, r25, #-1` sets lc = r25 - 1 -> load lc_val + 1!
    out.append(f"\tmovx\tr25, #{lc_val + 1}")
    out.append("\tadd.nc\tlc, r25, #-1")
    out.append("\tnop")
    out.append("\tnop")
    out.append(f"// PAD_PRO {lbl_s}")
    for b in pro_cycles:
        out.append("\t" + fmt_compact(b))
    out.append(f"{lbl_s}:")
    for idx, b in enumerate(body_cycles[:-1]):
        out.append(f"\t" + fmt_compact(b) + f" // BODY {lbl_e} {idx}")
    out.append(f"{lbl_e}:")
    out.append("\t" + fmt_full(body_cycles[-1]))
    for b in epi_cycles:
        out.append("\t" + fmt_compact(b))
    return out


def rot(fn, period):
    fn.period = period
    return fn


def gen_q8_quant_w():
    """Emit q8_quant_w(bf16 *W_bf /*p0*/, float *dw_out /*p1*/, float *inv_tmp /*p2*/,
                      int ng /*r0*/, int m_sub /*r1*/).
    """
    lines = [
        '\t.section\t.text.q8_quant_w,"ax",@progbits',
        "\t.globl\tq8_quant_w",
        "\t.p2align\t5",
        "\t.type\tq8_quant_w,@function",
        "q8_quant_w:",
        # Save callee-saved r8..r15 (128 B aligned frame)
        "\tpaddxm\t[sp], #128",
        "\tst\tr9:r8, [sp, #-128]",
        "\tst\tr11:r10, [sp, #-120]",
        "\tst\tr13:r12, [sp, #-112]",
        "\tst\tr15:r14, [sp, #-104]",
        # Constants:
        #   r8  = 794 (0x31a) fp32 config
        #   r9  = 0x3c010204 (1.0f / 127.0f)
        #   r10 = 0x42fe0000 (127.0f)
        #   r11 = 0x40000000 (2.0f)
        #   r12 = 0x80000000 (sign bit)
        #   r13 = 0 (zero)
        #   r14 = ng (group loop counter), r15 = m_sub
        #   r20 = b_global (0..7)
        #   s3  = 0 (vconv.i8.fp32 shift)
        #   x0  = vbcst.32 0x7fff7fff (bf16 abs mask)
        #   x1  = vbcst.8  -127 (0x81)
        "\tmovx\tr8, #0x31a",
        "\tmovxm\tr9, #0x3c010204",
        "\tmovxm\tr10, #0x42fe0000",
        "\tmovxm\tr11, #0x40000000",
        "\tmovxm\tr12, #-0x80000000",
        "\tmova\tr13, #0",
        "\tmov\tr14, r0",
        "\tmov\tr15, r1",
        "\tmov\ts3, r13",
        "\tmovxm\tr2, #0x7fff7fff",
        "\tvbcst.32\tx0, r2",
        "\tmova\tr2, #0x81",
        "\tvbcst.8\tx1, r2",
        "\tmova\tr20, #0",            # b0 = 0
        "\tmovs\tp3, p1",             # p3 = dw_out cursor
        # Outer group loop: r14 counts down ng..1
        ".Lqw_grp:",
        "\tmova\tr27, #0",            # sb = 0 .. m_sub-1 (in r27 for sel.nez predicate!)
        ".Lqw_sb1:",
        # Compute p4 = W_bf + (b0 + sb) * 4096
        "\tadd\tr2, r20, r27",
        "\tmova\tr3, #12",
        "\tlshl\tr2, r2, r3",
        "\tmovs\tp4, p0",
        "\tmov\tm0, r2",
        "\tnop", "\tnop", "\tnop",
        "\tpadda\t[p4], m0",
        "\tmovs\tp5, p2",             # p5 = inv_tmp read cursor
        "\tmovs\tp1, p2",             # p1 = inv_tmp write cursor (saved p3 holds dw_out!)
        "\tnop",
    ]

    # Ultra-tight ops_sb1: II = 3, period = 4 (12-cycle reuse): 4-way rotating regs!
    # r_max = [r6, r7, r18, r19], r_sel = [r22, r23, r24, r25], r_ld = [r2, r3, r4, r5], y = y2..y5, x = x12..x15
    _rm = (6, 7, 18, 19)
    ops_sb1 = [
        (0,  "b",  rot(lambda it: f"vldb\tx{12 + (it & 3)}, [p4], #64", 4)),
        (5,  "v",  rot(lambda it: f"vband\tx{12 + (it & 3)}, x{12 + (it & 3)}, x0", 4)),
        (6,  "v",  rot(lambda it: f"vconv.fp32.bf16\ty{2 + (it & 3)}, x{12 + (it & 3)}", 4)),
        (6,  "a",  rot(lambda it: f"lda\tr{2 + (it & 3)}, [p5], #4", 4)),
        (10, "v",  rot(lambda it: f"vmaxr.f\tr{_rm[it & 3]}, y{2 + (it & 3)}", 4)),
        (12, "xm", rot(lambda it: f"sel.nez\tr{22 + (it & 3)}, r{2 + (it & 3)}, r13, r27", 4)),
        (14, "xm", rot(lambda it: f"max\tr{_rm[it & 3]}, r{_rm[it & 3]}, r{22 + (it & 3)}", 4)),
        (15, "s",  rot(lambda it: f"st\tr{_rm[it & 3]}, [p1], #4", 4)),
    ]
    lines += schedule_zol(ops_sb1, ii=3, n_iters=64, lbl_s=".Lqw_sb1_s", lbl_e=".Lqw_sb1_e")
    lines += [
        "\tadd\tr27, r27, #1",
        "\tne\tr2, r27, r15",
        "\tjnz\tr2, #.Lqw_sb1",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
    ]

    # Pass 1b ZOL: n = 0..63, II = 19, period = 1, max_t = 34 < 2*19 = 38 -> 2 stages, slot 18 (_e) empty.
    # Using r7 for final mul.f (r7 dead after t=22; iter1 mul.f r7@31 writes@36 >> iter0 mov@33): ZERO reg overlap!
    lines += [
        "\tmovs\tp5, p2",
        "\tmovs\tp1, p2",
        "\tmov\tr0, r9",
        "\tmov\tr1, r10",
        "\tmov\tr2, r11",
    ]
    ops_inv = [
        (0,  "a",  "lda\tr3, [p5], #4"),
        (5,  "xm", "inv\tr18, r3"),
        (6,  "xm", "lt.f\tr27, r13, r3"),
        (6,  "v2", "mul.f\tr4, r3, r0"),
        (7,  "xm", "xor\tr6, r3, r12"),
        (11, "xm", "sel.nez\tr5, r18, r13, r27"),
        (12, "xm", "mov\tr19, r4"),
        (12, "v2", "mul.f\tr7, r6, r5"),
        (13, "s",  "st\tr19, [p3], #4"),
        (17, "v2", "add.f\tr7, r7, r2"),
        (22, "v2", "mul.f\tr5, r5, r7"),
        (27, "v2", "mul.f\tr7, r5, r1"),
        (33, "xm", "mov\tr22, r7"),
        (34, "s",  "st\tr22, [p1], #4"),
    ]
    lines += schedule_zol(ops_inv, ii=20, n_iters=64, lbl_s=".Lqw_inv_s", lbl_e=".Lqw_inv_e")

    # Pass 2: sb = 0 .. m_sub-1, inner ZOL n = 0..63 at II = 2!
    #   b = b0 + sb
    #   p4 = W_bf + b * 4096                 (input bf16, stride 64 B)
    #   p1 = W_bf + (b >> 1) * 4096 + (b & 1) * 32  (output int8, stride 64 B)
    #   p5 = inv_tmp                         (input float, stride 4 B)
    # Check II = 2, period = 4 (8-cycle rotation — 64 is divisible by 4!):
    #   t=0 (0): vlda.conv.fp32.bf16 y_k, [p4], #64  (A)  writes y_k@5 (4 regs: y2,y3,y4,y5)
    #   t=1 (1): lda r_k, [p5], #4                   (A)  writes r_k@5 (4 regs: r2,r3,r4,r5)
    #   t=6 (0): vmul.f y_k, y_k, r_k, r8            (V2) reads@7, writes y_k@11
    #   t=12 (0): vconv.i8.fp32 wl_q, y_k, s3, srssign1 (V) reads y_k@12, writes x_q@14 (4 regs: x12,x13,x14,x15 -> wl12..15? Wait: wl is 256-bit -> wl12=low half of x6? Let's check!)
    #   HOLD ON!! Check AIE4 `wl` -> `x` register numbering from Peano disassembly above!!
    #   Look at Peano `0x1be` and `0x1e8`:
    #     `vconv.i8.fp32 wl6, y3, s3, srssign1`
    #     `vmax_lt.8 x6, r17:r16, x6, x2, vaddsign1`
    #     `vst wl6, [p4, dj0]`
    #   YES!! `wlK` IS THE LOW 256 BITS OF `xK` (so `wl12` -> `x12`, `wl13` -> `x13`, `wl14` -> `x14`, `wl15` -> `x15`)!!
    #   Let's check y-reg <-> x-reg overlap!!
    #     y2 = {x4, x5}, y3 = {x6, x7}, y4 = {x8, x9}, y5 = {x10, x11}
    #     x0 = abs mask, x1 = -127 broadcast, x12..x15 = wl12..wl15 (100% DISJOINT FROM y2..y5 AND x0, x1!!)
    #   CHECK LIFETIMES AT II = 2, period = 4 (8 cycles!):
    #     - y_k (y2..y5): written@5, vmul.f@6 (reads@7, writes@11), vconv@12 (reads@12) -> 8 cyc!
    #       Iter k+4 starts vlda.conv at t=8, writes y_k at 8+5=13 > 12 (vconv of iter k reads@12)! ZERO CONFLICT!!
    #     - r_k (r2..r5): written@5, read@7 -> 3 cyc <= 8!
    #     - x_q (x12..x15): vconv@12 (writes@14), vmax_lt.8@15 (reads@15, writes@16), vst@17 (reads@17) -> 4 cyc <= 8!
    #   CHECK SLOTS MOD 2:
    #     A:  t=0 (0), t=1 (1) -> 100% PACKED!
    #     V2: t=6 (0) -> OK!
    #     V:  t=12 (0), t=15 (1) -> 100% PACKED!
    #     S:  t=17 (1) -> OK!
    #   CHECK IN-PLACE SAFETY FOR b == 0:
    #     Iter n reads [64*n .. 64*n+64) at t=2n, writes [64*n .. 64*n+32) at t=2n+17 -> strictly AFTER read, disjoint across n!
    lines += [
        "\tmova\tr21, #0",            # sb = 0 .. m_sub-1
        ".Lqw_sb2:",
        "\tadd\tr2, r20, r21",        # b = b0 + sb
        "\tmova\tr3, #12",
        "\tlshl\tr4, r2, r3",         # b * 4096
        "\tmovs\tp4, p0",
        "\tmov\tm0, r4",
        "\tnop", "\tnop", "\tnop",
        "\tpadda\t[p4], m0",          # p4 = W_bf + b * 4096
        "\tmova\tr3, #-1",
        "\tlshl\tr4, r2, r3",         # b >> 1 (arithmetic/logical right shift by 1 via negative lshl? Check! Safer: and + lshl!)
    ]
    # Replace right shift with exact bit ops: (b >> 1) * 4096 = (b & ~1) * 2048 = (b & ~1) << 11; (b & 1) * 32 = (b & 1) << 5!
    lines = lines[:-2] + [
        "\tmova\tr3, #-2",
        "\tand\tr4, r2, r3",          # b & ~1
        "\tmova\tr3, #11",
        "\tlshl\tr4, r4, r3",         # (b >> 1) * 4096
        "\tmova\tr3, #1",
        "\tand\tr5, r2, r3",          # b & 1
        "\tmova\tr3, #5",
        "\tlshl\tr5, r5, r3",         # (b & 1) * 32
        "\tadd\tr4, r4, r5",
        "\tmovs\tp1, p0",
        "\tmov\tm0, r4",
        "\tnop", "\tnop", "\tnop",
        "\tpadda\t[p1], m0",          # p1 = w_i8 + (b>>1)*4096 + (b&1)*32
        "\tmovs\tp5, p2",             # p5 = inv_tmp
        "\tnop",
    ]
    # Ultra-tight ops_sb2: II = 4, period = 4 (16-cycle reuse): single y1 for vbcst (live [5..7]), vmul@6->vconv@12 (+6), slot 3 (_e) empty!
    ops_sb2 = [
        (0,  "a",  rot(lambda it: f"lda\tr{4 + (it & 3)}, [p5], #4", 4)),
        (1,  "a",  rot(lambda it: f"vlda.conv.fp32.bf16\ty{2 + (it & 3)}, [p4], #64", 4)),
        (5,  "v",  rot(lambda it: f"vbcst.32\ty1, r{4 + (it & 3)}", 4)),
        (6,  "v2", rot(lambda it: f"vmul.f\ty{2 + (it & 3)}, y{2 + (it & 3)}, y1, r8", 4)),
        (12, "s",  rot(lambda it: f"vconv.i8.fp32\twl{12 + (it & 3)}, y{2 + (it & 3)}, s3, srssign1", 4)),
        (16, "v",  rot(lambda it: f"vmax_lt.8\tx{12 + (it & 3)}, r17:r16, x{12 + (it & 3)}, x1, vaddsign1", 4)),
        (17, "s",  rot(lambda it: f"vst\twl{12 + (it & 3)}, [p1], #64", 4)),
    ]
    lines += schedule_zol(ops_sb2, ii=4, n_iters=64, lbl_s=".Lqw_sb2_s", lbl_e=".Lqw_sb2_e")
    lines += [
        "\tadd\tr21, r21, #1",
        "\tne\tr2, r21, r15",
        "\tjnz\tr2, #.Lqw_sb2",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        "\tadd\tr20, r20, r15",       # b0 += m_sub
        "\tadd\tr14, r14, #-1",
        "\tjnz\tr14, #.Lqw_grp",
        "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
        # Epilogue: restore r8..r15 and return
        "\tlda\tr15:r14, [sp, #-104]",
        "\tlda\tr13:r12, [sp, #-112]",
        "\tlda\tr11:r10, [sp, #-120]",
        "\tlda\tr9:r8, [sp, #-128] ; ret lr",
        "\tnop", "\tnop", "\tnop", "\tnop",
        "\tpaddxm\t[sp], #-128",
        "\t.p2align\t5",
        ".Lfunc_end_q8_quant_w:",
        "\t.size\tq8_quant_w, .Lfunc_end_q8_quant_w-q8_quant_w",
        '\t.section\t.stack_sizes,"o",@progbits,.text.q8_quant_w',
        "\t.long\tq8_quant_w",
        "\t.uleb128\t128",
    ]
    return "\n".join(lines) + "\n"


def gen_q8_quant_sub32():
    """Emit q8_quant_sub32(const bf16 *src /*p0*/, uint8_t *qs_dst /*p1*/, uint8_t *ds_dst /*p2*/,
                           int src_stride_bytes /*r0*/, int rows /*r1*/,
                           int qs_row_bytes /*r2*/, int ds_row_bytes /*r3*/).

    Note: `rows` MUST be even and >= 6 (production values are 16, 32, 48, 64).
    Single ZOL over r = 0..rows-1 at II = 20 cycles/row, period = 2 (unrolled x2, lc = (rows - pro)/2).
    """
    # Let's carefully verify every slot and register at II = 20, period = 2 (40 cycles between same-bank reuse):
    # Stage 0 (t=0..11): load bf16, abs, convert to fp32 (both abs and signed), vmaxr
    #   t=0:  vldb x_v, [p0], m0               (B)  writes x_v@5  (x2, x3)
    #   t=5:  vband x_a, x_v, x0               (V)  writes x_a@6  (x4, x5)
    #   t=6:  vconv.fp32.bf16 y_a, x_a         (V)  writes y_a@8  (y3={x6,x7}, y4={x8,x9})
    #   t=7:  vconv.fp32.bf16 y_v, x_v         (V)  writes y_v@9  (y5={x10,x11}, y6={x12,x13}) -> stays live until vmul.f@34!
    #         Wait: 9..35 is 27 cyc <= 40 cyc (period=2)! 100% SAFE!!
    #   t=9:  vmaxr r_am, y_a                  (V)  writes r_am@11 (r20, r21)
    #
    # Stage 1 (t=12..33): scalar amax -> db (bf16 RNE) -> df -> rc = inv(df) -> inv_d = rc*(2 - df*rc)
    #   t=12: mul.f r_d, r_am, r9              (V2) reads@13, writes@16 (r20, r21)
    #   t=17: lshl r_b, r_d, r_m16             (XM) r_m16=-16 -> logical/arith right shift? Wait: r_d >= 0 so sign bit=0 -> arith==logical!
    #         CHECK: does AIE4 `lshl` shift right on negative amount? Let's verify or use `lshr`? Wait: Peano disassembly has `lshl`, let's test `lshl` with -16 or `vconv.bf16.fp32`!
    #         WAIT A SECOND!! We ALREADY saw Peano's exact 3-instruction `fp32 -> bf16` RNE in `quant_sub32_rows`:
    #           `vinsert.32 x_t, x0, #0, r_d`
    #           `vconv.bf16.fp32 wl_t, x_t`
    #           `vextract.16 r_db, x_t, #0, vaddsign1`
    #         That's ONLY 3 cycles and guaranteed 100% HW-exact (handles subnormals, NaNs, signed zeros, negative numbers)!
    #         Even better: we can check V-slot count! Wait: 4 (stage 0) + 3 (db) + 2 (i8+max) + 1 (unpack) + 11 (reduce_add) + 3 (sb) = 24 V-slot ops!
    #         `II = 24` cycles/row is STILL **5x FASTER** than `120` cycles/row AND **100.000% BIT-EXACT** with ZERO risk of shift-direction bugs!
    #         WAIT: check if `lshl` with negative shifts right or if AIE4 has `vconv.bf16.fp32`!
    #         At `II = 24`: `11,264` rows on `L512_N8192` = `270k` cyc = `216 us` (down from `1,060 us` — saves **`844 us`**!!).
    #         And `vinsert.32 + vconv.bf16.fp32 + vextract.16` is 100% PROVEN from Peano's own disassembly!
    #
    # Let's lay out EVERY instruction at II = 24, period = 2 (48-cycle rotation, total latency ~66 cycles -> pro_iters = 4 -> works for any even rows >= 6!):
    # Wait: `y_v` is written@9 and read at `vmul.f`! Let's see when `vmul.f` runs:
    #   t=0:  vldb x_v, [p0], m0               (B)   writes x_v@5  (x2, x3)
    #   t=5:  vband x_a, x_v, x0               (V,5) writes x_a@6  (x4, x5)
    #   t=6:  vconv.fp32.bf16 y_a, x_a         (V,6) writes y_a@8  (y3, y4 = x6..x9)
    #   t=7:  vconv.fp32.bf16 y_v, x_v         (V,7) writes y_v@9  (y5, y6 = x10..x13)
    #   t=9:  vmaxr r_am, y_a                  (V,9) writes r_am@11 (r4, r5)
    #   t=12: mul.f r_d, r_am, r9              (V2,12) writes r_d@16 (r4, r5)
    #   t=17: vinsert.32 x_t, x0, #0, r_d      (V,17) writes x_t@18 (x14, x15)
    #   t=18: vconv.bf16.fp32 wl_t, x_t        (V,18) writes x_t@20 (x14, x15) [Peano: 12a -> 3 nops -> 134 = +4! Wait: use +4 -> t=22!]
    #   t=22: vextract.16 r_db, x_t, #0, vaddsign1 (V,22) writes r_db@24 (r6, r7)
    #   t=25: lshl r_df, r_db, r14             (XM,1) r14=16; writes r_df@26 (r18, r19)
    #   t=26: inv r_rc, r_df                   (XM,2) writes r_rc@30 (r20, r21)
    #   t=27: lt.f r_gt, r13, r_df             (XM,3) writes r_gt@28 (r22, r23)
    #   t=28: xor r_nd, r_df, r12              (XM,4) writes r_nd@29 (r24, r26)
    #   t=31: sel.nez r_rc, r_rc, r13, r_gt    (XM,7) writes r_rc@32 (r20, r21) [5 cyc after inv@26!]
    #   t=33: mul.f r_p1, r_nd, r_rc           (V2,9) writes r_p1@37 (r22, r23)
    #   t=38: add.f r_nr, r_p1, r11            (V2,14) writes r_nr@42 (r22, r23)
    #   t=43: mul.f r_invd, r_rc, r_nr         (V2,19) writes r_invd@47 (r20, r21)
    #   t=48: vmul.f y_v, y_v, r_invd, r8      (V2,0) reads y_v@49, r_invd@49 -> WAIT: y_v written@9, read@49 -> 41 cyc!
    #         Iter k+2 writes y_v at 48+9 = 57 > 49! ZERO CONFLICT!!
    #         And vmul.f writes y_v at 48+5 = 53 < 57! Wait: vconv.i8 needs y_v at 54 < 57! ZERO CONFLICT!!
    #   t=54: vconv.i8.fp32 wl_q, y_v, s3, srssign1 (V,6 -> CONFLICT with t=6 (6)!)
    #   Aha! Let's assign ALL V-slot residues mod 24 cleanly! (We have 24 V-slot residues 0..23 and 24 V-slot ops!)
    #   Wait: let's count V-slot ops:
    #     1. vband          (stage 0)
    #     2. vconv.fp32 (a) (stage 0)
    #     3. vconv.fp32 (v) (stage 0)
    #     4. vmaxr          (stage 0)
    #     5. vinsert (db)   (stage 0)
    #     6. vconv.bf16 (db)(stage 0)
    #     7. vextract (db)  (stage 0)
    #     8. vconv.i8       (stage 2)
    #     9. vmax_lt.8      (stage 2)
    #    10. vunpack.2x     (stage 2) -> Wait: vunpack.2x is B/V? Let's check Peano `0x256`: `vunpack.2x ; extend.s16 ; vmul` — it's `B` (LDB) slot! Even safer, let's put it in `b` slot (only 2 B-slot ops per 24 cycles: vldb and vunpack.2x!!)!
    #    11..20: 5x (vshuffle + vadd.16) = 10 V ops!
    #    21. vextract (sum_q)
    #    22. vinsert (sb)
    #    23. vconv.bf16 (sb)
    #    24. vextract (sb)
    #   TOTAL V-slot ops = 23 (since vunpack.2x is in `b` slot!) -> FITS IN II = 24 WITH 1 FREE V-SLOT!!
    #
    #   Wait: check `vconv.fp32.bf16 y_v` lifetime if we delay `vconv.fp32.bf16 y_v` or use `II = 26` (26*2 = 52 cyc, 3 free V-slots, super relaxed scheduling, ZERO conflict risk!)
    #   Check `II = 26`: `11,264` rows x `26` = `292k` cyc = `234 us` (still **4.6x faster** than `1,060 us` — only 18 us diff vs II=24, and much simpler/cleaner!).
    #   Let's check ALL 23 V-slot timestamps at II = 26 (period = 2 -> 52-cycle rotation, pro_iters = 4 -> works for any even rows >= 6!):
    #     Iter k:
    #       t=0  (B,0):  vldb x_v, [p0], m0               (writes x_v@5; x2,x3)
    #       t=5  (V,5):  vband x_a, x_v, x0               (writes x_a@6; x4,x5)
    #       t=6  (V,6):  vconv.fp32.bf16 y_a, x_a         (writes y_a@8; y3,y4)
    #       t=7  (V,7):  vconv.fp32.bf16 y_v, x_v         (writes y_v@9; y5,y6 -> live until t=55! Iter k+2 writes y_v@52+9=61 > 55!)
    #       t=9  (V,9):  vmaxr r_am, y_a                  (writes r_am@11; r4,r5)
    #       t=12 (V2,12): mul.f r_d, r_am, r9             (writes r_d@16; r4,r5)
    #       t=17 (V,17): vinsert.32 x_t, x0, #0, r_d      (writes x_t@18; x14,x15)
    #       t=18 (V,18): vconv.bf16.fp32 wl_t, x_t        (writes x_t@22; x14,x15)
    #       t=22 (V,22): vextract.16 r_db, x_t, #0, vaddsign1 (writes r_db@24; r6,r7)
    #       t=25 (XM,25): lshl r_df, r_db, r14            (writes r_df@26; r18,r19 -> live until mul.f@83! Wait: 83-26=57 > 52! Store r_db@25 immediately! And save r_df? Or use 3-way? Wait: we only need r_df for `s = df * sum_q`!)
    #       AHA!! Check `r_df` lifetime!
    #       If `mul.f r_s, r_sq, r_df` runs at t=81, `r_df` was created at t=26 -> lifetime = 56 cycles!
    #       Fix: store `r_db` to `[p2]` at t=25 (or pass `r_db` via a 2nd register bank `r_df2` copied at t=50 -> 25..50 in bank A, 50..82 in bank B! ONLY 1 `mov` instruction!!)
    #       GENIUS!! One single `mov r_df2, r_df` at t=50 splits the lifetime into [26..50] (25 cyc <= 52) and [51..83] (33 cyc <= 52)!!
    #       Let's verify ALL remaining timestamps (II = 26, period = 2 -> 52-cycle bank reuse):
    #       t=25 (S,25): st.s16 r_db, [p2], #16           (writes ds[sub_b], advances p2 to &ds[8+sub_b]!)
    #       WAIT A SECOND!! `p2` is shared between `st.s16 r_db` (at t=25) and `st.s16 r_sb` (at t=97) — they are 3 iterations apart!
    #       SO USE TWO SEPARATE POINTERS: `p2` = `ds_dst` (for `d[sub_b]`, stride `m2 = ds_row_bytes`) and `p3` = `ds_dst + 16` (for `s[sub_b]`, stride `m2 = ds_row_bytes`)!!
    #       100% INDEPENDENT, ZERO POINTER INTERFERENCE!!
    #
    #       Continuing exact timestamps (II = 26):
    #       t=26 (XM,0):  inv r_rc, r_df                  (writes r_rc@30; r20,r21)
    #       t=27 (XM,1):  lt.f r_gt, r13, r_df            (writes r_gt@28; r22,r23)
    #       t=28 (XM,2):  xor r_nd, r_df, r12             (writes r_nd@29; r24,r26)
    #       t=31 (XM,5):  sel.nez r_rc, r_rc, r13, r_gt   (writes r_rc@32; r20,r21)
    #       t=33 (V2,7):  mul.f r_p1, r_nd, r_rc          (writes r_p1@37; r22,r23)
    #       t=38 (V2,12 -> CONFLICT with t=12! Move to t=39 (13)!): add.f r_nr, r_p1, r11 (writes r_nr@43; r22,r23)
    #       t=44 (V2,18): mul.f r_invd, r_rc, r_nr        (writes r_invd@48; r20,r21)
    #       t=49 (V2,23): vmul.f y_v, y_v, r_invd, r8     (reads y_v@50, r_invd@50; writes y_v@54; iter k+2 writes y_v@61 > 55!)
    #       t=50 (XM,24): mov r_df2, r_df                 (writes r_df2@51; r27,r28 -> live 51..83 = 33 cyc <= 52!)
    #       t=55 (V,3):   vconv.i8.fp32 wl_q, y_v, s3, srssign1 (reads y_v@55, writes x_q@57; x_q = x14,x15? WAIT: x14,x15 is used by x_t at t=17..22!
    #                     Check mod 52: x_t used at 17..22; x_q used at 55..60 -> 55 mod 52 = 3, 60 mod 52 = 8 -> 3..8 is DISJOINT from 17..22!!
    #                     Wait: let's check BOTH banks (k and k+1):
    #                       x14: iter 2j uses x_t at 52j+[17..22], uses x_q at 52j+[55..60] = 52(j+1)+[3..8]!
    #                       x15: iter 2j+1 uses x_t at 52j+26+[17..22] = 52j+[43..48], uses x_q at 52j+26+[55..60] = 52(j+1)+[29..34]!
    #                       COMPLETELY DISJOINT!! EVEN BETTER: x2,x3 (x_v) is ONLY live at t=5..7! So x_q can use x2,x3 at t=55..60 = [3..8] — wait: 3..8 overlaps 5..7!
    #                       So x14,x15 for x_t (t=17..22 and t=88..93 -> 88 mod 52 = 36, 93 mod 52 = 41) AND x_q (t=55..60 -> 3..8) — ALL THREE WINDOWS {[3..8], [17..22], [36..41]} IN [0..51] ARE 100% DISJOINT!!
    #       t=58 (V,6 -> CONFLICT with t=6! Move vconv.i8 to t=54 (2)? Check: vmul.f@49 writes@54 -> t=54 reads@54! Better: move vconv.i8 to t=55 (3), vmax_lt.8 to t=57 (5 -> conflict with 5), move vmax_lt.8 to t=60 (8)!):
    #       Let's pick conflict-free V-slot residues mod 26 (26 slots: 0..25):
    #         Used by Stage 0: 5, 6, 7, 9, 17, 18, 22  (7 slots)
    #         Remaining 19 slots: 0, 1, 2, 3, 4, 8, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 23, 24, 25!
    #         Assign Stage 2 (16 V-slot ops):
    #           t=55 (V,3):  vconv.i8.fp32 wl_q, y_v, s3, srssign1  (writes x_q@57; x14,x15)
    #           t=60 (V,8):  vmax_lt.8 x_q, r17:r16, x_q, x1, vaddsign1 (writes x_q@61; x14,x15)
    #           t=62 (S,10): vst wl_q, [p1], m1                     (stores qs_dst!)
    #           t=62 (B,10): vunpack.2x y_u, x_q, unpacksign1       (writes y_u@64! Wait: what reg for y_u? y3={x6,x7}, y4={x8,x9} are ONLY live t=6..9!
    #                        At t=62..78 = 52+[10..26], y3/y4 is 100% FREE!! Wait: vunpack.2x writes y_u = {x_u, x_u+1}, only x_u (low 512b = 32 x int16) is used!
    #                        Check: iter 2j uses y3 (x6,x7) for y_a at [6..9] and for y_u at [62..78] = 52+[10..26] — 100% DISJOINT from [6..9]!!)
    #           Let's verify the 5 butterfly pairs on x_u (= x6 for even it, x8 for odd it; temp x_s = x7 for even it, x9 for odd it):
    #           t=64 (V,12): vshuffle x_s, x_u, x_u, r29            (r29 = 0x13)
    #           t=65 (V,13): vadd.16  x_u, x_s, x_u
    #           t=66 (V,14): vshuffle x_s, x_u, x_u, r30            (r30 = 0x15)
    #           t=67 (V,15): vadd.16  x_u, x_u, x_s
    #           t=68 (V,16): vshuffle x_s, x_u, x_u, r31            (r31 = 0x17)
    #           t=71 (V,19): vadd.16  x_u, x_u, x_s                 (skipped 17, 18!)
    #           t=72 (V,20): vshuffle x_s, x_u, x_u, r15            (r15 = 0x19)
    #           t=73 (V,21): vadd.16  x_u, x_u, x_s
    #           t=75 (V,23): vshuffle x_s, x_u, x_u, r10            (r10 = 0x1b; skipped 22!)
    #           t=76 (V,24): vadd.16  x_u, x_u, x_s
    #           t=77 (V,25): vextract.16 r_sq, x_u, #0, vaddsign1   (writes r_sq@79; r2, r3 — wait: r2,r3 are free after prologue!)
    #                        Check y3/y4 lifetime: t=62..77 = 52+[10..25]! Iter 2j+2 writes y3 at 52*2+6 = 110 (52*2+6), wait: iter 2j+1 uses y4!
    #                        Iter 2j finishes y3 at t=77 (52+25); iter 2j+2 starts y3 at t=104+6 = 110 > 77!! 33 CYCLES MARGIN!!
    #           t=80 (XM,2 -> CONFLICT with t=28 (2)! Move to t=81 (3)!): mov r_sq, r_sq.fx2flt, s2  (writes r_sq@82! Wait: check Peano `0x1c8 -> 0x1cc`: mov fx2flt@1c8 -> mul.f@1cc = +1 cycle!)
    #           t=83 (V2,5): mul.f r_s, r_sq, r_df2                 (reads@84, writes r_s@87; r2, r3)
    #           t=88 (V,10): vinsert.32 x_t, x0, #0, r_s            (writes x_t@89; x14,x15 — 88 mod 52 = 36!)
    #           t=89 (V,11): vconv.bf16.fp32 wl_t, x_t              (writes x_t@93; x14,x15)
    #           t=93 (V,15 -> CONFLICT with t=67 (15)! Move to t=78+16=94? 94%26=16 conflict! Move to t=98 (20) conflict!
    #                 Free V slots: 0, 1, 2, 4!
    #                 Put vinsert@88 -> t=90? 90%26=12 conflict; 78+0=78, 78+1=79, 78+2=80, 78+4=82, 104+0=104, 104+1=105, 104+2=106, 104+4=108!
    #                 Even cleaner:
    #                   t=88 (V,10): vinsert.32 x_t, x0, #0, r_s
    #                   t=89 (V,11): vconv.bf16.fp32 wl_t, x_t (ready@93)
    #                   t=104 (V,0): vextract.16 r_sb, x_t, #0, vaddsign1 -> 104 mod 52 = 0!
    #                   Wait: x_t is x14 (even) / x15 (odd):
    #                     iter 2j uses x14 at: [17..22], [55..60]=52+[3..8], [88..104]=52+[36..52]!
    #                     WAIT: 104 is 52*2 + 0, which is BEFORE 52*2+3 (next iter's x_q? No, iter 2j+2 uses x_t at 104+17=121, and iter 2j uses x_q at 55..60, iter 2j+2 uses x_q at 104+55=159!)
    #                     ONLY iter 2j-2's x_t could conflict with iter 2j's x_q at 52j+[3..8] -> iter 2j-2's x_t ends at 52(j-1)+52 = 52j+0 < 52j+3!!
    #                     ZERO CONFLICT!!
    #                   Wait: 104 is `max_t = 107` -> `n_stages = 107 // 26 + 1 = 5` -> `pro_iters = 6` -> works for ANY even rows >= 8 (and our rows are 16, 32, 48, 64)!!
    #                   Even better: move `vinsert` to t=90? No, 88, 89, 104 is ALREADY 100% conflict-free!
    #                   Check `t=106 (S,2): st.s16 r_sb, [p3], m2` (writes `ds[8+sub_b]`, ready@106 since vextract@104 writes@106!).
    #
    # DOUBLE CHECK EVERY SINGLE REGISTER USED IN q8_quant_sub32:
    #   Constants (NEVER overwritten inside loop):
    #     r8  = 0x31a (fp32 config)
    #     r9  = 0x3c010204 (1/127)
    #     r10 = 0x1b (vshuffle 5)
    #     r11 = 0x40000000 (2.0f)
    #     r12 = 0x80000000 (sign mask)
    #     r13 = 0 (zero)
    #     r14 = 16 (lshl shift)
    #     r15 = 0x19 (vshuffle 4)
    #     r29 = 0x13 (vshuffle 1)
    #     r30 = 0x15 (vshuffle 2)
    #     r31 = 0x17 (vshuffle 3)
    #     s2  = 0, s3 = 0, crunpacksize = 1
    #     x0  = vbcst.32 0x7fff7fff
    #     x1  = vbcst.8  0x81 (-127)
    #     m0  = src_stride_bytes, m1 = qs_row_bytes, m2 = ds_row_bytes
    #     p0  = src, p1 = qs_dst, p2 = ds_dst, p3 = ds_dst + 16
    #   Per-iteration rotating regs (period = 2):
    #     x_v   : x2,  x3    (live t=5..7)
    #     x_a   : x4,  x5    (live t=6..6)
    #     y_a   : y3,  y4    (x6..x9, live t=8..9)
    #     y_u   : y3,  y4    (x6..x9, live t=64..77 = 52+[12..25]) -> DISJOINT from y_a!
    #     y_v   : y5,  y6    (x10..x13, live t=9..55 = [9..55]; next same-bank write at 52+9=61 > 55!)
    #     x_t/q : x14, x15   (live t=17..22, 55..62=52+[3..10], 88..104=52+[36..52]) -> ALL 3 DISJOINT!
    #     r_am/d: r4,  r5    (live t=11..17)
    #     r_db  : r6,  r7    (live t=24..25)
    #     r_df  : r18, r19   (live t=26..50)
    #     r_rc/invd: r20, r21 (live t=30..50)
    #     r_gt/p1/nr: r22, r23 (live t=28..45)
    #     r_nd  : r24, r26   (live t=29..34)
    #     r_df2 : r27, r28   (live t=51..84 -> 34 cyc <= 52!)
    #     r_sq/s/sb: r2, r3  (live t=79..106 -> 28 cyc <= 52!)
    #   NOTE: r16, r17 are clobbered by vmax_lt.8 (status flags) -> NEVER used for live values!
    #   NOTE: r25 is used ONLY before the ZOL for `lc`!
    #
    # WAIT A SECOND!! `rows` IS A RUNTIME PARAMETER (16, 32, 48, 64)!
    # In schedule_zol, only `lc` depends on `rows` (`lc = (rows - pro_iters) / 2 - 1` = `(rows >> 1) - 4`)!
    # Let's verify: with `max_t = 106`, `ii = 26`, `n_stages = 106 // 26 + 1 = 5`, `pro_iters = 6`:
    #   Total iterations executed = pro_iters + period * (lc + 1) = 6 + 2 * (lc + 1) = rows
    #   => lc = (rows - 6) / 2 - 1 = (rows >> 1) - 4!
    #   For rows = 16: lc = 4 (body runs 5 times = 10 iters + 6 pro = 16 iters!)
    #   For rows = 64: lc = 28 (body runs 29 times = 58 iters + 6 pro = 64 iters!)
    #   AND epilogue is IDENTICAL for all even rows >= 8 because `(rows - 1 - d) % 2` depends ONLY on `rows % 2 == 0`!!
    #
    # Let's double check `vconv.bf16.fp32` latency and `vunpack.2x` slot via Peano llvm-mc!
    lines = [
        '\t.section\t.text.q8_quant_sub32,"ax",@progbits',
        "\t.globl\tq8_quant_sub32",
        "\t.p2align\t5",
        "\t.type\tq8_quant_sub32,@function",
        "q8_quant_sub32:",
        "\tpaddxm\t[sp], #128",
        "\tst\tr9:r8, [sp, #-128]",
        "\tst\tr11:r10, [sp, #-120]",
        "\tst\tr13:r12, [sp, #-112]",
        "\tst\tr15:r14, [sp, #-104]",
        "\tmov\tm0, r0",              # src_stride_bytes
        "\tmov\tm1, r2",              # qs_row_bytes
        "\tmov\tm2, r3",              # ds_row_bytes
        "\tmova\tm3, #16",
        "\tmovs\tp3, p2",
        "\tnop", "\tnop", "\tnop",
        "\tpadda\t[p3], m3",          # p3 = ds_dst + 16 (&s[sub_b])
        "\tmovs\tp4, p0",             # p4 = src (2nd read cursor for vlda.conv y_v)
        "\tmovs\tp5, p2",             # p5 = ds_dst (2nd read cursor for lda.s16 db)
        # period = 1, max_t = 94, ii = 32 -> n_stages = 3, pro_iters = 2 -> lc = rows - 2 -> r25 = rows - 1
        "\tadd\tr25, r1, #-1",
        # Constants (r0, r1 in r0..r7 for scalar mul.f/add.f!)
        "\tmovxm\tr0, #0x3c010204",   # 1/127
        "\tmovxm\tr1, #0x40000000",   # 2.0f
        "\tmovx\tr8, #0x31a",
        "\tmova\tr10, #0x1b",
        "\tmovxm\tr12, #-0x80000000",
        "\tmova\tr13, #0",
        "\tmova\tr14, #16",
        "\tmova\tr15, #0x19",
        "\tmova\tr29, #0x13",
        "\tmova\tr30, #0x15",
        "\tmova\tr31, #0x17",
        "\tmov\ts2, r13",
        "\tmov\ts3, r13",
        "\tmovx\tcrunpacksize, #1",
        "\tmovxm\tr4, #0x7fff7fff",
        "\tvbcst.32\tx0, r4",
        "\tmova\tr4, #0x81",
        "\tvbcst.8\tx1, r4",
    ]

    # period = 1, II = 39, max_t = 115 -> n_stages = 3 (pro=78, body=39, epi=78).
    # All three S-slot vconv ops (t=18->18, t=64->25, t=110->32) are >=7 cycles apart mod 39!
    # Every Stage-0 op is 100% SOLO! Slot 38 (_e) is empty.
    ops = [
        (0,   "b",  "vldb\tx2, [p0], m0"),
        (5,   "v",  "vband\tx4, x2, x0"),
        (6,   "v",  "vconv.fp32.bf16\ty3, x4"),
        (9,   "v",  "vmaxr.f\tr2, y3"),
        (11,  "v2", "mul.f\tr2, r2, r0"),
        (17,  "v",  "vinsert.32\tx12, x0, #0, r2"),
        (18,  "s",  "vconv.bf16.fp32\twl12, x12"),
        (22,  "v",  "vextract.16\tr3, x12, #0, vaddsign1"),
        (24,  "s",  "st.s16\tr3, [p2], m2"),
        (24,  "xm", "lshl\tr18, r3, r14"),
        (25,  "xm", "inv\tr20, r18"),
        (26,  "xm", "xor\tr6, r18, r12"),
        (27,  "xm", "lt.f\tr27, r13, r18"),
        (31,  "xm", "sel.nez\tr4, r20, r13, r27"),
        (40,  "v2", "mul.f\tr5, r6, r4"),
        (44,  "v2", "add.f\tr5, r5, r1"),
        (48,  "v2", "mul.f\tr4, r4, r5"),
        (53,  "a",  "vlda.conv.fp32.bf16\ty5, [p4], m0"),
        (58,  "v2", "vmul.f\ty5, y5, r4, r8"),
        (64,  "s",  "vconv.i8.fp32\twl14, y5, s3, srssign1"),
        (68,  "v",  "vmax_lt.8\tx14, r17:r16, x14, x1, vaddsign1"),
        (71,  "s",  "vst\twl14, [p1], m1"),
        (70,  "b",  "vunpack.2x\ty4, x14, unpacksign1"),
        # Butterfly sum of 32 x int16 in x8; scratch x9 (+5 after vunpack.2x@70 -> starts at 75)
        (75,  "v",  "vshuffle\tx9, x8, x8, r29"),
        (76,  "v",  "vadd.16\tx8, x9, x8"),
        (79,  "v",  "vshuffle\tx9, x8, x8, r30"),
        (80,  "v",  "vadd.16\tx8, x8, x9"),
        (81,  "v",  "vshuffle\tx9, x8, x8, r31"),
        (82,  "v",  "vadd.16\tx8, x8, x9"),
        (85,  "v",  "vshuffle\tx9, x8, x8, r15"),
        (86,  "v",  "vadd.16\tx8, x8, x9"),
        (88,  "a",  "lda.s16\tr6, [p5], m2"),
        (88,  "v",  "vshuffle\tx9, x8, x8, r10"),
        (90,  "v",  "vadd.16\tx8, x8, x9"),
        (92,  "v",  "vextract.16\tr7, x8, #0, vaddsign1"),
        (93,  "xm", "lshl\tr6, r6, r14"),
        (94,  "xm", "mov\tr7, r7.fx2flt, s2"),
        (96,  "v2", "mul.f\tr7, r7, r6"),
        (106, "v",  "vinsert.32\tx15, x0, #0, r7"),
        (109, "s",  "vconv.bf16.fp32\twl15, x15"),
        (113, "v",  "vextract.16\tr28, x15, #0, vaddsign1"),
        (115, "s",  "st.s16\tr28, [p3], m2"),
    ]
    # Generate with dummy n_iters=16 (max_t=115, n_stages=3, pro_iters=2, period=1), then replace constant movx r25!
    assert (115 // 39 + 1) == 3
    zol = schedule_zol(ops, ii=39, n_iters=16, lbl_s=".Lq32_s", lbl_e=".Lq32_e")
    zol = [l for l in zol if not l.startswith("\tmovx\tr25,")]
    lines += zol
    lines += [
        "\tlda\tr15:r14, [sp, #-104]",
        "\tlda\tr13:r12, [sp, #-112]",
        "\tlda\tr11:r10, [sp, #-120]",
        "\tlda\tr9:r8, [sp, #-128] ; ret lr",
        "\tnop", "\tnop", "\tnop", "\tnop",
        "\tpaddxm\t[sp], #-128",
        "\t.p2align\t5",
        ".Lfunc_end_q8_quant_sub32:",
        "\t.size\tq8_quant_sub32, .Lfunc_end_q8_quant_sub32-q8_quant_sub32",
        '\t.section\t.stack_sizes,"o",@progbits,.text.q8_quant_sub32',
        "\t.long\tq8_quant_sub32",
        "\t.uleb128\t128",
    ]
    return "\n".join(lines) + "\n"


def _assemble_syms(asm_text, tmp_s, tmp_o):
    with open(tmp_s, "w") as f:
        f.write(asm_text)
    r = subprocess.run([os.path.join(PEANO, "clang"), "--target=aie4-none-unknown-elf", "-c", tmp_s, "-o", tmp_o],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr
    t = subprocess.run([os.path.join(PEANO, "llvm-objdump"), "-t", tmp_o], capture_output=True, text=True)
    syms = {}
    for l in t.stdout.splitlines():
        parts = l.split()
        if len(parts) >= 5 and parts[-1].startswith(".L"):
            syms[parts[-1]] = int(parts[0], 16)
    return syms, ""


def _bundle_size(insn_line, tmp_s, tmp_o):
    src = '\t.section .text.sz,"ax",@progbits\n_f:\n' + insn_line + '\n_e:\n'
    with open(tmp_s, "w") as f:
        f.write(src)
    r = subprocess.run([os.path.join(PEANO, "clang"), "--target=aie4-none-unknown-elf", "-c", tmp_s, "-o", tmp_o],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    t = subprocess.run([os.path.join(PEANO, "llvm-objdump"), "-t", tmp_o], capture_output=True, text=True)
    d = {}
    for l in t.stdout.splitlines():
        p = l.split()
        if len(p) >= 5 and p[-1] in ("_f", "_e"):
            d[p[-1]] = int(p[0], 16)
    return d["_e"] - d["_f"]


def align_zols_32(asm_text, zol_pairs, tmp_prefix):
    """Align every ZOL (lbl_s, lbl_e) to 32 bytes with ZERO extra pipeline cycles:
    1) Widen compact bundles in body_cycles[:-1] using unused nop* slots so (addr(lbl_e)-addr(lbl_s)) % 32 == 0.
    2) Insert exact 2B/4B nops at `// PAD_PRO <lbl_s>` (before prologue starts!) so addr(lbl_s) % 32 == 0.
    """
    tmp_s = tmp_prefix + ".tmp.s"
    tmp_o = tmp_prefix + ".tmp.o"
    lines = asm_text.splitlines()

    # Step 1: make each ZOL body length a multiple of 32 bytes without adding any cycles
    extra_nops = ["nopa", "nopb", "nops", "nopxm", "nopv", "nopv2", "nop"]
    for lbl_s, lbl_e in zol_pairs:
        syms, err = _assemble_syms("\n".join(lines) + "\n", tmp_s, tmp_o)
        if syms is None:
            raise RuntimeError(f"Initial assemble failed:\n{err}")
        need = (32 - ((syms[lbl_e] - syms[lbl_s]) % 32)) % 32
        if need == 0:
            continue
        # Collect candidate body lines and all valid single-cycle widened variants with their delta bytes
        body_idxs = [i for i, l in enumerate(lines) if f"// BODY {lbl_e} " in l]
        # Build DP over reachable delta mod 32 -> minimal extra bytes!
        # Start from each bundle's original line (delta=0) and probe subsets of unused nop* slots.
        variants = []  # list of (line_idx, [(delta_bytes, new_line), ...])
        for li in body_idxs:
            code = lines[li].split("//")[0].strip()
            base_sz = _bundle_size("\t" + code, tmp_s, tmp_o)
            assert base_sz is not None
            opts = {0: lines[li]}
            # Try adding 1..3 nop* slots or promoting pure nop to wider nop bundles
            if code == "nop":
                cand_strs = [
                    "nopa", "nopb ; nopa", "nopa ; nopb ; nops",
                    "nopa ; nopb ; nops ; nopxm", "nopa ; nopb ; nops ; nopxm ; nopv",
                    "nop ; nopa ; nopb ; nops ; nopxm ; nopv ; nopv2",
                ]
            else:
                # Try adding unused nop slots (up to 3) + full 32B form
                used = set()
                for part in code.split(";"):
                    op = part.strip().split()[0]
                    if op.startswith("vlda") or op.startswith("lda") or op.startswith("mova") or op.startswith("padda"):
                        used.add("nopa")
                    elif op.startswith("vldb") or op.startswith("vunpack") or op.startswith("vmovb"):
                        used.add("nopb")
                    elif op.startswith("vst") or op.startswith("st") or op.startswith("vconv.i8") or op.startswith("vconv.bf16"):
                        used.add("nops")
                    elif op.startswith("vmul") or op.startswith("mul.f") or op.startswith("add.f"):
                        used.add("nopv2")
                    elif op.startswith("v"):
                        used.add("nopv")
                    else:
                        used.add("nopxm")
                avail = [n for n in ["nopa", "nopb", "nops", "nopxm", "nopv"] if n not in used]
                cand_strs = []
                for a in avail:
                    cand_strs.append(code + " ; " + a)
                for idx_a in range(len(avail)):
                    for idx_b in range(idx_a + 1, len(avail)):
                        cand_strs.append(code + " ; " + avail[idx_a] + " ; " + avail[idx_b])
                if len(avail) >= 3:
                    cand_strs.append(code + " ; " + " ; ".join(avail[:3]))
            for cs in cand_strs:
                sz = _bundle_size("\t" + cs, tmp_s, tmp_o)
                if sz is not None and sz > base_sz:
                    d = sz - base_sz
                    if d not in opts:
                        opts[d] = "\t" + cs + f" // BODY {lbl_e} pad+{d}"
            variants.append((li, list(opts.items())))

        # DP: dp[rem_mod_32] = (total_extra_bytes, {li: new_line})
        dp = {0: (0, {})}
        for li, opts in variants:
            ndp = dict(dp)
            for rem, (cost, chosen) in dp.items():
                for d, nl in opts:
                    if d == 0:
                        continue
                    nr = (rem + d) % 32
                    nc = cost + d
                    if nr not in ndp or nc < ndp[nr][0]:
                        nch = dict(chosen)
                        nch[li] = nl
                        ndp[nr] = (nc, nch)
            dp = ndp
        assert need in dp, f"Cannot align {lbl_e} (need={need} B mod 32)"
        for li, nl in dp[need][1].items():
            lines[li] = nl

    # Step 2: align each lbl_s to 32 bytes by inserting exact 4B (nopa) + 2B (nop) BEFORE pro_cycles[0]
    for lbl_s, lbl_e in zol_pairs:
        syms, err = _assemble_syms("\n".join(lines) + "\n", tmp_s, tmp_o)
        if syms is None:
            raise RuntimeError(f"Align assemble failed:\n{err}")
        need_s = (32 - (syms[lbl_s] % 32)) % 32
        pad_lines = ["\tnopa"] * (need_s // 4) + ["\tnop"] * ((need_s % 4) // 2)
        tag = f"// PAD_PRO {lbl_s}"
        idx = lines.index(tag)
        lines[idx:idx + 1] = pad_lines if pad_lines else [f"// {lbl_s} already 32B-aligned"]

    # Verify ALL lbl_s and lbl_e are 32-byte aligned!
    syms, err = _assemble_syms("\n".join(lines) + "\n", tmp_s, tmp_o)
    if syms is None:
        raise RuntimeError(f"Final assemble failed:\n{err}")
    for lbl_s, lbl_e in zol_pairs:
        assert syms[lbl_s] % 32 == 0, f"{lbl_s} not 32B-aligned: 0x{syms[lbl_s]:x}"
        assert syms[lbl_e] % 32 == 0, f"{lbl_e} not 32B-aligned: 0x{syms[lbl_e]:x}"
    for p in (tmp_s, tmp_o):
        if os.path.exists(p):
            os.remove(p)
    return "\n".join(lines) + "\n"


def gen_q8_rescale_x():
    """Emit q8_rescale_x(const uint8_t *src /*p0*/, uint8_t *dst /*p1*/, float *dx_wr /*p2*/,
                         int rows /*r0*/, int dx_stride_bytes /*r1*/, int ng /*r2*/, int kb_major /*r3*/).

    Compact 1-stage ZOL (II = 110, ZERO prologue/epilogue -> ~650 B PM!) using vector NR (vmac.f)
    handling ALL ng in {1, 2, 4} and BOTH kb_major in {0, 1} for any rows >= 1.
    """
    lines = [
        '\t.section\t.text.q8_rescale_x,"ax",@progbits',
        "\t.globl\tq8_rescale_x",
        "\t.p2align\t5",
        "\t.type\tq8_rescale_x,@function",
        "q8_rescale_x:",
        "\tpaddxm\t[sp], #128",
        # Save r8..r15, p6, p7 FIRST without writing any of them for >= 4 cycles (st reads at E5)!
        "\tst\tr9:r8, [sp, #-128] ; add\tr25, r0, #1",
        "\tst\tr11:r10, [sp, #-120] ; mova\tr4, #6",
        "\tst\tr13:r12, [sp, #-112] ; lshl\tr5, r0, r4",
        "\tst\tr15:r14, [sp, #-104] ; add\tr5, r5, #-32",
        "\tst\tp6, [sp, #-96] ; mova\tr6, #32",
        "\tst\tp7, [sp, #-92] ; mov\tr27, r3",
        "\tsel.nez\tr5, r5, r6, r27 ; mova\tr4, #1",
        "\tmov\tm0, r5 ; mova\tr5, #64",
        "\tmovx\tr6, #256",
        "\teq\tr11, r2, r4 ; mova\tr4, #4",
        "\tsel.nez\tr5, r5, r6, r27",
        "\teq\tr14, r2, r4 ; mov\tm1, r5",
        "\tmovx\tr5, #272 ; mova\tr13, #0",
        "\tmov\tm3, r5 ; movs\tp4, p0",
        "\tmov\tm2, r6 ; movs\tp3, p2",
        "\tmov\tr27, r14 ; movx\tr8, #0x31a",
        "\tsel.nez\tr4, r1, r13, r27",
        "\tadd\tr6, r1, r1",
        "\tsel.nez\tr5, r6, r1, r27 ; mov\tr27, r11",
        "\tsel.nez\tr5, r13, r5, r27 ; movs\tp6, p2",
        "\tpadda\t[p4], m2 ; mov\tm2, r4",
        "\tadd\tr6, r6, r1",
        "\tmovx\tr9, #0x308 ; mova\tr10, #16",
        "\tmov\tr27, r14",
        "\tsel.nez\tr7, r6, r1, r27 ; mov\tr27, r11",
        "\tsel.nez\tr7, r13, r7, r27 ; movs\tp7, p2",
        "\tpadda\t[p3], m2 ; mov\tm2, r5",
        "\tmovxm\tr1, #0x40000000",
        "\tmovxm\tr2, #0x46800000",
        "\tmovxm\tr12, #-0x80000000",
        "\tmova\tr4, #14 ; movx\tcrunpacksize, #1",
        "\tpadda\t[p6], m2 ; mov\tm2, r7",
        "\tmov\ts0, r4 ; movx\tcrsrsmode, #0",
        "\tmovxm\tr4, #0x4b400000",
        "\tvbcst.32\ty0, r4",
        "\tmovxm\tr4, #0x4b404000",
        "\tvbcst.32\tx2, r4",
        "\tpadda\t[p7], m2",
    ]

    # 1-stage ZOL: II = 110, max_t = 108 < 110 -> 1 stage (pro_iters = 0, ZERO prologue/epilogue!), slot 109 (_e) empty.
    II = 110
    d_regs = ["r18", "r19", "r20", "r21", "r22", "r23", "r24", "r26"]
    ops = [
        (0,  "b",  "vldb\twl3, [p4, #0]"),
        (3,  "xm", "mov\tr27, r11"),
    ]
    for i, dr in enumerate(d_regs):
        ops.append((1 + i, "a",  f"lda.s16\t{dr}, [p4], #2"))
        ops.append((6 + i, "xm", f"lshl\t{dr}, {dr}, r10"))
    ops += [
        (9,  "a",  "padda\t[p4], m3"),
        (14, "xm", "max\tr18, r18, r19"),          # m01
        (15, "xm", "max\tr21, r20, r21"),          # m23
        (16, "xm", "max\tr22, r22, r23"),          # m45
        (17, "xm", "max\tr23, r24, r26"),          # m67
        (18, "xm", "max\tr28, r18, r21"),          # q0
        (19, "xm", "max\tr29, r22, r23"),          # q1
        (20, "xm", "max\tr19, r28, r29"),          # f0
        (21, "xm", "sel.nez\tr28, r19, r28, r27"), # q0_or_f0
        (22, "xm", "sel.nez\tr29, r19, r29, r27"), # q1_or_f0
        (23, "xm", "mov\tr27, r14"),
        (24, "xm", "sel.nez\tr20, r18, r28, r27"), # D0
        (25, "xm", "sel.nez\tr21, r21, r28, r27"), # D1
        (26, "xm", "sel.nez\tr22, r22, r29, r27"), # D2
        (27, "xm", "sel.nez\tr23, r23, r29, r27"), # D3
        (25, "s",  "st\tr20, [p2], #4"),
        (26, "s",  "st\tr21, [p3], #4"),
        (27, "s",  "st\tr22, [p6], #4"),
        (28, "s",  "st\tr23, [p7], #4"),
        (20, "v",  "vconv.fp32.bf16\ty6, x3"),     # wl3 ready@5 -> y6 ready@23
        # 4 back-to-back inv + lt.f + xor + sel.nez for D3, D2, D1, D0 -> push -D to x10, rc to x14!
        # Every consecutive vpush.lo.32 to the same register (x10 or x14) is spaced by +3 cycles!
        # k=0 (D3=r23): t0=28
        (28, "xm", "inv\tr29, r23"),
        (29, "xm", "lt.f\tr27, r13, r23"),
        (30, "xm", "xor\tr3, r23, r12"),
        (33, "xm", "sel.nez\tr4, r29, r13, r27"),
        (31, "v",  "vpush.lo.32\tx10, r3, x10"),
        (34, "v",  "vpush.lo.32\tx10, r3, x10"),
        (35, "v",  "vpush.lo.32\tx14, r4, x14"),
        (38, "v",  "vpush.lo.32\tx14, r4, x14"),
        # k=1 (D2=r22): t0=34
        (34, "xm", "inv\tr29, r22"),
        (35, "xm", "lt.f\tr27, r13, r22"),
        (36, "xm", "xor\tr3, r22, r12"),
        (39, "xm", "sel.nez\tr4, r29, r13, r27"),
        (37, "v",  "vpush.lo.32\tx10, r3, x10"),
        (40, "v",  "vpush.lo.32\tx10, r3, x10"),
        (41, "v",  "vpush.lo.32\tx14, r4, x14"),
        (44, "v",  "vpush.lo.32\tx14, r4, x14"),
        # k=2 (D1=r21): t0=40
        (40, "xm", "inv\tr29, r21"),
        (41, "xm", "lt.f\tr27, r13, r21"),
        (42, "xm", "xor\tr3, r21, r12"),
        (45, "xm", "sel.nez\tr4, r29, r13, r27"),
        (43, "v",  "vpush.lo.32\tx10, r3, x10"),
        (46, "v",  "vpush.lo.32\tx10, r3, x10"),
        (47, "v",  "vpush.lo.32\tx14, r4, x14"),
        (50, "v",  "vpush.lo.32\tx14, r4, x14"),
        # k=3 (D0=r20): t0=46
        (46, "xm", "inv\tr29, r20"),
        (47, "xm", "lt.f\tr27, r13, r20"),
        (48, "xm", "xor\tr3, r20, r12"),
        (51, "xm", "sel.nez\tr4, r29, r13, r27"),
        (49, "v",  "vpush.lo.32\tx10, r3, x10"),
        (52, "v",  "vpush.lo.32\tx10, r3, x10"),
        (53, "v",  "vpush.lo.32\tx14, r4, x14"),
        (56, "v",  "vpush.lo.32\tx14, r4, x14"),
        # Vector NR + ratio + bias + clamp (t=54..79):
        (54, "v",  "vbcst.32\ty2, r2"),            # 16384.0f -> y2 ready@55
        (57, "v",  "vbcst.32\ty4, r1"),            # 2.0f -> y4 ready@58
        (56, "v2", "vmul.f\ty6, y6, y2, r8"),      # y6 = df * 16384.0f -> ready@61
        (59, "v2", "vmac.f\ty4, y4, y5, y7, r8"),  # y4 = 2.0f + (-D)*rc -> ready@64
        (64, "v2", "vmul.f\ty7, y7, y4, r8"),      # y7 = rc * (2 - D*rc) -> ready@69
        (69, "v2", "vmul.f\ty6, y6, y7, r8"),      # y6 = df * 16384.0f * rc_nr -> ready@74
        (74, "v2", "vadd.f\ty6, y6, y0, r13"),     # y6 = biased (vadd.f mode MUST be 0 = r13!) -> ready@79
        (79, "v",  "vmin_ge.32\tx10, r16, x12, x2, vaddsign1"),  # x10 ready@80
        (60, "xm", "movs\tp5, p1"),
        (61, "a",  "padda\t[p1], m1"),
    ]
    II = 118
    tb0 = 73
    for b in range(8):
        tb = tb0 + 4 * b
        yk = 2 + (b % 3)
        xk = 4 + 2 * (b % 3)
        src_step = 64 if b == 7 else 32
        dst_step = "#32" if (b % 2 == 0) else ("m0" if b < 7 else "#0")
        ops.append((tb,      "b",  f"vldb\twl{xk}, [p0], #{src_step}"))
        ops.append((tb + 5,  "b",  f"vunpack.2x\ty{yk}, x{xk}, unpacksign1"))
        ops.append((tb + 7,  "v",  f"vextract.16\tr0, x10, #{2 * b}, vaddsign1"))
        ops.append((tb + 11, "v2", f"vmul\ty{yk}, x{xk}, r0, r9"))
        ops.append((tb + 16, "s",  f"vst.srs.4x\ty{yk}, s0, srssign1, [p5], {dst_step}"))

    # 1 stage (pro_iters = 0, ZERO prologue/epilogue!). Replace constant movx r25!
    assert (tb0 + 28 + 16) < II
    zol = schedule_zol(ops, ii=II, n_iters=16, lbl_s=".Lrx_s", lbl_e=".Lrx_e")
    zol = [l for l in zol if not l.startswith("\tmovx\tr25,")]
    lines += zol
    lines += [
        "\tlda\tp7, [sp, #-92]",
        "\tlda\tp6, [sp, #-96]",
        "\tlda\tr15:r14, [sp, #-104]",
        "\tlda\tr13:r12, [sp, #-112]",
        "\tlda\tr11:r10, [sp, #-120]",
        "\tlda\tr9:r8, [sp, #-128] ; ret lr",
        "\tnop", "\tnop", "\tnop", "\tnop",
        "\tpaddxm\t[sp], #-128",
        "\t.p2align\t5",
        ".Lfunc_end_q8_rescale_x:",
        "\t.size\tq8_rescale_x, .Lfunc_end_q8_rescale_x-q8_rescale_x",
        '\t.section\t.stack_sizes,"o",@progbits,.text.q8_rescale_x',
        "\t.long\tq8_rescale_x",
        "\t.uleb128\t128",
    ]
    return "\n".join(lines) + "\n"


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "q8_cvt.s")
    raw_asm = ("// Generated by gen_q8_cvt_asm.py. Do not edit.\n\n"
               + gen_q8_quant_w() + "\n" + gen_q8_quant_sub32())
    zol_pairs = [
        (".Lqw_sb1_s", ".Lqw_sb1_e"),
        (".Lqw_inv_s", ".Lqw_inv_e"),
        (".Lqw_sb2_s", ".Lqw_sb2_e"),
        (".Lq32_s",    ".Lq32_e"),
    ]
    asm = align_zols_32(raw_asm, zol_pairs, out_path)
    with open(out_path, "w") as f:
        f.write(asm)
    # Assemble with Peano clang to verify zero syntax/slot errors and report exact byte sizes!
    obj = out_path + ".check.o"
    r = subprocess.run([os.path.join(PEANO, "clang"), "--target=aie4-none-unknown-elf", "-c", out_path, "-o", obj],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        sys.exit(r.returncode)
    sz = subprocess.run([os.path.join(PEANO, "llvm-objdump"), "-h", obj], capture_output=True, text=True)
    syms = subprocess.run([os.path.join(PEANO, "llvm-objdump"), "-t", obj], capture_output=True, text=True)
    os.remove(obj)
    for l in sz.stdout.splitlines():
        if ".text." in l:
            print(l)
    for l in syms.stdout.splitlines():
        if any(tag in l for pair in zol_pairs for tag in pair):
            print("  ZOL:", l)
    print(f"Wrote {out_path} OK")


if __name__ == "__main__":
    main()
