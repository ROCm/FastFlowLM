#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Hand-scheduled AIE4 Q8_1 -> BF16 MMAC.f leaves for dqmm_q8_1 (q8_leaf.s, q8_leaf32.s, q8_leafs.s).

C ABI:
  extern "C" void q8_leaf(bfloat16 *dst_bf16 /*p0*/, const uint8_t *x /*p1*/, const bfloat16 *w /*p2*/,
                          int first /*r0*/, int store /*r1*/);
  extern "C" void q8_leaf32(bfloat16 *dst_bf16 /*p0*/, const uint8_t *x /*p1*/, const bfloat16 *w /*p2*/,
                            int first /*r0*/, int store /*r1*/);
  extern "C" void q8_leafs(bfloat16 *dst_bf16 /*p0*/, float *dst_acc /*p1*/,
                           const uint8_t *x0 /*p2*/, const uint8_t *x1 /*p3*/,
                           int chunks /*r0*/, int flags /*r1*/, int x_prod /*r2*/, int x_cons /*r3*/);

Layouts:
  x (Q8_1 in Core L1): [row ROWS][288 B = 256 B int8 qs | 16 B bf16 d[8] | 16 B bf16 s[8]] (32-B aligned).
  w (BF16 W):
    q8_leaf / q8_leaf32: L1 [kb 8][n 64][k 32] bf16 (32,768 B/chunk = 8 x 32 x 128 B).
    q8_leafs: streamed on SS0 (32 x 1024-bit reads per kb step, >= 2 cycles apart, never co-issued with slot a).
  q8_leaf / q8_leaf32:
    first != 0 zeroes dma/dmb on kb == 0; store != 0 writes ROWS x 64 bf16 RNE to dst_bf16.
    Accumulators dma0..31 (and dmb0..31 for ROWS == 64) stay live across calls when store == 0.
  q8_leafs flags:
    bit 0 = zero_acc, bit 1 = load_acc, bit 2 = store_acc (fp32), bit 3 = store_bf16.

Usage:
  python3 gen_leaf_q8_asm.py q8_leaf.s 64
  python3 gen_leaf_q8_asm.py q8_leaf32.s 32
  python3 gen_leaf_q8_asm.py q8_leafs.s wstream
"""
import functools
import os
import subprocess
import sys

PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", "/opt/aietools"),
                                                 "lnx64.o/tools/peano/bin"))

OUT_PATH = sys.argv[1]
ARG2 = sys.argv[2] if len(sys.argv) >= 3 else "64"
W_SS = ARG2 == "wstream"
ROWS = 64 if W_SS else int(ARG2)
assert ROWS in (64, 32)
NAME = "q8_leafs" if W_SS else ("q8_leaf" if ROWS == 64 else "q8_leaf32")


@functools.lru_cache(maxsize=None)
def legal_bundle(bundle_text: str) -> bool:
    src = f"/tmp/q8_bnd_{os.getpid()}.s"
    obj = f"/tmp/q8_bnd_{os.getpid()}.o"
    with open(src, "w") as f:
        f.write(f"\t.text\nf:\n\t{bundle_text}\n")
    ok = subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                        capture_output=True, text=True).returncode == 0
    for p in (src, obj):
        if os.path.exists(p):
            os.remove(p)
    return ok

# Conservative HW-verified latency windows (see gen_scales_asm.py, gen_mm_asm.py, SKILL.md):
#   vlda.ups.4x / vldb / vmovb -> lands +5; read by vextract [0,1] (gap >= 5), by vmul.f [1,2] (gap >= 6)
#   vextract.16 -> scalar r lands +2; read by lshl [0,0] (gap >= 2)
#   lshl -> scalar r lands +1; read by vmul.f scalar [0,2] (gap >= 2)
#   vmul.f (#796) -> y lands +5..6; read by vconv.bf16.fp32 [0,1] (gap >= 6)
#   vconv.bf16.fp32 -> x lands +4; read by mmac.f [0,2] (gap >= 5)
#   za insert -> vmov zb, za gap >= 6; vmov zb, za -> first mmac.f gap >= 7; vmov zb, za -> first next za insert gap >= 4


def build_step():
    """Schedule one kb compute step of ROWS rows after za has already been staged and drained (ZA_LOAD >= 8)."""
    ops = {}       # t -> {slot: text}
    reg_busy = {}  # reg_name -> list of (t_start, t_end, tag)

    def free(t, slot):
        return slot not in ops.get(t, {})

    def can_put(t, slot, text):
        if not free(t, slot):
            return False
        cand = dict(ops.get(t, {}))
        cand[slot] = text
        return legal_bundle(" ;\t".join(cand[s] for s in sorted(cand.keys())))

    def put(t, slot, text):
        assert can_put(t, slot, text), f"illegal or busy slot {slot} at {t}: {ops.get(t)} + {text}"
        ops.setdefault(t, {})[slot] = text

    def claim(reg, t0, t1, tag):
        for s0, s1, stag in reg_busy.get(reg, []):
            assert t1 < s0 or t0 > s1, f"reg {reg} hazard ({t0}..{t1} {tag}) vs ({s0}..{s1} {stag})"
        reg_busy.setdefault(reg, []).append((t0, t1, tag))

    # Commit staged za -> zb at t = 0; mmac.f allowed from t >= 7.
    put(0, "m", "vmov\tzb, za")

    # Disjoint AIE4 vector register partition across y0..y7 (x0..x15, wl0..wl15):
    #   y7:                 magic fp32 bias 0x4B010000 (8392704.0f) for exact int8 -> fp32
    #   y0, y4:             YQ  (vlda.ups.4x -> vadd #520)
    #   y1, y5:             YT  (vadd #520 -> vadd.f #2048)
    #   y2:                 YF  (vadd.f #2048 -> vmul.f #794)
    #   y3:                 YS  (vmul.f #794 -> vconv.bf16.fp32)
    #   wl12 (x12) [y6 lo]: DS  (vldb wl12 -> vextract.16)
    #   x13        [y6 hi]: XBF (vconv.bf16.fp32 -> mmac.f)
    DS_REGS = [("wl12", "x12")]
    YQ_REGS = ["y0", "y4"]
    YT_REGS = ["y1", "y5"]
    YF_REGS = ["y2"]
    YS_REGS = ["y3"]
    XBF_REGS = ["x13"]
    RS_REGS = ["r2", "r3", "r4", "r5", "r6", "r7"]

    last_td, last_tq, last_tm = -1, -1, 6
    fp_times, mul_times = [], []
    for r in range(ROWS):
        wl_d, x_d = DS_REGS[r % len(DS_REGS)]
        yq = YQ_REGS[r % len(YQ_REGS)]
        yt = YT_REGS[r % len(YT_REGS)]
        yf = YF_REGS[r % len(YF_REGS)]
        ys = YS_REGS[r % len(YS_REGS)]
        xbf = XBF_REGS[r % len(XBF_REGS)]
        rs = RS_REGS[r % len(RS_REGS)]

        op_d = f"vldb\t{wl_d}, [p3], m1"
        op_ex = f"vextract.16\t{rs}, {x_d}, r16, vaddsign1"
        op_sh = f"lshl\t{rs}, {rs}, r0"
        op_q = f"vlda.ups.4x\t{yq}, s0, upssign1, [p1], m1"
        op_v1 = f"vadd\t{yt}, y7, {yq}, r8"
        op_v2 = f"vadd.f\t{yf}, y7, {yt}, r11"
        op_v3 = f"vmul.f\t{ys}, {yf}, {rs}, r10"
        op_c = f"vconv.bf16.fp32\t{xbf}, {ys}"
        acc = f"dma{r}" if r < 32 else f"dmb{r - 32}"
        op_m = f"mmac.f\t{acc}, {acc}, {xbf}, zb, r9"

        td = max(0, last_td + 1)
        while not (can_put(td, "b", op_d) and all(td + 5 > s1 for _, s1, _ in reg_busy.get(x_d, []))):
            td += 1
        tex = max(td + 5, 1)
        while not (can_put(tex, "m", op_ex) and all(tex + 2 > s1 for _, s1, _ in reg_busy.get(rs, []))):
            tex += 1
        tsh = tex + 2
        while not can_put(tsh, "x", op_sh):
            tsh += 1
        tq = max(0, last_tq + 1)
        while not (can_put(tq, "a", op_q) and all(tq + 5 > s1 for _, s1, _ in reg_busy.get(yq, []))):
            tq += 1
        tv1 = tq + 6
        while not (can_put(tv1, "v", op_v1) and all(tv1 + 5 > s1 for _, s1, _ in reg_busy.get(yt, []))
                   and all(not (1 <= tv1 - tf <= 4) for tf in fp_times)):
            tv1 += 1
        tv2 = tv1 + 6
        while not (can_put(tv2, "v", op_v2) and all(tv2 + 5 > s1 for _, s1, _ in reg_busy.get(yf, []))
                   and all(not (1 <= tv2 - tm0 <= 2) for tm0 in mul_times)):
            tv2 += 1
        tv3 = max(tv2 + 6, tsh + 2)
        while not (can_put(tv3, "v", op_v3) and all(tv3 + 5 > s1 for _, s1, _ in reg_busy.get(ys, []))):
            tv3 += 1
        fp_times.extend([tv2, tv3])
        mul_times.append(tv3)
        tc = tv3 + 6
        while not (can_put(tc, "s", op_c) and all(tc + 4 > s1 for _, s1, _ in reg_busy.get(xbf, []))):
            tc += 1
        tm = max(tc + 5, 7, last_tm + 1)
        while not can_put(tm, "v2", op_m):
            tm += 1

        put(td, "b", op_d)
        put(tex, "m", op_ex)
        put(tsh, "x", op_sh)
        put(tq, "a", op_q)
        put(tv1, "v", op_v1)
        put(tv2, "v", op_v2)
        put(tv3, "v", op_v3)
        put(tc, "s", op_c)
        put(tm, "v2", op_m)

        claim(x_d, td + 5, tex + 1, f"d{r}")
        claim(rs, tex + 2, tv3 + 2, f"rs{r}")
        claim(yq, tq + 5, tv1 + 2, f"yq{r}")
        claim(yt, tv1 + 5, tv2 + 2, f"yt{r}")
        claim(yf, tv2 + 5, tv3 + 2, f"yf{r}")
        claim(ys, tv3 + 5, tc + 1, f"ys{r}")
        claim(xbf, tc + 4, tm + 2, f"xbf{r}")
        last_td, last_tq, last_tm = td, tq, tm

    tend = max(max(ops.keys()), last_tm + 7)
    lines = []
    for t in range(0, tend + 1):
        b = ops.get(t, {})
        lines.append("\t" + (" ;\t".join(b[s] for s in sorted(b.keys())) if b else "nop"))
    return lines, tend + 1


def emit_l1_leaf():
    step_body, cyc_body = build_step()
    out = [
        f"// Generated by gen_leaf_q8_asm.py ({NAME}, ROWS={ROWS}, body={cyc_body} cyc). Do not edit.",
        "\t.text",
        f"\t.section\t.text.{NAME},\"ax\",@progbits",
        f"\t.globl\t{NAME}",
        "\t.p2align\t5",
        f"\t.type\t{NAME},@function",
        f"{NAME}:",
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tr28, r10",
        "\tmov\tr29, r11",
        "\tmov\tr30, p6",
        "\tmov\tr31, p7",
        "\tmovs\tp6, p0",         # p6 = dst_bf16
        "\tmovs\tp7, p1",         # p7 = x + 32*kb cursor
        "\tmovs\tp5, p1",         # p5 = x + 256 (scale base)
        "\tmov\tr23, r1",         # r23 = store flag
        "\tmov\tr9, r0",          # r9 = first (1: zero_acc on kb==0, 0: accumulate)
        "\tmova\tr8, #520",       # integer vadd config
        "\tmova\tr10, #794",      # fp32 vmul.f config
        "\tmovxm\tr11, #2048",    # fp32 vsub config
        "\tmovxm\tr24, #0x4b01",
        "\tnop",
        "\tnop",
        "\tvbcst.16\tx12, r24",
        "\tnop",
        "\tnop",
        "\tvconv.fp32.bf16\ty7, x12", # magic bias 8392704.0f
        "\tmova\tr0, #16",        # shift #16 for bf16 -> fp32
        "\tmova\tm0, #32",        # 32-B sub-block step
        "\tmovxm\tm1, #288",      # Q8_1 row stride = 288 B
        "\tmovx\tcrintmmode, #2",
        "\tmovx\tcrupsmode, #0",
        "\tmovx\tcrrnd, #12",
        "\tmova\tr24, #0",
        "\tmov\ts0, r24",
        "\tpadda\t[p5], #256",
        "\tmova\tr16, #0",        # kb = 0..7
        "\tnop",
        "\tnop",
        "\tnop",
        f".L{NAME}_kb_loop:",
        "\tmovs\tp1, p7",
        "\tmovs\tp3, p5",
        "\tmovs\ti0, #0",
        "\tpadda\t[p7], m0",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    for _ in range(32):
        out.append("\tvldb\tza[i0++], [p2], #128")
    for _ in range(8):
        out.append("\tnop")
    out += step_body
    out += [
        "\tmova\tr9, #0",
        "\tadd\tr16, r16, #1",
        "\tmova\tr25, #8",
        "\tlt\tr19, r16, r25",
        f"\tjnz\tr19, #.L{NAME}_kb_loop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        f"\tjz\tr23, #.L{NAME}_done",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    for r in range(ROWS):
        acc = f"dma{r}" if r < 32 else f"dmb{r - 32}"
        out.append(f"\tvst.conv.bf16.fp32\t{acc}, [p6], #128")
        out.append("\tnop")
    out += [
        "\tnop",
        "\tnop",
        f".L{NAME}_done:",
        "\tmov\tp6, r30",
        "\tmov\tp7, r31",
        "\tret\tlr",
        "\tmov\tr8, r26",         # Delay Slot 5
        "\tmov\tr9, r27",         # Delay Slot 4
        "\tmov\tr10, r28",        # Delay Slot 3
        "\tmov\tr11, r29",        # Delay Slot 2
        "\tnop",                  # Delay Slot 1
        "\t.p2align\t5",
        f".L{NAME}_end:",
        f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
        f"\t.long\t{NAME}",
        "\t.byte\t0",
        "",
    ]
    return "\n".join(out), (cyc_body + 48,)


def emit_stream_leaf():
    step_body, cyc_body = build_step()
    out = [
        f"// Generated by gen_leaf_q8_asm.py ({NAME}, wstream, body={cyc_body} cyc). Do not edit.",
        "\t.text",
        f"\t.section\t.text.{NAME},\"ax\",@progbits",
        f"\t.globl\t{NAME}",
        "\t.p2align\t5",
        f"\t.type\t{NAME},@function",
        f"{NAME}:",
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tr28, r10",
        "\tmov\tr29, r11",
        "\tmov\tr30, p6",
        "\tmov\tr31, p7",
        "\tmovs\tp5, p0",         # p5 = dst_bf16
        "\tmovs\tp6, p1",         # p6 = dst_acc
        "\tmovs\tp0, p2",         # p0 = current x slot (x0)
        "\tmovs\tp2, p3",         # p2 = other x slot (x1)
        "\tmov\tr20, r0",         # r20 = chunks
        "\tmov\tr21, r1",         # r21 = flags (b0=zero, b1=load_acc, b2=store_acc, b3=store_bf16)
        "\tmov\tr22, r2",         # r22 = x_prod lock id
        "\tmov\tr23, r3",         # r23 = x_cons lock id
        "\tmova\tp4, #0",         # p4 = SS0 stream port 0
        "\tmova\tr8, #520",
        "\tmova\tr10, #794",
        "\tmovxm\tr11, #2048",
        "\tmovxm\tr24, #0x4b01",
        "\tnop",
        "\tnop",
        "\tvbcst.16\tx12, r24",
        "\tnop",
        "\tnop",
        "\tvconv.fp32.bf16\ty7, x12",
        "\tmova\tm0, #32",
        "\tmovxm\tm1, #288",
        "\tmovx\tcrintmmode, #2",
        "\tmovx\tcrupsmode, #0",
        "\tmovx\tcrrnd, #12",
        "\tmova\tr24, #0",
        "\tmov\ts0, r24",
        # Optional load_acc (flags & 2):
        "\tmova\tr25, #2",
        "\tand\tr19, r21, r25",
        f"\tjz\tr19, #.L{NAME}_after_load",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tmovs\tp7, p6",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    for r in range(64):
        pfx = "cma" if r < 32 else "cmb"
        idx = r if r < 32 else r - 32
        out.append(f"\tvlda\t{pfx}l{idx}, [p7], #128")
        out.append(f"\tvlda\t{pfx}h{idx}, [p7], #128")
    out += [
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        f".L{NAME}_after_load:",
        "\tmova\tr25, #1",
        "\tand\tr9, r21, r25",
        "\tmova\tr0, #16",
        f".L{NAME}_chunk_loop:",
        "\tmova\tr24, #-1",
        "\tacq\tr23, r24",
        "\tnop",
        "\tmovs\tp7, p0",         # p7 = current x slot cursor
        "\tmova\tr16, #0",        # kb = 0..7
        "\tnop",
        "\tnop",
        "\tnop",
        f".L{NAME}_kb_loop:",
        "\tmovs\tp1, p7",
        "\tmovs\tp3, p0",
        "\tmovs\ti0, #0",
        "\tpadda\t[p7], m0",
        "\tpadda\t[p3], #256",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    for kk in range(32):
        yw = f"y{4 + (kk % 3)}"
        out.append(f"\tvmovb\t{yw}, ss[p4]")
        if kk >= 3:
            yw_prev = f"y{4 + ((kk - 3) % 3)}"
            out.append(f"\tvmov\tza[i0++], {yw_prev}")
        else:
            out.append("\tnop")
    for kk in range(29, 32):
        out.append("\tnop")
        out.append(f"\tvmov\tza[i0++], y{4 + (kk % 3)}")
    for _ in range(8):
        out.append("\tnop")
    out += step_body
    out += [
        "\tmova\tr9, #0",
        "\tadd\tr16, r16, #1",
        "\tmova\tr25, #8",
        "\tlt\tr19, r16, r25",
        f"\tjnz\tr19, #.L{NAME}_kb_loop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tmovs\tp7, p0",
        "\tmova\tr24, #1",
        "\tadd\tr20, r20, #-1",
        "\trel\tr22, r24",
        f"\tjnz\tr20, #.L{NAME}_chunk_loop",
        "\tmovs\tp0, p2",         # ds 5
        "\tnop",                  # ds 4
        "\tmovs\tp2, p7",         # ds 3
        "\tnop",                  # ds 2
        "\tnop",                  # ds 1
        # Optional store_acc (flags & 4):
        "\tmova\tr25, #4",
        "\tand\tr19, r21, r25",
        f"\tjz\tr19, #.L{NAME}_after_sacc",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tmovs\tp7, p6",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    for r in range(64):
        pfx = "cma" if r < 32 else "cmb"
        idx = r if r < 32 else r - 32
        out.append(f"\tvst\t{pfx}l{idx}, [p7], #128")
        out.append(f"\tvst\t{pfx}h{idx}, [p7], #128")
    out += [
        "\tnop",
        "\tnop",
        f".L{NAME}_after_sacc:",
        # Optional store_bf16 (flags & 8):
        "\tmova\tr25, #8",
        "\tand\tr19, r21, r25",
        f"\tjz\tr19, #.L{NAME}_done",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    for r in range(64):
        acc = f"dma{r}" if r < 32 else f"dmb{r - 32}"
        out.append(f"\tvst.conv.bf16.fp32\t{acc}, [p5], #128")
        out.append("\tnop")
    out += [
        "\tnop",
        "\tnop",
        f".L{NAME}_done:",
        "\tmov\tp6, r30",
        "\tmov\tp7, r31",
        "\tret\tlr",
        "\tmov\tr8, r26",         # Delay Slot 5
        "\tmov\tr9, r27",         # Delay Slot 4
        "\tmov\tr10, r28",        # Delay Slot 3
        "\tmov\tr11, r29",        # Delay Slot 2
        "\tnop",                  # Delay Slot 1
        "\t.p2align\t5",
        f".L{NAME}_end:",
        f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
        f"\t.long\t{NAME}",
        "\t.byte\t0",
        "",
    ]
    return "\n".join(out), (cyc_body + 80,)


def main():
    text, info = emit_stream_leaf() if W_SS else emit_l1_leaf()
    with open(OUT_PATH, "w") as f:
        f.write(text)
    obj = f"/tmp/verify_{NAME}_{os.getpid()}.o"
    res = subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", OUT_PATH, "-o", obj],
                         capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        sys.exit(1)
    sz = subprocess.run([f"{PEANO}/llvm-size", obj], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    os.remove(obj)
    print(f"{NAME} -> {OUT_PATH} (step={info} cyc) | {sz}")


if __name__ == "__main__":
    main()

