#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""gen_mm_xr_silu_asm.py - hand-scheduled AIE4 asm of the SiLU / sigmoid epilogue of mm.

    python3 gen_mm_xr_silu_asm.py [-o mm_xr_silu.s]

Function (C ABI):
    extern "C" void mm_xr_silu(const float *sums /*p0*/, bfloat16 *y /*p1*/, int batches /*r0*/, int is_sig /*r1*/);

Computes y = bf16(is_sig ? sigmoid(sums) : silu(sums)) for 3 * batches vectors of 32 fp32
(sums: 128 B/vec, y: 64 B/vec). Uses hardware vexp2.fp32 + 2 Newton steps for 1/(1 + exp(-|x|)),
branchless for SiLU vs sigmoid via vsel.32 on x_eff = is_sig ? 1.0f : x.

Schedule: 3 vectors per batch, II = 68 cycles (22.7 cycles / 32 floats; ~2.4 us / 64x64 tile,
~4-6x faster than Peano C, ~500 B in PM), zero prologue/epilogue, works for any batches >= 1.
"""
import argparse
import os


def build_batch():
    ops = []
    add = lambda cyc, slot, text: ops.append((cyc, slot, text))

    # 1. Load x0..2 into y0..2 (lands at 5+i)
    for i in range(3):
        add(0 + i, "A", f"vlda y{i}, [p0], #128")

    # 2. a_i = -log2e * x_i -> y3..5, b_i = +log2e * x_i -> y0..2
    # V -> M latency is +6 cycles on AIE4.
    for i in range(3):
        add(4 + i, "V", f"vmul.f y{3 + i}, y{i}, r2, r8")
    for i in range(3):
        add(7 + i, "V", f"vmul.f y{i}, y{i}, r3, r8")

    # 3. v_i = min(a_i, b_i) -> y0..2 (V->M: 7+i + 6 = 13+i)
    add(12, "M", "vbcst.32 y6, r7")  # exp2 bias (lands 13)
    for i in range(3):
        add(13 + i, "M", f"vmin_ge.fp32 y{i}, r16, y{3 + i}, y{i}")

    # 4. v_i + exp2_bias -> y0..2 (M->V: 13+i + 1 = 14+i; r9 = 0 is vadd.f config)
    for i in range(3):
        add(14 + i, "V", f"vadd.f y{i}, y{i}, y6, r9")

    # 5. e_i = vexp2.fp32(v_i) -> y3..5 (V->M: 14+i + 6 = 20+i)
    for i in range(3):
        add(20 + i, "M", f"vexp2.fp32 y{3 + i}, y{i}")

    # 6. d_i = e_i + 1.0f -> y0..2 (M->V: 20+i + 1 = 21+i)
    for i in range(3):
        add(21 + i, "V", f"vadd.f y{i}, y{3 + i}, r4, r9")

    # 7. Stash e_i in cmal3..5 (M->M: 20+i + 3 = 23+i)
    for i in range(3):
        add(23 + i, "M", f"vmov cmal{3 + i}, y{3 + i}")

    # 8. r_i = c0 - c1 * d_i -> y3..5 (V->V: 21+i + 4 = 25+i; y6 broadcast at 26 is +1 before 25+2=27, put at 26? No: 25 is V, put vbcst at 26->no, 25+0=25! Put vbcst at 25? Wait: cmal3..5 uses M at 23,24,25! So put vmsc at 26+i and vbcst at 26!)
    # Check: vbcst at 26 lands at 27; vmsc at 26 reads y6 (acc) at 26+2=28 >= 27!
    add(26, "M", "vbcst.32 y6, r21")  # 24/17 (lands 27)
    for i in range(3):
        add(26 + i, "V", f"vmsc.f y{3 + i}, y6, y{i}, r5, r8")

    # 9. Stash d_i in cmal0..2 (V->M: 21+i + 6 = 27+i)
    for i in range(3):
        add(27 + i, "M", f"vmov cmal{i}, y{i}")

    # 10. NR step 1: t_i = 2 - d_i * r_i (V->V: 26+i + 4 = 30+i; vbcst y6=2.0f at 30, lands 31 <= 30+2=32)
    add(30, "M", "vbcst.32 y6, r22")  # 2.0f (lands 31)
    for i in range(3):
        add(30 + i, "V", f"vmsc.f y{i}, y6, y{i}, y{3 + i}, r8")
    for i in range(3):
        add(34 + i, "V", f"vmul.f y{3 + i}, y{3 + i}, y{i}, r8")

    # 11. Restore d_i into y0..2 (36..38, after vmul at 34..36 reads y0..2 at 35..37; wait: y0 read at 35 -> vmov y0 at 36!)
    for i in range(3):
        add(36 + i, "M", f"vmov y{i}, cmal{i}")
    # NR step 2: V->V 34+i + 4 = 38+i
    for i in range(3):
        add(38 + i, "V", f"vmsc.f y{i}, y6, y{i}, y{3 + i}, r8")
    for i in range(3):
        add(42 + i, "V", f"vmul.f y{3 + i}, y{3 + i}, y{i}, r8")

    # 12. Restore e_i into y0..2 (after vmul at 42..44 reads y0..2 at 43..45 -> 45..47) and compute er_i = e_i * r_i -> y0..2
    for i in range(3):
        add(45 + i, "M", f"vmov y{i}, cmal{3 + i}")
    for i in range(3):
        add(46 + i, "V", f"vmul.f y{i}, y{i}, y{3 + i}, r8")  # er_i ready for M at 46+i + 6 = 52+i

    # 13. Reload x0->y7, x1->y0, x2->y1 with ZERO cmal roundtrip + vlt + vsel -> sig in y3..5
    add(47, "A", "vlda y7, [p4], #128")            # x0 -> y7 (lands 52)
    add(48, "M", "vbcst.32 y6, r6")                # 0.0f -> y6 (lands 49)
    add(52, "M", "vlt.fp32 r20, y7, y6")           # x0 < 0 (lands 53)
    add(53, "M", "vsel.32 y3, y3, y0, r20")        # sig0 -> y3 (reads y0=er0 at 53 >= 52; y0 free at 54)
    add(49, "A", "vlda y0, [p4], #128")            # x1 -> y0 (lands 54 > 53)
    add(54, "M", "vlt.fp32 r20, y0, y6")           # x1 < 0 (lands 55)
    add(55, "M", "vsel.32 y4, y4, y1, r20")        # sig1 -> y4 (reads y1=er1 at 55 >= 53; y1 free at 56)
    add(51, "A", "vlda y1, [p4], #128")            # x2 -> y1 (lands 56 > 55)
    add(56, "M", "vlt.fp32 r20, y1, y6")           # x2 < 0 (lands 57)
    add(57, "M", "vsel.32 y5, y5, y2, r20")        # sig2 -> y5 (reads y2=er2 at 57 >= 54)

    # 14. Branchless SiLU vs sigmoid: x_eff = is_sig ? 1.0f : x; out = x_eff * sig
    add(58, "M", "vbcst.32 y6, r4")                # 1.0f -> y6 (lands 59)
    add(59, "M", "vsel.32 y7, y7, y6, r23")        # x_eff0 -> y7 (lands 60)
    add(60, "M", "vsel.32 y0, y0, y6, r23")        # x_eff1 -> y0 (lands 61)
    add(61, "M", "vsel.32 y1, y1, y6, r23")        # x_eff2 -> y1 (lands 62)
    add(60, "V", "vmul.f y3, y7, y3, r8")          # out0 -> y3 (lands 65)
    add(61, "V", "vmul.f y4, y0, y4, r8")          # out1 -> y4 (lands 66)
    add(62, "V", "vmul.f y5, y1, y5, r8")          # out2 -> y5 (lands 67)

    # 15. Store 3x 32 bf16 (vst.conv +6 rule: next write to y3+i is at 68+9+i = 77+i >= 65+i+12!)
    add(65, "S", "vst.conv.bf16.fp32 y3, [p1], #64")
    add(66, "S", "vst.conv.bf16.fp32 y4, [p1], #64")
    add(67, "S", "vst.conv.bf16.fp32 y5, [p1], #64")
    return ops


def fmt_bundle(slots, full=True):
    if not full:
        parts = [slots[s] for s in ("A", "S", "M", "V") if s in slots]
        return "\t" + " ; ".join(parts) if parts else "\tnop"
    a = slots.get("A", "nopa")
    s = slots.get("S", "nops")
    m = slots.get("M", "nopm")
    v = slots.get("V", "nopv")
    return f"\tnop ; {a} ; nopb ; {s} ; nopx ; {m} ; {v} ; nopv2"


def emit_asm(out_path):
    ii = 68
    g = {}
    for cyc, slot, text in build_batch():
        assert (cyc, slot) not in g, f"Slot conflict at {cyc} {slot}"
        g.setdefault(cyc, {})[slot] = text

    lines = [
        "// Generated by gen_mm_xr_silu_asm.py. Do not edit.",
        "\t.text",
        "\t.section\t.text.mm_xr_silu,\"ax\",@progbits",
        "\t.globl\tmm_xr_silu",
        "\t.p2align\t5",
        "\t.type\tmm_xr_silu,@function",
        "mm_xr_silu:",
        "\tmovxm\tls, #mm_xr_silu_loop",
        "\tmovxm\tle, #mm_xr_silu_lend",
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tp4, p0",
        "\tmovxm\tr2, #0xbfb8aa3b",       # -log2(e)
        "\tmovxm\tr3, #0x3fb8aa3b",       # +log2(e)
        "\tmovxm\tr4, #0x3f800000",       # 1.0f
        "\tmovxm\tr5, #0x3ef0f0f1",       # 8/17
        "\tmova\tr6, #0",                 # 0.0f
        "\tmova\tr9, #0",                 # vadd.f config (must be in r8..r15)
        "\tmovxm\tr7, #0x445fc010",       # exp2 bias
        "\tmovxm\tr21, #0x3fb4b4b5",      # 24/17
        "\tmovxm\tr22, #0x40000000",      # 2.0f
        "\tsub\tr23, r6, r1",             # 0 if SiLU, -1 (0xffffffff) if sigmoid
        "\tmovx\tr8, #794",               # fp32 config
        "\tmov\tlc, r0",                  # batches iterations (batches >= 1)
        "\t.p2align\t5",
        "mm_xr_silu_loop:",
    ]
    for c in range(ii):
        lines.append(fmt_bundle(g.get(c, {}), full=False))
    lines.append("\t.p2align\t5")
    lines.append("mm_xr_silu_lend:")
    lines.append(fmt_bundle({}, full=True))
    lines += [
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        ".Lmm_xr_silu_end:",
        "\t.size\tmm_xr_silu, .Lmm_xr_silu_end-mm_xr_silu",
        "\t.section\t.stack_sizes,\"o\",@progbits,.text.mm_xr_silu",
        "\t.long\tmm_xr_silu",
        "\t.byte\t0",
        "",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}: II={ii} ({ii/3:.2f} cyc/vec), {len(lines)} lines")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", default=os.path.join(os.path.dirname(__file__), "mm_xr_silu.s"))
    emit_asm(ap.parse_args().o)
