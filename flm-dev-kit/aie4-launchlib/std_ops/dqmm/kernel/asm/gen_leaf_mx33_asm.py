#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Hand-scheduled AIE4 MX33 MMAC leaves for dqmm_mxint8 (mx_leaf.s, mx_leaf32.s, mx_leafs.s).

C ABI:
  extern "C" void mx_leaf(void *dst /*p0*/, const int8_t *x /*p1*/, const int8_t *w /*p2*/,
                          int chunks /*r0*/, int first /*r1*/, int load /*r2*/, int store /*r3*/);
  extern "C" void mx_leaf32(void *dst /*p0*/, const int8_t *x /*p1*/, const int8_t *w /*p2*/,
                            int chunks /*r0*/, int first /*r1*/, int load /*r2*/, int store /*r3*/);
  extern "C" void mx_leafs(bfloat16 *dst_bf16 /*p0*/, float *dst_acc /*p1*/,
                           const int8_t *x0 /*p2*/, const int8_t *x1 /*p3*/,
                           int chunks /*r0*/, int flags /*r1*/, int x_prod /*r2*/, int x_cons /*r3*/);

Layouts in Core L1:
  x (MX33):
    ROWS == 64: [chunk][kp 2][row 64][132 B] (16,896 B/chunk). Step k pops kp = k // 2 (64 pops + 2 fills = 8,448 B);
                odd k rewinds p1 by m5 = -8448 B before popping the second 64-k half of each 132-B pair.
    ROWS == 32: [kp 2][chunk 2][row 32][132 B] (16,896 B for 2 chunks). Step k pops 32 rows (32 pops + 1 fill = 4,224 B);
                odd k rewinds p1 by m5 = -4224 B; after k == 1, p1 jumps m0 = +4224 B over the twin chunk's kp=0 rows.
  w (internal mxi_za ebs8 staging): [chunk][step 4][n 64][72 B] (18,432 B/chunk, 128 pops + 16 fills), L1 or SS0 (wstream).
  mx_leaf store: 0 = keep sums in cma/cmb, 1 = store ROWS x 64 fp32 to dst, 2 = store 64 x 64 bf16 RNE to dst (ROWS == 64).
  mx_leafs flags: bit 0 = zero_acc, bit 1 = load_acc, bit 2 = store_acc, bit 3 = store_bf16.

Usage:
  python3 gen_leaf_mx33_asm.py mx_leaf.s 64
  python3 gen_leaf_mx33_asm.py mx_leaf32.s 32
  python3 gen_leaf_mx33_asm.py mx_leafs.s wstream
"""
import os
import subprocess
import sys

OUT_PATH = sys.argv[1]
ARG2 = sys.argv[2] if len(sys.argv) >= 3 else "64"
W_SS = ARG2 == "wstream"
ROWS = 64 if W_SS else int(ARG2)
assert ROWS in (64, 32)
LA, D, E, ZP, ZN = 6, 7, 2, 6, 1  # LA = 6: plain vlda.pop ebs32 lands 6 cycles after issue (HW verified)
NB, NP = 4, 32
REWIND = -ROWS * 132  # -8448 (ROWS 64) or -4224 (ROWS 32)
JUMP = 4224           # +4224 (ROWS 32: skip twin chunk's kp=0 rows after k == 1)

ops = {}


def put(t, slot, text):
    b = ops.setdefault(t, {})
    assert slot not in b, (t, slot, b, text)
    b[slot] = text


def free(t, slot):
    return slot not in ops.get(t, {})


def ab_ok(t, other):
    return (not W_SS) or free(t, other)


def need_w(n):
    return -(-(n + 1) // 8)   # 144 B ebs8 pop: 128 B + 16 B deficit; 128 B fill covers 8 pops


def need_x(j):
    return -(-(j + 1) // 32)  # 132 B ebs32 pop: 128 B + 4 B deficit; 128 B fill covers 32 pops


def sched(forb):
    global ops
    ops = {}
    NEG = -10**9
    T, V, lastB = {}, {}, {}
    ta = 0
    tb = -2 if W_SS else 0
    fb = 0
    w_src = "ss[p0, lf0, r24, srfifoa_wd]" if W_SS else "[p0, lf0, r24]"
    if W_SS:
        # Place W[0..3] first at period 106 on even cycles so X[k] overlaps W[k+1] on odd cycles (~455 cyc vs 569 cyc)!
        for k in range(NB):
            tb = max(tb, k * 106 - 2)
            for j in range(NP):
                n = k * NP + j
                while fb < need_w(n):
                    tb += 2
                    if tb % 2 != 0:
                        tb += 1
                    put(tb, "b", f"vldb.fill\t{w_src}")
                    fb += 1
                t = max(tb + 2, 4)
                if t % 2 != 0:
                    t += 1
                while not free(t - 3, "s"):
                    t += 2
                put(t - 3, "s", f"movs\ti{j % 4}, #{j}")
                put(t, "b", f"vldb.pop.ebs8\tmxi_za[i{j % 4}], {w_src}")
                tb = t
            lastB[k] = tb
    for k in range(NB):
        if not W_SS:
            for j in range(NP):
                n = k * NP + j
                while fb < need_w(n):
                    tb += 1
                    put(tb, "b", f"vldb.fill\t{w_src}")
                    fb += 1
                t = max(tb + 1, V.get(k - 1, NEG) + ZN, 3)
                while not free(t - 3, "s"):
                    t += 1
                put(t - 3, "s", f"movs\ti{j % 4}, #{j}")
                put(t, "b", f"vldb.pop.ebs8\tmxi_za[i{j % 4}], {w_src}")
                tb = t
            lastB[k] = tb
        tl = T.get(k * ROWS - 1) if k else None
        v = max(lastB[k] + ZP, (tl if tl is not None else NEG) + E, V.get(k - 1, NEG) + 1)
        if W_SS and k + 1 < NB:
            # Ensure V[k] happens before first pop of W[k+1] writes mxi_za (at k+1's first pop):
            first_next_pop = min(t for t, b in ops.items() if t > lastB[k] and "vldb.pop" in b.get("b", ""))
            assert v + ZN <= first_next_pop, (k, v, first_next_pop)
        while not free(v, "vm") or v in forb:
            v += 1
        put(v, "vm", "vmov\tmxi_zb, mxi_za")
        V[k] = v

        ta += 1
        while not ab_ok(ta, "b"):
            ta += 1
        put(ta, "a", "mova\tr25, #0")
        if k % 2 == 1:
            ta += 1
            while not ab_ok(ta, "b"):
                ta += 1
            put(ta, "a", "padda\t[p1], m5")
        ta += 1
        fx = 0
        tf = NEG
        for j in range(ROWS):
            while fx < need_x(j):
                ta += 1
                while not ab_ok(ta, "b"):
                    ta += 1
                put(ta, "a", "vlda.fill\t[p1, lf1, r25]")
                fx += 1
                tf = ta
            m = k * ROWS + j
            prev = T.get(m - 2) if m >= 2 else None
            t = max(ta + 1, tf + 1, (prev - 5) if prev is not None else NEG)
            while not ab_ok(t, "b"):
                t += 1
            put(t, "a", f"vlda.pop\tmxi_y{m % 2}, [p1, lf1, r25]")
            ta = t
            pm = T.get(m - 1) if m else None
            tm = max(t + LA, (pm + 1) if pm is not None else NEG)
            if j == 0:
                tm = max(tm, V[k] + D)
            acc = f"dma{j}" if j < 32 else f"dmb{j - 32}"
            cfg = "r8" if k == 0 else "r9"
            put(tm, "v", f"mmac.f\t{acc}, {acc}, mxi_x{2 * (m % 2) + k % 2}, mxi_zb, {cfg}")
            T[m] = tm
        if ROWS == 32 and k == 1:
            ta += 1
            put(ta, "a", "padda\t[p1], m0")
            ta += 1
        if k == 0:
            tz = T[ROWS - 1] + 4  # >= 3 cycles after last mmac.f using r8
            while not free(tz, "xr3"):
                tz += 1
            put(tz, "xr3", "movx\tr8, #776")
    # Verify zero a+b co-issue and >= 2-cycle spacing on SS0 when W_SS is set:
    if W_SS:
        b_times = sorted(t for t, b in ops.items() if "b" in b)
        assert len(b_times) == 144
        assert all(b_times[i + 1] - b_times[i] >= 2 for i in range(len(b_times) - 1)), b_times
        assert all("a" not in ops[t] for t in b_times)
    return T, V


sched(set())
t0, tend = min(ops), max(ops)
if not W_SS:
    sched({tend - 5})
    t0, tend = min(ops), max(ops)
R = tend - t0 + 1

NAME = "mx_leafs" if W_SS else ("mx_leaf" if ROWS == 64 else "mx_leaf32")
if W_SS:
    out = [
        f"// Generated by gen_leaf_mx33_asm.py ({NAME}, wstream + L1 X33, 1-chunk compute={R} cyc). Do not edit.",
        "\t.text",
        f"\t.section\t.text.{NAME},\"ax\",@progbits",
        f"\t.globl\t{NAME}",
        "\t.p2align\t5",
        f"\t.type\t{NAME},@function",
        f"{NAME}:",
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tr30, m5",
        "\tmov\tp5, p0",          # p5 = dst_bf16
        "\tnop",
        "\tmov\tp4, p1",          # p4 = dst_acc
        "\tnop",
        "\tmov\tp1, p2",          # p1 = x0 (current X slot; p3 already holds x1)
        "\tnop",
        "\tmov\tr20, r0",         # r20 = chunks
        "\tmov\tr16, r2",         # r16 = x_prod lock id
        "\tmov\tr17, r3",         # r17 = x_cons lock id
        "\tmova\tr22, #-1",
        "\tmova\tr23, #1",
        "\tand\tr18, r1, r23",    # r18 = flags & 1 (zero_acc)
        "\tmovx\tr8, #776",
        "\tmovx\tr9, #776",
        "\tadd\tr8, r8, r18",     # r8 = 777 if zero_acc else 776
        "\tmova\tr19, #2",
        "\tand\tr18, r1, r19",    # r18 = flags & 2 (load_acc)
        "\tmova\tr19, #4",
        "\tand\tr28, r1, r19",    # r28 = flags & 4 (store_acc)
        "\tmova\tr19, #8",
        "\tand\tr21, r1, r19",    # r21 = flags & 8 (store_bf16)
        "\tmova\tr19, #0",
        "\tmovxm\tr24, #0x400",
        "\tmovx\tr25, #0",
        "\tmovs\tp0, r19",        # p0 = 0 (SS0: W36)
        "\tmov\tsrfifoa_wd, r19",
        "\tjz\tr18, #.Lnoload",
    ] + ["\tnop"] * 5
    for l in range(64):
        nm, q = ("cma", l) if l < 32 else ("cmb", l - 32)
        out += [f"\tvlda\t{nm}h{q}, [p4, #0x80]", f"\tvlda\t{nm}l{q}, [p4], #0x100"]
    out += [
        "\tmovxm\tm5, #-16384",
        "\tnop",
        "\tnop",
        "\tpadda\t[p4], m5",      # rewind p4 back to dst_acc base for optional store_acc
        ".Lnoload:",
        f"\tmovxm\tm5, #{REWIND}",
    ] + ["\tnop"] * 5
    out.append(".Lbody:")
    # Acquire x_cons and save current X slot base BEFORE any mxi_za / mxi_zb staging!
    out += [
        "\tacq\tr17, r22",
        "\tmov\tp2, p1",
    ] + ["\tnop"] * 6
    for t in range(t0, tend + 1):
        b = [x for s, x in sorted(ops.get(t, {}).items())]
        out.append("\t" + (" ; ".join(b) if b else "nop"))
    # Drain mxi_zb (+3 cycles after last mmac.f), release x_prod, swap (p1, p3) via p2, loop:
    out += [
        "\tadd\tr20, r20, #-1",
        "\tnop",
        "\trel\tr16, r23",
        "\tjnz\tr20, #.Lbody",
        "\tmov\tp1, p3",          # ds 1
        "\tnop",                  # ds 2
        "\tmov\tp3, p2",          # ds 3
        "\tnop",                  # ds 4
        "\tnop",                  # ds 5 (9 cycles after last mmac.f before next acq or post-loop)
        "\tjz\tr28, #.Lnostore_acc",
    ] + ["\tnop"] * 5
    for l in range(64):
        nm, q = ("cma", l) if l < 32 else ("cmb", l - 32)
        out += [f"\tvst\t{nm}h{q}, [p4, #0x80]", f"\tvst\t{nm}l{q}, [p4], #0x100"]
    out += [
        ".Lnostore_acc:",
        "\tjz\tr21, #.Lnostore_y",
    ] + ["\tnop"] * 5
    for l in range(64):
        out.append(f"\tvst.conv.bf16.fp32\t{'dma' if l < 32 else 'dmb'}{l % 32}, [p5], #128")
    out += [
        ".Lnostore_y:",
        "\tnop",
        "\tret\tlr",
        "\tnop",
        "\tmov\tm5, r30",
        "\tnop",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\t.p2align\t5",
        f".L{NAME}_end:",
        f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
        f"\t.long\t{NAME}",
        "\t.byte\t0",
        "",
    ]
else:
    out = [
        f"// Generated by gen_leaf_mx33_asm.py ({NAME}, ROWS={ROWS}, 1-chunk body={R} cyc). Do not edit.",
        "\t.text",
        f"\t.section\t.text.{NAME},\"ax\",@progbits",
        f"\t.globl\t{NAME}",
        "\t.p2align\t5",
        f"\t.type\t{NAME},@function",
        f"{NAME}:",
        "\tmov\tp3, p0",
        "\tnop",
        "\tmov\tp0, p2",
        "\tnop",
        "\tmov\tp2, p3",
        "\tnop",
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tr23, m5",
        "\tmov\tr20, r0",
        "\tmov\tr21, r3",
        "\tmovx\tr8, #776",
        "\tmovx\tr9, #776",
        "\tmovx\tr24, #0",
        "\tmovx\tr25, #0",
        f"\tmovxm\tm5, #{REWIND}",
        "\tadd\tr8, r8, r1",
    ]
    if ROWS == 32:
        out += ["\tmov\tr22, m0", f"\tmovxm\tm0, #{JUMP}"] + ["\tnop"] * 4
    else:
        out += ["\tjz\tr2, #.Lnoload"] + ["\tnop"] * 5
        for l in range(64):
            nm, q = ("cma", l) if l < 32 else ("cmb", l - 32)
            out += [f"\tvlda\t{nm}h{q}, [p3, #0x80]", f"\tvlda\t{nm}l{q}, [p3], #0x100"]
        out += [".Lnoload:"] + ["\tnop"] * 4

    out.append(".Lbody:")
    bj = ops.get(tend - 5, {})
    if "s" in bj:
        ts = next(t for t in range(tend - 6, tend - 12, -1) if free(t, "s"))
        ops.setdefault(ts, {})["s"] = bj.pop("s")
    for t in range(t0, tend + 1):
        b = [x for s, x in sorted(ops.get(t, {}).items())]
        if t == tend - 11:
            b.append("add\tr20, r20, #-1")
        if t == tend - 5:
            b.append("jnz\tr20, #.Lbody")
        out.append("\t" + (" ; ".join(b) if b else "nop"))

    out += ["\tnop"] * 2 + ["\tjz\tr21, #.Lnostore"] + ["\tnop"] * 7
    out += ["\tmova\tr16, #2", "\teq\tr17, r21, r16", "\tjnz\tr17, #.Lstore_bf16"] + ["\tnop"] * 5
    for l in range(ROWS):
        nm, q = ("cma", l) if l < 32 else ("cmb", l - 32)
        out += [f"\tvst\t{nm}h{q}, [p2, #0x80]", f"\tvst\t{nm}l{q}, [p2], #0x100"]
    out += ["\tj\t#.Lnostore"] + ["\tnop"] * 5 + [".Lstore_bf16:"]
    for l in range(ROWS):
        out.append(f"\tvst.conv.bf16.fp32\t{'dma' if l < 32 else 'dmb'}{l % 32}, [p2], #128")

    out += [
        ".Lnostore:",
        "\tnop",
        "\tret\tlr",
        "\tnop",
        "\tmov\tm5, r23",
        "\tmov\tm0, r22" if ROWS == 32 else "\tnop",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\t.p2align\t5",
        f".L{NAME}_end:",
        f"\t.size\t{NAME}, .L{NAME}_end-{NAME}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{NAME}",
        f"\t.long\t{NAME}",
        "\t.byte\t0",
        "",
    ]

asm_txt = "\n".join(out)
PEANO = os.environ.get("PEANO_BIN", os.path.join(os.environ.get("AIETOOLS_ROOT", "/opt/aietools"), "lnx64.o/tools/peano/bin"))
probe_s = f"/tmp/{NAME}_probe_{os.getpid()}.s"
probe_o = probe_s[:-2] + ".o"
open(probe_s, "w").write(asm_txt)
res = subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", probe_s, "-o", probe_o], capture_output=True, text=True)
assert res.returncode == 0, res.stderr
os.remove(probe_s)
os.remove(probe_o)
open(OUT_PATH, "w").write(asm_txt)
print(f"wrote {OUT_PATH} ({NAME}): 1-chunk body {R} cycles ({R / 4:.1f} cyc/step)", file=sys.stderr)
