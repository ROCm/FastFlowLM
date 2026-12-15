#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Hand-scheduled AIE4 INT8 MMAC.i + bit-exact int23->fp32 leaves for dqmm_q8_1.

Generates:
  q8_leaf.s   (64 rows, L1-fed W_STAGE, row-major X_PACK)
  q8_leaf32.s (32 rows, L1-fed W_STAGE, row-major X_PACK)
  q8_leafs.s  (64 rows, SS0-streamed W_STAGE, kb-major X_PACK)

C ABI:
  extern "C" void q8_leaf(bf16 *dst_bf16 /*p0*/, float *acc_fp32 /*p1*/,
                          const int8_t *x_q /*p2*/, const float *dx /*p3*/,
                          const uint8_t *w_stage /*p4*/,
                          int ng /*r0*/, int steps /*r1*/, int flags /*r2*/);

  extern "C" void q8_leaf32(bf16 *dst_bf16 /*p0*/, float *acc_fp32 /*p1*/,
                            const int8_t *x_q /*p2*/, const float *dx /*p3*/,
                            const uint8_t *w_stage /*p4*/,
                            int dx_stride_bytes /*r0*/, int ng /*r1*/,
                            int steps /*r2*/, int flags /*r3*/);

  extern "C" void q8_leafs(bf16 *dst_bf16 /*p0*/, float *acc_fp32 /*p1*/,
                           const int8_t *x_q /*p2*/, const float *dx /*p3*/,
                           float *dw_tmp /*p4*/,
                           int ng /*r0*/, int steps /*r1*/, int flags /*r2*/);

flags:
  bit 0 (1): zero acc_fp32 before accumulating this chunk (first K chunk)
  bit 1 (2): convert acc_fp32 -> bf16 into dst_bf16 after this chunk (last K chunk)

Layouts (G = 256/ng in {64, 128, 256}, steps = G/64 in {1, 2, 4}):
  W_STAGE (L1 or SS0): ng groups, each [float dw[64] (256 B), steps x int8[64][64] (steps*4096 B)].
  X_PACK (L1):
    q8_leaf / q8_leaf32: x_q is row-major int8[ROWS][256] (stride 256 B/row);
                         dx is float[ng][dx_stride_bytes/4] (64 floats/grp or 32 floats/grp).
    q8_leafs:            x_q is kb-major int8[4][64][64] (contiguous 64 B/row);
                         dx is float[ng][64].

Usage:
  python3 gen_leaf_q8i_asm.py q8_leaf.s 64
  python3 gen_leaf_q8i_asm.py q8_leaf32.s 32
  python3 gen_leaf_q8i_asm.py q8_leafs.s wstream
"""
import functools
import os
import subprocess
import sys

PEANO = os.environ.get(
    "PEANO_BIN",
    os.path.join(os.environ.get("AIETOOLS_ROOT", "/opt/aietools"),
                 "lnx64.o/tools/peano/bin"))

FULL_SLOTS = [("lng", "nop"), ("a", "nopa"), ("b", "nopb"), ("s", "nops"),
              ("xm", "nopxm"), ("v", "nopv"), ("v2", "nopv2")]

FILL = {
    0: [], 2: ["nop"], 4: ["nopa"], 6: ["nopa ; nopb"], 8: ["nopxm"],
    10: ["nopa ; nopxm"], 12: ["nopxm ; nopv"],
    14: ["nopa ; nops ; nopxm"], 16: ["nopa ; nopv ; nopv2"],
    18: ["nopa ; nopb ; nops ; nopxm ; nopv"],
    20: ["nopa ; nops ; nopxm ; nopv ; nopv2"],
}
for _d in range(22, 32, 2):
    FILL[_d] = FILL[20] + FILL[_d - 20]


def fmt_full(slots: dict) -> str:
    return " ; ".join(slots.get(k, d) for k, d in FULL_SLOTS)


def fmt_compact(slots: dict) -> str:
    if not slots:
        return "nop"
    order = ["lng", "a", "b", "s", "xm", "v", "v2"]
    return " ; ".join(slots[k] for k in order if k in slots)


@functools.lru_cache(maxsize=None)
def bundle_size(btxt: str) -> int:
    src = f"/tmp/q8i_bsz_{os.getpid()}.s"
    obj = f"/tmp/q8i_bsz_{os.getpid()}.o"
    with open(src, "w") as f:
        f.write(f"\t.text\nf:\n\t{btxt}\nf_end:\n")
    r = subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", src, "-o", obj],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return -1
    nm = subprocess.run([f"{PEANO}/llvm-nm", obj], capture_output=True, text=True, check=True)
    mp = {l.split()[2]: int(l.split()[0], 16) for l in nm.stdout.splitlines() if len(l.split()) == 3}
    os.remove(src)
    os.remove(obj)
    return mp["f_end"] - mp["f"]


def compact_zol_body(body_dicts: list[dict]) -> list[str]:
    """Encode ZOL body bundles compactly (last bundle `le:` forced 32 B full form),
    upgrading the fewest earlier bundles to 32 B full form so sum(sizes[:-1]) % 32 == 0."""
    L = len(body_dicts)
    full = [fmt_full(b) for b in body_dicts]
    comp = []
    sz = []
    for c in range(L):
        if c == L - 1:
            comp.append(full[c])
            sz.append(32)
        else:
            cand = fmt_compact(body_dicts[c])
            s = bundle_size(cand)
            if s > 0:
                comp.append(cand)
                sz.append(s)
            else:
                comp.append(full[c])
                sz.append(32)
    need = (-sum(sz[:-1])) % 32
    if need != 0:
        gains = [(c, 32 - sz[c]) for c in range(L - 1) if sz[c] < 32]
        dp = {0: []}
        for c, g in gains:
            for cur, idxs in list(dp.items()):
                ns = (cur + g) % 32
                if ns not in dp or len(idxs) + 1 < len(dp[ns]):
                    dp[ns] = idxs + [c]
        if need in dp:
            for c in dp[need]:
                comp[c] = full[c]
        else:
            return full
    return comp


def build_drain_half_lines(tag: str, cm_src: str, fills: dict) -> list[str]:
    """Emit II=3 window-safe drain of 32 rows x 32 cols:
      acc_fp32[r, half] += ((float)int32(cm_src[r])) * dx[r] * dw[half]
    Inputs on entry:
      p0 = acc_r ptr (advances +256/row)
      p1 = acc_w ptr (advances +256/row)
      p2 = dx ptr    (advances +4/row)
      y6 = dw[32], y7 = 0x4B400000 (+12582912.0f)
      r8 = 0 (vsub.f), r10 = 794 (vmul.f / vmac.f)
    Clobbers: i0, y0..y5, r2, r3, r25, p0, p1, p2.
    """
    # Verified strict window-safe II=3 schedule (2-row rotation, L=6 cycles):
    #   vmov: 0, iadd: 2, fsub: 4, lda: 4, fmul: 8, vlda: 8, fmac: 12, vst: 17
    II = 3
    N = 32
    ops = {}

    def put(t, slot, txt):
        b = ops.setdefault(t, {})
        assert slot not in b, f"{tag}: slot {slot} clash at t={t}: {b} vs {txt}"
        b[slot] = txt

    for k in range(N):
        t0 = k * II
        ym = f"y{k & 1}"
        ya = f"y{4 + (k & 1)}"
        rs = f"r{2 + (k & 1)}"
        put(t0 + 0,  "xm", f"vmov {ym}, {cm_src}[i0++]")
        put(t0 + 2,  "xm", f"vadd.32 {ym}, {ym}, y7")
        put(t0 + 4,  "v",  f"vsub.f y2, {ym}, y7, r8")
        put(t0 + 4,  "a",  f"lda {rs}, [p2], #4")
        put(t0 + 8,  "v",  f"vmul.f y3, y2, {rs}, r10")
        put(t0 + 8,  "a",  f"vlda {ya}, [p0], #256")
        put(t0 + 12, "v",  f"vmac.f {ya}, {ya}, y3, y6, r10")
        put(t0 + 17, "s",  f"vst {ya}, [p1], #256")

    # Steady-state repeating period L = 6 (2 rows/iter):
    # First steady cycle is t_loop_s = 18 (all 8 stages active; rows 6..29 = 24 rows = 12 iters of 2 rows?
    # Check: k=0..5 start at t0=0..15; at t=18..23 (k=6,7), vst is for k=0 (t=17? no, 0*3+17=17, 1*3+17=20, 2*3+17=23)).
    # Let's find exact steady window [ts, ts+6) that repeats M times!
    t_end = max(ops)
    ts = 18
    L = 6
    # Verify body ops[ts .. ts+L-1] repeat identically for ts + m*L while ts + m*L + L - 1 <= t_end
    body = [ops.get(ts + d, {}) for d in range(L)]
    reps = 0
    while ts + (reps + 1) * L <= t_end + 1:
        cand = [ops.get(ts + reps * L + d, {}) for d in range(L)]
        if cand != body:
            break
        reps += 1
    assert reps >= 4, f"{tag}: unexpected reps={reps}"
    te = ts + reps * L

    ls_lbl = f".L{tag}_s"
    le_lbl = f".L{tag}_e"
    lines = [
        f"\tmovx\ti0, #0",
        f"\tnop",
        f"\tnop",
    ]
    # Prologue: t = 0 .. ts - 1 (with ZOL setup placed >= 3 bundles before ls_lbl)
    # Emit prologue up to ts - 1, then inject ZOL setup? Wait: ZOL setup uses movxm ls/le and movx r25,
    # which are xm-slot! Easiest and zero-conflict: emit movxm ls, movxm le, movx r25 BEFORE t=0!
    lines = [
        f"\tmovx\ti0, #0",
        f"\tmovxm\tls, #{ls_lbl}",
        f"\tmovxm\tle, #{le_lbl}",
        f"\tmovx\tr25, #{reps + 1}",
        f"\tnop",
    ]
    # Insert alignment FILL before the prologue (Wait: prologue is compact bundles, so put FILL right before add.nc lc,
    # EXCEPT prologue has active in-flight pipeline values! Adding NOPs between prologue and loop breaks timing!)
    # CRITICAL: Therefore FILL MUST GO *BEFORE* t=0 (before the prologue starts), while the loop body is 32B-aligned!
    # Wait: if FILL is before t=0, we ALSO need `add.nc lc, r25, #-1` right before ls_lbl WITHOUT adding a cycle!
    # Check: can `add.nc lc, r25, #-1` be co-issued in cycle `ts - 1`, OR can we set `lc` before t=0?!
    # CHECK: `add.nc lc, r25, #-1` is an `xm`/ALU op, and in cycle `ts - 1` (= 17):
    # What is in ops[17]? Let's check: 17 mod 3 = 2 -> iadd (xm), fmul? No:
    #   t mod 3 == 0: vmov (xm), fmac (v)
    #   t mod 3 == 1: fsub (v), lda (a)
    #   t mod 3 == 2: iadd (xm), fmul (v), vlda (a), vst (s)
    # Wait: `add.nc lc, r25, #-1` uses ALU (a/xm? Let's put `add.nc lc` on cycle ts-1 if slot free, OR check if `lc`
    # can be set >= 1 cycle before ls_lbl! In AIE4 ZOL (see asmgen.py!), `add.nc lc, r25, #-1` is in the bundle
    # *right before* ls_lbl OR earlier as long as `le` is not hit before `ls_lbl`!).
    # EVEN BETTER: check what `asmgen.py` does! In `asmgen.py`, `lc` is set BEFORE the prologue (`movxm ls; movxm le; movx r25; add.nc lc`),
    # because `le` is AFTER `ls` so the hardware loop trigger NEVER fires during the prologue!!
    lines = []
    for fop in FILL[fills.get(ls_lbl, 0)]:
        lines.append(f"\t{fop}")
    lines += [
        f"\tmovx\ti0, #0",
        f"\tmovxm\tls, #{ls_lbl}",
        f"\tmovxm\tle, #{le_lbl}",
        f"\tmovx\tr25, #{reps + 1}",
        f"\tadd.nc\tlc, r25, #-1",
        f"\tnop",
        f"\tnop",
    ]
    for t in range(0, ts):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    body_txt = compact_zol_body(body)
    lines.append(f"{ls_lbl}:")
    for d in range(L):
        if d == L - 1:
            lines.append(f"{le_lbl}:")
        lines.append(f"\t{body_txt[d]}")
    for t in range(te, t_end + 1):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    lines.append("\tnop")
    lines.append("\tnop")
    return lines, [(ls_lbl, True)]


def build_mmac_l1_lines(tag: str, acc_bank: str, load_za: bool, fills: dict) -> tuple[list[str], list[tuple[str, bool]]]:
    """32 rows of L1-fed MMAC.i at II=1 (32 cycles + 5 prologue/epilogue).
    Inputs: p0 = x_row_ptr (+256/row), p5 = w_next_ptr (+128/iter if load_za), r9 = 777/776.
    Uses x0..x7 (8 rotating 512-bit x regs): vlda at t=k lands t=k+5, mmac.i reads at t=k+5
    (next vlda of same reg at t=k+8 lands t=k+13 -> wide hazard margin).
    """
    N = 32
    ops = {}

    def put(t, slot, txt):
        b = ops.setdefault(t, {})
        assert slot not in b
        b[slot] = txt

    for k in range(N):
        xr = f"x{k & 7}"
        put(k, "a", f"vlda {xr}, [p0], #256")
        if load_za:
            put(k, "b", "vldb za[i0++], [p5], #128")
        put(k + 5, "v2", f"mmac.i {acc_bank}[i2++], {acc_bank}[i1++], {xr}, zb, r9")

    t_end = max(ops)
    ts = 8
    L = 8
    body = [ops.get(ts + d, {}) for d in range(L)]
    reps = 0
    while ts + (reps + 1) * L <= t_end + 1:
        if [ops.get(ts + reps * L + d, {}) for d in range(L)] != body:
            break
        reps += 1
    assert reps == 3, f"{tag}: reps={reps}"
    te = ts + reps * L
    ls_lbl, le_lbl = f".L{tag}_s", f".L{tag}_e"

    lines = []
    for fop in FILL[fills.get(ls_lbl, 0)]:
        lines.append(f"\t{fop}")
    lines += [
        f"\tmovs\ti1, #0",
        f"\tmovs\ti2, #0",
        f"\tmovxm\tls, #{ls_lbl}",
        f"\tmovxm\tle, #{le_lbl}",
        f"\tmovx\tr25, #{reps + 1}",
        f"\tadd.nc\tlc, r25, #-1",
        f"\tnop",
        f"\tnop",
    ]
    for t in range(0, ts):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    body_txt = compact_zol_body(body)
    lines.append(f"{ls_lbl}:")
    for d in range(L):
        if d == L - 1:
            lines.append(f"{le_lbl}:")
        lines.append(f"\t{body_txt[d]}")
    for t in range(te, t_end + 1):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    return lines, [(ls_lbl, True)]


def build_mmac_ss_lines(tag: str, acc_bank: str, load_za: bool, fills: dict) -> tuple[list[str], list[tuple[str, bool]]]:
    """32 rows (16 pairs) of SS0-streamed MMAC.i at 2 cyc/pair = 32 cycles (+6 pipe).
    Inputs: p0 = x_kb_ptr (+128/pair = 2 contiguous 64-B rows), p5 = #0 (SS0 port), r9 = 777/776.
    Uses y0..y3 (x0..x7): p=0 vldb at t=0 (lands t=5), mmac.i at t=5,6; next vldb of y0 at t=8 (lands t=13).
    Issues 16 vmovb za[i0++], ss[p5] on odd cycles if load_za.
    """
    NP = 16
    ops = {}

    def put(t, slot, txt):
        b = ops.setdefault(t, {})
        assert slot not in b
        b[slot] = txt

    for p in range(NP):
        yr = p & 3
        put(2 * p, "b", f"vldb y{yr}, [p0], #128")
        if load_za:
            yw = f"y{4 + (p & 3)}"
            put(2 * p + 1, "b", f"vmovb {yw}, ss[p5]")
            put(2 * p + 6, "xm", f"vmov za[i0++], {yw}")
        put(2 * p + 5, "v2", f"mmac.i {acc_bank}[i2++], {acc_bank}[i1++], x{2 * yr}, zb, r9")
        put(2 * p + 6, "v2", f"mmac.i {acc_bank}[i2++], {acc_bank}[i1++], x{2 * yr + 1}, zb, r9")

    t_end = max(ops)
    ts = 8
    L = 8
    body = [ops.get(ts + d, {}) for d in range(L)]
    reps = 0
    while ts + (reps + 1) * L <= t_end + 1:
        if [ops.get(ts + reps * L + d, {}) for d in range(L)] != body:
            break
        reps += 1
    assert reps == 3, f"{tag}: reps={reps}"
    te = ts + reps * L
    ls_lbl, le_lbl = f".L{tag}_s", f".L{tag}_e"

    lines = []
    for fop in FILL[fills.get(ls_lbl, 0)]:
        lines.append(f"\t{fop}")
    lines += [
        f"\tmovs\ti1, #0",
        f"\tmovs\ti2, #0",
        f"\tmovxm\tls, #{ls_lbl}",
        f"\tmovxm\tle, #{le_lbl}",
        f"\tmovx\tr25, #{reps + 1}",
        f"\tadd.nc\tlc, r25, #-1",
        f"\tnop",
        f"\tnop",
    ]
    for t in range(0, ts):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    body_txt = compact_zol_body(body)
    lines.append(f"{ls_lbl}:")
    for d in range(L):
        if d == L - 1:
            lines.append(f"{le_lbl}:")
        lines.append(f"\t{body_txt[d]}")
    for t in range(te, t_end + 1):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    return lines, [(ls_lbl, True)]


def build_simple_zol(tag: str, reps: int, body_dicts: list[dict], pre_lines: list[str],
                     fills: dict, post_lines: list[str] | None = None) -> tuple[list[str], list[tuple[str, bool]]]:
    assert len(body_dicts) >= 2, f"{tag}: AIE4 ZOL requires >= 2 bundles (ls < le)"
    ls_lbl, le_lbl = f".L{tag}_s", f".L{tag}_e"
    body_txt = compact_zol_body(body_dicts)
    lines = []
    for fop in FILL[fills.get(ls_lbl, 0)]:
        lines.append(f"\t{fop}")
    lines += pre_lines + [
        f"\tmovxm\tls, #{ls_lbl}",
        f"\tmovxm\tle, #{le_lbl}",
        f"\tmovx\tr25, #{reps + 1}",
        f"\tadd.nc\tlc, r25, #-1",
        f"\tnop",
        f"\tnop",
        f"\tnop",
        f"\tnop",
        f"{ls_lbl}:",
    ]
    for i, b in enumerate(body_txt):
        if i == len(body_txt) - 1:
            lines.append(f"{le_lbl}:")
        lines.append(f"\t{b}")
    if post_lines:
        lines += post_lines
    return lines, [(ls_lbl, True)]


def build_cvt_bf16_lines(tag: str, nvecs: int, fills: dict) -> tuple[list[str], list[tuple[str, bool]]]:
    """Convert nvecs (128 for 64 rows, 64 for 32 rows) of 32 fp32 at [p1] -> bf16 at [p0] at II=1."""
    ops = {}
    for k in range(nvecs):
        yr = f"y{k & 3}"
        ops.setdefault(k, {})["a"] = f"vlda {yr}, [p1], #128"
        ops.setdefault(k + 5, {})["s"] = f"vst.conv.bf16.fp32 {yr}, [p0], #64"
    t_end = max(ops)
    ts = 8
    L = 4
    body = [ops.get(ts + d, {}) for d in range(L)]
    reps = 0
    while ts + (reps + 1) * L <= t_end + 1:
        if [ops.get(ts + reps * L + d, {}) for d in range(L)] != body:
            break
        reps += 1
    te = ts + reps * L
    ls_lbl, le_lbl = f".L{tag}_s", f".L{tag}_e"
    lines = []
    for fop in FILL[fills.get(ls_lbl, 0)]:
        lines.append(f"\t{fop}")
    lines += [
        f"\tmovxm\tls, #{ls_lbl}",
        f"\tmovxm\tle, #{le_lbl}",
        f"\tmovx\tr25, #{reps + 1}",
        f"\tadd.nc\tlc, r25, #-1",
        f"\tnop",
        f"\tnop",
    ]
    for t in range(0, ts):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    body_txt = compact_zol_body(body)
    lines.append(f"{ls_lbl}:")
    for d in range(L):
        if d == L - 1:
            lines.append(f"{le_lbl}:")
        lines.append(f"\t{body_txt[d]}")
    for t in range(te, t_end + 1):
        lines.append(f"\t{fmt_compact(ops.get(t, {}))}")
    return lines, [(ls_lbl, True)]


def emit_func(name: str, rows: int, w_ss: bool, fills: dict) -> tuple[str, list[tuple[str, bool]]]:
    """Generate the complete .s text for q8_leaf (handles 64 & 32 rows via flags bit 2) / q8_leafs."""
    # Register map (preserved across groups/steps):
    #   Callee-saved saved in r26..r31: r8->r26, r9->r27, r10->r28, r11->r29, p6->r30, p7->r31
    #     r16 = dst_bf16 (p0)
    #     r17 = acc_fp32 (p1)
    #     r18 = x_cur    (p2)  [row-major: advances +64 per kb; kb-major: advances +4096 per kb]
    #     r19 = dx_cur   (p3)  [advances +dx_stride per group]
    #     r20 = w_cur / dw_tmp (p4)
    #     r21 = dx_stride_bytes (256 for 64-row, r0 for q8_leaf32)
    #     r22 = ng_left  (group loop counter)
    #     r23 = steps    (steps per group: 1, 2, or 4)
    #     r24 = flags    (bit 0 = zero_acc, bit 1 = store_bf16, bit 2 = rows32 [L1 only])
    #     r11 = st_left  (step loop counter)
    #     r8  = #0       (vsub.f cfg)
    #     r9  = #777/#776 (mmac.i cfg)
    #     r10 = #794     (vmul.f/vmac.f cfg)
    #     p6  = dw_cur   (points to float dw[64] of current group)
    #     p7  = w_ptr    (L1: walks W_STAGE; SS0: unused)
    #     y7  = 0x4B400000 (+12582912.0f)

    if rows == 32 and not w_ss:
        # Tiny 32-row tail-call wrapper into q8_leaf (saves ~2.1 KiB PM in dqmm_q8):
        # q8_leaf32(p0..p4, r0=dx_stride, r1=ng, r2=steps, r3=flags)
        # -> q8_leaf_ex(p0..p4, r0=ng, r1=steps, r2=flags|4, r3=dx_stride)
        stub = "\n".join([
            "// Generated by gen_leaf_q8i_asm.py (q8_leaf32 -> q8_leaf_ex stub). Do not edit.",
            "\t.text",
            "\t.section\t.text.q8_leaf32,\"ax\",@progbits",
            "\t.globl\tq8_leaf32",
            "\t.p2align\t5",
            "\t.type\tq8_leaf32,@function",
            "q8_leaf32:",
            "\tmova\tr4, #4",
            "\tor\tr5, r3, r4",
            "\tmov\tr3, r0",
            "\tmov\tr0, r1",
            "\tmov\tr1, r2",
            "\tj\t#q8_leaf_ex",
            "\tmov\tr2, r5",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            ".Lfunc_end_q8_leaf32:",
            "\t.size\tq8_leaf32, .Lfunc_end_q8_leaf32-q8_leaf32",
            "\t.section\t.stack_sizes,\"o\",@progbits,.text.q8_leaf32",
            "\t.long\tq8_leaf32",
            "\t.byte\t0",
            "",
        ])
        return stub, []

    zols: list[tuple[str, bool]] = []
    L = [
        f"// Generated by gen_leaf_q8i_asm.py ({name}, ROWS={rows}, W_SS={int(w_ss)}). Do not edit.",
        "\t.text",
        f"\t.section\t.text.{name},\"ax\",@progbits",
        f"\t.globl\t{name}",
        "\t.p2align\t5",
        f"\t.type\t{name},@function",
        f"{name}:",
    ]

    def add_aligned_lbl(lbl: str, extra: list[str] | None = None):
        for fop in FILL[fills.get(lbl, 0)]:
            L.append(f"\t{fop}")
        if extra:
            L.extend(extra)
        L.append(f"{lbl}:")
        zols.append((lbl, False))

    if not w_ss:
        # Entry q8_leaf sets r3 = 256 (dx_stride) and falls through to 32B-aligned q8_leaf_ex
        L.append("\tmovxm\tr3, #256")
        add_aligned_lbl("q8_leaf_ex", ["\t.globl\tq8_leaf_ex", "\t.type\tq8_leaf_ex,@function"])
    L += [
        # Save callee-saved r8..r11, p6, p7
        "\tmov\tr26, r8",
        "\tmov\tr27, r9",
        "\tmov\tr28, r10",
        "\tmov\tr29, r11",
        "\tmov\tr30, p6",
        "\tmov\tr31, p7",
        # Save args into r16..r24
        "\tmov\tr16, p0",
        "\tmov\tr17, p1",
        "\tmov\tr18, p2",
        "\tmov\tr19, p3",
        "\tmov\tr20, p4",
        "\tmov\tr21, r3" if not w_ss else "\tmovxm\tr21, #256",
        "\tmov\tr22, r0",
        "\tmov\tr23, r1",
        "\tmov\tr24, r2",
    ]

    # Init configs and constants
    L += [
        "\tmova\tr8, #0",
        "\tmova\tr10, #794",
        "\tmovx\tcrintmmode, #3",
        "\tmovx\tcrrnd, #12",
    ]
    if not w_ss:
        L += [
            "\tmovxm\tr4, #0x4b40",
            "\tnop",
            "\tnop",
            "\tvbcst.16\tx12, r4",
            "\tnop",
            "\tnop",
            "\tvconv.fp32.bf16\ty7, x12",
            "\tnop",
            "\tnop",
            "\tmov\tp7, r20",
        ]
    else:
        L.append("\tmova\tp5, #0")

    # Optional zero acc_fp32 if (flags & 1)
    nvecs = (rows * 64) // 32  # 128 for 64 rows, 64 for 32 rows
    L += [
        "\tmova\tr4, #1",
        "\tand\tr5, r24, r4",
        f"\tjz\tr5, #.L{name}_nozero",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    z_lines, z_lbls = build_simple_zol(
        f"{name}_zero", nvecs // 4,
        [{"s": "vst y0, [p1], #128"}] * 4,
        ["\tmov\tp1, r17", "\tmova\tr4, #0", "\tvbcst.32\ty0, r4", "\tnop", "\tnop"],
        fills, ["\tnop"])
    L += z_lines
    zols += z_lbls
    add_aligned_lbl(f".L{name}_nozero")

    # ---- Outer loop over groups g (r22 = ng_left, counts down to 0) ----
    add_aligned_lbl(f".L{name}_grp_loop")
    if not w_ss:
        # L1: dw[64] is at p7, W_i8 starts at p7 + 256
        L += [
            "\tmovs\tp6, p7",
            "\tpadda\t[p7], #256",
            "\tmovx\ti0, #0",
            "\tnop",
            "\tnop",
        ]
        # Pre-load za[0..31] for st == 0 (32 cycles = 8 x 4-bundle ZOL)
        za_lines, za_lbls = build_simple_zol(
            f"{name}_za0", 8,
            [{"b": "vldb za[i0++], [p7], #128"}] * 4,
            [], fills, ["\tnop"] * 6)
        L += za_lines
        zols += za_lbls
    else:
        # SS0: read dw[0..31] and dw[32..63] from SS0 -> store to dw_tmp (p6 = r20)
        L += [
            "\tmov\tp6, r20",
            "\tmova\tp5, #0",
            "\tnop",
            "\tvmovb\ty0, ss[p5]",
            "\tnop",
            "\tvmovb\ty1, ss[p5]",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tvst\ty0, [p6, #0]",
            "\tvst\ty1, [p6, #128]",
            "\tmovx\ti0, #0",
            "\tnop",
        ]
        # Pre-load za[0..31] for st == 0 via proven vmovb y0, ss[p5] -> (+5) vmov za[i0++], y0
        za_lines, za_lbls = build_simple_zol(
            f"{name}_za0", 32,
            [{"b": "vmovb y0, ss[p5]"}, {}, {}, {}, {}, {"xm": "vmov za[i0++], y0"}],
            [], fills, ["\tnop"] * 4)
        L += za_lines
        zols += za_lbls

    # ---- Inner step loop st (r11 = st_left = steps .. 1; first step uses r9=777, rest r9=776) ----
    L += [
        "\tmov\tr11, r23",
        "\tmova\tr9, #777",
    ]
    add_aligned_lbl(f".L{name}_st_loop")
    L += [
        "\tvmov\tzb, za",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tmov\tp0, r18",
        # Check if st_left > 1 (need to prefetch next za while running mmac.i)
        "\tadd\tr11, r11, #-1",
        f"\tjz\tr11, #.L{name}_st_last",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]

    # Branch A: st_left > 0 -> overlap mmac.i with loading next za[0..31]
    if not w_ss:
        L += [
            "\tmovx\ti0, #0",
            "\tmovs\tp5, p7",
            "\tnop",
        ]
        m_a, l_a = build_mmac_l1_lines(f"{name}_mma_za", "dma", True, fills)
        L += m_a
        zols += l_a
        L.append("\tmovs\tp7, p5")
        if rows == 64:
            L += [
                "\tmova\tr4, #4",
                "\tand\tr5, r24, r4",
                f"\tjnz\tr5, #.L{name}_skip_mmb1",
                "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
            ]
            m_b, l_b = build_mmac_l1_lines(f"{name}_mmb_noza", "dmb", False, fills)
            L += m_b
            zols += l_b
            add_aligned_lbl(f".L{name}_skip_mmb1")
        # Advance x_cur (r18) by +64 B for next kb in row-major X_PACK
        # (AIE4 `add r, r, #imm` takes 7-bit signed -64..+63; #64 wraps to -64!)
        L += [
            "\tmova\tr4, #64",
            "\tadd\tr18, r18, r4",
            "\tmova\tr9, #776",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            f"\tj\t#.L{name}_st_loop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
        ]
    else:
        L += [
            "\tmovx\ti0, #0",
            "\tmova\tp5, #0",
            "\tnop",
        ]
        m_a, l_a = build_mmac_ss_lines(f"{name}_mma_za", "dma", True, fills)
        L += m_a
        zols += l_a
        m_b, l_b = build_mmac_ss_lines(f"{name}_mmb_za", "dmb", True, fills)
        L += m_b
        zols += l_b
        # In kb-major X_PACK, p0 advanced by 64*64 = 4096 B automatically! Save p0 -> r18!
        L += [
            "\tmov\tr18, p0",
            "\tmova\tr9, #776",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            f"\tj\t#.L{name}_st_loop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
            "\tnop",
        ]

    # Branch B: last step of group g (st_left == 0) -> mmac.i WITHOUT loading za
    add_aligned_lbl(f".L{name}_st_last")
    if not w_ss:
        m_a2, l_a2 = build_mmac_l1_lines(f"{name}_mma_last", "dma", False, fills)
        L += m_a2
        zols += l_a2
        if rows == 64:
            L += [
                "\tmova\tr4, #4",
                "\tand\tr5, r24, r4",
                f"\tjnz\tr5, #.L{name}_skip_mmb2",
                "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
            ]
            m_b2, l_b2 = build_mmac_l1_lines(f"{name}_mmb_last", "dmb", False, fills)
            L += m_b2
            zols += l_b2
            add_aligned_lbl(f".L{name}_skip_mmb2")
        L += [
            "\tmova\tr4, #64",
            "\tadd\tr18, r18, r4",
        ]
    else:
        m_a2, l_a2 = build_mmac_ss_lines(f"{name}_mma_last", "dma", False, fills)
        L += m_a2
        zols += l_a2
        m_b2, l_b2 = build_mmac_ss_lines(f"{name}_mmb_last", "dmb", False, fills)
        L += m_b2
        zols += l_b2
        L.append("\tmov\tr18, p0")

    # Wait >= 4 cycles after last mmac.i before reading cmal/cmah/cmbl/cmbh
    # In w_ss mode, y7 was used in the y4..y7 staging ring; restore magic bias 12582912.0f into y7.
    if w_ss:
        L += [
            "\tmovxm\tr4, #0x4b40",
            "\tnop",
            "\tnop",
            "\tvbcst.16\tx12, r4",
            "\tnop",
            "\tnop",
            "\tvconv.fp32.bf16\ty7, x12",
            "\tnop",
            "\tnop",
        ]
    else:
        L += ["\tnop"] * 4

    # ---- Drain dma (and dmb for 64 rows) into acc_fp32 ----
    # Half 1: dma lo (rows 0..31, cols 0..31) -> acc_fp32 + 0, dw[0..31] at [p6, #0], dx at r19
    L += [
        "\tvldb\ty6, [p6, #0]",
        "\tmov\tp0, r17",
        "\tmov\tp1, r17",
        "\tmov\tp2, r19",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    d1, dl1 = build_drain_half_lines(f"{name}_dal", "cmal", fills)
    L += d1
    zols += dl1

    # Half 2: dma hi (rows 0..31, cols 32..63) -> acc_fp32 + 128, dw[32..63] at [p6, #128], dx at r19
    L += [
        "\tvldb\ty6, [p6, #128]",
        "\tmov\tp0, r17",
        "\tmov\tp1, r17",
        "\tmov\tp2, r19",
        "\tpadda\t[p0], #128",
        "\tpadda\t[p1], #128",
        "\tnop",
        "\tnop",
        "\tnop",
    ]
    d2, dl2 = build_drain_half_lines(f"{name}_dah", "cmah", fills)
    L += d2
    zols += dl2

    if rows == 64:
        if not w_ss:
            L += [
                "\tmova\tr4, #4",
                "\tand\tr5, r24, r4",
                f"\tjnz\tr5, #.L{name}_skip_db",
                "\tnop", "\tnop", "\tnop", "\tnop", "\tnop",
            ]
        # Half 3: dmb lo (rows 32..63, cols 0..31) -> acc_fp32 + 8192, dw[0..31], dx + 128
        # movxm m0 needs >= 3 cycles before padda [p], m0!
        L += [
            "\tmovxm\tm0, #8192",
            "\tvldb\ty6, [p6, #0]",
            "\tmov\tp0, r17",
            "\tmov\tp1, r17",
            "\tmov\tp2, r19",
            "\tpadda\t[p0], m0",
            "\tpadda\t[p1], m0",
            "\tpadda\t[p2], #128",
            "\tnop",
            "\tnop",
            "\tnop",
        ]
        d3, dl3 = build_drain_half_lines(f"{name}_dbl", "cmbl", fills)
        L += d3
        zols += dl3

        # Half 4: dmb hi (rows 32..63, cols 32..63) -> acc_fp32 + 8320, dw[32..63], dx + 128
        L += [
            "\tmovxm\tm0, #8320",
            "\tvldb\ty6, [p6, #128]",
            "\tmov\tp0, r17",
            "\tmov\tp1, r17",
            "\tmov\tp2, r19",
            "\tpadda\t[p0], m0",
            "\tpadda\t[p1], m0",
            "\tpadda\t[p2], #128",
            "\tnop",
            "\tnop",
            "\tnop",
        ]
        d4, dl4 = build_drain_half_lines(f"{name}_dbh", "cmbh", fills)
        L += d4
        zols += dl4
        if not w_ss:
            add_aligned_lbl(f".L{name}_skip_db")

    # Advance dx_cur (r19 += dx_stride r21) and loop over groups
    L += [
        "\tadd\tr19, r19, r21",
        "\tadd\tr22, r22, #-1",
        f"\tjnz\tr22, #.L{name}_grp_loop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
    ]

    # Optional store_bf16 if (flags & 2)
    L += [
        "\tmova\tr4, #2",
        "\tand\tr5, r24, r4",
        f"\tjz\tr5, #.L{name}_done",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tnop",
        "\tmov\tp0, r16",
        "\tmov\tp1, r17",
        "\tnop",
    ]
    c_lines, c_lbls = build_cvt_bf16_lines(f"{name}_cvt", nvecs, fills)
    L += c_lines
    zols += c_lbls

    add_aligned_lbl(f".L{name}_done")
    L += [
        "\tmov\tp6, r30",
        "\tret\tlr",
        "\tmov\tr8, r26",
        "\tmov\tr9, r27",
        "\tmov\tr10, r28",
        "\tmov\tr11, r29",
        "\tmov\tp7, r31",
        f".Lfunc_end_{name}:",
        f"\t.size\t{name}, .Lfunc_end_{name}-{name}",
        "\t.section\t.stack_sizes,\"o\",@progbits,.text." + name,
        f"\t.long\t{name}",
        "\t.byte\t0",
        "",
    ]
    return "\n".join(L), zols


def build_aligned(out_path: str, name: str, rows: int, w_ss: bool):
    fills = {}
    obj_path = f"/tmp/{name}_{os.getpid()}.o"
    # Iteratively align every ZOL start label and branch target label in order
    for _pass in range(64):
        src, zols = emit_func(name, rows, w_ss, fills)
        with open(out_path, "w") as f:
            f.write(src)
        r = subprocess.run(
            [f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", out_path, "-o", obj_path],
            capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            sys.exit(1)
        nm = subprocess.run([f"{PEANO}/llvm-nm", "-n", obj_path], capture_output=True, text=True, check=True)
        addrs = {}
        for line in nm.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3:
                addrs[parts[2]] = int(parts[0], 16)
        fixed_any = False
        for lbl, _is_zol in zols:
            a = addrs[lbl]
            rem = (-a) & 31
            if rem != 0:
                fills[lbl] = (fills.get(lbl, 0) + rem) & 31
                fixed_any = True
                break
        if not fixed_any:
            n_zol = 0
            for lbl, is_zol in zols:
                assert addrs[lbl] % 32 == 0, f"{lbl} unaligned: {hex(addrs[lbl])}"
                if is_zol:
                    elbl = lbl[:-2] + "_e"
                    assert addrs[elbl] % 32 == 0, f"{elbl} unaligned: {hex(addrs[elbl])}"
                    n_zol += 1
            nm_s = subprocess.run([f"{PEANO}/llvm-nm", "-S", obj_path], capture_output=True, text=True, check=True)
            size = 0
            for line in nm_s.stdout.splitlines():
                p = line.split()
                if len(p) == 4 and p[3] == name:
                    size = int(p[1], 16)
            os.remove(obj_path)
            print(f"{out_path}: {name} OK ({size} B, {n_zol} ZOLs + {len(zols) - n_zol} branch targets all 32B-aligned, {_pass + 1} passes)")
            return
    sys.exit(f"{name}: failed to align all labels in 64 passes")


def main():
    out_path = sys.argv[1]
    arg2 = sys.argv[2] if len(sys.argv) >= 3 else "64"
    w_ss = (arg2 == "wstream")
    rows = 64 if w_ss else int(arg2)
    assert rows in (64, 32)
    name = "q8_leafs" if w_ss else ("q8_leaf" if rows == 64 else "q8_leaf32")
    build_aligned(out_path, name, rows, w_ss)


if __name__ == "__main__":
    main()
