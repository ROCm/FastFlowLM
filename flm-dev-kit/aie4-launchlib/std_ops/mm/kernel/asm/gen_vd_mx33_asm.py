#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate hand-scheduled AIE4 assembly for vec_dot_proj MX33 2-row dot chunk.

C signature:
  extern "C" void vd_dot_mx33_chunk2_32(
      float *acc4, const uint8_t *xq, const bfloat16 *w0, const bfloat16 *w1);
  extern "C" void vd_dot_mx33_chunk2_16(...);
  extern "C" void vd_dot_mx33_chunk2_8(...);

Register allocation (mxi_y0 aliases y0):
  mxi_y0 (y0) : MX33 dequant input (single buffer; popped at t+0, read at t+6/+7)
  y1, y2      : float32 accumulators a0, a1 for w0 (acc4[0..63])
  y3, y4      : float32 accumulators b0, b1 for w1 (acc4[64..127])
  x10, x11    : ping-pong 512b w bf16 loads (vldb x10/x11 #64 every cyc ->
                each lands at T_vmac+1 and stays live until T_vmac+3, covering
                the entire [+1, +2] multiplicand read window!)
  y6 (x12,x13): x_lo bf16 from vconv.bf16.fp32 (8-cycle reuse, +4 write latency)
  y7 (x14,x15): x_hi bf16 from vconv.bf16.fp32 (8-cycle reuse, +4 write latency)
  dma0, dma1  : even-iter mmac.f outputs
  dma3, dma4  : odd-iter mmac.f outputs (16-cycle reuse)

Schedule: II = 8 cycles / 128 MX33 values = 100% V-slot & 100% B-slot.
"""

from pathlib import Path
import os
import re
import subprocess
import tempfile

SLOTS_FULL = ("a", "b", "s", "xm", "v", "v2")
NOP_FOR = {"a": "nopa", "b": "nopb", "s": "nops", "xm": "nopxm", "v": "nopv", "v2": "nopv2"}


def fmt_bundle(b, full=False):
    if full:
        parts = ["nop"] + [b.get(k, NOP_FOR[k]) for k in SLOTS_FULL]
        return "\t" + " ; ".join(parts)
    if not b:
        return "\tnop"
    order = ("a", "b", "s", "xm", "v", "v2")
    parts = [b[k] for k in order if k in b]
    return "\t" + " ; ".join(parts)


def build_schedule(iters):
    sched = {}

    def put(cyc, slot, insn):
        d = sched.setdefault(cyc, {})
        if slot in d:
            raise RuntimeError(f"Slot collision at cyc={cyc} slot={slot}: {d[slot]} vs {insn}")
        d[slot] = insn

    for u in range(iters):
        t = 9 * u
        d0, d1 = ("dma0", "dma1") if (u & 1) == 0 else ("dma3", "dma4")
        put(t + 0,  "a",  "vlda.pop\tmxi_y0, [p1, lf1, r25]")
        put(t + 6,  "v2", f"mmac.f\t{d0}, dma2, mxi_x0, mxi_zb, r9")
        put(t + 7,  "v2", f"mmac.f\t{d1}, dma2, mxi_x1, mxi_zb, r9")
        # vconv y6/y7: 9-cycle reuse, +5 cyc lead before vmac
        put(t + 18, "s",  f"vconv.bf16.fp32\ty6, {d0}")
        put(t + 22, "s",  f"vconv.bf16.fp32\ty7, {d1}")
        # 512b w loads at t+19..26 = 1..8 mod 9 (NEVER same cycle as vlda.pop at 0 mod 9!)
        put(t + 19, "b",  "vldb\tx10, [p2], #64")
        put(t + 20, "b",  "vldb\tx11, [p2], #64")
        put(t + 21, "b",  "vldb\tx10, [p3], #64")
        put(t + 22, "b",  "vldb\tx11, [p3], #64")
        put(t + 23, "b",  "vldb\tx10, [p2], #64")
        put(t + 24, "b",  "vldb\tx11, [p2], #64")
        put(t + 25, "b",  "vldb\tx10, [p3], #64")
        put(t + 26, "b",  "vldb\tx11, [p3], #64")
        # vmacs at t+23..30 (+4 lead after vldb, +5/+9 after vconv)
        put(t + 23, "v",  "vmac.f\ty1, y1, x12, x10, r8")
        put(t + 24, "v",  "vmac.f\ty2, y2, x13, x11, r8")
        put(t + 25, "v",  "vmac.f\ty3, y3, x12, x10, r8")
        put(t + 26, "v",  "vmac.f\ty4, y4, x13, x11, r8")
        put(t + 27, "v",  "vmac.f\ty1, y1, x14, x10, r8")
        put(t + 28, "v",  "vmac.f\ty2, y2, x15, x11, r8")
        put(t + 29, "v",  "vmac.f\ty3, y3, x14, x10, r8")
        put(t + 30, "v",  "vmac.f\ty4, y4, x15, x11, r8")
    return sched


def emit_func(fn_name, iters):
    assert iters >= 8 and iters % 2 == 0
    sched = build_schedule(iters)
    t_end = max(sched) + 1

    L = 18
    t_body = 27
    body = [sched.get(t_body + i, {}) for i in range(L)]
    reps = 0
    while t_body + (reps + 1) * L <= t_end:
        cand = [sched.get(t_body + reps * L + i, {}) for i in range(L)]
        if cand != body:
            break
        reps += 1
    assert reps >= 2, f"unexpected reps={reps} for iters={iters}"
    t_epi = t_body + reps * L

    setup = [
        {"a": "vlda\ty1, [p0, #0]",   "xm": "mov\tr26, r8"},
        {"a": "vlda\ty2, [p0, #128]", "xm": "mov\tr27, r9"},
        {"a": "vlda\ty3, [p0, #256]", "xm": "movx\tr8, #874"},
        {"a": "vlda\ty4, [p0, #384]", "xm": "movx\tr9, #777"},
        {"a": "mova\tr25, #0",        "xm": f"movxm\tls, #.{fn_name}_loop"},
        {"xm": f"movxm\tle, #.{fn_name}_lend"},
        {"a": "vlda.fill\t[p1, lf1, r25]", "xm": f"movx\tr24, #{reps + 1}"},
        {}, {},
    ]

    pro = [dict(sched.get(t, {})) for t in range(t_body)]
    assert "xm" not in pro[-1]
    pro[-1]["xm"] = "add.nc\tlc, r24, #-1"

    epi = [dict(sched.get(t, {})) for t in range(t_epi, t_end)]
    drain = [{} for _ in range(5)]
    store_ret = [
        {"s": "vst\ty1, [p0, #0]"},
        {"s": "vst\ty2, [p0, #128]"},
        {"s": "vst\ty3, [p0, #256]"},
        {"s": "vst\ty4, [p0, #384]", "xm": "ret\tlr"},
        {"xm": "mov\tr8, r26"},
        {"xm": "mov\tr9, r27"},
        {}, {}, {},
    ]

    lines = [
        f'\t.section\t.text.{fn_name},"ax",@progbits',
        f"\t.globl\t{fn_name}",
        "\t.p2align\t5",
        f"\t.type\t{fn_name},@function",
        f"{fn_name}:",
        "\tnopa ; nopxm ; nops",
    ]
    for b in setup:
        lines.append(fmt_bundle(b, full=False))
    for i, b in enumerate(pro):
        if i == len(pro) - 1:
            lines.append("\t.p2align\t5")
            lines.append(fmt_bundle(b, full=True))
        else:
            lines.append(fmt_bundle(b, full=False))
    lines.append(f".{fn_name}_loop:")
    for i, b in enumerate(body):
        if i == len(body) - 1:
            lines.append(f".{fn_name}_lend:")
        lines.append(fmt_bundle(b, full=True))
    for b in epi:
        lines.append(fmt_bundle(b, full=False))
    for b in drain:
        lines.append(fmt_bundle(b, full=False))
    for b in store_ret:
        lines.append(fmt_bundle(b, full=False))
    lines.append(f"\t.size\t{fn_name}, .-{fn_name}")
    return "\n".join(lines) + "\n"


def main():
    out = Path(__file__).with_name("vd_dot_mx33.s")
    header = (
        "// Generated by gen_vd_mx33_asm.py — do not hand-edit.\n"
        "// II = 8 cycles / 128 MX33 elements (100% V-slot) for vec_dot_proj_mxint8.\n\n"
    )
    variants = [
        ("vd_dot_mx33_chunk2_32", 32),
        ("vd_dot_mx33_chunk2_16", 16),
        ("vd_dot_mx33_chunk2_8", 8),
    ]
    body = "\n".join(emit_func(name, iters) for name, iters in variants)
    ss = []
    for name, _ in variants:
        ss.append(f'\t.section\t.stack_sizes,"o",@progbits,.text.{name}')
        ss.append(f"\t.long\t{name}")
        ss.append("\t.byte\t0")
    text = header + body + "\n" + "\n".join(ss) + "\n"
    out.write_text(text)

    peano = os.environ["PEANO"]
    with tempfile.TemporaryDirectory() as td:
        obj = Path(td) / "t.o"
        subprocess.run([f"{peano}/bin/clang", "--target=aie4", "-c", str(out), "-o", str(obj)], check=True)
        syms = subprocess.check_output([f"{peano}/bin/llvm-objdump", "-t", str(obj)], text=True)
        for name, _ in variants:
            m1 = re.search(rf"^([0-9a-f]+).*\s\.{name}_loop$", syms, re.M)
            m2 = re.search(rf"^([0-9a-f]+).*\s\.{name}_lend$", syms, re.M)
            a1, a2 = int(m1.group(1), 16), int(m2.group(1), 16)
            assert a1 % 32 == 0 and a2 % 32 == 0, f"{name}: unaligned loop={hex(a1)} lend={hex(a2)}"
            print(f"{name}: loop={hex(a1)} lend={hex(a2)} (32B aligned OK)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
