#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Hand asm leaves for native 33-B MX33 o + state S streaming on Core MS0:
  - gdn_o_zero_asm():                   33 zero 64-B beats (528 words = 64 zero MX33 blocks) on MS0
  - gdn_o_even_asm(const float *o_lo):  rows 0..15: o_lo from [p0] + o_hi from ss[p2] -> 64 MX33 blocks on MS0 (II=2/blk)
  - gdn_o_odd_asm(const float *o_hi):   rows 16..31: o_lo from ss[p2] + o_hi from [p0] -> 64 MX33 blocks on MS0 (II=2/blk)
  - gdn_put32_asm(const float *p):      32 x 64-B vectors from [p0] -> MS0 (zero L1 over-read)
  - gdn_put1_asm(const float *p):       1 x 64-B vector from [p0] -> MS0
"""
import os
import subprocess
import sys

PEANO = os.environ.get("PEANO", "/opt/aietools/lnx64.o/tools/peano") + "/bin"


def wrap_fn(nm, body):
    out = [
        f"\t.section\t.text.{nm},\"ax\",@progbits",
        f"\t.globl\t{nm}",
        "\t.p2align\t5",
        f"\t.type\t{nm},@function",
        f"{nm}:",
    ]
    out += ["\t" + b for b in body]
    out += [
        "\t.p2align\t5",
        f".L{nm}_end:",
        f"\t.size\t{nm}, .L{nm}_end-{nm}",
        f"\t.section\t.stack_sizes,\"o\",@progbits,.text.{nm}",
        f"\t.long\t{nm}",
        "\t.byte\t0",
        "",
    ]
    return out


def flat_slots(step, ntrips, lo, hi):
    cyc = [{} for _ in range(hi - lo)]
    for u in range(ntrips):
        for o, sl, op in step(u):
            if lo <= o < hi:
                assert sl not in cyc[o - lo], (u, o, sl, cyc[o - lo], op)
                # Hardware rule: never co-issue vlda with stream read (ss/scd)
                cur = cyc[o - lo]
                cur[sl] = op
                vals = list(cur.values())
                assert not (any(v.startswith("vlda") for v in vals) and any("ss[" in v or "scd" in v for v in vals)), cur
    return cyc


def bundles(cyc):
    return [(" ;\t".join(d.values()) if d else "nop") for d in cyc]


def gen_zero():
    # 4 trips of 8 vmov ms, x0 (= 32) + 1 in ret bundle = 33 x 64 B = 528 zero words
    body = [
        "mova\tr0, #0",
        "mova\tr1, #3 ;\tvbcst.32\ty0, r0",
        "nop",
        ".Lo_zero_loop:",
        "vmov\tms, x0",
        "vmov\tms, x0",
        "vmov\tms, x0 ;\tjnz\tr1, #.Lo_zero_loop",
        "vmov\tms, x0 ;\tadd\tr1, r1, #-1",
        "vmov\tms, x0",
        "vmov\tms, x0",
        "vmov\tms, x0",
        "vmov\tms, x0",
        "vmov\tms, x0 ;\tret\tlr",
        "nop", "nop", "nop", "nop", "nop",
    ]
    return wrap_fn("gdn_o_zero_asm", body)


def gen_put1():
    body = [
        "nop", "nop",
        "vlda\tx0, [p0, #0]",
        "nop", "nop", "nop", "nop",
        "vmov\tms, x0 ;\tret\tlr",
        "nop", "nop", "nop", "nop", "nop",
    ]
    return wrap_fn("gdn_put1_asm", body)


def gen_put32():
    # 32 vectors: flat [0..37), pro [0..8), 3 trips of [8..16), epi [32..37) -> zero over-read
    step = lambda i: [(i, "a", f"vlda\tx{i % 8}, [p0], #64"), (i + 5, "s", f"vmov\tms, x{i % 8}")]
    full = flat_slots(step, 32, 0, 37)
    pro = flat_slots(step, 32, 0, 8)
    ker = flat_slots(step, 32, 8, 16)
    for w in (1, 2, 3):
        assert flat_slots(step, 32, 8 * w, 8 * w + 8) == ker
    epi = flat_slots(step, 32, 32, 37)
    assert pro + ker * 3 + epi == full
    ker[2]["c"] = "jnz\tr1, #.Lput32_loop"
    ker[3]["alu"] = "add\tr1, r1, #-1"
    epi[-1]["c"] = "ret\tlr"
    body = ["mova\tr1, #2", "nop"] + bundles(pro) + [".Lput32_loop:"] + bundles(ker) + bundles(epi) + ["nop"] * 5
    return wrap_fn("gdn_put32_asm", body)


def gen_even():
    # Rows 0..15: o_lo from [p0] + o_hi from ss[p2] (p2 = 0, spaced >= 2 cyc, disjoint from vlda) -> MS0
    def step(u):
        B = 16 * u
        return [
            (B + 0,  "a", "vlda\ty0, [p0], #128"),
            (B + 1,  "a", "vlda\ty1, [p0], #128"),
            (B + 2,  "b", "vmovb\ty2, ss[p2]"),
            (B + 4,  "b", "vmovb\ty3, ss[p2]"),
            (B + 5,  "s", "vmov.conv.mxint8.fp32\tms, y0, r0"),
            (B + 7,  "s", "vmov.conv.mxint8.fp32\tms, y1, r0"),
            (B + 8,  "a", "vlda\ty4, [p0], #128"),
            (B + 9,  "a", "vlda\ty5, [p0], #128"),
            (B + 9,  "s", "vmov.conv.mxint8.fp32\tms, y2, r0"),
            (B + 10, "b", "vmovb\ty6, ss[p2]"),
            (B + 11, "s", "vmov.conv.mxint8.fp32\tms, y3, r0"),
            (B + 12, "b", "vmovb\ty7, ss[p2]"),
            (B + 13, "s", "vmov.conv.mxint8.fp32\tms, y4, r0"),
            (B + 15, "s", "vmov.conv.mxint8.fp32\tms, y5, r0"),
            (B + 17, "s", "vmov.conv.mxint8.fp32\tms, y6, r0"),
            (B + 19, "s", "vmov.conv.mxint8.fp32\tms, y7, r0"),
        ]

    full = flat_slots(step, 8, 0, 132)
    pro = flat_slots(step, 8, 0, 20)
    ker = flat_slots(step, 8, 20, 36)
    for w in range(1, 7):
        assert flat_slots(step, 8, 16 * w + 4, 16 * w + 20) == ker
    epi = flat_slots(step, 8, 116, 132)
    assert pro + ker * 6 + epi == full
    assert sum("vlda" in d.get("a", "") for d in full) == 32
    assert sum("vmovb" in d.get("b", "") for d in full) == 32
    assert sum("vmov.conv" in d.get("s", "") for d in full) == 64
    assert not ker[2] and not ker[10]
    ker[2]["alu"] = "add\tr1, r1, #-1"
    ker[10]["c"] = "jnz\tr1, #.Lo_even_loop"
    epi[-1]["c"] = "ret\tlr"
    setup = ["mova\tp2, #0 ;\tmovx\tcrf2bconvebs, #2", "mova\tr0, #0", "mova\tr1, #6", "nop"]
    body = setup + bundles(pro) + [".Lo_even_loop:"] + bundles(ker) + bundles(epi) + ["nop"] * 5
    return wrap_fn("gdn_o_even_asm", body)


def gen_odd():
    # Rows 16..31: o_lo from ss[p2] (p2 = 0, spaced by >= 2 cyc, disjoint from vlda) + o_hi from [p0] -> MS0
    def step(u):
        B = 16 * u
        return [
            (B + 0,  "b", "vmovb\ty0, ss[p2]"),
            (B + 2,  "b", "vmovb\ty1, ss[p2]"),
            (B + 4,  "a", "vlda\ty2, [p0], #128"),
            (B + 5,  "a", "vlda\ty3, [p0], #128"),
            (B + 5,  "s", "vmov.conv.mxint8.fp32\tms, y0, r0"),
            (B + 7,  "s", "vmov.conv.mxint8.fp32\tms, y1, r0"),
            (B + 8,  "b", "vmovb\ty4, ss[p2]"),
            (B + 9,  "s", "vmov.conv.mxint8.fp32\tms, y2, r0"),
            (B + 10, "b", "vmovb\ty5, ss[p2]"),
            (B + 11, "s", "vmov.conv.mxint8.fp32\tms, y3, r0"),
            (B + 12, "a", "vlda\ty6, [p0], #128"),
            (B + 13, "a", "vlda\ty7, [p0], #128"),
            (B + 13, "s", "vmov.conv.mxint8.fp32\tms, y4, r0"),
            (B + 15, "s", "vmov.conv.mxint8.fp32\tms, y5, r0"),
            (B + 17, "s", "vmov.conv.mxint8.fp32\tms, y6, r0"),
            (B + 19, "s", "vmov.conv.mxint8.fp32\tms, y7, r0"),
        ]

    full = flat_slots(step, 8, 0, 132)
    pro = flat_slots(step, 8, 0, 20)
    ker = flat_slots(step, 8, 20, 36)
    for w in range(1, 7):
        assert flat_slots(step, 8, 16 * w + 4, 16 * w + 20) == ker
    epi = flat_slots(step, 8, 116, 132)
    assert pro + ker * 6 + epi == full
    assert sum("vmovb" in d.get("b", "") for d in full) == 32
    assert sum("vlda" in d.get("a", "") for d in full) == 32
    assert sum("vmov.conv" in d.get("s", "") for d in full) == 64
    assert not ker[2] and not ker[10]
    ker[2]["alu"] = "add\tr1, r1, #-1"
    ker[10]["c"] = "jnz\tr1, #.Lo_odd_loop"
    epi[-1]["c"] = "ret\tlr"

    setup = ["mova\tp2, #0 ;\tmovx\tcrf2bconvebs, #2", "mova\tr0, #0", "mova\tr1, #6", "nop"]
    body = setup + bundles(pro) + [".Lo_odd_loop:"] + bundles(ker) + bundles(epi) + ["nop"] * 5
    return wrap_fn("gdn_o_odd_asm", body)


def main():
    out_s = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "o_asm.s")
    lines = ["\t.text"] + gen_zero() + gen_put1() + gen_put32() + gen_even() + gen_odd()
    txt = "// Generated by gen_o_asm.py. Do not edit.\n" + "\n".join(lines) + "\n"
    probe = f"/tmp/gen_o_asm_{os.getpid()}.o"
    with open(out_s, "w") as f:
        f.write(txt)
    subprocess.run([f"{PEANO}/clang++", "--target=aie4-none-unknown-elf", "-c", out_s, "-o", probe], check=True)
    sz = subprocess.run([f"{PEANO}/llvm-size", "-A", probe], check=True, capture_output=True, text=True).stdout
    os.remove(probe)
    print("o_asm.s OK: " + " ".join(l for l in sz.splitlines() if ".text" in l))


if __name__ == "__main__":
    main()
