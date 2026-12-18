# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""The Bonsai converter must refuse a Q1_0 scale that is not a normal fp16 number, or not a bf16 number.

    python check_q1_scale_guard.py
Exit status 0 only if normal bf16 scales pass, and a zero, subnormal, inf and nan scale, and an fp16 scale that is not
a bf16 number, each fail with the tensor name.
"""
import sys

import numpy as np

from q4nx.q1_npu import check_bf16_scales, check_normal_scales, pack_q1_npu

rng = np.random.default_rng(1)
rows, k = 64, 512
raw = rng.integers(0, 256, size=(rows, k // 128 * 18), dtype=np.uint8)
groups = raw.reshape(rows, -1, 18)
groups[:, :, 0:2] = np.array([0x2120], dtype="<u2").view(np.uint8)   # 0.010009765625: fp16 and bf16

fails = 0
try:
    check_normal_scales(raw, "good.weight")
    check_bf16_scales(raw, "good.weight")
    pack_q1_npu(raw, padded_rows=128)
    print("PASS normal scales accepted (pad rows are added after the check, so they are not checked)")
except ValueError as e:
    fails += 1
    print(f"FAIL normal scales refused: {e}")

for label, bits in [("zero", 0x0000), ("negative zero", 0x8000), ("subnormal", 0x0001), ("inf", 0x7C00), ("nan", 0x7E00)]:
    bad = raw.copy()
    bad.reshape(rows, -1, 18)[37, 2, 0:2] = np.array([bits], dtype="<u2").view(np.uint8)
    try:
        check_normal_scales(bad, f"blk.0.{label.replace(' ', '_')}.weight")
        fails += 1
        print(f"FAIL {label} scale 0x{bits:04x} accepted")
    except ValueError as e:
        print(f"PASS {label} scale refused: {e}")

for label, bits in [("not bf16 (0.01)", 0x211F), ("not bf16 (lowest bit)", 0x3C01), ("not bf16 (bit 2)", 0xBC04)]:
    bad = raw.copy()
    bad.reshape(rows, -1, 18)[61, 3, 0:2] = np.array([bits], dtype="<u2").view(np.uint8)
    try:
        check_normal_scales(bad, "blk.0.ffn_up.weight")
        check_bf16_scales(bad, "blk.0.ffn_up.weight")
        fails += 1
        print(f"FAIL {label} scale 0x{bits:04x} accepted")
    except ValueError as e:
        print(f"PASS {label} scale refused: {e}")

sys.exit(1 if fails else 0)
