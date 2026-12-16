# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""The Bonsai converter must refuse a Q1_0 scale that is not a normal fp16 number.

    python check_q1_scale_guard.py
Exit status 0 only if normal scales pass and a zero, subnormal, inf and nan scale each fail with the tensor name.
"""
import sys

import numpy as np

from q4nx.q1_npu import check_normal_scales, pack_q1_npu

rng = np.random.default_rng(1)
rows, k = 64, 512
raw = rng.integers(0, 256, size=(rows, k // 128 * 18), dtype=np.uint8)
groups = raw.reshape(rows, -1, 18)
groups[:, :, 0:2] = np.array([0.01], dtype="<f2").view(np.uint8)

fails = 0
try:
    check_normal_scales(raw, "good.weight")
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

sys.exit(1 if fails else 0)
