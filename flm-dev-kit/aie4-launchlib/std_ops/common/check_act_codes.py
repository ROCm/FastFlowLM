#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Check generated ACT_* codes across mvm, mm, and dqmm."""

import glob
import os
import re
import sys

import act_codes

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.dirname(HERE)
BASE = {"ACT_NONE": act_codes.ACT_NONE, "ACT_GELU": act_codes.ACT_GELU, "ACT_SILU": act_codes.ACT_SILU}
WITH_SIG = {**BASE, "ACT_SIGMOID": act_codes.ACT_SIGMOID}

bad = 0
files = []
for op in ("mvm", "mm", "dqmm"):
    for pat in (f"{QUEUE}/{op}/build/*/gen/*_params.hpp",
                f"{QUEUE}/{op}/build/gen/*_params.hpp",
                f"{QUEUE}/{op}/*/build/gen/*_params.hpp"):
        files += sorted(glob.glob(pat))
files = sorted(set(files))
if not files:
    sys.exit("check_act_codes: no header (run make gen in mvm, mm, dqmm)")
for f in files:
    text = open(f).read()
    got = {k: int(v) for k, v in re.findall(r"inline constexpr int (ACT_\w+) = (\d+);", text)}
    if not got and ("q8" in f or "mxw" in f):
        continue
    want = WITH_SIG
    ok = got == want
    bad += not ok
    print(f"{os.path.relpath(f, QUEUE):50s} {got}  {'OK' if ok else 'WRONG, want ' + str(want)}")
print(f"check_act_codes: {len(files)} headers, {bad} wrong")
sys.exit(1 if bad else 0)
