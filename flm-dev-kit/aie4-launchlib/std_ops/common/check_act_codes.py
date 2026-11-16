#!/usr/bin/env python3
#
# common/check_act_codes.py -- the generated params headers of mvm, mvm_glu and
# all images of mm have the codes of common/act_codes.py.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
"""Usage: python3 common/check_act_codes.py   (run `make gen` in mvm and mm first)
Reads <op>/build/gen/*_params.hpp. Exit 1 if a header has other codes."""

import glob
import os
import re
import sys

import act_codes

HERE = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.dirname(HERE)
WANT = {"ACT_NONE": act_codes.ACT_NONE, "ACT_GELU": act_codes.ACT_GELU, "ACT_SILU": act_codes.ACT_SILU}

bad = 0
files = []
for op in ("mvm", "mm"):
    files += sorted(glob.glob(f"{QUEUE}/{op}/build/gen/*_params.hpp"))
if not files:
    sys.exit("check_act_codes: no header (run make gen in mvm and mm)")
for f in files:
    text = open(f).read()
    got = {k: int(v) for k, v in re.findall(r"inline constexpr int (ACT_\w+) = (\d+);", text)}
    ok = got == WANT
    bad += not ok
    print(f"{os.path.relpath(f, QUEUE):40s} {got}  {'OK' if ok else 'WRONG, want ' + str(WANT)}")
print(f"check_act_codes: {len(files)} headers, {bad} wrong")
sys.exit(1 if bad else 0)
