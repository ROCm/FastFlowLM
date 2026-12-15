# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Every non-skip precision.md row has a weights.md row with the same precision.

  python3 -I tools/check_tables.py [2B | 4B | <docs folder>]      (default 2B: docs/Qwen3.5-2B)
"""
import os
import re
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "2B"
if d in ("2B", "4B"):
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "Qwen3.5-" + d)
w = open(os.path.join(d, "weights.md")).read().split("\n")
miss, bad, n = set(), set(), 0
for line in open(os.path.join(d, "precision.md")):
    c = [x.strip() for x in line.split("|")]
    if len(c) < 11 or not re.match(r"^(\d+|D1)$", c[1]):
        continue
    q4, prec = c[3], c[9]
    if prec == "skip":
        continue
    n += 1
    g = re.sub(r"(layers|blocks)\.\d+\.", r"\1.{bid}.", q4)
    hf = re.sub(r"(layers|blocks)\.\d+\.", r"\1.{bid}.", c[2])
    base = g.rsplit(".", 1)[0]
    rows = [r for r in w if r.startswith("|") and (g in r or hf in r or (base + ".weight / .bias") in r)]
    if not rows:
        miss.add(g)
    elif not any(f"| {prec} |" in r for r in rows):
        bad.add((g, prec))
print(n, "rows checked; missing", sorted(miss), "precision differs", sorted(bad))
sys.exit(1 if miss or bad else 0)
