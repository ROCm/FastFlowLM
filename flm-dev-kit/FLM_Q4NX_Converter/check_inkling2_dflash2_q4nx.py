#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Unpack every tensor of an Inkling-2-Mini-DFlash2 dflash_weight.q4nx and compare it with the HF checkpoint.

usage: check_inkling2_dflash2_q4nx.py <hf model.safetensors> <dflash_weight.q4nx> [--max-l2 0.012] [--dump-pt out.pt]
bfp16 matrices: relative L2 <= --max-l2 (int8 mantissas give ~0.004-0.008) and shape/dtype as specified; BF16 tensors
exact. --dump-pt writes the unpacked fp32 weights (HF names) so the acceptance replay can use exactly what the package holds.
Exit 1 on any violation.
"""
import argparse
import sys

import torch
from safetensors import safe_open

from q4nx.models.inkling2_dflash2 import Inkling2DFlash2, bfp16_unpack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf")
    ap.add_argument("pkg")
    ap.add_argument("--max-l2", type=float, default=0.012)
    ap.add_argument("--dump-pt", default=None)
    a = ap.parse_args()
    src, pkg = safe_open(a.hf, "pt"), safe_open(a.pkg, "pt")
    bad, dump = 0, {}
    for k in sorted(src.keys()):
        w, q = src.get_tensor(k), pkg.get_tensor("model." + k)
        if Inkling2DFlash2.is_matmul(k):
            n, c = w.shape
            ok = q.dtype == torch.uint8 and tuple(q.shape) == (n, c // 8, 9)
            d = bfp16_unpack(q) if ok else None
            e = ((d - w.float()).norm() / w.float().norm()).item() if ok else float("nan")
            ok = ok and e <= a.max_l2
            print(f"{'ok ' if ok else 'BAD'} {k:62s} bfp16 relL2 {e:.5f}", flush=True)
            dump[k] = d
        else:
            ok = q.dtype == torch.bfloat16 and q.shape == w.shape and torch.equal(q, w.to(torch.bfloat16))
            print(f"{'ok ' if ok else 'BAD'} {k:62s} BF16 exact", flush=True)
            dump[k] = q.float()
        bad += not ok
    if a.dump_pt:
        torch.save({k: (v.float() if v is not None else v) for k, v in dump.items()}, a.dump_pt)
    print("violations:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
