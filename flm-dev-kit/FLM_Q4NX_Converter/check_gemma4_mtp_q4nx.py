#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Unpack every tensor of a Gemma4 MTP mtp_weight.q4nx and compare it with the HF checkpoint.

usage: check_gemma4_mtp_q4nx.py <hf model.safetensors> <mtp_weight.q4nx>
Linear matrices (`n32_k256_kmajor`) are unpacked to [N, K] BF16 and checked exact; embeddings,
norms/scalars, and token_ordering are checked exact as well. Exit 1 on any violation.
"""
import argparse
import sys

import torch
from safetensors import safe_open

from q4nx.models.gemma4_mtp import COL_BLOCK, ROW_BLOCK, Gemma4MTP, unpack_n32_k256_kmajor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf")
    ap.add_argument("pkg")
    a = ap.parse_args()
    src, pkg = safe_open(a.hf, "pt"), safe_open(a.pkg, "pt")
    bad = 0
    for k in sorted(src.keys()):
        w, q = src.get_tensor(k), pkg.get_tensor(k)
        if Gemma4MTP.is_matmul(k):
            n, c = w.shape
            ok = q.dtype == torch.bfloat16 and tuple(q.shape) == (n // ROW_BLOCK, c // COL_BLOCK, COL_BLOCK, ROW_BLOCK)
            if ok:
                u = unpack_n32_k256_kmajor(q)
                ok = torch.equal(u.view(torch.uint16), w.to(torch.bfloat16).contiguous().view(torch.uint16))
            print(f"{'ok ' if ok else 'BAD'} {k:55s} n32_k256_kmajor exact", flush=True)
        elif w.dtype == torch.int64:
            ok = q.dtype == torch.int64 and q.shape == w.shape and torch.equal(q, w)
            print(f"{'ok ' if ok else 'BAD'} {k:55s} I64 exact", flush=True)
        else:
            ok = (
                q.dtype == torch.bfloat16
                and q.shape == w.shape
                and torch.equal(q.view(torch.uint16), w.to(torch.bfloat16).contiguous().view(torch.uint16))
            )
            print(f"{'ok ' if ok else 'BAD'} {k:55s} BF16 exact", flush=True)
        bad += not ok
    print("violations:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
