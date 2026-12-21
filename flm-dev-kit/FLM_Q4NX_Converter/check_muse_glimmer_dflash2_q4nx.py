#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Dequantize every tensor of a muse-glimmer1.5-dflash2 dflash_weight.q4nx and compare it with its source.

usage: check_muse_glimmer_dflash2_q4nx.py <dflash_weight.q4nx> --gguf <QAT draft GGUF> [--max-l2 0.01] [--dump-pt out.pt]
       check_muse_glimmer_dflash2_q4nx.py <dflash_weight.q4nx> --hf <model.safetensors> [--max-l2 0.09]
QAT source: the Q4_K matrices are repacked, so they must match the GGUF's dequantized values up to the (BF16 S',
uint8 s') re-fit of the FLM q4_k block (relative L2 <= 0.01); every other tensor equals the GGUF value rounded to
BF16. BF16 source: Q4_K relative L2 <= 0.09 (the quantizer gives ~0.07), BF16 tensors exact.
Also checks that the package holds exactly the 81 tensors of the draft. --dump-pt writes the unpacked fp32 weights
(HF names) so the acceptance replay can use what the package holds. Exit 1 on any violation.
"""
import argparse
import sys

import numpy as np
import torch
from safetensors import safe_open

from check_dflash2_q4nx import dequant_q4k, is_matmul


def source_tensors(a):
    """Yield (HF name, fp32 reference) from the GGUF or the safetensors."""
    if a.gguf:
        from gguf import GGUFReader, dequantize
        from q4nx.models.muse_glimmer_dflash2 import gguf_to_hf_name
        for t in GGUFReader(a.gguf).tensors:
            shape = tuple(int(x) for x in reversed(t.shape))
            w = np.ascontiguousarray(dequantize(t.data, t.tensor_type)).reshape(shape)
            yield gguf_to_hf_name(t.name), torch.from_numpy(w).float()
    else:
        f = safe_open(a.hf, "pt")
        for k in sorted(f.keys()):
            yield k, f.get_tensor(k).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gguf")
    src.add_argument("--hf")
    ap.add_argument("--max-l2", type=float, default=None)
    ap.add_argument("--dump-pt", default=None)
    a = ap.parse_args()
    max_l2 = a.max_l2 if a.max_l2 is not None else (0.01 if a.gguf else 0.09)
    pkg = safe_open(a.pkg, "pt")
    bad, seen, dump = 0, set(), {}
    for k, w in source_tensors(a):
        seen.add("model." + k)
        q = pkg.get_tensor("model." + k)
        if is_matmul(k):
            d = torch.from_numpy(dequant_q4k(q, *w.shape))
            e = ((d - w).norm() / w.norm()).item()
            ok = e <= max_l2
            print(f"{'ok ' if ok else 'BAD'} {k:56s} Q4_K relL2 {e:.5f}", flush=True)
            dump[k] = d
        else:
            ok = q.dtype == torch.bfloat16 and q.shape == w.shape and torch.equal(q, w.to(torch.bfloat16))
            print(f"{'ok ' if ok else 'BAD'} {k:56s} BF16 exact", flush=True)
            dump[k] = q.float()
        bad += not ok
    extra = set(pkg.keys()) - seen
    if extra or len(seen) != 81:
        print(f"BAD tensor set: {len(seen)} from the source (want 81), extra in the package: {sorted(extra)}")
        bad += 1
    if a.dump_pt:
        torch.save(dump, a.dump_pt)
    print("violations:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
