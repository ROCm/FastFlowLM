#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Compare an LFM3 DSpark Q4NX package with its HF checkpoint."""
import argparse
import sys

import torch
from safetensors import safe_open

from check_dflash2_q4nx import CB, RB, dequant_q4k
from q4nx.models.inkling2_dflash2 import BFP16_BYTES, BFP16_GROUP, bfp16_unpack
from q4nx.models.lfm3_dspark import LFM3DSpark


def unpack_matmul(q, shape, fmt):
    n, k = shape
    if fmt == "q4k":
        if q.dtype == torch.int8 and q.shape == (n // RB, k // CB, 4736):
            return torch.from_numpy(dequant_q4k(q, n, k))
    elif q.dtype == torch.uint8 and q.shape == (n, k // BFP16_GROUP, BFP16_BYTES):
        return bfp16_unpack(q)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf", help="source model.safetensors")
    ap.add_argument("pkg", help="converted dspark_weight.q4nx")
    ap.add_argument("--max-l2-bfp16", type=float, default=0.012)
    ap.add_argument("--max-l2-q4k", type=float, default=0.09)
    ap.add_argument("--dump-pt", help="write dequantized weights with HF tensor names for acceptance replay")
    a = ap.parse_args()
    bad, dump = 0, {}
    with safe_open(a.hf, "pt") as src, safe_open(a.pkg, "pt") as pkg:
        meta = pkg.metadata() or {}
        fmt = meta.get("matmul_format")
        if meta.get("arch") != "lfm3_dspark" or fmt not in ("bfp16", "q4k"):
            ap.error(f"invalid DSpark metadata: {meta}")
        expected = {LFM3DSpark.q4nx_name(k) for k in src.keys() if k != "t2d"}
        actual = set(pkg.keys())
        if actual != expected:
            ap.error(f"missing tensors: {sorted(expected - actual)}, unexpected tensors: {sorted(actual - expected)}")

        max_l2 = a.max_l2_q4k if fmt == "q4k" else a.max_l2_bfp16
        for k in sorted(src.keys()):
            w = src.get_tensor(k)
            if k == "t2d":
                d2t = pkg.get_tensor(LFM3DSpark.q4nx_name("d2t"))
                ok = d2t.ndim == 1 and torch.equal(torch.arange(d2t.numel()) + d2t, w.nonzero().flatten())
                d, detail = w, "derived from d2t"
            else:
                q = pkg.get_tensor(LFM3DSpark.q4nx_name(k))
                if LFM3DSpark.is_matmul(k):
                    d = unpack_matmul(q, w.shape, fmt)
                    ref = w.float()
                    e = (d - ref).norm() / ref.norm().clamp_min(1e-30) if d is not None else float("nan")
                    ok, detail = e <= max_l2, f"{fmt} relL2 {e:.5f}"
                elif k == "d2t":
                    d, detail = q, "I32 exact"
                    ok = q.dtype == torch.int32 and torch.equal(q, w)
                else:
                    ref_bf16 = w.to(torch.bfloat16)
                    d, detail = q, "BF16 exact"
                    ok = (
                        q.dtype == torch.bfloat16
                        and q.shape == ref_bf16.shape
                        and torch.equal(q.view(torch.int16), ref_bf16.view(torch.int16))
                    )
            print(f"{'ok ' if ok else 'BAD'} {k:62s} {detail}", flush=True)
            bad += not ok
            if a.dump_pt and d is not None:
                dump[k] = d

    if a.dump_pt and not bad:
        torch.save(dump, a.dump_pt)
    print("violations:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
