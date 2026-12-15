#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Compare an embeddinggemma-2 model.q4nx with its HF checkpoint (text tensors)."""
import argparse
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from check_lfm3_dspark_q4nx import unpack_matmul
from q4nx.models.embedding_gemma2 import HOST_MATMULS, PREFIX, EmbeddingGemma2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf", help="source model.safetensors")
    ap.add_argument("pkg", help="converted model.q4nx")
    ap.add_argument("--max-l2-bfp16", type=float, default=0.012)
    ap.add_argument("--max-l2-q4k", type=float, default=0.09)
    ap.add_argument("--dump", help="write the dequantized weights (fp32, HF tensor names) as safetensors")
    a = ap.parse_args()
    bad, dump = 0, {}
    with safe_open(a.hf, "pt") as src, safe_open(a.pkg, "pt") as pkg:
        meta = pkg.metadata() or {}
        fmt = meta.get("matmul_format")
        if meta.get("arch") != "embedding_gemma2" or fmt not in ("bfp16", "q4k"):
            ap.error(f"invalid metadata: {meta}")
        names = [k for k in src.keys() if k.startswith(PREFIX)]
        expected = {EmbeddingGemma2.q4nx_name(k) for k in names}
        actual = set(pkg.keys())
        if actual != expected:
            ap.error(f"missing tensors: {sorted(expected - actual)}, unexpected tensors: {sorted(actual - expected)}")

        max_l2 = a.max_l2_q4k if fmt == "q4k" else a.max_l2_bfp16
        for k in sorted(names):
            w = src.get_tensor(k)
            q = pkg.get_tensor(EmbeddingGemma2.q4nx_name(k))
            if EmbeddingGemma2.is_matmul(k):
                f = "bfp16" if k.endswith(HOST_MATMULS) else fmt
                d = unpack_matmul(q, w.shape, f)
                ref = w.float()
                e = (d - ref).norm() / ref.norm().clamp_min(1e-30) if d is not None else float("nan")
                ok, detail = e <= (a.max_l2_bfp16 if f == "bfp16" else max_l2), f"{f} relL2 {e:.5f}"
            else:
                d, detail = q, "BF16 exact"
                ok = q.dtype == torch.bfloat16 and q.shape == w.shape and torch.equal(
                    q.view(torch.int16), w.to(torch.bfloat16).view(torch.int16))
            print(f"{'ok ' if ok else 'BAD'} {k:72s} {detail}", flush=True)
            bad += not ok
            if a.dump and d is not None:
                dump[k] = d.float().contiguous()

    if a.dump and not bad:
        save_file(dump, a.dump)
    print("violations:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
