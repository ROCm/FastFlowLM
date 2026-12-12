# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Package the HF d1-omni-600M checkpoint (FP32) as a FastFlowLM NPU2 folder (D1-Omni-600M-NPU2).

    model.safetensors      every matmul weight (2-D Linear weights, the head's in_proj_weight, the audio 1x1
                           pointwise convs) and the token embedding as bf16 (round to nearest even of the FP32
                           value); every other tensor (norms, biases, depthwise / subsampling convs, position tables,
                           type_emb, BatchNorm statistics) kept FP32. All under their HF names, shapes unchanged.
    config.json            the HF config.json, plus "flm_version" when --flm-version is given
    tokenizer.json         copied from the HF folder
    tokenizer_config.json  copied from the HF folder

    python package_d1_omni.py --hf DIR --out DIR [--flm-version X.Y.Z]

Why bf16 and not q4nx: the model was trained in FP32 and its decisions sit close to 0.5 more often than an LLM's
next token; Q4 weights flip ~15 % of the answers and Q8_0 more than bf16 does, so the engine packs these bf16
weights to bfp16 once at load and multiplies with fp32 accumulation.
"""
import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def is_matmul_weight(name: str, shape) -> bool:
    """True for the tensors the NPU multiplies with (stored bf16)."""
    if name == "encoder.embed_tokens.weight":
        return True
    if "position_embedding" in name or "type_emb" in name:
        return False
    if name.endswith("in_proj_weight"):
        return True
    if not name.endswith(".weight"):
        return False
    # Linear [N, K] or a 1x1 conv [N, K, 1]; depthwise [C, 1, k] and 2-D convs [C, 1, 3, 3] stay FP32
    return len(shape) == 2 and min(shape) >= 64 or len(shape) == 3 and shape[-1] == 1 and shape[1] > 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, help="HF LiquidAI/d1-omni-600M folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flm-version", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    tensors, n16, n32 = {}, 0, 0
    with safe_open(os.path.join(args.hf, "model.safetensors"), "pt") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            if t.dtype == torch.int64:       # BatchNorm num_batches_tracked: unused at inference
                continue
            if is_matmul_weight(name, tuple(t.shape)):
                tensors[name] = t.to(torch.bfloat16).contiguous()
                n16 += t.numel()
            else:
                tensors[name] = t.float().contiguous()
                n32 += t.numel()
    save_file(tensors, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})

    with open(os.path.join(args.hf, "config.json")) as f:
        cfg = json.load(f)
    cfg.pop("auto_map", None)               # no Python code ships with the NPU folder
    if args.flm_version:
        cfg["flm_version"] = args.flm_version
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(os.path.join(args.hf, name), os.path.join(args.out, name))
    size = os.path.getsize(os.path.join(args.out, "model.safetensors"))
    print(f"{len(tensors)} tensors: {n16:,} bf16 + {n32:,} fp32 values, model.safetensors {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
