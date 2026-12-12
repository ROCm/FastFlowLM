# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""A transformers ParakeetForTDT checkpoint (fp32) -> the engine's package: model.safetensors with bf16 matrices and fp32
vectors, plus the json files copied unchanged.

    python -I make_package.py --src <checkpoint folder> --out <package folder>
"""
import argparse
import hashlib
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file

WEIGHTS = "model.safetensors"
COPIED_FILES = ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json",
                "generation_config.json")
KEEP_FP32_SUFFIXES = (".bias_u", ".bias_v")
WEIGHT_RULE = ("floating tensors with 2+ dims -> bf16 (round to nearest even from fp32); "
               "1-D tensors and self_attn.bias_u / bias_v -> fp32 unchanged; integer tensors unchanged")


def goes_to_bf16(name, tensor):
    if not tensor.is_floating_point():
        return False
    if name.endswith(KEEP_FP32_SUFFIXES):
        return False
    return tensor.dim() >= 2


def convert(tensors):
    out = {}
    for name in sorted(tensors):
        tensor = tensors[name]
        if goes_to_bf16(name, tensor):
            assert tensor.dtype == torch.float32, (name, tensor.dtype)
            out[name] = tensor.to(torch.bfloat16).contiguous()
        else:
            out[name] = tensor.contiguous()
    return out


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def sort_header_metadata(path):
    with open(path, "r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        raw = f.read(size)
        header = json.loads(raw, object_pairs_hook=dict)
        header["__metadata__"] = dict(sorted(header["__metadata__"].items()))
        text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        assert len(text) <= size, (len(text), size)
        f.seek(8)
        f.write(text.ljust(size, b" "))


def count_by_dtype(tensors):
    counts = {}
    for tensor in tensors.values():
        key = str(tensor.dtype).replace("torch.", "")
        counts[key] = counts.get(key, 0) + 1
    return counts


def main():
    p = argparse.ArgumentParser(description="fp32 transformers checkpoint -> FLM package (bf16 matrices, fp32 vectors)")
    p.add_argument("--src", required=True, help="the transformers checkpoint folder (fp32 model.safetensors, json files)")
    p.add_argument("--out", required=True, help="the package folder to write")
    p.add_argument("--source", default="nvidia/parakeet-tdt-0.6b-v2 converted with transformers convert_nemo_to_hf.py",
                   help="the metadata's source line")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    src_weights = os.path.join(a.src, WEIGHTS)
    tensors = load_file(src_weights)
    packed = convert(tensors)
    metadata = {
        "format": "pt",
        "weight_rule": WEIGHT_RULE,
        "source": a.source,
        "source_sha256": sha256_of(src_weights),
    }
    save_file(packed, os.path.join(a.out, WEIGHTS), metadata=metadata)
    sort_header_metadata(os.path.join(a.out, WEIGHTS))

    for name in COPIED_FILES:
        shutil.copyfile(os.path.join(a.src, name), os.path.join(a.out, name))

    print(json.dumps({"tensors": len(packed), "dtypes": count_by_dtype(packed)}))
    total = 0
    for name in sorted(os.listdir(a.out)):
        path = os.path.join(a.out, name)
        size = os.path.getsize(path)
        total += size
        print(f"{name:26s} {size:>14,d}  {sha256_of(path)}")
    print(f"{'total':26s} {total:>14,d}")


if __name__ == "__main__":
    main()
