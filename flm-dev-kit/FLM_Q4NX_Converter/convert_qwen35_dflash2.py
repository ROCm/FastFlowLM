#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""A Qwen3.5 DFlash2 draft -> the draft package folder of a qwen3.5-dflash2 tag (or a DFlash draft of a Qwen3.5-9B
model: ornith-ai/Ornith-1.5-9B-DFlash -> ornith1.5-dflash:9b).

usage: convert_qwen35_dflash2.py <hf_dir> <out_dir> --vocab draft_vocab.txt --flm-version 1.0.17 [--ggml-lib libggml-base.so]

Writes <out_dir>/dflash_weight.q4nx (big matrices Q4_K, the rest BF16; needs libggml-base.so or GGML_BASE_LIB),
config.json (the upstream one plus "flm_version") and draft_vocab.txt (the pruned draft head's token ids, one per
line; the qwen3.5-dflash2 and ornith1.5-dflash tags share the 65,536 ids published with qwen3.5-dflash2:4b, same
tokenizer).
Check the weights with check_dflash2_q4nx.py <hf_dir>/model.safetensors <out_dir>/dflash_weight.q4nx.
"""
import argparse
import json
import os

from q4nx.models.qwen35_dflash2 import Qwen35DFlash2

ap = argparse.ArgumentParser()
ap.add_argument("hf_dir")
ap.add_argument("out_dir")
ap.add_argument("--vocab", required=True, help="draft_vocab.txt: token ids of the pruned draft head")
ap.add_argument("--flm-version", required=True, help="the first FLM release that runs the package")
ap.add_argument("--ggml-lib", default=None)
a = ap.parse_args()

ids = sorted({int(x) for x in open(a.vocab).read().split()})
if len(ids) % 32:
    raise SystemExit(f"{a.vocab}: {len(ids)} ids, the engine needs a multiple of 32")
os.makedirs(a.out_dir, exist_ok=True)
Qwen35DFlash2(a.hf_dir, a.ggml_lib).convert(a.out_dir)
cfg = json.load(open(os.path.join(a.hf_dir, "config.json")))
cfg["flm_version"] = a.flm_version
with open(os.path.join(a.out_dir, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
with open(os.path.join(a.out_dir, "draft_vocab.txt"), "w") as f:
    f.write("".join(f"{i}\n" for i in ids))
print(f"wrote {a.out_dir}: dflash_weight.q4nx, config.json, draft_vocab.txt ({len(ids)} ids)")
