#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash-2 draft) -> the draft package folder of muse-glimmer1.5-dflash2:30b.

usage: convert_muse_glimmer_dflash2.py <hf_dir> <out_dir> --vocab draft_vocab.txt --flm-version 1.0.17
                                       [--gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf] [--ggml-lib libggml-base.so]

With --gguf the weights come from the upstream QAT INT4 GGUF (Q4_K blocks repacked, no second quantization; the
shipping source). Without it the BF16 model.safetensors is quantized to Q4_K (needs libggml-base.so or GGML_BASE_LIB).
Writes <out_dir>/dflash_weight.q4nx, config.json (the upstream one plus "flm_version") and draft_vocab.txt (the
pruned draft head's token ids, one per line; Muse has its own tokenizer, so its own 65,536 ids).
Check the weights with check_muse_glimmer_dflash2_q4nx.py.
"""
import argparse
import json
import os

from q4nx.models.muse_glimmer_dflash2 import MuseGlimmerDFlash2

ap = argparse.ArgumentParser()
ap.add_argument("hf_dir")
ap.add_argument("out_dir")
ap.add_argument("--vocab", required=True, help="draft_vocab.txt: token ids of the pruned draft head")
ap.add_argument("--flm-version", required=True, help="the first FLM release that runs the package")
ap.add_argument("--gguf", default=None, help="the upstream QAT INT4 draft GGUF (weights source)")
ap.add_argument("--ggml-lib", default=None)
a = ap.parse_args()

ids = sorted({int(x) for x in open(a.vocab).read().split()})
if len(ids) % 32:
    raise SystemExit(f"{a.vocab}: {len(ids)} ids, the engine needs a multiple of 32")
os.makedirs(a.out_dir, exist_ok=True)
MuseGlimmerDFlash2(a.hf_dir, a.ggml_lib, gguf_path=a.gguf).convert(a.out_dir)
cfg = json.load(open(os.path.join(a.hf_dir, "config.json")))
cfg["flm_version"] = a.flm_version
with open(os.path.join(a.out_dir, "config.json"), "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
with open(os.path.join(a.out_dir, "draft_vocab.txt"), "w") as f:
    f.write("".join(f"{i}\n" for i in ids))
print(f"wrote {a.out_dir}: dflash_weight.q4nx, config.json, draft_vocab.txt ({len(ids)} ids)")
