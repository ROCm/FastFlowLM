#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Convert LiquidAI d1-3B (HF directory + the d1-3B-GGUF Q4_K_M and Q8_0 files) to model.q4nx, vision_weight.q4nx
and config.json.

config.json lifts text_config to the top level (the backbone's shape) and keeps the rest of the HF config: the
special token ids, the image processor keys and vision_config. flm_version is the oldest flm that runs the package.
The d1_* keys are the contract FLM serves (d1_attention "tree": the prefix a trunk, each question a branch, at most
d1_set_size branches a sequence; d1_vision_max_pixels: runner.VISION_MAX_PIXELS). The tokenizer, chat template and
processor files are copied as they are.
"""
import argparse
import json
import shutil
from pathlib import Path

COPIED = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json")

from q4nx.models.d1_lfm2 import D1LFM2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("gguf_dir", type=Path, help="holds d1-3B-Q4_K_M.gguf and d1-3B-Q8_0.gguf")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--flm-version", default="1.0.17", help="flm_version written to config.json")
    a = ap.parse_args()

    D1LFM2(a.hf_dir, a.gguf_dir / "d1-3B-Q4_K_M.gguf", a.gguf_dir / "d1-3B-Q8_0.gguf").convert(a.out_dir)
    hf = json.loads((a.hf_dir / "config.json").read_text(encoding="utf-8"))
    config = dict(hf["text_config"])
    config.update({k: v for k, v in hf.items() if k != "text_config" and k not in config})
    config.update({"d1_attention": "tree", "d1_set_size": 16, "d1_vision_max_pixels": 1024 * 1024})
    config["flm_version"] = a.flm_version
    (a.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name in COPIED:
        shutil.copyfile(a.hf_dir / name, a.out_dir / name)


if __name__ == "__main__":
    main()
