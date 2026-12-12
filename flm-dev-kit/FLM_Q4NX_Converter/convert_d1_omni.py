#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Convert a LiquidAI d1-Omni HF directory to model.q4nx, vision_weight.q4nx, audio_weight.q4nx and config.json.

config.json lifts text_config to the top level (the backbone's shape, read by the engine like any LFM3 config) and
keeps the rest of the HF config: the d1_* keys, the special token ids and the vision and audio configs.
"""
import argparse
import json
from pathlib import Path

from q4nx.models.d1_omni import D1Omni


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()

    D1Omni(a.hf_dir).convert(a.out_dir)
    hf = json.loads((a.hf_dir / "config.json").read_text(encoding="utf-8"))
    config = dict(hf["text_config"])
    config.update({k: v for k, v in hf.items() if k != "text_config" and k not in config})
    config["flm_version"] = "1.0.16"
    (a.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
