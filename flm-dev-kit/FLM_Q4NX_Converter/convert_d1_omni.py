#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Convert a LiquidAI d1 HF directory (d1-Omni-2B, d1-2B) to model.q4nx, vision_weight.q4nx, audio_weight.q4nx
(when the checkpoint has audio) and config.json.

config.json lifts text_config to the top level (the backbone's shape, read by the engine like any LFM3 config) and
keeps the rest of the HF config: the d1_* keys, the special token ids and the vision and audio configs.
flm_version is the oldest flm that runs the package (d1-Omni-2B: 1.0.16, d1-2B: 1.0.17).
--weights bfp16 stores the linears pre-packed in the engine's bfp16 tiles (flm 1.0.17 or later; d1-2B ships so).
"""
import argparse
import json
from pathlib import Path

from q4nx.models.d1_omni import D1Omni


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--flm-version", default="1.0.16", help="flm_version written to config.json")
    ap.add_argument("--weights", choices=("bf16", "bfp16"), default="bf16",
                    help="matmul weights in BF16 (packed at load) or pre-packed bfp16 tiles")
    a = ap.parse_args()

    D1Omni(a.hf_dir, a.weights).convert(a.out_dir)
    hf = json.loads((a.hf_dir / "config.json").read_text(encoding="utf-8"))
    config = dict(hf["text_config"])
    config.update({k: v for k, v in hf.items() if k != "text_config" and k not in config})
    config["flm_version"] = a.flm_version
    (a.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
