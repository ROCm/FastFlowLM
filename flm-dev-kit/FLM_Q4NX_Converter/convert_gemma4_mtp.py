#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""google/gemma-4-{E2B,E4B}-it-assistant -> <out>/mtp_weight.q4nx + config.json (with flm_version).

usage: convert_gemma4_mtp.py <hf_dir> <out_dir>
"""
import argparse
import json
import os
from pathlib import Path

from q4nx.models.gemma4_mtp import Gemma4MTP

ap = argparse.ArgumentParser()
ap.add_argument("hf_dir")
ap.add_argument("out_dir")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
Gemma4MTP(a.hf_dir).convert(a.out_dir)
config = json.loads((Path(a.hf_dir) / "config.json").read_text(encoding="utf-8"))
config["flm_version"] = "1.0.16"
(Path(a.out_dir) / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
