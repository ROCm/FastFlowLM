#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Convert an LFM3 DSpark HF directory to dspark_weight.q4nx and config.json."""
import argparse
import json
from pathlib import Path

from q4nx.models.lfm3_dspark import LFM3DSpark


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    formats = ap.add_mutually_exclusive_group()
    formats.add_argument("--bfp16", dest="matmul_format", action="store_const", const="bfp16", help="default")
    formats.add_argument("--q4k", dest="matmul_format", action="store_const", const="q4k",
                         help="needs libggml-base.so or GGML_BASE_LIB")
    ap.set_defaults(matmul_format="bfp16")
    a = ap.parse_args()

    LFM3DSpark(a.hf_dir, matmul_format=a.matmul_format).convert(a.out_dir)
    config = json.loads((a.hf_dir / "config.json").read_text(encoding="utf-8"))
    config["flm_version"] = "1.0.15"
    (a.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
