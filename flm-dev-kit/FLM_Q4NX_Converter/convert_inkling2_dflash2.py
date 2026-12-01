#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""incoai/Inkling-2-Mini-DFlash2 -> <out>/dflash_weight.q4nx (big matrices in bfp16, or Q4_K with --q4k) + config.json copied.

usage: convert_inkling2_dflash2.py <hf_dir> <out_dir> [--q4k]
"""
import argparse
import os
import shutil

from q4nx.models.inkling2_dflash2 import Inkling2DFlash2

ap = argparse.ArgumentParser()
ap.add_argument("hf_dir")
ap.add_argument("out_dir")
ap.add_argument("--q4k", action="store_true", help="big matrices as Q4_K (needs libggml-base.so, or GGML_BASE_LIB)")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
Inkling2DFlash2(a.hf_dir, matmul_format="q4k" if a.q4k else "bfp16").convert(a.out_dir)
shutil.copy(os.path.join(a.hf_dir, "config.json"), os.path.join(a.out_dir, "config.json"))
