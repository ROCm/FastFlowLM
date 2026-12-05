#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Offline pre-quantizer & Hugging Face release packager for Qwen4-35B-A3B-NPU2.

Generates ready-to-run FLM store packages with zero startup re-quantization overhead:
  - `q4` (lossless Q4_K, ~19.8 GiB RAM, 32 GB+ systems)
  - `q3` (mixed Q3_A64 layers 4..35, ~16.4 GiB RAM, 24 GB+ systems, 14.6 tok/s)
  - `q2_hq` (16GB Max-Quality: Q3_A64 edges + down_proj, Q2_A32_256 up/gate + imatrix, ~12.8 GiB RSS)
  - `q2` (16GB Sweet-Spot: Q3_A64 edges, Q2_A32_256 middle layers + imatrix, ~12.0 GiB RSS)
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
QUANT_BIN = REPO_ROOT / "flm-dev-kit" / "FLM_DLL" / "build" / "qwen4_moe_npu" / "bin" / "qwen4_q4nx_quantizer"

PROFILE_SPECS = {
    "q3": {
        "dir_suffix": "Qwen4-35B-A3B-NPU2-Q3",
        "tag": "qwen4-moe:35b-a3b-q3",
        "ram": "~16.4 GiB (~4.9 GiB pinned NPU BOs) — Recommended 24 GB+ RAM",
        "quant_desc": "Mixed Q3_A64 (3.50 bpw, imatrix-weighted) on middle routed MoE experts (layers 4..35); edge layers 0..3 & 36..39, dense/attn/DeltaNet/shared/lm_head/MTP kept in lossless Q4_K/BF16.",
        "mtp_profile": None,
    },
    "q2_hq": {
        "dir_suffix": "Qwen4-35B-A3B-NPU2-16GB",
        "tag": "qwen4-moe:35b-a3b-16gb",
        "ram": "~12.8 GiB RSS (~14.1 GiB incl. ~1.3 GiB pinned NPU BOs) — Fits 16 GB RAM PCs with zero swap",
        "quant_desc": "Dynamic 16GB High-Quality: all dense/attn/DeltaNet/shared/lm_head/MTP-dense in lossless Q4_K/BF16; edge layers 0..3 & 36..39, ALL 40 down_proj, and MTP routed experts in Q3_A64 (3.50 bpw); middle up/gate experts in imatrix-calibrated Q2_A32_256 (2.625 bpw, MSE-ALS group-32).",
        "mtp_profile": "mtp_q3",
    },
    "q2": {
        "dir_suffix": "Qwen4-35B-A3B-NPU2-16GB-Lite",
        "tag": "qwen4-moe:35b-a3b-16gb-lite",
        "ram": "~12.0 GiB RSS (~13.2 GiB incl. ~1.3 GiB pinned NPU BOs) — Fits 16 GB RAM PCs with extra OS headroom",
        "quant_desc": "Dynamic 16GB Lite: all dense/attn/DeltaNet/shared/lm_head/MTP-dense in lossless Q4_K/BF16; edge layers 0..3 & 36..39 and MTP routed experts in Q3_A64 (3.50 bpw); middle routed experts (layers 4..35) in imatrix-calibrated Q2_A32_256 (2.625 bpw, MSE-ALS group-32).",
        "mtp_profile": "mtp_q3",
    },
}

CONFIG_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]


def write_model_card(out_dir: Path, profile: str, has_imatrix: bool, model_gb: float, mtp_mb: float):
    spec = PROFILE_SPECS[profile]
    card = f"""---
license: apache-2.0
tags:
  - fastflowlm
  - flm
  - amd-npu
  - xdna2
  - aie2p
  - qwen4-moe
  - speculative-decoding
  - mtp
---

# {spec['dir_suffix']}

Pre-quantized **Qwen4-35B-A3B** package for **FastFlowLM (AMD XDNA2 / AIE2P NPU)** with native **MTP (`blk.40`) speculative decoding** and multilingual top-64K draft LM head.

## Specifications
- **FLM Model Tag:** `{spec['tag']}`
- **Quantization:** {spec['quant_desc']}
- **Activation Calibration (`imatrix`):** {"Yes (multilingual PT/EN/Math/Python calibration)" if has_imatrix else "No"}
- **Memory Footprint (`--ctx-len 4096`):** {spec['ram']}
- **Disk Size:** `model.q4nx` ({model_gb:.2f} GiB) + `mtp.q4nx` ({mtp_mb:.1f} MiB)
- **Zero Startup Conversion:** Pre-packed tensors load directly into host AVX-512 VNNI buffers (~10–15 s startup, no environment variables required).

## Quick Start
```bash
flm run {spec['tag']} --ctx-len 4096
```
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def build_package(src_dir: Path, out_root: Path, profile: str, imatrix: Path | None):
    if not QUANT_BIN.exists():
        raise FileNotFoundError(
            f"Native quantizer binary not found at {QUANT_BIN}. "
            "Build it with: make -C flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu quantizer"
        )
    spec = PROFILE_SPECS[profile]
    out_dir = out_root / spec["dir_suffix"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy tokenizer & config files
    for fname in CONFIG_FILES:
        src_f = src_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    # 2. Pre-quantize model.q4nx
    src_model = src_dir / "model.q4nx"
    out_model = out_dir / "model.q4nx"
    cmd = [str(QUANT_BIN), "--in", str(src_model), "--out", str(out_model), "--profile", profile]
    if imatrix and imatrix.exists():
        cmd += ["--imatrix", str(imatrix)]
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    # 3. Copy or pre-quantize mtp.q4nx
    src_mtp = src_dir / "mtp.q4nx"
    out_mtp = out_dir / "mtp.q4nx"
    if src_mtp.exists():
        if spec["mtp_profile"]:
            mtp_cmd = [str(QUANT_BIN), "--in", str(src_mtp), "--out", str(out_mtp), "--profile", spec["mtp_profile"]]
            print(f"[RUN] {' '.join(mtp_cmd)}", flush=True)
            subprocess.run(mtp_cmd, check=True)
        else:
            shutil.copy2(src_mtp, out_mtp)

    # 4. Link or copy shared ple_ngram.q4nx (mmap-backed PLE n-gram table, identical across all variants)
    src_ple = src_dir / "ple_ngram.q4nx"
    out_ple = out_dir / "ple_ngram.q4nx"
    if src_ple.exists() and not out_ple.exists():
        try:
            os.link(src_ple, out_ple)
        except OSError:
            shutil.copy2(src_ple, out_ple)

    model_gb = out_model.stat().st_size / (1024 ** 3)
    mtp_mb = out_mtp.stat().st_size / (1024 ** 2) if out_mtp.exists() else 0.0
    write_model_card(out_dir, profile, bool(imatrix and imatrix.exists()), model_gb, mtp_mb)
    print(f"[PACKAGED] {out_dir} (model.q4nx={model_gb:.2f} GiB, mtp.q4nx={mtp_mb:.1f} MiB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Pre-quantize & package Qwen4-35B-A3B-NPU2 FLM variants.")
    ap.add_argument("--src", required=True, help="Source Q4_K model directory (containing model.q4nx, mtp.q4nx, config/tokenizer)")
    ap.add_argument("--out-root", required=True, help="Output root directory where variant folders will be created")
    ap.add_argument("--profiles", nargs="+", default=["q3", "q2_hq", "q2"], choices=list(PROFILE_SPECS.keys()),
                    help="Profiles to generate")
    ap.add_argument("--imatrix", default=None, help="Optional imatrix.bin captured via FLM_QWEN4_DUMP_IMATRIX")
    args = ap.parse_args()

    src_dir = Path(args.src)
    out_root = Path(args.out_root)
    imatrix = Path(args.imatrix) if args.imatrix else None

    for prof in args.profiles:
        build_package(src_dir, out_root, prof, imatrix)


if __name__ == "__main__":
    main()
