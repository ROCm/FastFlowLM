#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Convert google/embeddinggemma-2 to an FLM package: model.q4nx (text), vision_weight.q4nx, audio_weight.q4nx, config.json.

The towers come from llama.cpp's BF16 mmproj of the same checkpoint
(convert_hf_to_gguf.py <hf_dir> --mmproj --outtype bf16) through the Gemma 4 vision / audio converter; each file keeps
only its own tower's tensors.
"""
import argparse
import json
import tempfile
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from q4nx import create_converter
from q4nx.models.embedding_gemma2 import EmbeddingGemma2

FLM_VERSION = "1.0.17"


def tower(mmproj, out_dir, kind):
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        create_converter(str(mmproj), "gemma4").convert(q4nx_path=tmp, weights_type=kind)
        with safe_open(Path(tmp) / "model.q4nx", "pt") as f:
            keep = {k: f.get_tensor(k) for k in f.keys() if k.startswith(f"model.{kind}.")}
            meta = f.metadata()
    if not keep:
        raise SystemExit(f"{mmproj} has no {kind} tensors")
    save_file(keep, str(Path(out_dir) / f"{kind}_weight.q4nx"), metadata=meta)
    print(f"[INFO] {kind}_weight.q4nx: {len(keep)} tensors")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("hf_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--mmproj", type=Path, help="llama.cpp BF16 mmproj GGUF of the checkpoint (writes the towers)")
    formats = ap.add_mutually_exclusive_group()
    formats.add_argument("--bfp16", dest="matmul_format", action="store_const", const="bfp16", help="default")
    formats.add_argument("--q4k", dest="matmul_format", action="store_const", const="q4k",
                         help="needs libggml-base.so or GGML_BASE_LIB")
    ap.add_argument("--imatrix", help="Q4_K only: importance matrix safetensors (see q4nx/models/embedding_gemma2.py)")
    ap.set_defaults(matmul_format="bfp16")
    a = ap.parse_args()
    if a.imatrix and a.matmul_format != "q4k":
        ap.error("--imatrix applies to --q4k only")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    EmbeddingGemma2(a.hf_dir, matmul_format=a.matmul_format, imatrix=a.imatrix).convert(a.out_dir)
    config = json.loads((a.hf_dir / "config.json").read_text(encoding="utf-8"))
    if a.mmproj:
        tower(a.mmproj, a.out_dir, "vision")
        tower(a.mmproj, a.out_dir, "audio")
        config["vision_model_weight"] = "vision_weight.q4nx"
        config["audio_model_weight"] = "audio_weight.q4nx"
    config["flm_version"] = FLM_VERSION
    (a.out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
