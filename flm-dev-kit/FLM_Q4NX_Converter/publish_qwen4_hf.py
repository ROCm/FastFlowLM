#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Upload all 4 Qwen4-35B-A3B-NPU2 FastFlowLM release packages to Hugging Face Hub.

Prerequisites:
    pip install -U huggingface_hub
    huggingface-cli login   # or export HF_TOKEN=hf_...

Usage:
    python3 publish_qwen4_hf.py --namespace <your-hf-username-or-org>
"""

import argparse
from pathlib import Path

PACKAGES = [
    ("Qwen4-35B-A3B-NPU2", Path.home() / ".config/flm/models/Qwen4-35B-A3B-NPU2"),
    ("Qwen4-35B-A3B-NPU2-Q3", Path(__file__).resolve().parent.parent / "q4nx_out/Qwen4-35B-A3B-NPU2-Q3"),
    ("Qwen4-35B-A3B-NPU2-16GB", Path(__file__).resolve().parent.parent / "q4nx_out/Qwen4-35B-A3B-NPU2-16GB"),
    ("Qwen4-35B-A3B-NPU2-16GB-Lite", Path(__file__).resolve().parent.parent / "q4nx_out/Qwen4-35B-A3B-NPU2-16GB-Lite"),
]


def main():
    ap = argparse.ArgumentParser(description="Upload Qwen4-35B-A3B-NPU2 release packages to Hugging Face Hub.")
    ap.add_argument("--namespace", required=True, help="Target Hugging Face username or organization (e.g. FastFlowLM)")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of repo names to upload")
    ap.add_argument("--private", action="store_true", help="Create private repositories")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SystemExit("Please install huggingface_hub first: pip install -U huggingface_hub")

    api = HfApi()
    for repo_name, local_dir in PACKAGES:
        if args.only and repo_name not in args.only:
            continue
        if not local_dir.exists():
            print(f"[SKIP] Missing local directory: {local_dir}")
            continue
        repo_id = f"{args.namespace}/{repo_name}"
        print(f"[HF] Creating/verifying repo {repo_id} ...")
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=args.private)
        print(f"[HF] Uploading {local_dir} -> https://huggingface.co/{repo_id} ...")
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {repo_name} (FastFlowLM AIE2P + MTP + imatrix)",
        )
        print(f"[DONE] https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
