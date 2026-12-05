#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Upload all 4 Qwen4-35B-A3B-NPU2 FastFlowLM release packages to Hugging Face Hub via `hf` CLI (Xet-accelerated).

Prerequisites:
    uv tool install huggingface_hub
    hf auth login

Usage:
    python3 publish_qwen4_hf.py --namespace This-Is-NPC
"""

import argparse
import shutil
import subprocess
from pathlib import Path

PACKAGES = [
    ("Qwen4-35B-A3B-NPU2-16GB-Lite", Path(__file__).resolve().parent.parent / "q4nx_out/Qwen4-35B-A3B-NPU2-16GB-Lite"),
    ("Qwen4-35B-A3B-NPU2-16GB", Path(__file__).resolve().parent.parent / "q4nx_out/Qwen4-35B-A3B-NPU2-16GB"),
    ("Qwen4-35B-A3B-NPU2-Q3", Path(__file__).resolve().parent.parent / "q4nx_out/Qwen4-35B-A3B-NPU2-Q3"),
    ("Qwen4-35B-A3B-NPU2", Path.home() / ".config/flm/models/Qwen4-35B-A3B-NPU2"),
]


def main():
    ap = argparse.ArgumentParser(description="Upload Qwen4-35B-A3B-NPU2 release packages to Hugging Face Hub.")
    ap.add_argument("--namespace", required=True, help="Target Hugging Face username or organization")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of repo names to upload")
    ap.add_argument("--private", action="store_true", help="Create private repositories")
    args = ap.parse_args()

    hf_bin = shutil.which("hf")
    if not hf_bin:
        raise SystemExit("`hf` CLI not found. Install with: uv tool install huggingface_hub")

    for repo_name, local_dir in PACKAGES:
        if args.only and repo_name not in args.only:
            continue
        if not local_dir.exists():
            print(f"[SKIP] Missing local directory: {local_dir}", flush=True)
            continue
        repo_id = f"{args.namespace}/{repo_name}"
        print(f"\n[HF] Creating/verifying repo {repo_id} ...", flush=True)
        create_cmd = [hf_bin, "repos", "create", repo_id, "--type", "model", "--exist-ok"]
        create_cmd.append("--private" if args.private else "--public")
        subprocess.run(create_cmd, check=True)

        print(f"[HF] Uploading {local_dir} -> https://huggingface.co/{repo_id} ...", flush=True)
        upload_cmd = [
            hf_bin, "upload", repo_id, str(local_dir), ".",
            "--repo-type", "model",
            "--commit-message", f"Upload {repo_name} (FastFlowLM AIE2P + MTP + imatrix)",
        ]
        subprocess.run(upload_cmd, check=True)
        print(f"[DONE] https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
