#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

"""Convert a Hugging Face PEFT LoRA adapter to the FastFlowLM NPU layout."""

import argparse
import importlib.util
from pathlib import Path


_MODULE_PATH = Path(__file__).resolve().parent / "q4nx" / "lora_converter.py"
_SPEC = importlib.util.spec_from_file_location("flm_lora_converter", _MODULE_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Unable to load LoRA converter module from {_MODULE_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
LoraConverter = _MODULE.LoraConverter
supported_lora_profiles = _MODULE.supported_lora_profiles


def main() -> None:
    profiles = ", ".join(supported_lora_profiles())
    parser = argparse.ArgumentParser(
        description=(
            "Convert a Hugging Face PEFT LoRA adapter to FastFlowLM NPU format "
            f"(supported profiles: {profiles})"
        ),
    )
    parser.add_argument(
        "--base-model",
        required=True,
        type=Path,
        help="FastFlowLM or Hugging Face base model directory containing config.json",
    )
    parser.add_argument(
        "--adapter",
        required=True,
        type=Path,
        help="Hugging Face PEFT LoRA adapter directory",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output directory for adapter.json and adapter.bin",
    )
    args = parser.parse_args()

    converter = LoraConverter(
        base_model_dir=args.base_model,
        adapter_dir=args.adapter,
    )
    manifest = converter.convert(args.output)
    if converter.skipped_tensors:
        print(
            f"[INFO] Skipped {converter.skipped_tensors} non-target all-zero "
            "placeholder tensor(s)"
        )
    active_count = sum(1 for t in manifest["tensors"] if t["active"])
    print(f"[INFO] Converted {manifest['adapter_id']} to {args.output}")
    print(
        f"[INFO] format={manifest['format']} v{manifest['version']}, "
        f"profile={manifest['base_model']}, rank={manifest['rank']}, "
        f"scale={manifest['scale']:.6g} (rslora={manifest['use_rslora']}), "
        f"tensors={len(manifest['tensors'])} (active={active_count}), "
        f"bytes={manifest['adapter_bytes']}"
    )


if __name__ == "__main__":
    main()
