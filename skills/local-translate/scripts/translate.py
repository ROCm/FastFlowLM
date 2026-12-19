# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Translate local text with FastFlowLM on AMD XDNA2."""
import argparse
from pathlib import Path

from flm import TRANSLATOR, chat, chunks, cli, output_folder, service, write_json


def translate(text, source, target, output):
    system = (f"Translate the following text from {source} into {target}. "
              "Output only the translation. Preserve names, numbers and formatting.")
    with service(TRANSLATOR, output) as (port, info):
        # Hy-MT3 has 8192 tokens of context. Reserve half for the translation.
        parts = [chat(port, TRANSLATOR, [{"role": "system", "content": system},
                                         {"role": "user", "content": part}], 4096)
                 for part in chunks(text, 1200)]
    return "\n".join(parts), info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--file", type=Path, help="UTF-8 text file")
    parser.add_argument("--source", default="English")
    parser.add_argument("--target", default="Chinese")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    text = (args.file.read_text(encoding="utf-8-sig") if args.file else args.text).strip()
    if not text:
        parser.error("Provide nonempty text.")
    for name in (args.source, args.target):
        if not name.strip() or not all(c.isalpha() or c in " -()" for c in name):
            parser.error("Use full language names.")
    output = output_folder("translation", args.output_dir)
    result, info = translate(text, args.source, args.target, output)
    path = output / "translation.txt"
    path.write_text(result + "\n", encoding="utf-8", newline="\n")
    report = {**info, "source_language": args.source, "target_language": args.target,
              "output": path.as_posix()}
    write_json(output / "translation.json", report)
    return report


if __name__ == "__main__":
    cli(main)
