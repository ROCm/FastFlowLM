#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Keep FastFlowLM's src/include in step with aie4-launchlib/include.

Every file under aie4-launchlib/include is an aie4 header that FastFlowLM
also carries, at the same path under src/include:

    npu_utils/aie4/                 the aie4 npu_utils (apps, runlists, chains)
    q4nx/aie4/                      the aie4 weight layout
    models/qwen3_5vl/flm/aie4/      the engine headers flm compiles against
    models/qwen3_6_moe/flm/aie4/

The dev kit is the source. This tool checks the two trees, or copies the
dev kit's files over FastFlowLM's.

    python tools/sync_include.py           check; exit 1 when they differ
    python tools/sync_include.py --write   copy aie4-launchlib/include -> src/include
    --flm-repo <path>                       another FastFlowLM checkout (default: the one
                                            that holds this dev kit)
"""

import argparse
import shutil
import sys
from pathlib import Path

KIT_ROOT = Path(__file__).resolve().parent.parent
KIT_INCLUDE = KIT_ROOT / "include"
DEFAULT_FLM_REPO = KIT_ROOT.parent.parent

# The aie4-only folders of src/include. A file here that the dev kit does
# not have is reported too: nothing else should write into them.
MIRRORED_DIRS = ("npu_utils/aie4", "q4nx/aie4", "models/qwen3_5vl/flm/aie4", "models/qwen3_6_moe/flm/aie4")


def read_text(path):
    """File text with CRLF read as LF, so a Windows checkout compares equal."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def kit_files():
    """Paths of every dev-kit header, relative to the include folder."""
    return sorted(path.relative_to(KIT_INCLUDE).as_posix()
                  for path in KIT_INCLUDE.rglob("*") if path.is_file())


def extra_flm_files(flm_include, kit_names):
    """FastFlowLM files in the mirrored folders that the dev kit lacks."""
    extras = []
    for folder in MIRRORED_DIRS:
        flm_folder = flm_include / folder
        if not flm_folder.is_dir():
            continue
        for path in flm_folder.rglob("*"):
            if not path.is_file():
                continue
            name = path.relative_to(flm_include).as_posix()
            if name not in kit_names:
                extras.append(name)
    return sorted(extras)


def differing_files(flm_include, kit_names):
    """Dev-kit headers that are missing from or different in src/include."""
    stale = []
    for name in kit_names:
        flm_path = flm_include / name
        if not flm_path.is_file():
            stale.append(name)
            continue
        if read_text(flm_path) != read_text(KIT_INCLUDE / name):
            stale.append(name)
    return stale


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true",
                        help="copy the dev kit's headers into src/include")
    parser.add_argument("--flm-repo", type=Path, default=DEFAULT_FLM_REPO,
                        help="the FastFlowLM checkout to sync")
    args = parser.parse_args()
    flm_include = args.flm_repo.resolve() / "src" / "include"

    if not flm_include.is_dir():
        print(f"sync_include: no FastFlowLM src/include at {flm_include}", file=sys.stderr)
        return 2

    kit_names = kit_files()
    stale = differing_files(flm_include, kit_names)
    extras = extra_flm_files(flm_include, set(kit_names))

    if args.write:
        for name in stale:
            target = flm_include / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(KIT_INCLUDE / name, target)
            print(f"copied {name}")
        for name in extras:
            print(f"not in the dev kit (left alone): src/include/{name}")
        print(f"sync_include: {len(stale)} copied, {len(kit_names)} headers")
        return 0

    for name in stale:
        print(f"differs: {name}")
    for name in extras:
        print(f"not in the dev kit: src/include/{name}")
    if stale or extras:
        print("sync_include: out of step; run python tools/sync_include.py --write", file=sys.stderr)
        return 1
    print(f"sync_include: ok ({len(kit_names)} headers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
