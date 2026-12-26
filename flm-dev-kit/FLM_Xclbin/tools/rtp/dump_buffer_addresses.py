#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Write down where the compiler put every buffer of one finished build.

    dump_buffer_addresses.py --build-dir <unit>/build --unit <unit> \
        [--model-type <MT>] --out buffer_addresses.json

Why this exists
---------------
Upstream mlir-aie dropped `--alloc-scheme=basic-sequential`, so the allocator
may put a buffer anywhere it likes. The engines in FLM_DLL write run-time
parameters to addresses hard-coded in C++. A buffer that moves and that nobody
pinned gives a clean build and wrong numbers at run time, with nothing to see.

Before we can pin addresses we have to know where they actually are, for every
unit and every MODEL_TYPE. Only a few units scrape their own RTPs into
`rtp_addresses.txt`, and those are not the units we are missing. The complete
record is `input_with_addresses.mlir`, which aiecc writes when `AIECC_FLAGS`
carries `--get-input-with-addresses`. That file is hundreds of kilobytes of
MLIR, so this tool boils it down to a small JSON file that CI can upload for
every build.

Parsing is `rtp_lib.scrape_buffers`, the same parser `verify_rtp.py` uses. A
second parser would drift away from it, and the two would disagree one day
about a build nobody rechecks.

What comes out
--------------
    {"schema": "flm-buffer-addresses/1",
     "unit": "bfp16_gemm", "model_type": null,
     "artifact": "xclbins-bfp16_gemm",
     "buffer_count": 216, "design_count": 1,
     "designs": [{"design": "bitstream/from_iron",     # path under build/
                  "buffer_count": 216,
                  "tiles": {"core": {"0,2": [{"name": "rtp_2_0",
                                              "address": 58112}, ...]},
                            "mem":  {"0,1": [...]}}}]}

A unit that builds several designs gets one entry per design, named by the
design's directory under `build/`, so two designs that disagree about a buffer
are both visible instead of one quietly winning.

Everything is sorted (designs by path, tiles by column then row, buffers by
address then name), so two builds of the same thing give byte-identical files
and a diff means a real change.

Exit codes:
    0  a dump was written
    1  no dump could be written, and the message says why
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rtp_lib  # noqa: E402  (after the path fix above)

SCHEMA = "flm-buffer-addresses/1"


def design_name(mlir_path, build_dir):
    """Name a design by where its file sits under `build/`.

    `<unit>/build/TEXT/bitstream/from_iron/input_with_addresses.mlir`
    becomes `TEXT/bitstream/from_iron`. That carries the MODEL_TYPE
    subdirectory, which is how two builds of one unit tell themselves apart.
    """
    folder = os.path.dirname(os.path.abspath(mlir_path))
    relative = os.path.relpath(folder, os.path.abspath(build_dir))
    return relative.replace(os.sep, "/")


def tile_sort_key(tile):
    """Sort "10,2" after "9,2", not before it."""
    parts = tile.split(",")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        return (1, 0, 0, tile)
    return (0, int(parts[0]), int(parts[1]), tile)


def group_by_tile(rows):
    """[{tile, tile_kind, name, address}] -> {kind: {tile: [{name, address}]}}."""
    grouped = {}
    for row in rows:
        by_tile = grouped.setdefault(row["tile_kind"], {})
        by_tile.setdefault(row["tile"], []).append(
            {"name": row["name"], "address": row["address"]})
    out = {}
    for kind in sorted(grouped):
        tiles = grouped[kind]
        out[kind] = {
            tile: sorted(tiles[tile], key=lambda b: (b["address"], b["name"]))
            for tile in sorted(tiles, key=tile_sort_key)
        }
    return out


def build_record(build_dir, unit, model_type):
    """The whole dump for one build, or raise RtpToolError saying what is missing."""
    paths = rtp_lib.find_addresses_files(build_dir)
    if not paths:
        raise rtp_lib.RtpToolError(
            "no input_with_addresses.mlir anywhere under %s.\n"
            "       aiecc writes that file only when AIECC_FLAGS carries "
            "--get-input-with-addresses. Add it to this unit's AIECC_FLAGS "
            "(see UPSTREAM_PORT.md step 8a); without it nobody can tell where "
            "this build put its buffers." % build_dir)

    designs = []
    total = 0
    for path in sorted(paths):
        rows = rtp_lib.scrape_buffers(path)
        total += len(rows)
        designs.append({
            "design": design_name(path, build_dir),
            "buffer_count": len(rows),
            "tiles": group_by_tile(rows),
        })
    designs.sort(key=lambda d: d["design"])

    return {
        "schema": SCHEMA,
        "unit": unit,
        "model_type": model_type or None,
        "artifact": rtp_lib.artifact_name(unit, model_type),
        "design_count": len(designs),
        "buffer_count": total,
        "designs": designs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", required=True,
                        help="the unit's build/ directory, after the build")
    parser.add_argument("--unit", required=True,
                        help="the build unit, as build_units.json spells it")
    parser.add_argument("--model-type", default="",
                        help="the MODEL_TYPE this build used, if any")
    parser.add_argument("--out", required=True, help="the JSON file to write")
    options = parser.parse_args(argv)

    try:
        record = build_record(options.build_dir, options.unit, options.model_type)
    except rtp_lib.RtpToolError as error:
        print("dump_buffer_addresses.py: %s" % error, file=sys.stderr)
        return 1

    if record["buffer_count"] == 0:
        # Cannot happen (scrape_buffers raises first), but a dump with no
        # buffers in it would be the silent-success failure this whole tool
        # exists to avoid, so refuse to write one.
        print("dump_buffer_addresses.py: %s produced a dump with no buffers "
              "in it; refusing to write it." % options.build_dir, file=sys.stderr)
        return 1

    folder = os.path.dirname(os.path.abspath(options.out))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(options.out, "w") as handle:
        json.dump(record, handle, indent=1, sort_keys=False)
        handle.write("\n")
    print("%s: %d buffers in %d design(s) -> %s"
          % (record["artifact"], record["buffer_count"], record["design_count"],
             options.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
