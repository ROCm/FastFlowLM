#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Prove the artifact we recorded is still the artifact on disk.

Why this exists
---------------
`build_one.sh` starts every build with `rm -rf build`. A sweep over several
MODEL_TYPEs runs it once per MODEL_TYPE, so each build deleted the one before
it. Every build was still written down as a success. 44 of the project's 145
recorded builds turned out to have no artifact of their own left on disk.
See notes/22-shared-artifact-audit.md.

`build_one.sh` now copies each finished design to

    <unit>/artifacts/<MODEL_TYPE>/

which `rm -rf build` cannot reach, and writes one line per file to

    port/artifacts_manifest.tsv

This tool reads that file back and checks three things:

  1. the kept file still exists;
  2. its sha256 still matches what was recorded;
  3. no two MODEL_TYPEs of one unit share a kept directory.

Anything else is a build we believe in without evidence.

    check_artifacts.py                     # check every row
    check_artifacts.py --unit MM/host7_mt_variant_bias
    check_artifacts.py --expect MT1 --expect MT2 --unit U   # these must be kept
    check_artifacts.py --forget U --model-type MT           # drop stale rows

Exit codes:
    0  every recorded artifact is on disk and unchanged
    1  something is missing, changed, or two variants share one directory
    2  the tool could not run
"""

import argparse
import hashlib
import os
import sys

# Where the sweep's record of kept builds lives. It is working state, not
# something to commit, so it defaults outside the checkout. $FLM_RTP_WORK
# moves it; build_one.sh and sweep_mt.sh read the same variable.
WORK = os.environ.get("FLM_RTP_WORK") or os.path.join(
    os.environ.get("TMPDIR", "/tmp"), "flm-rtp-work")
MANIFEST = os.path.join(WORK, "artifacts_manifest.tsv")
COLUMNS = ("unit", "model_type", "kept_dir", "file", "sha256", "when", "batch")


def read_rows(path):
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path) as handle:
        header = handle.readline()
        if not header.strip():
            return []
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(COLUMNS):
                continue
            rows.append(dict(zip(COLUMNS, parts)))
    return rows


def write_rows(path, rows):
    with open(path, "w") as handle:
        handle.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            handle.write("\t".join(row[name] for name in COLUMNS) + "\n")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def forget(path, unit, model_type):
    """Drop the rows for one (unit, MODEL_TYPE). A rebuild replaces them."""
    wanted = model_type or "-"
    rows = [r for r in read_rows(path)
            if not (r["unit"] == unit and r["model_type"] == wanted)]
    write_rows(path, rows)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--unit", default=None, help="check only this unit")
    parser.add_argument("--model-type", default=None)
    parser.add_argument("--expect", action="append", default=[],
                        help="a MODEL_TYPE that MUST have a kept artifact; "
                             "repeat once per MODEL_TYPE. Needs --unit.")
    parser.add_argument("--forget", default=None,
                        help="drop the rows for this unit (with --model-type)")
    parser.add_argument("--quiet", action="store_true")
    options = parser.parse_args()

    if options.forget:
        return forget(options.manifest, options.forget, options.model_type)

    rows = read_rows(options.manifest)
    if options.unit:
        rows = [r for r in rows if r["unit"] == options.unit]

    problems = []
    kept_dirs = {}
    checked = 0
    for row in rows:
        path = os.path.join(row["kept_dir"], row["file"])
        key = (row["unit"], row["model_type"])
        seen = kept_dirs.setdefault(row["kept_dir"], key)
        if seen != key:
            problems.append(
                "%s and %s both kept their artifact in %s. Two MODEL_TYPEs "
                "sharing one directory means one overwrote the other."
                % (" ".join(seen), " ".join(key), row["kept_dir"]))
        if not os.path.isfile(path):
            problems.append(
                "%s %s: %s was recorded as kept and is NOT on disk. That "
                "recorded build has no artifact."
                % (row["unit"], row["model_type"], path))
            continue
        checked += 1
        actual = sha256_of(path)
        if actual != row["sha256"]:
            problems.append(
                "%s %s: %s has changed since it was recorded.\n"
                "        recorded %s\n        on disk  %s\n"
                "        Something rebuilt or overwrote it. The recorded "
                "result no longer describes these bytes."
                % (row["unit"], row["model_type"], path, row["sha256"], actual))

    if options.expect:
        if not options.unit:
            print("error: --expect needs --unit", file=sys.stderr)
            return 2
        have = {r["model_type"] for r in rows}
        for model_type in options.expect:
            if model_type in have:
                continue
            problems.append(
                "%s %s was built and reported as a success, but nothing was "
                "kept for it. The next MODEL_TYPE's `rm -rf build` took it."
                % (options.unit, model_type))

    if problems:
        print("ARTIFACTS BAD: %d problem(s) over %d recorded file(s)."
              % (len(problems), len(rows)), file=sys.stderr)
        for problem in problems:
            print("    - " + problem, file=sys.stderr)
        print("\n    A recorded build with no artifact is not a build. "
              "Re-run it.\n    See notes/22-shared-artifact-audit.md.",
              file=sys.stderr)
        return 1

    if not options.quiet:
        print("ARTIFACTS OK: %d recorded file(s) are on disk and unchanged, "
              "across %d (unit, MODEL_TYPE) build(s)."
              % (checked, len({(r["unit"], r["model_type"]) for r in rows})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
