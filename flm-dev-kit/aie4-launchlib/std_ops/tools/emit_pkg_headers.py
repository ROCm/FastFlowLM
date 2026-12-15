#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Populate <OP_PKG>/include/ with generated params headers and <PKG>_seq.hpp.

When `--instance-ns NS` is given, emits isolated `<PKG>__<prog>_params.hpp` headers
(with per-program sub-namespaces when multiple programs exist) and rewrites `<PKG>_seq.hpp`
into `namespace NS` with package prefix `"<PKG>/"`, allowing multiple instances of the
same op with different configs/types to be `#include`d in a single translation unit
without `-I` header shadowing or C++ ODR collisions.
"""

import argparse
import os
import re
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--seq-src", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--instance-ns", default="")
    ap.add_argument("param_headers", nargs="+")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seq_dst = os.path.join(args.out_dir, f"{args.pkg}_seq.hpp")
    raw_seq = open(args.seq_src).read()
    if '#include "seq_common.hpp"' in raw_seq:
        common_hdr = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common", "host", "seq_common.hpp")
        shutil.copy2(common_hdr, os.path.join(args.out_dir, "seq_common.hpp"))

    if not args.instance_ns:
        # Standard preset / direct header copy
        for ph in args.param_headers:
            dst = os.path.join(args.out_dir, os.path.basename(ph))
            shutil.copy2(ph, dst)
        shutil.copy2(args.seq_src, seq_dst)
        # If seq_src basename differs from <pkg>_seq.hpp, also keep original basename if included internally
        orig_base = os.path.basename(args.seq_src)
        if orig_base != f"{args.pkg}_seq.hpp":
            shutil.copy2(args.seq_src, os.path.join(args.out_dir, orig_base))
        return

    # Isolated multi-instance emission (`namespace <instance_ns>`)
    ns = args.instance_ns
    seq_text = open(args.seq_src).read()

    # Discover original namespaces in param headers and emit prefixed `<pkg>__<base>`
    param_map = {}  # orig_basename -> (prefixed_basename, orig_ns, new_ns)
    multi = len(args.param_headers) > 1
    for ph in args.param_headers:
        base = os.path.basename(ph)
        ptext = open(ph).read()
        m = re.search(r"^namespace\s+([A-Za-z0-9_]+)\s*\{", ptext, re.M)
        if not m:
            raise SystemExit(f"{ph}: no namespace declaration found")
        orig_ns = m.group(1)
        new_pns = f"{ns}__{orig_ns}" if multi else ns
        pref_base = f"{args.pkg}__{base}"
        new_ptext = re.sub(rf"\bnamespace\s+{re.escape(orig_ns)}\b", f"namespace {new_pns}", ptext)
        out_ph = os.path.join(args.out_dir, pref_base)
        with open(out_ph, "w") as f:
            f.write(new_ptext)
        os.chmod(out_ph, 0o444)
        param_map[base] = (pref_base, orig_ns, new_pns)

    # Rewrite #include "<prog>_params.hpp" -> #include "<pkg>__<prog>_params.hpp"
    for base, (pref_base, orig_ns, new_pns) in param_map.items():
        seq_text = seq_text.replace(f'#include "{base}"', f'#include "{pref_base}"')
        if multi:
            seq_text = re.sub(rf"\b{re.escape(orig_ns)}::", f"{new_pns}::", seq_text)
            seq_text = re.sub(rf"\bnamespace\s+{re.escape(orig_ns)}\s*\{{", f"namespace {new_pns} {{", seq_text)
            seq_text = re.sub(rf"//\s*namespace\s+{re.escape(orig_ns)}\b", f"// namespace {new_pns}", seq_text)

    # Replace primary op namespace in seq_text with `ns` and package prefix `"<orig_pkg>/"` with `"<pkg>/"`
    m_all = list(re.finditer(r"^namespace\s+([A-Za-z0-9_]+)\s*\{", seq_text, re.M))
    if m_all:
        # Primary namespace is the last top-level namespace (e.g. dqmm_mxint8 after dqmm_mx/dqmm_mxs, or rms_add)
        primary_ns = m_all[-1].group(1)
        if not multi or primary_ns not in {v[2] for v in param_map.values()}:
            seq_text = re.sub(rf"\bnamespace\s+{re.escape(primary_ns)}\s*\{{", f"namespace {ns} {{", seq_text)
            seq_text = re.sub(rf"//\s*namespace\s+{re.escape(primary_ns)}\b", f"// namespace {ns}", seq_text)
            seq_text = re.sub(rf"\b{re.escape(primary_ns)}::", f"{ns}::", seq_text)
        # Rewrite hardcoded package prefix strings `"<primary_ns>/<prog>"` or `"<orig_pkg>/"`
        orig_seq_pkg = os.path.basename(args.seq_src).removesuffix("_seq.hpp")
        for cand in {primary_ns, orig_seq_pkg}:
            seq_text = seq_text.replace(f'"{cand}/', f'"{args.pkg}/')

    with open(seq_dst, "w") as f:
        f.write(seq_text)


if __name__ == "__main__":
    main()
