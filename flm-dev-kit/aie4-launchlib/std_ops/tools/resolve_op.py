#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Active resolver for std_ops single-folder op.toml manifests (with legacy variant.toml fallback)."""

import argparse
import glob
import os
import shlex
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
Q = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(Q, "common"))
from formats import FORMAT_SPEC  # noqa: E402


def discover():
    """Return dict pkg_name -> {kind, op, op_dir, rel_dir, design, config, op_toml_data}."""
    pkgs = {}
    # 1. Consolidated <op>/op.toml folders
    for p in sorted(glob.glob(os.path.join(Q, "*", "op.toml"))):
        op_dir = os.path.dirname(p)
        op = os.path.basename(op_dir)
        with open(p, "rb") as f:
            data = tomllib.load(f)
        if data.get("op", {}).get("name") != op:
            sys.exit(f"{p}: [op].name must equal folder name {op!r}")
        designs = data.get("designs", {})
        for pkg, preset in data.get("presets", {}).items():
            if pkg in pkgs:
                sys.exit(f"{p}: duplicate preset package {pkg!r} (already in {pkgs[pkg]['rel_dir']})")
            dname = preset["design"]
            if dname not in designs:
                sys.exit(f"{p}: preset {pkg!r} references unknown design {dname!r}")
            cfg_rel = preset.get("config", "config.toml")
            pkgs[pkg] = {
                "kind": "op_toml",
                "op": op,
                "op_dir": op_dir,
                "rel_dir": op,
                "design": dname,
                "config": os.path.join(op_dir, cfg_rel),
                "bld": os.path.join(op_dir, "build", pkg),
                "data": data,
            }
    # 2. Legacy <op>/<tag>/variant.toml folders (for any op not yet migrated)
    for v in sorted(glob.glob(os.path.join(Q, "*", "*", "variant.toml"))):
        vdir = os.path.dirname(v)
        rel = os.path.relpath(vdir, Q)
        op, tag = rel.split(os.sep)
        if os.path.exists(os.path.join(Q, op, "op.toml")):
            continue
        pkg = op if tag == "bf16" else f"{op}_{tag}"
        if pkg in pkgs:
            sys.exit(f"{v}: duplicate package {pkg!r}")
        pkgs[pkg] = {
            "kind": "legacy",
            "op": op,
            "op_dir": vdir,
            "rel_dir": rel,
            "design": tag,
            "config": os.path.join(vdir, "config.toml"),
            "bld": os.path.join(vdir, "build"),
            "data": None,
        }
    return pkgs


def eval_mk(op_dir: str, pkg_arg: str, design_arg: str, config_arg: str, sep: str = "\n"):
    op_dir = os.path.realpath(op_dir)
    op_toml = os.path.join(op_dir, "op.toml")
    with open(op_toml, "rb") as f:
        data = tomllib.load(f)
    op_meta = data["op"]
    op_name = op_meta["name"]
    designs = data["designs"]
    presets = data.get("presets", {})

    # Read [instance] and [io] from CONFIG if provided and exists
    inst_cfg = {}
    io_cfg = {}
    if config_arg and os.path.isfile(config_arg):
        with open(config_arg, "rb") as f:
            raw_cfg = tomllib.load(f)
        inst_cfg = raw_cfg.get("instance", {}) if isinstance(raw_cfg.get("instance"), dict) else {}
        io_cfg = raw_cfg.get("io", {}) if isinstance(raw_cfg.get("io"), dict) else {}

    pkg = pkg_arg or inst_cfg.get("pkg") or ""
    design = design_arg or inst_cfg.get("design") or ""

    if not pkg and design:
        # Pick matching preset if one exists, else <op> or <op>_<design>
        for pk, pr in presets.items():
            if pr.get("design") == design:
                pkg = pk
                break
        if not pkg:
            pkg = op_name if design == op_meta.get("default_design", "bf16") else f"{op_name}_{design}"
    elif not pkg:
        pkg = op_meta.get("default_pkg", op_name)

    preset = presets.get(pkg, {})
    if not design:
        design = preset.get("design") or op_meta.get("default_design") or next(iter(designs))
    if design not in designs:
        sys.exit(f"{op_toml}: unknown design {design!r} (available: {sorted(designs)})")

    d = designs[design]
    default_cfg = os.path.join(op_dir, preset.get("config", d.get("config", "config.toml")))
    cfg_path = os.path.abspath(config_arg) if config_arg else default_cfg

    progs = inst_cfg.get("programs") or d["programs"]
    for p in progs:
        if p not in d["programs"]:
            sys.exit(f"{cfg_path}: program {p!r} is not in design {design!r} programs {d['programs']}")

    kernels = d.get("kernels", progs)
    # An instance that builds only some programs compiles only their kernels
    # (the design's program_kernels names each program's kernels).
    program_kernels = d.get("program_kernels", {})
    if inst_cfg.get("programs") and program_kernels:
        needed = {k for p in progs for k in program_kernels.get(p, kernels)}
        kernels = [k for k in kernels if k in needed]
    seq_hdr = d.get("seq", f"host/{pkg}_seq.hpp")
    tests = d.get("tests", [])
    def_cfg_tests = d.get("default_config_tests", [])
    test_ops = d.get("test_ops", [])
    # Only enable default_only_test_ops when using the preset's own default config
    if os.path.abspath(cfg_path) == os.path.abspath(default_cfg):
        test_ops = list(test_ops) + list(d.get("default_config_test_ops", []))
    header_ops = d.get("header_ops", [])
    trace_prog = d.get("trace_program", progs[0])
    trace_host = d.get("trace_host", f"trace_{pkg}")
    trace_toml = d.get("trace_toml", "trace.toml")
    inst_ns = inst_cfg.get("namespace", "")

    # Compute IO_CFLAGS from [designs.<d>.io] defaults + [io] overrides in CONFIG
    io_cflags = []
    d_io = d.get("io", {})
    allowed_ports = {}
    for sec in ("in", "out", "inout"):
        for port, spec_str in d_io.get(sec, {}).items():
            allowed_ports[port] = spec_str.split("|")
    for port, fmt in io_cfg.items():
        if port not in allowed_ports:
            sys.exit(f"{cfg_path}: [io].{port} not in design {design!r} ports {sorted(allowed_ports)}")
        if fmt != "none" and fmt not in allowed_ports[port]:
            sys.exit(f"{cfg_path}: [io].{port} = {fmt!r} not in allowed {allowed_ports[port]}")
        if fmt not in FORMAT_SPEC:
            sys.exit(f"{cfg_path}: [io].{port} = {fmt!r} unknown in formats.py")
    for port, alts in sorted(allowed_ports.items()):
        fmt = io_cfg.get(port, alts[0])
        if len(alts) == 1 or port in io_cfg:
            code, bvals, bbytes, _, _ = FORMAT_SPEC[fmt]
            P = port.upper()
            io_cflags += [f"-DFMT_{P}={code}", f"-D{P}_BLOCK_VALS={bvals}", f"-D{P}_BLOCK_BYTES={bbytes}"]

    lines = [
        f"OP := {pkg}",
        f"PKG := {pkg}",
        f"OP_FAMILY := {op_name}",
        f"DESIGN := {design}",
        f"DEFAULT_CONFIG := {default_cfg}",
        f"PROGRAMS := {' '.join(progs)}",
        f"DESIGN_KERNELS := {' '.join(kernels)}",
        f"DESIGN_SEQ := {seq_hdr}",
        f"DESIGN_TESTS := {' '.join(tests)}",
        f"DEFAULT_CONFIG_TESTS := {' '.join(def_cfg_tests)}",
        f"TEST_OPS := {' '.join(test_ops)}",
        f"HEADER_OPS := {' '.join(header_ops)}",
        f"TRACE_PROGRAM ?= {trace_prog}",
        f"TRACE_HOST_STEM := {trace_host}",
        f"TRACE_TOML_REL := {trace_toml}",
        f"INSTANCE_NS := {inst_ns}",
        f"IO_CFLAGS := {' '.join(io_cflags)}",
        f"ALL_PRESETS := {' '.join(presets.keys())}",
    ]
    asms = d.get("asms", {})
    for kstem, sfiles in sorted(asms.items()):
        abs_s = " ".join(os.path.join(op_dir, s) for s in sfiles)
        lines.append(f"ASMS_{kstem} := {abs_s}")
    if "kernel_args" in d:
        lines.append(f"KERNEL_ARGS += {' '.join(d['kernel_args'])}")
    print(sep.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-pkgs", action="store_true")
    ap.add_argument("--list-table", action="store_true", help="pkg<TAB>rel_dir<TAB>design<TAB>config<TAB>bld")
    ap.add_argument("--vars-mk", action="store_true")
    ap.add_argument("--sep", default="\n")
    ap.add_argument("--pkg-dir", metavar="NAME")
    ap.add_argument("--eval-mk", metavar="OP_DIR")
    ap.add_argument("--pkg", default="")
    ap.add_argument("--design", default="")
    ap.add_argument("--config", default="")
    args = ap.parse_args()

    if args.eval_mk:
        eval_mk(args.eval_mk, args.pkg, args.design, args.config, sep=args.sep)
        return

    pkgs = discover()
    if args.vars_mk:
        out = [f"VARIANT_PKGS := {' '.join(sorted(pkgs))}"]
        for k in sorted(pkgs):
            info = pkgs[k]
            out.append(f"PKG_REL_{k} := {info['rel_dir']}")
            out.append(f"PKG_DESIGN_{k} := {info['design']}")
            out.append(f"PKG_CFG_{k} := {info['config']}")
            out.append(f"PKG_BLD_{k} := {info['bld']}")
        print(args.sep.join(out))
        return
    if args.list_pkgs:
        for k in sorted(pkgs):
            print(k)
        return
    if args.list_table:
        for k in sorted(pkgs):
            info = pkgs[k]
            print(f"{k}\t{info['rel_dir']}\t{info['design']}\t{info['config']}\t{info['bld']}")
        return
    if args.pkg_dir:
        if args.pkg_dir not in pkgs:
            sys.exit(f"resolve_op.py: {args.pkg_dir}: unknown package")
        print(pkgs[args.pkg_dir]["rel_dir"])
        return


if __name__ == "__main__":
    main()
