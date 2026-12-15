#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
"""Check each <op>/op.toml (and any legacy <op>/<tag>/variant.toml) and write std_ops/FORMATS.md."""

import glob
import os
import re
import sys
import tomllib

Q_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the engines next to std_ops (aie4-launchlib/<engine>/Makefile)
ENGINES = os.path.normpath(os.path.join(Q_DIR, ".."))
OUT = os.path.join(Q_DIR, "FORMATS.md")
DIRS = ("in", "out", "inout")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
STATUS_RE = re.compile(r"^(general|tuned \d{4}-\d{2}-\d{2} .+)$")
COMBO_KEYS = {"name", "types", "mode", "program", "api", "test", "exe", "status"}
COMBO_NEED = {"name", "types", "mode", "program", "api", "status"}

sys.path.insert(0, os.path.join(Q_DIR, "common"))
from formats import FORMATS, FORMAT_SPEC  # noqa: E402


def engine_packages():
    users = {}
    for mk in sorted(glob.glob(os.path.join(ENGINES, "*", "Makefile"))):
        d = os.path.dirname(mk)
        eng = os.path.basename(d)
        ops_toml = os.path.join(d, "ops.toml")
        names = set()
        if os.path.exists(ops_toml):
            with open(ops_toml, "rb") as f:
                ot = tomllib.load(f)
            for inst_name, inst in ot.get("instances", {}).items():
                names.add(inst.get("preset", inst_name))
                names.add(inst_name)
                if "op" in inst:
                    names.add(inst["op"])
        cfgs = glob.glob(os.path.join(d, "config", "*.toml")) + glob.glob(os.path.join(d, "config", "*", "*.toml"))
        names.update(os.path.splitext(os.path.basename(c))[0] for c in cfgs)
        with open(mk) as f:
            for m in re.finditer(r"^OTHER_OPS\s*[?:+]?=(.*)$", f.read(), re.M):
                names.update(m.group(1).split())
        for n in sorted(names):
            users.setdefault(n, []).append(eng)
    return users


def check_combos(rel, folder, progs, io, combos, errors):
    ops = {n: t.split("|") for d in DIRS for n, t in io.get(d, {}).items()}
    if not combos:
        errors.append(f"{rel}: no [[combo]]")
    seen_name, seen_key = set(), set()
    used = {(n, a) for n, alts in ops.items() for a in alts if a != "none"}
    for c in combos:
        tag = f"{rel}: combo {c.get('name')!r}"
        if set(c) - COMBO_KEYS or COMBO_NEED - set(c):
            errors.append(f"{tag}: keys {sorted(c)}; need {sorted(COMBO_NEED)}, may have test, exe")
            continue
        if not NAME_RE.match(c["name"]) or c["name"] in seen_name:
            errors.append(f"{tag}: name must match {NAME_RE.pattern} and be unique in design")
        seen_name.add(c["name"])
        t = c["types"]
        if set(t) != set(ops):
            errors.append(f"{tag}: types names {sorted(t)} != [io] operands {sorted(ops)}")
            continue
        for n, v in t.items():
            if v not in ("-", "none") and v not in ops[n]:
                errors.append(f"{tag}: {n} = {v!r} is not in {ops[n]} (or '-')")
            used.discard((n, v))
        key = (tuple(sorted(t.items())), c["mode"])
        if key in seen_key:
            errors.append(f"{tag}: duplicate (types, mode)")
        seen_key.add(key)
        for p in c["program"].split():
            if p not in progs:
                errors.append(f"{tag}: program {p!r} not in design programs {sorted(progs)}")
        for e in c.get("exe", "").split():
            if not os.path.exists(os.path.join(folder, "host", e + ".cpp")):
                errors.append(f"{tag}: exe {e!r}: no host/{e}.cpp")
        if "not measured" in c["status"] or not STATUS_RE.match(c["status"]):
            errors.append(f"{tag}: invalid status {c['status']!r}")
    for n, a in sorted(used):
        errors.append(f"{rel}: [io] type {n} = {a!r} is in no combo")


def row(cells):
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def render():
    errors, ops_rows, combos_md = [], {}, {}
    users = engine_packages()
    seen_pkgs = {}

    for path in sorted(glob.glob(os.path.join(Q_DIR, "*", "op.toml"))):
        folder = os.path.dirname(path)
        op = os.path.basename(folder)
        with open(path, "rb") as f:
            data = tomllib.load(f)
        designs = data.get("designs", {})
        presets = data.get("presets", {})
        design_pkgs = {}
        for pk, pr in presets.items():
            if pk in seen_pkgs:
                errors.append(f"{op}/op.toml: duplicate preset {pk!r}")
            seen_pkgs[pk] = op
            design_pkgs.setdefault(pr["design"], []).append(pk)
        for dname, d in designs.items():
            io = d.get("io", {})
            for sec in DIRS:
                for name, t in io.get(sec, {}).items():
                    for alt in t.split("|"):
                        if alt not in FORMAT_SPEC:
                            errors.append(f"{op}/op.toml [{dname}]: {sec}.{name} type {alt!r} unknown")
            progs = set(d.get("programs", []))
            check_combos(f"{op}[{dname}]", folder, progs, io, d.get("combo", []), errors)
            pkgs_for_d = design_pkgs.get(dname, [f"{op}_{dname}"])
            eng_list = sorted({e for pk in pkgs_for_d for e in users.get(pk, [])})
            cols = ["<br>".join(f"{k}: {t}" for k, t in io.get(sec, {}).items()) for sec in DIRS]
            ops_rows.setdefault(op, []).append(
                [dname, ", ".join(pkgs_for_d), *cols, io.get("notes", ""), ", ".join(eng_list)]
            )
            for c in d.get("combo", []):
                t = c.get("types", {})
                combos_md.setdefault(op, []).append(
                    [dname, c.get("name"), ", ".join(f"{k} {x}" for k, x in t.items()), c.get("mode", ""),
                     c.get("program", ""), c.get("api", ""), c.get("status", "")]
                )

    for path in sorted(glob.glob(os.path.join(Q_DIR, "*", "*", "variant.toml"))):
        folder = os.path.dirname(path)
        rel = os.path.relpath(folder, Q_DIR)
        op, tag = rel.split(os.sep)
        if os.path.exists(os.path.join(Q_DIR, op, "op.toml")):
            continue
        with open(path, "rb") as f:
            v = tomllib.load(f)
        pkg = v.get("variant", {}).get("package", op if tag == "bf16" else f"{op}_{tag}")
        io = v.get("io", {})
        with open(os.path.join(folder, "Makefile")) as mf:
            progs = {w for m in re.finditer(r"^PROGRAMS\s*[:+]?=(.*)$", mf.read(), re.M) for w in m.group(1).split()}
        check_combos(rel, folder, progs, io, v.get("combo", []), errors)
        cols = ["<br>".join(f"{k}: {t}" for k, t in io.get(sec, {}).items()) for sec in DIRS]
        ops_rows.setdefault(op, []).append([tag, pkg, *cols, io.get("notes", ""), ", ".join(users.get(pkg, []))])
        for c in v.get("combo", []):
            t = c.get("types", {})
            combos_md.setdefault(op, []).append(
                [tag, c.get("name"), ", ".join(f"{k} {x}" for k, x in t.items()), c.get("mode", ""),
                 c.get("program", ""), c.get("api", ""), c.get("status", "")]
            )

    if errors:
        sys.exit("gen_formats.py:\n  " + "\n  ".join(errors))

    out = [
        "<!-- Generated file: do not edit; run tools/gen_formats.py. -->",
        "",
        "# Operand formats and designs of std_ops",
        "",
        "Generated by `tools/gen_formats.py` from each `<op>/op.toml` and `common/formats.py`.",
        "",
        "## Formats",
        "",
        "| name | size | description |",
        "|---|---|---|",
    ]
    out += [row([k, s, d]) for k, (s, d) in FORMATS.items()]
    for op in sorted(ops_rows):
        out += ["", f"## {op}", "", "| design | presets | in | out | inout | notes | engines |", "|---|---|---|---|---|---|---|"]
        out += [row(r) for r in ops_rows[op]]
        out += ["", "| design | combo | types | mode | program | api | status |", "|---|---|---|---|---|---|---|"]
        out += [row(r) for r in combos_md.get(op, [])]
    return "\n".join(out) + "\n"


def main():
    text = render()
    if "--check" in sys.argv[1:]:
        old = open(OUT).read() if os.path.exists(OUT) else ""
        if old != text:
            sys.exit("gen_formats.py --check: FORMATS.md is out of date; run tools/gen_formats.py")
        print("FORMATS.md is up to date")
        return
    with open(OUT, "w") as f:
        f.write(text)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
