#!/usr/bin/env python3
# gen_formats.py [--check]: write std_ops/FORMATS.md from the [io] tables of */*/variant.toml.
# --check: exit 1 when FORMATS.md is out of date. Exit 1 on an unknown type or a bad package name.
import glob
import os
import re
import sys
import tomllib

Q = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINES = os.path.normpath(os.path.join(Q, "..", "..", "FLM_DLL", "detail", "aie_next"))
OUT = os.path.join(Q, "FORMATS.md")
DIRS = ("in", "out", "inout")

sys.path.insert(0, os.path.join(Q, "common"))
from formats import FORMATS  # noqa: E402


def engine_packages():
    # Package -> engines: config/*.toml and config/<set>/*.toml stems, plus OTHER_OPS of the Makefile.
    users = {}
    for mk in sorted(glob.glob(os.path.join(ENGINES, "*", "Makefile"))):
        d = os.path.dirname(mk)
        cfgs = glob.glob(os.path.join(d, "config", "*.toml")) + glob.glob(os.path.join(d, "config", "*", "*.toml"))
        names = {os.path.splitext(os.path.basename(c))[0] for c in cfgs}
        with open(mk) as f:
            for m in re.finditer(r"^OTHER_OPS\s*[?:+]?=(.*)$", f.read(), re.M):
                names.update(m.group(1).split())
        for n in names:
            users.setdefault(n, []).append(os.path.basename(d))
    return users


def row(cells):
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def render():
    errors, ops = [], {}
    users = engine_packages()
    for path in sorted(glob.glob(os.path.join(Q, "*", "*", "variant.toml"))):
        rel = os.path.relpath(os.path.dirname(path), Q)
        op, tag = rel.split(os.sep)
        with open(path, "rb") as f:
            v = tomllib.load(f)
        var = v.get("variant", {})
        want = op if tag == "bf16" else f"{op}_{tag}"
        pkg = var.get("package")
        if (var.get("op"), var.get("tag"), pkg) != (op, tag, want):
            errors.append(f"{rel}/variant.toml: [variant] op, tag, package = {var.get('op')!r}, "
                          f"{var.get('tag')!r}, {pkg!r}; the folder needs {op!r}, {tag!r}, {want!r}")
        io = v.get("io", {})
        if not any(io.get(d) for d in DIRS):
            errors.append(f"{rel}/variant.toml: [io] has no operands")
        for d in DIRS:
            for name, t in io.get(d, {}).items():
                for alt in t.split("|"):
                    if alt not in FORMATS:
                        errors.append(f"{rel}/variant.toml: {d}.{name}: type {alt!r} is not in common/formats.py")
        cols = ["<br>".join(f"{k}: {t}" for k, t in io.get(d, {}).items()) for d in DIRS]
        ops.setdefault(op, []).append([tag, pkg, *cols, io.get("notes", ""), ", ".join(users.get(pkg, []))])
    if errors:
        sys.exit("gen_formats.py:\n  " + "\n  ".join(errors))

    out = ["<!-- Generated file: do not edit; run tools/gen_formats.py. -->", "",
           "# Operand formats of the std_ops packages", "",
           "This file is generated: do not edit; run `tools/gen_formats.py`.",
           "Sources: the `[io]` table of each `<op>/<tag>/variant.toml` and `common/formats.py`.",
           "Operands are in host argument order in each column. A type `a|b` is a or b, set by a mode of the call.",
           "The engines column lists the engines under `FLM_DLL/detail/aie_next/` that ship the package.", "",
           "## Formats", "", "| name | size | description |", "|---|---|---|"]
    out += [row([k, s, d]) for k, (s, d) in FORMATS.items()]
    for op in sorted(ops):
        out += ["", f"## {op}", "", "| tag | package | in | out | inout | notes | engines |", "|---|---|---|---|---|---|---|"]
        out += [row(r) for r in ops[op]]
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
