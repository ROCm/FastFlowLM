#!/usr/bin/env python3
# gen_formats.py [--check]: check each */*/variant.toml and write std_ops/FORMATS.md (VARIANTS.md has the schema).
# --check: also exit 1 when FORMATS.md is out of date. Always exit 1 on a schema error.
import glob
import os
import re
import sys
import tomllib

Q = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINES = os.path.normpath(os.path.join(Q, "..", "..", "FLM_DLL", "detail", "aie_next"))
OUT = os.path.join(Q, "FORMATS.md")
DIRS = ("in", "out", "inout")
TAG_RE = re.compile(r"^[a-z][a-z0-9]*$")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
STATUS_RE = re.compile(r"^(general|tuned \d{4}-\d{2}-\d{2} .+)$")
COMBO_KEYS = {"name", "types", "mode", "program", "api", "test", "exe", "status"}
COMBO_NEED = {"name", "types", "mode", "program", "api", "status"}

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


def programs_of(folder):
    # All PROGRAMS := / += words of the variant Makefile.
    with open(os.path.join(folder, "Makefile")) as f:
        return {w for m in re.finditer(r"^PROGRAMS\s*[:+]?=(.*)$", f.read(), re.M) for w in m.group(1).split()}


def check_combos(rel, folder, io, combos, errors):
    ops = {n: t.split("|") for d in DIRS for n, t in io.get(d, {}).items()}
    progs = programs_of(folder)
    if not combos:
        errors.append(f"{rel}: no [[combo]]")
    seen_name, seen_key, used = set(), set(), {(n, a) for n, alts in ops.items() for a in alts}
    for c in combos:
        tag = f"{rel}: combo {c.get('name')!r}"
        if set(c) - COMBO_KEYS or COMBO_NEED - set(c):
            errors.append(f"{tag}: keys {sorted(c)}; need {sorted(COMBO_NEED)}, may have test, exe")
            continue
        if not NAME_RE.match(c["name"]) or c["name"] in seen_name:
            errors.append(f"{tag}: the name must match {NAME_RE.pattern} and be unique in the folder")
        seen_name.add(c["name"])
        t = c["types"]
        if set(t) != set(ops):
            errors.append(f"{tag}: types names {sorted(t)} are not the [io] operands {sorted(ops)}")
            continue
        for n, v in t.items():
            if v != "-" and v not in ops[n]:
                errors.append(f"{tag}: {n} = {v!r} is not one of the [io] types {ops[n]} (or '-')")
            used.discard((n, v))
        key = (tuple(sorted(t.items())), c["mode"])
        if key in seen_key:
            errors.append(f"{tag}: another combo has the same types and mode")
        seen_key.add(key)
        for p in c["program"].split():
            if p not in progs:
                errors.append(f"{tag}: program {p!r} is not in PROGRAMS of the Makefile")
        if not c["program"].split():
            errors.append(f"{tag}: program is empty")
        for e in c.get("exe", "").split():
            if not os.path.exists(os.path.join(folder, "host", e + ".cpp")):
                errors.append(f"{tag}: exe {e!r}: no host/{e}.cpp")
        if "not measured" in c["status"]:
            errors.append(f"{tag}: combo {c.get('name')!r} is not measured (VARIANTS.md section 6)")
        if not STATUS_RE.match(c["status"]):
            errors.append(f"{tag}: status {c['status']!r}: 'general' or 'tuned YYYY-MM-DD <us, gain, method>'")
    for n, a in sorted(used):
        errors.append(f"{rel}: [io] type {n} = {a!r} is in no combo")


def row(cells):
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def render():
    errors, ops, combos_md = [], {}, {}
    users = engine_packages()
    paths = sorted(glob.glob(os.path.join(Q, "*", "*", "variant.toml")))
    op_names = {os.path.relpath(p, Q).split(os.sep)[0] for p in paths}
    pkgs = {}
    for path in paths:
        folder = os.path.dirname(path)
        rel = os.path.relpath(folder, Q)
        op, tag = rel.split(os.sep)
        with open(path, "rb") as f:
            v = tomllib.load(f)
        if set(v) - {"variant", "io", "combo"}:
            errors.append(f"{rel}/variant.toml: top-level keys {sorted(v)}; allowed: variant, io, combo")
        var = v.get("variant", {})
        want = op if tag == "bf16" else f"{op}_{tag}"
        pkg = var.get("package")
        if not TAG_RE.match(tag):
            errors.append(f"{rel}: tag {tag!r} must match {TAG_RE.pattern}")
        if (var.get("op"), var.get("tag"), pkg) != (op, tag, want):
            errors.append(f"{rel}/variant.toml: [variant] op, tag, package = {var.get('op')!r}, "
                          f"{var.get('tag')!r}, {pkg!r}; the folder needs {op!r}, {tag!r}, {want!r}")
        if tag != "bf16" and want in op_names:
            errors.append(f"{rel}: package {want!r} is also the name of the op folder {want}/: choose another tag")
        if want in pkgs:
            errors.append(f"{rel}: package {want!r} also comes from {pkgs[want]}")
        pkgs[want] = rel
        io = v.get("io", {})
        if not any(io.get(d) for d in DIRS):
            errors.append(f"{rel}/variant.toml: [io] has no operands")
        for d in DIRS:
            for name, t in io.get(d, {}).items():
                for alt in t.split("|"):
                    if alt not in FORMATS:
                        errors.append(f"{rel}/variant.toml: {d}.{name}: type {alt!r} is not in common/formats.py")
        check_combos(rel, folder, io, v.get("combo", []), errors)
        cols = ["<br>".join(f"{k}: {t}" for k, t in io.get(d, {}).items()) for d in DIRS]
        ops.setdefault(op, []).append([tag, pkg, *cols, io.get("notes", ""), ", ".join(users.get(pkg, []))])
        for c in v.get("combo", []):
            t = c.get("types", {})
            combos_md.setdefault(op, []).append(
                [tag, c.get("name"), ", ".join(f"{k} {x}" for k, x in t.items()), c.get("mode", ""),
                 c.get("program", ""), c.get("api", ""), c.get("status", "")])
    if errors:
        sys.exit("gen_formats.py:\n  " + "\n  ".join(errors))

    out = ["<!-- Generated file: do not edit; run tools/gen_formats.py. -->", "",
           "# Operand formats of the std_ops packages", "",
           "This file is generated: do not edit; run `tools/gen_formats.py`.",
           "Sources: `[io]` and `[[combo]]` of each `<op>/<tag>/variant.toml` and `common/formats.py`.",
           "The schema and the words (tag, program, image, combo) are in [VARIANTS.md](VARIANTS.md).",
           "Operands are in host argument order in each column. A type `a|b` is a or b, set by a mode of the call.",
           "A combo is one type for each operand (`-`: not bound) and the mode that selects it.",
           "The engines column lists the engines under `FLM_DLL/detail/aie_next/` that ship the package.", "",
           "## Formats", "", "| name | size | description |", "|---|---|---|"]
    out += [row([k, s, d]) for k, (s, d) in FORMATS.items()]
    for op in sorted(ops):
        out += ["", f"## {op}", "", "| tag | package | in | out | inout | notes | engines |", "|---|---|---|---|---|---|---|"]
        out += [row(r) for r in ops[op]]
        out += ["", "| tag | combo | types | mode | program | api | status |", "|---|---|---|---|---|---|---|"]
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
