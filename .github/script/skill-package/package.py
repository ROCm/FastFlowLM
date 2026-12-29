# SPDX-License-Identifier: MIT
# /// script
# requires-python = ">=3.10"
# dependencies = ["PyYAML==6.0.5"]
# ///
"""Build self-contained skill ZIPs for the selected agent without modifying the source."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import yaml

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parents[2] / "skills"
NAMES = sorted(p.parent.name for p in SKILLS.glob("*/SKILL.md"))


def workbuddy(skill, files):
    profile = json.loads((HERE / "workbuddy.json").read_text(encoding="utf-8"))
    profile.update(profile.pop("skills")[skill])
    source = files["SKILL.md"]
    header, separator, body = source[4:].partition("\n---\n")
    if not source.startswith("---\n") or not separator:
        raise ValueError(f"{skill}: missing SKILL.md frontmatter delimiters")
    try:
        fields = yaml.safe_load(header)
    except yaml.YAMLError as error:
        raise ValueError(f"{skill}: invalid SKILL.md YAML") from error
    if (not isinstance(fields, dict) or fields.get("name") != skill
            or not isinstance(fields.get("description"), str) or not fields["description"].strip()):
        raise ValueError(f"{skill}: invalid skill name or description")
    for key in ("display_name", "display_name_en", "description_zh", "version", "author"):
        if not profile[key].strip():
            raise ValueError(f"Missing WorkBuddy field {key}")
    fields.update(profile, description_en=fields["description"])
    fields["description"] += " " + fields["description_zh"]
    metadata = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in fields.items())
    files["SKILL.md"] = f"---\n{metadata}\n---\n{body}"
    return {f"{skill}/{name}": text for name, text in files.items()}


TARGETS = {"workbuddy": workbuddy}


def build(skill, args):
    root = SKILLS / skill
    files = {}
    for source in (root / "SKILL.md", root / "LICENSE", root / f"scripts/{skill.removeprefix('local-')}.py",
                   root / "scripts/flm.py", root / "scripts/run.ps1", root / "scripts/npu.ps1"):
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Expected a regular file: {source}")
        name = source.name if source.parent == root else f"scripts/{source.name}"
        files[name] = source.read_text(encoding="utf-8")
    entries = TARGETS[args.target](skill, files)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    package = args.output_dir / f"{skill}-{args.target}.zip"
    with ZipFile(package, "w") as output:
        for name, text in entries.items():
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            output.writestr(entry, text.encode("utf-8"), compress_type=ZIP_DEFLATED)
    with ZipFile(package) as archive:
        if archive.testzip() or set(archive.namelist()) != set(entries):
            raise ValueError("Invalid skill archive")
    print(package)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, default="workbuddy")
    parser.add_argument("--output-dir", type=Path, default=Path("dist"))
    parser.add_argument("--skill", choices=NAMES)
    args = parser.parse_args()
    for skill in [args.skill] if args.skill else NAMES:
        build(skill, args)


if __name__ == "__main__":
    main()
