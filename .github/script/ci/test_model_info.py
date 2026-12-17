# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Checks of src/model_info.json against the catalogs that read it: it holds
exactly the records flm pull reads.

flm pull looks up one record for each file in a catalog entry's files, in
the record set the entry's model_info_key names (else its tag), and reads no
other (src/pull/model_downloader.cpp: load_model_file_records,
find_file_record). A record of any other file in the model's repository (the
model card README.md, LICENSE, .gitattributes, kernels the package ships
now) is never read and goes stale whenever the repository changes the file.
So:
  - every record is of a file an entry downloads from that record set;
  - every record set is one an entry uses;
  - every file an entry downloads has exactly one record, with the size and
    hash flm checks.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import changes  # noqa: E402

# The catalogs whose entries read src/model_info.json: the product's, and the
# Gemma4-open extension bundle's (which ships it as catalog/model-list.json;
# its entry names a model_info_key here). Any other catalog under src/ whose
# entries name a model_info_key fails test_every_catalog_that_reads_it_is_here.
CATALOGS = ("src/model_list.json", "src/test/model_extension_gemma4e/model-list.json")

GIT_OID = re.compile(r"^[0-9a-fA-F]{40}$")
SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


def downloads(repo: Path = REPO) -> dict[str, dict[str, list[str]]]:
    """Record set -> file -> the catalog entries that download that file
    with that record set."""
    out: dict[str, dict[str, list[str]]] = {}
    for rel in CATALOGS:
        for mid, entry in changes.load_catalog((repo / rel).read_text(encoding="utf-8")).items():
            if "file_records" in entry:  # it carries its own records
                continue
            for view in changes.download_views(entry):  # with its preferred_source too
                for name in view.get("files") or []:
                    out.setdefault(view.get("model_info_key", mid), {}).setdefault(name, []).append(f"{rel} {mid}")
    return out


def checked_hash(record: dict) -> bool:
    """Whether the record carries the hash flm checks (resolve_model_file): its
    sha256, else its LFS oid (both SHA-256), else its git blob oid."""
    if "sha256" in record:
        return bool(SHA256.match(str(record["sha256"])))
    if "lfs" in record:
        return isinstance(record["lfs"], dict) and bool(SHA256.match(str(record["lfs"].get("oid"))))
    return bool(GIT_OID.match(str(record.get("oid"))))


class ModelInfo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.info = json.loads((REPO / changes.MODEL_INFO).read_text(encoding="utf-8"))
        cls.need = downloads()

    def test_only_records_flm_reads(self):
        extra = []
        for key, records in sorted(self.info.items()):
            records = records if isinstance(records, list) else [records]
            paths = [r.get("path") if isinstance(r, dict) else r for r in records]
            unread = sorted(str(p) for p in paths if p not in self.need.get(key, {}))
            if unread:
                extra.append(f"  {key}: {', '.join(unread)}")
        self.assertFalse(extra, "records of files no catalog entry downloads; keep only the records of the "
                         "files in the entry's files (src/create_new_model.md, step 7):\n" + "\n".join(extra))

    def test_every_record_set_is_used(self):
        unused = sorted(set(self.info) - set(self.need))
        self.assertFalse(unused, "record sets no catalog entry uses (by its tag or model_info_key); "
                         "remove them with their entry: " + ", ".join(unused))

    def test_every_catalog_that_reads_it_is_here(self):
        """A catalog under src/ whose entries name a model_info_key (or their
        preferred_source does) reads this file's records: without it in
        CATALOGS, its downloads go unchecked."""
        readers = []
        for path in sorted((REPO / "src").rglob("*.json")):
            rel = path.relative_to(REPO).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            if rel not in CATALOGS and '"model_info_key"' in text and any(
                    "model_info_key" in view for entry in changes.load_catalog(text).values()
                    for view in changes.download_views(entry)):
                readers.append(rel)
        self.assertFalse(readers, "catalogs whose entries name a model_info_key, missing from CATALOGS: "
                         + ", ".join(readers))

    def test_every_download_has_one_record(self):
        problems = []
        for key, files in sorted(self.need.items()):
            records = self.info.get(key)
            if not isinstance(records, list):
                problems.append(f"{key}: no record set, which {next(iter(files.values()))[0]} needs")
                continue
            for name, users in sorted(files.items()):
                found = [r for r in records if isinstance(r, dict) and r.get("path") == name]
                if len(found) != 1:
                    problems.append(f"{key}: {len(found)} records of {name}, which {users[0]} downloads")
                    continue
                size = found[0].get("size")
                if not (isinstance(size, int) and not isinstance(size, bool) and size >= 0
                        and checked_hash(found[0])):
                    problems.append(f"{key}: {name}: no valid size or hash")
        self.assertFalse(problems, "files flm pull cannot check:\n" + "\n".join(f"  {p}" for p in problems))


class Downloads(unittest.TestCase):
    """downloads() on a small repository."""

    def test_keys_files_and_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = {"a": {"1b": {"files": ["config.json", "w.bin"]},
                            "2b": {"files": ["config.json"], "model_info_key": "shared"},
                            "3b": {"files": ["x"], "file_records": [{"path": "x"}]},
                            "4b": {"files": ["config.json"],
                                   "preferred_source": {"files": ["q.bin"], "model_info_key": "a:4b@amd"}}}}
            for rel in CATALOGS:
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(json.dumps({"models": models if rel == CATALOGS[0] else {}}),
                                        encoding="utf-8")
            need = downloads(root)
        self.assertEqual({key: sorted(files) for key, files in need.items()},
                         {"a:1b": ["config.json", "w.bin"], "shared": ["config.json"],
                          "a:4b": ["config.json"], "a:4b@amd": ["q.bin"]})


if __name__ == "__main__":
    unittest.main()
