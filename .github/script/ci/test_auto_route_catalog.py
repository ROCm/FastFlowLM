"""Check WP-71 catalog dispositions without a model, compiler, or device.

Reads src/model_list.json and the exact-tag tables actually used by
src/common/route/auto_route.cpp, so adding a catalog chat model without
assigning it a tier fails instead of silently ranking it last.

Run: python3 .github/script/ci/test_auto_route_catalog.py
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / ".github" / "script"))
from npu_test.suites import api  # noqa: E402

TABLES = {
    "kTier0Tags": 0,
    "kTier1Tags": 1,
    "kTier2Tags": 2,
    "kTier3Tags": 3,
    "kExcludedTags": "excluded",
}


def backend_for_package(family: str, package: dict) -> str:
    # Mirror model_list.hpp: explicit "backend" takes precedence over family suffix inference.
    explicit = package.get("backend")
    if isinstance(explicit, str) and explicit:
        return explicit
    if family.endswith("-core"):
        return "core"
    if family.endswith("-oga-hipep"):
        return "oga-hipep"
    return "flm"


def catalog_aie2p_tags(entries: dict | None = None) -> dict[str, dict]:
    if entries is None:
        entries = json.loads((ROOT / "src" / "model_list.json").read_text(encoding="utf-8"))
    result = {}
    for family, versions in entries["models"].items():
        for version, package in versions.items():
            if not is_chat_catalog_package(family, package):
                continue
            # Native aie2p ("flm") packages and all "oga-hipep" entries (whether named
            # by suffix or explicit "backend": "oga-hipep") are separately checked exact sets.
            backend = backend_for_package(family, package)
            platforms = package.get("supported_platforms")
            # Mirror model_list.hpp: omitting supported_platforms means supported on every platform.
            supports_aie2p = platforms is None or "aie2p" in platforms
            if (backend == "flm" and supports_aie2p) or backend == "oga-hipep":
                result[f"{family}:{version}"] = package
    return result


def is_chat_catalog_package(family: str, package: dict) -> bool:
    # Match FLM's built-in chat-completions inventory boundary: models that
    # support only ASR/transcription, embedding/reranking, System One or
    # dedicated audio decoding are not conversational chat candidates.
    details = package.get("details", {})
    catalog_family = details.get("family", family)
    if package.get("model_kind") in {"embedding", "rerank"}:
        return False
    return not ("whisper" in catalog_family or catalog_family == "r2t2"
                or catalog_family in {"parakeet-tdt-v2", "parakeet-tdt-v3", "cohere-transcribe2", "qwen3-asr", "qwen3-tts"}
                or catalog_family in {"d1", "d1-omni", "d3", "embed-gemma", "embed-gemma2", "bert-embed"})


def source_dispositions() -> dict[str, int | str]:
    source = (ROOT / "src" / "common" / "route" / "auto_route.cpp").read_text(encoding="utf-8")
    dispositions = {}
    for name, disposition in TABLES.items():
        match = re.search(
            rf"constexpr std::array<std::string_view, (\d+)> {name} = {{(.*?)}};",
            source, re.DOTALL,
        )
        assert match is not None, f"missing C++ table {name}"
        declared = int(match.group(1))
        tags = re.findall(r'"([^"]+)"', match.group(2))
        assert len(tags) == declared, f"{name}: {len(tags)} tags, declares {declared}"
        for tag in tags:
            assert tag not in dispositions, f"duplicate disposition: {tag}"
            dispositions[tag] = disposition
    return dispositions


def main() -> None:
    catalog = catalog_aie2p_tags()
    dispositions = source_dispositions()
    unknown = set(dispositions) - set(catalog)
    missing = set(catalog) - set(dispositions)
    assert not unknown, f"router tags absent from aie2p catalog: {sorted(unknown)}"
    assert not missing, f"aie2p chat catalog entries without a tier/exclusion: {sorted(missing)}"

    # The CI anchor filter must use the same dedicated model set as C++.
    excluded = {tag for tag, disposition in dispositions.items() if disposition == "excluded"}
    assert excluded == api.AUTO_MODEL_EXCLUDED, (
        f"C++/CI excluded mismatch: C++ only {sorted(excluded - api.AUTO_MODEL_EXCLUDED)}, "
        f"CI only {sorted(api.AUTO_MODEL_EXCLUDED - excluded)}"
    )
    print(f"PASS: {len(catalog)} Chat tags classified; "
          f"{len(excluded)} exclusions match the CI plan")


class CatalogDispositions(unittest.TestCase):
    def test_catalog_matches_cxx_and_ci(self):
        with contextlib.redirect_stdout(io.StringIO()):
            main()

    def test_unknown_and_hipep_deletion_are_detected(self):
        for bogus in ("nonexistent:99b", "nonexistent-oga-hipep:99b"):
            with mock.patch.object(sys.modules[__name__], "source_dispositions",
                                   return_value={**source_dispositions(), bogus: 3}):
                with self.assertRaisesRegex(AssertionError, bogus):
                    main()
        table = source_dispositions()
        del table["qwen4-oga-hipep:35b-a3b"]
        with mock.patch.object(sys.modules[__name__], "source_dispositions", return_value=table):
            with self.assertRaisesRegex(AssertionError, "qwen4-oga-hipep:35b-a3b"):
                main()

    def test_explicit_hipep_backend_alias_is_detected(self):
        entries = json.loads((ROOT / "src" / "model_list.json").read_text(encoding="utf-8"))
        cloned = dict(entries["models"]["qwen3.5-oga-hipep"]["9b"])
        cloned["backend"] = "oga-hipep"
        entries["models"]["qwen3.5-gpu-alias"] = {"9b": cloned}
        with mock.patch.object(sys.modules[__name__], "catalog_aie2p_tags",
                               return_value=catalog_aie2p_tags(entries)):
            with self.assertRaisesRegex(AssertionError, "qwen3.5-gpu-alias:9b"):
                main()

    def test_missing_supported_platforms_native_alias_is_detected(self):
        entries = json.loads((ROOT / "src" / "model_list.json").read_text(encoding="utf-8"))
        cloned = dict(entries["models"]["qwen3.5"]["9b"])
        cloned.pop("supported_platforms", None)
        entries["models"]["unranked-alias"] = {"9b": cloned}
        with mock.patch.object(sys.modules[__name__], "catalog_aie2p_tags",
                               return_value=catalog_aie2p_tags(entries)):
            with self.assertRaisesRegex(AssertionError, "unranked-alias:9b"):
                main()


if __name__ == "__main__":
    unittest.main(verbosity=2)
