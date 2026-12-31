# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests of ci_select.py, .github/ci/manifest.yml and platform_hunks.py.

Three kinds:
  coverage  every tracked path matches a rule, decides alone what
            changes.py decides for it, and takes the rule meant for it;
            every rule is the first match of some path
  golden    the last 100 merged pull requests (fixtures/merged_prs.json,
            their file lists) decide the same through both selectors, bar
            KNOWN_DIFFERENCES; with their merge commits in the clone, the
            Windows overlay on their real diffs gives WINDOWS_PRS
  unit      the rule order, the unknown-path error, the YAML subset, the
            globs, and the Windows hunk detector's edge cases

The checks against the repository's paths (every path has a rule, every
rule is reached, every path decides as changes.py does, the facets, Build
and Test's CI is never outside, the hunk golden, the Windows-inert paths,
whole-file Windows sources have a path rule, no new derived macro) are
skipped with FLM_CI_SELECTOR_TESTS=quick, which Build and Test sets when the
selector side (the manifest, ci_select.py, platform_hunks.py, this file, the
fixtures) did not change, and on a run with no base. While the selector runs
in shadow, a pull request that only changes changes.py or adds a path
somewhere new is not held up by the manifest: ci-checks' drift check runs
them and only warns (started in the background by "Start the manifest
selector drift check", reported by "Manifest selector drift") on every run
that runs the CI unit tests whole, not on a documentation-only or verified
swap commit's run (ci_checks_scope.py), the shadow summary shows the
difference, and the manifest catches up. At the cutover they become
mandatory again. FLM_CI_GOLDEN_GIT=1 adds the real-diff
replay of both selectors' whole decision (minutes; by hand).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import changes  # noqa: E402

sys.modules.setdefault("changes", changes)
import ci_select  # noqa: E402
import platform_hunks as ph  # noqa: E402

MANIFEST = REPO / ci_select.MANIFEST
FIXTURE = HERE / "fixtures" / "merged_prs.json"

# Pull requests of the fixture whose outputs differ between the two
# selectors, and why. Each must still differ (a stale entry fails).
KNOWN_DIFFERENCES = {
    1324: "deletes .github/script/ci/check_text_only.sh and .github/workflows/text-only-build.yml, which no "
          "rule names: a deleted path is classified by the base revision's manifest (deleted_paths), and "
          "#1324's base predates the manifest, so unknown_path fails the plan; changes.py counted both as "
          "outside build_and_test_closure. Once the manifest is on main every base has one, so this cannot "
          "recur",
}

# Tracked paths that may decide differently alone, and why: a rule added to
# the manifest on purpose (changes.py is frozen), shown in the shadow
# summary until the cutover. Each must still differ.
PATH_DIFFERENCES: dict = {
    ".github/script/npu_test/bench.py":
        "the oga-hipep bench, which Test Windows HIPEP runs on the full tier only: no job of a pull request "
        "runs it, so the manifest gives it the CI unit tests alone (ci/test_hipep_bench.py); changes.py, "
        "frozen, takes it for the npu_test harness and runs every suite and Test Windows HIPEP",
}

SHADOW = ("the CI manifest .github/ci/manifest.yml (read by ci_select.py, which runs in shadow beside "
          "changes.py until the cutover; it fails closed, so every path needs a rule)")

FULL = os.environ.get("FLM_CI_SELECTOR_TESTS", "full") != "quick"
slow = unittest.skipUnless(FULL, "FLM_CI_SELECTOR_TESTS=quick: the selector side did not change (shadow)")


def tracked_files() -> list:
    try:
        out = subprocess.run(["git", "-c", "core.quotePath=false", "-C", str(REPO), "ls-files"],
                             capture_output=True, text=True, encoding="utf-8", check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [f for f in out.splitlines() if f]


class Shared:
    manifest = None
    catalog = None
    engines = None
    libs = None

    @classmethod
    def load(cls):
        if cls.manifest is None:
            cls.manifest = ci_select.Manifest.load(MANIFEST)
            cls.catalog = (REPO / changes.MODEL_LIST).read_text(encoding="utf-8")
            cls.engines = changes.load_devkit_engines()
            cls.libs = changes.engine_library_files(cls.engines)
        return cls


def decisions(files: list) -> tuple:
    s = Shared.load()
    legacy = changes.decide(files, None, s.catalog, s.engines, s.libs)
    ours = ci_select.decide(files, s.manifest, None, s.catalog, s.engines, s.libs)
    # As a pull request's run, the one event whose build output depends on
    # the files.
    legacy.pull_request = ours.pull_request = True
    return legacy, ours


def both(files: list) -> tuple:
    legacy, ours = decisions(files)
    return legacy.outputs(), ours.outputs()


def differing(legacy, ours) -> list:
    """The outputs two decisions differ in, and "unconfined_kinds" when
    their unconfined files' kinds do (changes.UNCONFINE_KINDS, which decide
    between the server panel and the stand-in, model_panel)."""
    lo, oo = legacy.outputs(), ours.outputs()
    keys = [k for k in lo if lo[k] != oo[k]]
    return keys + (["unconfined_kinds"] if legacy.unconfined_kinds != ours.unconfined_kinds else [])


class Coverage(unittest.TestCase):
    """Every tracked path, alone."""

    @classmethod
    def setUpClass(cls):
        cls.files = tracked_files()
        if not cls.files:
            raise unittest.SkipTest("git ls-files is not available")
        cls.s = Shared.load()

    @slow
    def test_every_path_matches_a_rule(self):
        unknown = [f for f in self.files if self.s.manifest.rule_for(f) is None]
        self.assertEqual(unknown, [], f"{SHADOW}: " + self.s.manifest.hint(unknown) if unknown else "")

    @slow
    def test_every_path_decides_as_changes_py(self):
        # One path at a time: whatever rule a path takes, it must give what
        # changes.py gives for it, summary included, and unconfine as the
        # same kind (the stand-in panel's test, differing).
        wrong, differ = [], set()
        for f in self.files:
            keys = differing(*decisions([f]))
            if keys:
                differ.add(f)
                if f not in PATH_DIFFERENCES:
                    wrong.append(f"{f}: {self.s.manifest.rule_for(f).label(f)}: {keys}")
        self.assertEqual(wrong[:20], [], f"{len(wrong)} path(s) differ: fix the rule, or list the path in "
                                         "PATH_DIFFERENCES with the reason")
        self.assertEqual(sorted(set(PATH_DIFFERENCES) - differ), [], "these now agree: drop them")

    @slow
    def test_every_rule_is_the_first_match_of_a_path(self):
        golden = {f for pr in json.loads(FIXTURE.read_text(encoding="utf-8")) for f in pr["files"]}
        hit = {self.s.manifest.rule_for(f).index for f in set(self.files) | golden
               if self.s.manifest.rule_for(f) is not None}
        dead = [r.label() for r in self.s.manifest.rules if r.index not in hit]
        self.assertEqual(dead, [], f"a rule of {SHADOW} that no tracked or golden path reaches: remove it "
                                   "(a deleted file keeps the base revision's rule) or move it up")

    @slow
    def test_build_and_test_ci_is_never_outside(self):
        # The workflows and actions Build and Test reaches through uses:
        # (changes.build_and_test_closure, which follows them) must take a
        # rule that runs something: a reusable workflow it calls is tested
        # before it merges. The scripts are named one by one in the rules.
        closure = changes.build_and_test_closure(REPO)
        self.assertIsNotNone(closure)
        outside = []
        for entry in sorted(closure):
            if not entry.startswith((".github/workflows/", ".github/actions/")):
                continue
            paths = [entry] if not entry.endswith("/") else \
                [f for f in self.files if f.startswith(entry)]
            for f in paths:
                rule = self.s.manifest.rule_for(f)
                if rule is None or rule.fields["class"] == "outside":
                    outside.append(f"{f}: {rule.label(f) if rule else 'no rule'}")
        self.assertEqual(outside, [], "Build and Test runs these: name them in .github/ci/manifest.yml's "
                                      "workflow rule (or the one for what they build)")

    def test_no_workflow_catch_all(self):
        # A new workflow is unknown until someone says what it is.
        self.assertIsNone(self.s.manifest.rule_for(".github/workflows/brand-new.yml"))
        self.assertIsNone(self.s.manifest.rule_for(".github/actions/brand-new/action.yml"))

    def test_intended_rules(self):
        # What a few paths are, as the manifest's comments say.
        expect = {
            "docs/index.md": "docs",
            ".github/script/npu_test/README.md": "docs",         # the harness's README: no CI reads it
            ".github/script/devkit-bench/README.md": "bench-ci",
            ".github/script/ci/ci_alert.py": "ci-unit",          # #1402: only ci-alert.yml runs it
            ".github/script/ci/ci_select.py": "ci-unit",
            ".github/script/ci/carry_verdict.py": "ci-unit",     # in shadow, and main's copy runs
            # No pull request's run runs it, and a push to main runs main's copy before it.
            ".github/script/ci/push_carry.py": "ci-unit",
            # Only the nightly and a release run it, and a failure runs the STX Halo's full tier.
            ".github/script/ci/hipep_cadence.py": "ci-unit",
            ".github/ci/manifest.yml": "ci-unit",
            ".github/script/ci/test_select.py": "ci-unit",
            # ci-checks' runner of the unit tests, its weights and its scope: that job alone reads them.
            ".github/script/ci/run_unit_tests.py": "ci-unit",
            ".github/script/ci/unit_test_seconds.json": "ci-unit",
            ".github/script/ci/ci_checks_scope.py": "ci-unit",
            ".github/script/ci/fixtures/merged_prs.json": "ci-unit",
            ".github/script/ci/changes.py": "workflow",
            # The NPU start gate: every NPU test job of a pull request runs its own copy.
            ".github/script/ci/early_exit.py": "workflow",
            ".github/script/ci/setup_windows_deps.ps1": "win-deps",
            ".github/script/ci/hipep_machines.py": "gpu",
            ".github/script/ci/msi_smoke.py": "packaging",
            ".github/workflows/build-and-test.yml": "workflow",
            ".github/workflows/cpu-tests.yml": "ci-unit",
            ".github/script/npu_test/known_failures.json": "ci-unit",
            ".github/script/npu_test/harness.py": "harness",
            ".github/script/npu_test/bench.py": "ci-unit",       # run on the full tier only
            ".github/script/npu_test/suites/shutdown.py": "suite",
            "src/server/server.cpp": "server",
            "src/model_list.json": "catalog",
            "src/common/oga/oga_runtime_install.cpp": "gpu",
            "src/test/openai_api_test/test_tools.py": "suite",
            "src/test/sampler/CMakeLists.txt": "cpu-only",
            "src/common/AutoModel/modeling_qwen3.cpp": "family",
            "src/common/AutoModel/automodel.cpp": "runtime",
            "flm-dev-kit/FLM_DLL/detail/llama_npu/llama_npu.cpp": "engine",
            "flm-dev-kit/FLM_Xclbin/toolchain.lock": "kernel-image",
            "docker/aie-build.Dockerfile": "kernel-image",
            "Dockerfile": "outside",
            "debian/control": "packaging",
        }
        for path, impact in expect.items():
            with self.subTest(path=path):
                rule = self.s.manifest.rule_for(path)
                self.assertIsNotNone(rule)
                self.assertEqual(rule.impact, impact)


def near_paths(files: list) -> set:
    """Paths beside the tracked ones that no tracked file shows: each path
    as a directory, a new subdirectory beside it, and a name it is the
    prefix or suffix of. A glob ending where changes.py's regex only
    matches a prefix (or the reverse) differs on these."""
    out = set()
    for f in files:
        folder, _, name = f.rpartition("/")
        folder = folder + "/" if folder else ""
        out |= {f, f + "/x/y.cpp", f"{folder}zz_new/y.cpp", f"{folder}zz_{name}", f"{folder}{name}_zz"}
    return out


class Facets(unittest.TestCase):
    """Each also: facet against the changes.py table it replaces, on the
    tracked paths and the paths next to them (near_paths)."""

    # facet -> (changes.py's test, whether the facet must equal it or only
    # include it: hipep also names the suites Test Windows HIPEP runs).
    TABLES = {
        "deb": (changes.DEB_INPUTS.match, True),
        "msi": (changes.MSI_INPUTS.match, True),
        "devkit-catalog": (changes.DEVKIT_CATALOG.match, True),
        "source": (changes.SOURCE_BUILD.match, True),
        "asr-full": (changes.ASR_ONLY.match, True),
        "asr-lines": (changes.ASR_SHARED.match, True),
        "devkit-ci": (changes.DEVKIT_CI.match, True),
        "engine-build-ci": (changes.ENGINE_BUILD_CI.match, True),
        "hrx-pin": (changes.HRX_PIN.match, True),
        "shipped-kernel": (changes.SHIPPED_KERNEL.match, True),
        "xrt-library": (lambda p: p.startswith("src/lib/xrt/"), True),
        "hipep": (changes.HIPEP_SHARED.match, False),
    }

    @slow
    def test_facets_match_the_regexes_they_replace(self):
        files = tracked_files()
        if not files:
            self.skipTest("git ls-files is not available")
        m = Shared.load().manifest
        wrong: dict = {}
        for path in sorted(near_paths(files)):
            tags, _ = m.facets(path)
            for tag, (test, equal) in self.TABLES.items():
                legacy = bool(test(path))
                if legacy != (tag in tags) and (equal or legacy):
                    wrong.setdefault(tag, []).append(f"{path}: changes.py {legacy}, manifest {tag in tags}")
        self.assertEqual({t: w[:5] for t, w in wrong.items()}, {},
                         "an also: glob in .github/ci/manifest.yml matches other paths than the changes.py "
                         "table it replaces (a prefix regex wants ** at the end of the glob)")

    def test_the_prefix_cases(self):
        # The ones a whole-name glob missed: changes.py reads them as prefixes.
        for path in (".github/script/npu_test/lib/x.py", "src/detail/gemma4e_npu/gemma4e_audio/x.cpp",
                     "src/lib/xrt/qwen3_asr_npu/x", "src/lib/xrt/whisper_npu_dir/x.so"):
            with self.subTest(path=path):
                legacy, ours = both([path])
                self.assertEqual({k: ours[k] for k in legacy if legacy[k] != ours[k]}, {})


class Golden(unittest.TestCase):
    """The last 100 merged pull requests' file lists, through both."""

    @classmethod
    def setUpClass(cls):
        cls.prs = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_fixture(self):
        self.assertEqual(len(self.prs), 100)
        for pr in self.prs:
            self.assertEqual(set(pr), {"number", "merged_at", "merge_commit", "files"})
            self.assertTrue(pr["files"])

    def test_same_outputs(self):
        differ = {}
        for pr in self.prs:
            try:
                legacy, ours = both(pr["files"])
            except ci_select.UnknownPath as exc:
                differ[pr["number"]] = f"unknown path(s): {exc.paths}"
                continue
            keys = [k for k in legacy if legacy[k] != ours[k]]
            if keys:
                differ[pr["number"]] = keys
        unexplained = {n: why for n, why in differ.items() if n not in KNOWN_DIFFERENCES}
        self.assertEqual(unexplained, {}, "a pull request decides differently: fix the manifest, or add it to "
                                          "KNOWN_DIFFERENCES with the reason")
        stale = sorted(set(KNOWN_DIFFERENCES) - set(differ))
        self.assertEqual(stale, [], "these now agree: drop them from KNOWN_DIFFERENCES")

    def test_windows_paths(self):
        # The overlay's path rules alone (the fixture holds no hunks): the
        # pull requests that touch a pure-Windows path.
        s = Shared.load()
        hit = sorted(pr["number"] for pr in self.prs if s.manifest.windows_path_hits(pr["files"]))
        self.assertEqual(hit, WINDOWS_PATH_PRS)


def have_commits(*revs: str) -> bool:
    try:
        return all(subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{r}^{{commit}}"],
                                  capture_output=True).returncode == 0 for r in revs)
    except OSError:
        return False


@slow
class HunkGolden(unittest.TestCase):
    """The Windows overlay on the fixture's real diffs (each merge commit
    against its first parent) and on #1241, the case for D1's hunk rule:
    exactly WINDOWS_PRS, with the hunk-only hits where expected."""

    @classmethod
    def setUpClass(cls):
        cls.prs = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.prs.append({"number": 1241, "merge_commit": PR_1241, "files": None})
        if not have_commits(*(pr["merge_commit"] for pr in cls.prs)):
            raise unittest.SkipTest("the fixture's merge commits are not in this clone (fetch-depth 0 needed)")

    def test_windows_prs(self):
        m = Shared.load().manifest
        got, hunk_only = [], {}
        for pr in self.prs:
            git = changes.Git(REPO, pr["merge_commit"] + "^1", pr["merge_commit"])
            files = pr["files"] or git.files()
            found = ci_select.windows_hits(m, files, git, REPO)
            if found:
                got.append(pr["number"])
                if not m.windows_path_hits(files):
                    hunk_only[pr["number"]] = sorted({(h.path, h.kind) for h in found})
        self.assertEqual(sorted(got), WINDOWS_PRS)
        self.assertEqual(hunk_only, HUNK_ONLY_PRS)


PR_1241 = "3bcd50763372c3ad234df0545e4a76c0fe706c60"
# The fixture's pull requests (and #1241) the Windows overlay hits on their
# real diffs: the path rules (WINDOWS_PATH_PRS) and the hunk-only ones.
WINDOWS_PRS = [1241, 1252, 1253, 1259, 1265, 1266, 1278, 1279, 1282, 1290, 1295, 1297, 1300, 1301, 1303, 1306,
               1309, 1311, 1318, 1319, 1321, 1322, 1324, 1330, 1342, 1344, 1347, 1350, 1353, 1356, 1361, 1364,
               1370, 1373, 1377, 1403]
HUNK_ONLY_PRS = {
    1241: [("src/runner/runner.cpp", "npu"), ("src/server/rest_handler.cpp", "npu"),
           ("src/server/server.cpp", "npu")],
    1282: [("src/include/hrx_cpp/hrx_cpp.hpp", "npu")],
    1295: [("src/pull/download_tls.hpp", "npu")],
    1318: [("src/test/model_config_tolerance/test_model_config_tolerance.cpp", "cpu-win")],
}


@unittest.skipUnless(os.environ.get("FLM_CI_GOLDEN_GIT") == "1", "FLM_CI_GOLDEN_GIT=1 replays the real diffs")
class GitGolden(unittest.TestCase):
    """Both selectors' whole decision on real diffs: the catalog diff, the
    ASR lines, engines.json, the swap rules. The fixture's merge commits,
    and the pull request branches holding dev-kit swap commits that are
    still on origin, with swap-verified false and true."""

    SWAP_BRANCHES = ("origin/feat/d1-3b", "origin/perf/qwen35-dflash2-4b", "origin/feat/d1-omni",
                     "origin/fix/dflash-seeded-deterministic-guard")

    def compare(self, base: str, head: str, swap_verified: str) -> dict:
        args = SimpleNamespace(base=base, head=head, files=None, repo=REPO, swap_verified=swap_verified,
                               event="pull_request")
        inp = ci_select.gather(args)
        ours, _, _ = ci_select.select_outputs(inp, Shared.load().manifest)
        legacy = ci_select.legacy_outputs(inp)
        return {k: (legacy[k], ours.get(k)) for k in legacy if legacy[k] != ours.get(k)}

    def test_merge_commits(self):
        differ = {}
        for pr in json.loads(FIXTURE.read_text(encoding="utf-8")):
            if not have_commits(pr["merge_commit"]):
                continue
            try:
                keys = self.compare(pr["merge_commit"] + "^1", pr["merge_commit"], "")
            except ci_select.UnknownPath as exc:
                keys = {"unknown": exc.paths}
            if keys:
                differ[pr["number"]] = keys
        self.assertEqual(sorted(set(differ) - set(KNOWN_DIFFERENCES)), [], differ)

    def test_swap_branches(self):
        branches = [b for b in self.SWAP_BRANCHES if have_commits(b)]
        if not branches:
            self.skipTest("no swap-commit branch on origin")
        for branch in branches:
            for verified in ("false", "true"):
                with self.subTest(branch=branch, swap_verified=verified):
                    self.assertEqual(self.compare("origin/main", branch, verified), {})


# The fixture's pull requests whose file lists hit overlays.windows.paths.
WINDOWS_PATH_PRS = [1252, 1253, 1259, 1265, 1266, 1278, 1279, 1290, 1297, 1300, 1301, 1303, 1306, 1309, 1311, 1319, 1321,
                    1322, 1324, 1330, 1342, 1344, 1347, 1350, 1353, 1356, 1361, 1364, 1370, 1373, 1377, 1403]


class ManifestData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.s = Shared.load()
        cls.data = cls.s.manifest.data

    def test_parser_agrees_with_pyyaml(self):
        try:
            import yaml  # noqa: F401  (not on the runners: checked where it is installed)
        except ImportError:
            self.skipTest("PyYAML not installed")
        text = MANIFEST.read_text(encoding="utf-8")
        self.assertEqual(ci_select.parse_yaml(text), yaml.safe_load(text))

    def test_model_sets_exist(self):
        for name, ref in self.data["model_sets"].items():
            with self.subTest(name=name):
                text = (REPO / ref["source"]).read_text(encoding="utf-8")
                self.assertRegex(text, rf"(?m)^{re.escape(ref['name'])}\s*[:=]")

    def test_capabilities_match_changes_py(self):
        caps = self.data["capabilities_to_suites"]
        chat = {"x:1": {"details": {"family": "fam"}}}
        self.assertEqual(changes.family_suites({"fam"}, chat), set(caps["chat"]))
        audio = {"x:1": {"details": {"family": "fam"}, "asr": True}}
        self.assertEqual(changes.family_suites({"fam"}, audio), set(caps["chat"]) | set(caps["audio_in"]))
        by_label = {label: suite for label, suite in changes.LABEL_SUITES}
        self.assertEqual({by_label["decision"]}, set(caps["decision"]))
        self.assertEqual({by_label["embeddings"]}, set(caps["embedding"]))
        self.assertEqual({by_label["transcription"]}, set(caps["transcribe"]))

    def test_quarantine(self):
        entries = self.data["quarantine"]
        self.assertIsInstance(entries, list)
        self.assertLessEqual(len(entries), 10)
        for entry in entries:
            self.assertEqual(set(entry), {"case", "models", "variants", "owner", "issue", "expires"})

    @slow
    def test_windows_inert(self):
        m = self.s.manifest
        for path in ("docs/setup.ps1", "src/inno/flm.iss", "src/Makefile", "src/test/phi4_core/run.ps1",
                     "src/WinSetup.ps1"):
            self.assertTrue(m.windows_inert.match(path), path)
        for path in ("src/inno/get_files.bat", "src/inno/logo.ico"):
            self.assertFalse(m.windows_inert.match(path), f"{path} is an MSI input")
            self.assertTrue(m.windows_path_hits([path]), path)
        for f in tracked_files():
            if m.windows_inert.match(f):
                for rx, _ in m.windows_paths:
                    self.assertFalse(rx.match(f), f"{f} is both inert and a Windows path")

    @slow
    def test_whole_file_windows_sources_have_path_rules(self):
        # E8: a source that is (nearly) all Windows-only code changes Windows
        # above or below its guard too, which no hunk shows: it needs a path
        # rule. A new such file fails here until it has one.
        m = self.s.manifest
        missing = []
        for f in tracked_files():
            if not f.startswith("src/") or ph.language(f) != "cpp":
                continue
            lines = (REPO / f).read_text(encoding="utf-8", errors="replace").splitlines()
            code = [i for i, line in enumerate(lines, 1) if line.strip()]
            if len(code) < 20:
                continue
            rmap = ph.regions(f, lines, m.unknown_macros)
            windows = sum(1 for i in code if ph.windows_only(rmap.sets[i]))
            if windows >= 0.9 * len(code) and not m.windows_path_hits([f]):
                missing.append(f)
        self.assertEqual(missing, [], f"(nearly) all Windows-only code: add these to overlays.windows.paths "
                                      f"of {SHADOW}")

    @slow
    def test_no_new_derived_macros(self):
        # E10: a macro #defined only in Windows code and tested later counts
        # as Windows. None exists today; a new one should be looked at.
        found = {}
        for f in tracked_files():
            if ph.language(f) != "cpp" or not f.startswith(("src/", "flm-dev-kit/FLM_DLL/")):
                continue
            path = REPO / f
            if not path.is_file():
                continue
            names = ph.derived_macros(path.read_text(encoding="utf-8", errors="replace").splitlines(),
                                      self.s.manifest.unknown_macros)
            if names:
                found[f] = sorted(names)
        self.assertEqual(found, DERIVED_MACROS, "a macro #defined only in Windows code and tested later: "
                         "the Windows overlay (platform_hunks.py) counts it as Windows; check it does what you "
                         "mean and update DERIVED_MACROS in .github/script/ci/test_select.py")


# Derived macros at HEAD (path -> names); see test_no_new_derived_macros.
# All in vendored headers, and Windows-only as the detector takes them
# (each is set only under _WIN32 or _MSC_VER).
DERIVED_MACROS = {
    "flm-dev-kit/FLM_DLL/include/nlohmann/thirdparty/hedley/hedley.hpp": ["JSON_HEDLEY_MSVC_VERSION"],
    "src/include/dr_libs/dr_flac.h": ["DRFLAC_HAS_WFOPEN", "DRFLAC_IMPLEMENT_CLZ_MSVC"],
    "src/include/dr_libs/dr_mp3.h": ["DRMP3_HAS_WFOPEN"],
    "src/include/dr_libs/dr_wav.h": ["DRWAV_HAS_WFOPEN"],
    "src/include/nlohmann/thirdparty/hedley/hedley.hpp": ["JSON_HEDLEY_MSVC_VERSION"],
}


def small_manifest(rules: str, also: str = "") -> ci_select.Manifest:
    text = ("version: 1\nunknown_path: error\nimpacts:\n  docs: {class: docs}\n"
            "  runtime: {class: code, suites: all}\n  outside: {class: outside}\n"
            f"rules:\n{rules}" + (f"also:\n{also}" if also else ""))
    return ci_select.Manifest(ci_select.parse_yaml(text))


class Rules(unittest.TestCase):

    def test_first_match_wins(self):
        m = small_manifest('  - {paths: ["src/a/**"], impact: outside}\n'
                           '  - {paths: ["src/**"], impact: runtime}\n')
        self.assertEqual(m.rule_for("src/a/x.cpp").impact, "outside")
        self.assertEqual(m.rule_for("src/b/x.cpp").impact, "runtime")
        m = small_manifest('  - {paths: ["src/**"], impact: runtime}\n'
                           '  - {paths: ["src/a/**"], impact: outside}\n')
        self.assertEqual(m.rule_for("src/a/x.cpp").impact, "runtime")

    def test_union_across_files(self):
        legacy, ours = both(["docs/index.md", "src/server/server.cpp"])
        self.assertEqual(ours["run_tests"], "true")
        self.assertEqual(legacy, ours)

    def test_model_info_records_no_download_reads(self):
        """Both selectors leave out a model_info.json change only to records of
        files no catalog entry downloads (changes.inert_model_info)."""
        s = Shared.load()
        info = json.loads((REPO / changes.MODEL_INFO).read_text(encoding="utf-8"))
        key = next(iter(info))
        head = dict(info, **{key: info[key] + [{"type": "file", "oid": "0" * 40, "size": 1, "path": "README.md"}]})
        sides = {"base": {changes.MODEL_LIST: s.catalog, changes.MODEL_INFO: json.dumps(info)},
                 "head": {changes.MODEL_LIST: s.catalog, changes.MODEL_INFO: json.dumps(head)}}
        git = SimpleNamespace(merge_base=None, show=lambda side, path: sides[side].get(path),
                              changed_lines=lambda paths: "")
        files = [changes.MODEL_INFO, "docs/index.md"]
        legacy = changes.decide(files, git, s.catalog, s.engines, s.libs)
        ours = ci_select.decide(files, s.manifest, git, s.catalog, s.engines, s.libs)
        legacy.pull_request = ours.pull_request = True
        self.assertEqual((ours.outputs()["run_tests"], ours.outputs()["build"]), ("false", "false"))
        self.assertEqual(legacy.outputs(), ours.outputs())

    def test_also_adds_whatever_the_rule(self):
        m = small_manifest('  - {paths: ["**"], impact: runtime}\n',
                           '  - {paths: ["src/a/**"], unless: ["src/a/b/**"], add: [deb]}\n')
        self.assertEqual(m.match("src/a/x").tags, {"deb"})
        self.assertEqual(m.match("src/a/b/x").tags, set())

    def test_unknown_path_names_the_rule_to_add(self):
        m = small_manifest('  - {paths: ["src/**"], impact: runtime}\n')
        with self.assertRaises(ci_select.UnknownPath) as cm:
            ci_select.decide(["newdir/tool/x.py", "src/a.cpp"], m, None, None, None, frozenset())
        self.assertEqual(cm.exception.paths, ["newdir/tool/x.py"])
        self.assertIn('{paths: ["newdir/tool/**"], impact: <one of', str(cm.exception))
        self.assertIn(ci_select.MANIFEST, str(cm.exception))

    def test_a_deleted_path_takes_the_base_manifest_rule(self):
        # A pull request deleting the last file a rule matched may delete
        # the rule too (test_every_rule_is_the_first_match_of_a_path asks
        # it to): the base revision's manifest still names the file.
        rules = '  - {paths: ["src/**"], impact: runtime}\n'
        base_text = ("version: 1\nunknown_path: error\nimpacts:\n  docs: {class: docs}\n"
                     "  runtime: {class: code, suites: all}\n  outside: {class: outside}\n"
                     f"rules:\n{rules}" + '  - {paths: ["tools/old.py"], impact: outside}\n')
        head = small_manifest(rules)

        class FakeGit:
            merge_base = "base"

            def __init__(self, exists):
                self.exists = exists

            def show(self, side, path):
                if path == ci_select.MANIFEST:
                    return base_text if side == "base" else None
                return "text" if side == "base" or path in self.exists else None

        libs = frozenset()
        matches = head.match_all(["tools/old.py", "src/a.cpp"], libs, ci_select.deleted_paths(FakeGit(()), libs))
        self.assertEqual(matches["tools/old.py"].rule.impact, "outside")
        # Still there: unknown, whatever the base said.
        with self.assertRaises(ci_select.UnknownPath):
            head.match_all(["tools/old.py"], libs, ci_select.deleted_paths(FakeGit({"tools/old.py"}), libs))
        # Deleted, and no rule in the base either: unknown.
        with self.assertRaises(ci_select.UnknownPath):
            head.match_all(["tools/other.py"], libs, ci_select.deleted_paths(FakeGit(()), libs))
        # No base manifest (the base predates it, #1324): unknown.
        nobase = FakeGit(())
        nobase.show = lambda side, path: None
        with self.assertRaises(ci_select.UnknownPath):
            head.match_all(["tools/old.py"], libs, ci_select.deleted_paths(nobase, libs))

    def test_shadow_report_warns_rather_than_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, str(HERE / "ci_select.py"), "--files", "no_such_dir/x.txt",
                                  "--report", str(Path(tmp) / "summary.md")],
                                 capture_output=True, text=True, encoding="utf-8")
            self.assertIn("no_such_dir/**", (Path(tmp) / "summary.md").read_text(encoding="utf-8"))
        self.assertEqual(out.returncode, 1)
        self.assertIn("::warning file=.github/ci/manifest.yml::", out.stdout)
        self.assertNotIn("::error", out.stdout)

    def test_cli_fails_on_an_unknown_path(self):
        out = subprocess.run([sys.executable, str(HERE / "ci_select.py"), "--files", "no_such_dir/x.txt"],
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(out.returncode, 1)
        self.assertIn("::error file=.github/ci/manifest.yml::", out.stdout)
        self.assertIn("no_such_dir/**", out.stdout)

    def test_multi_file_cases(self):
        # The rules that look at the other files of a change (no fixture
        # pull request has them): the HRX pin beside the dev-kit CI or an
        # XRT library, the engine build CI beside an engine, and the dev-kit
        # CI's smoke build beside dev-kit source or alone.
        engine = "flm-dev-kit/FLM_DLL/detail/llama_npu/llama_npu.cpp"
        for files in (["hrx-integration/fetch-hrx-release.sh"],
                      ["hrx-integration/fetch-hrx-release.sh", ".github/script/ci/changes.py"],
                      ["hrx-integration/fetch-hrx-release.sh", ".github/script/ci/devkit_stage.py"],
                      ["hrx-integration/fetch-hrx-release.sh", "src/lib/xrt/libxrt_coreutil.so"],
                      ["hrx-integration/fetch-hrx-release.sh", engine],
                      [".github/workflows/devkit-engines.yml", engine],
                      [".github/actions/devkit-build-lib-win/action.yml", engine],
                      [".github/workflows/devkit-engines.yml"],
                      [".github/workflows/devkit-engines.yml", ".github/script/ci/changes.py"],
                      [".github/workflows/devkit-xclbins.yml", "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py"],
                      [".github/workflows/devkit-xclbins.yml", "src/lib/xrt/libxrt_coreutil.so"],
                      [".github/script/ci/changes.py", ".github/actions/detect-changes/action.yml"],
                      ["src/lib/xrt/libaiebu.a", "docs/a.md"]):
            with self.subTest(files=files):
                legacy, ours = both(files)
                self.assertEqual({k: (legacy[k], ours[k]) for k in legacy if legacy[k] != ours[k]}, {})
        legacy, ours = both(["hrx-integration/fetch-hrx-release.sh"])
        self.assertEqual(ours["devkit_runtimes"], "hrx")
        # The code that decides what runs is no dev-kit CI; the CI the dev-kit jobs run is.
        legacy, ours = both(["hrx-integration/fetch-hrx-release.sh", ".github/script/ci/changes.py"])
        self.assertEqual(ours["devkit_runtimes"], "hrx")
        legacy, ours = both(["hrx-integration/fetch-hrx-release.sh", ".github/script/ci/devkit_stage.py"])
        self.assertNotEqual(ours["devkit_runtimes"], "hrx")
        # The dev-kit CI alone is a smoke build; the engine build CI keeps every engine.
        legacy, ours = both([".github/workflows/devkit-xclbins.yml"])
        self.assertEqual((legacy["devkit_engines"], ours["devkit_engines"]), ("smoke", "smoke"))
        legacy, ours = both([".github/workflows/devkit-engines.yml"])
        self.assertEqual((legacy["devkit_engines"], ours["devkit_engines"]), ("all", "all"))
        self.assertEqual(both([".github/script/ci/changes.py"])[1]["devkit"], "false")

    def test_hipep_smoke(self):
        # changes.gpu_path_hit and gpu_smallest_models decide for both: the smoke model, plus the
        # smallest oga-hipep model of each GPU family the change reaches on the GPU path; the same
        # on a pull request, a queue entry and a push.
        s = Shared.load()
        for files, touched in ((["src/server/rest_handler.cpp"], ""),
                               (["src/common/AutoModel/modeling_qwen3_5vl.cpp"], "qwen3.5"),
                               (["src/include/oga/oga_vision.hpp"], "minicpm-v-4.7,qwen3.5"),
                               (["src/lib/xrt/gemma4e_npu.dll", "src/server/rest_handler.cpp"], ""),
                               ([".github/actions/detect-changes/action.yml"], "")):
            for event in ("pull_request", "merge_group", "push"):
                with self.subTest(files=files, event=event):
                    legacy = changes.decide(files, None, s.catalog, s.engines, s.libs)
                    ours = ci_select.decide(files, s.manifest, None, s.catalog, s.engines, s.libs)
                    for d in (legacy, ours):
                        d.pull_request, d.merge_group, d.push = (event == "pull_request", event == "merge_group",
                                                                 event == "push")
                    legacy, ours = legacy.outputs(), ours.outputs()
                    self.assertEqual({k: (legacy[k], ours[k]) for k in legacy if legacy[k] != ours[k]}, {})
                    self.assertEqual(ours["hipep_families"], touched)

    def test_frontend_families(self):
        # changes.add_family_hit decides for both: a frontend's families (changes.family_tables)
        # are one model each on a pull request, bar the draft families, whose frontend serves an
        # MTP assistant and a DFlash draft (every model, so both kinds run); the lfm3 frontend is
        # not d1's. The gemma4e frontend also reaches gemma4-moe, whose Gemma4_Moe wraps it.
        tables = changes.family_tables(Shared.load().engines, changes.load_catalog(Shared.catalog))
        gemma4e, lfm3 = set(tables.frontend("gemma4e")), set(tables.frontend("lfm3"))
        self.assertEqual(("gemma4-moe" in gemma4e, "d1" in lfm3), (True, False))
        for files, fams in ((["src/common/AutoModel/modeling_gemma4e.cpp"], gemma4e),
                            (["src/common/AutoModel/modeling_lfm3.cpp"], lfm3)):
            with self.subTest(files=files):
                legacy, ours = both(files)
                self.assertEqual({k: (legacy[k], ours[k]) for k in legacy if legacy[k] != ours[k]}, {})
                full = fams & changes.TWO_DRAFTER_FAMILIES
                self.assertEqual((ours["families"], ours["one_model_families"]),
                                 (",".join(sorted(full)), ",".join(sorted(fams - full))))

    def test_code_and_kernel_families(self):
        # changes.add_family_hit decides for both, with the head catalog's kernel folders
        # (changes.kernel_index: the checkout's kernel_assignment.json here): on a pull request and
        # a merge queue entry, an engine's library or headers and a subsystem's code reach their
        # families through one model each (one_model_families), a kernel file the models that load
        # it, of which each changed output runs on the smallest (kernel_models), a draft family of
        # two kinds of drafter in full; every other event names them all in families.
        s = Shared.load()
        cat = changes.load_catalog(s.catalog)
        folders = changes.xclbin_folder_models(cat)
        draft = changes.TWO_DRAFTER_FAMILIES
        lm_head = [f"src/xclbins/{f}/lm_head.xclbin" for f in ("Qwen3.5-2B-NPU2", "MiniCPM-V-4.7-35B-A3B-NPU2",
                                                                "Qwen3.6-35B-A3B-NPU2")]
        cases = ((["src/lib/xrt/libqwen3_5vl_npu.so"], s.engines.families("qwen3_5vl_npu"), (), ""),
                 (["src/include/models/gemma4e/flm/aie2p/gemma4e_npu.hpp"], s.engines.families("gemma4e_npu"), (),
                  ""),
                 (["src/common/decision/decision_engine.cpp"], {"d1", "d3"}, (), ""),
                 # The smallest package that loads it: Ornith-1.5-9B runs on the Qwen3.5-9B kernels.
                 (["src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin"], set(), ("Qwen3.5-9B-NPU2",), "ornith1.5:9b"),
                 # Two outputs, each on the smallest model that loads it (not the draft package over the
                 # 4B, which downloads the 4B too).
                 (["src/xclbins/Qwen3.5-4B-NPU2/attn.xclbin", "src/xclbins/D3-Edge-NPU2/attn.xclbin"], set(),
                  ("Qwen3.5-4B-NPU2", "D3-Edge-NPU2"), "d3:edge,qwen3.5:4b"),
                 # One output three families ship: its smallest model alone.
                 (lm_head, set(), ("Qwen3.5-2B-NPU2", "MiniCPM-V-4.7-35B-A3B-NPU2", "Qwen3.6-35B-A3B-NPU2"),
                  "qwen3.5:2b"),
                 (["src/xclbins/Gemma4-E4B-MTP-NPU2/mtp.xclbin"], set(), ("Gemma4-E4B-MTP-NPU2",), ""))
        for files, code, kernel_folders, kernels in cases:
            loaded = {m: f for folder in kernel_folders for m, f in folders[folder].items()}
            reached = code | set(loaded.values())
            self.assertTrue(reached)
            for event in ("pull_request", "merge_group", "push", "schedule"):
                with self.subTest(files=files, event=event):
                    legacy = changes.decide(files, None, s.catalog, s.engines, s.libs,
                                            pull_request=event == "pull_request")
                    ours = ci_select.decide(files, s.manifest, None, s.catalog, s.engines, s.libs,
                                            pull_request=event == "pull_request")
                    for d in (legacy, ours):
                        d.pull_request, d.merge_group, d.push = (event == "pull_request", event == "merge_group",
                                                                 event == "push")
                    a, b = legacy.outputs(), ours.outputs()
                    self.assertEqual({k: (a[k], b[k]) for k in a if a[k] != b[k]}, {})
                    if event in ("pull_request", "merge_group"):
                        self.assertEqual((b["families"], b["one_model_families"], b["kernel_models"]),
                                         (",".join(sorted(reached & draft)), ",".join(sorted(code - draft)),
                                          kernels))
                    else:
                        self.assertEqual((b["families"], b["one_model_families"], b["kernel_models"]),
                                         (",".join(sorted(reached)), "", ""))

    def test_the_build_and_test_line_rules(self):
        # changes.py's job-level rules for build-and-test.yml, which no path
        # rule can say (the dev-kit jobs, Test Windows HIPEP's path, the
        # models-from-source path): ci_select.py applies the same ones.
        s = Shared.load()
        text = (REPO / changes.BUILD_AND_TEST).read_text(encoding="utf-8").replace("\r\n", "\n")

        class FakeGit:
            merge_base = "base"

            def __init__(self, head):
                self.head = head

            def show(self, side, path):
                if path != changes.BUILD_AND_TEST:
                    return None
                return text if side == "base" else self.head

        for job in ("test-win-xrt", "test-win-source", "build-lin-extension-xrt", "devkit-engines-check",
                    "test-win-hipep", "changes", "summary"):
            head = text.replace(f"\n  {job}:\n", f"\n  {job}:\n    continue-on-error: true\n", 1)
            git = FakeGit(head)
            with self.subTest(job=job):
                legacy = changes.decide([changes.BUILD_AND_TEST], git, s.catalog, s.engines, s.libs)
                ours = ci_select.decide([changes.BUILD_AND_TEST], s.manifest, git, s.catalog, s.engines, s.libs)
                legacy.pull_request = ours.pull_request = True
                a, b = legacy.outputs(), ours.outputs()
                self.assertEqual({k: (a[k], b[k]) for k in a if a[k] != b[k]}, {})
                self.assertEqual(a["source"], str(job in ("test-win-source", "build-lin-extension-xrt")).lower())
                self.assertEqual(a["devkit"], str(job == "devkit-engines-check").lower())

    def test_a_models_wiring_and_unchanged_files_agree(self):
        # changes.model_wiring and changes.drop_unchanged decide for both, from
        # git: on a pull request a new model's registrations and link line
        # reach its family alone, and comment-only Python and dev-kit build
        # timings are no change; anything else in those files, and every
        # other event, keep the path's rule (test_changes.ModelWiring). The
        # unconfined files' kinds agree too (differing): beside code no family
        # owns a new model's wiring, or a registry edit that does not read as
        # wiring beside one that does, runs the stand-in panel; the HTTP
        # plumbing keeps its panel, a speech family's wiring the server one,
        # and so does a registry edit that does not read as wiring beside the
        # speech family the catalog entry touches (changes.add_unread_wiring).
        import test_changes as tc
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        repo, s = tc.WiringRepo(root), Shared.load()
        clash = ".github/script/ci/devkit_symbol_clash.py"
        seconds, kernels = changes.ENGINE_SECONDS, changes.XCLBIN_SECONDS
        edits = {
            "a new model": [(changes.BUILTIN_BACKENDS, '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n',
                             '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n    RegisterFlm<newm_npu>(registry, "newm");\n'),
                            (changes.BUILTIN_FRONTENDS, '    Register<Alpha>(registry, "alpha");\n',
                             '    Register<Alpha>(registry, "alpha");\n    Register<NewM>(registry, "newm");\n'),
                            (changes.PRODUCT_CMAKE, "    gpufam_npu\n)\n", "    gpufam_npu\n    newm_npu\n)\n"),
                            (seconds, '"newm_npu": 12', '"newm_npu": 13'),
                            (kernels, '"xclbins-Alpha_decoding": 30', '"xclbins-Alpha_decoding": 31'),
                            (clash, "# The symbols every", "# The symbols that every")],
            "more than that": [(changes.PRODUCT_CMAKE, "VERSION 3.22", "VERSION 3.24"),
                               (seconds, "Measured build", "Measured median build"),
                               (kernels, "Measured seconds", "Measured median seconds"),
                               (clash, '"flm::npu::ert_failure_detail",', '"flm::npu::ert_failure_detail", "x",')],
            # Comments alone and a line moved into the #ifndef block keep the
            # path's rule; a speech engine's lines run the whole ASR set and
            # the server panel too (its engines.json row and catalog entry are
            # in the head, setup, but not among the files).
            "comments alone": [(changes.BUILTIN_BACKENDS, "    RegisterFlm<alpha_npu>",
                                "    // alpha first\n    RegisterFlm<alpha_npu>")],
            "a moved line": [(changes.BUILTIN_BACKENDS, '    RegisterFlm<alpha_npu>(registry, "alpha");\n'
                              '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n#ifndef FLM_NO_AUDIO\n',
                              '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n#ifndef FLM_NO_AUDIO\n'
                              '    RegisterFlm<alpha_npu>(registry, "alpha");\n')],
            "a speech engine": [(changes.BUILTIN_BACKENDS, '    RegisterFlm<speech_npu>(registry, "speech");\n',
                                 '    RegisterFlm<speech_npu>(registry, "speech");\n'
                                 '    RegisterFlm<qwen3_asr_npu>(registry, "r2t2");\n'),
                                (changes.PRODUCT_CMAKE, "    speech_npu\n)", "    speech_npu\n    qwen3_asr_npu\n)")],
            # Its registration in an #ifndef block of its own does not read
            # as wiring: code no family owns beside r2t2, whose catalog entry
            # is among the files this time, and speech code too.
            "a speech engine that fails closed": [
                (changes.BUILTIN_BACKENDS, '    RegisterFlm<speech_npu>(registry, "speech");\n#endif\n',
                 '    RegisterFlm<speech_npu>(registry, "speech");\n#endif\n'
                 '#ifndef FLM_NO_AUDIO\n    RegisterFlm<qwen3_asr_npu>(registry, "r2t2");\n#endif\n')]}
        # Beside code no family owns, the files added (changes.py's stand-in
        # panel, model_panel).
        newm = edits["a new model"][:2]
        edits.update({"a new model beside minja.hpp": newm, "a new model beside the HTTP plumbing": newm,
                      "a registry edit beside a new model's": [
                          newm[0], (changes.BUILTIN_FRONTENDS, "return own(device);", "return own(device, 1);")],
                      "a speech engine beside minja.hpp": edits["a speech engine"][:1]})
        minja, guard = "src/include/minja/minja.hpp", "src/server/http_guard.hpp"
        added = {"a new model beside minja.hpp": [minja], "a new model beside the HTTP plumbing": [guard],
                 "a speech engine beside minja.hpp": [minja]}
        panels = {"a new model": "", "a new model beside minja.hpp": "model",
                  "a new model beside the HTTP plumbing": "http", "a registry edit beside a new model's": "model"}
        speech = {"a speech engine", "a speech engine beside minja.hpp", "a speech engine that fails closed"}
        # Code no family owns besides speech code: the files added, or a registry that does not read as wiring.
        shared = set(added) | {"a speech engine that fails closed"}
        also = {"a speech engine that fails closed": [changes.MODEL_LIST]}
        setup = {name: [
            (changes.DEVKIT_ENGINES, '"engines": {',
             '"engines": {\n  "qwen3_asr_npu": {"families": ["r2t2"], "models": [], "uses": []},'),
            (changes.MODEL_LIST, '"models": {',
             '"models": {\n  "r2t2": {"a": {"name": "R2T2-NPU2", "details": {"family": "r2t2"}}},')]
            for name in speech}
        for name, changed in edits.items():
            repo.reset()
            for path, old, new in changed + setup.get(name, []):
                repo.edit(path, old, new)
            for path in added.get(name, []):
                repo.write(path, "// code no family owns\n")
            files = [path for path, _, _ in changed] + added.get(name, []) + also.get(name, [])
            git, catalog_text, engines = repo.inputs()
            outputs = {}
            for event in ("pull_request", "merge_group", "push"):
                with self.subTest(change=name, event=event):
                    # A merge queue entry reads the change as its pull request
                    # does (changes.py main, changes.Decision.pr_selection).
                    pull_request = event in ("pull_request", "merge_group")
                    legacy = changes.decide(files, git, catalog_text, engines, frozenset(), root, pull_request)
                    ours = ci_select.decide(files, s.manifest, git, catalog_text, engines, frozenset(), root,
                                            pull_request)
                    for d in (legacy, ours):
                        d.pull_request, d.merge_group, d.push = (event == "pull_request", event == "merge_group",
                                                                 event == "push")
                    self.assertEqual(differing(legacy, ours), [])
                    kinds, ours = ours.unconfined_kinds, ours.outputs()
                    outputs[event] = ours
                    narrowed = pull_request and name == "a new model"
                    if name in ("a new model", "more than that"):
                        self.assertEqual((ours["families_only"], ours["devkit"]),
                                         ("true", "false") if narrowed else ("false", "true"))
                    self.assertEqual(ours["families_only"], str(narrowed).lower())
                    if pull_request:
                        self.assertEqual(ours["panel"], panels.get(name, "server"))
                    if pull_request and name in speech:
                        # r2t2: its engine's wiring, one model; its catalog entry, among the files when
                        # the wiring fails closed, every model.
                        full = name in also
                        self.assertEqual((ours["families"], ours["one_model_families"], ours["asr_full"], kinds),
                                         ("r2t2" if full else "", "" if full else "r2t2", "true",
                                          {"speech"} | ({"shared"} if name in shared else set())))
                    elif name in speech:
                        # Every other event: the path's rules alone, no ASR set for the registry.
                        self.assertEqual((ours["asr_full"], kinds - {"shared"}), ("false", set()))
                    if pull_request and name == "a speech engine":
                        self.assertEqual(ours["suites"], "asr")
            # The entry selects what the pull request does: every output but
            # build (only a pull request may test main's packages).
            pr, mq = outputs["pull_request"], outputs["merge_group"]
            with self.subTest(change=name, event="merge_group as pull_request"):
                self.assertEqual([k for k in pr if pr[k] != mq[k]], ["build"] if pr["build"] == "false" else [])

    def test_a_merge_queue_entry_selects_as_its_pull_request(self):
        # changes.Decision.pr_selection decides for both, through the
        # inputs --event gives (gather, select_outputs, legacy_outputs):
        # merge_group gives every output pull_request does but build, and a
        # push the whole tier. A harness change, documentation alone, a
        # frontend-only fix, every dev-kit engine rebuilt, a model change
        # beside code no family owns and beside the HTTP plumbing; a model's
        # wiring, which takes git, is test_a_models_wiring_and_unchanged_files_agree's.
        s = Shared.load()
        for files, panel in (([".github/script/npu_test/harness.py"], "server"), (["docs/index.md"], ""),
                             (["src/common/AutoModel/modeling_lfm3.cpp"], ""),
                             (["flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp"], "server"),
                             (["src/lib/xrt/lfm3_npu.dll", "src/include/minja/minja.hpp"], "model"),
                             (["src/lib/xrt/lfm3_npu.dll", "src/server/http_guard.hpp"], "http")):
            outs = {}
            for event in ("pull_request", "merge_group", "push"):
                args = SimpleNamespace(base="", head="HEAD", files=files, repo=REPO, swap_verified="",
                                       event=event)
                inp = ci_select.gather(args)
                ours, _, _ = ci_select.select_outputs(inp, s.manifest)
                legacy = ci_select.legacy_outputs(inp)
                with self.subTest(files=files, event=event):
                    self.assertEqual({k: (legacy[k], ours[k]) for k in legacy if legacy[k] != ours[k]}, {})
                outs[event] = ours
            pr, mq, push = outs["pull_request"], outs["merge_group"], outs["push"]
            with self.subTest(files=files):
                self.assertEqual([k for k in pr if pr[k] != mq[k]], ["build"] if pr["build"] == "false" else [])
                self.assertEqual((mq["panel"], push["panel"], push["families_only"], push["one_model_families"]),
                                 (panel, "", "false", ""))

    def test_the_stand_in_panel(self):
        # changes.Decision.model_panel decides for both, from the kind each
        # unconfined file is (changes.UNCONFINE_KINDS): beside a touched
        # family, code no family owns alone gives the stand-in (model); a
        # test, the NPU test harness (changes.py NPU_TEST_HARNESS: the
        # npu_test package, impact harness, the suites' package files
        # included; the npu-test and install-package actions, impact
        # workflow) or speech code (asr-full, though its rules list the asr
        # suite) keeps the server panel. The rest of the workflow CI is
        # shared code.
        family = "src/lib/xrt/lfm3_npu.dll"
        for other, panel, kind in (("src/include/minja/minja.hpp", "model", "shared"),
                                   ("src/common/AutoModel/automodel.cpp", "model", "shared"),
                                   (".github/workflows/build-and-test.yml", "model", "shared"),
                                   (".github/actions/detect-changes/action.yml", "model", "shared"),
                                   (".github/actions/npu-test/action.yml", "server", "tests"),
                                   (".github/actions/install-package/action.yml", "server", "tests"),
                                   ("src/test/openai_api_test/test_usage.py", "server", "tests"),
                                   (".github/script/npu_test/suites/chat.py", "server", "tests"),
                                   (".github/script/npu_test/suites/__init__.py", "server", "tests"),
                                   (".github/script/npu_test/suites/asr.py", "server", "tests"),
                                   (".github/script/npu_test/harness.py", "server", "tests"),
                                   (".github/script/npu_test/plan.py", "server", "tests"),
                                   (".github/script/npu_test/assets/asr_eval/manifest.json", "server", "speech"),
                                   ("src/common/audio/x.cpp", "server", "speech"),
                                   ("src/server/multipart.cpp", "server", "speech"),
                                   ("src/detail/gemma4e_npu/gemma4e_audio.cpp", "server", "speech")):
            with self.subTest(other=other):
                legacy, ours = decisions([family, other])
                self.assertEqual(differing(legacy, ours), [])
                self.assertEqual((ours.outputs()["panel"], ours.unconfined_kinds), (panel, {kind}))
        # The HTTP plumbing (changes.HTTP_PANEL's four headers), code no
        # family owns, keeps its panel beside a touched family: http alone,
        # server beside other such code, so the suites keep their fixed
        # models, serving's among them, which runs none with the stand-in.
        # The rest of the server code the serving suite tests (the NPU queue,
        # accelerator_queue.hpp) is shared code like any other: the stand-in.
        guard, minja = "src/server/http_guard.hpp", "src/include/minja/minja.hpp"
        for others, panel in (((guard,), "http"), ((guard, "src/server/error_model.hpp"), "http"),
                              ((guard, minja), "server"), (("src/server/accelerator_queue.hpp",), "model")):
            with self.subTest(others=others):
                legacy, ours = decisions([family, *others])
                self.assertEqual(differing(legacy, ours), [])
                self.assertEqual((ours.outputs()["panel"], ours.unconfined_kinds), (panel, {"shared"}))

    def test_after_swap_uses_the_manifest(self):
        # A push after a swap commit: the files since it are decided by the
        # selector's own decide (decide_fn), and both agree.
        s = Shared.load()
        engine = ["flm-dev-kit/FLM_DLL/detail/llama_npu/llama_npu.cpp"]
        calls = []
        real = ci_select.decide

        def counting(files, *a, **kw):
            calls.append(list(files or []))
            return real(files, *a, **kw)

        for since in (["docs/a.md"], ["hrx-integration/fetch-hrx-release.sh"], engine):
            with self.subTest(since=since):
                git = SimpleNamespace(last_swap=lambda: "a" * 40, files_since=lambda c, f=since: f)
                inp = ci_select.Inputs(engine, git, s.catalog, s.engines, s.libs, REPO, False)
                legacy = ci_select.finish(changes.decide(engine, None, s.catalog, s.engines, s.libs), inp,
                                          changes.decide)
                calls.clear()
                try:
                    ci_select.decide = counting
                    ours = ci_select.finish(real(engine, s.manifest, None, s.catalog, s.engines, s.libs), inp,
                                            lambda f, g, c, e, l, r: ci_select.decide(f, s.manifest, g, c, e, l, r))
                finally:
                    ci_select.decide = real
                self.assertEqual(calls, [since])
                self.assertEqual({k: (legacy[k], ours[k]) for k in legacy if legacy[k] != ours[k]}, {})

    def test_a_carried_swap_agrees(self):
        # devkit_swap.py verify --carry: both skip everything for a head that
        # carries a swap's verdict, and name the swap commit, summary included.
        s = Shared.load()
        files = ["src/server/server.cpp", "flm-dev-kit/FLM_DLL/detail/llama_npu/llama_npu.cpp", "docs/a.md"]
        swap = "c0ffee1234" + "0" * 30
        inp = ci_select.Inputs(files, None, s.catalog, s.engines, s.libs, REPO, True, pull_request=True,
                               swap_carried=swap)
        legacy = ci_select.finish(changes.decide(files, None, s.catalog, s.engines, s.libs), inp, changes.decide)
        ours = ci_select.finish(ci_select.decide(files, s.manifest, None, s.catalog, s.engines, s.libs), inp,
                                lambda f, g, c, e, l, r: ci_select.decide(f, s.manifest, g, c, e, l, r))
        self.assertEqual({k: (legacy[k], ours[k]) for k in legacy if legacy[k] != ours[k]}, {})
        self.assertEqual((ours["swap_verified"], ours["swap_carried"], ours["run_tests"]), ("true", swap, "false"))
        self.assertIn("carried from swap c0ffee1234", ours["summary"])
        args = SimpleNamespace(base="", head="HEAD", files=files, repo=REPO, swap_verified="true",
                               swap_carried=swap, event="pull_request")
        self.assertEqual(ci_select.gather(args).swap_carried, swap)
        # The changes job's shadow step.
        res = subprocess.run([sys.executable, str(HERE / "ci_select.py"), "--files", *files, "--swap-verified", "true",
                              "--swap-carried", swap, "--event", "pull_request", "--compare"],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn(f"swap_carried={swap}", res.stdout.splitlines())
        self.assertIn("compare: 0 output(s) differ from changes.py", res.stdout)

    def test_the_selector_alone_runs_the_unit_tests_only(self):
        for f in (".github/ci/manifest.yml", ".github/script/ci/ci_select.py",
                  ".github/script/ci/platform_hunks.py", ".github/script/ci/test_switches.py"):
            with self.subTest(f=f):
                legacy, ours = both([f])
                self.assertEqual((legacy["run_tests"], ours["run_tests"]), ("false", "false"))
                self.assertEqual(legacy["devkit"], "false")

    def test_bad_manifests(self):
        for text in ("version: 2\nunknown_path: error\n", "version: 1\nunknown_path: warn\n",
                     "version: 1\nunknown_path: error\nimpacts:\n  x: {class: nope}\n",
                     "version: 1\nunknown_path: error\nimpacts:\n  x: {class: docs}\nrules:\n"
                     "  - {paths: [\"a\"], impact: y}\n",
                     "version: 1\nunknown_path: error\nimpacts:\n  x: {class: docs}\nrules:\n"
                     "  - {paths: \"a\", impact: x}\n"):
            with self.subTest(text=text), self.assertRaises(ci_select.ManifestError):
                ci_select.Manifest(ci_select.parse_yaml(text))


class Yaml(unittest.TestCase):

    def test_subset(self):
        text = ("# c\na:\n  b: {x: [1, \"two\", 'three'], y: null}  # c\n  c:\n    - {p: [\"q\", \"r\"],\n"
                "       s: true}\n    - plain words\nd: \"a: b # not a comment\"\ne: qwen3:0.6b\n")
        self.assertEqual(ci_select.parse_yaml(text), {
            "a": {"b": {"x": [1, "two", "three"], "y": None},
                  "c": [{"p": ["q", "r"], "s": True}, "plain words"]},
            "d": "a: b # not a comment", "e": "qwen3:0.6b"})

    def test_errors(self):
        for text in ("a: [1, 2\n", "a:\n\t- x\n", "a: *alias\n", "a: {x: 1, x: 2}\n", "- k: v\n", "a: 1\na: 2\n",
                     "a: >-\n  folded\n"):
            with self.subTest(text=text), self.assertRaises(ci_select.ManifestError):
                ci_select.parse_yaml(text)

    def test_globs(self):
        rx = ci_select.compile_globs(["src/**/*.cpp", "a/{b,c}/*", "**/x.md", "d/**", "e/{,lib}f.so"])
        for path in ("src/a.cpp", "src/x/y/a.cpp", "a/b/z", "a/c/z", "x.md", "q/x.md", "d/1/2", "e/f.so",
                     "e/libf.so"):
            self.assertTrue(rx.match(path), path)
        for path in ("src/a.hpp", "a/d/z", "a/b/z/w", "qx.md", "d", "e/xf.so"):
            self.assertFalse(rx.match(path), path)
        with self.assertRaises(ci_select.ManifestError):
            ci_select.compile_globs(["src/{engine}/**"])


class Report(unittest.TestCase):

    def test_markdown(self):
        s = Shared.load()
        inp = SimpleNamespace(files=["src/server/server.cpp", "docs/a.md"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.md"
            ci_select.report(path, inp, s.manifest, {"suites": "all", "windows": "false"},
                             {"suites": "chat", "summary": "x"}, [], None)
            text = path.read_text(encoding="utf-8")
        self.assertIn("| suites | `chat` | `all` |", text)
        self.assertIn("| `src/server/server.cpp` | `src/server/**` (rules[", text)
        self.assertIn("| `docs/a.md` |", text)


# ---------------------------------------------------------------------------
# The Windows hunk detector.

def hits(path: str, old: str, new: str, **kw) -> list:
    """The hits of the change old -> new (the diff of the two texts)."""
    old_lines, new_lines = old.splitlines(), new.splitlines()
    import difflib
    hunks = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        hunks.append([("-", i + 1, old_lines[i]) for i in range(i1, i2)]
                     + [("+", j + 1, new_lines[j]) for j in range(j1, j2)])
    return ph.analyze(path, hunks, old_lines, new_lines, **kw)


def region_of(text: str, line_text: str, path: str = "a.cpp") -> frozenset:
    lines = text.splitlines()
    rmap = ph.regions(path, lines, frozenset({"_IS_WINDOWS_"}))
    return rmap.sets[lines.index(line_text) + 1]


W, L = ph.WINDOWS, ph.LINUX


class Regions(unittest.TestCase):

    def test_nested_runtime_split(self):  # E1
        text = "#ifdef _WIN32\n#if FLM_USE_HRX\nhrx();\n#else\nxrt();\n#endif\n#endif\n"
        self.assertEqual(region_of(text, "hrx();"), {"win-hrx"})
        self.assertEqual(region_of(text, "xrt();"), {"win-xrt"})

    def test_else_of_a_non_windows_block(self):  # E2
        text = "#ifndef _WIN32\nposix();\n#else\nwin();\n#endif\n"
        self.assertEqual(region_of(text, "win();"), W)
        self.assertEqual(region_of(text, "posix();"), L)
        text = "#if !defined(_WIN32) && !defined(__WINDOWS__)\nposix();\n#else\nwin();\n#endif\n"
        self.assertEqual(region_of(text, "win();"), W)

    def test_unknown_macros(self):  # E3
        text = "#if defined(_WIN32) && defined(SOMETHING)\nw();\n#endif\n#if defined(_WIN64) || defined(_LP64)\ns();\n#endif\n"
        self.assertEqual(region_of(text, "w();"), W)
        self.assertEqual(region_of(text, "s();"), ph.ALL)

    def test_no_macos_build(self):  # E4
        self.assertEqual(region_of("#if defined(_WIN32) || defined(__APPLE__)\nw();\n#endif\n", "w();"), W)

    def test_elif_windows(self):  # E5
        text = "#if FOO\nf();\n#elif defined(_WIN32)\nw();\n#else\no();\n#endif\n"
        self.assertEqual(region_of(text, "w();"), W)
        # FOO is unknown, but on Windows the #elif is true: #else is Linux-only.
        self.assertEqual(region_of(text, "o();"), L)

    def test_dead_code(self):  # E6
        self.assertEqual(region_of("#if 0\nx();\n#endif\n", "x();"), frozenset())
        self.assertEqual(region_of("#ifdef _IS_WINDOWS_\nx();\n#endif\n", "x();"), ph.ALL)  # unknown, not Windows
        old, new = "#if 0\nx();\n#endif\n", "#if 0\ny();\n#endif\n"
        self.assertEqual(hits("a.cpp", old, new), [])

    def test_msc_ver_comparison_and_has_include(self):
        self.assertEqual(region_of("#if _MSC_VER >= 1900\nw();\n#endif\n", "w();"), W)
        self.assertEqual(region_of("#if __has_include(<windows.h>)\nw();\n#endif\n", "w();"), W)
        self.assertEqual(region_of("#if __has_include(<unistd.h>)\nu();\n#endif\n", "u();"), ph.ALL)

    def test_continuations_and_block_comments(self):  # E11
        text = "#if defined(_WIN32) && \\\n    defined(FLM_USE_HRX)\nw();\n#endif\n/* #ifdef _WIN32\n*/\nx();\n"
        self.assertEqual(region_of(text, "w();"), {"win-hrx"})
        self.assertEqual(region_of(text, "x();"), ph.ALL)

    def test_derived_macro(self):  # E10
        text = "#ifdef _WIN32\n#define HAVE_WIN_PIPES 1\n#endif\n#ifdef HAVE_WIN_PIPES\nw();\n#endif\n"
        self.assertEqual(ph.derived_macros(text.splitlines()), {"HAVE_WIN_PIPES"})
        self.assertEqual(region_of(text, "w();"), W)
        both_sides = "#ifdef _WIN32\n#define API 1\n#else\n#define API 2\n#endif\n#if API\nx();\n#endif\n"
        self.assertEqual(ph.derived_macros(both_sides.splitlines()), frozenset())
        self.assertEqual(region_of(both_sides, "x();"), ph.ALL)

    def test_cmake(self):
        text = ("if(WIN32)\n  w()\nelse()\n  l()\nendif()\n"
                "if(FLM_ENABLE_OGA_HIPEP AND WIN32)\n  hip()\nendif()\n"
                "if(CMAKE_SYSTEM_NAME STREQUAL \"Windows\"\n   AND NOT FLM_USE_HRX)\n  wx()\nendif()\n"
                "if(EXISTS foo)\n  e()\nendif()\n")
        self.assertEqual(region_of(text, "  w()", "CMakeLists.txt"), W)
        self.assertEqual(region_of(text, "  l()", "CMakeLists.txt"), L)
        self.assertEqual(region_of(text, "  hip()", "CMakeLists.txt"), {"win-xrt"})
        self.assertEqual(region_of(text, "  wx()", "CMakeLists.txt"), {"win-xrt"})
        self.assertEqual(region_of(text, "  e()", "CMakeLists.txt"), ph.ALL)

    def test_make(self):
        text = "ifeq ($(OS),Windows_NT)\nW := 1\nelse\nL := 1\nendif\n"
        self.assertEqual(region_of(text, "W := 1", "Makefile"), W)
        self.assertEqual(region_of(text, "L := 1", "Makefile"), L)

    def test_presets(self):  # E12
        text = json.dumps({"configurePresets": [{"name": "windows-default", "cacheVariables": {"A": "1"}},
                                                {"name": "linux-default", "cacheVariables": {"B": "1"}}]},
                          indent=2)
        self.assertEqual(region_of(text, '        "A": "1"', "src/CMakePresets.json"), W)
        self.assertEqual(region_of(text, '        "B": "1"', "src/CMakePresets.json"), ph.ALL)


class Hunks(unittest.TestCase):

    def test_windows_line_hits(self):
        old = "a();\n#ifdef _WIN32\nw1();\n#endif\n"
        new = "a();\n#ifdef _WIN32\nw2();\n#endif\n"
        got = hits("src/server/x.cpp", old, new)
        self.assertEqual({(h.rule, h.kind) for h in got}, {("H", "npu")})
        self.assertEqual(got[0].variants, W)

    def test_shared_line_does_not(self):
        self.assertEqual(hits("src/x.cpp", "a();\n#ifdef _WIN32\nw();\n#endif\n",
                              "b();\n#ifdef _WIN32\nw();\n#endif\n"), [])

    def test_deleted_windows_code_judged_on_the_base(self):  # E7
        got = hits("src/x.cpp", "#ifdef _WIN32\nw();\nv();\n#endif\n", "#ifdef _WIN32\nw();\n#endif\n")
        self.assertEqual([(h.rule, h.where) for h in got], [("H", "old:3")])

    def test_pragma_only_hunk_is_a_build(self):  # interpretation (d)
        old = "#ifdef _MSC_VER\n#pragma warning(disable: 4996)\n#endif\nx();\n"
        new = "#ifdef _MSC_VER\n#pragma warning(disable: 4244)\n#pragma comment(lib, \"ws2_32.lib\")\n#endif\nx();\n"
        self.assertEqual({h.kind for h in hits("src/x.cpp", old, new)}, {"build"})

    def test_msc_ver_runtime_branch_is_npu(self):  # E15
        old = "#ifdef _MSC_VER\nok = IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE);\n#else\n" \
              "ok = __builtin_cpu_supports(\"avx2\");\n#endif\n"
        new = old.replace("PF_AVX2_INSTRUCTIONS_AVAILABLE", "PF_AVX512F_INSTRUCTIONS_AVAILABLE")
        self.assertEqual({h.kind for h in hits("src/common/AutoModel/x.cpp", old, new)}, {"npu"})

    def test_hipep_region(self):
        old = "if(FLM_ENABLE_OGA_HIPEP AND WIN32)\n  set(A 1)\nendif()\n"
        got = hits("src/CMakeLists.txt", old, old.replace("A 1", "A 2"))
        self.assertEqual({(h.variants, h.hipep, h.where) for h in got},
                         {(frozenset({"win-xrt"}), True, "old:2"), (frozenset({"win-xrt"}), True, "new:2")})

    def test_new_linux_only_block_does_not_hit(self):  # E9
        old = "a();\n"
        new = "a();\n#ifndef _WIN32\nposix();\n#endif\n"
        self.assertEqual(hits("src/x.cpp", old, new), [])

    def test_guard_edit_moving_code_hits(self):  # G
        old = "a();\nb();\n"
        new = "#ifndef _WIN32\na();\nb();\n#endif\n"
        got = hits("src/x.cpp", old, new)
        self.assertEqual([(h.rule, h.variants) for h in got], [("G", W)])
        # A guard edit that moves nothing (a comment, an equivalent spelling).
        old = "#ifdef _WIN32\nw();\n#endif\n"
        self.assertEqual(hits("src/x.cpp", old, old.replace("#ifdef _WIN32", "#if defined(_WIN32)")), [])

    def test_moved_endif_or_else_hits(self):  # G, without a platform name on the edited line
        old = "#ifndef _WIN32\nposix_a();\n#endif\nshared_b();\n"
        new = "#ifndef _WIN32\nposix_a();\nshared_b();\n#endif\n"
        self.assertEqual([(h.rule, h.variants) for h in hits("src/x.cpp", old, new)], [("G", W)])
        # git may show the edit as the #endif moved (the region check) or as
        # the line moved (removed and added lines paired).
        old_l, new_l = old.splitlines(), new.splitlines()
        endif_moved = [[("-", 3, "#endif")], [("+", 4, "#endif")]]
        self.assertEqual([h.rule for h in ph.analyze("src/x.cpp", endif_moved, old_l, new_l)], ["G"])
        line_moved = [[("+", 3, "shared_b();")], [("-", 4, "shared_b();")]]
        self.assertEqual([h.rule for h in ph.analyze("src/x.cpp", line_moved, old_l, new_l)], ["G"])
        old = "#ifdef _WIN32\nwin_a();\n#else\nmoved_b();\nposix_c();\n#endif\n"
        new = "#ifdef _WIN32\nwin_a();\nmoved_b();\n#else\nposix_c();\n#endif\n"
        self.assertTrue(hits("src/x.cpp", old, new))
        old_l, new_l = old.splitlines(), new.splitlines()
        else_moved = [[("-", 3, "#else")], [("+", 4, "#else")]]
        self.assertEqual([h.rule for h in ph.analyze("src/x.cpp", else_moved, old_l, new_l)], ["G"])
        old = "if(NOT WIN32)\n  posix_w()\nendif()\n  shared_b()\n"
        new = "if(NOT WIN32)\n  posix_w()\n  shared_b()\nendif()\n"
        self.assertTrue(hits("CMakeLists.txt", old, new))
        endif_moved = [[("-", 3, "endif()")], [("+", 4, "endif()")]]
        self.assertEqual([h.rule for h in ph.analyze("CMakeLists.txt", endif_moved, old.splitlines(),
                                                     new.splitlines())], ["G"])
        old = "ifneq ($(OS),Windows_NT)\nPOSIX_W := 1\nendif\nSHARED_B := 1\n"
        new = "ifneq ($(OS),Windows_NT)\nPOSIX_W := 1\nSHARED_B := 1\nendif\n"
        endif_moved = [[("-", 3, "endif")], [("+", 4, "endif")]]
        self.assertEqual([h.rule for h in ph.analyze("Makefile", endif_moved, old.splitlines(),
                                                     new.splitlines())], ["G"])
        # An #endif that moves nothing Windows compiles.
        old = "#ifdef FOO\nfoo_a();\n#endif\nshared_b();\n"
        self.assertEqual(hits("src/x.cpp", old, "#ifdef FOO\nfoo_a();\nshared_b();\n#endif\n"), [])

    def test_oga_hipep_is_not_windows_only(self):
        # The Linux XRT .deb builds with FLM_ENABLE_OGA_HIPEP=ON (debian/rules).
        text = "#if defined(FLM_ENABLE_OGA_HIPEP)\nhip();\n#else\nnpu();\n#endif\n"
        self.assertEqual(region_of(text, "hip();"), {"win-xrt", "lin-xrt"})
        self.assertEqual(hits("src/src/main.cpp", text, text.replace("hip();", "hip2();")), [])
        # Under _WIN32 it is Windows-only; HIPEP comes from evaluation, not
        # from the directive's text (a comment, or the #if !defined branch).
        old = ("#ifdef _WIN32\n#if !defined(FLM_ENABLE_OGA_HIPEP)\nplain();\n#else // FLM_ENABLE_OGA_HIPEP\n"
               "hip();\n#endif\n#endif\n")
        got = {h.where: h.hipep for h in hits("src/x.cpp", old, old.replace("plain();", "plain2();"))}
        self.assertEqual(got, {"old:3": False, "new:3": False})
        got = {h.where: (h.variants, h.hipep) for h in hits("src/x.cpp", old, old.replace("hip();", "hip2();"))}
        self.assertEqual(got, {"old:5": ({"win-xrt"}, True), "new:5": ({"win-xrt"}, True)})
        rmap = ph.regions("x.cpp", "#ifdef _WIN32\n// FLM_ENABLE_OGA_HIPEP\nw();\n#endif\n".splitlines())
        self.assertFalse(rmap.hipep[3])

    def test_1241_localtime_s(self):
        # The case for D1's hunk rule: #1241 put localtime_s beside
        # localtime_r in shared server and runner code (server.cpp:76,
        # rest_handler.cpp, runner.cpp:514). The _WIN32 branch hits.
        old = ("std::string get_current_time_string() {\n    auto now = std::chrono::system_clock::now();\n"
               "    auto in_time_t = std::chrono::system_clock::to_time_t(now);\n    std::stringstream ss;\n"
               "    ss << std::put_time(std::localtime(&in_time_t), \"%H:%M:%S %m:%d:%Y\");\n"
               "    return ss.str();\n}\n")
        new = ("std::string get_current_time_string() {\n    auto now = std::chrono::system_clock::now();\n"
               "    auto in_time_t = std::chrono::system_clock::to_time_t(now);\n    std::tm local_tm{};\n"
               "#ifdef _WIN32\n    localtime_s(&local_tm, &in_time_t);\n#else\n"
               "    localtime_r(&in_time_t, &local_tm);\n#endif\n    std::stringstream ss;\n"
               "    ss << std::put_time(&local_tm, \"%H:%M:%S %m:%d:%Y\");\n    return ss.str();\n}\n")
        got = hits("src/server/server.cpp", old, new)
        self.assertEqual([(h.rule, h.variants, h.kind, h.where) for h in got], [("H", W, "npu", "new:6")])

    def test_token_outside_a_region(self):  # T
        got = hits("src/x.cpp", "int a;\n", "int a;\nHANDLE h = CreateFileW(p, 0, 0, 0, 0, 0, 0);\n")
        self.assertEqual([h.rule for h in got], ["T"])
        self.assertEqual(hits("src/x.txt", "", "HANDLE h;\n"), [])
        self.assertEqual(hits("CMakeLists.txt", "", "option(X \"x\" ON CACHE BOOL)\n"), [])

    def test_kinds_by_path(self):
        old, new = "#ifdef _WIN32\nw();\n#endif\n", "#ifdef _WIN32\nv();\n#endif\n"
        got = hits("src/test/t/t.cpp", old, new, kind_of=lambda p: "cpu-win" if p.startswith("src/test/") else None)
        self.assertEqual({h.kind for h in got}, {"cpu-win"})
        got = hits("third_party/x.h", old, new, vendored=lambda p: p.startswith("third_party/"))
        self.assertEqual({h.kind for h in got}, {"build"})

    def test_parse_diff(self):
        diff = ("diff --git a/src/a.cpp b/src/a.cpp\n--- a/src/a.cpp\n+++ b/src/a.cpp\n@@ -3 +3,2 @@\n-x\n+y\n+z\n"
                "diff --git a/src/gone.cpp b/src/gone.cpp\n--- a/src/gone.cpp\n+++ /dev/null\n@@ -1 +0,0 @@\n-q\n")
        self.assertEqual(ph.parse_diff(diff), {"src/a.cpp": [[("-", 3, "x"), ("+", 3, "y"), ("+", 4, "z")]],
                                               "src/gone.cpp": [[("-", 1, "q")]]})

    def test_overlay_fails_closed(self):
        m = Shared.load().manifest
        unknown = ci_select.windows_hits(m, None, None, REPO)
        self.assertEqual([(h.rule, h.variants, h.hipep) for h in unknown], [("U", W, True)])
        # --files without git: the path rules alone, by design.
        self.assertEqual(ci_select.windows_hits(m, ["src/server/server.cpp"], None, REPO), [])
        no_base = changes.Git(REPO, "0123456789abcdef0123456789abcdef01234567", "HEAD")
        self.assertIsNone(no_base.merge_base)
        self.assertEqual([h.rule for h in ci_select.windows_hits(m, ["src/server/server.cpp"], no_base, REPO)],
                         ["U"])
        git = changes.Git(REPO, "HEAD", "HEAD")
        self.assertTrue(git.merge_base)
        self.assertEqual(ci_select.windows_hits(m, ["src/server/server.cpp"], git, REPO), [])
        broken = ci_select.blobs
        try:
            ci_select.blobs = lambda repo, specs: None
            self.assertEqual([h.rule for h in ci_select.windows_hits(m, ["src/server/server.cpp"], git, REPO)],
                             ["U"])
        finally:
            ci_select.blobs = broken
        git._git = lambda *a: None
        self.assertEqual([h.rule for h in ci_select.windows_hits(m, ["src/server/server.cpp"], git, REPO)], ["U"])

    def test_unknown_base_is_windows(self):
        inp = ci_select.Inputs(None, None, None, Shared.load().engines, Shared.load().libs, REPO, False)
        outputs, _, got = ci_select.select_outputs(inp, Shared.load().manifest)
        self.assertEqual(outputs["windows"], "true")
        self.assertEqual([h.rule for h in got], ["U"])
        # Both Windows packages, for the NPU scope's Windows gates.
        self.assertEqual(outputs["windows_variants"], "win-hrx,win-xrt")

    def test_windows_variants(self):
        """windows_variants: the Windows packages the hits name, sorted,
        whatever their kind; empty when windows is false (no hit, or a
        verified swap). changes.py has no such output (differing compares
        its keys alone)."""
        s = Shared.load()
        for files, swap, windows, variants in (
                (["src/wix/flm.wxs"], False, "true", "win-xrt"),
                (["src/lib/hrx/libqwen3_npu.dll"], False, "true", "win-hrx"),
                (["src/wix/flm.wxs", ".github/windows-deps/x.txt"], False, "true", "win-hrx,win-xrt"),
                (["src/server/server.cpp"], False, "false", ""),
                (["src/wix/flm.wxs"], True, "false", "")):
            with self.subTest(files=files, swap=swap):
                inp = ci_select.Inputs(files, None, None, s.engines, s.libs, REPO, swap)
                outputs, _, _ = ci_select.select_outputs(inp, s.manifest)
                self.assertEqual((outputs["windows"], outputs["windows_variants"]), (windows, variants))
        self.assertNotIn("windows_variants", changes.decide([]).outputs())

    def test_overlay_paths(self):
        m = Shared.load().manifest
        got = {h.path: (h.variants, h.kind, h.hipep) for h in m.windows_path_hits([
            ".github/script/ci/setup_windows_deps.ps1", ".github/script/npu_test/suites/shutdown.py",
            "src/wix/flm.wxs", ".github/script/ci/oga_hipep_tests.ps1", "docs/setup.ps1", "src/server/server.cpp"])}
        self.assertEqual(got, {
            ".github/script/ci/setup_windows_deps.ps1": (W, "npu", False),
            ".github/script/npu_test/suites/shutdown.py": (frozenset({"win-xrt"}), "npu", True),
            "src/wix/flm.wxs": (frozenset({"win-xrt"}), "build", False),
            ".github/script/ci/oga_hipep_tests.ps1": (W, "cpu-win", False)})


if __name__ == "__main__":
    unittest.main()
