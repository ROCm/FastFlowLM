# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The NPU scope (npu_scope.py, Build and Test's changes step "NPU scope"):
the common rule, the decider rule, the opt-in, how it fails open, what it
writes, and the workflow's wiring of its inputs and outputs. Each gate's
own rules are in a class of its own below, beside the shared rule it
builds on.

A throwaway repository holds a copy of build-and-test.yml and a few files,
so the scope reads a real diff with real git, as the changes job does.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import devkit_swap as ds  # noqa: E402
import npu_scope as ns  # noqa: E402
import test_devkit_swap as tds  # noqa: E402
import test_merge_queue as tmq  # noqa: E402
import test_npu_judge as tnj  # noqa: E402

REPO = HERE.parents[2]
WORKFLOW = REPO / changes.BUILD_AND_TEST
GIT = shutil.which("git")
BASH = shutil.which("bash")
JQ = shutil.which("jq")
REPOSITORY = "ROCm/FastFlowLM"


class Repo:
    """A throwaway repository: commit() writes files (None deletes one) on
    the branch checked out and returns the new commit; branch() starts a
    branch at a commit."""

    def __init__(self, path: Path):
        self.path = path
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.path), "-c", "user.name=t", "-c", "user.email=t@t",
                               "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, files: dict, message: str = "change") -> str:
        for name, text in files.items():
            path = self.path / name
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def branch(self, at: str) -> None:
        self.git("checkout", "-q", "--detach", at)


def edit(text: str, old: str, new: str) -> str:
    """text with old, which it holds once, replaced by new."""
    assert text.count(old) == 1, old
    return text.replace(old, new)


def scope_args(**kw):
    """npu_scope.py's arguments, as the changes job gives them (keyword
    names with _ for -)."""
    argv = []
    for key, value in kw.items():
        if value is True:
            argv.append(f"--{key.replace('_', '-')}")
        elif value is not None:
            argv += [f"--{key.replace('_', '-')}", value]
    return ns.parser().parse_args(argv)


REFS = {"pull_request": "refs/pull/7/merge", "merge_group": tmq.QUEUE_REF, "push": "refs/heads/main",
        "schedule": "refs/heads/main", "workflow_dispatch": "refs/heads/main"}
BASE_TREE = {
    "README.md": "# FastFlowLM\n",
    "src/server/server.cpp": "int serve() { return 0; }\n",
    "src/common/AutoModel/modeling_qwen3.cpp": "int qwen3() { return 3; }\n",
    ".github/script/ci/tool.py": "x = 1\n",
}


@unittest.skipUnless(GIT, "needs git")
class Fixture(unittest.TestCase):
    """One repository per class: base holds BASE_TREE, the class's TREE and
    build-and-test.yml; change() commits files on top of base."""

    TREE: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Repo(Path(cls.tmp.name))
        cls.workflow = tmq.read(WORKFLOW)
        cls.base = cls.repo.commit({**BASE_TREE, **cls.TREE, changes.BUILD_AND_TEST: cls.workflow}, "base")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def change(self, files: dict) -> str:
        self.repo.branch(self.base)
        return self.repo.commit(files)

    def args(self, head: str = "", event: str = "pull_request", **kw):
        values = {"event": event, "ref": REFS.get(event, ""), "same_repo": "true", "release": "false",
                  "base": self.base, "head": head or self.base, "repo": str(self.repo.path),
                  "repository": REPOSITORY, "suites": "all", "hrx_suites": "chat,prefix_cache", "source": "false",
                  "windows": "false", "windows_variants": "", "pr_read": "true"}
        values.update(kw)
        return scope_args(**values)

    def scope(self, head: str = "", event: str = "pull_request", gates=None, api=None, **kw) -> tuple:
        """(why no gate may cut, results, outputs) of npu_scope on head."""
        args = self.args(head, event, **kw)
        return ns.run_gates(args, ns.Change(args, api), gates)


def probe(outputs: dict = None, raises: Exception = None) -> ns.Gate:
    """A gate that cuts (its outputs) whenever it is asked, or raises."""
    def decide(change):
        if raises:
            raise raises
        return ns.Verdict(dict(outputs or {"win-hrx-runs": "false"}), True, "probe cut", "probe notice")
    return ns.Gate("probe", tuple(outputs or {"win-hrx-runs": "false"}), "win_hrx_gate", "CI_WIN_HRX_GATE", "off",
                   decide)


class CommonRule(Fixture):
    """A gate cuts on a pull request from a branch of this repository, a
    merge queue entry and a push to main whose changed files are known, and
    on nothing else."""

    def test_events(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 1; }\n"})
        for event, kw, cuts in (
                ("pull_request", {}, True),
                ("pull_request", {"same_repo": "false"}, False),
                ("pull_request", {"same_repo": ""}, False),
                ("pull_request", {"release": "true"}, False),
                ("merge_group", {}, True),
                ("push", {}, True),
                ("push", {"ref": "refs/heads/other"}, False),
                # release.yml calls Build and Test on a tag's push: no base, a release.
                ("push", {"ref": "refs/tags/v1.0.18", "base": "", "release": "true"}, False),
                ("push", {"ref": "refs/tags/v1.0.18", "base": "0" * 40}, False),
                ("schedule", {}, False),
                ("workflow_dispatch", {}, False),
                ("", {}, False)):
            with self.subTest(event=event, **kw):
                why_not, results, outputs = self.scope(head, event, gates=[probe()], **kw)
                self.assertEqual(bool(not why_not), cuts, why_not)
                self.assertEqual(outputs["win-hrx-runs"], "false" if cuts else "true")
                self.assertEqual(results[0][1].cut, cuts)
        why_not, _, _ = self.scope(head, "pull_request", gates=[probe()], same_repo="false")
        self.assertIn("fork", why_not)
        why_not, _, _ = self.scope(head, "workflow_dispatch", gates=[probe()])
        self.assertIn("workflow_dispatch runs every job", why_not)

    def test_the_changed_files_must_be_known(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 2; }\n"})
        orphan = self.repo.git("commit-tree", "-m", "orphan", self.repo.git("rev-parse", f"{self.base}^{{tree}}"))
        for kw, words in (({"base": ""}, "no base"), ({"base": "0" * 40}, "no base"),
                          ({"base": orphan}, "no merge base"),
                          ({"repo": str(self.repo.path / "missing")}, "no merge base")):
            with self.subTest(**kw):
                why_not, results, outputs = self.scope(head, gates=[probe()], **kw)
                self.assertIn("the changed files are unknown", why_not)
                self.assertIn(words, why_not)
                self.assertFalse(results[0][1].cut)
                self.assertEqual(outputs["win-hrx-runs"], "true")
        with mock.patch.object(changes.Git, "files", return_value=None):
            why_not, _, outputs = self.scope(head, gates=[probe()])
        self.assertEqual(why_not, "the changed files are unknown (git cannot list the changed files), so every "
                                  "job runs")
        self.assertEqual(outputs["win-hrx-runs"], "true")

    def test_an_empty_diff_cuts_nothing(self):
        # An empty commit, pushed to test again: changes.py runs every test
        # for it ("no changed files"), and so the scope cuts nothing.
        decision = changes.decide([])
        self.assertTrue(decision.run_tests and decision.source_build, decision.reasons)
        self.assertTrue(any(r.startswith("no changed files: running the tests anyway") for r in decision.reasons))
        empty = self.change({})
        self.assertEqual(self.repo.git("diff", "--name-only", f"{self.base}...{empty}"), "")
        for event in ("pull_request", "merge_group", "push"):
            with self.subTest(event=event):
                why_not, results, outputs = self.scope(empty, event, gates=[probe()])
                self.assertEqual(why_not, "no file changed (an empty commit, pushed to test again), so every job "
                                          "runs, as changes.py runs them")
                self.assertFalse(results[0][1].cut)
                self.assertEqual(outputs["win-hrx-runs"], "true")

    def test_the_switch_turns_a_gate_off(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 3; }\n"})
        for switch, cuts in ((None, True), ("", True), ("on", True), ("off", False), ("OFF", False),
                             (" off ", False), ("always", True)):
            with self.subTest(switch=switch):
                _, results, outputs = self.scope(head, gates=[probe()], win_hrx_gate=switch)
                self.assertEqual(results[0][1].cut, cuts)
                if not cuts:
                    self.assertEqual(results[0][1].why, "CI_WIN_HRX_GATE is off, so it cuts nothing")


SOURCE_CMAKE = """cmake_minimum_required(VERSION 3.20)
set(FLM_VERSION 1.0.18)
option(FLM_BUILD_GEMMA4E "Build the Gemma4e engine from src/detail" OFF)
set(FLM_ENGINE_LINK_LIBS
  qwen3_npu
  gemma4e_npu
)
target_sources(flm PRIVATE main.cpp)
"""
LIN_BUILD = """runs:
  using: composite
  steps:
    - run: |
        case "${VARIANT}" in
          XRT-portable) build_dir=src/build ;;
        esac
        cmake -S src -B build -DFLM_ENABLE_OGA_HIPEP=ON
"""


class SourceTests(Fixture):
    """The models-from-source gate (source_tests, CI_SOURCE_TESTS): their
    two NPU test jobs run for the source build's own code, not for inputs
    every package shares alone."""

    TREE = {"src/CMakeLists.txt": SOURCE_CMAKE, ".github/actions/lin-build/action.yml": LIN_BUILD,
            "src/detail/gemma4e_npu/engine.cpp": '#include "npu_utils/npu_cmd.hpp"\nint engine;\n',
            "src/include/npu_utils/npu_cmd.hpp": "int npu_cmd;\n", "src/src/main.cpp": "int main() {}\n",
            "third_party/curl/README": "curl\n"}

    def source(self, head: str, event: str = "pull_request", **kw) -> tuple:
        gates = [g for g in ns.GATES if g.variable == "CI_SOURCE_TESTS"]
        _, results, outputs = self.scope(head, event, gates=gates, **{"source": "true", **kw})
        return outputs["source-tests"], results[0][1]

    def test_shared_inputs_alone(self):
        for what, files in (
                ("the command line", {"src/src/main.cpp": "int main() { return 1; }\n",
                                      "src/include/program_args.hpp": "int a;\n",
                                      "src/include/utils/vm_args.hpp": "int v;\n"}),
                ("a version bump", {"src/CMakeLists.txt": edit(SOURCE_CMAKE, "1.0.18", "1.0.19")}),
                ("a new engine in the link list", {"src/CMakeLists.txt": edit(SOURCE_CMAKE, "  gemma4e_npu\n",
                                                                              "  gemma4e_npu\n  exaone_npu\n")}),
                ("an option of another build", {"src/CMakeLists.txt": edit(
                    SOURCE_CMAKE, "option(FLM_BUILD", "option(FLM_AUTO_ROUTE_DEFAULT \"Route by model\" ON)\n"
                                                      "option(FLM_BUILD")}),
                ("a flag of the XRT build", {".github/actions/lin-build/action.yml": edit(
                    LIN_BUILD, "-DFLM_ENABLE_OGA_HIPEP=ON", "-DFLM_ENABLE_OGA_HIPEP=OFF")}),
                ("third_party", {"third_party/curl/README": "curl 8\n"}),
                ("the codecs", {"src/cmake/FlmAudioCodecs.cmake": "x\n", "src/cmake/FlmImageCodecs.cmake": "x\n"}),
                ("the Windows dependencies", {".github/windows-deps/x.txt": "x\n",
                                              ".github/script/ci/setup_windows_deps.ps1": "x\n"}),
                ("the build and test CI", {".github/workflows/lin-build.yml": "x\n",
                                           ".github/workflows/win-build.yml": "x\n",
                                           ".github/actions/win-msi/action.yml": "x\n",
                                           ".github/actions/npu-test/action.yml": "x\n"})):
            with self.subTest(what=what):
                head = self.change(files)
                for event in ("pull_request", "merge_group", "push"):
                    value, verdict = self.source(head, event)
                    self.assertEqual(value, "false", (event, verdict.why))
                    self.assertTrue(verdict.notice.startswith("Models-from-source tests not run: every "
                                                              "models-from-source input the change touches is one "
                                                              "every package shares"))
        head = self.change({"src/src/main.cpp": "int main() { return 2; }\n"})
        for event, kw in (("pull_request", {"same_repo": "false"}), ("schedule", {}), ("workflow_dispatch", {}),
                          ("push", {"ref": "refs/tags/v1", "base": "", "release": "true"}),
                          ("pull_request", {"source_tests": "always"})):
            with self.subTest(event=event, **kw):
                self.assertEqual(self.source(head, event, **kw)[0], "true")
        # Not selected: nothing to decide.
        value, verdict = self.source(head, source="false")
        self.assertEqual(value, "true")
        self.assertIn("no models-from-source job is selected", verdict.why)

    def test_own_code(self):
        for path in ("src/detail/gemma4e_npu/engine.cpp", "src/test/model_extension_gemma4e/bundle.cpp",
                     "src/test/model_extension_consumer/main.cpp", "src/schemas/model_extension.json",
                     "src/cmake/FastFlowLMModelExtension.cmake", "src/include/models/gemma4e/vision.hpp",
                     "src/common/AutoModel/modeling_gemma4e.cpp", "src/common/AutoModel/model_extension_frontend.cpp",
                     "src/include/AutoModel/model_frontend.hpp", "src/include/AutoModel/model_catalog_overlay.hpp",
                     ".github/workflows/model-extension-build.yml", "src/lib/xrt/libq4_npu_eXpress.so",
                     "src/lib/hrx/mha.dll", "src/lib/xrt/aiebu_static.lib",
                     # A file the engine includes (changes.source_build_headers).
                     "src/include/npu_utils/npu_cmd.hpp"):
            with self.subTest(path=path):
                value, verdict = self.source(self.change({path: "changed\n"}))
                self.assertEqual(value, "true", verdict.why)
                self.assertIn(f"{path} is the from-source engine's or the bundle's own code", verdict.why)
        for what, files, words in (
                ("its option", {"src/CMakeLists.txt": edit(SOURCE_CMAKE, "from src/detail\" OFF",
                                                           "from src/detail\" ON")}, "FLM_BUILD_GEMMA4E"),
                ("its variant", {".github/actions/lin-build/action.yml": edit(
                    LIN_BUILD, "          XRT-portable) build_dir=src/build ;;\n",
                    "          XRT-portable) build_dir=src/build ;;\n          Source-portable) build_dir=x ;;\n")},
                 "Source-portable"),
                ("its engine in the link list", {"src/CMakeLists.txt": edit(SOURCE_CMAKE, "  gemma4e_npu\n",
                                                                            "  gemma4e_npu2\n")}, "gemma4e")):
            with self.subTest(what=what):
                value, verdict = self.source(self.change(files))
                self.assertEqual(value, "true", verdict.why)
                self.assertIn("names the source build", verdict.why)
                self.assertIn(words, verdict.why)
        # A job on their path; a new model; a Test models line naming theirs.
        head = self.change({changes.BUILD_AND_TEST: edit(self.workflow, "          label: linux-source-portable\n",
                                                         "          label: linux-source-portable2\n")})
        value, verdict = self.source(head)
        self.assertEqual(value, "true")
        self.assertIn("job test-lin-source-portable changed (a job on the models-from-source path)", verdict.why)
        head = self.change({"src/src/main.cpp": "int main() { return 3; }\n"})
        for kw, words in (({"new_models": "gemma4-it:e2b"}, "(new-models)"),
                          ({"test_models_source": "gemma4-it:e4b"}, "(test-models-source)")):
            with self.subTest(**kw):
                value, verdict = self.source(head, **kw)
                self.assertEqual(value, "true")
                self.assertIn(words, verdict.why)

    def test_unreadable_lines_keep_them(self):
        head = self.change({"src/CMakeLists.txt": edit(SOURCE_CMAKE, "1.0.18", "1.0.20")})
        with mock.patch.object(changes.Git, "changed_lines", return_value=None):
            value, verdict = self.source(head)
        self.assertEqual(value, "true")
        self.assertIn("cannot be read, so they count as the source build's", verdict.why)

    def test_the_line_rule(self):
        for line, own in (("option(FLM_BUILD_GEMMA4E \"x\" OFF)", True), ("Source-portable)", True),
                          ("if ($env:VARIANT -eq 'Source') {", True), ("-B build-models-from-source", True),
                          ("add_subdirectory(${CMAKE_SOURCE_DIR}/detail)", True), ("gemma4e_flash", True),
                          ("FLM_MODEL_EXTENSION_NPU_RUNTIME", True), ("model_extension.h", True),
                          ("set(FLM_VERSION 1.0.19)", False), ("exaone_npu", False),
                          ("-DFLM_ENABLE_OGA_HIPEP=ON", False), ("target_sources(flm PRIVATE x.cpp)", False),
                          ("${CMAKE_SOURCE_DIR}/include", False), ("set_source_files_properties(", False)):
            with self.subTest(line=line):
                self.assertEqual(bool(ns.SOURCE_LINE.search(line)), own)

    def test_the_job_conditions(self):
        """Both jobs' last clause: skipped on source-tests "false" on a pull
        request, a merge queue entry or a push to main, unless a release or
        CI_SOURCE_TESTS "always"; as before on every other event and with
        any other value."""
        wf = tmq.read(WORKFLOW)
        for jid in ("test-lin-source-portable", "test-win-source"):
            cond = tmq.value(tmq.job(wf, jid), "if", 4)
            for event in tmq.EVENTS:
                for tests in ("false", "true", ""):
                    for release in (False, True):
                        for switch in (None, "own", "always", "ALWAYS"):
                            with self.subTest(job=jid, event=event, tests=tests, release=release, switch=switch):
                                ctx = tmq.context(event, outputs={"source-tests": tests},
                                                  variables={} if switch is None else {"CI_SOURCE_TESTS": switch})
                                ctx["inputs"] = {"release": release}
                                before = dict(ctx, needs={**ctx["needs"], "changes": {
                                    "result": "success", "outputs": {**ctx["needs"]["changes"]["outputs"],
                                                                     "source-tests": ""}}})
                                skip = (tests == "false" and event in ("pull_request", "merge_group", "push")
                                        and not release and (switch or "").lower() != "always")
                                self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)),
                                                 tmq.truthy(tmq.evaluate(cond, before)) and not skip)
        # Their builds are not gated.
        for jid in ("build-lin-source-portable", "build-win-source"):
            self.assertNotIn("source-tests", tmq.value(tmq.job(wf, jid), "if", 4))


class DeciderRule(Fixture):
    """A change to the code that decides what runs cuts nothing: the scope,
    changes.py, the selector and its hunk detector, the manifest,
    detect-changes, and build-and-test.yml's changes job or its lines
    outside the jobs."""

    def test_the_deciding_files(self):
        for path in (".github/script/ci/npu_scope.py", ".github/script/ci/changes.py",
                     ".github/script/ci/ci_select.py", ".github/script/ci/platform_hunks.py",
                     ".github/ci/manifest.yml", ".github/actions/detect-changes/action.yml"):
            with self.subTest(path=path):
                head = self.change({path: "changed\n", "src/server/server.cpp": "int serve() { return 4; }\n"})
                why_not, results, outputs = self.scope(head, gates=[probe()])
                self.assertIn(f"{path} decides what this run tests (the decider rule)", why_not)
                self.assertEqual(outputs["win-hrx-runs"], "true")
        for path in (".github/script/ci/tool.py", ".github/script/ci/test_npu_scope.py", "src/server/server.cpp",
                     ".github/actions/npu-test/action.yml"):
            with self.subTest(path=path):
                head = self.change({path: "changed\n"})
                self.assertEqual(self.scope(head, gates=[probe()])[0], "")

    def test_build_and_test_yml(self):
        wf = self.workflow
        for what, text, decides in (
                ("a step of changes", edit(wf, "      - name: Pick packaging\n", "      - name: Pick the packaging\n"),
                 "job changes changed"),
                ("an output of changes", edit(wf, "      win-hrx-runs: ${{ steps.scope.outputs.win-hrx-runs }}\n",
                                              "      win-hrx-runs: ${{ steps.scope.outputs.win-hrx-runs || 'x' }}\n"),
                 "job changes changed"),
                ("the workflow env", edit(wf, "  CI_MQ_LIVE: ${{ vars.CI_MQ_LIVE == 'true' &&",
                                          "  CI_MQ_LIVE: ${{ vars.CI_MQ_LIVE == 'TRUE' &&"),
                 "a line outside the jobs changed"),
                ("a comment of changes", edit(wf, "      # Which .debs build and whether the install tests run:",
                                              "      # Which .debs build, and whether the install tests run:"), ""),
                ("another job", edit(wf, "      - name: Gate and verdict\n", "      - name: Gate and its verdict\n"),
                 ""),
                ("a job key it cannot read", wf.replace("\n  summary:\n", "\n  \"summary\":\n", 1),
                 "is not a plain `  name:` line")):
            with self.subTest(what=what):
                head = self.change({changes.BUILD_AND_TEST: text})
                why_not = self.scope(head, gates=[probe()])[0]
                if decides:
                    self.assertIn(decides, why_not)
                    self.assertIn("(the decider rule)", why_not)
                else:
                    self.assertEqual(why_not, "")
        # A side git cannot show is a change.
        head = self.change({changes.BUILD_AND_TEST: None})
        self.assertIn("its changed lines cannot be read", self.scope(head, gates=[probe()])[0])

    def test_an_error_in_the_rule_keeps_every_gate(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 5; }\n"})
        with mock.patch.object(ns, "decider", side_effect=RuntimeError("boom")):
            why_not, results, outputs = self.scope(head, gates=[probe(), probe({"source-tests": "false"})])
        self.assertIn("the decider rule could not be checked (RuntimeError('boom'))", why_not)
        self.assertEqual([v.cut for _, v in results], [False, False])
        self.assertEqual((outputs["win-hrx-runs"], outputs["source-tests"]), ("true", "true"))


def catalog(**families) -> str:
    """A model_list.json: family -> (tag, labels, asr) for one model each,
    named after its family."""
    models = {}
    for family, (tag, labels, asr) in families.items():
        models.setdefault(family, {})[tag] = {"name": family, "label": list(labels), "asr": asr,
                                              "details": {"family": family}}
    return json.dumps({"model_path": "models", "models": models}, indent=1) + "\n"


CATALOG = catalog(qwen3=("0.6b", ("reasoning",), False), d3=("edge", ("decision",), False),
                  gemma4e=("e2b", ("vision", "audio", "chat-transcription"), True),
                  **{"whisper-v3": ("turbo", ("audio", "transcription"), True),
                     "embed-gemma": ("300m", ("embeddings",), False),
                     "qwen3-asr": ("1.7b", ("audio", "transcription"), True)})
ALL_HRX = "chat,prefix_cache,embedding,rerank,tts,decision,asr"
# A src/CMakeLists.txt with code of both HRX packages, of Linux HRX's and of
# Windows HRX's alone (as platform_hunks.py reads it: UNIX, MSVC).
REST_CMAKE = """cmake_minimum_required(VERSION 3.20)
project(flm)
add_executable(flm main.cpp)
if(FLM_USE_HRX)
  find_package(hrx CONFIG REQUIRED)
else()
  target_link_libraries(flm PRIVATE xrt_coreutil)
endif()
if(UNIX AND FLM_USE_HRX)
  target_link_libraries(flm PRIVATE dl)
endif()
if(MSVC AND FLM_USE_HRX)
  set_target_properties(hrx::hrx PROPERTIES MAP_IMPORTED_CONFIG_RELEASE Release)
endif()
"""
REST_HANDLER = """void RestHandler::handle_chat() { chat(); }
void RestHandler::handle_systemone(const std::string& raw_body) { decide(raw_body); }
void RestHandler::retry() { log << decision.retry_after_s; }
"""


class HrxRest(Fixture):
    """The HRX rest gate (hrx_rest, CI_HRX_REST): on a change that selects
    every suite and touches no family beyond chat, no speech, no NPU
    runtime, no HRX-only or Windows-only code, no non-chat endpoint and
    none of the jobs it narrows, the HRX jobs run chat alone and Test
    Windows XRT leaves out the non-chat suites, unless the pull request
    opts in."""

    TREE = {"src/model_list.json": CATALOG, "src/CMakeLists.txt": REST_CMAKE,
            "src/server/rest_handler.cpp": REST_HANDLER, "src/server/embedding_handler.cpp": "int embed;\n"}

    def rest(self, head: str, event: str = "pull_request", api=None, **kw) -> tuple:
        gates = [g for g in ns.GATES if g.variable == "CI_HRX_REST"]
        kw = {"hrx_suites": ALL_HRX, **kw}
        _, results, outputs = self.scope(head, event, gates=gates, api=api, **kw)
        return (outputs["hrx-suites"], outputs["win-xrt-suites"]), results[0][1]

    def test_a_chat_change(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 20; }\n"})
        for event in ("pull_request", "merge_group", "push"):
            with self.subTest(event=event):
                got, verdict = self.rest(head, event)
                self.assertEqual(got, ("chat", "chat,serving,prefix_cache,api,shutdown"))
                self.assertTrue(verdict.cut)
                self.assertTrue(verdict.notice.startswith("HRX rest part and Windows XRT's non-chat suites not run: "
                                                          "the change selects every suite"))
        # A family of chat models alone, as a model change's own family.
        self.assertTrue(self.rest(head, families="qwen3", one_model_families="qwen3")[1].cut)
        for event, kw in (("pull_request", {"same_repo": "false"}), ("schedule", {}), ("workflow_dispatch", {}),
                          ("push", {"ref": "refs/tags/v1", "base": "", "release": "true"}),
                          ("pull_request", {"hrx_rest": "always"}), ("pull_request", {"hrx_rest": "ALWAYS"})):
            with self.subTest(event=event, **kw):
                self.assertEqual(self.rest(head, event, **kw)[0], ("", ""))

    def test_what_keeps_them(self):
        server = {"src/server/server.cpp": "int serve() { return 21; }\n"}
        for what, files, kw, words in (
                ("a list of suites", server, {"suites": "chat,api"}, "selects its suites (chat,api)"),
                ("HRX chat alone", server, {"hrx_suites": "chat"}, "not chat and more"),
                ("no HRX chat", server, {"hrx_suites": "prefix_cache,asr"}, "not chat and more"),
                ("staging", server, {"devkit_stage": "true"}, "(devkit-stage)"),
                ("a new model", server, {"new_models": "qwen3:0.6b"}, "(new-models)"),
                ("speech", server, {"asr_full": "true"}, "speech code (asr-full)"),
                ("a Test models line", server, {"test_models_list": "qwen3:0.6b", "test_models": "qwen3:0.6b"},
                 "Test models line"),
                ("a line of no NPU model", server, {"test_models_list": "qwen3.5-oga-hipep:9b"}, "Test models line"),
                ("families-only", server, {"families_only": "true", "families": "qwen3"}, "(families-only)"),
                ("kernel models", server, {"kernel_models": "qwen3:0.6b"}, "(kernel-models)"),
                ("a decision family", server, {"families": "qwen3,d3"}, "d3 is no chat family"),
                ("an embedding family", server, {"one_model_families": "embed-gemma"}, "embed-gemma is no chat"),
                ("a transcription family", server, {"one_model_families": "whisper-v3"}, "whisper-v3 is no chat"),
                ("a labelled one", server, {"families": "qwen3-asr"}, "qwen3-asr is no chat"),
                ("a family that hears audio", server, {"families": "gemma4e"}, "gemma4e hears audio"),
                ("a family the catalog lacks", server, {"families": "zz"}, "zz has no entry in the head's catalog"),
                ("the NPU runtime", {"src/include/npu_utils/npu_cmd.hpp": "x\n"}, {}, "reaches the NPU runtime"),
                ("an engine swap", {"src/lib/hrx/libqwen3_npu.so": "x\n"}, {}, "reaches the NPU runtime"),
                ("Windows code", server, {"windows": "true", "windows_variants": "win-xrt"}, "only a Windows package"),
                ("no Windows answer", server, {"windows": ""}, "gave no Windows answer"),
                ("the decider rule", {"src/server/server.cpp": "x\n", ".github/script/ci/changes.py": "x\n"}, {},
                 "(the decider rule)")):
            with self.subTest(what=what):
                got, verdict = self.rest(self.change(files), **kw)
                self.assertEqual(got, ("", ""), verdict.why)
                self.assertFalse(verdict.cut)
                self.assertIn(words, verdict.why)

    def test_the_hrx_only_lines(self):
        """FLM_USE_HRX code in a shared file (an HRX package's, Linux HRX's
        or Windows HRX's alone; a condition that moves code into or out of
        it) keeps every suite on every event it cuts on: the HRX jobs run
        that code, and no XRT job does."""
        for what, old, new, words in (
                ("both HRX packages'", "find_package(hrx CONFIG", "find_package(hrx 2 CONFIG",
                 "src/CMakeLists.txt:old:5 is code only an HRX package compiles (rule X)"),
                ("Linux HRX's alone", "PRIVATE dl)", "PRIVATE dl rt)",
                 "src/CMakeLists.txt:old:10 is code only an HRX package compiles (rule X)"),
                ("Windows HRX's alone", "Release)", "RelWithDebInfo)",
                 "src/CMakeLists.txt:old:13 is code only an HRX package compiles (rule X)"),
                ("a condition", "if(UNIX AND FLM_USE_HRX)", "if(UNIX AND NOT FLM_USE_HRX)",
                 "src/CMakeLists.txt: an edited condition moves code into or out of what only an HRX package "
                 "compiles (old:10->new:10")):
            head = self.change({"src/CMakeLists.txt": edit(REST_CMAKE, old, new)})
            for event in ("pull_request", "merge_group", "push"):
                with self.subTest(what=what, event=event):
                    got, verdict = self.rest(head, event)
                    self.assertEqual(got, ("", ""), verdict.why)
                    self.assertIn(words, verdict.why)
        # A shared or an XRT-only line is no HRX code.
        for old, new in (("add_executable(flm main.cpp)", "add_executable(flm main.cpp x.cpp)"),
                         ("xrt_coreutil", "xrt_core")):
            with self.subTest(line=new):
                self.assertTrue(self.rest(self.change({"src/CMakeLists.txt": edit(REST_CMAKE, old, new)}))[1].cut)
        # A diff git cannot give counts as HRX code.
        head = self.change({"src/CMakeLists.txt": edit(REST_CMAKE, "main.cpp)", "main.cpp y.cpp)")})
        with mock.patch.object(changes.Git, "blobs", return_value=None):
            self.assertIn("git cannot give the changed lines of the code files", self.rest(head)[1].why)

    def test_its_jobs_and_the_npu_test_action(self):
        """An edit of a job whose suites it narrows (an asr input of a rest
        part) or of the npu-test action, which runs them, keeps every suite;
        another job's does not."""
        for what, files, words in (
                ("Linux HRX's", {changes.BUILD_AND_TEST: edit(self.workflow, "          asr-expected-key: linux-hrx\n",
                                                              "          asr-expected-key: linux-hrx2\n")},
                 "job test-lin-hrx-portable changed, a job whose suites it would narrow"),
                ("Windows HRX's", {changes.BUILD_AND_TEST: edit(self.workflow,
                                                                "          asr-expected-key: windows-hrx\n",
                                                                "          asr-expected-key: windows-hrx2\n")},
                 "job test-win-hrx changed"),
                ("Windows XRT's", {changes.BUILD_AND_TEST: edit(self.workflow, "          asr-expected-key: windows\n",
                                                                "          asr-expected-key: windows2\n")},
                 "job test-win-xrt changed"),
                ("the npu-test action", {".github/actions/npu-test/action.yml": "changed\n"},
                 ".github/actions/npu-test/action.yml is the npu-test action, which runs the suites it would "
                 "leave out")):
            with self.subTest(what=what):
                got, verdict = self.rest(self.change(files))
                self.assertEqual(got, ("", ""), verdict.why)
                self.assertIn(words, verdict.why)
        head = self.change({changes.BUILD_AND_TEST: edit(self.workflow, "      - name: Gate and verdict\n",
                                                         "      - name: Gate and its verdict\n")})
        self.assertTrue(self.rest(head)[1].cut)

    def test_a_non_chat_endpoint(self):
        for what, files, words in (
                ("the embedding handler", {"src/server/embedding_handler.cpp": "int embed2;\n"},
                 "src/server/embedding_handler.cpp serves a non-chat suite's endpoint"),
                ("the rerank handler", {"src/server/rerank_handler.cpp": "int rerank;\n"},
                 "src/server/rerank_handler.cpp serves a non-chat suite's endpoint"),
                ("a decision line of the shared handler",
                 {"src/server/rest_handler.cpp": edit(REST_HANDLER, "decide(raw_body)", "decide(raw_body, 2)")},
                 "a changed line of src/server/rest_handler.cpp names a non-chat endpoint: -void "
                 "RestHandler::handle_systemone")):
            with self.subTest(what=what):
                got, verdict = self.rest(self.change(files))
                self.assertEqual(got, ("", ""), verdict.why)
                self.assertIn(words, verdict.why)
        # A chat line, or a "decision" that is no endpoint's, cuts.
        for old, new in (("chat();", "chat(1);"), ("retry_after_s;", "retry_after_s + 1;")):
            with self.subTest(line=new):
                head = self.change({"src/server/rest_handler.cpp": edit(REST_HANDLER, old, new)})
                self.assertTrue(self.rest(head)[1].cut)
        head = self.change({"src/server/rest_handler.cpp": edit(REST_HANDLER, "chat();", "chat(2);")})
        with mock.patch.object(changes.Git, "changed_lines", return_value=None):
            self.assertIn("cannot be read, so they count as a non-chat endpoint's", self.rest(head)[1].why)

    def test_an_opt_in(self):
        """The label run-windows (in any case), an unread pull request, and a
        description that closes an open ci-failure issue of a job it narrows
        (a Windows XRT asr failure: the fix must run asr there) keep every
        suite; an issue of a job it does not narrow, and a push, do not."""
        server = {"src/server/server.cpp": "int serve() { return 23; }\n"}
        head = self.change(server)
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        body = Path(outside.name) / "fixes.md"
        body.write_text("Fixes #1800\n", encoding="utf-8")

        def failure(job: str, case: str = "asr/eval-en-long") -> dict:
            found = issue(jobs=(job,))
            found["body"] = found["body"].replace("`api/test_x.case`", f"`{case}`")
            return found

        for what, kw, api, words in (
                ("the label", {"labels": "Run-Windows"}, None,
                 "it opts in: the pull request has the label run-windows"),
                ("an unread pull request", {"pr_read": ""}, None, "the changes job could not read its labels"),
                ("an issue of Windows XRT", {"pr_body_file": str(body)},
                 FakeIssues({1800: failure("Test Windows XRT")}),
                 "closes #1800, an open ci-failure issue of Test Windows XRT"),
                ("an issue of Linux HRX", {"pr_body_file": str(body)},
                 FakeIssues({1800: failure("Test Linux HRX portable")}),
                 "closes #1800, an open ci-failure issue of Test Linux HRX portable"),
                ("an issue the API does not give", {"pr_body_file": str(body)}, FakeIssues({}),
                 "which the GitHub API does not give")):
            for event in ("pull_request", "merge_group"):
                with self.subTest(what=what, event=event):
                    got, verdict = self.rest(head, event, api=api, **kw)
                    self.assertEqual(got, ("", ""), verdict.why)
                    self.assertIn(words, verdict.why)
        cut = self.rest(head, api=FakeIssues({1800: failure("Test Linux XRT portable")}), pr_body_file=str(body))[1]
        self.assertTrue(cut.cut, cut.why)
        self.assertIn("The label run-windows (then Re-run all jobs) runs them here.", cut.notice)
        pushed = self.rest(head, "push", pr_read="")[1]
        self.assertTrue(pushed.cut, pushed.why)
        self.assertNotIn("run-windows", pushed.notice)

    def test_a_catalog_it_cannot_read_runs_everything(self):
        # Neither the head nor the checkout has one: the gate fails, and so
        # its outputs are empty (every suite runs).
        head = self.change({"src/server/server.cpp": "int serve() { return 22; }\n", "src/model_list.json": None})
        got, verdict = self.rest(head, families="qwen3")
        self.assertEqual(got, ("", ""))
        self.assertIn("the gate failed (ValueError('src/model_list.json cannot be read'))", verdict.why)
        # Without a family to look up, no catalog is read.
        self.assertTrue(self.rest(head)[1].cut)

    def test_the_real_catalog(self):
        """The families that hear audio today, and the non-chat ones, from
        src/model_list.json as the gate reads it."""
        cat = changes.load_catalog((REPO / changes.MODEL_LIST).read_text(encoding="utf-8"))
        families = {changes.family_of(e) for e in cat.values()}
        audio = {f for f in families if (ns.family_kind(f, cat) or "").endswith("hears audio (the asr suite tests "
                                                                                  "its speech)")}
        self.assertEqual(audio, {"gemma4e", "gemma4e-flash", "gemma4e-dflash", "gemma4e-dflash-flash", "gemma4-12b"})
        for family in ("d3", "d1", "whisper-v3", "r2t2", "qwen3-asr", "embed-gemma", "qwen3-reranker", "qwen3-tts"):
            with self.subTest(family=family):
                self.assertIn("is no chat family", ns.family_kind(family, cat))
        for family in ("qwen3", "qwen3.5", "lfm3", "gpt-oss"):
            with self.subTest(family=family):
                self.assertIsNone(ns.family_kind(family, cat))
        # plan.py's tables are the pull request's (no decider): a family it
        # drops from them is still non-chat by changes.py's table, a decider.
        sys.path.insert(0, str(REPO / ".github/script"))
        from npu_test.plan import NON_CHAT_FAMILIES
        self.assertLessEqual(set(NON_CHAT_FAMILIES), set(changes.NON_CHAT_FAMILY_SUITES))
        with mock.patch("npu_test.plan.NON_CHAT_FAMILIES", set()):
            self.assertIn("is no chat family", ns.family_kind("d3", cat))

    def test_the_suites_it_leaves(self):
        """Test Windows XRT runs npu_test's suites in their order but the
        non-chat ones (changes.SUITES is that order), and each part runs as
        run.py splits them, with or without a panel; the HRX jobs' rest
        part has nothing."""
        sys.path.insert(0, str(REPO / ".github/script"))
        from npu_test.plan import PANELS
        from npu_test.run import part_suites
        from npu_test.suites import ORDER
        self.assertEqual(list(changes.SUITES), ORDER)
        self.assertEqual(ns.WIN_XRT_CHAT_SUITES, "chat,serving,prefix_cache,api,shutdown")
        wf = tmq.read(WORKFLOW)
        for jid, outputs, names in (
                ("test-win-xrt", {"suites": "all", "win-xrt-suites": ns.WIN_XRT_CHAT_SUITES},
                 ns.WIN_XRT_CHAT_SUITES.split(",")),
                ("test-lin-hrx-portable", {"hrx-suites": "chat"}, ["chat"]),
                ("test-win-hrx", {"hrx-suites": "chat"}, ["chat"])):
            source = tmq.job(wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
            source = " ".join(l.strip() for l in source.splitlines()).strip()[3:-2]
            for panel in ("", *PANELS):
                for part in ("chat", "rest"):
                    with self.subTest(job=jid, panel=panel, part=part):
                        ctx = tmq.context("pull_request", outputs={**outputs, "panel": panel})
                        ctx["matrix"] = {"part": part}
                        want = bool(part_suites(names, part, panel))
                        self.assertEqual(tmq.text(tmq.evaluate(source, ctx)), str(want).lower())
                        if jid == "test-win-xrt" and part == "chat" and panel:
                            self.assertEqual(part_suites(names, part, panel), ["chat"])

    def test_the_test_step_and_staged_runs(self):
        """Test Windows XRT's suites: devkit-stage's on a staged run, else
        the scope's win-xrt-suites, else changes' suites; the HRX jobs take
        changes' hrx-suites (the scope's when it narrows them), and
        devkit-stage's when staged."""
        wf = tmq.read(WORKFLOW)
        expr = tmq.value(tmq.step(tmq.job(wf, "test-win-xrt"), "Test"), "suites", 10)
        for staged, narrowed, want in ((False, "", "all"), (False, "chat,api", "chat,api"),
                                       (True, "chat,api", "decision"), (True, "", "decision")):
            with self.subTest(staged=staged, narrowed=narrowed):
                ctx = tmq.context("pull_request", outputs={"suites": "all", "win-xrt-suites": narrowed})
                if staged:
                    ctx["needs"]["devkit-stage"] = {"result": "success",
                                                    "outputs": {"staged": "true", "suites": "decision"}}
                self.assertEqual(tmq.text(tmq.render(expr, ctx)), want)
        for jid in ("test-lin-hrx-portable", "test-win-hrx"):
            expr = tmq.value(tmq.step(tmq.job(wf, jid), "Test"), "suites", 10)
            ctx = tmq.context("pull_request", outputs={"hrx-suites": "chat"})
            ctx["needs"]["devkit-stage"] = {"result": "success", "outputs": {"staged": "true", "hrx-suites": ALL_HRX}}
            self.assertEqual(tmq.text(tmq.render(expr, ctx)), ALL_HRX, jid)
        # devkit-stage works its HRX suites out of changes' suites, never
        # hrx-suites, so the narrowing never reaches a staged run's.
        stage = tmq.job(wf, "devkit-stage")
        self.assertIn("SUITES: ${{ needs.changes.outputs.suites }}", stage)
        self.assertNotIn("needs.changes.outputs.hrx-suites", stage)
        # The job runs whatever win-xrt-suites says: its if: and its minutes
        # read suites alone.
        block = tmq.job(wf, "test-win-xrt")
        self.assertNotIn("win-xrt-suites", tmq.value(block, "if", 4))
        self.assertNotIn("win-xrt-suites", tmq.value(block, "timeout-minutes", 4))


class FakeIssues:
    """GET issues/<n> from a dict; a missing one is an API error."""

    def __init__(self, issues: dict):
        self.issues, self.asked = issues, []

    def get(self, path: str, params=None):
        self.asked.append(path)
        number = int(path.split("/")[1])
        if number not in self.issues:
            raise changes.GitHubError(f"GitHub API {path}: HTTP 502")
        return self.issues[number]


def issue(state: str = "open", labels=("ci-failure", "ci-failure:new"), jobs=("Test Windows XRT",)) -> dict:
    rows = "\n".join(f"| {j} | `api/test_x.case` | `qwen3:0.6b` | `HTTP 500` |" for j in jobs)
    body = (f"<!-- ci-alert:0123 -->\nBuild and Test failed on main.\n\n- run: x\n\n{ns.FAILURE_TABLE}\n"
            f"|---|---|---|---|\n{rows}\n\nmore text")
    return {"state": state, "labels": [{"name": l} for l in labels], "body": body}


def description_step(tmp: Path, pull=None, **env) -> tuple:
    """(the process, its outputs as name=value lines) of build-and-test.yml's
    "Read the pull request's description", run by bash in tmp with a fake gh
    that prints pull (JSON) for pull request #7, or fails when pull is None;
    env overrides the step's environment (PR_NUMBER, QUEUE_REF)."""
    body = tmq.step(tmq.job(tmq.read(WORKFLOW), "changes"), "Read the pull request's description")
    script = "\n".join(l[10:] for l in body.split("        run: |\n", 1)[1].splitlines())
    bin_dir, runner, output = tmp / "bin", tmp / "runner", tmp / "out"
    bin_dir.mkdir(exist_ok=True)
    runner.mkdir(exist_ok=True)
    (tmp / "pull.json").write_text(json.dumps(pull), encoding="utf-8")
    gh = f"cat {shlex.quote(str(tmp / 'pull.json'))}" if pull is not None else "echo 'HTTP 502' >&2; exit 1"
    (bin_dir / "gh").write_text(f"#!/bin/sh\n{gh}\n", encoding="utf-8")
    (bin_dir / "gh").chmod(0o755)
    output.write_text("", encoding="utf-8")
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "GITHUB_OUTPUT": str(output), "RUNNER_TEMP": str(runner),
           "PR_NUMBER": "7", "GITHUB_REPOSITORY": REPOSITORY, **env}
    res = subprocess.run([BASH, "--noprofile", "--norc", "-e", "-c", script], env=env, cwd=tmp,
                         capture_output=True, text=True)
    return res, output.read_text(encoding="utf-8").splitlines()


class OptIn(Fixture):
    """The Windows gates' opt-in: the label run-windows, or a description
    that closes an open ci-failure issue of a Test Windows job; and a pull
    request whose labels and description were not read."""

    def opt_in(self, labels: str = "", body: str = "", issues: dict = None, event: str = "pull_request",
               jobs=None, **kw):
        path = Path(self.tmp.name) / "body.md"
        path.write_text(body, encoding="utf-8")
        api = FakeIssues(issues or {})
        change = ns.Change(self.args(event=event, labels=labels, pr_body_file=str(path) if body else "", **kw), api)
        return (change.opt_in() if jobs is None else change.opt_in(jobs)), api

    def test_the_closing_keywords(self):
        for body, want in (
                ("Fixes #12", [12]), ("fixes: #13", [13]), ("This closes #14.", [14]), ("Closed #15", [15]),
                ("Resolves ROCm/FastFlowLM#16", [16]), ("resolved rocm/fastflowlm#17", [17]),
                ("Fix https://github.com/ROCm/FastFlowLM/issues/18", [18]),
                ("Fixes other/repo#19", []), ("Fixes https://github.com/other/repo/issues/20", []),
                ("See #21, related to #22", []), ("unfixes #23", []), ("prefix-fixes #24", []),
                ("Fixes #25, #26", [25]), ("Fixes #27 and fixes #27", [27]),
                ("fix #1 fix #2 fix #3 fix #4 fix #5 fix #6", [1, 2, 3, 4, 5]), ("", [])):
            with self.subTest(body=body):
                self.assertEqual(ns.closed_issues(body, REPOSITORY), want)

    def test_the_issue(self):
        self.assertEqual(ns.windows_failure(issue()), ["Test Windows XRT"])
        self.assertEqual(ns.windows_failure(issue(jobs=("Test Linux XRT portable", "Test Windows HRX (chat)"))),
                         ["Test Windows HRX (chat)"])
        # Every job of the table (its separator row aside), for a gate that
        # asks about other jobs.
        self.assertEqual(ns.failure_jobs(issue(jobs=("Test Linux HRX portable", "Test Windows XRT (chat)"))),
                         ["Test Linux HRX portable", "Test Windows XRT (chat)"])
        for bad in (issue(state="closed"), issue(labels=("ci-failure:new",)), issue(labels=()),
                    issue(jobs=("Test Linux HRX portable",)), {"state": "open", "labels": [{"name": "ci-failure"}],
                                                               "body": "no table"}, None, [], "x"):
            with self.subTest(issue=str(bad)[:60]):
                self.assertEqual(ns.windows_failure(bad), [])

    def test_the_label(self):
        why, api = self.opt_in(labels="bug,run-windows")
        self.assertEqual(why, "the pull request has the label run-windows")
        self.assertEqual(api.asked, [])
        self.assertIsNone(self.opt_in(labels="bug,run-npu,run windows")[0])
        # GitHub's label names are case-insensitive.
        for labels in ("Run-Windows", "bug, RUN-WINDOWS "):
            with self.subTest(labels=labels):
                self.assertEqual(self.opt_in(labels=labels)[0], "the pull request has the label run-windows")

    def test_a_description_that_closes_a_windows_failure(self):
        why, api = self.opt_in(body="Fixes #1657", issues={1657: issue()})
        self.assertEqual(why, "its description closes #1657, an open ci-failure issue of Test Windows XRT")
        self.assertEqual(api.asked, ["issues/1657"])
        # Read once each, at most OPT_IN_ISSUES; the first in order opts in.
        why, api = self.opt_in(body="Fixes #1, fixes #2, fixes #3", issues={1: issue(state="closed"), 2: issue(),
                                                                         3: issue()})
        self.assertIn("closes #2", why)
        self.assertEqual(api.asked, ["issues/1", "issues/2", "issues/3"])
        for issues in ({1: issue(state="closed")}, {1: issue(jobs=("Test Linux XRT portable",))},
                       {1: issue(labels=("bug",))}):
            with self.subTest(issues=str(issues)[:80]):
                self.assertIsNone(self.opt_in(body="Fixes #1", issues=issues)[0])
        # Another repository's issue is not read.
        why, api = self.opt_in(body="Fixes other/repo#1", issues={1: issue()})
        self.assertIsNone(why)
        self.assertEqual(api.asked, [])

    def test_an_api_error_opts_in(self):
        why, _ = self.opt_in(body="Fixes #404", issues={})
        self.assertEqual(why, "its description closes #404, which the GitHub API does not give "
                              "(GitHub API issues/404: HTTP 502)")

    def test_ci_alerts_own_issue(self):
        """The opt-in reads ci_alert.py's issues as ci_alert writes them: its
        label, and the failure table of issue_body, whose job cells keep
        their names (a renamed header or job cell would turn the opt-in off
        unseen)."""
        import ci_alert
        self.assertEqual(ns.CI_FAILURE_LABEL, ci_alert.LABEL)
        self.assertEqual(ns.FAILURE_TABLE, ci_alert.failure_table([]).splitlines()[0])
        failures = [ci_alert.Failure(job="Test Windows HRX (chat)", suite="chat", case="hello", model="qwen3:0.6b",
                                     detail="HTTP 500 | the server died"),
                    ci_alert.Failure(job="Test Linux HRX portable", suite="asr", case="eval-en-long",
                                     model="whisper-v3:turbo", detail="WER 0.4")]
        ctx = ci_alert.Context(run={"html_url": "https://github.com/x/runs/1", "event": "schedule",
                                    "head_sha": "a" * 40})
        opened = {"state": "open", "labels": [{"name": ci_alert.LABEL}, {"name": "ci-failure:new"}],
                  "body": ci_alert.issue_body("signature", failures, ctx)}
        self.assertEqual(ns.failure_jobs(opened), ["Test Windows HRX (chat)", "Test Linux HRX portable"])
        self.assertEqual(ns.windows_failure(opened), ["Test Windows HRX (chat)"])
        why, _ = self.opt_in(body="Fixes #1800", issues={1800: opened})
        self.assertEqual(why, "its description closes #1800, an open ci-failure issue of Test Windows HRX (chat)")

    def test_read_once(self):
        path = Path(self.tmp.name) / "once.md"
        path.write_text("Fixes #1", encoding="utf-8")
        api = FakeIssues({1: issue()})
        change = ns.Change(self.args(pr_body_file=str(path)), api)
        self.assertEqual(change.opt_in(), change.opt_in())
        # Another gate's jobs read the same issues again from memory.
        self.assertIsNone(change.opt_in(re.compile(r"^Test Linux HRX ")))
        self.assertEqual(api.asked, ["issues/1"])

    def test_the_jobs_asked_about(self):
        hrx = re.compile(r"^Test (Windows (XRT|HRX)|Linux HRX portable)\b")
        failure = {1: issue(jobs=("Test Linux HRX portable",))}
        self.assertIsNone(self.opt_in(body="Fixes #1", issues=failure)[0])
        self.assertEqual(self.opt_in(body="Fixes #1", issues=failure, jobs=hrx)[0],
                         "its description closes #1, an open ci-failure issue of Test Linux HRX portable")
        # The label and an unread pull request opt every gate in.
        self.assertIn("the label run-windows", self.opt_in(labels="run-windows", jobs=hrx)[0])
        self.assertIn("could not read", self.opt_in(jobs=hrx, pr_read="")[0])

    def test_an_unread_pull_request_opts_in(self):
        """A pull request or merge queue entry whose labels and description
        the changes job could not read may carry the label: it opts in,
        before any issue is read. A push has none to read."""
        for event in ("pull_request", "merge_group"):
            for read in ("", "false", "unread"):
                with self.subTest(event=event, read=read):
                    why, api = self.opt_in(body="Fixes #1", issues={1: issue(state="closed")}, event=event,
                                           pr_read=read)
                    self.assertEqual(why, "the changes job could not read its labels and description (its step "
                                          "\"Read the pull request's description\" warns why), so it may carry "
                                          "the label")
                    self.assertEqual(api.asked, [])
            self.assertIsNone(self.opt_in(event=event, pr_read="true")[0])
        self.assertIsNone(self.opt_in(event="push", pr_read="")[0])

    @unittest.skipUnless(BASH and JQ, "needs bash and jq")
    def test_what_a_failed_read_gives_the_scope(self):
        """The description step's own outputs after a failed read (the API,
        the labels, a queue ref that names no pull request) keep both
        Windows jobs through the shared reasons."""
        head = self.change({"src/server/server.cpp": "int serve() { return 8; }\n"})
        for what, event, pull, env in (
                ("the API", "pull_request", None, {}),
                ("labels that do not parse", "pull_request", {"body": "Test models: qwen3:0.6b\n",
                                                              "labels": ["run-windows"]}, {}),
                ("a queue ref that names none", "merge_group", {"body": "", "labels": []},
                 {"PR_NUMBER": "", "QUEUE_REF": "refs/heads/gh-readonly-queue/main/other"})):
            with self.subTest(what=what):
                tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tmp, True)
                res, lines = description_step(tmp, pull, **env)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn("::warning title=", res.stdout)
                outputs = dict(line.split("=", 1) for line in lines)
                self.assertNotIn("read", outputs)
                args = self.args(head, event, labels=outputs.get("labels", ""), pr_body_file=outputs.get("file", ""),
                                 pr_read=outputs.get("read", ""))
                change = ns.Change(args, FakeIssues({}))
                for variant, runtime in (("win-hrx", ns.HRX_RUNTIME), ("win-xrt", ns.XRT_RUNTIME)):
                    why = ns.windows_reasons(change, variant, runtime, frozenset())
                    self.assertTrue((why or "").startswith("it opts in: the changes job could not read"), why)
        # Read: the same change cuts (no reason keeps the jobs).
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        res, lines = description_step(tmp, {"body": "nothing\n", "labels": [{"name": "bug"}]})
        outputs = dict(line.split("=", 1) for line in lines)
        self.assertEqual(outputs.get("read"), "true", res.stdout + res.stderr)
        change = ns.Change(self.args(head, labels=outputs["labels"], pr_body_file=outputs["file"],
                                     pr_read=outputs["read"]), FakeIssues({}))
        self.assertIsNone(ns.windows_reasons(change, "win-hrx", ns.HRX_RUNTIME, frozenset()))


class WindowsXrt(Fixture):
    """The Windows XRT gate (win_xrt_runs, CI_WIN_XRT_GATE): a pull request
    runs Test Windows XRT only for a change that reaches it, and then Test
    Linux XRT stands in for Windows' api model; its merge queue entry, a
    push and every other event run it."""

    def xrt(self, head: str, event: str = "pull_request", api=None, **kw) -> tuple:
        gates = [g for g in ns.GATES if g.variable == "CI_WIN_XRT_GATE"]
        _, results, outputs = self.scope(head, event, gates=gates, api=api, **kw)
        return (outputs["win-xrt-runs"], outputs["lin-xrt-api-extra"]), results[0][1]

    def test_a_pull_request_that_cannot_reach_it(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 30; }\n"})
        got, verdict = self.xrt(head)
        self.assertEqual(got, ("false", "qwen3:0.6b"))
        self.assertTrue(verdict.cut)
        self.assertEqual(verdict.notice,
                         "Windows XRT not run on this pull request: the change reaches no XRT or NPU runtime or "
                         "binary, no code only a Windows XRT package compiles, no Windows build or test CI and no "
                         "Windows XRT job, adds no model and stages no dev-kit file. Its merge queue entry runs it, "
                         "or the push to main if merged around the queue, and the nightly. Test Linux XRT runs the "
                         "api core and os-sensitive cases of qwen3:0.6b, Windows' api model, in its stead. The label "
                         "run-windows and Re-run all jobs (or a push) run it here.")
        # The stand-in only where api runs and no Test models line picks the models.
        for kw, extra in (({"suites": "api,chat"}, "qwen3:0.6b"), ({"suites": "chat,decision"}, ""),
                          ({"test_models_list": "qwen3:4b", "test_models": "qwen3:4b"}, "")):
            with self.subTest(**kw):
                self.assertEqual(self.xrt(head, **kw)[0], ("false", extra))
        # A merge queue entry and a push run it, as does every other event.
        for event, kw in (("merge_group", {}), ("push", {}), ("pull_request", {"same_repo": "false"}),
                          ("schedule", {}), ("workflow_dispatch", {}),
                          ("push", {"ref": "refs/tags/v1", "base": "", "release": "true"}),
                          ("pull_request", {"win_xrt_gate": "off"})):
            with self.subTest(event=event, **kw):
                self.assertEqual(self.xrt(head, event, **kw)[0], ("true", ""))

    def test_what_keeps_it(self):
        server = {"src/server/server.cpp": "int serve() { return 31; }\n"}
        # Outside the repository, which each change checks out anew.
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        body = Path(outside.name) / "fixes.md"
        body.write_text("Fixes #1657\n", encoding="utf-8")
        cases = [("devkit-stage", server, {"devkit_stage": "true"}, "(devkit-stage)"),
                 ("a new model", server, {"new_models": "lfm3:1.7b"}, "(new-models)"),
                 ("no Windows answer", server, {"windows": ""}, "gave no Windows answer"),
                 ("Windows XRT code", server, {"windows": "true", "windows_variants": "win-xrt"}, "(win-xrt)"),
                 ("Windows code", server, {"windows": "true", "windows_variants": ""}, "its variants unknown"),
                 ("the label", server, {"labels": "run-windows"}, "the label run-windows"),
                 ("a Windows failure it fixes", server, {"pr_body_file": str(body)},
                  "closes #1657, an open ci-failure issue of Test Windows XRT")]
        for path in ("src/lib/xrt/qwen3_npu.dll", "src/lib/xrt/libqwen3_npu.so", "src/xclbins/Qwen3/a.xclbin",
                     "src/include/npu_utils/npu_utils_xrt.hpp", "src/include/buffer.hpp",
                     "src/include/device_runtime.hpp", "src/common/npu_device.cpp",
                     "flm-dev-kit/FLM_DLL/cmake/flm_xrt_win.cmake"):
            cases.append((path, {path: "changed\n"}, {}, "reaches the XRT runtime"))
        for path in (".github/workflows/win-build.yml", ".github/actions/win-msi/action.yml",
                     ".github/actions/npu-test/action.yml", ".github/windows-deps/x.txt"):
            cases.append((path, {path: "changed\n"}, {}, "is Windows build or test CI"))
        for job, old, new in (("test-win-xrt", "          asr-expected-key: windows\n",
                               "          asr-expected-key: windows2\n"),
                              ("build-win-xrt", "      # The MSI is msi-win-xrt's, so the jobs that need this one do "
                                                "not wait for it.\n      msi: false\n",
                               "      # The MSI is msi-win-xrt's, so the jobs that need this one do not wait "
                               "for it.\n      msi: true\n"),
                              ("msi-win-xrt", "    name: Windows XRT MSI\n", "    name: Windows XRT installer\n")):
            cases.append((f"{job} changed", {changes.BUILD_AND_TEST: edit(self.workflow, old, new)}, {},
                          f"job {job} changed"))
        api = FakeIssues({1657: issue()})
        for what, files, kw, words in cases:
            with self.subTest(what=what):
                got, verdict = self.xrt(self.change(files), api=api, **kw)
                self.assertEqual(got, ("true", ""), verdict.why)
                self.assertIn(words, verdict.why)
        # What reaches Windows HRX alone does not keep Windows XRT.
        for what, files, kw in (("an HRX engine", {"src/lib/hrx/libqwen3_npu.so": "x\n"}, {}),
                                ("Windows HRX code", server, {"windows": "true", "windows_variants": "win-hrx"}),
                                ("its HRX twin's job", {changes.BUILD_AND_TEST: edit(
                                    self.workflow, "          asr-expected-key: windows-hrx\n",
                                    "          asr-expected-key: windows-hrx2\n")}, {}),
                                ("a closed issue", server, {"pr_body_file": str(body)})):
            with self.subTest(what=what):
                closed = FakeIssues({1657: issue(state="closed")})
                self.assertEqual(self.xrt(self.change(files), api=closed, **kw)[0][0], "false")

    def test_the_api_stand_in(self):
        sys.path.insert(0, str(REPO / ".github/script"))
        from npu_test.plan import API_PR_BY_OS
        self.assertEqual([m for m in API_PR_BY_OS["windows"] if m not in API_PR_BY_OS["linux"]], ["qwen3:0.6b"])
        wf = tmq.read(WORKFLOW)
        step = tmq.step(tmq.job(wf, "test-lin-xrt-portable"), "Test")
        extra, sensitive = tmq.value(step, "api-extra-core", 10), tmq.value(step, "sensitive", 10)
        for part, value, want_extra, want_sensitive in (("rest", "qwen3:0.6b", "qwen3:0.6b", "os"),
                                                        ("chat", "qwen3:0.6b", "", ""), ("rest", "", "", ""),
                                                        ("chat", "", "", "")):
            with self.subTest(part=part, value=value):
                ctx = tmq.context("pull_request", outputs={"lin-xrt-api-extra": value})
                ctx["matrix"] = {"part": part}
                self.assertEqual(tmq.text(tmq.render(extra, ctx)), want_extra)
                self.assertEqual(tmq.text(tmq.render(sensitive, ctx)), want_sensitive)
        # Windows XRT's own nightly api extra is unchanged.
        win = tmq.step(tmq.job(wf, "test-win-xrt"), "Test")
        self.assertIn("api-extra-core: ${{ github.event_name == 'schedule' && matrix.part == 'rest' && "
                      "needs.changes.outputs.nightly-api-extra-core || '' }}", win)

    def test_the_job_condition(self):
        """test-win-xrt's last clause: skipped on win-xrt-runs "false" on a
        pull request alone, unless staged or CI_WIN_XRT_GATE "off" (a
        release is a push or a dispatch); as before on every other event and
        with any other value."""
        wf = tmq.read(WORKFLOW)
        cond = tmq.value(tmq.job(wf, "test-win-xrt"), "if", 4)
        for event in tmq.EVENTS:
            for runs in ("false", "true", ""):
                for staged in (False, True):
                    for switch in (None, "on", "off", "Off"):
                        with self.subTest(event=event, runs=runs, staged=staged, switch=switch):
                            ctx = tmq.context(event, outputs={"win-xrt-runs": runs},
                                              variables={} if switch is None else {"CI_WIN_XRT_GATE": switch})
                            if staged:
                                ctx["needs"]["devkit-stage"] = {"result": "success", "outputs": {"staged": "true"}}
                            before = dict(ctx, needs={**ctx["needs"], "changes": {
                                "result": "success", "outputs": {**ctx["needs"]["changes"]["outputs"],
                                                                 "win-xrt-runs": ""}}})
                            skip = (runs == "false" and event == "pull_request" and not staged
                                    and (switch or "").lower() != "off")
                            self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)),
                                             tmq.truthy(tmq.evaluate(cond, before)) and not skip)
        for jid in ("build-win-xrt", "msi-win-xrt"):
            self.assertNotIn("win-xrt-runs", tmq.job(wf, jid))


class WindowsSignal(Fixture):
    """The manifest selector's Windows answer: none (it failed, or did not
    run) keeps every Windows job; "true" keeps the variants it names, every
    one when it names none."""

    def test_the_answer(self):
        for windows, variants, want in (("", "", {"win-xrt", "win-hrx"}), ("x", "", {"win-xrt", "win-hrx"}),
                                        ("false", "", set()), ("false", "win-xrt", set()),
                                        ("true", "", {"win-xrt", "win-hrx"}),
                                        ("true", "win-xrt", {"win-xrt"}), ("true", "win-hrx", {"win-hrx"}),
                                        ("true", "win-hrx,win-xrt", {"win-xrt", "win-hrx"})):
            with self.subTest(windows=windows, variants=variants):
                change = ns.Change(self.args(windows=windows, windows_variants=variants))
                self.assertEqual({v for v in ("win-xrt", "win-hrx") if change.windows(v)}, want)
        self.assertIn("gave no Windows answer", ns.Change(self.args(windows="")).windows("win-hrx"))


HRX_CMAKE = """cmake_minimum_required(VERSION 3.20)
project(flm)
add_executable(flm main.cpp)
if(FLM_USE_HRX)
  find_package(hrx CONFIG REQUIRED)
  target_link_libraries(flm PRIVATE hrx::hrx)
else()
  target_link_libraries(flm PRIVATE xrt_coreutil)
endif()
if(MSVC AND FLM_USE_HRX)
  set_target_properties(hrx::hrx PROPERTIES MAP_IMPORTED_CONFIG_RELEASE Release)
endif()
"""


class WindowsHrx(Fixture):
    """The Windows HRX gate (win_hrx_runs, CI_WIN_HRX_GATE): Test Windows
    HRX runs on a pull request, a merge queue entry and a push to main only
    for a change that reaches it."""

    TREE = {"src/CMakeLists.txt": HRX_CMAKE, "src/common/npu_device.cpp": "int dev;\n"}

    def runs(self, head: str, event: str = "pull_request", **kw) -> tuple:
        gates = [g for g in ns.GATES if g.title == "Test Windows HRX"]
        _, results, outputs = self.scope(head, event, gates=gates, **kw)
        return outputs["win-hrx-runs"], results[0][1]

    def test_a_change_that_cannot_reach_it(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 10; }\n"})
        for event in ("pull_request", "merge_group", "push"):
            with self.subTest(event=event):
                value, verdict = self.runs(head, event)
                self.assertEqual(value, "false")
                self.assertTrue(verdict.cut)
                self.assertTrue(verdict.notice.startswith("Windows HRX not run: the change reaches no HRX or NPU "
                                                          "runtime or binary"))
                self.assertIn("The nightly runs it.", verdict.notice)
                self.assertEqual("The label run-windows and Re-run all jobs run it here." in verdict.notice,
                                 event != "push")
        # The common rule: every other run keeps it.
        for event, kw in (("pull_request", {"same_repo": "false"}), ("schedule", {}), ("workflow_dispatch", {}),
                          ("push", {"ref": "refs/tags/v1", "base": "", "release": "true"})):
            with self.subTest(event=event, **kw):
                self.assertEqual(self.runs(head, event, **kw)[0], "true")
        # The switch.
        self.assertEqual(self.runs(head, win_hrx_gate="off")[0], "true")

    def test_what_keeps_it(self):
        server = {"src/server/server.cpp": "int serve() { return 11; }\n"}
        cases = [("devkit-stage", server, {"devkit_stage": "true"}, "(devkit-stage)"),
                 ("a new model", server, {"new_models": "qwen3:0.6b"}, "adds or republishes qwen3:0.6b"),
                 ("no Windows answer", server, {"windows": ""}, "gave no Windows answer"),
                 ("Windows code", server, {"windows": "true", "windows_variants": ""}, "only a Windows package"),
                 ("Windows HRX code", server, {"windows": "true", "windows_variants": "win-hrx"},
                  "only a Windows package compiles (win-hrx)"),
                 ("both", server, {"windows": "true", "windows_variants": "win-hrx,win-xrt"}, "(win-hrx, win-xrt)"),
                 ("the label", server, {"labels": "run-windows"}, "the label run-windows")]
        for path in ("hrx-integration/hrx.pin", "src/lib/hrx/libqwen3_npu.so", "src/xclbins/Qwen3/a.xclbin",
                     "src/include/hrx_cpp/hrx_cpp.hpp", "src/include/npu_utils/instr_utils/npu_cmd.hpp",
                     "src/include/buffer.hpp", "src/include/device_runtime.hpp", "src/common/npu_device.cpp",
                     "flm-dev-kit/FLM_DLL/cmake/flm_hrx.cmake", "flm-dev-kit/FLM_DLL/hrx.mk",
                     "flm-dev-kit/FLM_DLL/include/hrx_cpp/hrx.hpp"):
            cases.append((path, {path: "changed\n"}, {}, "reaches the HRX runtime"))
        for path in (".github/workflows/win-build.yml", ".github/actions/win-build/action.yml",
                     ".github/actions/win-msi/action.yml", ".github/actions/install-package/action.yml",
                     ".github/actions/npu-test/action.yml", ".github/windows-deps/curl.txt",
                     ".github/script/ci/setup_windows_deps.ps1",
                     ".github/script/npu_test/assets/asr_eval/expected.json"):
            cases.append((path, {path: "changed\n"}, {}, "is Windows build or test CI"))
        cases += [
            ("an HRX-only CMake line", {"src/CMakeLists.txt": edit(HRX_CMAKE, "find_package(hrx CONFIG",
                                                                   "find_package(hrx 2 CONFIG")}, {},
             "src/CMakeLists.txt:old:5 is code only an HRX package compiles (rule X)"),
            ("MSVC's HRX line", {"src/CMakeLists.txt": edit(HRX_CMAKE, "Release)", "RelWithDebInfo)")}, {},
             "src/CMakeLists.txt:old:11 is code only an HRX package compiles (rule X)"),
            ("an HRX condition", {"src/CMakeLists.txt": edit(HRX_CMAKE, "if(FLM_USE_HRX)\n", "if(NOT FLM_USE_HRX)\n")},
             {}, "src/CMakeLists.txt: an edited condition moves code into or out of what only an HRX package "
                 "compiles (old:5->new:5"),
            ("its test job", {changes.BUILD_AND_TEST: edit(self.workflow, "          asr-expected-key: windows-hrx\n",
                                                           "          asr-expected-key: windows-hrx2\n")}, {},
             "job test-win-hrx changed"),
            ("its build", {changes.BUILD_AND_TEST: edit(self.workflow, "      variants: HRX\n      msi: false\n",
                                                        "      variants: HRX\n      msi: true\n")}, {},
             "job build-win-hrx changed"),
            ("a step it aliases", {changes.BUILD_AND_TEST: edit(
                self.workflow, "              Write-Host \"Clearing the workspace failed, trying again:",
                "              Write-Host \"Clearing the workspace failed; trying again:")}, {},
             "job test-win-hrx changed"),
        ]
        for what, files, kw, words in cases:
            with self.subTest(what=what):
                value, verdict = self.runs(self.change(files), **kw)
                self.assertEqual(value, "true", verdict.why)
                self.assertFalse(verdict.cut)
                self.assertIn(words, verdict.why)
        # The selector's Windows code of Windows XRT alone, a shared or
        # XRT-only CMake line, and Windows XRT's own job leave it out.
        for what, files, kw in (
                ("Windows XRT code", server, {"windows": "true", "windows_variants": "win-xrt"}),
                ("a shared CMake line", {"src/CMakeLists.txt": edit(HRX_CMAKE, "add_executable(flm main.cpp)",
                                                                    "add_executable(flm main.cpp util.cpp)")}, {}),
                ("an XRT-only CMake line", {"src/CMakeLists.txt": edit(HRX_CMAKE, "xrt_coreutil", "xrt_core")}, {}),
                ("Windows XRT's job", {changes.BUILD_AND_TEST: edit(
                    self.workflow, "          asr-expected-key: windows\n", "          asr-expected-key: windows2\n")},
                 {})):
            with self.subTest(what=what):
                value, verdict = self.runs(self.change(files), **kw)
                self.assertEqual(value, "false", verdict.why)

    def test_an_unreadable_diff_keeps_it(self):
        head = self.change({"src/CMakeLists.txt": edit(HRX_CMAKE, "add_executable(flm main.cpp)",
                                                       "add_executable(flm main.cpp x.cpp)")})
        with mock.patch.object(changes.Git, "blobs", return_value=None):
            value, verdict = self.runs(head)
        self.assertEqual(value, "true")
        self.assertIn("git cannot give the changed lines of the code files", verdict.why)
        with mock.patch.object(changes.Git, "raw_diff", return_value=None):
            self.assertEqual(self.runs(head)[0], "true")

    def test_the_hrx_only_lines(self):
        import platform_hunks as ph
        diff = ("diff --git a/src/a.cpp b/src/a.cpp\n--- a/src/a.cpp\n+++ b/src/a.cpp\n"
                "@@ -3 +3 @@\n-  return 1;\n+  return 2;\n")
        old = "#if FLM_USE_HRX\nint f() {\n  return 1;\n}\n#endif\n"
        texts = {"base": old, "head": old.replace("return 1", "return 2")}
        hits = ph.hrx_only_hits(diff, lambda side, path: texts[side])
        self.assertEqual([(h.path, h.rule, h.variants, h.where) for h in hits],
                         [("src/a.cpp", "X", frozenset({"lin-hrx", "win-hrx"}), "old:3")])
        # The XRT branch, Windows XRT code and shared code are not.
        for code in ("#if !FLM_USE_HRX\nint f() {\n  return 1;\n}\n#endif\n",
                     "#if defined(_WIN32) && !FLM_USE_HRX\nint f() {\n  return 1;\n}\n#endif\n",
                     "#ifdef SOMETHING\nint f() {\n  return 1;\n}\n#endif\n"):
            with self.subTest(code=code.splitlines()[0]):
                texts = {"base": code, "head": code.replace("return 1", "return 2")}
                self.assertEqual(ph.hrx_only_hits(diff, lambda side, path: texts[side]), [])
        # Windows HRX alone is.
        code = "#if defined(_WIN32) && FLM_USE_HRX\nint f() {\n  return 1;\n}\n#endif\n"
        texts = {"base": code, "head": code.replace("return 1", "return 2")}
        self.assertEqual([h.variants for h in ph.hrx_only_hits(diff, lambda side, path: texts[side])],
                         [frozenset({"win-hrx"})])
        # A side git cannot give is unknown (U); a file of another kind is not read.
        self.assertEqual([h.rule for h in ph.hrx_only_hits(diff, lambda side, path: None)], ["U"])
        other = diff.replace("src/a.cpp", "docs/a.md")
        self.assertEqual(ph.hrx_only_hits(other, lambda side, path: texts[side]), [])
        self.assertTrue(ph.hrx_only(frozenset({"win-hrx"})))
        self.assertFalse(ph.hrx_only(frozenset({"win-hrx", "win-xrt"})))
        self.assertFalse(ph.hrx_only(frozenset()))

    def test_the_real_cmake(self):
        # The FLM_USE_HRX regions the gate keeps Windows HRX for are where
        # the gate expects them: src/CMakeLists.txt's hrx package and the
        # MSVC configuration of its imported target.
        import platform_hunks as ph
        lines = (REPO / "src/CMakeLists.txt").read_text(encoding="utf-8").splitlines()
        for words in ("find_package(hrx CONFIG REQUIRED)", 'set(_flm_rt_dep_dir "$<TARGET_FILE_DIR:hrx::hrx>")'):
            with self.subTest(words=words):
                at = next(i for i, l in enumerate(lines, 1) if words in l)
                self.assertTrue(ph.hrx_only(ph.regions("src/CMakeLists.txt", lines).at(at)))

    def test_the_job_condition(self):
        """test-win-hrx's last clause: skipped on win-hrx-runs "false" on a
        pull request, a merge queue entry or a push to main, unless staged,
        a release or CI_WIN_HRX_GATE "off"; as before on every other event
        and with any other value (an old changes job's empty one)."""
        wf = tmq.read(WORKFLOW)
        cond = tmq.value(tmq.job(wf, "test-win-hrx"), "if", 4)
        for event in tmq.EVENTS:
            for runs in ("false", "true", ""):
                for staged in (False, True):
                    for release in (False, True):
                        for switch in (None, "on", "off", "OFF"):
                            with self.subTest(event=event, runs=runs, staged=staged, release=release, switch=switch):
                                ctx = tmq.context(event, outputs={"win-hrx-runs": runs, "hrx-suites": "chat"},
                                                  variables={} if switch is None else {"CI_WIN_HRX_GATE": switch})
                                ctx["inputs"] = {"release": release}
                                if staged:
                                    ctx["needs"]["devkit-stage"] = {"result": "success",
                                                                    "outputs": {"staged": "true"}}
                                before = dict(ctx, needs={**ctx["needs"], "changes": {
                                    "result": "success", "outputs": {**ctx["needs"]["changes"]["outputs"],
                                                                     "win-hrx-runs": ""}}})
                                gated = event in ("pull_request", "merge_group", "push")
                                skip = (runs == "false" and gated and not staged and not release
                                        and (switch or "").lower() != "off")
                                self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)),
                                                 tmq.truthy(tmq.evaluate(cond, before)) and not skip)
        self.assertTrue(tmq.runs(wf, "test-win-hrx", tmq.context("pull_request")))
        # build-win-hrx is not gated.
        self.assertNotIn("win-hrx-runs", tmq.job(wf, "build-win-hrx"))


class FailsOpen(Fixture):
    """A gate's error leaves its outputs empty (its jobs run); the step's
    never fails the job."""

    def test_a_gate_that_fails(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 6; }\n"})
        gates = [probe(raises=ValueError("bad")), probe({"source-tests": "false"})]
        _, results, outputs = self.scope(head, gates=gates)
        self.assertEqual(results[0][1].outputs, {"win-hrx-runs": ""})
        self.assertEqual(results[0][1].error, "ValueError('bad')")
        self.assertIn("the gate failed", results[0][1].why)
        self.assertEqual((outputs["win-hrx-runs"], outputs["source-tests"]), ("", "false"))

    def test_the_step_never_fails(self):
        out = io.StringIO()
        with mock.patch.object(ns, "Change", side_effect=RuntimeError("no git")), contextlib.redirect_stdout(out):
            self.assertEqual(ns.main(["--event", "pull_request", "--base", self.base]), 0)
        self.assertIn("::warning title=NPU scope::the NPU scope failed (RuntimeError('no git'))", out.getvalue())


def part(name: str, conclusion: str = "success", ran: bool = True) -> dict:
    """A test job as the jobs API lists it, its Test step run or skipped."""
    return {"name": name, "conclusion": conclusion,
            "steps": [{"name": "Set up job", "conclusion": "success"},
                      {"name": "Test", "conclusion": conclusion if ran else "skipped"}]}


# A pull request's run that tested it on the NPU: every part passed, Test
# Windows XRT's two among them, after its changes job (CHANGES_JOB, which
# uploads its selection record: RecordApi's, made at RECORD_MADE).
CHANGES_STARTED = "2026-12-20T10:00:05Z"
RECORD_MADE = "2026-12-20T10:00:30Z"
PR_TESTED = [{"name": ns.CHANGES_JOB, "conclusion": "success", "started_at": CHANGES_STARTED,
              "completed_at": "2026-12-20T10:00:40Z"},
             part("Test Linux XRT portable"), part("Test Linux XRT portable (chat)"), part("Test Windows XRT"),
             part("Test Windows XRT (chat)"), part("Test Linux HRX portable"), part("Test Linux HRX portable (chat)"),
             part("Test Windows HRX"), part("Test Windows HRX (chat)"), part("Test Linux models-from-source portable"),
             part("Test Windows models-from-source"), {"name": "summary", "conclusion": "success"}]
# A run that tested nothing on the NPU and passed (a draft's: npu-gate held
# every NPU job; a verified swap commit's), its skipped matrix jobs listed
# under their name's template.
NO_NPU = [{"name": "Test Linux XRT portable${{ (((matrix.part == 'chat') && ' (chat)') || '') }}",
           "conclusion": "skipped", "steps": []},
          {"name": "Test Windows models-from-source", "conclusion": "skipped", "steps": []},
          {"name": "npu-gate", "conclusion": "success"}, {"name": "summary", "conclusion": "success"}]
# The scope's outputs that cut nothing (no gate ran before it).
UNCUT = {k: ns.OUTPUTS[k] for k in ns.QUEUE_OUTPUTS}


def staged_run(jobs: list, pending: str = "failure") -> list:
    """A staging run's jobs: its summary failed at the swap-pending step
    (pending "failure"), as until its swap, or passed."""
    steps = [{"name": "Verdict", "conclusion": "success"}, {"name": "Gate and verdict", "conclusion": "success"},
             {"name": ns.PENDING_STEP, "conclusion": pending}]
    return [j for j in jobs if j["name"] != "summary"] + [
        {"name": "summary", "conclusion": "success" if pending == "skipped" else "failure", "steps": steps}]


class RecordApi(tnj.FakeApi):
    """test_npu_judge's FakeApi (the pull request, its runs, their jobs)
    with the reads of a run's selection record as push_carry.py makes them
    (its Api's): a run's artifacts and an artifact's download.
    add_record(run, selection) uploads a run's npu-scope report holding
    that selection (or bytes, the zip itself), made at RECORD_MADE (while
    PR_TESTED's changes job ran) unless created_at says otherwise, add()
    any artifact; status answers a run's artifacts with an HTTP error, as
    push_carry.Api raises it. Each read is in calls, by the API's path."""

    def __init__(self, *args, issues: dict = None, **kw):
        super().__init__(*args, **kw)
        self.uploads: dict = {}
        self.zips: dict = {}
        # The issues a description closes (the opt-in), by number.
        self.issues = dict(issues or {})

    def answer(self, path: str, params: dict) -> tuple:
        m = re.fullmatch(r"issues/([0-9]+)", path)
        if m and int(m.group(1)) in self.issues:
            self.calls.append((path, dict(params)))
            return 200, self.issues[int(m.group(1))]
        return super().answer(path, params)

    def add(self, run_id: int, name: str, data: bytes, **fields) -> None:
        aid = len(self.zips) + 1
        self.zips[aid] = data
        self.uploads.setdefault(str(run_id), []).append(
            {"id": aid, "name": name, "size_in_bytes": len(data), "expired": False, **fields})

    def add_record(self, run_id: int, selection, **fields) -> None:
        data = selection if isinstance(selection, bytes) else tds.zip_of(
            {"report.json": json.dumps({"event": "pull_request", "selection": selection}).encode()})
        self.add(run_id, "npu-scope", data, **{"created_at": RECORD_MADE, **fields})

    def artifacts(self, run_id):
        path = f"actions/runs/{run_id}/artifacts"
        self.calls.append((path, {}))
        if path in self.status:
            raise ds.SwapError(f"GitHub API {path}: HTTP {self.status[path]}")
        return list(self.uploads.get(str(run_id), []))

    def download_artifact(self, artifact_id, dest, limit):
        self.calls.append((f"actions/artifacts/{artifact_id}/zip", {}))
        Path(dest).write_bytes(self.zips[artifact_id])


# The selection record the default pull request's run (77) uploads: the one
# its merge queue entry makes before the scope's cuts (SAME), as that run
# would have made it with the entry's selection.
SAME = "same"


def pr_record(args, outputs: dict, opt_in: str = "", **values) -> dict:
    """The selection record of a pull request's run that selected what the
    entry selects (npu_scope.py selection_record of the entry's arguments
    and the gates' outputs), with the opt-in and output values given."""
    record = ns.selection_record(args, dict(outputs))
    record.update({"event": "pull_request", "opt-in": opt_in})
    record["outputs"].update({k.replace("_", "-"): v for k, v in values.items()})
    return record


class QueueScope(Fixture):
    """The merge queue's scope (queue_scope, CI_MQ_SCOPE): on a merge queue
    entry, after the gates, the chat suite alone where the selection holds
    chat, no models-from-source test and no Linux hammer, each only where
    the pull request's run that tested it on the NPU (tested_run: its
    newest on its head, or the run its verified swap commit names) passed
    what it leaves out and its selection record holds the entry's
    selection of it; no such run, no cut, and no record that holds it, no
    cut and a notice that says why (the API: test_npu_judge's FakeApi, with
    the record's reads, RecordApi). Each guard keeps what the gates
    wrote."""

    QUEUE = dict(event="merge_group", suites="all", hrx_suites="chat,prefix_cache,asr", source="true",
                 queue_ref=tmq.QUEUE_REF, npu_judge="true")

    def entry(self, head: str = "", jobs=None, attempt: int = 1, status=None, gates=(), api=None, record=SAME,
              record_run: int = 77, pr: dict = None, **kw) -> tuple:
        """(the verdict, the outputs, the API's calls) of the scope on a
        merge queue entry whose pull request's newest run (77) has jobs, or
        on api's runs. That run's (record_run's) selection record: record,
        or by default (SAME) the entry's own as that run would have made
        it, pr's values over it ({"opt-in": ...} and outputs, by name);
        None uploads none."""
        api = api or RecordApi([tnj.pr_run(77, "2026-12-20T10:00:00Z", attempt=attempt)],
                               {77: PR_TESTED if jobs is None else jobs}, status=status)
        args = self.args(head or self.code, **{**self.QUEUE, **kw})
        change = ns.Change(args, api)
        why_not, _, outputs = ns.run_gates(args, change, list(gates))
        if isinstance(api, RecordApi) and record is not None and not any(
                a["name"] == "npu-scope" for a in api.uploads.get(str(record_run), [])):
            if record == SAME:
                values = dict(pr or {})
                record = pr_record(args, outputs, values.pop("opt-in", ""), **values)
            api.add_record(record_run, record)
        return ns.queue_scope(args, change, why_not, outputs), outputs, api.calls

    def setUp(self):
        self.code = self.change({"src/server/server.cpp": "int serve() { return 9; }\n"})

    def test_an_entry_runs_chat_alone(self):
        v, outputs, calls = self.entry()
        self.assertTrue(v.cut)
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS},
                         {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat",
                          "source-tests": "false", "lin-xrt-hammer": "off", "lin-hrx-hammer": "off"})
        self.assertEqual(v.outputs, {k: outputs[k] for k in ns.QUEUE_OUTPUTS})
        # One notice per cut, each saying that the pull request's run tested
        # it and how to run it here again.
        self.assertEqual(len(v.notices), 5)
        for notice in v.notices:
            self.assertIn("pull request #1432", notice)
            self.assertIn('CI_MQ_SCOPE "pr" (a repository variable) runs it here again.', notice)
        self.assertIn("Test Linux XRT portable runs the chat suite alone", v.notices[0])
        self.assertIn("The HRX jobs run the chat suite alone", v.notices[1])
        self.assertIn('CI_HRX_REST "always" does not undo this here', v.notices[1])
        self.assertIn("Test Windows XRT runs the chat suite alone in this merge queue entry: pull request #1432's run "
                      "77 passed both its parts", v.notices[2])
        self.assertIn("Models-from-source tests not run", v.notices[3])
        self.assertIn("No Linux pressure hammer in this merge queue entry (Test Linux XRT portable (chat) and Test "
                      "Linux HRX portable (chat))", v.notices[4])
        self.assertIn("Test Windows XRT (chat) still hammers here", v.notices[4])
        # The pull request's newest run on its head and its selection
        # record (its npu-scope artifact), each read once.
        self.assertEqual([c[0] for c in calls], ["pulls/1432", "actions/workflows/build-and-test.yml/runs",
                                                  "actions/runs/77/jobs", "actions/runs/77/artifacts",
                                                  "actions/artifacts/1/zip"])
        self.assertNotIn("selection record", v.why)

    def test_only_on_a_merge_queue_entry(self):
        for event in ("pull_request", "push", "schedule"):
            with self.subTest(event=event):
                v, outputs, calls = self.entry(event=event)
                self.assertIsNone(v)
                self.assertEqual({k: outputs[k] for k in ("lin-xrt-suites", "lin-xrt-hammer", "lin-hrx-hammer")},
                                 {"lin-xrt-suites": "", "lin-xrt-hammer": "", "lin-hrx-hammer": ""})
                self.assertEqual(calls, [])

    def test_what_keeps_the_pull_requests_selection(self):
        decider = self.change({"src/server/server.cpp": "int serve() { return 8; }\n",
                               ".github/script/ci/npu_scope.py": "# changed\n"})
        for name, kw in (("CI_MQ_SCOPE pr", {"mq_scope": "pr"}), ("CI_MQ_SCOPE PR", {"mq_scope": "PR"}),
                         ("main's copy judged no NPU test", {"npu_judge": "false"}),
                         ("a release", {"release": "true"}), ("the decider rule", {"head": decider}),
                         ("no changed file", {"head": self.base})):
            with self.subTest(name):
                v, outputs, calls = self.entry(**kw)
                self.assertFalse(v.cut, v.why)
                self.assertEqual(v.notices, [])
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS},
                                 {k: ns.OUTPUTS[k] for k in ns.QUEUE_OUTPUTS})
                self.assertEqual(calls, [])
        # Any other value of the switch is its default.
        for value in ("", "chat", "on", "Chat"):
            with self.subTest(value=value):
                self.assertTrue(self.entry(mq_scope=value)[0].cut)

    def test_it_narrows_never_replaces(self):
        """A selection without chat keeps its suites (5 of 60 entries of
        12-15..25: #1468, #1473, #1478, #1621, #1623), and one that is chat
        already has nothing to cut."""
        v, outputs, _ = self.entry(suites="api,asr", hrx_suites="asr", source="false")
        self.assertEqual({k: outputs[k] for k in ("lin-xrt-suites", "hrx-suites", "win-xrt-suites")},
                         {"lin-xrt-suites": "", "hrx-suites": "", "win-xrt-suites": ""})
        # No chat part runs, so no hammer to leave out either.
        self.assertEqual((outputs["lin-xrt-hammer"], outputs["lin-hrx-hammer"]), ("", ""))
        self.assertFalse(v.cut)
        v, outputs, _ = self.entry(suites="chat", hrx_suites="chat", source="false")
        self.assertEqual({k: outputs[k] for k in ("lin-xrt-suites", "hrx-suites", "win-xrt-suites")},
                         {"lin-xrt-suites": "", "hrx-suites": "", "win-xrt-suites": ""})
        self.assertEqual((outputs["lin-xrt-hammer"], outputs["lin-hrx-hammer"]), ("off", "off"))
        self.assertEqual(len(v.notices), 1)
        # A list with chat narrows to chat.
        _, outputs, _ = self.entry(suites="chat,api", hrx_suites="chat,asr")
        self.assertEqual((outputs["lin-xrt-suites"], outputs["hrx-suites"], outputs["win-xrt-suites"]),
                         ("chat", "chat", "chat"))

    def test_after_the_gates(self):
        """It reads what the gates wrote: the HRX rest gate's chat and its
        narrower Windows XRT suites (narrowed further when the pull
        request's run passed Windows XRT, kept when not), the models-from-
        source gate's cut, the Windows HRX gate's skip; and CI_HRX_REST
        "always" does not undo it."""
        gates = [ns.GATES[i] for i, g in enumerate(ns.GATES) if g.variable == "CI_HRX_REST"]
        v, outputs, _ = self.entry(gates=gates)
        self.assertEqual((outputs["hrx-suites"], outputs["win-xrt-suites"]), ("chat", "chat"))
        self.assertNotIn("HRX jobs run the chat suite alone", " ".join(v.notices))
        _, outputs, _ = self.entry(gates=gates, jobs=[j for j in PR_TESTED if j["name"] != "Test Windows XRT"])
        self.assertEqual((outputs["hrx-suites"], outputs["win-xrt-suites"]), ("chat", ns.WIN_XRT_CHAT_SUITES))
        v, outputs, _ = self.entry(gates=gates, hrx_rest="always")
        self.assertEqual((outputs["hrx-suites"], outputs["win-xrt-suites"]), ("chat", "chat"))
        self.assertIn("The HRX jobs run the chat suite alone", " ".join(v.notices))
        # The models-from-source gate's cut stands, and is not the scope's.
        for value in ("false", "true"):
            with self.subTest(source_tests=value):
                v, outputs, _ = self.entry(gates=[probe({"source-tests": value})])
                self.assertEqual(outputs["source-tests"], "false")
                self.assertEqual(any("Models-from-source" in n for n in v.notices), value == "true")
        # Windows HRX not run here: Linux HRX keeps the entry's HRX hammer.
        v, outputs, _ = self.entry(gates=[probe({"win-hrx-runs": "false"})])
        self.assertEqual((outputs["lin-xrt-hammer"], outputs["lin-hrx-hammer"]), ("off", ""))
        self.assertIn("Test Linux HRX portable runs the chat suite alone", v.notices[1])
        self.assertIn("No Linux pressure hammer in this merge queue entry (Test Linux XRT portable (chat)):", v.notices[-1])
        self.assertIn("Test Linux HRX portable keeps its pressure hammer: Test Windows HRX does not run here", v.why)

    def test_windows_xrt_only_on_what_the_pull_requests_run_shows(self):
        before_split = [j for j in PR_TESTED if "Windows XRT" not in j["name"]] + [part("Test Windows XRT")]
        for name, jobs, needle in (
                ("its Windows XRT gated (the Windows XRT gate)",
                 [j for j in PR_TESTED if "Windows XRT" not in j["name"]], "no Test Windows XRT job"),
                ("a part that failed", [part(j["name"], "failure") if j["name"] == "Test Windows XRT" else j
                                        for j in PR_TESTED], "Test Windows XRT failure"),
                ("a part with nothing to run", [part(j["name"], ran=False) if j["name"] == "Test Windows XRT" else j
                                                for j in PR_TESTED], "Test Windows XRT success"),
                ("a skipped part", [dict(j, conclusion="skipped", steps=[]) if j["name"] == "Test Windows XRT (chat)"
                                    else j for j in PR_TESTED], "Test Windows XRT (chat) skipped"),
                ("a run from before the part split", before_split, "no Test Windows XRT (chat) job")):
            with self.subTest(name):
                v, outputs, _ = self.entry(jobs=jobs)
                self.assertEqual(outputs["win-xrt-suites"], "")
                self.assertIn("Test Windows XRT keeps its suites: run 77 did not pass both its parts", v.why)
                self.assertIn(needle, v.why)
                # The cuts whose parts that run passed stand.
                self.assertEqual((outputs["lin-xrt-suites"], outputs["hrx-suites"], outputs["source-tests"]),
                                 ("chat", "chat", "false"))

    def test_nothing_without_a_run_that_tested_it(self):
        """No run of the pull request is known to have tested it on the
        NPU, so nothing is left to one: the read fails anywhere, its newest
        run on its head is a draft's (npu-gate held every NPU job while the
        run that marking it ready started is still in progress), had
        nothing to test, did not pass, or none completed. Every gate's
        output stands, and no notice says a run tested what it did not."""
        draft = [tnj.pr_run(78, "2026-12-20T11:00:00Z", status="in_progress"),
                 tnj.pr_run(77, "2026-12-20T10:00:00Z")]
        failed = [j for j in PR_TESTED if j["name"] != "summary"] + [{"name": "summary", "conclusion": "failure"}]
        for name, api, needle in (
                ("the pull request unreadable", tnj.FakeApi([], status={"pulls/1432": 502}),
                 "GitHub API pulls/1432: HTTP 502"),
                ("its runs unreadable", tnj.FakeApi([], status={"actions/workflows/build-and-test.yml/runs": 502}),
                 "HTTP 502"),
                ("its jobs unreadable", tnj.FakeApi([tnj.pr_run(77, "2026-12-20T10:00:00Z")], {77: PR_TESTED},
                                                    status={"actions/runs/77/jobs": 502}),
                 "GitHub API actions/runs/77/jobs: HTTP 502"),
                ("a draft's run, the ready one running", tnj.FakeApi(draft, {77: NO_NPU}),
                 "run 77, the newest completed one on pull request #1432's head cccccccccc, ran no NPU test job and "
                 "its head is no swap commit: a draft's run"),
                ("a summary that failed", tnj.FakeApi([tnj.pr_run(77, "2026-12-20T10:00:00Z")], {77: failed}),
                 "did not pass its summary job (failure)"),
                ("no summary listed", tnj.FakeApi([tnj.pr_run(77, "2026-12-20T10:00:00Z")],
                                                  {77: PR_TESTED[:-1]}), "did not pass its summary job (not listed)"),
                ("no completed run", tnj.FakeApi([tnj.pr_run(77, "2026-12-20T10:00:00Z", status="in_progress")]),
                 "no completed pull_request run"),
                ("a re-run in progress", tnj.FakeApi([tnj.pr_run(77, "2026-12-20T10:00:00Z", status="in_progress",
                                                                 attempt=2)]), "is being re-run")):
            with self.subTest(name):
                v, outputs, _ = self.entry(api=api)
                self.assertFalse(v.cut)
                self.assertEqual(v.notices, [])
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, UNCUT)
                self.assertIn("it cuts nothing: no run of pull request #1432 is known to have tested it on the NPU",
                              v.why)
                self.assertIn(needle, v.why)
        # What the gates cut stands: the scope only narrows.
        v, outputs, _ = self.entry(api=tnj.FakeApi(draft, {77: NO_NPU}), gates=[probe({"source-tests": "false"})])
        self.assertEqual(outputs["source-tests"], "false")
        self.assertFalse(v.cut)

    def test_each_cut_needs_what_it_leaves_out(self):
        """A cut leaves to that run only what it passed there with its Test
        step: one it skipped, failed or had nothing to run in keeps its
        place in this entry, and the other cuts stand."""
        def without(name: str, how: str) -> list:
            if how == "missing":
                return [j for j in PR_TESTED if j["name"] != name]
            return [part(name, ran=False) if j["name"] == name else j for j in PR_TESTED]

        for missing, key, needle in (
                ("Test Linux XRT portable", "lin-xrt-suites",
                 "Test Linux XRT portable keeps its suites: run 77 did not pass its rest part with its Test step"),
                ("Test Linux HRX portable", "hrx-suites",
                 "the HRX jobs keep their suites: run 77 did not pass the rest part of each that runs here"),
                ("Test Windows HRX", "hrx-suites", "the HRX jobs keep their suites: run 77"),
                ("Test Linux models-from-source portable", "source-tests",
                 "the models-from-source tests run: run 77 did not pass both with their Test step"),
                ("Test Windows models-from-source", "source-tests", "the models-from-source tests run: run 77"),
                ("Test Linux XRT portable (chat)", "lin-xrt-hammer",
                 "Test Linux XRT portable (chat) keeps its pressure hammer: run 77 did not pass it"),
                ("Test Linux HRX portable (chat)", "lin-hrx-hammer",
                 "Test Linux HRX portable (chat) keeps its pressure hammer: run 77 did not pass it")):
            for how in ("missing", "idle"):
                with self.subTest(missing=missing, how=how):
                    v, outputs, _ = self.entry(jobs=without(missing, how))
                    # What the gates wrote (none here) stands.
                    kept = UNCUT[key]
                    self.assertEqual(outputs[key], kept)
                    self.assertIn(needle, v.why)
                    self.assertIn(f"no {missing} job" if how == "missing" else f"{missing} success", v.why)
                    # Every other cut stands.
                    want = {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat",
                            "source-tests": "false", "lin-xrt-hammer": "off", "lin-hrx-hammer": "off", key: kept}
                    self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, want)
        # Test Windows HRX not run here: Linux HRX's rest part alone counts
        # (its hammer stays, as the entry's one HRX hammer).
        v, outputs, _ = self.entry(jobs=without("Test Windows HRX", "missing"),
                                   gates=[probe({"win-hrx-runs": "false"})])
        self.assertEqual((outputs["hrx-suites"], outputs["lin-hrx-hammer"]), ("chat", ""))
        self.assertIn("Test Linux HRX portable runs the chat suite alone", " ".join(v.notices))
        # A Test models line without source models: their jobs do not run
        # here, so the scope has nothing to say of them.
        v, outputs, _ = self.entry(jobs=without("Test Linux models-from-source portable", "missing"),
                                   test_models_list="qwen3:0.6b", test_models="qwen3:0.6b")
        self.assertEqual(outputs["source-tests"], UNCUT["source-tests"])
        self.assertNotIn("models-from-source", v.why)

    def test_the_linux_hammer_only_after_one_attempt(self):
        """#1721's path: #1686's run failed Linux XRT chat on attempt 1 and
        passed when re-run, so an entry of such a pull request keeps its
        Linux hammer; its other cuts stand."""
        v, outputs, _ = self.entry(attempt=2)
        self.assertEqual((outputs["lin-xrt-hammer"], outputs["lin-hrx-hammer"]), ("", ""))
        self.assertIn("the Linux pressure hammers stay: run 77 passed in attempt 2, so this entry's draw stays (#1721)",
                      v.why)
        self.assertFalse(any("hammer" in n for n in v.notices))
        self.assertEqual((outputs["lin-xrt-suites"], outputs["hrx-suites"], outputs["source-tests"]),
                         ("chat", "chat", "false"))

    def swap_case(self, message: str = "", anchor=None, anchor_jobs=None, head: str = "", files=None) -> tuple:
        """(an API whose pull request's head is a swap commit, the commit):
        the head's run (88) passed and tested nothing on the NPU, the run
        its message names (66, on the commit before it) staged and tested."""
        tested = self.change({"src/server/server.cpp": "int serve() { return 7; }\n"})
        self.repo.branch(tested)
        message = message or f"devkit: swap in run 66's binaries\n\n{ns.SWAP_RUN}: 66\n{ns.SWAP_TESTED}: {tested}"
        swap = head or self.repo.commit(files or {"src/lib/xrt/engine.dll": "bytes\n"}, message)
        run = dict(tnj.pr_run(88, "2026-12-20T12:00:00Z", head=swap), head_branch="fix/ocr",
                   head_commit={"id": swap, "message": message})
        staged = dict(tnj.pr_run(66, "2026-12-20T10:00:00Z", head=tested), head_branch="fix/ocr")
        staged.update(anchor or {})
        return RecordApi([run, staged], {88: NO_NPU, 66: staged_run(PR_TESTED) if anchor_jobs is None
                                         else anchor_jobs}, head=swap), swap

    def test_a_verified_swap_commits_run(self):
        """A verified swap commit's run tested nothing on the NPU: the run
        whose staged dev-kit files it holds did (#1502's 49918224278 and
        49912030751: 24 of the 76 entries of 12-16..12-25 with NPU parts),
        and that run is the one each cut reads, its summary failed at the
        swap-pending step alone."""
        api, swap = self.swap_case()
        v, outputs, calls = self.entry(api=api, record_run=66)
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS},
                         {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat",
                          "source-tests": "false", "lin-xrt-hammer": "off", "lin-hrx-hammer": "off"})
        which = f"pull request #1432's run 66 (whose staged dev-kit files its verified swap commit {swap[:10]} holds)"
        self.assertTrue(all(which in n for n in v.notices), v.notices)
        # That run's selection record is the one read, not the swap's run's.
        self.assertEqual([c[0] for c in calls], ["pulls/1432", "actions/workflows/build-and-test.yml/runs",
                                                  "actions/runs/88/jobs", "actions/workflows/build-and-test.yml/runs",
                                                  "actions/runs/66/jobs", "actions/runs/66/artifacts",
                                                  "actions/artifacts/1/zip"])
        # Its attempt is the one the hammer reads.
        v, outputs, _ = self.entry(api=self.swap_case(anchor={"run_attempt": 2})[0], record_run=66)
        self.assertEqual((outputs["lin-xrt-hammer"], outputs["lin-hrx-hammer"]), ("", ""))
        self.assertIn("passed in attempt 2", v.why)

    def test_what_is_no_verified_swap(self):
        tested_jobs = staged_run(PR_TESTED)
        for name, kw, needle in (
                ("no trailer", {"message": "docs: a typo"}, "its head is no swap commit"),
                ("two runs named", {"message": f"swap\n\n{ns.SWAP_RUN}: 66\n{ns.SWAP_RUN}: 67\n{ns.SWAP_TESTED}: "
                                               f"{'a' * 40}"}, "its head is no swap commit"),
                ("the trailers not last", {"message": f"swap\n\n{ns.SWAP_RUN}: 66\n{ns.SWAP_TESTED}: {'a' * 40}\n\n"
                                                      "more"}, "its head is no swap commit"),
                ("not on the run's head", {"head": "base"}, "its parents are"),
                ("more than binaries", {"files": {"src/lib/xrt/engine.dll": "b\n", "README.md": "x\n"}},
                 "it changes README.md, not dev-kit binaries alone"),
                ("no run of that id", {"anchor": {"id": 65}}, "is no pull_request run of Build and Test on its branch"),
                ("another branch's run", {"anchor": {"head_branch": "other"}}, "is no pull_request run"),
                ("not completed", {"anchor": {"status": "in_progress"}}, "has not completed (in_progress)"),
                ("its summary failed at more", {"anchor_jobs": [j if j["name"] != "summary" else dict(
                    j, steps=[{"name": "Gate and verdict", "conclusion": "failure"}] + j["steps"])
                    for j in tested_jobs]}, "did not pass its summary job but for Dev-kit swap pending (failure at "
                                            "Gate and verdict, Dev-kit swap pending)"),
                ("its summary failed with no steps", {"anchor_jobs": [j if j["name"] != "summary" else dict(
                    j, steps=[]) for j in tested_jobs]}, "(failure)"),
                ("it ran no NPU test", {"anchor_jobs": NO_NPU}, "ran no NPU test job")):
            with self.subTest(name):
                if kw.get("head") == "base":
                    kw = dict(kw, head=self.base)
                api, _ = self.swap_case(**kw)
                v, outputs, _ = self.entry(api=api)
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, UNCUT)
                self.assertIn("it cuts nothing", v.why)
                self.assertIn(needle, v.why)
        # Its summary may also have passed (pending skipped: nothing staged
        # pending), as a full refresh's does.
        v, outputs, _ = self.entry(api=self.swap_case(anchor_jobs=staged_run(PR_TESTED, "skipped"))[0],
                                   record_run=66)
        self.assertEqual(outputs["lin-xrt-suites"], "chat")

    def test_the_swap_and_job_names(self):
        """The names the scope reads: devkit_swap.py's trailers, binary
        roots and pending step, and the test jobs' as the jobs API lists
        build-and-test.yml's (a split job's rest part under the job's name,
        its chat part with " (chat)")."""
        import devkit_swap as ds
        self.assertEqual((ns.SWAP_RUN, ns.SWAP_TESTED, ns.PENDING_STEP, ns.SWAP_ROOTS),
                         (ds.TRAILER_RUN, ds.TRAILER_TESTED, ds.PENDING_STEP, ds.BINARY_ROOTS))
        self.assertEqual(ns.SUMMARY_JOB, ds.SUMMARY_JOB)
        for jid, names in (("test-lin-xrt-portable", ns.LIN_XRT_PARTS), ("test-win-xrt", ns.WIN_XRT_PARTS),
                           ("test-lin-hrx-portable", ns.LIN_HRX_PARTS), ("test-win-hrx", ns.WIN_HRX_PARTS)):
            template = tmq.value(tmq.job(self.workflow, jid), "name", 4)
            self.assertEqual(tuple(tmq.text(tmq.render(template, dict(tmq.context("merge_group"),
                                                                       matrix={"part": p})))
                                   for p in ("rest", "chat")), names)
        for jid, name in zip(("test-lin-source-portable", "test-win-source"), ns.SOURCE_JOBS):
            self.assertEqual(tmq.value(tmq.job(self.workflow, jid), "name", 4), name)
        # Each has the Test step the scope reads.
        for jid in ("test-lin-xrt-portable", "test-win-xrt", "test-lin-hrx-portable", "test-win-hrx",
                    "test-lin-source-portable", "test-win-source"):
            self.assertIn(f"      - name: {ns.TEST_STEP}\n", tmq.job(self.workflow, jid))

    # The six cuts of an entry whose pull request's run passed every part
    # and selected as it does, and what each leaves to that run, as a
    # notice of the record names it.
    EVERY_CUT = {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat", "source-tests": "false",
                 "lin-xrt-hammer": "off", "lin-hrx-hammer": "off"}
    WHATS = {"lin-xrt-suites": "Test Linux XRT portable's suites but chat",
             "hrx-suites": "the HRX jobs' suites but chat", "win-xrt-suites": "Test Windows XRT's suites but chat",
             "source-tests": "the models-from-source tests",
             "lin-xrt-hammer": "the pressure hammer of Test Linux XRT portable (chat)",
             "lin-hrx-hammer": "the pressure hammer of Test Linux HRX portable (chat)"}

    def kept_notice(self, why: str, cuts=ns.QUEUE_OUTPUTS, run: str = "run 77") -> str:
        """The notice of a record that keeps these cuts' parts here."""
        return (f"This merge queue entry runs {ns.and_join([self.WHATS[k] for k in cuts])}: the merge queue's scope "
                f"leaves them to pull request #1432's {run} only where that run's selection record holds this "
                f"entry's selection, and here {why}.")

    def assert_kept(self, v, outputs: dict, why: str, gated: dict = None) -> None:
        """Nothing cut (the gates' outputs, gated, stand), and one notice,
        for every cut they leave, that names why."""
        self.assertFalse(v.cut, v.why)
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**UNCUT, **(gated or {})})
        self.assertEqual(v.notices, [self.kept_notice(why, [k for k in ns.QUEUE_OUTPUTS if k not in (gated or {})])])
        self.assertIn(why, v.why)

    def test_a_line_deleted_since_the_run(self):
        """#1739's review: a change to src/common/npu_device.cpp whose run
        tested qwen3:0.6b alone (its description's Test models line) and
        passed every part; the line then deleted (no run starts, approvals
        stay, and the merge queue's check of the line needs one). The entry
        selects every model the change reaches, and the gates keep every
        NPU job but the models-from-source tests for that runtime change;
        its pull request's run passed every part, on one model, so nothing
        is left to it."""
        head = self.change({"src/common/npu_device.cpp": "int npu() { return 2; }\n"})
        line = {"test-models-list": "qwen3:0.6b", "test-models": "qwen3:0.6b"}
        _, gated, _ = self.entry(head, gates=ns.GATES, record=None, mq_scope="pr")
        v, outputs, calls = self.entry(head, gates=ns.GATES, pr=line)
        self.assertEqual(outputs, gated)
        self.assertEqual((outputs["win-hrx-runs"], outputs["hrx-suites"], outputs["win-xrt-suites"]), ("true", "", ""))
        # The models-from-source gate leaves their tests out itself: the
        # change is none of their own code.
        self.assertEqual(gated["source-tests"], "false")
        self.assert_kept(v, outputs, "the Test models line is not the one run 77 tested (that run: qwen3:0.6b; this "
                                     "entry: no line): it picks the models every NPU test job tests",
                         {"source-tests": "false"})
        self.assertEqual(calls[-2:], [("actions/runs/77/artifacts", {}), ("actions/artifacts/1/zip", {})])
        # The record is what tells: the same run, its line the entry's, is
        # left every part it passed.
        v, outputs, _ = self.entry(head, gates=ns.GATES)
        self.assertTrue(v.cut)
        self.assertEqual({k: outputs[k] for k in ("lin-xrt-suites", "hrx-suites", "win-xrt-suites", "lin-xrt-hammer",
                                                  "lin-hrx-hammer")},
                         {k: self.EVERY_CUT[k] for k in ("lin-xrt-suites", "hrx-suites", "win-xrt-suites",
                                                          "lin-xrt-hammer", "lin-hrx-hammer")})

    def test_the_record_its_pull_requests_run_made(self):
        """The record as the pull request's run made it, not as these tests
        make it from the entry's own arguments (pr_record): the gates on a
        pull_request event over the same change (some write on that event
        alone: the Windows XRT gate's win-xrt-runs and lin-xrt-api-extra),
        and selection_record of their outputs, as that run's NPU scope step
        writes it; and that run's jobs, which hold no Windows job its gates
        left out. An entry with nothing changed since that run still has its
        cuts, for a change to the runtime, the server or a family's model
        code; the review's, whose line was deleted since, has none; one
        whose line is the run's, its cuts again."""
        line = {"test_models_list": "qwen3:0.6b", "test_models": "qwen3:0.6b"}
        # The Windows XRT gate leaves Windows XRT to the entry for the
        # server's or a model's code, not for the runtime's.
        for path, windows_xrt in (("src/common/npu_device.cpp", True), ("src/server/server.cpp", False),
                                  ("src/common/AutoModel/modeling_qwen3.cpp", False)):
            head = self.change({path: "int changed() { return 5; }\n"})

            def made(**kw) -> tuple:
                """(that run's record, its jobs)."""
                args = self.args(head, **{**self.QUEUE, "event": "pull_request", "queue_ref": "", "npu_judge": "",
                                          **kw})
                change = ns.Change(args, None)
                why_not, _, outputs = ns.run_gates(args, change, list(ns.GATES))
                self.assertEqual(why_not, "")
                record = ns.selection_record(args, outputs, change)
                gone = [job for key, job in (("win-xrt-runs", "Test Windows XRT"), ("win-hrx-runs", "Test Windows HRX"))
                        if record["outputs"][key] == "false"]
                return record, [j for j in PR_TESTED if not any(j["name"].startswith(g) for g in gone)]

            self.assertEqual(made()[0]["outputs"]["win-xrt-runs"], str(windows_xrt).lower())
            for name, pr, entry, cut in (("nothing changed", {}, {}, True),
                                         ("the line deleted since", line, {}, False),
                                         ("the same line", line, line, True)):
                with self.subTest(path=path, case=name):
                    record, jobs = made(**pr)
                    _, gated, _ = self.entry(head, gates=ns.GATES, record=None, mq_scope="pr", **entry)
                    v, outputs, _ = self.entry(head, jobs=jobs, gates=ns.GATES, record=record, **entry)
                    self.assertEqual(v.cut, cut, v.why)
                    if cut:
                        self.assertEqual({k: outputs[k] for k in ("lin-xrt-suites", "hrx-suites", "win-xrt-suites",
                                                                  "lin-xrt-hammer")},
                                         {"lin-xrt-suites": "chat", "hrx-suites": "chat", "lin-xrt-hammer": "off",
                                          "win-xrt-suites": "chat" if windows_xrt else gated["win-xrt-suites"]})
                        # No record kept a part: what stays, its jobs keep.
                        self.assertFalse(any(n.startswith("This merge queue entry runs") for n in v.notices), v.notices)
                    else:
                        self.assertEqual(outputs, gated)
                        self.assertEqual(len(v.notices), 1)
                        self.assertIn("the Test models line is not the one run 77 tested (that run: qwen3:0.6b; this "
                                      "entry: no line)", v.notices[0])

    def test_a_line_added_or_changed_since_the_run(self):
        """The line picks every job's models in its order, with its (full
        api) marks (which pick each model's api cases): any edit since the
        run leaves nothing to it, as a deleted line does."""
        listed = {"test-models-list": "qwen3:0.6b,qwen3.5:2b", "test-models": "qwen3:0.6b,qwen3.5:2b"}
        for name, entry, needle in (
                ("added", {}, "(that run: no line; this entry: qwen3:0.6b)"),
                ("another model", {"test_models_list": "qwen3:0.6b,qwen3.5:4b"},
                 "(that run: qwen3:0.6b, qwen3.5:2b; this entry: qwen3:0.6b, qwen3.5:4b)"),
                ("reordered", {"test_models_list": "qwen3.5:2b,qwen3:0.6b"},
                 "(that run: qwen3:0.6b, qwen3.5:2b; this entry: qwen3.5:2b, qwen3:0.6b)"),
                ("marked (full api)", {"test_models_list": "qwen3:0.6b,qwen3.5:2b+api"},
                 "(that run: qwen3:0.6b, qwen3.5:2b; this entry: qwen3:0.6b, qwen3.5:2b (full api))")):
            with self.subTest(name):
                pr = {"test-models-list": "", "test-models": ""} if name == "added" else listed
                kw = {"test_models_list": "qwen3:0.6b", "test_models": "qwen3:0.6b"} if name == "added" else {
                    "test_models": "qwen3:0.6b,qwen3.5:2b", **entry}
                v, outputs, _ = self.entry(pr=pr, **kw)
                self.assertFalse(v.cut)
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, UNCUT)
                self.assertEqual(len(v.notices), 1)
                self.assertIn(f"the Test models line is not the one run 77 tested {needle}", v.notices[0])
        # The same line, order and marks: every part is left to that run
        # (but the models-from-source tests, which a line runs only for
        # their own models).
        v, outputs, _ = self.entry(pr=listed, test_models_list="qwen3:0.6b,qwen3.5:2b",
                                   test_models="qwen3:0.6b,qwen3.5:2b")
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**self.EVERY_CUT, "source-tests": "true"})
        self.assertEqual(len(v.notices), 4)

    def test_an_opt_in_added_since_the_run(self):
        """The label run-windows added after the pull request's run, or a
        description edited to close an open ci-failure issue of a Test
        Windows job: no part of a Windows job is left to that run, which
        did not opt in (the HRX cut narrows Linux and Windows HRX alike, and
        the models-from-source one both such jobs); the Linux parts still
        are. One opted in then and not now is not taken for it either."""
        linux = {"lin-xrt-suites": "chat", "lin-xrt-hammer": "off", "lin-hrx-hammer": "off"}
        body = Path(self.tmp.name) / "closes.md"
        body.write_text("Fixes #12.\n", encoding="utf-8")
        for name, kw, pr, needle in (
                ("the label", {"labels": "run-windows"}, {},
                 "the pull request opts in (the pull request has the label run-windows), which it did not when run "
                 "77 started"),
                ("a closed Windows failure", {"pr_body_file": str(body), "api": RecordApi(
                    [tnj.pr_run(77, "2026-12-20T10:00:00Z")], {77: PR_TESTED}, issues={12: issue()})}, {},
                 "the pull request opts in (its description closes #12, an open ci-failure issue of Test Windows "
                 "XRT), which it did not when run 77 started"),
                ("the label removed", {}, {"opt-in": "the pull request has the label run-windows"},
                 "the pull request opted in when run 77 started (the pull request has the label run-windows), which "
                 "it does not now"),
                ("no opt-in recorded", {}, {"opt-in": None},
                 "run 77's selection record does not tell whether the pull request opted in then")):
            with self.subTest(name):
                v, outputs, _ = self.entry(pr=pr, **kw)
                self.assertTrue(v.cut)
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**UNCUT, **linux})
                self.assertEqual(v.notices[-1], self.kept_notice(needle, ("hrx-suites", "win-xrt-suites",
                                                                          "source-tests")))
                self.assertEqual(len(v.notices), 3)
        # Opted in then and now: every part is left to that run.
        v, outputs, _ = self.entry(labels="run-windows", pr={"opt-in": "the pull request has the label run-windows"})
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, self.EVERY_CUT)
        # The review's case: a run whose Windows XRT the HRX rest gate kept
        # to its chat suites (CI_HRX_REST), the label added since. The
        # entry, opted in, selects every suite there (and on the HRX jobs),
        # which that run did not run.
        gates = [g for g in ns.GATES if g.variable == "CI_HRX_REST"]
        narrowed = {"hrx-suites": "chat", "win-xrt-suites": ns.WIN_XRT_CHAT_SUITES}
        v, outputs, _ = self.entry(gates=gates, labels="run-windows", pr=narrowed)
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**UNCUT, **linux})
        self.assertIn("the pull request opts in (the pull request has the label run-windows)", v.notices[-1])
        # Were the opt-in the same, the suites that run did not run still
        # would keep their parts here.
        v, outputs, _ = self.entry(gates=gates, labels="run-windows",
                                   pr={**narrowed, "opt-in": "the pull request has the label run-windows"})
        self.assertEqual((outputs["hrx-suites"], outputs["win-xrt-suites"]), ("", ""))
        self.assertIn("run 77 selected nothing in Test Linux HRX portable's rest part", v.why)
        self.assertIn("run 77's suites (api, prefix_cache, serving, shutdown) does not hold this entry's (api, asr, "
                      "decision, embedding, prefix_cache, rerank, serving, shutdown, tts)", v.why)

    def test_no_record_that_reads(self):
        """No record, one that cannot be read, of another schema (1: the
        copy before the opt-in) or of another event's run, a read that
        fails: nothing is left to that run, whose passed parts do not say
        what they ran, and one notice says why."""
        def api(**kw) -> RecordApi:
            return RecordApi([tnj.pr_run(77, "2026-12-20T10:00:00Z")], {77: PR_TESTED}, **kw)

        expired = api()
        expired.add_record(77, pr_record(self.args(self.code, **self.QUEUE), ns.OUTPUTS), expired=True)
        older = pr_record(self.args(self.code, **self.QUEUE), ns.OUTPUTS)
        del older["opt-in"]
        for name, kw, needle in (
                ("none uploaded", {"record": None}, "run 77 has no npu-scope artifact, which holds the selection "
                                                    "record"),
                ("expired", {"api": expired}, "run 77's npu-scope artifact cannot be read (expired, too large, or no "
                                              "report.json in it)"),
                ("not a zip", {"record": b"PK not a zip"}, "run 77's npu-scope artifact cannot be read"),
                ("no record in the report", {"record": tds.zip_of({"report.json": b'{"gates": []}'})},
                 "run 77's npu-scope artifact holds no selection record that reads"),
                ("schema 1", {"record": {**older, "schema": 1}},
                 "run 77's selection record is of schema 1, not 2: another copy of the NPU scope wrote it (schema 1 "
                 "records no opt-in)"),
                ("a newer schema", {"record": {**older, "schema": 3}}, "is of schema 3, not 2"),
                ("a merge queue entry's record", {"pr": {}, "record": {**older, "event": "merge_group",
                                                                       "opt-in": ""}},
                 "run 77's selection record is of a merge_group run"),
                ("the artifacts unreadable", {"api": api(status={"actions/runs/77/artifacts": 502})},
                 "run 77's selection record cannot be read (SwapError('GitHub API actions/runs/77/artifacts: HTTP "
                 "502'))")):
            with self.subTest(name):
                v, outputs, _ = self.entry(**kw)
                self.assertFalse(v.cut)
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, UNCUT)
                self.assertEqual(len(v.notices), 1)
                self.assertTrue(v.notices[0].startswith(self.kept_notice("")[:-1]), v.notices[0])
                self.assertIn(needle, v.notices[0])
        # Read once, however many cuts ask.
        _, _, calls = self.entry(record=None)
        self.assertEqual([c[0] for c in calls].count("actions/runs/77/artifacts"), 1)
        # Nothing to leave to that run, nothing read and nothing said.
        v, _, calls = self.entry(record=None, suites="api,asr", hrx_suites="asr", source="false")
        self.assertEqual((v.notices, [c[0] for c in calls if "artifacts" in c[0]]), ([], []))

    def test_an_earlier_attempts_record(self):
        """The record must be the one the changes job of that run's latest
        attempt made, whose outputs the test jobs whose passes count ran
        (that attempt's). Re-run all jobs runs the changes job again, which
        reads the description again; when its NPU scope step uploads no
        record (it failed, or ran out of time) the first attempt's is the
        newest, made before that job started: nothing is left to that run,
        and the artifact is not even read. Re-run failed jobs lists the
        changes job it did not run again as it ran (its times, GitHub's; the
        attempt number is the new one): its record holds. Either way the
        Linux hammers stay, by the attempt rule (#1721)."""
        record = pr_record(self.args(self.code, **self.QUEUE), ns.OUTPUTS)
        suites = {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat", "source-tests": "false"}

        def rerun(started: str = "2026-12-20T11:00:05Z", jobs=None, *made) -> RecordApi:
            changed = [dict(PR_TESTED[0], started_at=started)] if started else []
            api = RecordApi([tnj.pr_run(77, "2026-12-20T10:00:00Z", attempt=2)],
                            {77: changed + PR_TESTED[1:] if jobs is None else jobs})
            for when in made or (RECORD_MADE,):
                api.add_record(77, record, created_at=when)
            return api

        v, outputs, calls = self.entry(api=rerun())
        why = ("run 77's selection record is an earlier attempt's (made 2026-12-20T10:00:30Z, before its latest "
               "attempt's changes job started at 2026-12-20T11:00:05Z), whose selection that attempt's test jobs may "
               "not have run")
        self.assertFalse(v.cut)
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, UNCUT)
        self.assertEqual(v.notices, [self.kept_notice(why, ("lin-xrt-suites", "hrx-suites", "win-xrt-suites",
                                                            "source-tests"))])
        self.assertNotIn("actions/artifacts/1/zip", [c[0] for c in calls])
        # Its own record, uploaded again (overwrite: true) while that job
        # ran: the newest, and it holds.
        v, outputs, _ = self.entry(api=rerun("2026-12-20T11:00:05Z", None, RECORD_MADE, "2026-12-20T11:00:30Z"))
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**UNCUT, **suites})
        # Re-run failed jobs: the changes job listed as it ran in attempt 1.
        v, outputs, _ = self.entry(api=rerun(CHANGES_STARTED))
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**UNCUT, **suites})
        self.assertIn("the Linux pressure hammers stay: run 77 passed in attempt 2", v.why)
        # When that cannot be told: nothing is left to that run.
        for name, api, needle in (
                ("no changes job listed", rerun("", PR_TESTED[1:]), "its latest attempt lists no changes job that "
                                                                    "started"),
                ("the job never started", rerun("", [dict(PR_TESTED[0], started_at=None)] + PR_TESTED[1:]),
                 "its latest attempt lists no changes job that started"),
                ("an artifact with no time", rerun(CHANGES_STARTED, None, None), "its npu-scope artifact gives no "
                                                                                 "time")):
            with self.subTest(name):
                v, outputs, _ = self.entry(api=api)
                self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, UNCUT)
                self.assertEqual(v.notices, [self.kept_notice(
                    f"which attempt of run 77 made its selection record is not known ({needle})",
                    ("lin-xrt-suites", "hrx-suites", "win-xrt-suites", "source-tests"))])

    def test_a_record_whose_values_do_not_read(self):
        """A record whose values are not the strings selection_record writes
        (a list for a suites output, a number for a switch, an opt-in that is
        neither a string nor null) reads as none: every cut keeps its parts,
        not only those whose views read that value (the HRX parts read no
        suites). A comparison that fails keeps its cut's parts too."""
        record = pr_record(self.args(self.code, **self.QUEUE), ns.OUTPUTS)
        for name, where, key, value, needle in (
                ("a list of suites", "outputs", "suites", ["all"], "its output suites is no string"),
                ("a number for a switch", "switches", "CI_HRX_REST", 1, "its switch CI_HRX_REST is no string"),
                ("an opt-in of true", "", "opt-in", True, "its opt-in is no string")):
            with self.subTest(name):
                bad = json.loads(json.dumps(record))
                (bad[where] if where else bad)[key] = value
                v, outputs, _ = self.entry(record=bad)
                self.assert_kept(v, outputs, f"run 77's npu-scope artifact holds no selection record that reads "
                                             f"({needle})")
        # null is an opt-in no record tells (opt_in_problem): the Linux parts
        # are still left to that run.
        v, outputs, _ = self.entry(record={**record, "opt-in": None})
        self.assertEqual((outputs["lin-xrt-suites"], outputs["win-xrt-suites"]), ("chat", ""))
        with mock.patch.object(ns, "part_held", side_effect=RuntimeError("bad")):
            v, outputs, _ = self.entry()
        self.assert_kept(v, outputs, "run 77's selection record cannot be compared (RuntimeError('bad'))")

    def test_a_record_that_holds_more(self):
        """That run selected more than the entry (more families, kernel
        models and required models, speech code, its Windows XRT gated
        with Linux XRT's api stand-in): it still holds the entry's
        selection, so every part it passed is left to it."""
        v, outputs, _ = self.entry(families="qwen3", pr={"families": "qwen3,llama3.2", "kernel-models": "qwen3:4b",
                                                         "new-models": "qwen3:4b", "asr-full": "true",
                                                         "lin-xrt-api-extra": "qwen3:0.6b"})
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, self.EVERY_CUT)
        self.assertEqual(len(v.notices), 5)

    def test_each_part_its_own_selection(self):
        """A part whose selection that run did not hold keeps its place
        here, and the notice names what of it did not hold; a part it held
        is left to that run: here its families, which the portable jobs'
        parts select and the models-from-source jobs do not."""
        v, outputs, _ = self.entry(families="qwen3,llama3.2", pr={"families": "qwen3"})
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**UNCUT, "source-tests": "false"})
        self.assertTrue(v.cut)
        self.assertEqual(v.notices[1], (
            "This merge queue entry runs Test Linux XRT portable's suites but chat, the HRX jobs' suites but chat, "
            "Test Windows XRT's suites but chat, the pressure hammer of Test Linux XRT portable (chat) and the "
            "pressure hammer of Test Linux HRX portable (chat): the merge queue's scope leaves them to pull request "
            "#1432's run 77 only where that run's selection record holds this entry's selection, and here run 77's "
            "families (qwen3) does not hold this entry's (llama3.2, qwen3)."))
        # A Windows part alone: that run's Windows HRX gated off.
        v, outputs, _ = self.entry(pr={"win-hrx-runs": "false"})
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, {**self.EVERY_CUT, "hrx-suites": ""})
        self.assertIn("the HRX jobs' suites but chat run here: run 77 selected nothing in Test Windows HRX's rest "
                      "part", v.why)

    def test_the_chat_parts_extra_suites(self):
        """An XRT job's suites cut takes the panel's extra suites (asr,
        embedding, rerank, decision) out of its chat part too: with a panel
        and api that part runs them with chat, and with chat alone chat
        alone (npu_test run.py chat_part). So that run's chat part must have
        run them: a run whose suites lacked asr keeps both XRT jobs' suites
        here (and Linux XRT's hammer, whose chat part it is), though their
        rest parts held; the HRX cut, whose jobs' chat part runs chat alone,
        and the models-from-source one still stand."""
        v, outputs, _ = self.entry(suites="chat,api,asr", panel="server", pr={"suites": "chat,api"})
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS},
                         {**UNCUT, "hrx-suites": "chat", "source-tests": "false", "lin-hrx-hammer": "off"})
        why = "run 77's suites (chat) does not hold this entry's (asr, chat)"
        self.assertEqual(v.notices[-1], self.kept_notice(why, ("lin-xrt-suites", "win-xrt-suites", "lin-xrt-hammer")))
        self.assertEqual(len(v.notices), 4)
        # The rest parts held (api in both): the chat part is what tells.
        import push_carry as pc
        record = pr_record(self.args(self.code, **{**self.QUEUE, "suites": "chat,api,asr", "panel": "server"}),
                           ns.OUTPUTS)
        theirs = {**record["outputs"], "suites": "chat,api"}
        for key in ("lin-xrt-rest", "win-xrt-rest"):
            self.assertEqual(pc.view_held(pc.part_view(record["outputs"], {}, key), pc.part_view(theirs, {}, key)), "")
        self.assertEqual(ns.part_held(record, {**record, "outputs": theirs}, {}, "win-xrt-chat", 77), why)
        # That run's chat parts ran asr too: everything is left to it.
        v, outputs, _ = self.entry(suites="chat,api,asr", panel="server")
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, self.EVERY_CUT)
        self.assertEqual(len(v.notices), 5)

    def test_other_switches(self):
        """The switches change what the same outputs run (the case tiers,
        the api cap, the gates'): one set since that run, as the merge
        queue carry has it, leaves nothing to it."""
        record = pr_record(self.args(self.code, **self.QUEUE), ns.OUTPUTS)
        record["switches"]["FLM_CASE_TIERS"] = "off"
        v, outputs, _ = self.entry(record=record)
        self.assert_kept(v, outputs, "switches changed since run 77 (FLM_CASE_TIERS): it ran with other settings")

    def test_the_code_that_records_or_reads_it(self):
        """The pull request's own copy wrote its run's record and reads it in
        its entry: a change to that code (push_carry.py's RECORD_WRITERS
        but this file's deciders, which the decider rule covers, and the
        readers) leaves nothing to that run, and reads no record."""
        import push_carry as pc
        for path in (".github/script/ci/push_carry.py", ".github/script/ci/carry_verdict.py",
                     ".github/script/ci/devkit_swap.py", ".github/script/ci/devkit_stage.py"):
            with self.subTest(path=path):
                self.assertTrue(pc.RECORD_WRITERS.match(path) or ns.RECORD_READERS.match(path))
                head = self.change({"src/server/server.cpp": "int serve() { return 6; }\n", path: "# changed\n"})
                v, outputs, calls = self.entry(head)
                self.assert_kept(v, outputs, f"the pull request changes the code that records or reads what a run "
                                             f"selects ({path}), so run 77's record is its own copy's")
                self.assertNotIn("actions/runs/77/artifacts", [c[0] for c in calls])
        self.assertIsNone(ns.RECORD_READERS.match(".github/script/ci/push_carry_test.py"))

    def test_an_entry_that_stages(self):
        """An entry that stages dev-kit files tests what its staging picks
        later in the run, which no record can be shown to hold."""
        v, outputs, _ = self.entry(devkit_stage="true")
        self.assert_kept(v, outputs, "this entry stages dev-kit files (devkit-stage), whose selection its staging "
                                     "picks later in this run")

    def test_a_staged_runs_selection(self):
        """The run a verified swap commit names staged dev-kit files: its
        test jobs tested what its staging manifests record (devkit_stage.py
        selection), as the merge queue carry reads them; with none (an
        older devkit_stage.py), or none that holds the entry's, nothing of
        it is left to that run."""
        def staged(selection) -> RecordApi:
            api, _ = self.swap_case(anchor_jobs=staged_run(PR_TESTED) + [{"name": ds.STAGE_JOB,
                                                                            "conclusion": "success"}])
            tested = api.runs[1]["head_sha"]
            for os_name, runtime in ds.TEST_JOBS:
                m = tds.manifest(os_name, runtime, {"src/xclbins/k/k.xclbin": b"\0kernel\0"}, head=tested,
                                 base=self.base, run_id="66")
                if selection is not None:
                    m["selection"] = selection
                api.add(66, ds.manifest_artifact(os_name, runtime),
                        tds.zip_of({ds.MANIFEST_FILE: json.dumps(m).encode()}))
            return api

        held = {"staged": "true", "suites": "all", "hrx-suites": "chat,prefix_cache,asr", "families": "qwen3,gemma4",
                "one-model-families": "", "required": "", "hrx-required": "", "kernel-models": ""}
        v, outputs, calls = self.entry(api=staged(held), record_run=66, families="qwen3",
                                       pr={"devkit-stage": "true", "suites": "none", "hrx-suites": "none"})
        self.assertEqual({k: outputs[k] for k in ns.QUEUE_OUTPUTS}, self.EVERY_CUT)
        self.assertIn("actions/runs/66/artifacts", [c[0] for c in calls])
        for name, selection, needle in (
                ("no selection", None, "run 66 staged dev-kit files and its staging manifests record no selection"),
                ("another family", {**held, "families": "gemma4"},
                 "run 66's families (gemma4) does not hold this entry's (qwen3)")):
            with self.subTest(name):
                v, outputs, _ = self.entry(api=staged(selection), record_run=66, families="qwen3",
                                           pr={"devkit-stage": "true", "suites": "none", "hrx-suites": "none"})
                self.assertEqual({k: outputs[k] for k in ("lin-xrt-suites", "hrx-suites", "win-xrt-suites")},
                                 {"lin-xrt-suites": "", "hrx-suites": "", "win-xrt-suites": ""})
                self.assertIn(needle, " ".join(v.notices))

    def test_the_parts_are_push_carrys(self):
        """Each cut's parts are parts of push_carry.py's, whose views the
        record gives (Test Windows XRT's chat part among them, which never
        carries); a Windows job's are those its opt-in reads; an XRT job's
        suites cut compares both its parts, and the HRX one the rest parts
        alone (their chat part runs chat alone)."""
        import push_carry as pc
        keys = {k for parts in ns.CUT_PARTS.values() for k in parts} | {ns.WIN_HRX_REST}
        self.assertLessEqual(keys, set(pc.QUEUE_PARTS) | set(pc.QUEUE_HAMMERED) | set(pc.QUEUE_SINGLES))
        self.assertEqual(set(ns.CUT_PARTS), set(ns.QUEUE_OUTPUTS))
        self.assertEqual({k for k in keys if k.startswith("win-")},
                         {"win-xrt-rest", "win-xrt-chat", "win-hrx-rest", "win-source"})
        self.assertEqual((ns.CUT_PARTS["lin-xrt-suites"], ns.CUT_PARTS["win-xrt-suites"], ns.CUT_PARTS["hrx-suites"]),
                         (("lin-xrt-rest", "lin-xrt-chat"), ("win-xrt-rest", "win-xrt-chat"), ("lin-hrx-rest",)))
        self.assertEqual({k: ns.part_name(k) for k in ("lin-xrt-rest", "lin-xrt-chat", "win-xrt-chat", "win-source")},
                         {"lin-xrt-rest": "Test Linux XRT portable's rest part",
                          "lin-xrt-chat": "Test Linux XRT portable (chat)",
                          "win-xrt-chat": "Test Windows XRT (chat)",
                          "win-source": "Test Windows models-from-source"})
        # The job that uploads the record, as the jobs API lists it: the
        # changes job, by its id (no name:).
        self.assertIsNone(tmq.value(tmq.job(self.workflow, ns.CHANGES_JOB), "name", 4))
        self.assertIn("name: npu-scope", tmq.job(self.workflow, ns.CHANGES_JOB))

    def test_the_models_from_source_switch(self):
        """Their if: runs them while CI_SOURCE_TESTS is "always", so the
        scope does not say it cut them then."""
        v, outputs, _ = self.entry(source_tests="always")
        self.assertEqual(outputs["source-tests"], ns.OUTPUTS["source-tests"])
        self.assertIn("CI_SOURCE_TESTS is always", v.why)
        self.assertFalse(any("Models-from-source" in n for n in v.notices))
        _, outputs, _ = self.entry(source="false")
        self.assertEqual(outputs["source-tests"], ns.OUTPUTS["source-tests"])

    def test_the_step_writes_it(self):
        """main(): the outputs, a notice per cut, the report's row; an error
        in the rule leaves the gates' outputs and its own empty; a record
        that keeps every cut's parts here has its notice all the same."""
        tmp = Path(self.tmp.name)
        output, report = tmp / "queue-out", tmp / "queue" / "report.json"
        argv = ["--event", "merge_group", "--ref", tmq.QUEUE_REF, "--same-repo", "true", "--base", self.base,
                "--head", self.code, "--repo", str(self.repo.path), "--windows", "false", "--suites", "all",
                "--hrx-suites", "chat,prefix_cache", "--source", "true", "--queue-ref", tmq.QUEUE_REF,
                "--npu-judge", "true", "--mq-scope", "", "--pr-read", "true", "--github-output", "--report",
                str(report)]
        # The pull request's run selected as the entry does, its gate too.
        same = pr_record(ns.parser().parse_args(argv), {**ns.OUTPUTS, "win-hrx-runs": "false"})
        for case in ("record", "broken", "no record"):
            with self.subTest(case=case):
                api = RecordApi([tnj.pr_run(77, "2026-12-20T10:00:00Z")], {77: PR_TESTED})
                if case != "no record":
                    api.add_record(77, same)
                output.write_text("", encoding="utf-8")
                out = io.StringIO()
                patch = (mock.patch.object(ns, "queue_scope", side_effect=RuntimeError("bad")) if case == "broken"
                         else contextlib.nullcontext())
                with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}), contextlib.redirect_stdout(out), \
                        mock.patch.object(ns, "GATES", [probe({"win-hrx-runs": "false"})]), patch:
                    self.assertEqual(ns.main(argv, api=api), 0)
                written = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
                self.assertEqual(set(written), set(ns.OUTPUTS))
                notices = [l for l in out.getvalue().splitlines() if l.startswith("::notice title=NPU scope::")]
                data = json.loads(report.read_text(encoding="utf-8"))
                row = data["gates"][-1]
                self.assertEqual((row["title"], row["variable"]), ("The merge queue's scope", "CI_MQ_SCOPE"))
                if case != "record":
                    self.assertEqual({k: written[k] for k in ns.QUEUE_OUTPUTS},
                                     {k: ns.OUTPUTS[k] for k in ns.QUEUE_OUTPUTS})
                    self.assertEqual(written["win-hrx-runs"], "false")
                    self.assertEqual(row["cut"], False)
                if case == "broken":
                    self.assertEqual(len(notices), 1)
                    self.assertIn("::warning title=NPU scope::The merge queue's scope: it failed", out.getvalue())
                    continue
                if case == "no record":
                    # The probe's notice, and the one that says why nothing
                    # was left to that run, though nothing was cut.
                    self.assertEqual(len(notices), 2, out.getvalue())
                    self.assertIn("This merge queue entry runs Test Linux XRT portable's suites but chat, Test Linux "
                                  "HRX portable's suites but chat, Test Windows XRT's suites but chat, the "
                                  "models-from-source tests and the pressure hammer of Test Linux XRT portable (chat): "
                                  "the merge queue's scope leaves them to pull request #1432's run 77 only where that "
                                  "run's selection record holds this entry's selection, and here run 77 has no "
                                  "npu-scope artifact, which holds the selection record.", notices[1])
                    continue
                self.assertEqual({k: written[k] for k in ns.QUEUE_OUTPUTS},
                                 {"lin-xrt-suites": "chat", "hrx-suites": "chat", "win-xrt-suites": "chat",
                                  "source-tests": "false", "lin-xrt-hammer": "off", "lin-hrx-hammer": ""})
                # The probe's notice and the scope's five.
                self.assertEqual(len(notices), 6, out.getvalue())
                self.assertEqual(row["cut"], True)
                self.assertEqual(data["outputs"]["lin-xrt-suites"], "chat")
                # The selection record (push_carry.py's merge queue carry
                # reads it): the outputs after the scope, and the opt-in.
                record = data["selection"]
                self.assertEqual((record["schema"], record["event"], record["opt-in"]),
                                 (ns.RECORD_SCHEMA, "merge_group", ""))
                self.assertEqual({k: record["outputs"][k] for k in ns.QUEUE_OUTPUTS},
                                 {k: written[k] for k in ns.QUEUE_OUTPUTS})
                self.assertEqual((record["outputs"]["suites"], record["outputs"]["hrx-suites"]), ("all", "chat"))
                self.assertEqual(set(record["switches"]), {v for v, _ in ns.RECORD_SWITCHES})


SERVER_PY = '''import os
import subprocess
import sys

IS_WINDOWS = os.name == "nt"
WIN = sys.platform.startswith("win")


def start(command):
    kwargs = {"stdout": None}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    return subprocess.Popen(command, **kwargs)


def memory():
    if os.name == "nt":
        out = subprocess.run(["tasklist"], capture_output=True).stdout
        return len(out)
    with open("/proc/meminfo") as f:
        return len(f.read())


def label():
    return "windows" if os.name == "nt" else "linux"


def cpu():
    if WIN:
        return "registry"
    return "proc"
'''


class HarnessBranches(Fixture):
    """The npu_test harness's OS branches (harness_windows): a changed line
    in one keeps both Windows jobs, as Windows test CI no Linux job runs;
    a changed line elsewhere in the harness does not."""

    TREE = {".github/script/npu_test/server.py": SERVER_PY}
    PATH = ".github/script/npu_test/server.py"

    def reasons(self, head: str) -> tuple:
        change = ns.Change(self.args(head), FakeIssues({}))
        return tuple(ns.windows_reasons(change, variant, runtime, frozenset())
                     for variant, runtime in (("win-hrx", ns.HRX_RUNTIME), ("win-xrt", ns.XRT_RUNTIME)))

    def test_a_line_in_an_os_branch(self):
        for what, old, new, where in (
                ("an if on IS_WINDOWS", 'kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP',
                 'kwargs["creationflags"] = 0', "old:12"),
                ("its test", "    if IS_WINDOWS:\n", "    if not IS_WINDOWS:\n", "old:11"),
                ("the body of an if on os.name", "return len(out)", "return len(out) // 1024", "old:19"),
                ("a conditional expression", '"windows" if os.name == "nt" else "linux"',
                 '"win" if os.name == "nt" else "linux"', "old:25"),
                ("an if on a name set from an OS test", 'return "registry"', 'return "winreg"', "old:30"),
                ("the name's definition", 'WIN = sys.platform.startswith("win")',
                 'WIN = sys.platform == "win32"', "old:6"),
                ("a removed line", "        out = subprocess.run([\"tasklist\"], capture_output=True).stdout\n"
                                   "        return len(out)\n", "        return 0\n", "old:18"),
                ("a new branch", "def label():\n", "def label():\n    if sys.platform == \"win32\":\n"
                                                    "        return \"w\"\n", "new:25")):
            with self.subTest(what=what):
                head = self.change({self.PATH: edit(SERVER_PY, old, new)})
                hrx, xrt = self.reasons(head)
                self.assertEqual(hrx, xrt)
                self.assertEqual(hrx, f"{self.PATH}:{where} is in an OS branch of the npu_test harness, Windows "
                                      "test CI")

    def test_a_line_elsewhere(self):
        for what, files in (
                ("the Linux code after a Windows branch that returns",
                 {self.PATH: edit(SERVER_PY, "return len(f.read())", "return len(f.read()) // 1024")}),
                ("a shared line", {self.PATH: edit(SERVER_PY, 'kwargs = {"stdout": None}', "kwargs = {}")}),
                ("the Linux code after an if on a derived name",
                 {self.PATH: edit(SERVER_PY, 'return "proc"', 'return "procfs"')}),
                ("a new harness file without one", {".github/script/npu_test/extra.py": "x = 1\n"}),
                ("an OS test outside the harness", {".github/script/ci/tool.py": "import os\nx = os.name\n"})):
            with self.subTest(what=what):
                self.assertEqual(self.reasons(self.change(files)), (None, None))

    def test_a_functions_own_name_is_no_os_test(self):
        # pressure.py's avail_kb sets ok from windll; its compare's "None if
        # ok else ..." is no OS branch for that (#1640's change).
        text = ("import ctypes\n\n\ndef avail():\n    ok = ctypes.windll.kernel32.Status()\n    return ok\n\n\n"
                "def compare(ok):\n    if ok:\n        return 1\n    return None if ok else 0\n")
        self.assertEqual(ns.os_branch_lines(text), {5})
        self.assertIsNone(ns.os_branch_lines("def broken(:\n"))

    def test_it_fails_closed(self):
        head = self.change({self.PATH: SERVER_PY + "def broken(:\n"})
        self.assertIn("its head side cannot be read as Python", self.reasons(head)[0])
        head = self.change({self.PATH: edit(SERVER_PY, 'return "proc"', 'return "procfs"')})
        with mock.patch.object(changes.Git, "show", return_value=None):
            self.assertIn("cannot be read as Python", self.reasons(head)[0])
        with mock.patch.object(changes.Git, "_git", side_effect=lambda *a: None if a[0] == "diff" else ""):
            change = ns.Change(self.args(head), FakeIssues({}))
            change.files = [self.PATH]
            self.assertEqual(ns.harness_windows(change), "git cannot give the changed lines of the npu_test "
                                                         "harness, so they count as Windows test CI")

    def test_the_real_harness(self):
        """The OS branches of the harness today are where the rule finds
        them: server.py's process group and Ctrl-Break, pressure.py's
        registry, tasklist and memory reads; and a shared line of each is
        not one."""
        npu_test = REPO / ".github/script/npu_test"
        for path, inside, outside in (
                ("server.py", "kwargs[\"creationflags\"] = subprocess.CREATE_NEW_PROCESS_GROUP",
                 "self.proc = subprocess.Popen(self.command, **kwargs)"),
                ("suites/pressure.py", "cpu = winreg.QueryValueEx(key, \"ProcessorNameString\")[0]",
                 "encoded = base64.b64encode(path.read_bytes()).decode(\"ascii\")"),
                ("suites/pressure.py", "return status.avail // 1024 if ok else None",
                 "return int(next(x for x in f if x.startswith(\"MemAvailable\")).split()[1])")):
            with self.subTest(path=path, inside=inside):
                text = (npu_test / path).read_text(encoding="utf-8")
                lines = text.splitlines()
                found = ns.os_branch_lines(text)
                at = [n for n, l in enumerate(lines, 1) if inside in l]
                self.assertEqual(len(at), 1, inside)
                self.assertIn(at[0], found)
                away = [n for n, l in enumerate(lines, 1) if outside in l]
                self.assertTrue(away and not set(away) & found, outside)


class Writes(Fixture):
    """Every output, every run: the outputs, the summary and the report."""

    def test_outputs_summary_and_report(self):
        head = self.change({"src/server/server.cpp": "int serve() { return 7; }\n"})
        tmp = Path(self.tmp.name)
        output, summary, report = tmp / "out", tmp / "summary.md", tmp / "scope" / "report.json"
        output.write_text("", encoding="utf-8")
        argv = ["--event", "pull_request", "--ref", "refs/pull/7/merge", "--same-repo", "true", "--base",
                self.base, "--head", head, "--repo", str(self.repo.path), "--windows", "false",
                "--github-output", "--summary", str(summary), "--report", str(report)]
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}), contextlib.redirect_stdout(out), \
                mock.patch.object(ns, "GATES", [probe()]):
            self.assertEqual(ns.main(argv), 0)
        written = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
        self.assertEqual(set(written), set(ns.OUTPUTS))
        self.assertEqual(written["win-hrx-runs"], "false")
        self.assertIn("::notice title=NPU scope::probe notice", out.getvalue())
        text = summary.read_text(encoding="utf-8")
        self.assertIn("## NPU scope", text)
        self.assertIn("| probe | `CI_WIN_HRX_GATE` unset | `win-hrx-runs=false` | **cut**: probe cut |", text)
        data = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual((data["eligible"], data["files"], data["outputs"]["win-hrx-runs"]),
                         (True, ["src/server/server.cpp"], "false"))
        self.assertEqual(data["gates"][0]["cut"], True)

    def test_every_output_is_known_to_the_workflow(self):
        # Each output the step writes is one of the changes job's (hrx-suites
        # through its own expression), and every one the job reads from it is
        # written.
        block = tmq.job(tmq.read(WORKFLOW), "changes")
        read = set(re.findall(r"steps\.scope\.outputs\.([a-z-]+)", block))
        self.assertEqual(read, set(ns.OUTPUTS))

    def test_a_value_on_one_line(self):
        self.assertEqual(ns.one_line("a\nb  c"), "a b c")


# ---------------------------------------------------------------------------
# The workflow: the step, its inputs and outputs, and what reads them.

class Workflow(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.wf = tmq.read(WORKFLOW)
        cls.changes = tmq.job(cls.wf, "changes")
        cls.step = tmq.step(cls.changes, "NPU scope")

    def test_when_it_runs(self):
        """A pull request, a merge queue entry and a push to main that test
        something, but a release and a push the merge queue tested (unless
        CI_PUSH_RETEST tests it again: then its NPU test jobs run)."""
        cond = tmq.value(self.step, "if", 8)
        for event in tmq.EVENTS:
            for release in (False, True):
                for run in ("true", "false"):
                    for tested in ("", "true"):
                        for retest in (None, "true", "false"):
                            with self.subTest(event=event, release=release, run=run, tested=tested, retest=retest):
                                ctx = tmq.context(event, variables={} if retest is None else
                                                  {"CI_PUSH_RETEST": retest})
                                ctx["inputs"] = {"release": release}
                                ctx["steps"] = {"detect": {"outputs": {"run": run}},
                                                "provenance": {"outputs": {"tested": tested}}}
                                self.assertEqual(tmq.truthy(tmq.evaluate(cond, ctx)),
                                                 event in ("pull_request", "merge_group", "push") and not release
                                                 and run == "true" and (tested != "true" or retest == "true"))
        self.assertEqual(tmq.value(self.step, "continue-on-error", 8), "true")
        self.assertEqual(tmq.value(self.step, "timeout-minutes", 8), "5")
        self.assertIn("        id: scope\n", self.step)
        # After the selector, whose answer it reads, and the provenance,
        # which says whether the queue tested a push (and the pinned push's
        # step and its report, which follow it); its report's upload right
        # after it; before the steps that read its outputs.
        order = [l.strip()[len("- name: "):] for l in self.changes.splitlines() if l.startswith("      - name: ")]
        self.assertLess(order.index("Manifest selector (shadow)"), order.index("NPU scope"))
        self.assertEqual(order.index("Queue-merged Test models lines"), order.index("Merge queue provenance") + 1)
        self.assertEqual(order.index("NPU scope"), order.index("Upload the queue-merged Test models lines") + 1)
        self.assertLess(order.index("Judge the NPU tests from main's copy"), order.index("NPU scope"))
        self.assertEqual(order.index("Upload the NPU scope report"), order.index("NPU scope") + 1)
        self.assertLess(order.index("NPU scope"), order.index("Carried push"))

    def test_its_arguments(self):
        run = tmq.value(self.step, "run", 8)
        self.assertNotIn("${{", run)
        self.assertTrue(run.startswith("python3 -I .github/script/ci/npu_scope.py "))
        env = set(re.findall(r"^          ([A-Z_]+):", self.step, re.M))
        used = set(re.findall(r"\$\{([A-Z_]+)\}", run))
        self.assertEqual(sorted(used - env - {"GITHUB_REF", "GITHUB_WORKSPACE", "GITHUB_REPOSITORY",
                                              "GITHUB_STEP_SUMMARY", "RUNNER_TEMP"}), [])
        self.assertEqual(sorted(env - used - {"GH_TOKEN"}), [])
        # Every flag is one npu_scope.py takes.
        argv = shlex.split(re.sub(r"\$\{[A-Z_]+\}", "x", run))[3:]
        args = ns.parser().parse_args(argv)
        self.assertTrue(args.github_output)
        # Its inputs: detect-changes' outputs and BASE and HEAD, the
        # selector's Windows answer, the description step's, the switches.
        detect = tmq.step(self.changes, "Detect changes")
        for name, source in (("SUITES", "steps.detect.outputs.suites"),
                             ("HRX_SUITES", "steps.detect.outputs.hrx-suites"),
                             ("DEVKIT_STAGE", "steps.detect.outputs.devkit-stage"),
                             ("NEW_MODELS", "steps.detect.outputs.new-models"),
                             ("WINDOWS", "steps.select.outputs.windows"),
                             ("WINDOWS_VARIANTS", "steps.select.outputs.windows_variants"),
                             ("LABELS", "steps.pr-body.outputs.labels"), ("PR_BODY_FILE", "steps.pr-body.outputs.file"),
                             ("PR_READ", "steps.pr-body.outputs.read"),
                             ("WIN_HRX_GATE", "vars.CI_WIN_HRX_GATE"), ("WIN_XRT_GATE", "vars.CI_WIN_XRT_GATE"),
                             ("HRX_REST", "vars.CI_HRX_REST"), ("SOURCE_TESTS", "vars.CI_SOURCE_TESTS"),
                             ("MQ_SCOPE", "vars.CI_MQ_SCOPE"), ("QUEUE_REF", "github.event.merge_group.head_ref"),
                             ("NPU_JUDGE", "steps.npu-judge.outputs.npu"),
                             # The selection record's alone.
                             ("PANEL", "steps.detect.outputs.panel"), ("TIER", "steps.detect.outputs.tier"),
                             ("API_MODULES", "steps.detect.outputs.api-modules"),
                             ("TEST_MODELS_API", "steps.detect.outputs.test-models-api"),
                             ("TEST_MODELS_HIPEP", "steps.detect.outputs.test-models-hipep"),
                             ("HIPEP", "steps.detect.outputs.hipep"), ("HIPEP_SMOKE", "steps.detect.outputs.hipep-smoke"),
                             ("HIPEP_CORE_ONLY", "steps.detect.outputs.hipep-core-only"),
                             ("HIPEP_FAMILIES", "steps.detect.outputs.hipep-families"),
                             ("HIPEP_MODELS", "steps.detect.outputs.hipep-models"),
                             ("CASE_TIERS", "vars.FLM_CASE_TIERS"), ("MQ_LIVE", "vars.CI_MQ_LIVE"),
                             ("API_LINE_CAP", "vars.CI_API_LINE_CAP"), ("SELECTOR", "vars.CI_SELECTOR"),
                             ("HIPEP_ONLY", "vars.FLM_HIPEP_MACHINES")):
            with self.subTest(name=name):
                self.assertEqual(tmq.value(self.step, name, 10), f"${{{{ {source} }}}}")
        self.assertIsNotNone(detect)
        selector = tmq.step(self.changes, "Manifest selector (shadow)")
        for name in ("BASE", "HEAD"):
            self.assertEqual(tmq.value(self.step, name, 10), tmq.value(selector, name, 10))
        action = tmq.read(tmq.DETECT)
        for name in ("BASE", "HEAD"):
            self.assertIn(f"        {name}: {tmq.value(self.step, name, 10)}\n", action)

    def test_a_forks_pull_request(self):
        same = tmq.value(self.step, "SAME_REPO", 10)
        for event, head_repo, want in (("pull_request", "ROCm/FastFlowLM", "true"),
                                       ("pull_request", "someone/FastFlowLM", "false"),
                                       ("merge_group", None, "true"), ("push", None, "true")):
            with self.subTest(event=event, head_repo=head_repo):
                ctx = tmq.context(event)
                if head_repo:
                    ctx["github"]["event"] = {"pull_request": {"head": {"repo": {"full_name": head_repo}}}}
                self.assertEqual(tmq.text(tmq.render(same, ctx)), want)

    def test_the_selector_writes_its_answer(self):
        selector = tmq.step(self.changes, "Manifest selector (shadow)")
        self.assertIn("        id: select\n", selector)
        self.assertEqual(tmq.value(selector, "continue-on-error", 8), "true")
        run = tmq.value(selector, "run", 8)
        self.assertIn("--github-output || true", run)

    def test_the_report(self):
        upload = tmq.step(self.changes, "Upload the NPU scope report")
        self.assertIn("          name: npu-scope\n", upload)
        self.assertFalse("npu-scope".startswith("npu-test-"))
        self.assertIn("          retention-days: 30\n", upload)
        self.assertIn("path: ${{ runner.temp }}/npu-scope/report.json", upload)
        self.assertIn('--report "${RUNNER_TEMP}/npu-scope/report.json"', tmq.value(self.step, "run", 8))
        self.assertEqual(tmq.value(upload, "continue-on-error", 8), "true")
        cond = tmq.value(upload, "if", 8)
        for outcome, want in (("skipped", False), ("success", True), ("failure", True)):
            ctx = tmq.context("pull_request")
            ctx["steps"] = {"scope": {"outcome": outcome}}
            self.assertEqual(tmq.truthy(tmq.render(cond, ctx)), want)

    def test_the_outputs(self):
        outputs = self.changes.split("    outputs:\n", 1)[1].split("    steps:\n", 1)[0]
        for name in ("win-hrx-runs", "win-xrt-runs", "win-xrt-suites", "source-tests", "lin-xrt-api-extra",
                     "lin-xrt-suites", "lin-xrt-hammer", "lin-hrx-hammer"):
            with self.subTest(name=name):
                self.assertIn(f"      {name}: ${{{{ steps.scope.outputs.{name} }}}}\n", outputs)
        # hrx-suites: the scope's on the events it decides, else detect's;
        # none on the weekly run.
        expr = tmq.value(self.changes, "hrx-suites", 6)
        for event in tmq.EVENTS:
            for weekly in ("false", "true"):
                for release in (False, True):
                    for scope in ("chat", ""):
                        with self.subTest(event=event, weekly=weekly, release=release, scope=scope):
                            ctx = tmq.context(event)
                            ctx["inputs"] = {"release": release}
                            ctx["steps"] = {"packaging": {"outputs": {"weekly": weekly}},
                                            "detect": {"outputs": {"hrx-suites": "chat,prefix_cache"}},
                                            "scope": {"outputs": {"hrx-suites": scope}}}
                            want = ("" if weekly == "true" else
                                    "chat" if scope and not release and event in ("pull_request", "merge_group", "push")
                                    else "chat,prefix_cache")
                            self.assertEqual(tmq.text(tmq.render(expr, ctx)), want)

    def test_the_permissions(self):
        self.assertEqual(tmq.permissions(self.changes, 4)["issues"], "read")
        # The merge queue's scope reads the pull request's run's npu-scope
        # artifact, its selection record.
        self.assertEqual(tmq.permissions(self.changes, 4)["actions"], "read")
        release = tmq.read(REPO / ".github/workflows/release.yml")
        self.assertEqual(tmq.permissions(tmq.jobs(release)["build-and-test"], 4)["issues"], "read")

    def test_the_carried_push_leaves_out_what_the_scope_skips(self):
        """The push's own HRX suites, which the changes job's hrx-suites
        gives a push to main: none when the scope skips Test Windows HRX,
        its narrower set when it has one (so an anchor narrowed the same way
        carries the chat part), else detect's."""
        carry = tmq.step(self.changes, "Carried push")
        hrx, source = tmq.value(carry, "HRX_SUITES", 10), tmq.value(carry, "SOURCE", 10)
        output = tmq.value(self.changes, "hrx-suites", 6)
        for runs, narrowed, want in (("false", "", ""), ("true", "", "chat,prefix_cache"),
                                     ("", "", "chat,prefix_cache"), ("true", "chat", "chat"), ("", "chat", "chat"),
                                     ("false", "chat", "")):
            with self.subTest(runs=runs, narrowed=narrowed):
                ctx = tmq.context("push")
                ctx["steps"] = {"scope": {"outputs": {"win-hrx-runs": runs, "hrx-suites": narrowed}},
                                "detect": {"outputs": {"hrx-suites": "chat,prefix_cache"}},
                                "packaging": {"outputs": {"weekly": "false"}}}
                self.assertEqual(tmq.text(tmq.render(hrx, ctx)), want)
                if runs != "false":
                    self.assertEqual(tmq.text(tmq.render(output, ctx)), want)
        # So the judge asks a narrowed push for Test Windows HRX's chat part
        # alone, which a run narrowed the same way passed.
        import argparse
        import push_carry
        args = argparse.Namespace(suites="all", hrx_suites="chat", source="false", hipep="false")
        self.assertEqual(push_carry.push_parts(args, [])["hrx"], ["Test Windows HRX (chat)"])
        for tests, detect, want in (("false", "true", "false"), ("true", "true", "true"), ("", "true", "true"),
                                    ("", "false", "false"), ("true", "false", "false")):
            ctx = tmq.context("push")
            ctx["steps"] = {"scope": {"outputs": {"source-tests": tests}}, "detect": {"outputs": {"source": detect}}}
            self.assertEqual(tmq.text(tmq.render(source, ctx)), want, (tests, detect))

    @unittest.skipUnless(BASH and JQ, "needs bash and jq")
    def test_the_description_and_the_labels(self):
        """The pull request is read once, into a file; its body goes to the
        description file and its label names, a comma or line break in one
        made a space, to the labels output, and read is "true" once both
        are. A failed read warns and leaves all unset; labels that do not
        parse leave the description's outputs alone (the Test models line
        still reads) but not read (OptIn.test_what_a_failed_read_gives_the_scope
        follows these outputs into the scope)."""
        pull = {"body": "Fixes #12\nTest models: qwen3:0.6b\n$(touch pwned)",
                "labels": [{"name": "run-windows"}, {"name": "a,b"}, {"name": "x\ny"}]}
        for what, given in (("read", pull), ("the API fails", None),
                            ("labels that do not parse", dict(pull, labels=["run-windows"]))):
            with self.subTest(what=what):
                tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tmp, True)
                res, lines = description_step(tmp, given)
                runner = tmp / "runner"
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertFalse((tmp / "pwned").exists())
                self.assertFalse((runner / "pull.json").exists())
                if given is None:
                    self.assertEqual(lines, [])
                    self.assertIn("::warning title=Test models::cannot read the description", res.stdout)
                    self.assertIn("the NPU scope counts it as opted in", res.stdout)
                    continue
                self.assertEqual((runner / "pr-body.md").read_text(encoding="utf-8"), pull["body"] + "\n")
                if what == "read":
                    self.assertEqual(lines, [f"file={runner / 'pr-body.md'}", "labels=run-windows,a b,x y",
                                             "read=true", "line=true"])
                    continue
                self.assertEqual(lines, [f"file={runner / 'pr-body.md'}", "line=true"])
                self.assertIn("::warning title=NPU scope::cannot read the labels of pull request #7", res.stdout)

    @unittest.skipUnless(BASH, "needs bash")
    def test_mains_packages_with_a_windows_job_the_scope_skipped(self):
        """A pull request that tested main's packages passes with a Windows
        job the scope left out (skipped), and fails with one it did not."""
        step = tmq.step(tmq.job(self.wf, "summary"), "Main's packages")
        script = "\n".join(l[10:] for l in step.split("        run: |\n", 1)[1].splitlines())
        for name, kind in (("WIN_XRT_TESTS", "win-xrt-runs"), ("WIN_HRX_TESTS", "win-hrx-runs")):
            expr = tmq.value(step, name, 10)
            for runs, want in (("false", "false"), ("true", "true"), ("", "true")):
                ctx = tmq.context("pull_request", outputs={kind: runs, "hrx-suites": "chat"})
                self.assertEqual(tmq.text(tmq.render(expr, ctx)), want, (name, runs))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        tests = ("LXRT:test-lin-xrt-portable=success WXRT:test-win-xrt=skipped LHRX:test-lin-hrx-portable=success "
                 "WHRX:test-win-hrx=skipped HIPEP:test-win-hipep=skipped")
        builds = ("build-lin-xrt-portable=skipped build-lin-hrx-portable=skipped build-win-xrt=skipped "
                  "build-win-hrx=skipped")
        for wanted, rc in (("false", 0), ("true", 1)):
            with self.subTest(wanted=wanted):
                env = {"PATH": os.environ["PATH"], "EVENT": "pull_request", "CI_ONLY": "false", "BUILD": "false",
                       "REUSE_RUN": "42", "REUSE_SHA": "a" * 40, "GATE_OPEN": "true", "XRT_TESTS": "true",
                       "HRX_TESTS": "true", "WIN_XRT_TESTS": wanted, "WIN_HRX_TESTS": wanted, "HIPEP_TESTS": "false",
                       "BUILDS": builds, "TESTS": tests, "GITHUB_STEP_SUMMARY": str(tmp / "s.md"),
                       "GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": REPOSITORY}
                res = subprocess.run([BASH, "--noprofile", "--norc", "-e", "-c", script], env=env,
                                     capture_output=True, text=True)
                self.assertEqual(res.returncode, rc, res.stdout + res.stderr)
                self.assertEqual("test-win-xrt was skipped" in res.stdout, rc == 1)
                self.assertEqual("test-win-hrx was skipped" in res.stdout, rc == 1)


if __name__ == "__main__":
    unittest.main()
