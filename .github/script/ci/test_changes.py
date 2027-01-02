"""Tests for changes.py: python3 .github/script/ci/test_changes.py"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import re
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

SCRIPT = HERE / "changes.py"


def cli(*args: str, env: dict | None = None) -> dict[str, str]:
    """Runs changes.py and returns its key=value lines."""
    res = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                         env=env, check=True)
    return dict(l.split("=", 1) for l in res.stdout.splitlines() if "=" in l and ":" not in l.split("=")[0])


def families(out: dict[str, str]) -> set[str]:
    return set(filter(None, out["families"].split(",")))


def one_model(out: dict[str, str]) -> set[str]:
    return set(filter(None, out["one_model_families"].split(",")))


def kernel_models(out: dict[str, str]) -> set[str]:
    return set(filter(None, out["kernel_models"].split(",")))


def engine_fams(engine: str, users: bool = False) -> set[str]:
    """The families the checkout's engines.json gives a dev-kit engine; with
    users, also those of every engine using it (what a change to its source
    tests: devkit_families)."""
    engines = changes.load_devkit_engines()
    return {f for e in (engines.with_users({engine}) if users else {engine}) for f in engines.families(e)}


def frontend_fams(name: str) -> set[str]:
    """The families the frontend modeling_<name> serves, in the checkout
    (changes.family_tables)."""
    return set(changes.checkout_family_tables().frontend(name) or ())


class FakeGit:
    """Stands in for changes.Git: fixed file contents and changed lines, and
    with blobs (path -> blob id) the head's blob ids (head_blobs: "" for a
    path it lacks); without, git cannot tell them."""

    def __init__(self, base=None, head=None, lines="", blobs=None):
        self.contents = {"base": base or {}, "head": head or {}}
        self.lines = lines
        self.blob_ids = blobs

    def show(self, side, path):
        return self.contents[side].get(path)

    def changed_lines(self, paths):
        return self.lines

    def head_blobs(self, paths):
        return None if self.blob_ids is None else {p: self.blob_ids.get(p, "") for p in paths}


def listed_test_scripts(workflow: str) -> list[str]:
    """The paths of the block build-and-test.yml anchors as &test-scripts (the
    changes job's Collect test scripts), one a line; it must be anchored once."""
    lines = workflow.split("\n")
    at = [i for i, line in enumerate(lines) if line.rstrip().endswith(": &test-scripts |")]
    assert len(at) == 1 and workflow.count("&test-scripts") == 1, at
    indent = len(lines[at[0]]) - len(lines[at[0]].lstrip())
    out = []
    for line in lines[at[0] + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        if line.strip():
            out.append(line.strip())
    return out


def catalog(**entries) -> str:
    """model_list.json text from id=(name, family) pairs, ids spelled name__tag."""
    models: dict = {}
    for mid, (name, family) in entries.items():
        base, tag = mid.split("__")
        models.setdefault(base, {})[tag] = {"name": name, "details": {"family": family}}
    return json.dumps({"model_path": "models", "models": models})


class SwapVerified(unittest.TestCase):
    """--swap-verified true (devkit_swap.py verify accepted the head): the
    run builds and tests nothing again; devkit-static still runs."""

    FILES = ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "flm-dev-kit/FLM_Xclbin/README.md",
             "src/lib/xrt/libqwen3_npu.so", "src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin",
             "src/runner/runner.cpp", ".github/workflows/build-and-test.yml")

    def test_skips_everything_but_devkit_static(self):
        out = cli("--files", *self.FILES, "--swap-verified", "true")
        self.assertEqual({k: out[k] for k in ("run_tests", "suites", "families", "hipep", "new_models",
                                              "devkit", "devkit_catalog", "devkit_areas", "devkit_families",
                                              "devkit_stage", "devkit_bench", "swap_verified")},
                         {"run_tests": "false", "suites": "none", "families": "", "hipep": "false",
                          "new_models": "", "devkit": "false", "devkit_catalog": "true", "devkit_areas": "",
                          "devkit_families": "", "devkit_stage": "false", "devkit_bench": "false",
                          "swap_verified": "true"})
        self.assertIn("verified dev-kit swap", out["summary"])

    def test_default_and_false_change_nothing(self):
        plain = cli("--files", *self.FILES)
        self.assertEqual(plain["swap_verified"], "false")
        self.assertEqual(plain["run_tests"], "true")
        self.assertEqual(plain["devkit_stage"], "true")
        self.assertEqual(cli("--files", *self.FILES, "--swap-verified", "false"), plain)
        self.assertEqual(cli("--files", *self.FILES, "--swap-verified", ""), plain)

    def test_decision(self):
        d = changes.decide(list(self.FILES))
        d.skip_for_swap()
        self.assertFalse(d.devkit_stage() or d.bench() or d.runs_hipep())
        self.assertEqual(d.outputs()["source"], "false")
        self.assertTrue(d.devkit_catalog)

    def test_carried_from_a_swap(self):
        # devkit_swap.py verify --carry: the head is no swap commit, but
        # carries the verdict of one. Everything is skipped as for the swap
        # commit itself, and the reasons and summary name it.
        swap = "a1b2c3d4e5" + "f" * 30
        out = cli("--files", *self.FILES, "--swap-verified", "true", "--swap-carried", swap)
        verified = cli("--files", *self.FILES, "--swap-verified", "true")
        self.assertEqual({k: v for k, v in out.items() if k not in ("swap_carried", "summary")},
                         {k: v for k, v in verified.items() if k not in ("swap_carried", "summary")})
        self.assertEqual((out["swap_verified"], out["swap_carried"], verified["swap_carried"]), ("true", swap, ""))
        self.assertIn("carried from swap a1b2c3d4e5", out["summary"])
        d = changes.decide(list(self.FILES))
        d.skip_for_swap(swap)
        self.assertTrue(any("carried from swap a1b2c3d4e5" in r for r in d.reasons), d.reasons)

    def test_carried_needs_verified(self):
        # Without --swap-verified true the name changes nothing; a value
        # that is no commit id is refused (it goes to $GITHUB_OUTPUT).
        plain = cli("--files", *self.FILES)
        self.assertEqual(cli("--files", *self.FILES, "--swap-carried", "a" * 40), plain)
        with self.assertRaises(subprocess.CalledProcessError):
            cli("--files", *self.FILES, "--swap-verified", "true", "--swap-carried", "abc\nrun_tests=false")


class SourceBuild(unittest.TestCase):
    """The models-from-source and model-extension jobs run only for what they
    build or load beyond the prebuilt-engine packages (SOURCE_BUILD and the
    headers source_build_headers finds)."""

    def source(self, *files: str) -> bool:
        return changes.decide(list(files)).outputs()["source"] == "true"

    def test_the_gemma4e_source_path_runs_them(self):
        for f in ("src/detail/x.cpp", "src/detail/gemma4e_npu/gemma4e_npu.cpp", "src/detail/CMakeLists.txt",
                  "src/test/model_extension_gemma4e/model_extension.cpp",
                  "src/test/model_extension_consumer/provider.c",
                  "src/schemas/model-extension-manifest-v1.schema.json",
                  "src/cmake/FastFlowLMModelExtension.cmake", "src/cmake/FastFlowLMModelExtensionConfig.cmake.in",
                  "src/cmake/FlmImageCodecs.cmake", "src/CMakeLists.txt",
                  "src/include/models/gemma4e/gemma4e_payload.hpp",
                  "src/common/AutoModel/modeling_gemma4e.cpp", "src/common/AutoModel/modeling_gemma4e_audio.cpp",
                  "src/include/AutoModel/modeling_gemma4e.hpp",
                  "src/common/AutoModel/model_extension_backend.cpp", "src/include/AutoModel/model_extension.h",
                  "src/common/AutoEmbeddingModel/model_extension_embedding.cpp",
                  "src/lib/xrt/libq4_npu_eXpress.so", "src/lib/xrt/mha.lib", "src/lib/hrx/libaiebu.a",
                  # Headers the engine and the bundle compile.
                  "src/include/npu_utils/npu_utils.hpp", "src/include/typedef.hpp",
                  "third_party/tokenizers-cpp",
                  ".github/workflows/lin-build.yml", ".github/workflows/win-build.yml",
                  ".github/workflows/model-extension-build.yml", ".github/actions/win-build/action.yml",
                  ".github/script/ci/setup_windows_deps.ps1",
                  # The shared sources the bundle's CMakeLists.txt compiles in, and the codecs'.
                  "src/common/chat/chat_gemma4_tools.cpp", "src/common/chat/chat_continue.cpp",
                  "src/common/image/image_reader.cpp", "src/common/image_process_utils/imageprocAVX512.cpp",
                  "src/common/audio/audio_decoder.cpp", "src/common/audio_process_utils/audioproc.cpp",
                  "src/include/lodepng/lodepng.cpp",
                  # The loader and the --model-extension option that feed the extension.
                  "src/common/AutoModel/model_frontend.cpp", "src/include/AutoModel/model_frontend.hpp",
                  "src/include/AutoModel/model_catalog_overlay.hpp", "src/src/main.cpp",
                  "src/include/program_args.hpp", "src/include/utils/vm_args.hpp",
                  # The jobs' wiring (build-and-test.yml with no git to read its lines:
                  # BuildAndTestSource has the jobs on their path).
                  ".github/workflows/build-and-test.yml", ".github/actions/npu-test/action.yml",
                  ".github/actions/win-msi/action.yml"):
            with self.subTest(f=f):
                self.assertTrue(self.source(f))

    def test_other_shared_code_and_other_families_leave_them_out(self):
        for f in ("src/lib/xrt/libqwen3_npu.so", "src/lib/xrt/qwen3_npu.dll", "src/server/rest_handler.cpp",
                  "src/server/server.cpp", "src/common/oga/x.cpp", "src/common/AutoModel/modeling_qwen3.cpp",
                  "src/common/AutoModel/modeling_gemma4e_dflash.cpp", "src/include/models/gemma4e_flash/x.hpp",
                  "src/lib/xrt/libgemma4e_npu.so", "src/common/whisper/whisper.cpp",
                  ".github/script/npu_test/suites/chat.py", ".github/script/npu_test/harness.py",
                  "src/common/utils.cpp", "src/common/chat/chat_parser.cpp",
                  ".github/workflows/cpu-tests.yml", ".github/actions/install-package/action.yml",
                  "src/model_list.json", "docs/index.md",
                  # The code that computes the source output, as changes.py itself
                  # (test_merge_queue.py runs detect-changes' tier step for every event).
                  ".github/actions/detect-changes/action.yml", ".github/script/ci/changes.py"):
            with self.subTest(f=f):
                self.assertFalse(self.source(f))

    def test_unknown_or_no_files_run_them(self):
        self.assertEqual(changes.decide(None).outputs()["source"], "true")
        self.assertEqual(changes.decide([]).outputs()["source"], "true")
        self.assertEqual(cli("--base", "0" * 40, "--head", "HEAD")["source"], "true")

    def test_nothing_built_runs_none(self):
        self.assertEqual(cli("--files", "src/detail/README.md")["source"], "false")

    def test_headers_follow_the_includes(self):
        headers = changes.source_build_headers(changes.REPO_ROOT)
        for h in ("src/include/models/gemma4e/flm/aie2p/gemma4e_npu.hpp", "src/include/AutoModel/model_extension.h",
                  "src/include/tensor_utils/q4_npu_eXpress.hpp"):
            with self.subTest(h=h):
                self.assertIn(h, headers)
        self.assertFalse([h for h in headers if h.startswith(("src/server/", "src/common/oga/", "src/detail/"))])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src/detail/e").mkdir(parents=True)
            (root / "src/include/sub").mkdir(parents=True)
            (root / "src/detail/e/a.cpp").write_text('#include "sub/b.hpp"\n', encoding="utf-8")
            (root / "src/include/sub/b.hpp").write_text('  #  include "c.hpp"\n', encoding="utf-8")
            (root / "src/include/sub/c.hpp").write_text("", encoding="utf-8")
            (root / "src/include/d.hpp").write_text("", encoding="utf-8")
            self.assertEqual(changes.source_build_headers(root),
                             {"src/include/sub/b.hpp", "src/include/sub/c.hpp"})

    def test_cmake_named_sources_and_their_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ("src/detail", "src/test/model_extension_gemma4e", "src/common/chat", "src/include/chat",
                      "src/cmake", "src/include/lodepng"):
                (root / d).mkdir(parents=True)
            (root / "src/detail/CMakeLists.txt").write_text("", encoding="utf-8")
            (root / "src/test/model_extension_gemma4e/CMakeLists.txt").write_text(
                'add_library(x SHARED\n  "${FLM_SOURCE_DIR}/common/chat/t.cpp"\n'
                '  "${FLM_SOURCE_DIR}/detail/g/*.cpp"\n  "${FLM_SOURCE_DIR}/gone.cpp")\n', encoding="utf-8")
            (root / "src/cmake/FlmImageCodecs.cmake").write_text(
                "target_sources(c INTERFACE ${CMAKE_CURRENT_LIST_DIR}/../include/lodepng/lodepng.cpp)\n",
                encoding="utf-8")
            (root / "src/common/chat/t.cpp").write_text('#include "chat/t.hpp"\n', encoding="utf-8")
            (root / "src/include/chat/t.hpp").write_text("", encoding="utf-8")
            (root / "src/include/lodepng/lodepng.cpp").write_text("", encoding="utf-8")
            self.assertEqual(changes.source_build_headers(root),
                             {"src/common/chat/t.cpp", "src/include/chat/t.hpp", "src/include/lodepng/lodepng.cpp"})


class Cli(unittest.TestCase):
    def test_docs_only(self):
        out = cli("--files", "docs/docs/models/d3.md", "README.md", "src/README.md",
                  "assets/logo.png", "src/tb_files/panda.png", "src/iceCream.jpg",
                  "src/home_install.sh~", ".github/ISSUE_TEMPLATE/bug.yml", "src/wix/.gitignore",
                  ".github/script/npu_test/README.md")
        self.assertEqual(out["run_tests"], "false")
        self.assertEqual(out["families"], "")
        self.assertEqual(out["asr_full"], "false")

    def test_packaged_text_runs(self):
        for f in ("src/CMakeLists.txt", "hrx-integration/x.patch"):
            self.assertEqual(cli("--files", f)["run_tests"], "true", f)

    def test_package_plan_only_builds_and_tests_nothing(self):
        """Installer inputs, third-party notices and package checks: the packages
        build, but no NPU suite or HIPEP runs for them."""
        for f in ("THIRD_PARTY_NOTICES.txt", "debian/control",
                  "debian/rules", "src/wix/flm.wxs", "src/inno/get_files.bat",
                  ".github/actions/win-msi/action.yml", ".github/actions/remove-package/action.yml",
                  ".github/script/ci/check_no_copyleft_libs.sh"):
            with self.subTest(f=f):
                out = cli("--files", f)
                self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit"]),
                                 ("true", "none", "false", "false"))
                self.assertIn("packaging only", out["summary"])
        # Beside code, the code decides.
        out = cli("--files", "debian/control", "src/lib/xrt/libqwen3_npu.so")
        self.assertEqual((out["suites"], out["hipep"]), ("chat,prefix_cache,api", "false"))
        out = cli("--files", "debian/control", "src/server/server.cpp")
        self.assertEqual((out["suites"], out["hipep"]), ("all", "true"))
        # With dev-kit files staged, the staged packages are NPU-tested.
        out = cli("--files", "debian/control", "flm-dev-kit/FLM_DLL/engines.json")
        self.assertEqual((out["suites"], out["devkit_stage"]), ("none", "true"))
        self.assertIn("NPU-tested for them", out["summary"])
        # Not a licence file elsewhere in the tree.
        self.assertEqual(cli("--files", "third_party/curl/COPYING")["suites"], "all")

    def test_files_build_and_test_does_not_use(self):
        """Other workflows, scan configs, CI unit tests, CPU-tested and
        hand-run test programs, developer scripts: nothing, and no dev-kit area."""
        for f in (".github/workflows/smolvla-package.yml", ".github/workflows/cpu-tests.yml",
                  ".github/workflows/pr-security-scan.yml", ".github/workflows/weekly-security-scan.yml",
                  ".github/workflows/build-container.yml", ".github/workflows/release.yml", "Dockerfile",
                  ".github/dependabot.yml", ".github/actionlint.yaml", ".github/scan_tools_configs/trivy.yml",
                  ".github/script/ci/test_changes.py", ".github/script/ci/test_devkit_check.py",
                  ".github/script/ci/check_internal_refs.py", ".github/script/ci/oga_hipep_tests.ps1",
                  ".github/script/ci/merge_reports.py", ".github/ci/budgets.yml",
                  ".github/script/ci/carry_verdict.py",
                  ".github/script/npu_test/tools/make_vision_assets.py",
                  ".github/script/npu_test/tools/build_asr_eval.py",
                  ".github/script/npu_test/assets/test_image2.jpg", ".github/script/assets/d3_goldens_flash.jsonl",
                  "src/home_install.sh", "src/update_qwen35.sh", "src/WinSetup.ps1", "src/CMakeSettings.json",
                  "src/inno/flm.iss", "src/tests/hrx_exe_key_test.cpp", "src/test/CMakeLists.txt",
                  "src/test/common.mk", "src/test/chat_tools/test.cpp", "src/test/oga_hipep/test_oga_hipep.cpp",
                  "src/test/model_frontend/fake_model_extension.c", "src/test/gemma4_core/t.cpp",
                  "src/test/qwen3_asr_npu/t.cpp", "src/test/d3_contract/t.cpp", "src/test/d3_video/test_x.cpp",
                  "src/test/phi4_core/test_model_downloader.cpp"):
            with self.subTest(f=f):
                out = cli("--files", f)
                self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit"],
                                  out["families"], out["asr_full"]), ("false", "none", "false", "false", "", "false"))
        # PR #1118: a SmolVLA pybind fix and its standalone workflow.
        out = cli("--files", ".github/workflows/smolvla-package.yml",
                  "flm-dev-kit/FLM_Pybind/SmolVLA/src/SmolVLA/vlm/language/SmolVLA_language.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit_areas"], out["devkit_bench"]),
                         ("false", "none", "false", "pybind", "false"))
        out = cli("--files", ".github/workflows/devkit-bench.yml", ".github/workflows/cpu-tests.yml")
        self.assertEqual(out["run_tests"], "false")
        self.assertIn("bench CI and files Build and Test does not use", out["summary"])
        # merge_reports.py's other side, the harness that writes the reports, runs every suite.
        self.assertEqual(cli("--files", ".github/script/ci/merge_reports.py",
                             ".github/script/npu_test/harness.py")["suites"], "all")
        # Beside product code, the product code decides.
        out = cli("--files", ".github/workflows/cpu-tests.yml", "src/lib/xrt/libqwen3_npu.so")
        self.assertEqual((out["run_tests"], out["suites"]), ("true", "chat,prefix_cache,api"))
        # What a Build and Test job reads from src/test keeps its suite.
        for f, suites in (("src/test/openai_api_test/test_errors.py", "api"),
                          ("src/test/d3_video/fixtures/h264.mp4", "decision"),
                          ("src/test/model_extension_gemma4e/model-list.json", "chat")):
            with self.subTest(f=f):
                self.assertEqual(cli("--files", f)["suites"], suites)
        # The image the chat suite reads.
        self.assertEqual(cli("--files", ".github/script/npu_test/assets/test_image1.jpg")["suites"], "chat")

    def test_the_extension_bundle_runs_no_hipep(self):
        out = cli("--files", "src/test/model_extension_consumer/main.cpp")
        self.assertEqual((out["suites"], out["hipep"]), ("chat", "false"))

    def test_hipep_machines_run_only_hipep(self):
        for f in (".github/hipep-machines.json", ".github/script/ci/hipep_machines.py"):
            with self.subTest(f=f):
                out = cli("--files", f)
                self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit"]),
                                 ("true", "none", "true", "false"))

    def test_ci_build_and_test_does_not_use_runs_nothing(self):
        """PR #1124: a new standalone workflow pair and its script, which no
        Build and Test workflow or action names. Nothing runs, whatever the
        devkit- prefix of the names."""
        files = (".github/workflows/devkit-auto-swap.yml", ".github/workflows/devkit-swap-review.yml",
                 ".github/script/ci/devkit_auto_swap.py", ".github/script/ci/test_devkit_auto_swap.py",
                 "flm-dev-kit/AGENTS.md")
        out = cli("--files", *files)
        self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit"], out["devkit_bench"]),
                         ("false", "none", "false", "false", "false"))
        for f in (".github/workflows/new.yml", ".github/actions/new-thing/action.yml",
                  ".github/script/ci/new_helper.py"):
            with self.subTest(f=f):
                self.assertEqual(cli("--files", f)["run_tests"], "false")
        # A script Build and Test runs, deleted in the change: still tested.
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(changes.REPO_ROOT / ".github", Path(tmp) / ".github")
            (Path(tmp) / ".github/script/ci/setup_windows_deps.ps1").unlink()
            changes.build_and_test_closure.cache_clear()
            d = changes.decide([".github/script/ci/setup_windows_deps.ps1"], repo=Path(tmp))
            changes.build_and_test_closure.cache_clear()
            self.assertTrue(d.run_tests)
        # What Build and Test uses keeps its rules.
        for f in (".github/workflows/lin-build.yml", ".github/actions/npu-test/action.yml",
                  ".github/script/ci/setup_windows_deps.ps1", ".github/script/ci/devkit_swap.py"):
            with self.subTest(f=f):
                self.assertEqual(cli("--files", f)["run_tests"], "true")

    def test_build_and_test_closure(self):
        c = changes.build_and_test_closure()
        for path in (".github/workflows/build-and-test.yml", ".github/workflows/lin-build.yml",
                     ".github/workflows/win-build.yml", ".github/workflows/devkit-engines.yml",
                     ".github/workflows/devkit-xclbins.yml", ".github/workflows/model-extension-build.yml",
                     ".github/workflows/devkit-bench.yml", ".github/actions/npu-test/",
                     ".github/actions/detect-changes/", ".github/script/ci/changes.py",
                     ".github/script/ci/devkit_check.py", ".github/script/ci/setup_windows_deps.ps1"):
            with self.subTest(path=path):
                self.assertIn(path, c)
        for path in (".github/workflows/cpu-tests.yml", ".github/workflows/release.yml",
                     ".github/workflows/smolvla-package.yml"):
            with self.subTest(path=path):
                self.assertNotIn(path, c)
        # Every action is used by Build and Test, or by a workflow outside it
        # (sign-dlls and sign-msi: signing-test.yml, and later release.yml).
        root = changes.REPO_ROOT
        others = " ".join(p.read_text(encoding="utf-8", errors="replace")
                          for p in (root / ".github/workflows").glob("*.y*ml")
                          if f".github/workflows/{p.name}" not in c)
        for d in (root / ".github/actions").iterdir():
            with self.subTest(action=d.name):
                self.assertTrue(f".github/actions/{d.name}/" in c or f"./.github/actions/{d.name}\n" in others,
                                f"{d.name}: no workflow uses it")

    def test_closure_follows_uses_names_and_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".github/workflows").mkdir(parents=True)
            (repo / ".github/actions/a").mkdir(parents=True)
            (repo / ".github/script/ci").mkdir(parents=True)
            self.assertIsNone(changes.build_and_test_closure(repo))
            changes.build_and_test_closure.cache_clear()
            (repo / ".github/workflows/build-and-test.yml").write_text(
                "jobs:\n  b:\n    uses: ./.github/workflows/called.yml\n")
            (repo / ".github/workflows/called.yml").write_text(
                "steps:\n  - uses: ./.github/actions/a\n")
            (repo / ".github/workflows/alone.yml").write_text("run: python3 alone.py\n")
            (repo / ".github/actions/a/action.yml").write_text("run: python3 .github/script/ci/top.py\n")
            (repo / ".github/script/ci/top.py").write_text("import helper\n")
            (repo / ".github/script/ci/helper.py").write_text("x = 1\n")
            (repo / ".github/script/ci/alone.py").write_text("x = 2\n")
            (repo / ".github/script/ci/top_extra.py").write_text("x = 3\n")
            c = changes.build_and_test_closure(repo)
            self.assertEqual(c, frozenset({
                ".github/workflows/build-and-test.yml", ".github/workflows/called.yml", ".github/actions/a/",
                ".github/script/ci/top.py", ".github/script/ci/helper.py"}))
            self.assertTrue(changes.unused_ci(".github/workflows/alone.yml", c))
            self.assertTrue(changes.unused_ci(".github/script/ci/alone.py", c))
            self.assertFalse(changes.unused_ci(".github/actions/a/run.sh", c))
            self.assertFalse(changes.unused_ci("src/server/server.cpp", c))
            self.assertFalse(changes.unused_ci(".github/workflows/alone.yml", None))
            # Wiring a script into Build and Test (in the head checkout) brings it in.
            changes.build_and_test_closure.cache_clear()
            (repo / ".github/workflows/build-and-test.yml").write_text(
                "jobs:\n  b:\n    uses: ./.github/workflows/called.yml\n  c:\n    run: python3 alone.py\n")
            self.assertIn(".github/script/ci/alone.py", changes.build_and_test_closure(repo))
            # Deleted while Build and Test still names it: the reference keeps it in, so it is
            # tested (and fails there); a workflow it still calls likewise.
            (repo / ".github/script/ci/helper.py").unlink()
            (repo / ".github/script/ci/top.py").write_text("x = 4  # runs gone_now.py\n")
            (repo / ".github/workflows/called.yml").write_text(
                "steps:\n  - uses: ./.github/actions/a\n  - uses: ./.github/workflows/missing.yml\n")
            changes.build_and_test_closure.cache_clear()
            c = changes.build_and_test_closure(repo, frozenset({"gone_now.py", "really_gone.py"}))
            self.assertIn(".github/script/ci/gone_now.py", c)
            self.assertIn(".github/workflows/missing.yml", c)
            self.assertNotIn(".github/script/ci/really_gone.py", c)
            # A file below a script/ci subdirectory counts as used.
            self.assertFalse(changes.unused_ci(".github/script/ci/lib/h.py", c))
        changes.build_and_test_closure.cache_clear()

    def test_outside_build_and_test(self):
        # What decide() sets aside, and devkit_swap.py verify --carry lets a
        # push after a swap commit change: documentation is NON_CODE's.
        files = [".github/script/ci/test_new.py", ".github/workflows/cpu-tests.yml", ".github/workflows/new.yml",
                 "src/test/x/y.cpp", ".github/script/ci/devkit_swap.py", ".github/workflows/lin-build.yml",
                 "docs/a.md", "src/server/server.cpp"]
        self.assertEqual(changes.outside_build_and_test(files),
                         {".github/script/ci/test_new.py", ".github/workflows/cpu-tests.yml",
                          ".github/workflows/new.yml", "src/test/x/y.cpp"})

    def test_ci_scripts_outside_the_closure_have_a_caller(self):
        """A script/ci file Build and Test does not use is a test, or another
        workflow names it: anything else is dead, or called in a way the
        closure cannot see (a name built at run time), so look at it."""
        root = changes.REPO_ROOT
        c = changes.build_and_test_closure()
        others = " ".join(p.read_text(encoding="utf-8", errors="replace")
                          for p in (root / ".github/workflows").glob("*.y*ml")
                          if f".github/workflows/{p.name}" not in c)
        for p in sorted((root / ".github/script/ci").iterdir()):
            path = f".github/script/ci/{p.name}"
            if p.is_file() and path not in c and not p.name.startswith("test_"):
                with self.subTest(path=path):
                    self.assertIn(p.name, others, f"{path}: no Build and Test file or other workflow names it")

    def test_every_workflow_is_classified(self):
        """A new workflow is either called by Build and Test, the dev-kit or
        bench CI, or listed in OUTSIDE_BUILD_AND_TEST: decide where it goes."""
        root = changes.REPO_ROOT
        called = set(re.findall(r"uses: \./\.github/workflows/([\w-]+\.yml)",
                                (root / ".github/workflows/build-and-test.yml").read_text(encoding="utf-8")))
        for wf in sorted((root / ".github/workflows").glob("*.yml")):
            path = f".github/workflows/{wf.name}"
            with self.subTest(path=path):
                self.assertTrue(wf.name in called or wf.name == "build-and-test.yml"
                                or changes.OUTSIDE_BUILD_AND_TEST.match(path) or changes.BENCH_CI.match(path)
                                or changes.DEVKIT_CI.match(path) or changes.devkit_only_areas(path) is not None,
                                f"{path}: add it to OUTSIDE_BUILD_AND_TEST if Build and Test does not run it")

    def test_ci_alert_tests_nothing(self):
        """ci-alert.yml and its script read Build and Test's runs and run none
        of its jobs; a comment naming the script must not pull it in."""
        for f in (".github/script/ci/ci_alert.py", ".github/workflows/ci-alert.yml",
                  ".github/script/npu_test/known_failures.json"):
            with self.subTest(path=f):
                out = cli("--files", f)
                self.assertEqual((out["run_tests"], out["devkit_areas"]), ("false", ""))

    def test_src_test_paths_ci_reads_are_not_outside(self):
        """Every src/test path a workflow or action other than cpu-tests.yml
        names stays in NPU_TEST_INPUTS, so its change still runs its suite."""
        root = changes.REPO_ROOT
        # The CI manifest names src/test paths as rules for them, not as
        # paths a job reads.
        files = [p for p in (root / ".github").rglob("*") if p.suffix in (".yml", ".yaml", ".ps1", ".sh")
                 and p.name != "cpu-tests.yml" and p.name != "oga_hipep_tests.ps1"
                 and p != root / ".github" / "ci" / "manifest.yml"]
        for p in files:
            for m in re.finditer(r"src[/\\]test[/\\]([\w./\\-]+)", p.read_text(encoding="utf-8", errors="replace")):
                path = "src/test/" + m.group(1).replace("\\", "/").rstrip("/.") + "/"
                with self.subTest(file=str(p.relative_to(root)), path=path):
                    self.assertFalse(changes.OUTSIDE_BUILD_AND_TEST.match(path),
                                     f"{path} is read by {p.relative_to(root)}: add it to NPU_TEST_INPUTS")

    def test_mixed(self):
        out = cli("--files", "docs/index.md", "src/runner/runner.cpp")
        self.assertEqual(out["run_tests"], "true")
        self.assertEqual(families(out), set())
        self.assertEqual(out["asr_full"], "false")

    def test_engine_library_maps_to_every_family_it_serves(self):
        out = cli("--files", "src/lib/hrx/libqwen3_npu.so")
        self.assertEqual(families(out), engine_fams("qwen3_npu"))
        self.assertGreater(len(families(out)), 1)
        self.assertEqual(families(cli("--files", "src/lib/xrt/llama_npu.dll")), engine_fams("llama_npu"))

    def test_engine_paths(self):
        cases = {
            "src/include/AutoModel/modeling_lfm2.hpp": frontend_fams("lfm2"),
            # d1 runs on the lfm3 engine library, but not through its frontend (OneModelFamilies).
            "src/common/AutoModel/modeling_lfm3.cpp": frontend_fams("lfm3"),
            "src/lib/hrx/liblfm3_npu.so": engine_fams("lfm3_npu"),
            "src/common/AutoModel/modeling_qwen3vl_image.cpp": frontend_fams("qwen3vl"),
            # One file, two frontends: Gemma4e_DFlash and Gemma4e_DFlash_Flash (FRONTEND_SOURCES).
            "src/common/AutoModel/modeling_gemma4e_dflash.cpp": frontend_fams("gemma4e_dflash"),
            "src/lib/hrx/gemma4e_dflash.dll": engine_fams("gemma4e_dflash"),
            "src/include/models/gemma_text/flm/aie2p/gemma_text_gemm.hpp": engine_fams("gemma_text_npu"),
            "src/include/models/qwen3/core/x.hpp": {"qwen3"},
            "src/common/models/qwen35/core/dev04/a.cpp": {"qwen3.5"},
            "src/detail/gemm/gemm.cpp": {"gemma4e", "gemma4e-flash"},
            "src/xclbins/Gemma3-4B-NPU2/a.xclbin": {"gemma3"},
            "src/common/AutoEmbeddingModel/modeling_gemma_embedding.cpp": {"embed-gemma"},
            "src/common/AutoEmbeddingModel/modeling_embedding_gemma2.cpp": {"embed-gemma2"},
            "src/include/AutoEmbeddingModel/modeling_embedding_gemma2.hpp": {"embed-gemma2"},
            "src/common/AutoEmbeddingModel/modeling_bert_embedding.cpp": {"bert-embed"},
            "src/include/AutoEmbeddingModel/modeling_bert_embedding.hpp": {"bert-embed"},
            "src/common/AutoEmbeddingModel/auto_embedding_model.cpp": {"embed-gemma", "embed-gemma2", "bert-embed"},
            "src/lib/xrt/libembedding_gemma2_npu.so": engine_fams("embedding_gemma2_npu"),
            "src/include/models/embedding_gemma2/flm/aie2p/embedding_gemma2_npu.hpp":
                engine_fams("embedding_gemma2_npu"),
            "src/common/decision/py_json.cpp": {"d3", "d1"},
            "src/common/decision/d1_contract.cpp": {"d1"},
            "src/common/AutoDecisionModel/d1_decision_model.cpp": {"d1"},
            "src/common/AutoDecisionModel/d1o_decision_model.cpp": {"d1"},
            "src/include/decision/d1o_contract.hpp": {"d1"},
            "src/include/models/d1o/flm/aie2p/d1o_npu.hpp": engine_fams("d1o_npu"),
            "src/lib/xrt/libd1o_npu.so": engine_fams("d1o_npu"),
            "src/test/d3_video/fixtures/h264.mp4": {"d3"},
            "src/include/whisper/whisper_npu.hpp": {"whisper-v3", "whisper"},
            "src/lib/xrt/libwhisper_npu.so": engine_fams("whisper_npu"),
            "src/xclbins/Whisper-Medium-NPU2/whisper_head.xclbin": {"whisper"},
            # Shared by every engine: the pr tier's one model per engine covers it.
            "src/lib/xrt/libgemm.so": set(),
            "src/common/AutoModel/automodel.cpp": set(),
            # The oga-hipep backend, which no NPU model runs.
            "src/common/oga/oga_runtime_install.cpp": set(),
            "src/include/oga/oga_api.hpp": set(),
            # ...but for the header the qwen3.5 and minicpm-v-4.7 frontends include in every package.
            "src/include/oga/oga_vision.hpp": {"qwen3.5", "minicpm-v-4.7"},
            # Engine test harnesses no CI job builds: nothing (see test_files_build_and_test_does_not_use).
            "src/test/gemma4_core/t.cpp": set(),
            "src/test/phi4_core/test_phi4_frontend.cpp": set(),
        }
        for path, expected in cases.items():
            self.assertEqual(families(cli("--files", path)), expected, path)

    def test_asr_paths(self):
        for f in ("src/common/whisper/modeling_whisper.cpp", "src/xclbins/Whisper-V3-Turbo-NPU2/x",
                  "src/xclbins/Whisper-Medium-NPU2/x",
                  "src/lib/hrx/libwhisper_npu.so", "src/common/AutoModel/modeling_gemma4e_audio.cpp",
                  "src/detail/gemma4e_npu/gemma4e_audio.cpp", "src/server/multipart.cpp",
                  ".github/script/npu_test/assets/asr_eval/expected.json"):
            self.assertEqual(cli("--files", f)["asr_full"], "true", f)
        self.assertEqual(cli("--files", "src/detail/gemma4e_npu/gemma4e_image.cpp")["asr_full"], "false")
        # No git to read the changed lines from: assume they matter.
        self.assertEqual(cli("--files", "src/server/server.cpp")["asr_full"], "true")
        self.assertEqual(cli("--files", "src/server/server_routes.cpp")["asr_full"], "true")

    def test_unknown_base_runs_everything(self):
        out = cli("--base", "0" * 40, "--head", "HEAD")
        self.assertEqual((out["run_tests"], out["asr_full"], out["families"]), ("true", "true", ""))

    def test_github_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out"
            cli("--files", "docs/a.md", "--github-output", env={**os.environ, "GITHUB_OUTPUT": str(target)})
            lines = target.read_text(encoding="utf-8").splitlines()
        self.assertIn("run_tests=false", lines)
        self.assertEqual([l.split("=")[0] for l in lines],
                         ["run_tests", "families", "one_model_families", "kernel_models", "asr_full", "switch_arrival_canary", "suites", "hipep", "source", "new_models", "hipep_models", "hipep_smoke", "hipep_core_only", "hipep_families", "devkit", "devkit_catalog", "devkit_areas", "devkit_families", "devkit_runtimes", "devkit_engines", "devkit_stage", "devkit_bench", "devkit_bench_source", "devkit_bench_models", "devkit_bench_shared", "swap_verified", "swap_carried", "deb", "msi", "build", "api_modules", "families_only", "panel", "test_models_list", "test_models", "test_models_api", "test_models_hipep", "test_models_source", "test_models_bench", "summary"])

    def test_switch_arrival_canary(self):
        self.assertEqual(cli("--files", "flm-dev-kit/aie2p-launchlib/launchlib/include/launch/transport/ctrlpkt_strategy.hpp")["switch_arrival_canary"], "true")
        self.assertEqual(cli("--files", "flm-dev-kit/FLM_Xclbin/Qwen3_5/prefill_switches/build.sh")["switch_arrival_canary"], "true")
        self.assertEqual(cli("--files", "src/xclbins/Qwen3.5-4B-NPU2/qwen3_5_acc16s.switches")["switch_arrival_canary"], "true")
        self.assertEqual(cli("--files", "src/server/server.cpp")["switch_arrival_canary"], "false")

    def test_suites_scoped_to_the_change(self):
        cases = {
            ("src/common/whisper/whisper.cpp",): "asr",
            ("src/xclbins/Whisper-Medium-NPU2/whisper_head.xclbin",): "asr",
            (".github/script/npu_test/assets/asr_eval/manifest.json",): "asr",
            ("src/common/AutoDecisionModel/auto_decision_model.cpp",): "decision",
            (".github/script/npu_test/assets/d3_goldens.jsonl",): "decision",
            (".github/script/npu_test/suites/serving.py",): "serving",
            ("src/test/openai_api_test/test_errors.py",): "api",
            # The rerank suite runs test_rerank.py, which run_all.py leaves out.
            ("src/test/openai_api_test/test_rerank.py",): "rerank",
            (".github/script/npu_test/suites/rerank.py",): "rerank",
            # The tts suite runs test_tts.py, which run_all.py leaves out.
            ("src/test/openai_api_test/test_tts.py",): "tts",
            (".github/script/npu_test/suites/tts.py",): "tts",
            ("src/lib/xrt/libqwen3_npu.so",): "chat,prefix_cache,api",
            # The oga-hipep backend alone runs no NPU suite, only Test Windows HIPEP.
            ("src/common/oga/oga_hipep_backend.cpp",): "none",
            # Nor does shutdown, which tests no NPU model.
            (".github/script/npu_test/suites/shutdown.py",): "none",
            (".github/script/npu_test/console.py",): "none",
            (".github/script/npu_test/suites/shutdown.py", ".github/script/npu_test/suites/serving.py"):
                "serving",
            ("src/test/oga_hipep/test_oga_hipep.cpp", "src/lib/xrt/libqwen3_npu.so"): "chat,prefix_cache,api",
            ("src/include/oga/oga_vision.hpp",): "chat,prefix_cache,api",
            # The extension bundle, its fixture and schemas: chat runs the extension jobs
            # (the contracts run in cpu-tests.yml: nothing here).
            ("src/test/model_frontend/fake_model_extension.c",): "none",
            ("src/test/model_extension_gemma4e/model-list.json",): "chat",
            ("src/test/model_list_platform/test_model_list_platform.cpp",): "none",
            ("src/schemas/model-catalog-overlay-v1.schema.json",): "chat",
            ("src/cmake/FastFlowLMModelExtension.cmake",): "chat",
            # An engine with an audio encoder is also tested by asr.
            ("src/lib/xrt/libgemma4e_npu.so",): "chat,prefix_cache,api,asr",
            ("src/test/openai_api_test/test_errors.py", "src/lib/xrt/libd3_npu.so"): "api,decision",
            # Shared code, or the harness itself, runs everything.
            ("src/server/server.cpp",): "all",
            (".github/script/npu_test/harness.py",): "all",
            ("src/common/whisper/whisper.cpp", "src/CMakeLists.txt"): "all",
        }
        for files, expected in cases.items():
            with self.subTest(files=files):
                self.assertEqual(cli("--files", *files)["suites"], expected)

    def test_a_reranking_family_runs_the_rerank_suite(self):
        self.assertEqual(changes.family_suites({"qwen3-reranker"}, {}), {"rerank"})

    def test_a_rerank_suite_change_loads_a_reranker(self):
        """The rerank suite's pr tier lists no model, so a change to its script
        or suite also picks the reranking family (SUITE_FAMILIES); with no
        reranker in the catalog the family is dropped and nothing runs."""
        qwen3 = {"qwen3__0.6b": ("Qwen3-0.6B-NPU2", "qwen3")}
        reranker = {"qwen3-reranker__8b": ("Qwen3-Reranker-8B-NPU2", "qwen3-reranker")}
        with_reranker = catalog(**qwen3, **reranker)
        without_reranker = catalog(**qwen3)
        for path in ("src/test/openai_api_test/test_rerank.py", ".github/script/npu_test/suites/rerank.py"):
            with self.subTest(path=path):
                self.assertEqual(changes.decide([path], None, with_reranker).families, {"qwen3-reranker"})
                self.assertEqual(changes.decide([path], None, without_reranker).families, set())

    def test_oga_hipep_code_runs_only_hipep(self):
        out = cli("--files", "src/common/oga/oga_engine.cpp", "src/test/oga_hipep/test_oga_hipep.cpp")
        self.assertEqual((out["run_tests"], out["families"], out["suites"], out["hipep"]),
                         ("true", "", "none", "true"))

    def test_hipep_runs_when_the_change_reaches_its_models(self):
        cases = {
            # The backend, and the frontends of the families with oga-hipep models
            # (its unit tests run in cpu-tests.yml, not on the GPU).
            ("src/common/oga/oga_engine.cpp",): "true",
            ("src/test/oga_hipep/test_qwen_frontend.cpp",): "false",
            ("src/include/oga/oga_vision.hpp",): "true",
            ("src/common/AutoModel/modeling_qwen3_5vl.cpp",): "true",
            ("src/include/AutoModel/modeling_qwen3_5vl.hpp",): "true",
            ("src/common/AutoModel/modeling_qwen3_5vl_image.cpp",): "true",
            ("src/common/AutoModel/modeling_qwen2.cpp",): "true",
            ("src/common/AutoModel/modeling_gemma3.cpp",): "true",
            ("src/common/AutoModel/modeling_gemma4e.cpp",): "true",
            ("src/common/AutoModel/modeling_gpt_oss.cpp",): "true",
            # The tests of the suites it runs, and anything that runs every suite.
            (".github/script/npu_test/suites/chat.py",): "true",
            (".github/script/npu_test/suites/shutdown.py",): "true",
            (".github/script/npu_test/console.py",): "true",
            (".github/script/npu_test/assets/vision/cat.png",): "true",
            ("src/test/openai_api_test/test_errors.py",): "true",
            # Shared code and CI on its path (HIPEP_SHARED).
            ("src/server/server.cpp",): "true",
            ("src/server/rest_handler.cpp",): "true",
            ("src/src/main.cpp",): "true",
            ("src/runner/runner.cpp",): "true",
            ("src/pull/model_downloader.cpp",): "true",
            ("src/common/AutoModel/automodel.cpp",): "true",
            ("src/include/AutoModel/model_backend.hpp",): "true",
            ("src/common/chat/x.cpp",): "true",
            ("src/include/minja/minja.hpp",): "true",
            # Headers the server, the command line or the backend include.
            ("src/include/harmony_filter.hpp",): "true",
            ("src/include/inkling_filter.hpp",): "true",
            ("src/include/prompt_cache.hpp",): "true",
            ("src/include/prefix_slot_cache.hpp",): "true",
            ("src/include/route/auto_route.hpp",): "true",
            ("src/include/nlohmann/json.hpp",): "true",
            ("src/include/update.hpp",): "true",
            ("src/include/core/corelib_runtime.hpp",): "true",
            ("src/include/device_load.hpp",): "true",
            ("src/include/model_list.hpp",): "true",
            ("src/common/image/image_reader.cpp",): "true",
            ("src/CMakeLists.txt",): "true",
            ("src/lib/onnxruntime.dll",): "true",
            ("third_party/tokenizers-cpp",): "true",
            (".github/workflows/win-build.yml",): "true",
            (".github/workflows/build-and-test.yml",): "true",
            (".github/actions/npu-test/action.yml",): "true",
            (".github/script/npu_test/harness.py",): "true",
            (".github/script/npu_test/plan.py",): "true",
            # Shared NPU code runs every NPU suite, but never reaches the GPU.
            ("src/lib/xrt/libgemm.so",): "false",
            ("src/lib/xrt/aiebu_static.lib",): "false",
            ("src/include/npu_utils/npu_utils.hpp",): "false",
            ("src/include/buffer.hpp",): "false",
            ("src/common/npu_device.cpp",): "false",
            ("src/common/audio/audio_decoder.cpp",): "false",
            ("src/detail/x.cpp",): "false",
            ("src/xclbins/README.txt",): "false",
            (".github/workflows/lin-build.yml",): "false",
            (".github/actions/lin-build/action.yml",): "false",
            (".github/script/ci/changes.py",): "false",
            # The qwen3.5 NPU engine, other frontends, other suites, docs.
            ("src/lib/xrt/qwen3_5vl_npu.dll",): "false",
            ("src/common/models/qwen35/core/dev04/a.cpp",): "false",
            ("src/common/AutoModel/modeling_lfm2.cpp",): "false",
            ("src/common/AutoModel/modeling_gemma3_text.cpp",): "false",
            (".github/script/npu_test/suites/serving.py",): "false",
            ("src/common/whisper/whisper.cpp",): "false",
            ("docs/index.md",): "false",
        }
        for files, expected in cases.items():
            with self.subTest(files=files):
                self.assertEqual(cli("--files", *files)["hipep"], expected)

    def test_hipep_shared_covers_what_the_gpu_path_includes(self):
        """Every src/include file the server, the command line, flm pull or
        the oga-hipep backend includes directly runs HIPEP, unless it is
        named here as off the GPU path (the NPU-only models' frontends and
        audio, the decision and embedding models, the NPU driver header)."""
        off_gpu = re.compile(r"^src/include/(AutoModel/modeling_|AutoDecisionModel/|AutoEmbeddingModel/"
                             r"|audio/|whisper/|cohere_asr/|parakeet_tdt/|qwen3_tts/|npu_utils/)")
        root = changes.REPO_ROOT
        missing = set()
        for top in ("src/server", "src/src", "src/runner", "src/pull", "src/common/oga", "src/include/oga"):
            for f in (root / top).rglob("*"):
                if not (f.is_file() and f.suffix.lower() in changes.C_SOURCE):
                    continue
                for name in changes.QUOTED_INCLUDE.findall(f.read_text(encoding="utf-8", errors="replace")):
                    rel = f"src/include/{name}"
                    if ((root / rel).is_file() and not off_gpu.match(rel)
                            and not changes.HIPEP_SHARED.match(rel) and not changes.GPU_ONLY.match(rel)):
                        missing.add(rel)
        self.assertEqual(missing, set())

    def test_hipep_no_longer_follows_every_suite(self):
        """Every NPU suite running (shared NPU code) is no reason on its own;
        unknown or no changed files still run it."""
        d = changes.decide(["src/include/npu_utils/npu_utils.hpp"])
        self.assertEqual((d.suites_value(), d.runs_hipep()), ("all", False))
        d = changes.decide(["src/include/npu_utils/npu_utils.hpp", "src/server/server.cpp"])
        self.assertEqual((d.suites_value(), d.runs_hipep()), ("all", True))
        self.assertTrue(changes.decide(None).runs_hipep())
        self.assertTrue(changes.decide([]).runs_hipep())
        self.assertEqual(cli("--base", "0" * 40, "--head", "HEAD")["hipep"], "true")
        # Documentation alone still runs nothing.
        self.assertFalse(changes.decide(["docs/index.md"]).runs_hipep())


class Panel(unittest.TestCase):
    """panel: on a pull request, a change that reaches beyond the families it
    names runs a panel of small models in every product test job's chat
    suite, not one model of every family."""

    def out(self, *files, event="pull_request"):
        return cli("--files", *files, "--event", event)

    def panel(self, *files, event="pull_request"):
        return self.out(*files, event=event)["panel"]

    def test_shared_code(self):
        # Anything no family owns: the server, the chat formats, the AutoModel
        # glue, the CI and the harness, the tests, speech code.
        for files in (("src/server/rest_handler.cpp",), ("src/common/chat/chat_format.cpp",),
                      ("src/include/chat/chat_format.hpp", "src/server/server_routes.cpp"),
                      ("src/server/rest_handler.cpp", "src/server/http_guard.hpp"),
                      ("src/common/AutoModel/automodel.cpp",), ("src/include/buffer.hpp",),
                      ("src/server/rest_handler.cpp", "src/common/AutoModel/automodel.cpp"),
                      (".github/script/ci/changes.py",), (".github/actions/detect-changes/action.yml",),
                      (".github/script/npu_test/plan.py",), (".github/script/npu_test/harness.py",),
                      (".github/actions/npu-test/action.yml",), ("src/test/openai_api_test/test_usage.py",),
                      ("src/common/audio/x.cpp",), ("src/server/multipart.cpp",)):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual((out["panel"], out["families_only"]), ("server", "false"))

    def test_npu_runtime_code(self):
        # XRT's and HRX's runtime layer; the dev-kit engines it rebuilds are still built and staged.
        for files in (("hrx-integration/hrx-release.env",), ("hrx-integration/fetch-hrx-release.sh",),
                      ("src/lib/xrt/libaiebu.a",), ("src/lib/xrt/aiebu_static.lib",),
                      (".github/windows-deps/setup_windows_deps.ps1",), ("src/include/aiebu/aiebu.h",),
                      ("src/include/npu_utils/npu_utils_hrx.hpp",), ("src/include/hrx_cpp/hrx_cpp.hpp",),
                      ("src/include/device_runtime.hpp",), ("src/common/npu_device.cpp", "src/server/http_guard.hpp"),
                      ("src/common/npu_platform.cpp",)):
            with self.subTest(files=files):
                self.assertEqual(self.panel(*files), "server")
        out = self.out("hrx-integration/hrx-release.env")
        self.assertEqual((out["devkit_stage"], out["devkit_runtimes"], out["devkit_engines"]), ("true", "hrx", "all"))
        out = self.out("src/lib/xrt/libaiebu.a")
        self.assertEqual((out["devkit_stage"], out["devkit_runtimes"]), ("true", "xrt,hrx"))

    def test_every_dev_kit_engine(self):
        # Shared engine code rebuilds and stages every engine; the jobs run the panel.
        out = self.out("flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp")
        self.assertEqual((out["run_tests"], out["devkit_stage"], out["panel"]), ("false", "true", "server"))
        self.assertEqual(self.panel("flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp", "src/server/http_guard.hpp"),
                         "server")

    def test_http_plumbing_alone(self):
        self.assertEqual(self.panel("src/server/http_guard.hpp", "src/server/error_model.hpp"), "http")

    def test_beside_a_family_file(self):
        # The touched family still runs beside the panel: one model when only
        # its frontend or its engine changed (one_model_families).
        # Beside code no family owns alone, the panel is the stand-in
        # (ModelPanel); a test, or the shared server files whose lines
        # cannot be read without git (asr_full), keep the server panel.
        for extra, panel in (("src/server/rest_handler.cpp", "server"),
                             ("src/test/openai_api_test/test_usage.py", "server"),
                             ("src/common/AutoModel/automodel.cpp", "model")):
            with self.subTest(extra=extra):
                out = self.out(extra, "src/common/AutoModel/modeling_lfm3.cpp")
                self.assertEqual((out["panel"], "lfm3" in one_model(out)), (panel, True))
                out = self.out(extra, "src/lib/xrt/lfm3_npu.dll")
                self.assertEqual((out["panel"], "lfm3" in one_model(out)), (panel, True))

    def test_only_on_pull_requests_and_their_merge_queue_entries(self):
        # An entry selects as its pull request does (Decision.pr_selection).
        self.assertEqual(self.panel("src/common/AutoModel/automodel.cpp", event="merge_group"), "server")
        for event in ("push", "schedule", ""):
            with self.subTest(event=event):
                self.assertEqual(self.panel("src/common/AutoModel/automodel.cpp", event=event), "")

    def test_a_reach_not_known_file_by_file_keeps_the_whole_tier(self):
        # A catalog field every model reads.
        base = json.dumps({"model_path": "models", "models": {}})
        head = json.dumps({"model_path": "models2", "models": {}})
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
        d = changes.decide([changes.MODEL_LIST, "src/server/rest_handler.cpp"], git, head)
        d.pull_request = True
        self.assertEqual((d.tier_block, d.panel()), (changes.MODEL_LIST, ""))
        # A dev-kit file in no area, an engines.json that cannot be compared.
        for path, why in (("flm-dev-kit/NEW_AREA/x.cpp", "in no dev-kit area"),
                          (changes.DEVKIT_ENGINES, "cannot compare it with the base")):
            with self.subTest(path=path):
                d = changes.decide([path, "src/server/rest_handler.cpp"])
                d.pull_request = True
                self.assertEqual((d.tier_block, d.panel()), (f"{path} ({why})", ""))
        # The changed files unknown, or none.
        for files in (None, []):
            with self.subTest(files=files):
                d = changes.decide(files)
                d.pull_request = True
                self.assertEqual(d.panel(), "")

    def test_confined_or_nothing_to_test(self):
        for files in (("src/lib/xrt/lfm3_npu.dll",), ("flm-dev-kit/FLM_DLL/detail/d1o_npu/d1o_attn.cpp",)):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual((out["families_only"], out["panel"]), ("true", ""))
        self.assertEqual(self.panel("docs/index.md"), "")


class ModelPanel(unittest.TestCase):
    """panel "model": a pull request that touches model families (a new
    model's, as a rule) and reaches beyond them only through code no family
    owns (src/include/minja/minja.hpp, the Jinja engine every chat template
    goes through; the server; the AutoModel glue) runs one stand-in model
    for that code beside its families and new models (npu_test plan.py
    PANELS["model"]), not the server panel and the suites' fixed lists. A
    test or harness file, speech code (or audio lines asr_full reads), every
    dev-kit engine, a reach not known file by file, or no touched family
    keeps what ran before, and so does the HTTP plumbing (HTTP_PANEL's four
    headers: the http panel alone, the server panel beside other code no
    family owns), for which the suites keep their fixed models, serving's
    among them; the rest of the server code the serving suite tests runs the
    stand-in. A merge queue entry selects as its pull request does; every
    other event keeps the whole tier."""

    MINJA = "src/include/minja/minja.hpp"
    LFM3 = "src/lib/xrt/lfm3_npu.dll"

    def out(self, *files, event="pull_request"):
        return cli("--files", *files, "--event", event)

    def test_a_model_change_beside_code_no_family_owns(self):
        # The family through its engine library or headers, its frontend
        # (one model of it), its kernels, or a dev-kit engine staged for it.
        for family_file in (self.LFM3, "src/include/models/gemma4e/flm/aie2p/gemma4e_npu.hpp",
                            "src/common/AutoModel/modeling_lfm3.cpp", "src/xclbins/Gemma3-4B-NPU2/a.xclbin",
                            "flm-dev-kit/FLM_DLL/detail/d1o_npu/d1o_attn.cpp"):
            for shared in ((self.MINJA,), ("src/common/AutoModel/automodel.cpp",),
                           (self.MINJA, "src/include/chat/chat_format.hpp")):
                with self.subTest(family_file=family_file, shared=shared):
                    out = self.out(family_file, *shared)
                    self.assertEqual((out["panel"], out["families_only"], out["suites"]), ("model", "false", "all"))
                    self.assertTrue(families(out) | one_model(out) | devkit_families(out) | kernel_models(out))

    def test_a_new_model_beside_code_no_family_owns(self):
        # #1529's shape: a new model's catalog entry, and a fix to the chat
        # template engine its template needs.
        base = json.loads(catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3")))
        head = json.loads(json.dumps(base))
        head["models"]["flint1.1"] = {"40b-a2.5b": {"name": "Flint1.1-NPU2", "supported_platforms": ["aie2p"],
                                                     "details": {"family": "flint1.1"}}}
        b, h = json.dumps(base), json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: b}, head={changes.MODEL_LIST: h})
        d = changes.decide([changes.MODEL_LIST, self.MINJA], git, h)
        d.pull_request = True
        out = d.outputs()
        self.assertEqual((out["new_models"], out["families"], out["panel"], out["families_only"]),
                         ("flint1.1:40b-a2.5b", "flint1.1", "model", "false"))
        self.assertEqual((d.unconfined, d.unconfined_kinds), (f"{self.MINJA} belongs to no model family", {"shared"}))
        # The catalog entry alone is confined to its family: no panel at all.
        d = changes.decide([changes.MODEL_LIST], git, h)
        d.pull_request = True
        self.assertEqual((d.families_only(), d.panel()), (True, ""))

    def test_the_http_plumbing_keeps_its_panel(self):
        """The HTTP plumbing (HTTP_PANEL's four headers) is code no family
        owns, which every request goes through; with the http and server
        panels the suites run their fixed models for it, the serving suite's
        among them, and with the stand-in none: beside a model change it
        keeps the panel it gives without one, http when it is the only such
        code, server beside other code no family owns (minja.hpp)."""
        guard, errors = "src/server/http_guard.hpp", "src/server/error_model.hpp"
        for family_file in (self.LFM3, "src/common/AutoModel/modeling_lfm3.cpp"):
            for shared, panel in (((guard,), "http"), ((guard, errors), "http"),
                                  ((guard, self.MINJA), "server"), ((self.MINJA, guard), "server")):
                with self.subTest(family_file=family_file, shared=shared):
                    d = changes.decide([family_file, *shared])
                    d.pull_request = True
                    out = d.outputs()
                    self.assertEqual((out["panel"], out["families_only"], out["suites"]), (panel, "false", "all"))
                    self.assertEqual((d.unconfined_kinds, d.model_panel()), ({"shared"}, False))
                    self.assertIn("lfm3", families(out) | one_model(out))
        self.assertEqual(self.out(self.LFM3, guard)["panel"], "http")
        self.assertEqual(self.out(self.LFM3, guard, self.MINJA)["panel"], "server")
        for event, panel in (("merge_group", "http"), ("push", "")):
            with self.subTest(event=event):
                out = self.out(self.LFM3, guard, event=event)
                self.assertEqual((out["panel"], out["families_only"], out["suites"]), (panel, "false", "all"))

    def test_the_rest_of_the_server_code_runs_the_stand_in(self):
        """Those four headers only: the rest of the server code the serving
        suite tests (the NPU queue and its 503 in WebServer::handle_request,
        server.cpp and accelerator_queue.hpp; the /api/cancel route,
        server_routes.cpp; /v1/models and the model switch, rest_handler.cpp)
        is code no family owns like any other. Beside a model change it runs
        the stand-in, and no serving case: the nightly tests it. A model's
        pull request edits rest_handler.cpp often, for its own model's
        requests. Alone, each keeps the server panel; lines about audio keep
        it beside a model change too (asr_full,
        test_audio_lines_in_the_shared_server_files_keep_the_server_panel)."""
        for server in ("src/server/server.cpp", "src/server/server_routes.cpp",
                       "src/server/accelerator_queue.hpp", "src/server/rest_handler.cpp"):
            self.assertIsNone(changes.HTTP_PANEL.match(server))
            with self.subTest(server=server):
                d = changes.decide([self.LFM3, server], FakeGit(lines="+    if (pending_.size() >= capacity_)"))
                d.pull_request = True
                self.assertEqual((d.unconfined_kinds, d.asr_full, d.panel()), ({"shared"}, False, "model"))
                d = changes.decide([server], FakeGit(lines="+    if (pending_.size() >= capacity_)"))
                d.pull_request = True
                self.assertEqual(d.panel(), "server")

    def test_the_reasons_say_so(self):
        res = subprocess.run([sys.executable, str(SCRIPT), "--files", self.LFM3, self.MINJA, "--event", "pull_request"],
                             capture_output=True, text=True, check=True)
        self.assertIn(f"changes: not families_only: {self.MINJA} belongs to no model family\n", res.stdout)
        self.assertIn("changes: a model change that reaches beyond its families only through code no family owns: "
                      "one stand-in model, qwen3:0.6b, tests that code in chat, api and prefix_cache", res.stdout)
        self.assertNotIn("chat suite runs the", res.stdout)

    def test_tests_the_harness_and_speech_code_keep_the_server_panel(self):
        # What a test, the NPU test harness (NPU_TEST_HARNESS: the npu_test
        # runner, plan and client, the npu-test action that builds run.py's
        # flags, the install-package action) or speech code changes can show
        # on any model's cases.
        for other in ("src/test/openai_api_test/test_usage.py", ".github/script/npu_test/suites/chat.py",
                      ".github/script/npu_test/suites/tts.py", ".github/script/npu_test/harness.py",
                      ".github/script/npu_test/plan.py", ".github/script/npu_test/client.py",
                      ".github/actions/npu-test/action.yml", ".github/actions/install-package/action.yml",
                      "src/common/audio/x.cpp", "src/server/multipart.cpp"):
            with self.subTest(other=other):
                out = self.out(self.LFM3, self.MINJA, other)
                self.assertEqual((out["panel"], out["families_only"]), ("server", "false"))
                self.assertEqual(self.out(self.LFM3, other)["panel"], "server")
        for harness in (".github/script/npu_test/harness.py", ".github/actions/npu-test/action.yml"):
            with self.subTest(kinds=harness):
                d = changes.decide([self.LFM3, self.MINJA, harness])
                self.assertEqual(d.unconfined_kinds, {"shared", "tests"})

    def test_the_workflow_is_shared_code(self):
        """build-and-test.yml hands the test jobs their inputs among every
        other job's; it is not the harness (NPU_TEST_HARNESS), and a model
        change beside it runs the stand-in, as beside the rest of the CI no
        family owns, in its merge queue entry too."""
        for other in (".github/workflows/build-and-test.yml", ".github/actions/detect-changes/action.yml"):
            with self.subTest(other=other):
                self.assertIsNone(changes.NPU_TEST_HARNESS.match(other))
                d = changes.decide([self.LFM3, other])
                d.pull_request = True
                self.assertEqual((d.unconfined_kinds, d.panel()), ({"shared"}, "model"))

    def test_code_a_family_owns_outside_its_engine_counts_as_that_family(self):
        """A family's code outside the per-engine layout (SUBSYSTEMS: the
        rerank endpoint, the embedding engine) touches that family, so a
        change to it beside code no family owns is a model change too: the
        stand-in tests the shared code (the OpenAI chat protocol, the
        embeddings endpoint), and the family's own suite its models."""
        for family_file, shared, family in (
                ("src/server/rerank_handler.cpp", "src/server/protocol_openai_chat.hpp", "qwen3-reranker"),
                ("src/common/AutoEmbeddingModel/auto_embedding_model.cpp", "src/server/embedding_handler.cpp",
                 "embed-gemma")):
            with self.subTest(family_file=family_file):
                out = self.out(family_file, shared)
                self.assertEqual((out["panel"], out["families_only"]), ("model", "false"))
                self.assertIn(family, one_model(out))
                self.assertEqual(self.out(shared)["panel"], "server")

    def test_audio_lines_in_the_shared_server_files_keep_the_server_panel(self):
        # asr_full: those lines reach speech code, which the asr lists the
        # stand-in leaves out would test.
        files = [self.LFM3, "src/server/rest_handler.cpp"]
        for lines, asr_full, panel in (("+  tag = \"qwen3\";", False, "model"),
                                       ("-  // handle audio upload", True, "server")):
            with self.subTest(lines=lines):
                d = changes.decide(files, FakeGit(lines=lines))
                d.pull_request = True
                self.assertEqual((d.asr_full, d.panel()), (asr_full, panel))

    def test_every_dev_kit_engine_keeps_the_server_panel(self):
        for extra in ("flm-dev-kit/FLM_DLL/include/causal_lm.hpp", "flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp",
                      "src/lib/xrt/libaiebu.a", "hrx-integration/hrx-release.env"):
            with self.subTest(extra=extra):
                self.assertEqual(self.out(self.LFM3, self.MINJA, extra)["panel"], "server")

    def test_no_touched_family_keeps_the_server_panel(self):
        # No model to stand beside: code no family owns alone is Panel's.
        for files in ((self.MINJA,), ("src/common/AutoModel/automodel.cpp", "src/include/chat/chat_format.hpp")):
            with self.subTest(files=files):
                self.assertEqual(self.out(*files)["panel"], "server")
        self.assertEqual(self.out("src/server/http_guard.hpp")["panel"], "http")

    def test_a_reach_not_known_file_by_file_keeps_the_whole_tier(self):
        d = changes.decide([self.LFM3, self.MINJA, changes.DEVKIT_ENGINES])
        d.pull_request = True
        self.assertEqual((d.tier_block, d.panel()), (f"{changes.DEVKIT_ENGINES} (cannot compare it with the base)", ""))

    def test_only_the_panel_follows_the_kinds(self):
        """The kinds decide the panel of a pull request and its merge queue
        entry (Decision.pr_selection) and nothing else: off them (a push to
        main, the nightly) a model change beside code no family owns has the
        outputs of the same change beside a test, the whole tier's."""
        for event in ("pull_request", "merge_group", "push", "schedule"):
            with self.subTest(event=event):
                selects = event in ("pull_request", "merge_group")
                d = changes.decide([self.LFM3, self.MINJA])
                d.pull_request, d.merge_group, d.push = (event == "pull_request", event == "merge_group",
                                                         event == "push")
                stand_in = d.outputs()
                d.unconfined_kinds.add("tests")
                server = d.outputs()
                self.assertEqual({k for k in stand_in if stand_in[k] != server[k]}, {"panel"} if selects else set())
                self.assertEqual((stand_in["panel"], server["panel"]), ("model", "server") if selects else ("", ""))
        for event, panel in (("merge_group", "model"), ("push", "")):
            with self.subTest(cli=event):
                out = self.out(self.LFM3, self.MINJA, event=event)
                self.assertEqual((out["panel"], out["families_only"], out["suites"]), (panel, "false", "all"))
                # The engine's families: one model each in the merge queue, every model on a push.
                self.assertIn("lfm3", one_model(out) if event == "merge_group" else families(out))

    def test_unconfine_keeps_the_first_reason_and_every_kind(self):
        d = changes.Decision()
        d.unconfine("a belongs to no model family", "shared")
        d.unconfine("b changes tests or the harness", "tests")
        self.assertEqual((d.unconfined, d.unconfined_kinds), ("a belongs to no model family", {"shared", "tests"}))
        with self.assertRaises(ValueError):
            d.unconfine("c is documentation", "docs")
        self.assertEqual(changes.UNCONFINE_KINDS, ("shared", "tests", "speech"))


class HipepSmoke(unittest.TestCase):
    """hipep_smoke: a pull request, a merge queue entry and a push to main run
    Test Windows HIPEP's smoke test: the smoke model, plus the smallest
    oga-hipep model of each GPU family the change touches on the GPU path.
    The whole GPU panel is the nightly's, and an unknown diff's."""

    SMOKE = changes.HIPEP_SMOKE_MODEL

    def out(self, *files, event="pull_request"):
        return cli("--files", *files, "--event", event)

    def smoke(self, out) -> list:
        return [m for m in out["hipep_smoke"].split(",") if m]

    def test_shared_code_is_the_smoke_model_alone(self):
        # Standing in for shared code, the smoke model runs its core cases only.
        for files in (("src/server/rest_handler.cpp",), ("src/include/prefix_slot_cache.hpp",),
                      ("src/server/rest_handler.cpp", "src/common/chat/chat_format.cpp"),
                      ("src/common/AutoModel/builtin_backends.cpp",),
                      (".github/script/npu_test/plan.py",), (".github/script/npu_test/harness.py",)):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual((out["hipep"], self.smoke(out), out["hipep_core_only"], out["hipep_families"]),
                                 ("true", [self.SMOKE], self.SMOKE, ""))

    def test_a_change_to_its_suites_tests_runs_every_case(self):
        # The pull request that changes a case runs it: the smoke model is not core-only.
        for path in (".github/script/npu_test/console.py", ".github/script/npu_test/suites/shutdown.py",
                     ".github/script/npu_test/assets/test_image1.jpg", "src/test/openai_api_test/test_usage.py"):
            with self.subTest(path=path):
                self.assertTrue(changes.gpu_suite_test(path))
                out = self.out(path)
                self.assertEqual((out["hipep"], self.smoke(out), out["hipep_core_only"]), ("true", [self.SMOKE], ""))
        self.assertFalse(changes.gpu_suite_test("src/server/rest_handler.cpp"))

    def test_a_touched_gpu_family_adds_its_smallest_model(self):
        cat = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        smallest = changes.gpu_smallest_models(cat)
        for files, family in ((("src/common/AutoModel/modeling_qwen3_5vl.cpp",), "qwen3.5"),
                              (("src/server/rest_handler.cpp", "src/common/AutoModel/modeling_gemma4e.cpp"), "gemma4e"),
                              (("src/common/AutoModel/modeling_gpt_oss.cpp",), "gpt-oss")):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual((self.smoke(out), out["hipep_families"], out["hipep_core_only"]),
                                 ([self.SMOKE, smallest[family]], family, self.SMOKE))
        # The smallest is by catalog size: qwen3.5's 9B, not the panel's 27B (PR_GPU).
        self.assertEqual(smallest["qwen3.5"], "qwen3.5-oga-hipep:9b")
        # The smoke model's own family runs it in full (no core-only stand-in).
        out = self.out("src/include/oga/oga_vision.hpp")
        self.assertEqual((self.smoke(out), out["hipep_core_only"]), ([self.SMOKE, smallest["qwen3.5"]], ""))

    def test_npu_code_touches_no_gpu_family(self):
        # Engine libraries, kernels, NPU catalog entries: the oga-hipep backend loads none of them.
        out = self.out("src/lib/xrt/gemma4e_npu.dll", "src/server/rest_handler.cpp")
        self.assertEqual((self.smoke(out), out["hipep_families"]), ([self.SMOKE], ""))
        self.assertIn("gemma4e", one_model(out))
        # A frontend of a family with no oga-hipep entry runs no HIPEP for it.
        out = self.out("src/common/AutoModel/modeling_lfm3.cpp")
        self.assertEqual((out["hipep"], out["hipep_families"]), ("false", ""))

    def test_on_pull_requests_the_queue_and_pushes(self):
        for event in ("pull_request", "merge_group", "push"):
            with self.subTest(event=event):
                self.assertEqual(self.out("src/common/oga/oga_backend.cpp", event=event)["hipep_smoke"], self.SMOKE)
        # The nightly and dispatches test the whole panel.
        for event in ("schedule", "workflow_dispatch", ""):
            with self.subTest(event=event):
                out = self.out("src/common/oga/oga_backend.cpp", event=event)
                self.assertEqual((out["hipep_smoke"], out["hipep_core_only"]), ("", ""))

    def test_an_unknown_reach_runs_the_whole_panel(self):
        for files in (None, []):
            with self.subTest(files=files):
                d = changes.decide(files)
                d.pull_request = True
                self.assertEqual((d.runs_hipep(), d.hipep_smoke()), (True, ""))
        d = changes.decide([changes.MODEL_LIST, "src/server/rest_handler.cpp"])  # no git: cannot compare
        d.push = True
        self.assertEqual((d.hipep_full, d.hipep_smoke()), (True, ""))

    def test_new_gpu_weights_are_required_beside_the_smoke(self):
        d = changes.decide(["src/server/rest_handler.cpp"])
        d.pull_request, d.gpu_models = True, {"qwen3.5-oga-hipep:9b"}
        self.assertEqual((d.hipep_smoke(), d.hipep_core_only()), (self.SMOKE, self.SMOKE))
        d.gpu_models = {self.SMOKE}
        self.assertEqual(d.hipep_core_only(), "")

    def test_the_backend_itself_keeps_its_variant_cases(self):
        # Its cancel paths (test_connections' variant cases) run on no other model.
        out = self.out("src/common/oga/oga_engine.cpp")
        self.assertEqual((self.smoke(out), out["hipep_core_only"]), ([self.SMOKE], ""))
        # The machine matrix is not the backend: the smoke model stands in for it.
        out = self.out(".github/script/ci/hipep_machines.py")
        self.assertEqual(out["hipep_core_only"], self.SMOKE)

    def test_a_size_tie_picks_the_entry_with_more_features(self):
        # qwen2's two 14B entries weigh the same; the one with tool calling is the pick.
        cat = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        self.assertEqual(changes.gpu_smallest_models(cat)["qwen2"], "qwen2.5-it-oga-hipep:14b")
        tie = {"a-oga-hipep:1b": {"details": {"family": "x"}, "size": 5, "tools": True},
               "0-oga-hipep:1b": {"details": {"family": "x"}, "size": 5},
               "z-oga-hipep:1b": {"details": {"family": "x"}, "size": 4}}
        self.assertEqual(changes.gpu_smallest_models(tie), {"x": "z-oga-hipep:1b"})
        del tie["z-oga-hipep:1b"]
        self.assertEqual(changes.gpu_smallest_models(tie), {"x": "a-oga-hipep:1b"})
        # The reasoning label and details.think count too, where model_list.json keeps them.
        for flag in ({"label": ["reasoning"]}, {"details": {"family": "y", "think": True}}):
            with self.subTest(flag=flag):
                pair = {"0-oga-hipep:1b": {"details": {"family": "y"}, "size": 5},
                        "b-oga-hipep:1b": {"details": {"family": "y"}, "size": 5, **flag}}
                self.assertEqual(changes.gpu_smallest_models(pair), {"y": "b-oga-hipep:1b"})
        # Reasoning counts once, whether the label, details.think or both say so.
        both = {"label": ["reasoning"], "details": {"family": "z", "think": True}}
        self.assertEqual(changes.gpu_features(both), 1)
        pair = {"0-oga-hipep:1b": {"details": {"family": "z"}, "size": 5, "tools": True, "vlm": True},
                "b-oga-hipep:1b": {"size": 5, **both}}
        self.assertEqual(changes.gpu_smallest_models(pair), {"z": "0-oga-hipep:1b"})

    def test_the_extension_files_run_no_hipep(self):
        # HIPEP never builds or loads the model-extension bundle: its schema and CMake
        # package files run chat and the extension jobs, not the GPU job.
        for path in ("src/schemas/model-extension-manifest-v1.schema.json",
                     "src/cmake/FastFlowLMModelExtensionConfig.cmake.in",
                     "src/test/model_extension_gemma4e/x.cpp"):
            with self.subTest(path=path):
                self.assertFalse(changes.gpu_suite_test(path))
                out = self.out(path)
                self.assertEqual((out["hipep"], out["suites"]), ("false", "chat"))

    def test_a_pick_with_new_weights_is_required_not_smoked(self):
        text = (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")
        d = changes.decide(["src/common/AutoModel/modeling_qwen3_5vl.cpp"], None, text)
        d.pull_request = True
        pick = d.gpu_smallest["qwen3.5"]
        self.assertEqual(d.hipep_smoke(), f"{self.SMOKE},{pick}")
        d.gpu_models = {pick}
        self.assertEqual(d.hipep_smoke(), self.SMOKE)

    def test_ci_that_only_selects_tests_runs_no_hipep(self):
        for path in (".github/actions/detect-changes/action.yml", ".github/script/ci/changes.py",
                     ".github/script/ci/ci_select.py"):
            with self.subTest(path=path):
                self.assertEqual(self.out(path)["hipep"], "false")
        # The job's own path still runs it.
        for path in (".github/actions/npu-test/action.yml", ".github/actions/install-package/action.yml",
                     ".github/workflows/win-build.yml"):
            with self.subTest(path=path):
                self.assertEqual(self.out(path)["hipep"], "true")

    def test_rerank_endpoint_tests_the_reranker(self):
        out = self.out("src/server/rerank_handler.cpp")
        self.assertEqual((one_model(out), out["suites"]), ({"qwen3-reranker"}, "rerank"))

    def test_speech_endpoint_and_frontend_test_the_tts_models(self):
        for path in ("src/server/speech_handler.cpp", "src/common/qwen3_tts/modeling_qwen3_tts.cpp",
                     "src/include/qwen3_tts/modeling_qwen3_tts.hpp"):
            with self.subTest(path=path):
                out = self.out(path)
                self.assertEqual((families(out), one_model(out), out["suites"]), (set(), {"qwen3-tts"}, "tts"))

    def test_tts_engine_tests_the_tts_models(self):
        out = self.out("flm-dev-kit/FLM_DLL/detail/qwen3_tts_npu/qwen3_tts_npu.cpp")
        self.assertEqual(devkit_families(out), {"qwen3-tts"})

    def test_no_hipep_no_smoke(self):
        out = self.out("src/lib/xrt/lfm3_npu.dll")
        self.assertEqual((out["hipep"], out["hipep_smoke"]), ("false", ""))

    def test_the_model_is_a_small_oga_hipep_entry(self):
        cat = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        entry = cat[changes.HIPEP_SMOKE_MODEL]
        self.assertTrue(changes.runs_on_gpu(changes.HIPEP_SMOKE_MODEL, entry))
        self.assertLess(entry.get("size", 0), 8e9)


class MergeQueue(unittest.TestCase):
    """--event merge_group gives every output --event pull_request gives
    for the same change (Decision.pr_selection) but build: only a pull
    request may test main's packages, and a merge queue entry builds its
    own. A push and the nightly keep the whole tier, which the pull
    request's selection does not reach. ModelWiring.outs checks the same
    of a model's wiring and of the changes no build or test reads, which
    take git."""

    # A harness change, documentation alone, a frontend-only fix, every
    # dev-kit engine rebuilt, a model change beside code no family owns and
    # beside the HTTP plumbing (its engine library: one model of lfm3).
    CHANGES = ((".github/script/npu_test/harness.py",), ("docs/index.md",),
               ("src/common/AutoModel/modeling_lfm3.cpp",), ("flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp",),
               ("src/lib/xrt/lfm3_npu.dll", "src/include/minja/minja.hpp"),
               ("src/lib/xrt/lfm3_npu.dll", "src/server/http_guard.hpp"))
    # The outputs a pull request's selection gives it alone.
    SELECTION = ("families", "one_model_families", "families_only", "panel", "build", "summary")

    @classmethod
    def setUpClass(cls):
        cls.outputs = {files: {event: cli("--files", *files, "--event", event)
                               for event in ("pull_request", "merge_group", "push", "schedule")}
                       for files in cls.CHANGES}

    def outs(self, files) -> dict:
        return self.outputs[files]

    def test_an_entry_selects_as_its_pull_request(self):
        chosen = []
        for files in self.CHANGES:
            with self.subTest(files=files):
                out = self.outs(files)
                pr, mq = out["pull_request"], out["merge_group"]
                self.assertEqual([k for k in pr if pr[k] != mq[k]], ["build"] if pr["build"] == "false" else [])
                self.assertEqual(mq["build"], "true")
                chosen.append((mq["run_tests"], mq["panel"], mq["families_only"], "lfm3" in one_model(mq)))
        self.assertEqual(chosen, [("true", "server", "false", False), ("false", "", "false", False),
                                  ("true", "", "true", True), ("false", "server", "false", False),
                                  ("true", "model", "false", True), ("true", "http", "false", True)])

    def test_a_push_and_the_nightly_keep_the_whole_tier(self):
        """No panel, no families_only, a frontend's families in full, a
        build of their own; every other output the pull request's (the
        nightly runs no HIPEP smoke test: the whole GPU panel)."""
        smoke = ("hipep_smoke", "hipep_core_only")
        for files in self.CHANGES:
            out = self.outs(files)
            pr = out["pull_request"]
            for event in ("push", "schedule"):
                got = out[event]
                with self.subTest(files=files, event=event):
                    self.assertEqual((got["one_model_families"], got["families_only"], got["panel"], got["build"]),
                                     ("", "false", "", "true"))
                    self.assertEqual(families(got), families(pr) | one_model(pr))
                    rest = [k for k in pr if k not in self.SELECTION and (event == "push" or k not in smoke)]
                    self.assertEqual({k: got[k] for k in rest}, {k: pr[k] for k in rest})
                    if event == "schedule":
                        self.assertEqual((got["hipep_smoke"], got["hipep_core_only"]), ("", ""))


class FamiliesOnly(unittest.TestCase):
    """families_only: a pull request whose product files reach only their
    own families tests those alone."""

    def out(self, *files, event="pull_request"):
        return cli("--files", *files, "--event", event)

    def test_engine_code_and_libraries(self):
        for files in (("src/lib/xrt/lfm3_npu.dll",), ("src/common/AutoModel/modeling_lfm3.cpp",),
                      ("src/lib/xrt/lfm3_npu.dll", "src/lib/hrx/lfm3_npu.dll", "docs/index.md")):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual(out["families_only"], "true")
                # The frontend's family is one model (one_model_families), the engine's every model.
                self.assertIn("lfm3", families(out) | one_model(out))

    def test_only_on_pull_requests_and_their_merge_queue_entries(self):
        self.assertEqual(self.out("src/lib/xrt/lfm3_npu.dll", event="merge_group")["families_only"], "true")
        for event in ("push", "schedule", ""):
            with self.subTest(event=event):
                self.assertEqual(self.out("src/lib/xrt/lfm3_npu.dll", event=event)["families_only"], "false")

    def test_anything_unconfined_turns_it_off(self):
        for extra in ("src/server/server.cpp", "src/test/openai_api_test/test_usage.py",
                      ".github/script/npu_test/harness.py", "src/xclbins/Whisper-V3-Turbo-NPU2/x.xclbin"):
            with self.subTest(extra=extra):
                self.assertEqual(self.out("src/lib/xrt/lfm3_npu.dll", extra)["families_only"], "false")
                self.assertEqual(self.out(extra)["families_only"], "false")

    def test_nothing_to_test(self):
        self.assertEqual(self.out("docs/index.md")["families_only"], "false")

    def test_targeted_dev_kit_engine(self):
        # devkit-stage tests the staged engines' families: those alone.
        out = self.out("flm-dev-kit/FLM_DLL/detail/d1o_npu/d1o_attn.cpp")
        self.assertEqual((out["run_tests"], devkit_families(out), out["families_only"]),
                         ("false", engine_fams("d1o_npu", users=True), "true"))
        out = self.out("flm-dev-kit/FLM_DLL/include/causal_lm.hpp")
        self.assertEqual(out["families_only"], "false")

    def test_shared_dev_kit_code(self):
        # Shared engine code rebuilds every engine: their families are not "only".
        d = changes.Decision(pull_request=True, families={"lfm3"}, suites={"chat"}, devkit_everything=True)
        self.assertFalse(d.families_only())
        d.devkit_everything = False
        self.assertTrue(d.families_only())
        d.unconfine("x", "shared")
        self.assertFalse(d.families_only())


class OneModelFamilies(unittest.TestCase):
    """one_model_families: a pull request or a merge queue entry that
    reaches a family only through code every model of it runs (its
    frontend, its engine) tests one model of it; its catalog entries or a
    new model test every model (families), and win where both reach it. The
    draft families whose frontend serves two kinds of drafter stay in full.
    Every other event tests every model of each."""

    # Gemma4e_DFlash(_Flash): an MTP assistant or a DFlash draft, by package (TWO_DRAFTER_FAMILIES).
    DRAFT = {"gemma4e-dflash", "gemma4e-dflash-flash"}

    @classmethod
    def setUpClass(cls):
        # The gemma4e engine's families and its frontend's, the lfm3 frontend's and the lfm3
        # engine library's, as engines.json and the frontend registry give them.
        cls.GEMMA4E, cls.GEMMA4E_FRONTEND = engine_fams("gemma4e_npu"), frontend_fams("gemma4e")
        cls.LFM3, cls.LFM3_ENGINE = frontend_fams("lfm3"), engine_fams("lfm3_npu")
        cls.GPU = changes.gpu_families(changes.load_catalog(
            (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")))

    def out(self, *files, event="pull_request"):
        return cli("--files", *files, "--event", event)

    def test_a_frontend_alone_is_one_model_of_each_family(self):
        # The gemma4e frontend is also the base of Gemma4_Moe, which has an engine of its own:
        # it reaches gemma4-moe, the gemma4e engine does not.
        self.assertLessEqual(self.DRAFT | {"gemma4-moe"}, self.GEMMA4E_FRONTEND)
        self.assertNotIn("gemma4-moe", self.GEMMA4E)
        gemma = self.GEMMA4E_FRONTEND - self.DRAFT
        for files, full, one in ((("src/common/AutoModel/modeling_gemma4e.cpp",), self.DRAFT, gemma),
                                 (("src/include/AutoModel/modeling_gemma4e.hpp",
                                   "src/common/AutoModel/modeling_gemma4e_image.cpp"), self.DRAFT, gemma),
                                 (("src/common/AutoModel/modeling_gemma4e_audio.cpp",), self.DRAFT, gemma),
                                 (("src/common/AutoModel/modeling_lfm3.cpp",), set(), self.LFM3)):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual((families(out), one_model(out)), (full, one))
                # Test Windows HIPEP treats as touched those with an oga-hipep entry (gemma4e's).
                self.assertEqual(set(filter(None, out["hipep_families"].split(","))), (full | one) & self.GPU)
                self.assertIn("one model each (reached through code): " + ", ".join(sorted(one)), out["summary"])
        # Confined to its families, so families_only too; beside shared code, still one model each.
        self.assertEqual(self.out("src/common/AutoModel/modeling_lfm3.cpp")["families_only"], "true")
        out = self.out("src/common/AutoModel/modeling_lfm3.cpp", "src/common/AutoModel/automodel.cpp")
        self.assertEqual((out["families_only"], families(out), one_model(out)), ("false", set(), self.LFM3))

    def test_draft_families_stay_in_full(self):
        # One frontend serves both an MTP assistant and a DFlash draft, and each family has a
        # model of each kind: one model would test one drafter, so every model (MTP and DFlash) runs.
        self.assertEqual(changes.TWO_DRAFTER_FAMILIES, self.DRAFT)
        for files in (("src/common/AutoModel/modeling_gemma4e.cpp",),
                      ("src/common/AutoModel/modeling_gemma4e_dflash.cpp",),
                      ("src/include/AutoModel/modeling_gemma4e.hpp", "src/common/AutoModel/automodel.cpp")):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual(families(out), self.DRAFT)
                self.assertEqual(one_model(out) & self.DRAFT, set())
                self.assertIn("families in full: gemma4e-dflash, gemma4e-dflash-flash", out["summary"])
        out = self.out("src/common/AutoModel/modeling_gemma4e_dflash.cpp")
        self.assertEqual((one_model(out), out["families_only"]), (set(), "true"))

    def test_the_lfm3_frontend_is_not_d1s(self):
        # d1 runs on the lfm3 engine library but loads through AutoDecisionModel and d1_npu,
        # never LFM3: a change to the frontend alone tests no d1 model and no decision suite.
        self.assertEqual(("d1" in self.LFM3, "d1" in self.LFM3_ENGINE), (False, True))
        out = self.out("src/common/AutoModel/modeling_lfm3.cpp")
        self.assertEqual((families(out), one_model(out)), (set(), self.LFM3))
        self.assertNotIn("decision", out["suites"].split(","))
        self.assertEqual(one_model(self.out("src/lib/xrt/lfm3_npu.dll")), self.LFM3_ENGINE)

    def test_engine_code_is_one_model_of_each_family(self):
        # An engine's library and headers, a core backend, a subsystem's code: one model of each
        # family they serve, but a draft family of two kinds of drafter, on a pull request and a
        # merge queue entry alike.
        for files, expected in ((("src/lib/xrt/lfm3_npu.dll",), self.LFM3_ENGINE),
                                (("src/include/models/gemma4e/flm/aie2p/gemma4e_npu.hpp",), self.GEMMA4E),
                                (("src/lib/hrx/gemma4e_dflash.dll",), engine_fams("gemma4e_dflash")),
                                (("src/common/models/qwen35/core/qwen35_core.cpp",), {"qwen3.5"}),
                                (("src/detail/gemm/gemm.cpp",), {"gemma4e", "gemma4e-flash"}),
                                # The modeling_* frontends only: a subsystem's own frontend counts as its engine.
                                (("src/common/parakeet_tdt/x.cpp",), {"parakeet-tdt-v2", "parakeet-tdt-v3"})):
            for event in ("pull_request", "merge_group"):
                with self.subTest(files=files, event=event):
                    out = self.out(*files, event=event)
                    self.assertEqual((families(out), one_model(out), out["kernel_models"]),
                                     (expected & self.DRAFT, expected - self.DRAFT, ""))
                    # Confined to them, on a merge queue entry as on its pull request (pr_selection).
                    self.assertEqual(out["families_only"], "true")

    def test_a_frontend_and_its_engine_are_one_model_of_each(self):
        for files in (("src/common/AutoModel/modeling_lfm3.cpp", "src/lib/xrt/lfm3_npu.dll"),
                      ("src/lib/xrt/lfm3_npu.dll", "src/common/AutoModel/modeling_lfm3.cpp")):
            with self.subTest(files=files):
                out = self.out(*files)
                self.assertEqual((families(out), one_model(out)), (set(), self.LFM3 | self.LFM3_ENGINE))
        # The gemma4e frontend beside the gemma4e-flash engine: one model of each but the draft families.
        flash = engine_fams("gemma4e_flash")
        out = self.out("src/common/AutoModel/modeling_gemma4e.cpp", "src/lib/hrx/gemma4e_flash.dll")
        self.assertEqual((families(out), one_model(out)), (self.DRAFT, (self.GEMMA4E_FRONTEND | flash) - self.DRAFT))
        # Its frontend reaches gemma4e's oga-hipep entry; an NPU engine library reaches none.
        self.assertIn("gemma4e", self.GPU)
        self.assertEqual(set(out["hipep_families"].split(",")), self.GEMMA4E_FRONTEND & self.GPU)

    def test_catalog_entries_and_new_models_win_where_both_reach(self):
        # #1495's shape: a frontend beside catalog entries (an edit, a new model).
        base = json.loads(catalog(lfm3__a=("LFM3", "lfm3"), dspark__a=("DSPARK", "lfm3-dspark"),
                                  d1__a=("D1", "d1")))
        head = json.loads(json.dumps(base))
        head["models"]["lfm3"]["a"]["default_context_length"] = 8192
        head["models"]["d1"]["b"] = {"name": "D1-B", "details": {"family": "d1"}}
        b, h = json.dumps(base), json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: b}, head={changes.MODEL_LIST: h})
        d = changes.decide([changes.MODEL_LIST, "src/common/AutoModel/modeling_lfm3.cpp"], git, h)
        d.pull_request = True
        out = d.outputs()
        self.assertEqual((families(out), one_model(out), out["new_models"]),
                         ({"lfm3", "d1"}, {"lfm3-dspark"}, "d1:b"))

    def test_only_on_pull_requests_and_their_merge_queue_entries(self):
        # An entry selects as its pull request does (Decision.pr_selection); a
        # push, the nightly, a dispatch: every model, as before (with the
        # nightly, the net for code that branches by model).
        for files, full in ((("src/common/AutoModel/modeling_gemma4e.cpp",), self.GEMMA4E_FRONTEND),
                            (("src/lib/xrt/lfm3_npu.dll", "src/common/AutoModel/modeling_lfm3.cpp"),
                             self.LFM3_ENGINE | self.LFM3)):
            out = self.out(*files, event="merge_group")
            self.assertEqual(out, self.out(*files))
            self.assertEqual((families(out), one_model(out)), (full & self.DRAFT, full - self.DRAFT))
            self.assertIn("one model each (reached through code)", out["summary"])
            for event in ("push", "schedule", "workflow_dispatch", ""):
                with self.subTest(files=files, event=event):
                    out = self.out(*files, event=event)
                    self.assertEqual((families(out), one_model(out), out["kernel_models"]), (full, set(), ""))
                    self.assertNotIn("one model each", out["summary"])

    def test_a_family_the_head_catalog_lacks_is_dropped(self):
        for path in ("src/common/AutoModel/modeling_lfm3.cpp", "src/lib/xrt/lfm3_npu.dll"):
            with self.subTest(path=path):
                d = changes.decide([path], None, catalog(lfm3__a=("LFM3", "lfm3")))
                d.pull_request = True
                self.assertEqual((d.outputs()["families"], d.outputs()["one_model_families"]), ("", "lfm3"))

    def test_a_verified_swap_names_none(self):
        d = changes.decide(["src/common/AutoModel/modeling_qwen3_5vl.cpp", "src/lib/xrt/libqwen3_5vl_npu.so",
                            "src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin"], None, json.dumps(qwen35_catalog()))
        d.pull_request = True
        self.assertTrue(d.frontend_families and d.code_families and d.kernel_models)
        d.skip_for_swap()
        out = d.outputs()
        self.assertEqual((out["families"], out["one_model_families"], out["kernel_models"], out["hipep_families"]),
                         ("", "", "", ""))
        self.assertFalse(d.families_only())


def qwen35_catalog() -> dict:
    """model_list.json data shaped as the catalog has these models: each
    qwen3.5 size loads a kernel folder of its own (its name), and the draft
    package qwen3.5-dflash2:4b the 4B's (xclbin_folder); the gemma4e draft
    families' MTP packages share one folder; minicpm-v-4.7:1b stands for
    another family."""
    def entry(name, family, size, **more):
        return {"name": name, "size": size, "supported_platforms": ["aie2p"], "details": {"family": family},
                **more}
    return {"model_path": "models", "models": {
        "qwen3.5": {tag: entry(f"Qwen3.5-{tag.upper()}-NPU2", "qwen3.5", size)
                    for tag, size in (("0.8b", 8e8), ("2b", 2e9), ("4b", 4e9), ("9b", 9e9))},
        "qwen3.5-dflash2": {"4b": entry("Qwen3.5-4B-DFlash2-NPU2", "qwen3.5-dflash2", 5.9e8,
                                        xclbin_folder="Qwen3.5-4B-NPU2", base_model="qwen3.5:4b")},
        "gemma4-mtp": {"e4b": entry("Gemma4-E4B-MTP-NPU2", "gemma4e-dflash", 1.6e8)},
        "gemma4e-mtp-flash": {"e4b": entry("Gemma4e-E4B-MTP-Flash-NPU2", "gemma4e-dflash-flash", 1.6e8,
                                           xclbin_folder="Gemma4-E4B-MTP-NPU2")},
        "minicpm-v-4.7": {"1b": entry("MiniCPM-V-4.7-1B-NPU2", "minicpm-v-4.7", 2.2e9)}}}


def kernel_catalog() -> dict:
    """qwen35_catalog() and two MoE models of families of their own, which
    ship the Qwen3.5-2B lm_head (kernel_assignment_data)."""
    cat = qwen35_catalog()
    for name, tag, folder, family, size in (("minicpm-v-4.7-moe", "35b-a3b", "MiniCPM-V-4.7-35B-A3B-NPU2",
                                             "minicpm-v-4.7-moe", 22e9),
                                            ("qwen3.6-moe", "35b-a3b", "Qwen3.6-35B-A3B-NPU2", "qwen3.6-moe", 35e9)):
        cat["models"][name] = {tag: {"name": folder, "size": size, "supported_platforms": ["aie2p"],
                                     "details": {"family": family}}}
    return cat


def kernel_assignment_data() -> dict:
    """kernel_assignment.json data for kernel_catalog(), shaped as the real
    one: each qwen3.5 size has an lm_head of its own, which other families
    ship too (the 0.8B's minicpm-v-4.7:1b, the 2B's the two MoE models); one
    attention kernel every qwen3.5 size and minicpm-v-4.7:1b ship; and the
    4B's folder a verify.xclbin, which the draft package qwen3.5-dflash2:4b
    (no entry of its own: it names the 4B's folder, an alias) loads with the
    rest of the folder, and the 4B, whose entry assigns it, does not
    (changes.DRAFT_ONLY_SLOTS)."""
    def entry(folder: str, **slots: str) -> dict:
        return {"folder": folder, "kernels": {f"{slot}.xclbin": f"xclbins-{art}" for slot, art in slots.items()}}
    return {"models": {
        "qwen3.5:0.8b": entry("Qwen3.5-0.8B-NPU2", attn="attn", lm_head="lm_head_0_8B"),
        "qwen3.5:2b": entry("Qwen3.5-2B-NPU2", attn="attn", lm_head="lm_head_2B"),
        "qwen3.5:4b": entry("Qwen3.5-4B-NPU2", attn="attn", lm_head="lm_head_4B", verify="verify"),
        "qwen3.5:9b": entry("Qwen3.5-9B-NPU2", attn="attn", lm_head="lm_head_9B"),
        "minicpm-v-4.7:1b": entry("MiniCPM-V-4.7-1B-NPU2", attn="attn", lm_head="lm_head_0_8B", vision="vision"),
        "minicpm-v-4.7-moe:35b-a3b": entry("MiniCPM-V-4.7-35B-A3B-NPU2", lm_head="lm_head_2B"),
        "qwen3.6-moe:35b-a3b": entry("Qwen3.6-35B-A3B-NPU2", lm_head="lm_head_2B"),
        "gemma4-mtp:e4b": entry("Gemma4-E4B-MTP-NPU2", mtp="mtp", attn="attn"),
        "gemma4e-mtp-flash:e4b": entry("Gemma4-E4B-MTP-NPU2", mtp="mtp")}}


class KernelModels(unittest.TestCase):
    """kernel_models: a pull request or a merge queue entry that changes a
    kernel folder (src/xclbins/<folder>/) reaches the catalog entries that
    load it (xclbin_folder_models: their xclbin_folder, else their name),
    not every model of their families, and tests each changed kernel output
    (the artifact kernel_assignment.json puts in the file's slot, else its
    content) on the smallest model that loads it, unless a model the run
    tests anyway does (a family in full, a new model); npu_test plan.py
    requires those as they are. A draft family of two kinds of drafter stays
    in full, and so does a family the change also reaches through its
    catalog entries. Every other event names their families in families."""

    QWEN35 = ("qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b")
    LM_HEAD_2B = ("src/xclbins/Qwen3.5-2B-NPU2/lm_head.xclbin", "src/xclbins/MiniCPM-V-4.7-35B-A3B-NPU2/lm_head.xclbin",
                  "src/xclbins/Qwen3.6-35B-A3B-NPU2/lm_head.xclbin")

    def decide(self, *files: str, event: str = "pull_request", base: dict | None = None,
               head: dict | None = None, assignment: str | None = None, blobs: dict | None = None,
               git: bool = True, engines: changes.DevkitEngines | None = None) -> changes.Decision:
        """The decision for files on an event, with kernel_catalog() (or head)
        as the head catalog and kernel_assignment_data() (or assignment, its
        text) as the head's kernel_assignment.json; with base, the catalog
        changed from it; blobs, the head's blob ids. git=False: no git (the
        checkout's kernel_assignment.json, the files' content unknown).
        engines: the head's engines.json (else the checkout's)."""
        text = json.dumps(head or kernel_catalog())
        fake = FakeGit(base={changes.MODEL_LIST: json.dumps(base)} if base else {},
                       head={changes.MODEL_LIST: text,
                             changes.KERNEL_ASSIGNMENT: (json.dumps(kernel_assignment_data()) if assignment is None
                                                         else assignment)},
                       blobs=blobs)
        d = changes.decide(list(files), fake if git else None, text, engines,
                           pull_request=event == "pull_request")
        d.pull_request, d.merge_group, d.push = event == "pull_request", event == "merge_group", event == "push"
        return d

    def kernels(self, out: dict) -> list:
        return [m for m in out["kernel_models"].split(",") if m]

    def test_one_output_shipped_by_several_families_runs_once(self):
        # #1551's case: the Qwen3.5-2B lm_head that qwen3.5:2b and the two MoE models ship
        # reaches all three (one family each), and runs on the smallest, qwen3.5:2b, alone: one
        # model per family ran the 22 and 35 GB MoE models for the same kernel.
        for event in ("pull_request", "merge_group"):
            with self.subTest(event=event):
                d = self.decide(*self.LM_HEAD_2B, event=event)
                out = d.outputs()
                self.assertEqual(set(d.kernel_models), {"qwen3.5:2b", "minicpm-v-4.7-moe:35b-a3b",
                                                        "qwen3.6-moe:35b-a3b"})
                self.assertEqual((families(out), one_model(out), self.kernels(out)), (set(), set(), ["qwen3.5:2b"]))
                # The suites its families' models run, and confined to them (a merge queue
                # entry selects as its pull request does: pr_selection).
                self.assertEqual((out["suites"], out["families_only"]), ("chat,prefix_cache,api", "true"))
                self.assertIn("changed kernels tested on (the smallest that loads each one no model it tests "
                              "anyway loads): qwen3.5:2b", out["summary"])
                self.assertIn(f"{self.LM_HEAD_2B[0]}: xclbins Qwen3.5-2B-NPU2 -> qwen3.5:2b (kernel "
                              "xclbins-lm_head_2B", "\n".join(d.reasons))
                self.assertEqual(d.kernel_selection(), ({"qwen3.5:2b": ["xclbins-lm_head_2B"]}, {}))

    def test_each_output_runs_on_the_smallest_model_that_loads_it(self):
        lm_heads = tuple(f"src/xclbins/Qwen3.5-{m.split(':')[1].upper()}-NPU2/lm_head.xclbin" for m in self.QWEN35)
        attn = tuple(f"src/xclbins/Qwen3.5-{m.split(':')[1].upper()}-NPU2/attn.xclbin" for m in self.QWEN35)
        for files, models in (
                # Each size's own lm_head: every size, however many of one family (the 0.8B's
                # lm_head, which minicpm-v-4.7:1b ships too, on qwen3.5:0.8b; the 4B's on qwen3.5:4b,
                # not on the draft package over it, whose download is the 4B's and its own).
                (lm_heads, list(self.QWEN35)),
                # One output every size and minicpm-v-4.7:1b ship: one model, of either family.
                (attn, ["qwen3.5:0.8b"]),
                # The 9B's folder alone, and in it a slot one other size ships: the 9B, as the
                # model the change reaches is the one that loads the changed file.
                (("src/xclbins/Qwen3.5-9B-NPU2/lm_head.xclbin",), ["qwen3.5:9b"]),
                (("src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin",), ["qwen3.5:9b"]),
                # minicpm-v-4.7:1b's own kernel: its model.
                (("src/xclbins/MiniCPM-V-4.7-1B-NPU2/vision.xclbin",), ["minicpm-v-4.7:1b"])):
            with self.subTest(files=files):
                self.assertEqual(self.kernels(self.decide(*files).outputs()), models)

    def test_a_draft_package_loads_its_base_folder(self):
        # qwen3.5-dflash2:4b has no assignment entry and names Qwen3.5-4B-NPU2 (an alias): it
        # loads every slot of that folder, verify.xclbin included, which its base's entry
        # assigns but the base loads only with a draft package (DRAFT_ONLY_SLOTS). So a change
        # to verify.xclbin runs on the draft package, and one to the 4B's lm_head on the 4B
        # (smaller than the draft package, whose download is the 4B's and its own); both, one
        # each, as one model per family ran them.
        verify, lm_head = "src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin", "src/xclbins/Qwen3.5-4B-NPU2/lm_head.xclbin"
        d = self.decide(verify)
        self.assertEqual(d.kernel_outputs, {"xclbins-verify": {"qwen3.5-dflash2:4b": "qwen3.5-dflash2"}})
        self.assertEqual(set(d.kernel_models), {"qwen3.5:4b", "qwen3.5-dflash2:4b"})
        self.assertEqual(self.kernels(d.outputs()), ["qwen3.5-dflash2:4b"])
        d = self.decide(lm_head)
        self.assertEqual(d.kernel_outputs, {"xclbins-lm_head_4B": {"qwen3.5:4b": "qwen3.5",
                                                                   "qwen3.5-dflash2:4b": "qwen3.5-dflash2"}})
        self.assertEqual(self.kernels(d.outputs()), ["qwen3.5:4b"])
        self.assertEqual(self.kernels(self.decide(verify, lm_head).outputs()), ["qwen3.5-dflash2:4b", "qwen3.5:4b"])
        # A new draft package over the 4B is tested anyway, and loads the 4B's kernels: no pick.
        base = kernel_catalog()
        del base["models"]["qwen3.5-dflash2"]
        out = self.decide(changes.MODEL_LIST, "src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin",
                          "src/xclbins/Qwen3.5-4B-NPU2/lm_head.xclbin", base=base).outputs()
        self.assertEqual((families(out), out["new_models"], out["kernel_models"]),
                         ({"qwen3.5-dflash2"}, "qwen3.5-dflash2:4b", ""))

    def test_an_alias_of_another_family_loads_no_speculative_kernel(self):
        # ornith1.5:9b's shape: a model of a family of its own, no assignment entry and no
        # base_model, that names the 4B's folder (an alias) runs the 4B's engine without a draft
        # package, so it loads the folder's kernels but its verify.xclbin, by the folder's
        # family's DRAFT_ONLY_SLOTS (the 4B's), not its own. Smaller than the 4B, it is the pick
        # for the lm_head; the verify kernel stays the draft package's.
        cat = kernel_catalog()
        cat["models"]["tuned"] = {"4b": {"name": "Tuned-4B-NPU2", "size": 3.5e9, "xclbin_folder": "Qwen3.5-4B-NPU2",
                                         "supported_platforms": ["aie2p"], "details": {"family": "tuned"}}}
        loads = changes.kernel_loads(changes.load_catalog(json.dumps(cat)),
                                     kernel_assignment_data()["models"])
        self.assertEqual(loads["src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin"], {"qwen3.5-dflash2:4b": "qwen3.5-dflash2"})
        self.assertEqual(set(loads["src/xclbins/Qwen3.5-4B-NPU2/lm_head.xclbin"]),
                         {"qwen3.5:4b", "qwen3.5-dflash2:4b", "tuned:4b"})
        for files, models in ((("src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin",), ["qwen3.5-dflash2:4b"]),
                              (("src/xclbins/Qwen3.5-4B-NPU2/lm_head.xclbin",), ["tuned:4b"])):
            for event in ("pull_request", "merge_group"):
                with self.subTest(files=files, event=event):
                    self.assertEqual(self.kernels(self.decide(*files, event=event, head=cat).outputs()), models)
        # A draft package (a base_model) is one in a catalog that lacks its base too.
        catalog = changes.load_catalog(json.dumps(kernel_catalog()))
        del catalog["qwen3.5:4b"]
        self.assertEqual(changes.kernel_loads(catalog, kernel_assignment_data()["models"])[
            "src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin"], {"qwen3.5-dflash2:4b": "qwen3.5-dflash2"})

    def test_a_model_its_engine_runs_without_a_draft_package_loads_no_speculative_kernel(self):
        # A model of a family of its own with a folder and an entry of its own copied from the
        # 4B's (as nemotron3.5-bolt:e4b's is gemma4-it:e4b's), and an alias of that folder:
        # engines.json puts the family on the 4B's engine, as it does ornith1.5, which runs both
        # without a draft package, so neither loads the folder's verify.xclbin, by the engine's
        # families' DRAFT_ONLY_SLOTS (the 4B's), not their own family's. A rebuild of the verify
        # kernel into both folders runs on the draft package over the 4B, though the two
        # download less; in their folder alone, on no model (unloaded_kernels); their folder's
        # lm_head on the smaller of them. A draft package with an entry of its own on that engine
        # loads what the entry assigns, verify.xclbin too.
        def entry(name: str, family: str, size: float, **more) -> dict:
            return {"name": name, "size": size, "supported_platforms": ["aie2p"], "details": {"family": family},
                    **more}
        cat = kernel_catalog()
        cat["models"]["tuned"] = {"4b": entry("Tuned-4B-NPU2", "tuned", 3.5e9)}
        cat["models"]["tuned-lowmem"] = {"4b": entry("Tuned-4B-Lowmem-NPU2", "tuned", 3e9,
                                                     xclbin_folder="Tuned-4B-NPU2")}
        cat["models"]["tuned-dflash2"] = {"4b": entry("Tuned-4B-DFlash2-NPU2", "tuned-dflash2", 5e8,
                                                      base_model="tuned:4b")}
        assignment = kernel_assignment_data()
        assignment["models"]["tuned:4b"] = dict(assignment["models"]["qwen3.5:4b"], folder="Tuned-4B-NPU2")
        assignment["models"]["tuned-dflash2:4b"] = {"folder": "Tuned-4B-DFlash2-NPU2",
                                                    "kernels": {"verify.xclbin": "xclbins-verify"}}
        data = json.loads((changes.REPO_ROOT / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        unit = next(e for e in data["engines"].values() if "qwen3.5" in e["families"])
        unit["families"] += ["tuned", "tuned-dflash2"]
        unit["models"] += ["tuned:4b", "tuned-lowmem:4b", "tuned-dflash2:4b"]
        engines = changes.DevkitEngines.parse(json.dumps(data))
        loads = changes.kernel_loads(changes.load_catalog(json.dumps(cat)), assignment["models"], engines)
        self.assertEqual({path: set(models) for path, models in loads.items() if "/Tuned-" in path}, {
            "src/xclbins/Tuned-4B-NPU2/attn.xclbin": {"tuned:4b", "tuned-lowmem:4b"},
            "src/xclbins/Tuned-4B-NPU2/lm_head.xclbin": {"tuned:4b", "tuned-lowmem:4b"},
            "src/xclbins/Tuned-4B-DFlash2-NPU2/verify.xclbin": {"tuned-dflash2:4b"}})
        verify = ("src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin", "src/xclbins/Tuned-4B-NPU2/verify.xclbin")
        for files, models, unloaded in ((verify, ["qwen3.5-dflash2:4b"], []),
                                        (verify[1:], [], ["xclbins-verify"]),
                                        (("src/xclbins/Tuned-4B-NPU2/lm_head.xclbin",), ["tuned-lowmem:4b"], [])):
            for event in ("pull_request", "merge_group"):
                with self.subTest(files=files, event=event):
                    d = self.decide(*files, event=event, head=cat, assignment=json.dumps(assignment),
                                    engines=engines)
                    self.assertEqual((self.kernels(d.outputs()), d.unloaded_kernels()), (models, unloaded))

    def test_draft_families_of_two_kinds_of_drafter_stay_in_full(self):
        d = self.decide("src/xclbins/Gemma4-E4B-MTP-NPU2/mtp.xclbin")
        out = d.outputs()
        self.assertEqual((families(out), one_model(out), out["kernel_models"]),
                         (set(changes.TWO_DRAFTER_FAMILIES), set(), ""))
        self.assertIn("(two kinds of drafter: every model)", "\n".join(d.reasons))
        # Their models, tested in full, run an output they share with another family's.
        out = self.decide("src/xclbins/Gemma4-E4B-MTP-NPU2/attn.xclbin",
                          "src/xclbins/Qwen3.5-0.8B-NPU2/attn.xclbin").outputs()
        self.assertEqual((families(out), out["kernel_models"]), (set(changes.TWO_DRAFTER_FAMILIES), ""))

    def test_a_family_in_full_takes_no_kernel_model(self):
        # #1551's shape after its swap: a qwen3.5 catalog entry edited beside the kernels of the 9B,
        # 4B and 2B folders: qwen3.5 in full, which loads the lm_heads, so no kernel model for
        # them; the 4B's verify.xclbin, which only the draft package over the 4B loads, on that.
        base = kernel_catalog()
        head = kernel_catalog()
        head["models"]["qwen3.5"]["9b"]["default_context_length"] = 8192
        files = (changes.MODEL_LIST, "src/xclbins/Qwen3.5-9B-NPU2/lm_head.xclbin",
                 "src/xclbins/Qwen3.5-4B-NPU2/verify.xclbin", "src/xclbins/Qwen3.5-2B-NPU2/lm_head.xclbin")
        for event in ("pull_request", "merge_group"):
            with self.subTest(event=event):
                d = self.decide(*files, event=event, base=base, head=head)
                out = d.outputs()
                self.assertEqual((families(out), one_model(out), self.kernels(out), out["new_models"]),
                                 ({"qwen3.5"}, set(), ["qwen3.5-dflash2:4b"], ""))
                self.assertEqual(d.kernel_selection(), ({"qwen3.5-dflash2:4b": ["xclbins-verify"]},
                                                        {"xclbins-lm_head_2B": "qwen3.5:2b",
                                                         "xclbins-lm_head_9B": "qwen3.5:9b"}))
        # A new model of the family: in full, the new model required.
        head = kernel_catalog()
        head["models"]["qwen3.5"]["27b"] = dict(head["models"]["qwen3.5"]["9b"], name="Qwen3.5-27B-NPU2")
        out = self.decide(changes.MODEL_LIST, "src/xclbins/Qwen3.5-27B-NPU2/a.xclbin", base=base,
                          head=head).outputs()
        self.assertEqual((families(out), self.kernels(out), out["new_models"]), ({"qwen3.5"}, [], "qwen3.5:27b"))

    def test_a_file_without_one_artifact_is_its_content(self):
        # A file kernel_assignment.json assigns no artifact is its content at the head (git ls-tree):
        # the same bytes in two folders are one output, which every model of either folder loads.
        files = ("src/xclbins/Qwen3.5-2B-NPU2/new.xclbin", "src/xclbins/Qwen3.5-9B-NPU2/new.xclbin")
        for blobs, outputs, models in (
                ({files[0]: "a" * 40, files[1]: "a" * 40}, {f"blob {'a' * 40}"}, ["qwen3.5:2b"]),
                ({files[0]: "a" * 40, files[1]: "b" * 40}, {f"blob {'a' * 40}", f"blob {'b' * 40}"},
                 ["qwen3.5:2b", "qwen3.5:9b"]),
                # Deleted at the head: each its own output, its folder's models.
                ({}, {f"deleted {files[0]}", f"deleted {files[1]}"}, ["qwen3.5:2b", "qwen3.5:9b"])):
            with self.subTest(blobs=blobs):
                d = self.decide(*files, blobs=blobs)
                self.assertEqual((set(d.kernel_outputs), self.kernels(d.outputs())), (outputs, models))

    def test_an_output_that_cannot_be_mapped_falls_back(self):
        # kernel_assignment.json unreadable at the head, or a file it assigns no artifact whose
        # content git cannot give: one model per family of those the change reaches, the
        # smallest of each (as plan.py picked before), and a reason line says why.
        lm_head = self.LM_HEAD_2B + ("src/xclbins/Qwen3.5-9B-NPU2/lm_head.xclbin",)
        for files, kwargs, why in ((lm_head, {"assignment": "{"}, f"{changes.KERNEL_ASSIGNMENT} cannot be read"),
                                   (lm_head + ("src/xclbins/Qwen3.5-9B-NPU2/new.xclbin",), {},
                                    "gives its slot no one artifact, and its content at the head cannot be read")):
            for event in ("pull_request", "merge_group"):
                with self.subTest(files=files, event=event):
                    d = self.decide(*files, event=event, **kwargs)
                    out = d.outputs()
                    self.assertIsNone(d.kernel_outputs)
                    self.assertEqual(self.kernels(out), ["minicpm-v-4.7-moe:35b-a3b", "qwen3.5:2b",
                                                         "qwen3.6-moe:35b-a3b"])
                    self.assertIn("changed kernels tested on (one per family of the models that load them)",
                                  out["summary"])
                    self.assertIn(why, "\n".join(d.reasons))
                    self.assertIn("the changed kernels run on one model per family of the models that load them",
                                  "\n".join(d.reasons))
        # Without git a file kernel_assignment.json assigns is mapped; one it does not, whose content
        # the checkout lacks (a deleted file or another tree's), is not.
        self.assertEqual(self.kernels(self.decide("src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin", git=False).outputs()),
                         ["qwen3.5:9b"])
        d = self.decide("src/xclbins/Qwen3.5-9B-NPU2/no-such.xclbin", git=False)
        self.assertEqual((d.kernel_outputs, self.kernels(d.outputs())), (None, ["qwen3.5:9b"]))

    def test_every_other_event_names_their_families(self):
        for event in ("push", "schedule", "workflow_dispatch", ""):
            with self.subTest(event=event):
                d = self.decide("src/xclbins/Qwen3.5-4B-NPU2/a.xclbin", "src/xclbins/MiniCPM-V-4.7-1B-NPU2/a.xclbin",
                                event=event)
                out = d.outputs()
                self.assertEqual((families(out), one_model(out), out["kernel_models"]),
                                 ({"qwen3.5", "qwen3.5-dflash2", "minicpm-v-4.7"}, set(), ""))
                self.assertNotIn("kernels tested on", out["summary"])
                self.assertEqual(d.kernel_selection(), ({}, {}))

    def test_a_folder_no_entry_loads_is_shared_as_before(self):
        d = self.decide("src/xclbins/NoSuch-NPU2/a.xclbin")
        out = d.outputs()
        self.assertEqual((families(out), one_model(out), out["kernel_models"], out["suites"], out["panel"]),
                         (set(), set(), "", "all", "server"))
        self.assertEqual(d.unconfined, "src/xclbins/NoSuch-NPU2/a.xclbin belongs to no model family")

    def test_the_stand_in_and_families_only_count_them(self):
        # Kernel models touch their families as families did: confined alone, and beside code no
        # family owns the stand-in panel, not the server one.
        kernel = "src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin"
        self.assertEqual(self.decide(kernel).outputs()["families_only"], "true")
        d = self.decide(kernel, "src/include/minja/minja.hpp")
        self.assertEqual((d.families_only(), d.panel(), d.touches_families()), (False, "model", True))

    def test_a_family_the_head_catalog_lacks_is_dropped(self):
        d = self.decide("src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin")
        changes.drop_unlisted_families(d, changes.load_catalog(catalog(other__a=("Other", "other"))))
        self.assertEqual((d.kernel_models, d.outputs()["kernel_models"]), ({}, ""))
        self.assertIn("not in the head catalog, so not tested: qwen3.5", "\n".join(d.reasons))

    def test_folder_models_agree_with_xclbin_folders(self):
        """xclbin_folder_models names the models behind xclbin_folders'
        families, folder by folder (the same rule, xclbin_folder), in the
        checkout's catalog and the one above; an entry with no family stands
        for none."""
        real = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        nameless = {"x:a": {"name": "X-NPU2", "details": {}}}
        for cat in (real, changes.load_catalog(json.dumps(qwen35_catalog())), nameless):
            with self.subTest(catalog=len(cat)):
                models = changes.xclbin_folder_models(cat)
                self.assertEqual({folder: set(m.values()) for folder, m in models.items()},
                                 {folder: fams for folder, fams in changes.xclbin_folders(cat).items() if fams})
                self.assertEqual({m: f for ms in models.values() for m, f in ms.items()},
                                 {m: changes.family_of(e) for m, e in cat.items() if changes.family_of(e)})
        self.assertEqual(changes.xclbin_folder_models(nameless), {})
        self.assertEqual(changes.xclbin_folder_models(changes.load_catalog(json.dumps(qwen35_catalog())))[
            "Qwen3.5-4B-NPU2"], {"qwen3.5:4b": "qwen3.5", "qwen3.5-dflash2:4b": "qwen3.5-dflash2"})

    def test_without_the_folders_models_every_model(self):
        # add_family_hit given no kernel index: a kernel folder's families in full, as before.
        d = changes.Decision(suites=set(), pull_request=True)
        changes.add_family_hit(d, "src/xclbins/Qwen3.5-9B-NPU2/a.xclbin", ("xclbins Qwen3.5-9B-NPU2", ("qwen3.5",)))
        self.assertEqual((d.families, d.kernel_models), ({"qwen3.5"}, {}))
        self.assertIn("(no model known to load these kernels: every model)", d.reasons[-1])

    # The slots whose names speak of drafting that an engine running a draft
    # package loads with one and without one alike, by its families:
    # qwen3_8mtp_npu builds lm_head_8.xclbin, the verify's projection,
    # whatever drafts (test_the_checkouts_kernels).
    LOADED_EITHER_WAY = {"qwen3.8-mtp": {"lm_head_8.xclbin"}}

    def test_the_checkouts_kernels(self):
        """The checkout's catalog, kernel_assignment.json and engines.json:
        the slots each NPU model loads are those its entry assigns, an
        alias's (no entry, an xclbin_folder some entry has: devkit_check.py
        catalog_aliases) every slot of its folder, bar the speculative ones
        only a draft package loads (DRAFT_ONLY_SLOTS, by the families of the
        engines that run the model, and its own or, an alias's, those of its
        folder's entries) for any but a draft package, and those its drafter
        replaces (UNDRAFTED_SLOTS) for a draft package with no entry of its
        own. So a draft package over a base with no entry of its own loads
        its base's slots, and the base's speculative ones besides, and an
        alias that is no draft package, of its base's family
        (qwen4-lowmem:35b-a3b) or not (ornith1.5:9b), its folder's slots but
        those. Every slot whose name speaks of drafting, of a folder a draft
        package runs, or another model that an engine running one runs (as
        a model of a family of its own with an entry copied from its base's
        would), has been sorted into one of those, or LOADED_EITHER_WAY, by
        the engine's families: a new one fails here until its engine is
        read. The Qwen3.5-2B lm_head runs on qwen3.5:2b alone through
        changes.py, as #1551's staged one did."""
        real = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        assignment = changes.load_assignment((changes.REPO_ROOT / changes.KERNEL_ASSIGNMENT).read_text(
            encoding="utf-8"))
        engines = changes.load_devkit_engines()
        self.assertIsNotNone(engines)
        npu = set(changes.split_downloads(real, real)[0])
        loads = changes.kernel_loads(real, assignment, engines)

        def unit(m: str) -> set:
            # The families of the engines that run m: the one listing it, and those serving its family.
            return {f for e in engines.engines.values()
                    if m in e["models"] or changes.family_of(real[m]) in e["families"] for f in e["families"]}

        def table(slots: dict, families: set) -> set:
            return set().union(*(slots.get(f, ()) for f in families))

        by_model: dict = {}
        for path, models in loads.items():
            for m in models:
                by_model.setdefault(m, set()).add(path)
        drafts = [m for m in npu if real[m].get("base_model") and m not in assignment]
        self.assertTrue(drafts)
        for m, entry in assignment.items():
            if m in npu:
                with self.subTest(model=m):
                    # A draft package with an entry of its own loads what the entry assigns.
                    speculative = set() if real[m].get("base_model") else table(
                        changes.DRAFT_ONLY_SLOTS, unit(m) | {changes.family_of(real[m])})
                    self.assertEqual(by_model.get(m), {f"src/xclbins/{entry['folder']}/{slot}"
                                                       for slot in entry["kernels"] if slot not in speculative})
        for m in drafts:
            with self.subTest(draft=m):
                base = real[m]["base_model"]
                folder, family = changes.xclbin_folder(real[base]), changes.family_of(real[base])
                self.assertEqual(changes.xclbin_folder(real[m]), folder)
                # A base that is an alias of a folder (ornith1.5:9b) has its folder's entries' slots.
                slots = (assignment[base]["kernels"] if base in assignment
                         else {s for e in assignment.values() if e["folder"] == folder for s in e["kernels"]})
                speculative = {f"src/xclbins/{folder}/{slot}" for slot in slots
                               if slot in table(changes.DRAFT_ONLY_SLOTS, unit(base) | {family})}
                replaced = {f"src/xclbins/{folder}/{slot}"
                            for slot in table(changes.UNDRAFTED_SLOTS, unit(m) | {family})}
                self.assertEqual(by_model.get(m), (by_model.get(base, set()) | speculative) - replaced)
        # The aliases that are no draft package: their folder's slots, bar those its engine
        # (by its families, and those of the folder's entries, whatever the alias's own) loads
        # only for one.
        givers: dict = {}
        for m, entry in assignment.items():
            if m in real:
                givers.setdefault(entry["folder"], set()).add(changes.family_of(real[m]))
        aliases = [m for m in npu if m not in assignment and m not in drafts
                   and changes.xclbin_folder(real[m]) in givers]
        self.assertTrue({"qwen4-lowmem:35b-a3b", "ornith1.5:9b"} <= set(aliases))
        for m in aliases:
            with self.subTest(alias=m):
                folder = changes.xclbin_folder(real[m])
                speculative = table(changes.DRAFT_ONLY_SLOTS, unit(m) | givers[folder])
                self.assertEqual(by_model.get(m), {f"src/xclbins/{folder}/{slot}"
                                                   for e in assignment.values() if e["folder"] == folder
                                                   for slot in e["kernels"] if slot not in speculative})
        # Every slot whose name speaks of drafting that a draft package with no entry of its own,
        # or any other model but a draft package an engine running one runs, may load: sorted.
        drafting = re.compile(r"verify|dflash|dspark|lm_head_8|mtp", re.IGNORECASE)
        drafted = set().union(*map(unit, drafts))
        checked = []
        for m in sorted(npu):
            if m not in drafts and (real[m].get("base_model") or not unit(m) & drafted):
                continue
            folder, family = changes.xclbin_folder(real[m]), changes.family_of(real[m])
            names = unit(m) | {family} | givers.get(folder, set())
            slots = (assignment[m]["kernels"] if m in assignment
                     else {s for e in assignment.values() if e["folder"] == folder for s in e["kernels"]})
            sorted_out = (table(changes.DRAFT_ONLY_SLOTS, names) | table(changes.UNDRAFTED_SLOTS, names)
                          | table(self.LOADED_EITHER_WAY, names))
            with self.subTest(drafting=m):
                self.assertEqual({s for s in slots if drafting.search(s)} - sorted_out, set())
            checked.append(m)
        self.assertTrue(set(drafts) | {"qwen3.5:9b", "ornith1.5:9b", "qwen4:35b-a3b", "lfm3:1.7b"} <= set(checked))
        # Each speculative kernel on the models that load it, its draft packages' alone, and the
        # Qwen3.8 MTP head on the model without a drafter.
        for path, models in (("Qwen3.5-4B-NPU2/verify.xclbin", {"qwen3.5-dflash2:4b"}),
                             ("Qwen3.5-4B-NPU2/qwen3_5_verify.switches", {"qwen3.5-dflash2:4b"}),
                             ("Qwen3.5-4B-NPU2/layer.xclbin", {"qwen3.5:4b", "qwen3.5-dflash2:4b"}),
                             ("Qwen3.5-9B-NPU2/verify.xclbin", {"qwen3.5-dflash2:9b", "ornith1.5-dflash:9b"}),
                             ("Qwen3.5-9B-NPU2/qwen3_5_verify.switches", {"qwen3.5-dflash2:9b", "ornith1.5-dflash:9b"}),
                             ("Qwen3.5-9B-NPU2/layer.xclbin",
                              {"qwen3.5:9b", "qwen3.5-dflash2:9b", "ornith1.5:9b", "ornith1.5-dflash:9b"}),
                             ("Qwen4-35B-A3B-NPU2/verify.xclbin",
                              {"qwen4-dflash2:35b-a3b", "qwen4-lowmem-dflash2:35b-a3b"}),
                             ("Qwen4-35B-A3B-NPU2/decode.xclbin",
                              {"qwen4:35b-a3b", "qwen4-lowmem:35b-a3b", "qwen4-dflash2:35b-a3b",
                               "qwen4-lowmem-dflash2:35b-a3b"}),
                             ("Inkling-2-Mini-NPU2/dflash2.xclbin", {"inkling-2-dflash2:mini"}),
                             ("LFM3-1.7B-NPU2/dspark.xclbin", {"lfm3-dspark:1.7b"}),
                             ("LFM3-1.7B-NPU2/lm_head_8.xclbin", {"lfm3-dspark:1.7b"}),
                             ("Qwen3.8-27B-NPU2/MTP_layer.xclbin", {"qwen3.8-mtp:27b"}),
                             ("Qwen3.8-27B-NPU2/lm_head_8.xclbin", {"qwen3.8-mtp:27b", "qwen3.8-dflash2:27b"})):
            with self.subTest(path=path):
                self.assertEqual(set(loads.get(f"src/xclbins/{path}", {})), models)
        out = cli("--files", *self.LM_HEAD_2B, "--event", "pull_request")
        self.assertEqual((out["families"], out["kernel_models"]), ("", "qwen3.5:2b"))

    def test_the_checkouts_designs_and_speculative_kernels(self):
        """Through changes.py on the checkout: an artifact of several
        designs is one output per design (slot_outputs), so a change to
        parakeet_tdt/dec_loop's three files runs on v2 (dec_loop.xclbin,
        dec_loop_e.xclbin) and v3 (dec_loop_v3.xclbin), and the DFlash2
        drafter's layer, which fills Inkling-2-Mini's dflash2.xclbin and
        LFM3's dspark.xclbin, on both draft packages; each verify kernel on
        the smallest draft package that loads it (the 9B's on
        ornith1.5-dflash:9b, the draft package over ornith1.5:9b), never a
        base nor an alias that is no draft package (qwen4-lowmem:35b-a3b;
        ornith1.5:9b, which downloads less than the 9B and runs a change to
        the 9B's other kernels)."""
        text = (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")
        for files, models in (
                (("Parakeet-TDT-0.6B-v2-NPU2/dec_loop.xclbin", "Parakeet-TDT-0.6B-v2-NPU2/dec_loop_e.xclbin",
                  "Parakeet-TDT-0.6B-v3-NPU2/dec_loop_v3.xclbin"), "parakeet-tdt-v2:0.6b,parakeet-tdt-v3:0.6b"),
                (("Parakeet-TDT-0.6B-v3-NPU2/dec_loop_v3.xclbin",), "parakeet-tdt-v3:0.6b"),
                (("Inkling-2-Mini-NPU2/dflash2.xclbin", "LFM3-1.7B-NPU2/dspark.xclbin"),
                 "inkling-2-dflash2:mini,lfm3-dspark:1.7b"),
                (("Qwen4-35B-A3B-NPU2/verify.xclbin",), "qwen4-lowmem-dflash2:35b-a3b"),
                (("Qwen3.5-9B-NPU2/verify.xclbin", "Qwen3.5-9B-NPU2/qwen3_5_verify.switches"), "ornith1.5-dflash:9b"),
                (("Qwen3.5-9B-NPU2/verify.xclbin", "Qwen3.5-9B-NPU2/layer.xclbin"),
                 "ornith1.5-dflash:9b,ornith1.5:9b"),
                (("Inkling-2-Mini-NPU2/verify.xclbin", "Inkling-2-Mini-NPU2/inkling2_verify.switches"),
                 "inkling-2-dflash2:mini"),
                (("LFM3-1.7B-NPU2/verify.xclbin", "LFM3-1.7B-NPU2/lm_head_8.xclbin"), "lfm3-dspark:1.7b")):
            for event in ("pull_request", "merge_group"):
                with self.subTest(files=files, event=event):
                    d = changes.decide([f"src/xclbins/{f}" for f in files], None, text, repo=changes.REPO_ROOT,
                                       pull_request=event == "pull_request")
                    d.pull_request, d.merge_group = event == "pull_request", event == "merge_group"
                    self.assertEqual(d.outputs()["kernel_models"], models)
        d = changes.decide(["src/xclbins/Parakeet-TDT-0.6B-v3-NPU2/dec_loop_v3.xclbin"], None, text,
                           repo=changes.REPO_ROOT, pull_request=True)
        self.assertEqual(set(d.kernel_outputs), {"xclbins-parakeet_tdt_dec_loop_g1/dec_loop_v3.xclbin"})

    def test_an_artifact_of_several_designs(self):
        """slot_outputs: an artifact the assignment puts in slots of one name
        is one output wherever it sits; one in slots of several names is the
        design of each name (devkit_assemble_xclbins.py pick), so a change
        to one design runs on a model that loads that design."""
        assignment = {"v2:1b": {"folder": "V2", "kernels": {"loop.xclbin": "xclbins-loop", "head.xclbin": "xclbins-h"}},
                      "v3:1b": {"folder": "V3", "kernels": {"loop_v3.xclbin": "xclbins-loop",
                                                            "head.xclbin": "xclbins-h"}}}
        self.assertEqual(changes.slot_outputs(assignment), {
            "src/xclbins/V2/loop.xclbin": {"xclbins-loop/loop.xclbin"},
            "src/xclbins/V3/loop_v3.xclbin": {"xclbins-loop/loop_v3.xclbin"},
            "src/xclbins/V2/head.xclbin": {"xclbins-h"}, "src/xclbins/V3/head.xclbin": {"xclbins-h"}})
        cat = {"model_path": "m", "models": {
            name: {"1b": {"name": name.upper(), "size": size, "supported_platforms": ["aie2p"],
                          "details": {"family": name}}} for name, size in (("v2", 1e9), ("v3", 2e9))}}
        for files, models in ((("src/xclbins/V2/loop.xclbin", "src/xclbins/V3/loop_v3.xclbin"), ["v2:1b", "v3:1b"]),
                              (("src/xclbins/V2/head.xclbin", "src/xclbins/V3/head.xclbin"), ["v2:1b"])):
            with self.subTest(files=files):
                out = self.decide(*files, head=cat, assignment=json.dumps({"models": assignment})).outputs()
                self.assertEqual(self.kernels(out), models)

    def test_a_kernel_its_drafter_replaces(self):
        """UNDRAFTED_SLOTS: the Qwen3.8 MTP head (MTP_layer.xclbin) is built
        only without a DFlash2 drafter, so a change to it runs on
        qwen3.8-mtp:27b even with the draft package over it, which loads the
        rest of its folder, tested in full (a catalog change)."""
        cat = {"model_path": "m", "models": {
            "qwen3.8-mtp": {"27b": {"name": "Qwen3.8-27B-NPU2", "size": 27e9, "supported_platforms": ["aie2p"],
                                    "details": {"family": "qwen3.8-mtp"}}},
            "qwen3.8-dflash2": {"27b": {"name": "Qwen3.8-27B-DFlash2-NPU2", "size": 1.4e9,
                                        "base_model": "qwen3.8-mtp:27b", "xclbin_folder": "Qwen3.8-27B-NPU2",
                                        "supported_platforms": ["aie2p"],
                                        "details": {"family": "qwen3.8-dflash2"}}}}}
        assignment = json.dumps({"models": {"qwen3.8-mtp:27b": {"folder": "Qwen3.8-27B-NPU2", "kernels": {
            "MTP_layer.xclbin": "xclbins-mtp", "lm_head_8.xclbin": "xclbins-lm8"}}}})
        head = json.loads(json.dumps(cat))
        head["models"]["qwen3.8-dflash2"]["27b"]["default_context_length"] = 8192
        files = (changes.MODEL_LIST, "src/xclbins/Qwen3.8-27B-NPU2/MTP_layer.xclbin",
                 "src/xclbins/Qwen3.8-27B-NPU2/lm_head_8.xclbin")
        d = self.decide(*files, base=cat, head=head, assignment=assignment)
        out = d.outputs()
        self.assertEqual((families(out), self.kernels(out)), ({"qwen3.8-dflash2"}, ["qwen3.8-mtp:27b"]))
        self.assertEqual(d.kernel_selection(), ({"qwen3.8-mtp:27b": ["xclbins-mtp"]},
                                                {"xclbins-lm8": "qwen3.8-dflash2:27b"}))

    def test_a_kernel_no_runner_model_loads(self):
        # Mapped, but loaded by no model a runner runs (an entry for another NPU alone): no pick,
        # and unloaded_kernels names it for main's reason line; the 9B's attention still runs.
        cat = kernel_catalog()
        cat["models"]["other"] = {"1b": {"name": "Other-NPU2", "size": 1e9, "supported_platforms": ["xdna9"],
                                         "details": {"family": "other"}}}
        assignment = kernel_assignment_data()
        assignment["models"]["other:1b"] = {"folder": "Other-NPU2", "kernels": {"own.xclbin": "xclbins-own"}}
        files = ("src/xclbins/Other-NPU2/own.xclbin", "src/xclbins/Qwen3.5-9B-NPU2/attn.xclbin")
        for event, unloaded in (("pull_request", ["xclbins-own"]), ("merge_group", ["xclbins-own"]), ("push", [])):
            with self.subTest(event=event):
                d = self.decide(*files, event=event, head=cat, assignment=json.dumps(assignment))
                self.assertEqual((d.kernel_outputs["xclbins-own"], d.unloaded_kernels()), ({}, unloaded))
                self.assertEqual(self.kernels(d.outputs()), ["qwen3.5:9b"] if unloaded else [])


BAT_TEXT = """name: Build and Test
on:
  pull_request:
env:
  A: 1
jobs:
  changes:
    runs-on: ubuntu-latest
    steps:
      - run: echo changes
  devkit-engines:
    uses: ./.github/workflows/devkit-engines.yml
  test-win-hipep:
    runs-on: windows
    steps:
      # a comment
      - run: echo hipep
  summary:
    runs-on: ubuntu-latest
"""


HIPEP_BAT = """name: Build and Test
on:
  pull_request:
env:
  A: 1
jobs:
  changes:
    runs-on: ubuntu-latest
    steps:
      - run: echo changes
  build-win-xrt:
    uses: ./.github/workflows/win-build.yml
  test-lin-xrt-portable:
    runs-on: linux
    steps:
      - &checkout-tests
        name: Checkout test scripts
        uses: actions/checkout@v4
      - run: echo linux
  test-win-hipep:
    runs-on: windows
    steps:
      - *checkout-tests
      # a comment
      - run: echo hipep
  summary:
    runs-on: ubuntu-latest
"""


class BuildAndTestHipep(unittest.TestCase):
    """build-and-test.yml reaches Test Windows HIPEP only where the jobs on its
    path change (bat_hipep_change): the job, the Windows XRT build, changes."""

    def hipep(self, head: str, base: str = HIPEP_BAT) -> bool:
        git = FakeGit(base={changes.BUILD_AND_TEST: base}, head={changes.BUILD_AND_TEST: head})
        return changes.decide([changes.BUILD_AND_TEST], git).hipep

    def test_jobs_off_its_path_and_comments(self):
        for old, new in (("echo linux", "echo linux --fast"),
                         ("  summary:\n    runs-on: ubuntu-latest", "  summary:\n    runs-on: ubuntu-24.04"),
                         ("      # a comment\n", "      # another comment\n")):
            with self.subTest(new=new):
                self.assertFalse(self.hipep(HIPEP_BAT.replace(old, new)))

    def test_jobs_on_its_path(self):
        for old, new in (("echo hipep", "echo hipep --smoke"), ("echo changes", "echo changes2"),
                         ("win-build.yml\n", "win-build.yml\n    with: {msi: false}\n"), ("  A: 1", "  A: 2")):
            with self.subTest(new=new):
                self.assertTrue(self.hipep(HIPEP_BAT.replace(old, new)))

    def test_the_anchored_step_it_uses(self):
        # test-win-hipep runs the checkout step anchored in another job: a change there reaches it.
        self.assertTrue(self.hipep(HIPEP_BAT.replace("actions/checkout@v4", "actions/checkout@v5")))
        view = changes.hipep_bat_view(HIPEP_BAT)["test-win-hipep"]
        self.assertIn("        uses: actions/checkout@v4", view)
        self.assertNotIn("echo linux", "\n".join(view))

    def test_fails_closed(self):
        self.assertTrue(self.hipep(HIPEP_BAT.replace("- *checkout-tests", "- *unknown-step")))
        self.assertTrue(changes.decide([changes.BUILD_AND_TEST]).hipep)  # no git: the lines cannot be read
        self.assertEqual(changes.bat_hipep_change(None), "the changed lines cannot be read")

    def test_a_comment_inside_the_anchored_step(self):
        # A comment line in the anchored step does not end it: a change after it still counts.
        base = HIPEP_BAT.replace("        name: Checkout test scripts\n",
                                 "        name: Checkout test scripts\n      # note\n")
        self.assertTrue(self.hipep(base.replace("actions/checkout@v4", "actions/checkout@v5"), base))

    def test_an_alias_takes_the_anchor_defined_last_above_it(self):
        # YAML binds an alias to the nearest anchor of that name above it.
        twice = HIPEP_BAT.replace("  test-win-hipep:\n", "  other:\n    steps:\n      - &checkout-tests\n"
                                  "        uses: actions/other@v1\n  test-win-hipep:\n")
        view = changes.hipep_bat_view(twice)["test-win-hipep"]
        self.assertIn("        uses: actions/other@v1", view)
        self.assertTrue(self.hipep(twice.replace("actions/other@v1", "actions/other@v2"), twice))
        self.assertFalse(self.hipep(twice.replace("actions/checkout@v4", "actions/checkout@v5"), twice))

    def test_every_job_it_needs_is_on_its_path(self):
        # The jobs test-win-hipep and build-win-xrt need gate or feed it: an edit to one
        # alone (npu-gate, npu-approve, devkit-stage) must still run it.
        text = (changes.REPO_ROOT / changes.BUILD_AND_TEST).read_text(encoding="utf-8").replace("\r\n", "\n")
        for job in ("test-win-hipep", "build-win-xrt"):
            block = text.split(f"\n  {job}:\n", 1)[1]
            needs = re.search(r"^    needs: \[([^\]]*)\]", block, re.M).group(1)
            with self.subTest(job=job):
                self.assertLessEqual({n.strip() for n in needs.split(",")}, set(changes.HIPEP_BAT_JOBS))
        for job in ("npu-gate", "npu-approve", "devkit-stage"):
            with self.subTest(edited=job):
                head = text.replace(f"\n  {job}:\n", f"\n  {job}:\n    continue-on-error: true\n", 1)
                git = FakeGit(base={changes.BUILD_AND_TEST: text}, head={changes.BUILD_AND_TEST: head})
                self.assertEqual(changes.bat_hipep_change(git), f"job {job} changed")

    def test_the_real_workflow_has_no_alias_it_cannot_resolve(self):
        text = (changes.REPO_ROOT / changes.BUILD_AND_TEST).read_text(encoding="utf-8")
        view = changes.hipep_bat_view(text)
        self.assertEqual(set(view) - {None}, set(changes.HIPEP_BAT_JOBS))
        # The Windows steps anchored in test-win-xrt, in its view as they run: it downloads
        # the test scripts the changes job collects, and checks out nothing; then the NPU
        # start gate's two steps (test_early_exit.py Workflow).
        hipep = "\n".join(view["test-win-hipep"])
        for name in ("Clear the workspace", "Download test scripts", "Check the test scripts", "NPU start gate",
                     "Not run (NPU start gate)"):
            with self.subTest(step=name):
                self.assertIn(f"        name: {name}", hipep)
        self.assertIn("          name: test-scripts", hipep)
        self.assertNotIn("actions/checkout", hipep)
        self.assertIn("          DIRS: &test-scripts |", view["changes"])

    def test_a_shared_windows_step_reaches_it(self):
        # A Windows step anchored in test-win-xrt (no HIPEP job) changes test-win-hipep's
        # view; the rest of test-win-xrt does not, and the test scripts' list is changes'.
        text = (changes.REPO_ROOT / changes.BUILD_AND_TEST).read_text(encoding="utf-8").replace("\r\n", "\n")
        xrt = text.index("\n  test-win-xrt:\n")
        anchored = text.index("Get-ChildItem -Force -LiteralPath $env:GITHUB_WORKSPACE | Remove-Item", xrt)
        edits = (
            (text[:anchored] + text[anchored:].replace("Remove-Item -Recurse -Force", "Remove-Item -Recurse", 1),
             "job test-win-hipep changed"),
            (text[:xrt] + text[xrt:].replace("          name: test-scripts\n",
                                             "          name: test-scripts-2\n", 1), "job test-win-hipep changed"),
            (text[:xrt] + text[xrt:].replace("          asr-expected-key: windows\n",
                                             "          asr-expected-key: windows-2\n", 1), None),
            (text.replace("            src/test/openai_usage\n", "", 1), "job changes changed"),
        )
        for head, want in edits:
            with self.subTest(want=want):
                self.assertNotEqual(head, text)
                git = FakeGit(base={changes.BUILD_AND_TEST: text}, head={changes.BUILD_AND_TEST: head})
                self.assertEqual(changes.bat_hipep_change(git), want)


SOURCE_BAT = """name: Build and Test
on:
  pull_request:
env:
  A: 1
jobs:
  changes:
    runs-on: ubuntu-latest
    outputs:
      source: ${{ steps.detect.outputs.source }}
    steps:
      - run: echo changes
  npu-gate:
    runs-on: ubuntu-latest
  build-lin-xrt-portable:
    needs: changes
    uses: ./.github/workflows/lin-build.yml
  build-lin-extension-xrt:
    needs: [changes, build-lin-xrt-portable]
    if: needs.changes.outputs.source == 'true'
    uses: ./.github/workflows/model-extension-build.yml
  test-lin-xrt-portable:
    needs: [changes, build-lin-xrt-portable, npu-gate]
    runs-on: linux
    steps:
      - &checkout-tests
        name: Checkout test scripts
        uses: actions/checkout@v4
      - run: echo linux
  test-lin-extension-xrt:
    needs:
      - changes
      - build-lin-extension-xrt
      - npu-gate
    # needs.changes.outputs.source in a comment reads nothing
    if: >-
      needs.changes.outputs.source == 'true'
    runs-on: linux
    steps:
      - *checkout-tests
      - run: echo extension
  summary:
    runs-on: ubuntu-latest
"""


class BuildAndTestSource(unittest.TestCase):
    """build-and-test.yml reaches the models-from-source and model-extension
    jobs only where the jobs on their path change (bat_source_change): those
    that read the source output and the jobs they need, but changes."""

    def source(self, head: str, base: str = SOURCE_BAT) -> bool:
        git = FakeGit(base={changes.BUILD_AND_TEST: base}, head={changes.BUILD_AND_TEST: head})
        return changes.decide([changes.BUILD_AND_TEST], git).outputs()["source"] == "true"

    def test_the_jobs_on_the_path(self):
        self.assertEqual(changes.source_bat_jobs(SOURCE_BAT),
                         {"build-lin-extension-xrt", "test-lin-extension-xrt", "build-lin-xrt-portable", "npu-gate"})
        jobs = changes.workflow_jobs(SOURCE_BAT)
        self.assertEqual(changes.job_needs(jobs["build-lin-xrt-portable"]), {"changes"})
        self.assertEqual(changes.job_needs(jobs["test-lin-extension-xrt"]),
                         {"changes", "build-lin-extension-xrt", "npu-gate"})
        self.assertEqual(changes.job_needs(jobs["summary"]), set())

    def test_jobs_off_its_path_and_comments(self):
        for old, new in (("echo linux", "echo linux --fast"), ("echo changes", "echo changes2"),
                         ("  summary:\n    runs-on: ubuntu-latest", "  summary:\n    runs-on: ubuntu-24.04"),
                         ("    # needs.changes", "    # still needs.changes")):
            with self.subTest(new=new):
                self.assertFalse(self.source(SOURCE_BAT.replace(old, new)))

    def test_jobs_on_its_path(self):
        for old, new in (("echo extension", "echo extension --all"),
                         ("lin-build.yml\n", "lin-build.yml\n    with: {x: 1}\n"),
                         ("model-extension-build.yml\n", "model-extension-build.yml\n    with: {x: 1}\n"),
                         ("  npu-gate:\n    runs-on: ubuntu-latest", "  npu-gate:\n    runs-on: ubuntu-24.04"),
                         ("  A: 1", "  A: 2"),
                         # The anchored step an extension test runs, though test-lin-xrt-portable holds it.
                         ("actions/checkout@v4", "actions/checkout@v5")):
            with self.subTest(new=new):
                self.assertTrue(self.source(SOURCE_BAT.replace(old, new)))
        # A job that starts reading the output joins the path.
        self.assertTrue(self.source(SOURCE_BAT.replace("    runs-on: linux\n    steps:\n      - &checkout",
                                                       "    if: needs.changes.outputs.source != 'true'\n"
                                                       "    runs-on: linux\n    steps:\n      - &checkout")))

    def test_fails_closed(self):
        self.assertTrue(changes.decide([changes.BUILD_AND_TEST]).source_build)  # no git: the lines cannot be read
        self.assertEqual(changes.bat_source_change(None), "the changed lines cannot be read")
        self.assertTrue(self.source(SOURCE_BAT.replace("- *checkout-tests", "- *unknown-step")))
        none = SOURCE_BAT.replace("needs.changes.outputs.source", "needs.changes.outputs.other")
        git = FakeGit(base={changes.BUILD_AND_TEST: none}, head={changes.BUILD_AND_TEST: none})
        self.assertEqual(changes.bat_source_change(git), "no job reads the source output")

    def test_the_real_workflow(self):
        text = (changes.REPO_ROOT / changes.BUILD_AND_TEST).read_text(encoding="utf-8").replace("\r\n", "\n")
        jobs = changes.source_bat_jobs(text)
        for os_name in ("lin", "win"):
            for runtime in ("xrt", "hrx"):
                self.assertLessEqual({f"build-{os_name}-extension-{runtime}", f"test-{os_name}-extension-{runtime}"},
                                     jobs)
        self.assertLessEqual({"build-lin-source-portable", "build-win-source", "test-lin-source-portable",
                              "test-win-source", "build-lin-xrt-portable", "build-win-hrx", "devkit-stage",
                              "npu-gate", "npu-approve"}, jobs)
        self.assertEqual(jobs & {"changes", "summary", "test-lin-xrt-portable", "test-win-xrt", "test-win-hipep",
                                 "msi-smoke", "ci-checks"}, set())
        # Every alias of theirs resolves, and a product test job's edit is off the path.
        self.assertTrue(changes.jobs_view(text, jobs))
        head = text.replace("\n  test-win-xrt:\n", "\n  test-win-xrt:\n    continue-on-error: true\n", 1)
        git = FakeGit(base={changes.BUILD_AND_TEST: text}, head={changes.BUILD_AND_TEST: head})
        self.assertIsNone(changes.bat_source_change(git))
        head = text.replace("\n  test-win-source:\n", "\n  test-win-source:\n    continue-on-error: true\n", 1)
        git = FakeGit(base={changes.BUILD_AND_TEST: text}, head={changes.BUILD_AND_TEST: head})
        self.assertEqual(changes.bat_source_change(git), "job test-win-source changed")


class BuildAndTestScope(unittest.TestCase):
    """build-and-test.yml is dev-kit CI only where the dev-kit jobs run: its
    dev-kit jobs, not changes (which decides what runs), summary (which
    reports on it), the product jobs or the lines outside the jobs."""

    def decide(self, head: str, base: str = BAT_TEXT):
        git = FakeGit(base={changes.BUILD_AND_TEST: base}, head={changes.BUILD_AND_TEST: head})
        return changes.decide([changes.BUILD_AND_TEST], git)

    def test_product_job_only(self):
        d = self.decide(BAT_TEXT.replace("echo hipep", "echo hipep --bench"))
        self.assertEqual(d.devkit_areas, set())
        self.assertTrue(any("no dev-kit area" in r and "test-win-hipep" in r for r in d.reasons))

    def test_comments_only(self):
        d = self.decide(BAT_TEXT.replace("# a comment", "# another comment\n      # and more"))
        self.assertEqual(d.devkit_areas, set())
        d = self.decide(BAT_TEXT.replace("env:", "# header comment\nenv:"))
        self.assertEqual(d.devkit_areas, set())

    def test_devkit_jobs(self):
        for old, new in (("devkit-engines.yml", "devkit-engines.yml\n    with: {engines: all}"),
                         ("  devkit-engines:\n", "  devkit-engines:\n    needs: changes\n")):
            with self.subTest(new=new):
                d = self.decide(BAT_TEXT.replace(old, new))
                self.assertEqual((d.devkit_areas, d.devkit_ci), (changes.ALL_DEVKIT_AREAS, [changes.BUILD_AND_TEST]))
                # No dev-kit source beside it: the smoke build.
                self.assertEqual(d.outputs()["devkit_engines"], "smoke")

    def test_changes_summary_and_outside_jobs(self):
        # The job that decides what runs, the one that reports on it, and the
        # lines every job reads: no dev-kit job changed.
        for old, new in (("echo changes", "echo changes2"),
                         ("  summary:\n    runs-on: ubuntu-latest", "  summary:\n    runs-on: ubuntu-24.04"),
                         ("  A: 1", "  A: 2"), ("  pull_request:", "  pull_request:\n  merge_group:")):
            with self.subTest(new=new):
                d = self.decide(BAT_TEXT.replace(old, new))
                self.assertEqual((d.devkit_areas, d.devkit_ci), (set(), []))
                self.assertEqual(d.outputs()["devkit"], "false")

    def test_the_bench_jobs_are_no_devkit_ci(self):
        # BENCH_CI: Build and Test runs the benches for engine or kernel source only.
        base = BAT_TEXT.replace("  summary:", "  devkit-bench:\n    uses: ./.github/workflows/devkit-bench.yml\n"
                                              "  summary:")
        d = self.decide(base.replace("devkit-bench.yml", "devkit-bench.yml\n    with: {x: 1}"), base)
        self.assertEqual(d.devkit_areas, set())

    def test_step_moved_between_jobs_counts(self):
        # A step taken out of test-win-hipep and put into a dev-kit job: a dev-kit change.
        base = BAT_TEXT.replace("  test-win-hipep:", "  devkit-static:\n    steps:\n      - run: echo static\n"
                                                     "  test-win-hipep:")
        head = base.replace("      # a comment\n      - run: echo hipep\n", "      # a comment\n")
        head = head.replace("      - run: echo static\n", "      - run: echo static\n      - run: echo hipep\n")
        self.assertEqual(self.decide(head, base).devkit_areas, changes.ALL_DEVKIT_AREAS)
        # Into changes: none.
        head = base.replace("      # a comment\n      - run: echo hipep\n", "      # a comment\n")
        head = head.replace("      - run: echo changes\n", "      - run: echo changes\n      - run: echo hipep\n")
        self.assertEqual(self.decide(head, base).devkit_areas, set())

    def test_long_block_moved_across_a_job_boundary_counts(self):
        # A block longer than the boundary between a dev-kit job and the next
        # (product) job, moved across it: a line diff keeps the block equal and
        # shows only the next job's header as changed. The view does not.
        block = "".join(f"      - run: echo step {i}\n" for i in range(12))
        base = ("jobs:\n  devkit-stage:\n    runs-on: ubuntu-latest\n    steps:\n" + block
                + "  npu-gate:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo gate\n")
        head = ("jobs:\n  devkit-stage:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo kept\n"
                + "  npu-gate:\n    runs-on: ubuntu-latest\n    steps:\n" + block + "      - run: echo gate\n")
        base = base.replace("      - run: echo step 0\n", "      - run: echo kept\n      - run: echo step 0\n")
        self.assertEqual(self.decide(head, base).devkit_areas, changes.ALL_DEVKIT_AREAS)
        # The same block moved within npu-gate alone is not one.
        gate = "jobs:\n  devkit-stage:\n    runs-on: ubuntu-latest\n  npu-gate:\n    steps:\n"
        self.assertEqual(self.decide(gate + "      - run: echo gate\n" + block,
                                     gate + block + "      - run: echo gate\n").devkit_areas, set())

    def test_alias_in_a_devkit_job_fails_closed(self):
        anchored = BAT_TEXT.replace("      - run: echo hipep\n", "      - &step\n        run: echo hipep\n")
        aliased = anchored.replace("  summary:", "  devkit-static:\n    steps:\n      - *step\n  summary:")
        # Only the anchor's job changed, but a dev-kit job reads it.
        self.assertEqual(self.decide(aliased.replace("echo hipep", "echo hipep2"), aliased).devkit_areas,
                         changes.ALL_DEVKIT_AREAS)
        # In changes, which is no dev-kit job, an alias is read as any line.
        aliased = anchored.replace("      - run: echo changes\n", "      - run: echo changes\n      - *step\n")
        self.assertEqual(self.decide(aliased.replace("echo hipep", "echo hipep2"), aliased).devkit_areas, set())
        # A glob is no alias.
        globbed = BAT_TEXT.replace("      - run: echo changes\n", "      - run: ls src/*.py\n")
        self.assertEqual(self.decide(globbed.replace("echo hipep", "echo hipep2"), globbed).devkit_areas, set())

    def test_unusual_job_keys_fail_closed(self):
        for key in ("  'devkit-x':", "  devkit-x: {uses: ./x.yml}", '  "test-x":'):
            with self.subTest(key=key):
                text = BAT_TEXT.replace("  summary:\n", f"{key}\n    runs-on: x\n  summary:\n")
                self.assertEqual(self.decide(text.replace("echo hipep", "echo hipep2"), text).devkit_areas,
                                 changes.ALL_DEVKIT_AREAS)

    def test_new_devkit_job(self):
        head = BAT_TEXT.replace("  summary:", "  devkit-new:\n    runs-on: ubuntu-latest\n  summary:")
        self.assertEqual(self.decide(head).devkit_areas, changes.ALL_DEVKIT_AREAS)

    def test_unreadable_fails_closed(self):
        self.assertEqual(changes.decide([changes.BUILD_AND_TEST]).devkit_areas, changes.ALL_DEVKIT_AREAS)
        git = FakeGit(base={}, head={changes.BUILD_AND_TEST: BAT_TEXT})
        self.assertEqual(changes.decide([changes.BUILD_AND_TEST], git).devkit_areas, changes.ALL_DEVKIT_AREAS)

    def test_job_of_lines(self):
        jobs = changes.workflow_job_of_lines(BAT_TEXT)
        lines = BAT_TEXT.splitlines()
        self.assertIsNone(jobs[lines.index("  A: 1")])
        self.assertIsNone(jobs[lines.index("jobs:")])
        self.assertEqual(jobs[lines.index("      - run: echo hipep")], "test-win-hipep")
        self.assertEqual(jobs[lines.index("  summary:")], "summary")

    def test_real_workflow_names_the_devkit_jobs(self):
        # The jobs a dev-kit CI change runs (every dev-kit job but the bench,
        # which a CI change does not select) need only jobs DEVKIT_BAT_JOBS
        # names, so a change to what they need is dev-kit CI too, and
        # changes, which decides what runs: the outputs they read from it are
        # WorkflowWiring's to check.
        text = (changes.REPO_ROOT / changes.BUILD_AND_TEST).read_text(encoding="utf-8")
        # Its dev-kit view reads (plain job keys, no YAML alias in a dev-kit job), so
        # a product-job edit is judged by the view, not failed closed.
        self.assertIn("devkit-engines", changes.devkit_bat_view(text))
        owner = changes.workflow_job_of_lines(text)
        jobs = {j for j in owner if j}
        self.assertLessEqual({"changes", "devkit-engines", "devkit-xclbins", "devkit-stage", "summary"}, jobs)
        dev = {j for j in jobs if changes.DEVKIT_BAT_JOBS.match(j)}
        needs: dict = {}
        lines = text.splitlines()
        for i, line in enumerate(lines):
            m = re.match(r"^    needs:(.*)$", line)
            if not (m and owner[i]):
                continue
            names = re.findall(r"[A-Za-z0-9_-]+", m.group(1))
            j = i + 1
            while not names and j < len(lines) and re.match(r"^      - ", lines[j]):
                names.append(lines[j].split("- ", 1)[1].strip())
                j += 1
            needs[owner[i]] = set(names)
        self.assertTrue(needs.get("summary"), "summary's needs were not read")
        self.assertNotIn("summary", dev)
        self.assertFalse({j for j in dev if j.startswith("devkit-bench")})
        for job in sorted(dev):
            with self.subTest(job=job):
                self.assertLessEqual(needs.get(job, set()) & jobs, dev | {"changes"},
                                     f"{job} needs a job outside DEVKIT_BAT_JOBS")


def block_keys(text: str, start: str, indent: int) -> set:
    """The keys at indent under the first line equal to start (a mapping's
    `key:` line), up to the next line at or above start's indent."""
    lines = text.replace("\r\n", "\n").split("\n")
    at = lines.index(start)
    out = set()
    for line in lines[at + 1:]:
        if line.strip() and not line.strip().startswith("#") and len(line) - len(line.lstrip()) < indent:
            break
        m = re.match(rf"^ {{{indent}}}([A-Za-z0-9_-]+):", line)
        if m:
            out.add(m.group(1))
    return out


class WorkflowWiring(unittest.TestCase):
    """What a job of build-and-test.yml reads from another is what that one
    sets: every needs.<job>.outputs.<key> is an output of the job (or of the
    workflow it calls), every steps.detect.outputs.<key> an output of
    detect-changes, every steps.changes.outputs.<key> there an output of
    changes.py, and every steps.<id>.outputs.<key> in the changes job a step
    of that job. Checked here on every run, the wiring between the code that
    decides what runs and the jobs it starts needs no dev-kit build of its
    own (changes.py DECIDERS)."""

    @classmethod
    def setUpClass(cls):
        root = changes.REPO_ROOT
        cls.wf = (root / changes.BUILD_AND_TEST).read_text(encoding="utf-8").replace("\r\n", "\n")
        cls.detect = (root / ".github/actions/detect-changes/action.yml").read_text(encoding="utf-8")
        owner = changes.workflow_job_of_lines(cls.wf)
        cls.jobs: dict = {}
        for line, job in zip(cls.wf.split("\n"), owner):
            if job:
                cls.jobs.setdefault(job, []).append(line)

    def outputs_of(self, job: str) -> set:
        lines = self.jobs[job]
        text = "\n".join(lines)
        called = re.search(r"^    uses: \./\.github/workflows/([\w.-]+)$", text, re.M)
        if called:
            workflow = (changes.REPO_ROOT / ".github/workflows" / called.group(1)).read_text(encoding="utf-8")
            on_call = workflow[workflow.index("\n  workflow_call:\n") + 1:]
            return block_keys(on_call, "    outputs:", 6)
        return block_keys(text, "    outputs:", 6) if "    outputs:" in lines else set()

    def test_needs_outputs(self):
        read = set(re.findall(r"needs\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_-]+)", self.wf))
        self.assertTrue(any(job == "changes" for job, _ in read))
        for job, key in sorted(read):
            with self.subTest(job=job, key=key):
                self.assertIn(job, self.jobs)
                self.assertIn(key, self.outputs_of(job))

    def test_detect_changes_outputs(self):
        outputs = block_keys(self.detect, "outputs:", 2)
        changes_job = "\n".join(self.jobs["changes"])
        for key in sorted(set(re.findall(r"steps\.detect\.outputs\.([A-Za-z0-9_-]+)", changes_job))):
            with self.subTest(key=key):
                self.assertIn(key, outputs)
        printed = set(changes.decide([]).outputs())
        for key in sorted(set(re.findall(r"steps\.changes\.outputs\.([A-Za-z0-9_]+)", self.detect))):
            with self.subTest(changes_py=key):
                self.assertIn(key, printed)

    def test_changes_job_step_outputs(self):
        # Every steps.<id>.outputs.<key> the changes job reads (its outputs:
        # mapping, which the dev-kit jobs read too, and its later steps) names
        # a step of that job: a renamed or dropped step cannot leave an output
        # empty without failing here.
        changes_job = "\n".join(self.jobs["changes"])
        ids = set(re.findall(r"^\s+id: ([A-Za-z0-9_-]+)\s*$", changes_job, re.M))
        read = set(re.findall(r"steps\.([A-Za-z0-9_-]+)\.outputs\.", changes_job))
        self.assertTrue(read)
        for step in sorted(read):
            with self.subTest(step=step):
                self.assertIn(step, ids)


class Decide(unittest.TestCase):
    def test_model_list_change_names_changed_families(self):
        base = catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"), lfm2__1b=("LFM2", "lfm2"))
        head = json.loads(base)
        head["models"]["lfm2"]["1b"]["default_context_length"] = 4096
        head["models"]["d3"] = {"lite": {"name": "D3", "details": {"family": "d3"}}}
        head = json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
        d = changes.decide([changes.MODEL_LIST], git, head)
        self.assertEqual(d.families, {"lfm2", "d3"})

    def test_oga_hipep_entries_name_no_family(self):
        base = catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"), lfm2__1b=("LFM2", "lfm2"))
        head = json.loads(base)
        head["models"]["gemma3-oga-hipep"] = {"4b": {"name": "Gemma3-4B_gpuep", "details": {"family": "gemma3"}}}
        gpu_only = json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: gpu_only})
        d = changes.decide([changes.MODEL_LIST], git, gpu_only)
        self.assertEqual((d.families, d.suites_value(), d.runs_hipep()), (set(), "none", True))
        self.assertEqual(d.outputs()["hipep_models"], "gemma3-oga-hipep:4b")
        # An NPU entry changed beside it still names its family.
        head["models"]["lfm2"]["1b"]["default_context_length"] = 4096
        both = json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: both})
        d = changes.decide([changes.MODEL_LIST], git, both)
        self.assertEqual((d.families, d.suites_value(), d.runs_hipep()), ({"lfm2"}, "chat,prefix_cache,api", True))
        # A removed one still runs HIPEP, but is no model to test.
        git = FakeGit(base={changes.MODEL_LIST: gpu_only}, head={changes.MODEL_LIST: base})
        d = changes.decide([changes.MODEL_LIST], git, base)
        self.assertEqual((d.runs_hipep(), d.outputs()["hipep_models"]), (True, ""))

    def test_oga_hipep_edits_without_new_weights_test_their_family(self):
        base = json.loads(catalog(**{"qwen3.5-oga-hipep__9b": ("Q35-9B_gpuep", "qwen3.5"),
                                     "qwen3.5-oga-hipep__122b": ("Q35-122B_gpuep", "qwen3.5"),
                                     "gemma3-oga-hipep__4b": ("Gemma3-4B_gpuep", "gemma3"),
                                     "lfm2__1b": ("LFM2", "lfm2")}))

        def outcome(head):
            b, h = json.dumps(base), json.dumps(head)
            git = FakeGit(base={changes.MODEL_LIST: b}, head={changes.MODEL_LIST: h})
            d = changes.decide([changes.MODEL_LIST], git, h)
            out = d.outputs()
            return d.families, out["hipep"], out["hipep_models"], out["hipep_families"]

        # A capability or context length on many entries (as a catalog-wide
        # capabilities edit does): no new weights, so each family's one model
        # runs, not every edited entry re-verified and tested.
        head = json.loads(json.dumps(base))
        for mid in ("qwen3.5-oga-hipep", "gemma3-oga-hipep"):
            for e in head["models"][mid].values():
                e["capabilities"] = ["tools"]
        head["models"]["qwen3.5-oga-hipep"]["122b"]["default_context_length"] = 4096
        self.assertEqual(outcome(head), (set(), "true", "", "gemma3,qwen3.5"))
        # An NPU family changed beside them does not: the oga-hipep backend loads none of its entries.
        head["models"]["lfm2"]["1b"]["default_context_length"] = 4096
        self.assertEqual(outcome(head), ({"lfm2"}, "true", "", "gemma3,qwen3.5"))
        # New weights for one of them still make it required.
        head["models"]["qwen3.5-oga-hipep"]["122b"]["name"] = "Q35-122B_gpuep_v2"
        self.assertEqual(outcome(head)[2:], ("qwen3.5-oga-hipep:122b", "gemma3,qwen3.5"))
        # So does a raised flm_min_version, which makes flm pull again.
        head = json.loads(json.dumps(base))
        head["models"]["gemma3-oga-hipep"]["4b"]["flm_min_version"] = "9.9.9"
        self.assertEqual(outcome(head)[2:], ("gemma3-oga-hipep:4b", "gemma3"))

    def test_oga_hipep_edits_that_still_need_the_entry_itself(self):
        base = json.loads(catalog(**{"qwen3.5-oga-hipep__9b": ("Q35-9B_gpuep", "qwen3.5"),
                                     "gemma3-oga-hipep__4b": ("Gemma3-4B_gpuep", "gemma3")}))

        def outcome(head):
            b, h = json.dumps(base), json.dumps(head)
            git = FakeGit(base={changes.MODEL_LIST: b}, head={changes.MODEL_LIST: h})
            out = changes.decide([changes.MODEL_LIST], git, h).outputs()
            return out["hipep_models"], out["hipep_families"]

        # Pointed at other hashes in model_info.json: new weights.
        head = json.loads(json.dumps(base))
        head["models"]["gemma3-oga-hipep"]["4b"]["model_info_key"] = "other"
        self.assertEqual(outcome(head), ("gemma3-oga-hipep:4b", "gemma3"))
        # Left without a family, it has no family model to stand for it.
        head = json.loads(json.dumps(base))
        head["models"]["gemma3-oga-hipep"]["4b"]["details"] = {}
        self.assertEqual(outcome(head), ("gemma3-oga-hipep:4b", ""))

    def test_an_entry_moved_onto_oga_hipep_is_required(self):
        base = catalog(**{"lfm2__1b": ("LFM2", "lfm2"), "qwen3__0_6b": ("Q", "qwen3")})
        head = json.loads(base)
        head["models"]["lfm2"]["1b"]["backend"] = "oga-hipep"
        head = json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
        d = changes.decide([changes.MODEL_LIST], git, head)
        self.assertEqual(d.outputs()["hipep_models"], "lfm2:1b")
        self.assertTrue(d.runs_hipep())

    def test_backend_key_overrides_the_oga_hipep_suffix(self):
        base = catalog(**{"gemma3-oga-hipep__4b": ("Gemma3-4B_gpuep", "gemma3"), "lfm2__1b": ("LFM2", "lfm2")})

        def outcome(base, head):
            git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
            d = changes.decide([changes.MODEL_LIST], git, head)
            return d.families, d.suites_value(), d.outputs()["hipep_models"]

        # An -oga-hipep entry moved to an NPU backend runs on the NPU, and
        # Test Windows HIPEP still runs, since it ran there before, though
        # no longer on that model.
        head = json.loads(base)
        head["models"]["gemma3-oga-hipep"]["4b"]["backend"] = "flm"
        moved = json.dumps(head)
        self.assertEqual(outcome(base, moved)[0], {"gemma3"})
        self.assertNotEqual(outcome(base, moved)[1], "none")
        self.assertEqual(outcome(base, moved)[2], "")
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: moved})
        self.assertTrue(changes.decide([changes.MODEL_LIST], git, moved).runs_hipep())
        # And an edit to it, once there, names its family too.
        head["models"]["gemma3-oga-hipep"]["4b"]["default_context_length"] = 4096
        self.assertEqual(outcome(moved, json.dumps(head))[0], {"gemma3"})
        # An entry that names the oga-hipep backend runs on the GPU whatever its name.
        head = json.loads(base)
        head["models"]["lfm2"]["1b"]["backend"] = "oga-hipep"
        self.assertEqual(outcome(json.dumps(head), json.dumps(head).replace("LFM2", "LFM2b")),
                         (set(), "none", "lfm2:1b"))

    def test_model_info_of_an_entry_moved_off_oga_hipep_names_its_family(self):
        base = catalog(**{"gemma3-oga-hipep__4b": ("x", "gemma3"), "lfm2__1b": ("y", "lfm2")})
        head = json.loads(base)
        head["models"]["gemma3-oga-hipep"]["4b"]["backend"] = "flm"
        head = json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: base, changes.MODEL_INFO: '{}'},
                      head={changes.MODEL_LIST: head, changes.MODEL_INFO: '{"gemma3-oga-hipep:4b": 2}'})
        d = changes.decide([changes.MODEL_INFO], git, head)
        self.assertEqual(d.families, {"gemma3"})
        self.assertNotEqual(d.suites_value(), "none")
        self.assertTrue(d.runs_hipep())

    def test_catalog_fields_outside_models_run_every_suite(self):
        base = catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"), lfm2__1b=("LFM2", "lfm2"))

        def outcome(head):
            text = json.dumps(head)
            git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: text})
            d = changes.decide([changes.MODEL_LIST], git, text)
            return d.families, d.suites_value(), d.runs_hipep()

        head = json.loads(base)
        head["model_path"] = "models2"
        self.assertEqual(outcome(head), (set(), "all", True))
        # model_path is the folder of every model: an entry changed beside it narrows nothing.
        head["models"]["gemma3-oga-hipep"] = {"4b": {"name": "Gemma3-4B_gpuep", "details": {"family": "gemma3"}}}
        self.assertEqual(outcome(head), (set(), "all", True))
        head["models"]["lfm2"]["1b"]["default_context_length"] = 4096
        self.assertEqual(outcome(head), ({"lfm2"}, "all", True))
        # A field only one side has counts too.
        head["model_path"] = "models"
        head["schema"] = 2
        self.assertEqual(outcome(head), ({"lfm2"}, "all", True))

    def test_model_info_of_oga_hipep_entries_names_no_family(self):
        cat = catalog(**{"gemma3-oga-hipep__4b": ("x", "gemma3"), "lfm2__1b": ("y", "lfm2")})
        git = FakeGit(base={changes.MODEL_LIST: cat, changes.MODEL_INFO: '{"lfm2:1b": 1}'},
                      head={changes.MODEL_LIST: cat, changes.MODEL_INFO: '{"lfm2:1b": 1, "gemma3-oga-hipep:4b": 2}'})
        d = changes.decide([changes.MODEL_INFO], git, cat)
        self.assertEqual((d.families, d.suites_value(), d.runs_hipep()), (set(), "none", True))
        self.assertEqual(d.outputs()["hipep_models"], "gemma3-oga-hipep:4b")

    def test_model_list_without_git_adds_nothing(self):
        d = changes.decide([changes.MODEL_LIST], None, catalog(a__b=("A", "qwen3")))
        self.assertTrue(d.run_tests)
        self.assertEqual(d.families, set())
        # Its oga-hipep entries may have changed too.
        self.assertTrue(d.runs_hipep())

    def test_model_info_change_maps_through_catalog(self):
        cat = catalog(**{"qwen3-core__4b": ("x", "qwen3"), "lfm2__1b": ("y", "lfm2")})
        git = FakeGit(base={changes.MODEL_LIST: cat, changes.MODEL_INFO: '{"lfm2:1b": 1, "q": 2}'},
                      head={changes.MODEL_LIST: cat, changes.MODEL_INFO: '{"lfm2:1b": 3, "q": 2}'})
        self.assertEqual(changes.decide([changes.MODEL_INFO], git, cat).families, {"lfm2"})

    def test_shared_server_files_need_audio_lines(self):
        files = ["src/server/rest_handler.cpp"]
        self.assertFalse(changes.decide(files, FakeGit(lines="+  tag = \"qwen3\";")).asr_full)
        self.assertTrue(changes.decide(files, FakeGit(lines="-  // handle audio upload")).asr_full)

    def test_r2t2_engine_runs_the_whole_asr_set_on_r2t2(self):
        for f in ("src/lib/xrt/libqwen3_asr_npu.so", "src/lib/hrx/qwen3_asr_npu.dll",
                  "src/include/models/qwen3_asr/flm/aie2p/qwen3_asr_npu.hpp",
                  "src/include/AutoModel/modeling_qwen3_asr.hpp",
                  "src/common/AutoModel/modeling_qwen3_asr_audio.cpp",
                  "src/common/AutoModel/modeling_qwen3_asr_stream.cpp"):
            with self.subTest(f=f):
                out = cli("--files", f)
                self.assertEqual((families(out), out["suites"], out["asr_full"]),
                                 ({"r2t2", "qwen3-asr"}, "asr", "true"))
        # each model loads its own xclbin folder
        out = cli("--files", "src/xclbins/Confucius4-R2T2-NPU2/a.xclbin")
        self.assertEqual((families(out), out["suites"], out["asr_full"]), ({"r2t2"}, "asr", "true"))
        out = cli("--files", "src/xclbins/Qwen3-ASR-1.7B-NPU2/a.xclbin")
        self.assertEqual((families(out), out["suites"]), ({"qwen3-asr"}, "asr"))

    def test_family_suites_route_by_catalog_label(self):
        """Decision, embedding and transcription entries go to the suite that
        tests them, by their label, whatever the family: d1 to decision,
        r2t2 and cohere-transcribe2 to asr (never chat); chat families to
        chat, prefix_cache and api, and asr too when one has audio."""
        real = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        for fams, want in (({"d1"}, {"decision"}), ({"d3"}, {"decision"}),
                           ({"embed-gemma"}, {"embedding"}), ({"embed-gemma2"}, {"embedding"}), ({"bert-embed"}, {"embedding"}),
                           ({"whisper-v3"}, {"asr"}),
                           ({"r2t2"}, {"asr"}), ({"cohere-transcribe2"}, {"asr"}),
                           ({"qwen3"}, {"chat", "prefix_cache", "api"}),
                           ({"gemma4e"}, {"chat", "prefix_cache", "api", "asr"})):
            with self.subTest(fams=fams):
                self.assertEqual(changes.family_suites(fams, real), want)
                # The same without a catalog that lists them.
                if "chat" not in want:
                    self.assertEqual(changes.family_suites(fams, {}), want)
        labelled = {"d9:1b": {"label": ["decision"], "details": {"family": "d9"}},
                    "mix:a": {"label": ["transcription"], "asr": True, "details": {"family": "mix"}},
                    "mix:b": {"details": {"family": "mix"}}}
        self.assertEqual(changes.family_suites({"d9"}, labelled), {"decision"})
        self.assertEqual(changes.family_suites({"mix"}, labelled), {"asr", "chat", "prefix_cache", "api"})
        # A model_list.json change to a d1 entry selects decision alone.
        base = catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"))
        head = json.loads(base)
        head["models"]["d1"] = {"2b": {"name": "D1-2B-NPU2", "label": ["decision"], "details": {"family": "d1"}}}
        head = json.dumps(head)
        d = changes.decide([changes.MODEL_LIST], FakeGit(base={changes.MODEL_LIST: base},
                                                         head={changes.MODEL_LIST: head}), head)
        self.assertEqual((d.families, d.suites_value(), d.new_models), ({"d1"}, "decision", ["d1:2b"]))

    def test_a_new_model_runs_every_suite_of_its_kind(self):
        """Not just its family's: a chat model chat, prefix_cache and api
        (asr too with audio), a decision or embedding model its own suite."""
        self.assertEqual(changes.model_suites({"details": {"family": "qwen3"}}),
                         {"chat", "prefix_cache", "api"})
        self.assertEqual(changes.model_suites({"asr": True, "details": {"family": "gemma4e"}}),
                         {"chat", "prefix_cache", "api", "asr"})
        self.assertEqual(changes.model_suites({"label": ["decision"], "details": {"family": "d9"}}), {"decision"})
        self.assertEqual(changes.model_suites({"details": {"family": "d1"}}), {"decision"})
        self.assertEqual(changes.model_suites({"label": ["embeddings"], "details": {"family": "e"}}),
                         {"embedding"})
        self.assertEqual(changes.model_suites({"label": ["reranking"], "details": {"family": "r"}}), {"rerank"})
        self.assertEqual(changes.model_suites({"label": ["audio", "transcription"], "asr": True,
                                               "details": {"family": "t"}}), {"asr"})
        # A chat model with audio added to a family whose other entries are
        # transcription models: its own suites, not only the family's asr.
        base = {"model_path": "models", "models": {"mix": {"a": {
            "name": "A", "label": ["transcription"], "asr": True, "details": {"family": "mix"}}}}}
        head = json.loads(json.dumps(base))
        head["models"]["mix"]["chat"] = {"name": "B", "asr": True, "details": {"family": "mix"}}
        base, head = json.dumps(base), json.dumps(head)
        d = changes.decide([changes.MODEL_LIST], FakeGit(base={changes.MODEL_LIST: base},
                                                         head={changes.MODEL_LIST: head}), head)
        self.assertEqual((d.new_models, d.suites_value()), (["mix:chat"], "chat,prefix_cache,api,asr"))
        # Republished weights (model_info.json) count as new too.
        cat = catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"))
        git = FakeGit(base={changes.MODEL_LIST: cat, changes.MODEL_INFO: '{"qwen3:0_6b": 1}'},
                      head={changes.MODEL_LIST: cat, changes.MODEL_INFO: '{"qwen3:0_6b": 2}'})
        d = changes.decide([changes.MODEL_INFO], git, cat)
        self.assertEqual((d.new_models, d.suites_value()), (["qwen3:0_6b"], "chat,prefix_cache,api"))

    def test_new_models_are_entries_with_new_weights(self):
        base = json.loads(catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"), lfm2__1b=("LFM2", "lfm2"),
                                  **{"qwen3.5-oga-hipep__9b": ("Q35-9B_gpuep", "qwen3.5")}))
        for tags in base["models"].values():
            for e in tags.values():
                e["supported_platforms"] = ["aie2p"]
        base["models"]["qwen3.5-oga-hipep"]["9b"]["supported_platforms"] = None
        head = json.loads(json.dumps(base))
        # Metadata only: the runners already have these weights.
        head["models"]["lfm2"]["1b"]["default_context_length"] = 4096
        # New weights for an existing id.
        head["models"]["qwen3"]["0_6b"]["name"] = "Qwen3-0.6B-NPU2-v2"
        # A new NPU model, a new corelib-only one no runner can run, a new GPU one.
        head["models"]["big"] = {"120b": {"name": "Big-120B-NPU2", "supported_platforms": ["aie2p"],
                                          "details": {"family": "big"}},
                                 "120b-core": {"name": "Big-core", "supported_platforms": ["dev04"],
                                               "details": {"family": "big"}}}
        head["models"]["big-oga-hipep"] = {"70b": {"name": "Big_gpuep", "details": {"family": "big"}}}
        base, head = json.dumps(base), json.dumps(head)
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
        d = changes.decide([changes.MODEL_LIST], git, head)
        self.assertEqual(d.new_models, ["big:120b", "qwen3:0_6b"])
        # A GPU entry is required on Test Windows HIPEP whether its weights are
        # new or it is only edited (its output is hipep_models).
        self.assertEqual(d.outputs()["hipep_models"], "big-oga-hipep:70b")
        self.assertEqual(d.outputs()["new_models"], "big:120b,qwen3:0_6b")
        self.assertTrue(d.runs_hipep())
        self.assertIn("big", d.families)
        # Without a base to compare, nothing is new: the run tests everything anyway.
        self.assertEqual(changes.decide([changes.MODEL_LIST], None, head).new_models, [])

    def test_republished_weights_are_new(self):
        """Weights republished under the same name: another file list, or a raised
        flm_min_version (which makes flm pull fetch them again)."""
        base = catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"), lfm2__1b=("LFM2", "lfm2"),
                       gemma3__1b=("Gemma3-1B", "gemma3-text"))
        for field_, value in (("files", ["model.q4nx", "extra.bin"]), ("file_url", "https://x"),
                              ("flm_min_version", "9.9.9")):
            with self.subTest(field=field_):
                head = json.loads(base)
                head["models"]["lfm2"]["1b"][field_] = value
                head = json.dumps(head)
                git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
                self.assertEqual(changes.decide([changes.MODEL_LIST], git, head).new_models, ["lfm2:1b"])
        # New file hashes in model_info.json, by id or by model_info_key.
        cat = json.loads(base)
        cat["models"]["gemma3"]["1b"]["model_info_key"] = "g1"
        cat = json.dumps(cat)
        git = FakeGit(base={changes.MODEL_LIST: cat,
                            changes.MODEL_INFO: '{"lfm2:1b": [{"oid": "a"}], "g1": [{"oid": "b"}]}'},
                      head={changes.MODEL_LIST: cat,
                            changes.MODEL_INFO: '{"lfm2:1b": [{"oid": "c"}], "g1": [{"oid": "d"}]}'})
        d = changes.decide([changes.MODEL_INFO], git, cat)
        self.assertEqual((d.new_models, d.families), (["gemma3:1b", "lfm2:1b"], {"lfm2", "gemma3-text"}))

    def test_records_no_download_reads_are_inert(self):
        """flm reads the model_info.json record of each file in an entry's
        files and no other (download_records): a change to any other record
        (a model card's README.md, a LICENSE) builds and tests nothing, also
        beside documentation; one to a downloaded file's record is new
        weights."""
        cat = json.loads(catalog(qwen4__35b=("Qwen4-NPU2", "qwen4"), lfm2__1b=("LFM2", "lfm2")))
        for tags in cat["models"].values():
            for e in tags.values():
                e["files"] = ["config.json", "model.q4nx"]
        cat = json.dumps(cat)

        def rec(path, oid):
            return {"type": "file", "oid": oid, "size": 1, "path": path}

        def info(card="a", weights="b", license_=True, **extra):
            qwen4 = [rec("README.md", card), rec("config.json", "c"), rec("model.q4nx", weights)]
            return json.dumps({"qwen4:35b": qwen4 + ([rec("LICENSE", "l")] if license_ else []),
                               "lfm2:1b": [rec("config.json", "c"), rec("model.q4nx", "m")], **extra})

        def decide(head_info, *files):
            git = FakeGit(base={changes.MODEL_LIST: cat, changes.MODEL_INFO: info()},
                          head={changes.MODEL_LIST: cat, changes.MODEL_INFO: head_info})
            d = changes.decide([changes.MODEL_INFO, *files], git, cat)
            d.pull_request = True
            return d

        for why, head_info in (("a model card's new hash", info(card="z")),
                               ("records no download reads removed", info(license_=False))):
            for files in ((), ("docs/docs/models/qwen.md",)):
                with self.subTest(why=why, files=files):
                    d = decide(head_info, *files)
                    self.assertEqual((d.run_tests, d.inert, d.new_models, d.families, d.binary, d.builds()),
                                     (False, [changes.MODEL_INFO], [], set(), [], False))
                    self.assertIn("model_info.json records no download reads", d.summary())
        # Beside other product code it selects nothing of its own.
        d = decide(info(card="z"), "src/server/server.cpp")
        self.assertEqual((d.run_tests, d.new_models, d.binary), (True, [], ["src/server/server.cpp"]))
        # A downloaded file's new hash is new weights, whatever else changed.
        d = decide(info(card="z", weights="y"))
        self.assertEqual((d.inert, d.new_models, d.families), ([], ["qwen4:35b"], {"qwen4"}))
        # So is a record without a path, which the lookup would fail on.
        d = decide(info(card="z").replace('"path": "README.md"', '"name": "README.md"'))
        self.assertEqual((d.inert, d.new_models), ([], ["qwen4:35b"]))
        # A record set no entry uses (another catalog may) is not known to be
        # inert: every suite, as for any change no family stands for.
        d = decide(info(**{"other:1b": [rec("config.json", "c")]}))
        self.assertEqual((d.inert, d.new_models, d.suites_value()), ([], [], "all"))
        # Unknown sides compare as before: the whole record set.
        self.assertFalse(changes.inert_model_info(None, cat))
        self.assertIsNone(changes.download_records(None, ["config.json"]))

    def test_preferred_source_downloads_count(self):
        """A preferred_source downloads its own files, from the entry's record
        set or its own (download_views): a change to the record of a file only
        it downloads is new weights; one to a record neither reads is inert."""
        def rec(path, oid):
            return {"type": "file", "oid": oid, "size": 1, "path": path}

        for key in ("lfm2:1b", "lfm2:1b@amd"):
            with self.subTest(record_set=key):
                cat = json.loads(catalog(lfm2__1b=("LFM2", "lfm2")))
                patch = {"files": ["config.json", "q.bin"]} | ({"model_info_key": key} if "@" in key else {})
                cat["models"]["lfm2"]["1b"].update(files=["config.json"], preferred_source=patch)
                cat = json.dumps(cat)

                def info(q="q", card="r"):
                    sets = {"lfm2:1b": [rec("config.json", "c")]}
                    sets.setdefault(key, [rec("config.json", "c")]).extend([rec("q.bin", q), rec("README.md", card)])
                    return json.dumps(sets)

                def decide(head):
                    git = FakeGit(base={changes.MODEL_LIST: cat, changes.MODEL_INFO: info()},
                                  head={changes.MODEL_LIST: cat, changes.MODEL_INFO: head})
                    return changes.decide([changes.MODEL_INFO], git, cat)

                self.assertEqual((decide(info(q="z")).inert, decide(info(q="z")).new_models), ([], ["lfm2:1b"]))
                self.assertEqual(decide(info(card="z")).inert, [changes.MODEL_INFO])

    def test_families_missing_from_catalog_are_dropped(self):
        d = changes.decide(["src/lib/hrx/libqwen3_npu.so"], None, catalog(a__b=("A", "qwen3")))
        self.assertEqual((d.families, d.code_families), (set(), {"qwen3"}))

    def test_table_matches_catalog(self):
        """Every family the written tables name exists in the real catalog,
        and every catalog family is reachable from some engine path: an
        engine's or a frontend's (family_tables, which keep only catalog
        families), a corelib backend's or a subsystem's."""
        text = (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")
        known = {changes.family_of(e) for e in changes.load_catalog(text).values()}
        written = {f for fams in changes.CORE_FAMILIES.values() for f in fams}
        written |= {f for _, _, fams in changes.SUBSYSTEMS for f in fams}
        written |= {f for fams in changes.ENGINE_NAMES.values() for f in fams}
        self.assertEqual(written - known, set())
        tables = changes.family_tables(changes.load_devkit_engines())
        named = written | {f for table in (tables.engines, tables.frontends) for fams in table.values() for f in fams}
        self.assertEqual(known - named, set())

    def test_gpu_families_come_from_the_head_catalog(self):
        """A frontend reaches Test Windows HIPEP when its family has a GPU entry
        in the head catalog, and any frontend does when there is no catalog."""
        cat = catalog(**{"gemma3-oga-hipep__4b": ("Gemma3-4B_gpuep", "gemma3"), "lfm2__1b": ("LFM2", "lfm2")})
        self.assertEqual(changes.gpu_families(changes.load_catalog(cat)), {"gemma3"})
        self.assertTrue(changes.decide(["src/common/AutoModel/modeling_gemma3.cpp"], None, cat).runs_hipep())
        self.assertFalse(changes.decide(["src/common/AutoModel/modeling_lfm2.cpp"], None, cat).runs_hipep())
        self.assertTrue(changes.decide(["src/common/AutoModel/modeling_lfm2.cpp"], None, None).runs_hipep())
        # The NPU engine of a family with a GPU entry does not reach it.
        self.assertFalse(changes.decide(["src/lib/xrt/gemma3_npu.dll"], None, cat).runs_hipep())


class DevKit(unittest.TestCase):
    """flm-dev-kit/ selects dev-kit areas, never product builds or suites."""

    def test_devkit_only_runs_no_product_job(self):
        out = cli("--files", "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py",
                  "flm-dev-kit/FLM_DLL/detail/qwen2_npu/qwen2_npu.cpp")
        self.assertEqual((out["run_tests"], out["families"], out["asr_full"], out["hipep"], out["new_models"]),
                         ("false", "", "false", "false", ""))
        self.assertEqual((out["devkit"], out["devkit_areas"]), ("true", "xclbin,dll"))
        self.assertIn("flm-dev-kit only", out["summary"])

    def test_each_area(self):
        cases = {
            "flm-dev-kit/FLM_Xclbin/Gemma4/gemma4_decoding/kernel/k.cc": "xclbin",
            "flm-dev-kit/FLM_DLL/detail/qwen2_npu/qwen2_npu.cpp": "dll",
            "flm-dev-kit/FLM_Q4NX_Converter/q4nx/model_converter.py": "converter",
            "flm-dev-kit/FLM_Pybind/SmolVLA/Makefile": "pybind",
            "flm-dev-kit/aie2p-launchlib/launchlib/tools/txn_dump.py": "launchlib",
            # In no area: every area, as an unknown product path runs every suite.
            "flm-dev-kit/env.sh": "xclbin,dll,converter,pybind,launchlib",
            # Files another area builds from (DEVKIT_ALSO), one per row.
            "flm-dev-kit/FLM_Xclbin/host_common/buffer.hpp": "xclbin,pybind",
            "flm-dev-kit/FLM_Xclbin/Whisper/encoder_MM/iron/mm.py": "xclbin,launchlib",
            "flm-dev-kit/FLM_DLL/cmake/flm_xrt_win.cmake": "dll,launchlib",
            "flm-dev-kit/FLM_DLL/detail/whisper_npu/whisper_encoder.cpp": "dll,launchlib",
            "flm-dev-kit/FLM_DLL/include/buffer.hpp": "xclbin,dll,launchlib",
            "flm-dev-kit/FLM_DLL/detail/q4nx/q4_npu_eXpress.cpp": "xclbin,dll,launchlib",
            "flm-dev-kit/FLM_DLL/detail/hunyuan_npu/hunyuan_npu.cpp": "xclbin,dll",
            "flm-dev-kit/FLM_DLL/detail/minicpm_ocr_npu/image/npu/x.cpp": "xclbin,dll",
            # The RTP lock goes with an engine change.
            "flm-dev-kit/FLM_Xclbin/rtp_addresses.lock.txt": "xclbin,dll",
        }
        for path, areas in cases.items():
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"]), ("false", "true", areas))

    def test_devkit_docs_are_nothing(self):
        out = cli("--files", "flm-dev-kit/README.md", "flm-dev-kit/AGENTS.md",
                  "flm-dev-kit/FLM_Xclbin/kernel_assignment.md", "flm-dev-kit/FLM_DLL/.gitignore")
        self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"]), ("false", "false", ""))
        # kernel_assignment.md is read by the catalog check, which still runs.
        self.assertEqual(out["devkit_catalog"], "true")
        self.assertEqual(out["summary"], "documentation only: NPU tests skipped; dev-kit catalog check runs")
        out = cli("--files", "flm-dev-kit/README.md", "flm-dev-kit/AGENTS.md")
        self.assertEqual((out["devkit"], out["devkit_catalog"]), ("false", "false"))
        self.assertEqual(out["summary"], "documentation only: NPU tests skipped")

    def test_mixed_keeps_product_rules_for_product_paths(self):
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "src/lib/xrt/libqwen3_npu.so")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit"], out["devkit_areas"]),
                         ("true", "chat,prefix_cache,api", "true", "dll"))
        self.assertEqual(families(out), engine_fams("qwen3_npu"))
        out = cli("--files", "flm-dev-kit/FLM_Xclbin/MM/Makefile", "src/server/server.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit_areas"]), ("true", "all", "xclbin"))
        # Product documentation beside dev-kit code still builds no product.
        out = cli("--files", "flm-dev-kit/FLM_Xclbin/MM/Makefile", "docs/index.md")
        self.assertEqual((out["run_tests"], out["devkit_areas"]), ("false", "xclbin"))

    def test_product_files_the_devkit_links_select_its_areas(self):
        # The prebuilt aiebu: every area that links it, and the product rules
        # (a shared library: every suite) still apply.
        for path in ("src/lib/xrt/libaiebu.a", "src/lib/xrt/aiebu_static.lib"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["suites"], out["devkit"], out["devkit_areas"]),
                                 ("true", "all", "true", "xclbin,dll,pybind,launchlib"))
        # Anything else in src/lib/xrt is on the dev-kit engines' -L path.
        out = cli("--files", "src/lib/xrt/libcurl_extra.so")
        self.assertEqual((out["run_tests"], out["devkit_areas"]), ("true", "dll"))
        self.assertEqual(devkit_families(out), changes.every_engine_family(changes.load_devkit_engines()))
        # A library an engines.json unit builds is the dev kit's output (what
        # a swap commits), not a link input: the product rules only.
        for path in ("src/lib/xrt/libqwen3_npu.so", "src/lib/xrt/qwen3_npu.dll", "src/lib/xrt/qwen3_npu.lib",
                     "src/lib/xrt/q4_npu_eXpress.dll", "src/lib/xrt/libgemm.so"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"], out["devkit_stage"]),
                                 ("true", "false", "", "false"))
        out = cli("--files", "src/lib/xrt/libqwen3_npu.so")
        self.assertEqual(families(out), engine_fams("qwen3_npu"))

    def test_push_after_a_swap_selects_only_the_changed_engine(self):
        # A later push diffs base...head with the swapped libraries in it:
        # they must not widen the selection to every engine.
        src = "flm-dev-kit/FLM_DLL/detail/gemma_npu/x.cpp"
        alone = cli("--files", src)
        swapped = cli("--files", src, "src/lib/xrt/gemma_npu.dll", "src/lib/xrt/gemma_npu.lib",
                      "src/lib/xrt/libgemma_npu.so", "src/lib/hrx/gemma_npu.dll", "src/lib/hrx/libgemma_npu.so")
        self.assertEqual(devkit_families(alone), engine_fams("gemma_npu", users=True))
        for key in ("devkit_families", "devkit_areas", "devkit_stage", "devkit_bench"):
            self.assertEqual(swapped[key], alone[key], key)
        # The HRX engine builds fetch the pinned package through hrx-integration/:
        # the dll area and every dev-kit engine's families; the product rules
        # still run everything.
        for path in ("hrx-integration/hrx-release.env", "hrx-integration/fetch-hrx-release.ps1"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"]),
                                 ("true", "true", "dll"))
                self.assertEqual(devkit_families(out), changes.every_engine_family(changes.load_devkit_engines()))
        # setup_windows_deps.ps1 builds xrt_coreutil.lib from .github/windows-deps/,
        # which the dev-kit Windows engines link: the dll area too.
        out = cli("--files", ".github/windows-deps/xrt_coreutil.def")
        self.assertEqual((out["devkit"], out["devkit_areas"]), ("true", "dll"))
        self.assertEqual(devkit_families(out), changes.every_engine_family(changes.load_devkit_engines()))
        # The dev kit reads nothing from src/lib/hrx or src/lib itself.
        for path in ("src/lib/hrx/libaiebu.a", "src/lib/libcurl.dll", "src/server/server.cpp"):
            with self.subTest(path=path):
                self.assertEqual(cli("--files", path)["devkit"], "false")

    def test_devkit_ci_selects_every_area(self):
        for path in (".github/workflows/build-and-test.yml",
                     ".github/actions/devkit-build-lib-lin/action.yml",
                     ".github/actions/devkit-build-lib-win/action.yml", ".github/workflows/devkit-engines.yml",
                     ".github/workflows/devkit-xclbins.yml", ".github/actions/devkit-xclbin-plan/action.yml",
                     ".github/actions/devkit-build-xclbins/action.yml",
                     ".github/actions/devkit-assemble-xclbins/action.yml",
                     ".github/script/ci/devkit_xclbin_plan.py", ".github/script/ci/devkit_assemble_xclbins.py"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"]),
                                 ("true", "true", "xclbin,dll,converter,pybind,launchlib"))
        self.assertEqual(cli("--files", ".github/workflows/lin-build.yml")["devkit"], "false")
        # The code that decides what runs is not CI the dev-kit jobs run.
        for path in (".github/script/ci/changes.py", ".github/actions/detect-changes/action.yml",
                     ".github/script/ci/reuse_main.py"):
            with self.subTest(path=path):
                self.assertEqual(cli("--files", path)["devkit"], "false")

    def test_kernel_image_selects_nothing(self):
        # The aie-build image, its check, its pins and the workflow that
        # builds it: devkit-aie-image.yml tests them, so no dev-kit area (the
        # kernel jobs build in the published image), no product build or
        # suite, no engine family.
        paths = ("docker/aie-build.Dockerfile", "docker/aie-build-check.sh", "docker/aie-build.pdi.sha256",
                 "flm-dev-kit/FLM_Xclbin/toolchain.lock", ".github/workflows/devkit-aie-image.yml")
        for path in paths:
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["families"], out["devkit"], out["devkit_areas"],
                                  out["devkit_families"]), ("false", "", "false", "", ""))
                self.assertIn("kernel build image only", out["summary"])
        out = cli("--files", *paths)
        self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"]), ("false", "false", ""))
        # The pinned digest is what the kernel jobs build in: the xclbin area.
        out = cli("--files", "flm-dev-kit/FLM_Xclbin/toolchain.image", "flm-dev-kit/FLM_Xclbin/toolchain.lock")
        self.assertEqual((out["run_tests"], out["devkit_areas"]), ("false", "xclbin"))
        self.assertIn("flm-dev-kit only", out["summary"])
        # Beside a kernel source, the kernel source still selects its area.
        out = cli("--files", "docker/aie-build.Dockerfile", "flm-dev-kit/FLM_Xclbin/MM/Makefile")
        self.assertEqual((out["run_tests"], out["devkit_areas"]), ("false", "xclbin"))
        # Beside product code, the product rules still see the product file.
        out = cli("--files", "docker/aie-build.Dockerfile", "src/server/server.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit_areas"]), ("true", "all", ""))
        # The product's own build image: build-container.yml builds it on a
        # schedule; a pull request's builds pull the published one.
        out = cli("--files", "Dockerfile")
        self.assertEqual((out["run_tests"], out["devkit"]), ("false", "false"))
        # Other dev-kit workflows are still the dev-kit CI: every area.
        out = cli("--files", ".github/workflows/devkit-xclbins.yml")
        self.assertEqual(out["devkit_areas"], "xclbin,dll,converter,pybind,launchlib")

    def test_stage(self):
        # A dev-kit engine: its files are staged, and no product suite of its
        # own (run_tests false: the portable packages build for the staged
        # files, whose selection devkit_stage.py adds).
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit_stage"]),
                         ("false", "none", "false", "true"))
        self.assertIn("portable packages built with the dev-kit files staged", out["summary"])
        # A kernel: the kernel build names the models, so staging runs.
        out = cli("--files", "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit_families"], out["devkit_stage"]),
                         ("false", "none", "", "true"))
        # Areas with no NPU test, and dll files that build no engine: none.
        for path in ("flm-dev-kit/FLM_Q4NX_Converter/q4nx/model_converter.py",
                     "flm-dev-kit/FLM_Pybind/SmolVLA/Makefile",
                     "flm-dev-kit/aie2p-launchlib/launchlib/tools/txn_dump.py",
                     "flm-dev-kit/FLM_DLL/build_qwen3vl.sh",
                     "flm-dev-kit/FLM_DLL/model_list.json"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["run_tests"], out["suites"], out["devkit_stage"]),
                                 ("false", "none", "false"))
                self.assertIn("product builds and NPU tests skipped", out["summary"])
        # Beside product code the product rules still decide the suites.
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "src/server/server.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit_stage"]), ("true", "all", "true"))
        # The dev-kit CI builds every area but stages nothing (no source
        # changed: nothing to swap); unknown changes stage every family.
        for path in (".github/workflows/build-and-test.yml", ".github/script/ci/devkit_stage.py",
                     ".github/workflows/devkit-xclbins.yml", ".github/actions/devkit-stage-apply/action.yml"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["devkit_areas"], out["devkit_families"], out["devkit_stage"]),
                                 ("xclbin,dll,converter,pybind,launchlib", "", "false"))
        self.assertEqual(cli("--base", "0" * 40, "--head", "HEAD")["devkit_stage"], "true")
        # Beside the CI change, the source still stages.
        out = cli("--files", ".github/script/ci/changes.py", "flm-dev-kit/FLM_DLL/detail/d3_npu/d3_npu.cpp")
        self.assertEqual((devkit_families(out), out["devkit_stage"]), (engine_fams("d3_npu", users=True), "true"))
        # Documentation and product-only changes: none.
        self.assertEqual(cli("--files", "docs/a.md")["suites"], "none")
        self.assertEqual(cli("--files", "src/server/server.cpp")["devkit_stage"], "false")

    def test_catalog_files_run_the_catalog_check(self):
        """What src/ ships and the dev-kit JSON describing it run
        devkit-static (devkit_catalog), and select no dev-kit build."""
        for path in ("src/model_list.json", "src/xclbins/Qwen3-8B-NPU2/attn.xclbin",
                     "src/xclbins/Qwen3-8B-NPU2/README.txt", "src/lib/hrx/libqwen3_npu.so",
                     "src/lib/xrt/libqwen3_npu.so", "src/lib/libcurl.dll",
                     "flm-dev-kit/FLM_DLL/engines.json", "flm-dev-kit/FLM_Xclbin/kernel_assignment.json",
                     "flm-dev-kit/FLM_Xclbin/kernel_assignment.md", "flm-dev-kit/FLM_Xclbin/build_units.json"):
            with self.subTest(path=path):
                self.assertEqual(cli("--files", path)["devkit_catalog"], "true")
        # Only the model list: no dev-kit area, so no dev-kit build or overlay.
        out = cli("--files", "src/model_list.json")
        self.assertEqual((out["devkit"], out["devkit_areas"], out["devkit_stage"]), ("false", "", "false"))
        self.assertIn("dev-kit catalog check runs", out["summary"])
        out = cli("--files", "src/lib/hrx/libqwen3_npu.so")
        self.assertEqual((out["devkit"], out["devkit_areas"]), ("false", ""))
        for path in ("src/server/server.cpp", "src/model_info.json", "flm-dev-kit/FLM_DLL/model_list.json",
                     "flm-dev-kit/FLM_Xclbin/MM/Makefile", "docs/a.md"):
            with self.subTest(path=path):
                self.assertEqual(cli("--files", path)["devkit_catalog"], "false")
        self.assertEqual(cli("--base", "0" * 40, "--head", "HEAD")["devkit_catalog"], "true")
        self.assertEqual(changes.decide([]).outputs()["devkit_catalog"], "false")

    def test_shipped_kernel_is_rebuilt_to_compare_without_staging(self):
        out = cli("--files", "src/xclbins/Llama-3.1-8B-NPU2/layer.xclbin")
        self.assertEqual((out["run_tests"], out["devkit"], out["devkit_areas"], out["devkit_families"],
                          out["devkit_stage"]), ("true", "true", "xclbin", "", "false"))
        self.assertEqual(families(out), {"llama3"})
        self.assertIn("shipped kernels rebuilt to compare", out["summary"])
        # Other files in the folder are no kernel.
        self.assertEqual(cli("--files", "src/xclbins/Llama-3.1-8B-NPU2/rtp.txt")["devkit_areas"], "")
        # With a kernel source it stages as for that source alone.
        out = cli("--files", "src/xclbins/Llama-3.1-8B-NPU2/layer.xclbin",
                  "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py")
        self.assertEqual((out["devkit_areas"], out["devkit_stage"]), ("xclbin", "true"))
        self.assertNotIn("rebuilt to compare", out["summary"])
        # With a dev-kit engine: the engine staged, the kernel compared.
        out = cli("--files", "src/xclbins/Llama-3.1-8B-NPU2/layer.xclbin",
                  "flm-dev-kit/FLM_DLL/detail/llama_npu/llama_npu.cpp")
        self.assertEqual((out["devkit_areas"], out["devkit_stage"]), ("xclbin,dll", "true"))

    def test_unknown_files_select_every_area(self):
        out = cli("--base", "0" * 40, "--head", "HEAD")
        self.assertEqual((out["devkit"], out["devkit_areas"]), ("true", "xclbin,dll,converter,pybind,launchlib"))

    def test_no_changed_files_select_no_area(self):
        d = changes.decide([])
        self.assertEqual(d.outputs()["devkit"], "false")


class DevKitBench(unittest.TestCase):
    """devkit_bench: the perf and accuracy benches run only for a model's own
    dev-kit code (devkit_bench_select.py: its engine's code or headers, a
    kernel only its lineage uses, a tag added to engines.json or
    kernel_assignment.json), not for shared code alone, and only when Build
    and Test stages something for them (devkit_stage). devkit_bench_source
    keeps the old meaning (any engine or kernel source, staged), which the
    nightly benches use."""

    def bench(self, *paths: str) -> str:
        out = cli("--files", *paths)
        # Invariant: a bench always has staged packages to bench.
        if out["devkit_bench"] == "true":
            self.assertEqual(out["devkit_stage"], "true", paths)
            self.assertEqual(out["devkit_bench_source"], "true", paths)
        return out["devkit_bench"]

    def source(self, *paths: str) -> str:
        return cli("--files", *paths)["devkit_bench_source"]

    def test_ci_only_changes_do_not_bench(self):
        for path in (".github/workflows/devkit-bench.yml", ".github/workflows/devkit-bench-comment.yml",
                     ".github/actions/devkit-bench-perf/action.yml",
                     ".github/actions/devkit-bench-acc/action.yml",
                     ".github/actions/devkit-overlay-package/action.yml",
                     ".github/script/devkit-bench/compare.py", ".github/script/ci/changes.py",
                     ".github/workflows/build-and-test.yml", ".github/workflows/devkit-aie-image.yml",
                     ".github/script/npu_test/harness.py"):
            with self.subTest(path=path):
                self.assertEqual(self.bench(path), "false")

    def test_bench_ci_selects_nothing(self):
        # Build and Test calls devkit-bench.yml only for engine or kernel
        # source, so it builds, tests and benches nothing for the bench CI
        # alone; dispatching devkit-bench.yml against a run exercises it.
        for path in (".github/script/devkit-bench/acc_common.py", ".github/workflows/devkit-bench.yml",
                     ".github/workflows/devkit-bench-comment.yml",
                     ".github/actions/devkit-bench-perf/action.yml",
                     ".github/actions/devkit-bench-acc/action.yml",
                     ".github/script/ci/test_devkit_bench.py"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["devkit"], out["devkit_areas"], out["devkit_bench"], out["run_tests"]),
                                 ("false", "", "false", "false"))
                self.assertIn("bench CI only", out["summary"])

    def test_bench_ci_beside_other_changes(self):
        out = cli("--files", ".github/workflows/devkit-bench.yml", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp")
        self.assertEqual((out["devkit_areas"], out["devkit_bench"], out["run_tests"]), ("dll", "true", "false"))
        # build-and-test.yml, which calls the bench, is dev-kit CI: every
        # area runs, but it benches nothing by itself.
        out = cli("--files", ".github/workflows/build-and-test.yml")
        self.assertEqual((out["devkit"], out["devkit_bench"]), ("true", "false"))
        # The overlay action the bench reuses is dev-kit CI, still.
        out = cli("--files", ".github/actions/devkit-overlay-package/action.yml")
        self.assertEqual(out["devkit"], "true")

    def test_docs_only_do_not_bench(self):
        self.assertEqual(self.bench("flm-dev-kit/FLM_DLL/README.md", "flm-dev-kit/FLM_Xclbin/kernel_assignment.md",
                                    "flm-dev-kit/README.md", "docs/index.md",
                                    "flm-dev-kit/FLM_Xclbin/Whisper/Figures/Architecture.png",
                                    "flm-dev-kit/FLM_Xclbin/Whisper/Figures/LICENSE.openai-whisper",
                                    "flm-dev-kit/FLM_DLL/.gitignore"), "false")

    def test_engine_source_benches(self):
        for path in ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                     "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu_detail.hpp",
                     "flm-dev-kit/FLM_DLL/detail/qwen3_npu/Makefile",
                     "flm-dev-kit/FLM_DLL/detail/qwen3_npu/CMakeLists.txt",
                     "flm-dev-kit/FLM_DLL/include/models/qwen3/qwen3_npu.hpp"):
            with self.subTest(path=path):
                self.assertEqual(self.bench(path), "true")
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp")
        models = json.loads(out["devkit_bench_models"])
        # One model of each of qwen3_npu's families, smallest first.
        self.assertEqual(len(models), 4, models)
        self.assertIn("qwen3:0.6b", models)
        self.assertIn("dev-kit benches run (4 models)", out["summary"])
        self.assertEqual(out["devkit_bench_shared"], "false")

    def test_shared_engine_code_alone_does_not_bench(self):
        for path in ("flm-dev-kit/FLM_DLL/include/causal_lm.hpp",
                     "flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp",
                     "flm-dev-kit/FLM_DLL/build.sh", "flm-dev-kit/FLM_DLL/build_manylinux.sh"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["devkit_bench"], out["devkit_bench_source"], out["devkit_bench_shared"],
                                  out["devkit_bench_models"]), ("false", "true", "true", ""))
                self.assertIn("no dev-kit bench", out["summary"])

    def test_own_code_benches_beside_shared_code(self):
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp",
                  "flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_decode.cpp")
        self.assertEqual(out["devkit_bench"], "true")
        self.assertEqual(out["devkit_bench_shared"], "true")
        self.assertEqual(set(json.loads(out["devkit_bench_models"])),
                         {"qwen4-lowmem:35b-a3b", "qwen4-lowmem-dflash2:35b-a3b"})

    def test_engine_serving_no_family_does_not_bench(self):
        # qwen3_5_omni serves no catalog family: nothing staged, nothing to bench.
        self.assertEqual(self.bench("flm-dev-kit/FLM_DLL/detail/qwen3_5_omni/qwen3_5_omni_npu.cpp"), "false")

    def test_kernel_source_benches(self):
        for path in ("flm-dev-kit/FLM_Xclbin/Gemma4/decoding/kernel/k.cc",
                     "flm-dev-kit/FLM_Xclbin/Gemma4/decoding/kernel/k.h"):
            with self.subTest(path=path):
                self.assertEqual(self.bench(path), "true")

    def test_unknown_selection_benches_nothing_and_counts_as_shared(self):
        # A map whose base git cannot show (no --base here): the models cannot
        # be picked. No pull request bench (no fallback to an earlier rule);
        # the nightly gives every engine a first bench.
        for path in ("flm-dev-kit/FLM_DLL/engines.json", "flm-dev-kit/FLM_Xclbin/build_units.json",
                     "flm-dev-kit/FLM_Xclbin/kernel_assignment.json"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["devkit_bench"], out["devkit_bench_source"], out["devkit_bench_shared"],
                                  out["devkit_bench_models"]), ("false", "true", "true", ""))
                self.assertIn("could not be picked", out["summary"])

    def test_unowned_header_directory_fails(self):
        res = subprocess.run([sys.executable, str(SCRIPT), "--files",
                              "flm-dev-kit/FLM_DLL/include/models/nosuch/x.hpp"],
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("::error::", res.stdout)
        self.assertIn("include/models/nosuch", res.stdout)
        self.assertIn("HEADERS", res.stdout)
        self.assertNotIn("devkit_bench=", res.stdout)

    def test_shared_kernels_alone_do_not_bench(self):
        # Kernels models of several lineages use, the RTP lock, and the
        # toolchain (which rebuilds every kernel): source, benched nightly.
        for path in ("flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py",
                     "flm-dev-kit/FLM_Xclbin/MM/Makefile",
                     "flm-dev-kit/FLM_Xclbin/MM/makefiles/common.mk",
                     "flm-dev-kit/FLM_Xclbin/rtp_addresses.lock.txt",
                     "flm-dev-kit/FLM_Xclbin/toolchain.image"):
            with self.subTest(path=path):
                self.assertEqual(self.bench(path), "false")
                self.assertEqual(self.source(path), "true")

    def test_kernel_build_image_does_not_bench(self):
        # devkit-aie-image.yml tests these; Build and Test builds nothing for
        # them, so there is nothing to bench.
        for path in ("flm-dev-kit/FLM_Xclbin/toolchain.lock", "docker/aie-build.Dockerfile",
                     "docker/aie-build-check.sh", "docker/aie-build.pdi.sha256"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual(out["devkit_bench"], "false")
                self.assertNotIn("benches run", out["summary"])
        self.assertEqual(self.bench("Dockerfile"), "false")

    def test_other_areas_and_non_build_files_do_not_bench(self):
        for path in ("flm-dev-kit/FLM_Q4NX_Converter/q4nx/model_converter.py",
                     "flm-dev-kit/FLM_Pybind/SmolVLA/Makefile",
                     "flm-dev-kit/aie2p-launchlib/launchlib/tools/txn_dump.py",
                     "flm-dev-kit/FLM_DLL/build_qwen3vl.sh",
                     "flm-dev-kit/FLM_DLL/model_list.json", "flm-dev-kit/FLM_DLL/model_list_linux.json",
                     "flm-dev-kit/env.sh",
                     "src/lib/xrt/libaiebu.a", "src/lib/xrt/libqwen3_npu.so", "hrx-integration/hrx-release.env",
                     "src/server/server.cpp", "src/model_list.json"):
            with self.subTest(path=path):
                self.assertEqual(self.bench(path), "false")

    def test_new_catalog_tag_benches_without_staging(self):
        # A tag the NPU catalog adds is benched even when no dev-kit file
        # changed (it runs on an engine the product already ships).
        base = (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")
        data = json.loads(base)
        data["models"]["qwen3"]["0.6b-x"] = data["models"]["qwen3"]["0.6b"]
        head = json.dumps(data)
        git = FakeGit(base={changes.MODEL_LIST: base}, head={changes.MODEL_LIST: head})
        out = changes.decide([changes.MODEL_LIST], git, head).outputs()
        self.assertEqual((out["devkit_bench"], out["devkit_stage"], out["devkit_bench_source"]),
                         ("true", "false", "false"))
        self.assertEqual(json.loads(out["devkit_bench_models"]), ["qwen3:0.6b-x"])
        # An edit that adds no tag benches nothing.
        out = changes.decide([changes.MODEL_LIST], FakeGit(base={changes.MODEL_LIST: base},
                                                           head={changes.MODEL_LIST: base}), base).outputs()
        self.assertEqual((out["devkit_bench"], out["devkit_bench_models"]), ("false", ""))

    def test_mixed_benches_when_any_file_is_source(self):
        self.assertEqual(self.bench(".github/workflows/devkit-bench.yml", "docs/a.md",
                                    "flm-dev-kit/FLM_Xclbin/Gemma4/decoding/kernel/k.cc"), "true")

    def test_unknown_and_empty(self):
        # Unknown changed files: no pull request bench, shared for the nightly.
        out = cli("--base", "0" * 40, "--head", "HEAD")
        self.assertEqual((out["devkit_bench"], out["devkit_bench_source"], out["devkit_bench_shared"]),
                         ("false", "true", "true"))
        # No changed files tests more on the product side ("when in doubt it
        # tests more"), but the user's rule (bench only when engine or kernel
        # source changed) deliberately overrides that for the benches.
        d = changes.decide([])
        self.assertEqual(d.outputs()["devkit_bench"], "false")
        self.assertTrue(any("no dev-kit benches" in r for r in d.reasons))


def devkit_families(out: dict[str, str]) -> set[str]:
    return set(filter(None, out["devkit_families"].split(",")))


class DevKitFamilies(unittest.TestCase):
    """devkit_families: the families of the dev-kit engines a change touches,
    through flm-dev-kit/FLM_DLL/engines.json."""

    @classmethod
    def setUpClass(cls):
        cls.engines = changes.load_devkit_engines()
        assert cls.engines is not None, changes.DEVKIT_ENGINES
        cls.all = cls.engines.all_families()

    def test_engine_dir_maps_to_its_families(self):
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp")
        self.assertEqual(devkit_families(out), engine_fams("qwen3_npu", users=True))
        self.assertEqual((out["run_tests"], out["families"]), ("false", ""))
        # The reranker's copy of the qwen3 engine serves only the reranker.
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_rerank_npu/qwen3_rerank_prefill.hpp")
        self.assertEqual(devkit_families(out), {"qwen3-reranker"})
        # r2t2's engine (#1068), which qwen3-asr shares and qwen3_tts_npu compiles (its prefill code), through
        # either spelling of its dirs.
        for path in ("flm-dev-kit/FLM_DLL/detail/qwen3_asr_npu/qwen3_asr_npu.cpp",
                     "flm-dev-kit/FLM_DLL/include/models/qwen3_asr/qwen3_asr_npu.hpp"):
            self.assertEqual(devkit_families(cli("--files", path)), {"r2t2", "qwen3-asr", "qwen3-tts"}, path)

    def test_engines_that_use_another_add_their_families(self):
        # d3_npu compiles qwen3_5vl_npu's vision sources; gemma4e_flash and the
        # other gemma4e wrappers' engines include gemma4e's headers.
        for path, engine, user in (("flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/rot_pos_emb.cpp", "qwen3_5vl_npu",
                                    "d3_npu"),
                                   ("flm-dev-kit/FLM_DLL/include/models/gemma4e/gemma4e_npu.hpp", "gemma4e_npu",
                                    "gemma4e_flash")):
            with self.subTest(path=path):
                self.assertIn(user, self.engines.with_users({engine}))
                self.assertLess(self.engines.families(engine), engine_fams(engine, users=True))
                self.assertEqual(devkit_families(cli("--files", path)), engine_fams(engine, users=True))
        # A user does not pull in what it uses.
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/d3_npu/d3_npu.cpp")
        self.assertEqual(devkit_families(out), engine_fams("d3_npu", users=True))
        self.assertEqual(devkit_families(out) & self.engines.families("qwen3_5vl_npu"), set())

    def test_users_of_users_add_their_families(self):
        engines = changes.DevkitEngines.parse(json.dumps({"shared": [], "engines": {
            "a_npu": {"families": ["fa"], "models": [], "uses": []},
            "b_npu": {"families": ["fb"], "models": [], "uses": ["a_npu"]},
            "c_npu": {"families": ["fc"], "models": [], "uses": ["b_npu"]}}}))
        for engine, fams in (("a_npu", {"fa", "fb", "fc"}), ("b_npu", {"fb", "fc"}), ("c_npu", {"fc"})):
            with self.subTest(engine=engine):
                d = changes.decide([f"flm-dev-kit/FLM_DLL/detail/{engine}/x.cpp"], None, None, engines, frozenset())
                self.assertEqual(d.devkit_families, fams)

    def test_shared_code_maps_to_every_family(self):
        for path in ("flm-dev-kit/FLM_DLL/detail/q4nx/q4_npu_eXpress.cpp",
                     "flm-dev-kit/FLM_DLL/detail/mha/mha.cpp",
                     "flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp",
                     "flm-dev-kit/FLM_DLL/detail/dequant/dequant.cpp",
                     "flm-dev-kit/FLM_DLL/detail/lm_head/lm_head.cpp",
                     "flm-dev-kit/FLM_DLL/detail/vision_common/conv3dPatchEmbedding.cpp",
                     "flm-dev-kit/FLM_DLL/include/buffer.hpp",
                     "flm-dev-kit/FLM_DLL/detail/nosuch/x.cpp",
                     "flm-dev-kit/FLM_DLL/cmake/flm_hrx.cmake",
                     "flm-dev-kit/FLM_DLL/build.sh",
                     "flm-dev-kit/FLM_DLL/build_manylinux.sh",
                     "flm-dev-kit/FLM_DLL/hrx.mk",
                     # Not dev-kit engine code, but the engines link or run under them.
                     "src/lib/xrt/libaiebu.a",
                     "src/lib/xrt/libcurl_extra.so",
                     "flm-dev-kit/env.sh"):
            with self.subTest(path=path):
                self.assertEqual(devkit_families(cli("--files", path)), self.all)
        self.assertEqual(devkit_families(cli("--base", "0" * 40, "--head", "HEAD")), self.all)

    def test_no_engine_change_gives_no_families(self):
        for path in ("flm-dev-kit/FLM_DLL/build_qwen3vl.sh",
                     "flm-dev-kit/FLM_DLL/model_list.json",
                     "flm-dev-kit/FLM_DLL/README.md",
                     "flm-dev-kit/FLM_DLL/detail/qwen3_npu/README.md",
                     "flm-dev-kit/FLM_Xclbin/MM/host7_mt_variant_bias/iron/mm.py",
                     "flm-dev-kit/FLM_Q4NX_Converter/convert.py",
                     "src/lib/hrx/libqwen3_npu.so",
                     "src/server/server.cpp"):
            with self.subTest(path=path):
                self.assertEqual(cli("--files", path)["devkit_families"], "")

    def test_engines_json_change_tests_the_changed_entries(self):
        head = json.loads((changes.REPO_ROOT / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        base = json.loads(json.dumps(head))
        base["engines"]["qwen2_npu"]["models"] = []
        del base["engines"]["lfm3_npu"]
        git = FakeGit(base={changes.DEVKIT_ENGINES: json.dumps(base)})
        d = changes.decide([changes.DEVKIT_ENGINES], git, None, changes.DevkitEngines.parse(json.dumps(head)))
        self.assertEqual(d.devkit_families, engine_fams("qwen2_npu", users=True) | engine_fams("lfm3_npu", users=True))
        # Without the base to compare with: every family.
        d = changes.decide([changes.DEVKIT_ENGINES], None, None, changes.DevkitEngines.parse(json.dumps(head)))
        self.assertEqual(d.devkit_families, self.all)

    def test_malformed_engines_json_reads_as_unreadable(self):
        good = {"shared": ["q4nx"], "engines": {"a_npu": {"families": ["a"], "models": [], "uses": []}}}
        self.assertEqual(changes.DevkitEngines.parse(json.dumps(good)).families("a_npu"), {"a"})
        for field, value in (("families", "qwen2"), ("uses", "b_npu"), ("models", [1])):
            bad = json.loads(json.dumps(good))
            bad["engines"]["a_npu"][field] = value
            with self.subTest(field=field):
                self.assertIsNone(changes.DevkitEngines.parse(json.dumps(bad)))
        self.assertIsNone(changes.DevkitEngines.parse(json.dumps({**good, "engines": {"a_npu": []}})))
        self.assertIsNone(changes.DevkitEngines.parse(json.dumps({**good, "shared": "q4nx"})))

    def test_engines_json_families_are_the_catalogs(self):
        """Every dev-kit engine's families, what a change to it tests (here
        and, through changes.family_tables, for its src/ library, headers
        and tests), are catalog families, among them the family of every
        catalog model it serves."""
        text = (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")
        cat = changes.load_catalog(text)
        known = {changes.family_of(e) for e in cat.values()}
        for eng, entry in self.engines.engines.items():
            with self.subTest(engine=eng):
                self.assertEqual(set(entry["families"]) - known, set())
                served = {changes.family_of(cat[m]) for m in entry["models"] if m in cat}
                self.assertEqual(served - set(entry["families"]), set())


def devkit_engines(out: dict[str, str]) -> set[str]:
    return set(filter(None, out["devkit_engines"].split(",")))


class DevKitEngineBuild(unittest.TestCase):
    """devkit_engines: the engines devkit-engines builds, those devkit-stage
    stages and their users, or all of them."""

    @classmethod
    def setUpClass(cls):
        cls.engines = changes.load_devkit_engines()
        assert cls.engines is not None, changes.DEVKIT_ENGINES

    def test_one_engine_builds_what_is_staged_and_its_users(self):
        # d3_npu compiles qwen3_5vl_npu's vision sources; gemma4e_flash and the
        # other gemma4e wrappers' engines include gemma4e's headers. A user
        # does not pull in what it uses.
        for path, engine, built, not_built in (
                ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "qwen3_npu", set(), set()),
                ("flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/rot_pos_emb.cpp", "qwen3_5vl_npu", {"d3_npu"}, set()),
                ("flm-dev-kit/FLM_DLL/include/models/gemma4e/gemma4e_npu.hpp", "gemma4e_npu", {"gemma4e_flash"},
                 set()),
                ("flm-dev-kit/FLM_DLL/detail/d3_npu/d3_npu.cpp", "d3_npu", set(), {"qwen3_5vl_npu"})):
            users = self.engines.with_users({engine})
            want = users | self.engines.serving({f for e in users for f in self.engines.families(e)})
            with self.subTest(path=path):
                self.assertLessEqual({engine} | built, want)
                self.assertEqual(want & not_built, set())
                out = cli("--files", path)
                self.assertEqual(devkit_engines(out), want)
                self.assertEqual(out["devkit_stage"], "true")

    def test_build_covers_what_devkit_stage_stages(self):
        """devkit_stage.py stages devkit_overlay.units_to_overlay(families)
        from the devkit-libs-* the build uploads: every one must be built."""
        import devkit_overlay
        for engine in sorted(self.engines.engines):
            if not self.engines.families(engine):
                continue
            files = [f"flm-dev-kit/FLM_DLL/detail/{engine}/x.cpp"]
            d = changes.decide(files, None, None, self.engines, frozenset())
            with self.subTest(engine=engine):
                units, every = devkit_overlay.units_to_overlay(self.engines, d.devkit_families)
                self.assertFalse(every)
                built = set(filter(None, d.outputs()["devkit_engines"].split(",")))
                self.assertLessEqual(set(units), built)
                self.assertLessEqual(self.engines.with_users({engine}), built)
                self.assertNotIn("all", built)
                # Every name is a directory build.sh and build.ps1 accept.
                for name in built:
                    self.assertTrue((changes.REPO_ROOT / "flm-dev-kit/FLM_DLL/detail" / name).is_dir(), name)

    def test_shared_or_unscoped_changes_build_every_engine(self):
        for files in (("flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp",),
                      ("flm-dev-kit/FLM_DLL/include/buffer.hpp",),
                      ("flm-dev-kit/FLM_DLL/build.sh",),
                      ("src/lib/xrt/libaiebu.a",),
                      ("hrx-integration/hrx-release.env",),
                      # Beside the dev-kit CI, which alone is a smoke build.
                      ("hrx-integration/hrx-release.env", ".github/workflows/devkit-xclbins.yml"),
                      # The engine build CI alone: it changes how every engine builds.
                      (".github/workflows/devkit-engines.yml",),
                      (".github/actions/devkit-build-lib-lin/action.yml",),
                      (".github/actions/devkit-build-lib-win/action.yml",),
                      (".github/actions/devkit-build-lib-assemble/action.yml",),
                      (".github/actions/devkit-build-lib-check/action.yml",),
                      (".github/script/ci/devkit_engine_shards.py",),
                      (".github/script/ci/devkit_engine_seconds.json",),
                      (".github/script/ci/devkit_symbol_clash.py",),
                      (".github/script/ci/setup_windows_deps.ps1",),
                      # Files that build into no engine library: no families, no staging.
                      ("flm-dev-kit/FLM_DLL/build_qwen3vl.sh",),
                      ("flm-dev-kit/FLM_DLL/tests/hrx_executable_ownership_test.cpp",),
                      # An engine serving no family stages nothing: built in full, as before.
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_5_omni/x.cpp",),
                      # One engine plus shared code, or plus the engine build CI.
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       "flm-dev-kit/FLM_DLL/detail/mha/mha.cpp"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/actions/devkit-build-lib-win/action.yml"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/workflows/devkit-engines.yml"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/script/ci/devkit_symbol_clash.py"),
                      # The shard planner, its timings and the actions that assemble and check the shards.
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/script/ci/devkit_engine_shards.py"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/script/ci/devkit_engine_seconds.json"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/actions/devkit-build-lib-assemble/action.yml"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/actions/devkit-build-lib-check/action.yml"),
                      # The Windows dependencies every Windows engine builds against.
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/script/ci/setup_windows_deps.ps1"),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",
                       ".github/windows-deps/xrt_coreutil.def")):
            with self.subTest(files=files):
                self.assertEqual(cli("--files", *files)["devkit_engines"], "all")
        # The rest of the dev-kit CI (the other dev-kit jobs), and the code
        # that decides what runs, do not change how an engine builds.
        for ci in (".github/script/ci/changes.py", ".github/script/ci/test_changes.py",
                   ".github/workflows/build-and-test.yml", ".github/actions/devkit-stage-apply/action.yml"):
            with self.subTest(ci=ci):
                out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", ci)
                self.assertEqual(out["devkit_engines"], "qwen3_npu")
        self.assertEqual(cli("--base", "0" * 40, "--head", "HEAD")["devkit_engines"], "all")
        self.assertEqual(changes.decide(None).outputs()["devkit_engines"], "all")

    def test_no_dll_area_builds_nothing(self):
        for path in ("docs/a.md", "src/server/server.cpp", "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py",
                     "flm-dev-kit/FLM_DLL/README.md"):
            with self.subTest(path=path):
                self.assertEqual(cli("--files", path)["devkit_engines"], "")
        d = changes.decide(["flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp"])
        d.skip_for_swap()
        self.assertEqual(d.outputs()["devkit_engines"], "")

    def test_engines_json_change_builds_the_changed_entries_that_remain(self):
        head = json.loads((changes.REPO_ROOT / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        base = json.loads(json.dumps(head))
        base["engines"]["qwen2_npu"]["models"] = []
        base["engines"]["gone_npu"] = {"families": ["gone"], "models": [], "uses": []}
        git = FakeGit(base={changes.DEVKIT_ENGINES: json.dumps(base)})
        d = changes.decide([changes.DEVKIT_ENGINES], git, None, changes.DevkitEngines.parse(json.dumps(head)))
        self.assertEqual(d.outputs()["devkit_engines"], "qwen2_npu")
        # Only a dropped engine changed: no family, so every engine, as before.
        base = json.loads(json.dumps(head))
        base["engines"]["gone_npu"] = {"families": ["gone"], "models": [], "uses": []}
        git = FakeGit(base={changes.DEVKIT_ENGINES: json.dumps(base)})
        d = changes.decide([changes.DEVKIT_ENGINES], git, None, changes.DevkitEngines.parse(json.dumps(head)))
        self.assertEqual(d.outputs()["devkit_engines"], "all")

    def test_engines_that_serve_a_staged_family_are_built(self):
        """Two engines serving one family: a change to one stages both, so
        both are built."""
        engines = changes.DevkitEngines.parse(json.dumps({"shared": ["q4nx"], "engines": {
            "a_npu": {"families": ["fa", "shared-fam"], "models": [], "uses": []},
            "b_npu": {"families": ["shared-fam"], "models": [], "uses": []},
            "c_npu": {"families": ["fc"], "models": [], "uses": []}}}))
        d = changes.decide(["flm-dev-kit/FLM_DLL/detail/a_npu/a.cpp"], None, None, engines, frozenset())
        self.assertEqual(d.devkit_families, {"fa", "shared-fam"})
        self.assertEqual(d.outputs()["devkit_engines"], "a_npu,b_npu")
        # Every engine touched: "all", not a list.
        d = changes.decide(["flm-dev-kit/FLM_DLL/detail/a_npu/a.cpp", "flm-dev-kit/FLM_DLL/detail/c_npu/c.cpp"],
                           None, None, engines, frozenset())
        self.assertEqual(d.outputs()["devkit_engines"], "all")


class DevKitSmoke(unittest.TestCase):
    """A pull request that changes only CI: the code that decides what runs
    or reports on it selects no dev-kit area by itself; the CI the dev-kit
    jobs run gets a smoke build (devkit_engines "smoke": the fastest
    engines, one job per XRT build and two shards per HRX build; the kernel
    plan's canaries), nothing staged; dev-kit source beside it builds as it
    did."""

    DECIDE = (".github/script/ci/changes.py", ".github/actions/detect-changes/action.yml",
              ".github/script/ci/reuse_main.py",
              # OUTSIDE_BUILD_AND_TEST, or CI no dev-kit job runs.
              ".github/script/ci/ci_select.py", ".github/ci/manifest.yml", ".github/script/ci/carry_verdict.py",
              ".github/script/ci/test_changes.py", ".github/script/npu_test/harness.py")
    # The dev-kit CI but the engine build CI (ENGINE_BUILD_CI), which keeps
    # the full build (test_the_engine_build_ci_builds_every_engine).
    RUN = (".github/workflows/devkit-xclbins.yml", ".github/actions/devkit-xclbin-plan/action.yml",
           ".github/script/ci/devkit_check.py", ".github/script/ci/aie_image_hash.py",
           ".github/script/ci/devkit_xclbin_seconds.json")
    ENGINE_CI = (".github/workflows/devkit-engines.yml", ".github/actions/devkit-build-lib-lin/action.yml",
                 ".github/actions/devkit-build-lib-win/action.yml",
                 ".github/actions/devkit-build-lib-assemble/action.yml",
                 ".github/actions/devkit-build-lib-check/action.yml", ".github/script/ci/devkit_engine_shards.py",
                 ".github/script/ci/devkit_engine_seconds.json", ".github/script/ci/devkit_symbol_clash.py",
                 ".github/script/ci/setup_windows_deps.ps1")
    ENGINE = "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp"

    def test_deciders_select_no_devkit_area(self):
        for path in self.DECIDE:
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["devkit"], out["devkit_areas"], out["devkit_engines"], out["devkit_stage"]),
                                 ("false", "", "", "false"))
        self.assertEqual(cli("--files", *self.DECIDE)["devkit"], "false")
        for path in self.DECIDE[:3]:
            with self.subTest(decider=path):
                self.assertTrue(changes.DECIDERS.match(path))
                self.assertFalse(changes.DEVKIT_CI.match(path))
                self.assertTrue(any(f"{path}: decides what runs" in r for r in changes.decide([path]).reasons))

    def test_the_ci_the_devkit_jobs_run_gets_a_smoke_build(self):
        for path in self.RUN:
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((out["devkit_areas"], out["devkit_families"], out["devkit_engines"],
                                  out["devkit_stage"], out["devkit_runtimes"]),
                                 ("xclbin,dll,converter,pybind,launchlib", "", "smoke", "false", "xrt,hrx"))
                self.assertIn("(smoke build for the dev-kit CI)", out["summary"])
        out = cli("--files", *self.RUN, *self.DECIDE)
        self.assertEqual((out["devkit_engines"], out["devkit_stage"]), ("smoke", "false"))

    def test_the_engine_build_ci_builds_every_engine(self):
        # Its flags reach every engine and its shards and their assembly only
        # show with many engines: alone, and beside the rest of the CI, it
        # builds every engine, staging nothing.
        for path in self.ENGINE_CI:
            with self.subTest(path=path):
                self.assertTrue(changes.ENGINE_BUILD_CI.match(path))
                d = changes.decide([path])
                self.assertEqual((d.devkit_smoke, d.outputs()["devkit_engines"], d.outputs()["devkit_stage"]),
                                 (False, "all", "false"))
                self.assertTrue(any("ENGINE_BUILD_CI" in r for r in d.reasons), d.reasons)
        out = cli("--files", *self.ENGINE_CI[:1], *self.RUN, *self.DECIDE)
        self.assertEqual((out["devkit_engines"], out["devkit_stage"]), ("all", "false"))

    def test_devkit_source_keeps_its_build(self):
        alone = cli("--files", self.ENGINE)["devkit_engines"]
        self.assertNotIn(alone, ("", "smoke", "all"))
        ci = ".github/workflows/devkit-engines.yml"
        for files, engines in (
                # Beside the engine build CI an engine builds every engine, as before.
                ((ci, self.ENGINE), "all"),
                # Beside the rest of the dev-kit CI, its own closure.
                ((".github/script/ci/devkit_stage.py", self.ENGINE), alone),
                # Shared code, files no engine compiles, the HRX pin, a library the engines link.
                ((ci, "flm-dev-kit/FLM_DLL/detail/gemm/gemm.cpp"), "all"),
                ((ci, "flm-dev-kit/FLM_DLL/tests/hrx_executable_ownership_test.cpp"), "all"),
                ((ci, "hrx-integration/hrx-release.env"), "all"),
                ((ci, "src/lib/xrt/libaiebu.a"), "all"),
                # Kernel source selects no engine: beside the engine build CI
                # every engine builds; beside the rest of the dev-kit CI the
                # engines stay a smoke build. The kernels stage either way.
                ((ci, "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py"), "all"),
                ((".github/workflows/devkit-xclbins.yml", "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py"), "smoke")):
            with self.subTest(files=files):
                out = cli("--files", *files)
                self.assertEqual(out["devkit_engines"], engines)
                self.assertEqual(out["devkit_stage"], cli("--files", files[1])["devkit_stage"])
        self.assertEqual(changes.decide(None).outputs()["devkit_engines"], "all")

    def test_a_verified_swap_builds_nothing(self):
        d = changes.decide(list(self.RUN))
        d.skip_for_swap()
        self.assertEqual((d.devkit_ci, d.devkit_smoke, d.outputs()["devkit_engines"]), ([], False, ""))


class Prebuilts(unittest.TestCase):
    """src/lib and src/xclbins map to families; shared or unknown files run all."""

    def test_engine_library_maps_to_its_family(self):
        for path, engine in (("src/lib/xrt/libgemma_text_npu.so", "gemma_text_npu"),
                             ("src/lib/hrx/gemma4e_dflash.dll", "gemma4e_dflash"),
                             ("src/lib/hrx/gemma4e_dflash.lib", "gemma4e_dflash"),
                             ("src/lib/xrt/libqwen3vl_flash.so", "qwen3vl_flash"),
                             ("src/lib/hrx/libhy_mem_npu.so", "hy_mem_npu"),
                             ("src/lib/xrt/inkling2_npu.dll", "inkling2_npu"),
                             ("src/lib/hrx/libminicpm5_moe_npu.so", "minicpm5_moe_npu"),
                             ("src/lib/xrt/qwen4_moe_npu.dll", "qwen4_moe_npu")):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual(families(out), engine_fams(engine))
                self.assertNotEqual(out["suites"], "all")

    def test_shared_libraries_run_every_suite(self):
        for path in ("src/lib/xrt/libaiebu.a", "src/lib/xrt/aiebu_static.lib", "src/lib/hrx/libmha.so",
                     "src/lib/xrt/q4_npu_eXpress.dll", "src/lib/hrx/libhrx_runtime.so", "src/lib/libcurl.dll",
                     "src/lib/xrt/sub/libqwen3_npu.so"):
            with self.subTest(path=path):
                d = changes.decide([path])
                self.assertEqual((d.families, d.suites_value()), (set(), "all"))
                self.assertTrue(any("not one engine's" in r for r in d.reasons), d.reasons)

    def test_xclbin_folder_maps_to_the_families_that_load_it(self):
        cat = json.dumps({"model_path": "m", "models": {
            "base": {"1b": {"name": "Base-NPU2", "details": {"family": "fam-a"}}},
            "draft": {"1b": {"name": "Draft-NPU2", "base_model": "base:1b", "xclbin_folder": "Base-NPU2",
                             "details": {"family": "fam-b"}}},
            # xclbin_folder counts on any entry, dependant or not, as in
            # AutoModel::_shared_initialize_model_state.
            "other": {"1b": {"name": "Other-NPU2", "xclbin_folder": "Base-NPU2",
                             "details": {"family": "fam-c"}}}}})
        d = changes.decide(["src/xclbins/Base-NPU2/attn.xclbin"], None, cat)
        self.assertEqual((d.families, d.kernel_models), (set(), {"base:1b": "fam-a", "draft:1b": "fam-b",
                                                                 "other:1b": "fam-c"}))
        self.assertEqual(d.kernel_families(), {"fam-a", "fam-b", "fam-c"})
        for folder in ("Draft-NPU2", "Other-NPU2"):
            with self.subTest(folder=folder):
                d = changes.decide([f"src/xclbins/{folder}/attn.xclbin"], None, cat)
                self.assertEqual((d.families, d.suites_value()), (set(), "all"))
                self.assertTrue(any("no catalog entry loads this folder" in r for r in d.reasons), d.reasons)
        # The real catalog: qwen3.8-dflash2 runs Qwen3.8-27B-NPU2's kernels.
        real = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        loads = {changes.family_of(e) for e in real.values()
                 if (e.get("xclbin_folder") or e.get("name")) == "Qwen3.8-27B-NPU2"}
        self.assertIn("qwen3.8-dflash2", loads)
        out = cli("--files", "src/xclbins/Qwen3.8-27B-NPU2/layer.xclbin")
        self.assertEqual(families(out), loads)
        self.assertEqual(out["suites"], "chat,prefix_cache,api")
        # A pull request names the models that load them instead (kernel_models).
        out = cli("--files", "src/xclbins/Qwen3.8-27B-NPU2/layer.xclbin", "--event", "pull_request")
        self.assertEqual((families(out), {changes.family_of(real[m]) for m in kernel_models(out)}), (set(), loads))

    def test_unknown_xclbin_paths_run_every_suite(self):
        for path in ("src/xclbins/No-Such-Model-NPU2/a.xclbin", "src/xclbins/README.txt"):
            with self.subTest(path=path):
                out = cli("--files", path)
                self.assertEqual((families(out), out["suites"]), (set(), "all"))

    def test_every_prebuilt_in_the_tree_is_mapped(self):
        """Every src/xclbins folder is some catalog entry's, and every library
        in src/lib/{xrt,hrx} maps to the families of the engines.json engine
        that builds it (devkit_check.py's rule 7 names its files), and to none
        when a shared unit builds it or none does (libaiebu.a)."""
        import devkit_check
        cat = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        folders = changes.xclbin_folders(cat)
        xclbins = changes.REPO_ROOT / "src/xclbins"
        if xclbins.is_dir():
            for d in sorted(p.name for p in xclbins.iterdir() if p.is_dir()):
                self.assertTrue(folders.get(d), f"src/xclbins/{d} is no catalog entry's folder")
        engines = changes.load_devkit_engines()
        builder: dict = {}
        for unit in sorted(engines.shared | set(engines.engines)):
            name = devkit_check.unit_library(changes.REPO_ROOT / devkit_check.DLL, unit, [])
            builder.update(dict.fromkeys(devkit_check.shipped_names(name) if name else (), unit))
        for runtime in ("xrt", "hrx"):
            lib = changes.REPO_ROOT / "src/lib" / runtime
            if not lib.is_dir():
                continue
            for f in sorted(p.name for p in lib.iterdir() if p.is_file()):
                with self.subTest(path=f"src/lib/{runtime}/{f}"):
                    why, fams = changes.engine_families(f"src/lib/{runtime}/{f}", {})
                    self.assertEqual(set(fams), engines.families(builder.get(f, "")), why)


# changes.py's engine table and frontend rows as they were written by hand
# before changes.family_tables derived them (ENGINES, FRONTEND_FAMILIES):
# DerivedTables checks the derivation alone still gives every row.
SNAPSHOT_ENGINES = {
    ("llama", "llama3"): ("llama3", "deepseek-r1"),
    ("qwen3",): ("qwen3", "qwen3-it", "qwen3-tk", "deepseek-r1-0528"),
    ("qwen3_rerank",): ("qwen3-reranker",),
    ("qwen2",): ("qwen2",),
    ("qwen2vl",): ("qwen2vl",),
    ("qwen3vl",): ("qwen3vl", "qwen3vl-flash"),
    ("qwen3vl_flash",): ("qwen3vl-flash",),
    ("qwen3_5vl",): ("qwen3.5", "qwen3.5-dflash2"),
    ("minicpm_v_4_7", "minicpm_v"): ("minicpm-v-4.7",),
    ("minicpm_v_4_7_moe", "minicpm_v_moe"): ("minicpm-v-4.7-moe",),
    ("minicpm_v_4_7_bf16", "minicpm_v_bf16"): ("minicpm-v-4.7-bf16",),
    ("minicpm_v_4_7_q80", "minicpm_v_q80"): ("minicpm-v-4.7-q80",),
    ("minicpm_ocr",): ("minicpm-ocr",),
    ("minicpm5_moe", "minicpm5"): ("minicpm5",),
    ("qwen4_moe", "qwen4"): ("qwen4", "qwen4-dflash2"),
    ("qwen3_6_moe",): ("qwen3.6-moe",),
    ("qwen3_8mtp", "qwen3_8_mtp"): ("qwen3.8-mtp", "qwen3.8-dflash2"),
    ("gemma", "gemma3"): ("gemma3",),
    ("gemma_text", "gemma3_text"): ("gemma3-text",),
    ("gemma4e",): ("gemma4e", "gemma4e-flash", "gemma4e-dflash", "gemma4e-dflash-flash"),
    ("gemma4e_flash",): ("gemma4e-flash",),
    ("gemma4e_dflash",): ("gemma4e-dflash",),
    ("gemma4e_dflash_flash",): ("gemma4e-dflash-flash",),
    ("gemma4_12b",): ("gemma4-12b",),
    ("gemma4_moe",): ("gemma4-moe",),
    ("hunyuan",): ("hunyuan",),
    ("hy_mem", "hy_memory"): ("hy-memory",),
    ("inkling2",): ("inkling-2", "inkling-2-dflash2"),
    ("gpt_oss",): ("gpt-oss",),
    ("lfm2",): ("lfm2", "lfm2.5-tk"),
    ("lfm3",): ("lfm3", "lfm3-dspark", "d1"),
    ("d1",): ("d1",),
    ("d1o",): ("d1",),
    ("nanbeige",): ("nanbeige",),
    ("phi4",): ("phi4",),
    ("gemma_embedding",): ("embed-gemma",),
    ("embedding_gemma2",): ("embed-gemma2",),
    ("bert_embedding",): ("bert-embed",),
    ("d3",): ("d3",),
    ("whisper",): ("whisper-v3", "whisper"),
    ("qwen3_asr", "qwen3_asr_stream"): ("r2t2",),
    ("cohere_asr",): ("cohere-transcribe2",),
    ("parakeet_tdt",): ("parakeet-tdt-v2", "parakeet-tdt-v3"),
    ("template_chat",): ("laguna", "nemotron-h", "step3.5"),
    ("qwen3_5_omni",): (),
}
SNAPSHOT_FRONTENDS = {
    "gemma4e": ("gemma4e", "gemma4e-flash", "gemma4e-dflash", "gemma4e-dflash-flash", "gemma4-moe"),
    "gemma4e_dflash": ("gemma4e-dflash", "gemma4e-dflash-flash"),
    "qwen3_reranker": ("qwen3-reranker",),
    "lfm3": ("lfm3", "lfm3-dspark"),
}
# Snapshot names the derived tables leave out, and why.
NOT_DERIVED = {
    "qwen3_8_mtp": "a spelling of the qwen3_8mtp engine no file has: its library, headers, tests and frontend "
                   "are all spelled qwen3_8mtp",
}

FRONTENDS_CPP = """#include "AutoModel/model_frontend.hpp"
#include "AutoModel/modeling_newm.hpp"
#include "AutoModel/modeling_omni.hpp"
// #include "AutoModel/modeling_gone.hpp"

template <class Frontend>
void Register(FrontendRegistry& registry, const char* family) {}

void register_builtin_frontends(FrontendRegistry& registry) {
    Register<NewM>(registry, "newm");
    Register<flm::NewM_Flash>(registry, "newm-flash");   // a comment
    Register<Sub>(registry, "sub");
    Register<Ghost>(registry, "ghost");
    // Register<NewM>(registry, "commented");
    /* Register<NewM>(registry, "blocked"); */
    // a comment the next line continues \\
    Register<NewM>(registry, "continued");
    Register<Omni>(registry, "omni");
}
"""
NEWM_HPP = """#pragma once
#include "AutoModel/modeling_sub.hpp"
struct newm_config_t {
    int layers;
};
class NewM : public AutoModel {
    struct image_layout {
        int rows;
    };
};
class NewM_Flash final : public NewM {
};
// class Ghost : public NewM {
"""
SUB_HPP = """#pragma once
template <class T, int N> class Mixin {};
class Sub : public flm::NewM, private Mixin<Base<int>, 2> {
};
"""


class DerivedTables(unittest.TestCase):
    """changes.family_tables: the engine and frontend tables, from
    engines.json, the frontend registry (builtin_frontends.cpp and the
    modeling_<name>.hpp headers) and the catalog, so a new engine or
    frontend needs no row in changes.py, and a new family of one no test
    edit."""

    @classmethod
    def setUpClass(cls):
        cls.engines = changes.load_devkit_engines()
        cls.catalog = changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        cls.known = {changes.family_of(e) for e in cls.catalog.values()} - {""}
        cls.tables = changes.family_tables(cls.engines, cls.catalog)
        old = {name: fams for names, fams in SNAPSHOT_ENGINES.items() for name in names}
        # The snapshot as the tables engine_families reads: a frontend in
        # SNAPSHOT_FRONTENDS, else in SNAPSHOT_ENGINES, as it looked them up.
        cls.before = changes.FamilyTables(old, {**old, **SNAPSHOT_FRONTENDS})
        # The families the snapshot knew, every catalog family of the time.
        cls.then = {f for fams in [*old.values(), *SNAPSHOT_FRONTENDS.values()] for f in fams}

    def assert_kept(self, was, now, what: str) -> None:
        """now gives every family was does that the catalog still lists, and
        more only for families added since (a new model of that engine or
        frontend): none the snapshot placed elsewhere."""
        self.assertIsNotNone(now, what)
        was = set(was) & self.known
        self.assertLessEqual(was, set(now), what)
        self.assertEqual((set(now) - was) & self.then, set(), f"{what}: a family the snapshot placed elsewhere")

    def test_the_derived_tables_give_every_written_row(self):
        """An engine's own spelling comes from engines.json (or ENGINE_NAMES),
        a frontend's spelling of its engine's name (modeling_<name>) from the
        frontend registry; a frontend source maps to its SNAPSHOT_FRONTENDS
        row, else to its name's SNAPSHOT_ENGINES row."""
        old = {name: fams for names, fams in SNAPSHOT_ENGINES.items() for name in names}
        for name, fams in sorted(old.items()):
            if name in NOT_DERIVED:
                continue
            with self.subTest(name=name):
                engine = self.tables.engine(name)
                self.assert_kept(fams, engine if engine is not None else self.tables.frontend(name), name)
                self.assert_kept(SNAPSHOT_FRONTENDS.get(name, fams), self.tables.frontend(name),
                                 f"modeling_{name}")
        for name, fams in sorted(SNAPSHOT_FRONTENDS.items()):
            with self.subTest(frontend=name):
                self.assert_kept(fams, self.tables.frontend(name), f"modeling_{name}")
        for name in NOT_DERIVED:
            with self.subTest(left_out=name):
                self.assertIsNone(self.tables.engine(name))
                self.assertEqual(tracked(f"src/*{name}*"), [])

    def test_every_path_maps_to_the_families_it_did(self):
        """Every tracked file under src/ maps (engine_families) to what the
        written tables gave it, bar families added since (assert_kept)."""
        folders = changes.xclbin_folders(self.catalog)
        for path in tracked("src"):
            was = changes.engine_families(path, folders, self.before)
            now = changes.engine_families(path, folders, self.tables)
            if (was and (was[0], set(was[1]))) != (now and (now[0], set(now[1]))):
                with self.subTest(path=path):
                    self.assert_kept(was[1] if was else (), now[1] if now else (), path)

    def test_every_registered_frontend_class_is_declared(self):
        """A class builtin_frontends.cpp registers that no frontend header it
        includes declares (as "class X ... {") reaches no frontend source:
        a change to its code would test none of its families."""
        registered, declared, _ = changes.checkout_frontends()
        self.assertTrue(registered)
        classes = {cls for names in declared.values() for cls in names}
        self.assertEqual(set(registered) - classes, set())

    def test_every_engine_registration_is_one_of_its_families(self):
        """builtin_backends.cpp's RegisterFlm<engine>(registry, "family"):
        the engine is an engines.json engine serving the family, so a change
        to it tests the family."""
        text = changes.cpp_code((changes.REPO_ROOT / "src/common/AutoModel/builtin_backends.cpp")
                                .read_text(encoding="utf-8"))
        registrations = re.findall(r'\bRegisterFlm\s*<\s*(\w+)\s*>\s*\(\s*\w+\s*,\s*"([^"]+)"\s*\)', text)
        self.assertTrue(registrations)
        for engine, family in registrations:
            with self.subTest(engine=engine, family=family):
                self.assertIn(family, self.engines.families(engine))

    def test_each_engine_library_maps_to_its_engine(self):
        """The files each engines.json engine's library ships as (lib<name>.so,
        <name>.dll, <name>.lib) map to its families: a library named unlike
        its directory would map to none."""
        import devkit_check
        for engine in sorted(self.engines.engines):
            name = devkit_check.unit_library(changes.REPO_ROOT / devkit_check.DLL, engine, [])
            for f in devkit_check.shipped_names(name) if name else ():
                with self.subTest(engine=engine, file=f):
                    why, fams = changes.engine_families(f"src/lib/xrt/{f}", {}, self.tables)
                    self.assertEqual(set(fams), self.engines.families(engine), why)

    def tree(self, files: dict) -> Path:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        return root

    def new_model(self) -> tuple:
        """A checkout with one new engine (newm_npu) and its frontends:
        (its root, engines.json, the catalog)."""
        engines = changes.DevkitEngines.parse(json.dumps({"shared": [], "engines": {
            "newm_npu": {"families": ["newm", "newm-flash"], "models": [], "uses": []}}}))
        cat = catalog(newm__a=("NewM", "newm"), flash__a=("NewM-Flash", "newm-flash"), sub__a=("Sub", "sub"),
                      ghost__a=("Ghost", "ghost"), commented__a=("C", "commented"), blocked__a=("B", "blocked"),
                      continued__a=("D", "continued"))
        root = self.tree({changes.BUILTIN_FRONTENDS: FRONTENDS_CPP, changes.FRONTEND_HEADER.format("newm"): NEWM_HPP,
                          changes.FRONTEND_HEADER.format("sub"): SUB_HPP,
                          changes.FRONTEND_HEADER.format("omni"): "class Omni : public AutoModel {};\n"})
        return root, engines, cat

    def test_a_new_model_needs_no_table_row(self):
        root, engines, cat = self.new_model()
        tables = changes.family_tables(engines, changes.load_catalog(cat), None, root)
        for path, want in (("src/lib/xrt/libnewm_npu.so", ("engine library newm", ("newm", "newm-flash"))),
                           ("src/lib/hrx/newm_npu.dll", ("engine library newm", ("newm", "newm-flash"))),
                           ("src/include/models/newm/flm/aie2p/newm_npu.hpp",
                            ("engine headers newm", ("newm", "newm-flash"))),
                           ("src/test/newm_npu/t.cpp", ("newm_npu tests", ("newm", "newm-flash"))),
                           # Its classes' families and those of Sub, which derives from NewM in another header.
                           ("src/common/AutoModel/modeling_newm_image.cpp",
                            ("frontend modeling_newm", ("newm", "newm-flash", "sub"))),
                           ("src/include/AutoModel/modeling_sub.hpp", ("frontend modeling_sub", ("sub",))),
                           # Registered for no catalog family: none, so every suite runs.
                           ("src/common/AutoModel/modeling_omni.cpp", ("frontend modeling_omni", ())),
                           ("src/common/AutoModel/modeling_other.cpp", None),
                           ("src/include/models/other/flm/x.hpp", None)):
            with self.subTest(path=path):
                self.assertEqual(changes.engine_families(path, {}, tables), want)
        # Through decide, with the head's files read from the checkout of repo:
        # confined to the new families, one model each, the engine's as the frontend's.
        d = changes.decide(["src/common/AutoModel/modeling_newm.cpp", "src/lib/xrt/libnewm_npu.so"], None, cat,
                           engines, frozenset({"libnewm_npu.so"}), root)
        d.pull_request = True
        self.assertEqual((d.families, d.code_families, d.one_model_families(), d.families_only()),
                         (set(), {"newm", "newm-flash"}, {"newm", "newm-flash", "sub"}, True))

    def test_the_head_files_come_from_git(self):
        """With git, the registry and headers are the head's; a file the head
        lacks is read in the checkout."""
        root, engines, cat = self.new_model()
        frontends = FRONTENDS_CPP.replace('Register<Sub>(registry, "sub");', 'Register<NewM>(registry, "sub");')
        git = FakeGit(head={changes.BUILTIN_FRONTENDS: frontends})
        tables = changes.family_tables(engines, changes.load_catalog(cat), git, root)
        self.assertEqual(tables.frontend("newm"), ("newm", "newm-flash", "sub"))
        self.assertEqual(tables.frontend("sub"), ())

    def test_the_change_to_the_tables_is_listed(self):
        """What a pull request changes in the derived tables, a line per
        engine or frontend (the review a written table row got), warn set
        where it takes a family away, an entry goes or a side's registry
        cannot be read."""
        root, _, cat = self.new_model()
        headers = {changes.FRONTEND_HEADER.format(n): (root / changes.FRONTEND_HEADER.format(n)).read_text()
                   for n in ("newm", "sub", "omni")}
        base_engines = {"shared": [], "engines": {"newm_npu": {"families": ["newm"], "models": [], "uses": []},
                                                  "old_npu": {"families": ["ghost"], "models": [], "uses": []}}}
        # The head's engines.json gives newm_npu newm-flash and adds sub_npu; its registry
        # registers Sub for "continued" too and NewM_Flash for nothing.
        engines = changes.DevkitEngines.parse(json.dumps({"shared": [], "engines": {
            "newm_npu": {"families": ["newm", "newm-flash"], "models": [], "uses": []},
            "sub_npu": {"families": ["sub"], "models": [], "uses": []}}}))
        head = FRONTENDS_CPP.replace('Register<Sub>(registry, "sub");',
                                     'Register<Sub>(registry, "sub");\n    Register<Sub>(registry, "continued");')
        head = head.replace('Register<flm::NewM_Flash>(registry, "newm-flash");', "")
        git = FakeGit(base={changes.BUILTIN_FRONTENDS: FRONTENDS_CPP, changes.DEVKIT_ENGINES: json.dumps(base_engines),
                            changes.MODEL_LIST: cat, **headers},
                      head={changes.BUILTIN_FRONTENDS: head})
        self.assertEqual(changes.family_table_changes(git, engines, changes.load_catalog(cat), root),
                         [("engine newm: +newm-flash", False), ("engine old: gone", True),
                          ("engine sub: new: sub", False), ("frontend modeling_newm: +continued, -newm-flash", True),
                          ("frontend modeling_sub: +continued", False)])
        # A side whose registry cannot be read says so, not every frontend.
        git = FakeGit(base={changes.DEVKIT_ENGINES: json.dumps(base_engines), changes.MODEL_LIST: cat},
                      head={changes.BUILTIN_FRONTENDS: head})
        self.assertIn(("frontends: the frontend registry cannot be read at base (a header missing, a Register<> "
                       "call that does not parse, or no catalog)", True),
                      changes.family_table_changes(git, engines, changes.load_catalog(cat), root))

    def test_decide_leaves_the_change_to_the_tables_to_main(self):
        """decide, which ci_select.py's compare and the HRX pin's second
        decision run too, derives no base tables: main reports the change
        (RealGit.test_the_change_to_the_tables_is_reported), and no output
        carries it."""
        root, engines, cat = self.new_model()
        git = FakeGit(base={changes.MODEL_LIST: cat}, head={changes.MODEL_LIST: cat})
        files = [changes.BUILTIN_FRONTENDS, changes.DEVKIT_ENGINES, "hrx-integration/hrx-release.env"]
        with mock.patch.object(changes, "family_table_changes") as diff:
            d = changes.decide(files, git, cat, engines, frozenset(), root)
        diff.assert_not_called()
        self.assertEqual(d.table_changes, [])
        self.assertNotIn("table_changes", d.outputs())

    def test_report_table_changes(self):
        """A notice per line, a warning where warn is set, its text escaped as
        a workflow command's data; the step summary only when given one and
        something changed, and one that cannot be written is a warning, not
        a failure."""
        title = changes.TABLE_CHANGES_TITLE
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                changes.report_table_changes([], str(summary))
                changes.report_table_changes([("engine a: new: fa", False), ("engine b: -f%b\n::error::x", True)])
            # A % or a line break in a line cannot end its annotation or start another.
            self.assertEqual(out.getvalue().splitlines(), [f"::notice title={title}::engine a: new: fa",
                                                           f"::warning title={title}::engine b: -f%25b%0A::error::x"])
            self.assertFalse(summary.exists())
            with contextlib.redirect_stdout(io.StringIO()):
                changes.report_table_changes([("engine a: new: fa", False), ("engine b: -fb", True)], str(summary))
            text = summary.read_text(encoding="utf-8")
            self.assertTrue(text.startswith(f"### {title}\n\n"), text)
            self.assertTrue(text.endswith("\n\n- `engine a: new: fa`\n- `engine b: -fb`\n\n"), text)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                changes.report_table_changes([("engine a: new: fa", False)], tmp)
            self.assertIn("::warning::the step summary could not be written", out.getvalue())

    def test_what_cannot_be_read_belongs_to_no_family(self):
        root, engines, cat = self.new_model()
        (root / changes.FRONTEND_HEADER.format("sub")).unlink()
        for catalog_dict, repo in ((changes.load_catalog(cat), root), ({}, root),
                                   (changes.load_catalog(cat), self.tree({}))):
            with self.subTest(catalog=bool(catalog_dict), repo=repo):
                tables = changes.family_tables(engines, catalog_dict, None, repo)
                self.assertIsNone(tables.frontends)
                self.assertIsNone(changes.engine_families("src/common/AutoModel/modeling_newm.cpp", {}, tables))
                self.assertEqual(tables.engine("newm"), ("newm", "newm-flash"))
        # No engines.json: no engine but the names engines.json cannot give (ENGINE_NAMES).
        tables = changes.family_tables(None, changes.load_catalog(cat), None, root)
        self.assertEqual(set(tables.engines), set(changes.ENGINE_NAMES))

    def test_a_registration_the_pattern_cannot_read_reads_no_registry(self):
        """A Register<...>(...) call FRONTEND_REGISTRATION does not read would
        leave its family out of its frontend's with no sign: read_frontends
        reads no registry then, so every frontend source belongs to no family
        (every suite runs), and family_table_changes warns of it."""
        root, engines, cat = self.new_model()
        cat_dict = changes.load_catalog(cat)
        headers = {changes.FRONTEND_HEADER.format(n): (root / changes.FRONTEND_HEADER.format(n)).read_text()
                   for n in ("newm", "sub", "omni")}
        base = {changes.BUILTIN_FRONTENDS: FRONTENDS_CPP, changes.MODEL_LIST: cat, **headers,
                changes.DEVKIT_ENGINES: json.dumps({"shared": [], "engines": engines.engines})}
        for call in ('Register<NewM>(registry, "newm-x", /*drafter=*/true);',
                     'Register<Wrap<NewM>>(registry, "newm-x");',
                     "Register<NewM>(registry, kNewmX);"):
            with self.subTest(call=call):
                head = FRONTENDS_CPP.replace("    Register<Omni>", f"    {call}\n    Register<Omni>")
                git = FakeGit(base=base, head={changes.BUILTIN_FRONTENDS: head})
                self.assertIsNone(changes.read_frontends(lambda path: git.show("head", path) or headers.get(path)))
                tables = changes.family_tables(engines, cat_dict, git, root)
                self.assertIsNone(tables.frontends)
                self.assertIsNone(changes.engine_families("src/common/AutoModel/modeling_newm.cpp", {}, tables))
                self.assertEqual(changes.family_table_changes(git, engines, cat_dict, root),
                                 [("frontends: the frontend registry cannot be read at head (a header missing, a "
                                   "Register<> call that does not parse, or no catalog)", True)])
                # Through decide, written rows and all (modeling_gemma4e has one): beyond its families.
                for path in ("src/common/AutoModel/modeling_newm.cpp", "src/common/AutoModel/modeling_gemma4e.cpp"):
                    d = changes.decide([path], git, cat, engines, frozenset(), root)
                    self.assertEqual((d.families | d.frontend_families, d.suites_value(), bool(d.unconfined)),
                                     (set(), "all", True), path)

    def test_every_frontend_registration_is_read(self):
        """Every Register<...>(...) call in builtin_frontends.cpp is one
        FRONTEND_REGISTRATION reads, so the registry reads: a call it does
        not read fails here, on the pull request that adds it, as well as
        reading no registry (above)."""
        code = changes.cpp_code((changes.REPO_ROOT / changes.BUILTIN_FRONTENDS).read_text(encoding="utf-8"))
        calls = re.findall(r"\bRegister\s*<[^;]*", code)
        self.assertTrue(calls)
        self.assertEqual([c for c in calls if not changes.FRONTEND_REGISTRATION.match(c)], [])
        self.assertEqual(len(changes.FRONTEND_REGISTRATION.findall(code)), len(calls))
        self.assertIsNotNone(changes.checkout_frontends())

    def test_written_rows_widen_a_lookup_never_narrow_it(self):
        """ENGINES and FRONTEND_FAMILIES, kept while pull requests adding rows
        to them are open, are unioned with what family_tables derives
        (with_written_rows)."""
        root, engines, cat = self.new_model()
        derived = changes.family_tables(engines, changes.load_catalog(cat), None, root)
        with mock.patch.dict(changes.ENGINES, {("newm",): (), ("newm_extra",): ("extra",)}), \
                mock.patch.dict(changes.FRONTEND_FAMILIES, {"sub": ("extra",)}):
            tables = changes.with_written_rows(derived)
        self.assertEqual(tables.engine("newm"), ("newm", "newm-flash"))
        self.assertEqual(tables.engine("newm_extra"), ("extra",))
        self.assertEqual(tables.frontend("sub"), ("extra", "sub"))
        # A registry that cannot be read stays unread: a row would narrow a frontend source from no
        # family, every suite, to its own.
        unread = changes.with_written_rows(changes.FamilyTables(derived.engines, None))
        self.assertEqual((unread.frontends, unread.engine("newm")), (None, ("newm", "newm-flash")))
        self.assertIsNone(changes.engine_families("src/common/AutoModel/modeling_gemma4e.cpp", {}, unread))
        # The real tables: every tracked path maps as the derivation alone maps it.
        merged = changes.with_written_rows(self.tables)
        folders = changes.xclbin_folders(self.catalog)
        for path in tracked("src"):
            with self.subTest(path=path):
                self.assertEqual(changes.engine_families(path, folders, merged),
                                 changes.engine_families(path, folders, self.tables))

    def test_every_engine_family_without_engines_json(self):
        """Every family of an NPU entry of the catalog: each is some engine's."""
        cat = json.dumps({"models": {"a": {"1b": {"name": "A", "details": {"family": "fa"}}},
                                     "b-oga-hipep": {"1b": {"name": "B", "details": {"family": "fb"}}},
                                     "c": {"1b": {"name": "C", "backend": "oga-hipep", "details": {"family": "fc"}}}}})
        self.assertEqual(changes.every_engine_family(None, cat), {"fa"})
        self.assertEqual(changes.every_engine_family(self.engines, cat), self.engines.all_families())
        npu = {changes.family_of(e) for mid, e in self.catalog.items() if not changes.runs_on_gpu(mid, e)}
        self.assertEqual(changes.every_engine_family(None), npu - {""})
        self.assertLessEqual(self.engines.all_families(), npu)
        # The changed files unknown, engines.json unreadable: the head catalog's.
        with mock.patch.object(changes, "load_devkit_engines", return_value=None):
            self.assertEqual(changes.decide(None, None, cat, None, frozenset()).devkit_families, {"fa"})


@unittest.skipUnless(shutil.which("git"), "git not installed")
class RealGit(unittest.TestCase):
    """base...head through a throwaway repository."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.git("init", "-q")
        self.write(changes.MODEL_LIST, catalog(qwen3__0_6b=("Qwen3-0.6B-NPU2", "qwen3"),
                                               gemma3__1b=("Gemma3-1B-NPU2", "gemma3-text")))
        self.write("src/server/server.cpp", "int main() {}\n")
        self.base = self.commit()

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t",
                               *args], capture_output=True, text=True, check=True).stdout.strip()

    def write(self, rel, text):
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "c")
        return self.git("rev-parse", "HEAD")

    def run_cli(self):
        return cli("--repo", str(self.repo), "--base", self.base, "--head", self.commit())

    def test_model_list_and_server_lines(self):
        cat = json.loads((self.repo / changes.MODEL_LIST).read_text(encoding="utf-8"))
        cat["models"]["gemma3"]["1b"]["flm_min_version"] = "0.9.40"
        self.write(changes.MODEL_LIST, json.dumps(cat))
        self.write("src/server/server.cpp", "int main() { /* new tag */ }\n")
        out = self.run_cli()
        self.assertEqual((out["run_tests"], out["families"], out["asr_full"]), ("true", "gemma3-text", "false"))

    def test_kernel_files_by_their_content(self):
        """A changed kernel file kernel_assignment.json gives no artifact is
        its content at the head (Git.head_blobs: git ls-tree): the same bytes
        in two families' folders run on the smaller model alone, other bytes
        on a model each, and so does a file the head deletes."""
        self.write(changes.KERNEL_ASSIGNMENT, json.dumps({"models": {}}))
        self.write(changes.MODEL_LIST, json.dumps({"model_path": "m", "models": {
            "qwen3": {"0.6b": {"name": "Qwen3-0.6B-NPU2", "size": 6e8, "details": {"family": "qwen3"}}},
            "gemma3": {"1b": {"name": "Gemma3-1B-NPU2", "size": 1e9, "details": {"family": "gemma3-text"}}}}}))
        for folder in ("Qwen3-0.6B-NPU2", "Gemma3-1B-NPU2"):
            self.write(f"src/xclbins/{folder}/x.xclbin", "old")
        self.base = self.commit()
        for texts, models in ((("same", "same"), "qwen3:0.6b"), (("one", "other"), "gemma3:1b,qwen3:0.6b"),
                              (("new", None), "gemma3:1b,qwen3:0.6b")):
            with self.subTest(texts=texts):
                for folder, text in zip(("Qwen3-0.6B-NPU2", "Gemma3-1B-NPU2"), texts):
                    path = self.repo / f"src/xclbins/{folder}/x.xclbin"
                    if text is None:
                        path.unlink()
                    else:
                        self.write(f"src/xclbins/{folder}/x.xclbin", text)
                out = cli("--repo", str(self.repo), "--base", self.base, "--head", self.commit(),
                          "--event", "pull_request")
                self.assertEqual((out["families"], out["kernel_models"]), ("", models))
                # Mapped output by output, not the fallback's one model per family.
                self.assertIn("(the smallest that loads each one no model it tests anyway loads)", out["summary"])

    def test_docs_only_and_audio_line(self):
        self.write("docs/index.md", "hi\n")
        self.assertEqual(self.run_cli()["run_tests"], "false")
        self.write("src/server/server.cpp", "int main() { transcribe(); }\n")
        self.assertEqual(self.run_cli()["asr_full"], "true")

    def run_main(self, head: str, summary: Path, *args: str) -> list[str]:
        """changes.py's stdout lines for base...head, with $GITHUB_OUTPUT and
        $GITHUB_STEP_SUMMARY (summary) set."""
        env = {**os.environ, "GITHUB_OUTPUT": str(summary.with_name("output")), "GITHUB_STEP_SUMMARY": str(summary)}
        return subprocess.run([sys.executable, str(SCRIPT), "--repo", str(self.repo), "--base", self.base,
                               "--head", head, *args], capture_output=True, text=True, env=env,
                              check=True).stdout.splitlines()

    def test_the_change_to_the_tables_is_reported(self):
        """How a change moves the derived engine and frontend tables: an
        annotation per engine or frontend, a warning where a family is taken
        away, and with --github-output a list in the step summary; nothing
        for a change to none of the files they are derived from."""
        engines = {"shared": [], "engines": {"newm_npu": {"families": ["newm"], "models": [], "uses": []}}}
        self.write(changes.DEVKIT_ENGINES, json.dumps(engines))
        self.write(changes.MODEL_LIST, catalog(newm__a=("NewM", "newm"), flash__a=("NewM-Flash", "newm-flash"),
                                               sub__a=("Sub", "sub")))
        for name, text in (("newm", NEWM_HPP), ("sub", SUB_HPP), ("omni", "class Omni : public AutoModel {};\n")):
            self.write(changes.FRONTEND_HEADER.format(name), text)
        self.write(changes.BUILTIN_FRONTENDS, FRONTENDS_CPP)
        self.base = self.commit()
        # The head's engines.json gives newm_npu newm-flash; its registry registers NewM_Flash for nothing.
        engines["engines"]["newm_npu"]["families"].append("newm-flash")
        self.write(changes.DEVKIT_ENGINES, json.dumps(engines))
        self.write(changes.BUILTIN_FRONTENDS, FRONTENDS_CPP.replace('Register<flm::NewM_Flash>(registry, "newm-flash");',
                                                                    ""))
        head = self.commit()
        out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, out, True)
        summary, title = out / "summary.md", changes.TABLE_CHANGES_TITLE
        for args in ((), ("--github-output",)):
            with self.subTest(args=args):
                lines = self.run_main(head, summary, *args)
                self.assertEqual([l for l in lines if l.startswith("::")],
                                 [f"::notice title={title}::engine newm: +newm-flash",
                                  f"::warning title={title}::frontend modeling_newm: -newm-flash"])
                self.assertEqual(summary.exists(), bool(args))
        text = summary.read_text(encoding="utf-8")
        self.assertTrue(text.startswith(f"### {title}\n"), text)
        self.assertIn("\n- `engine newm: +newm-flash`\n- `frontend modeling_newm: -newm-flash`\n", text)
        # A change to none of them: no annotation, no summary.
        summary.unlink()
        self.base = head
        self.write("src/server/server.cpp", "int main() { return 0; }\n")
        lines = self.run_main(self.commit(), summary, "--github-output")
        self.assertEqual(([l for l in lines if l.startswith("::")], summary.exists()), ([], False))


class StageSelection(unittest.TestCase):
    """What a pull request builds, stages and tests, by kind of change (the
    rest of the selection, for staged runs, is devkit_stage.py's: see
    test_devkit_stage.py)."""

    def outputs(self, *paths: str) -> dict:
        return cli("--files", *paths)

    def test_product_only(self):
        out = self.outputs("src/server/server.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit"], out["devkit_stage"]),
                         ("true", "all", "false", "false"))

    def test_devkit_only(self):
        out = self.outputs("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit_stage"], out["devkit_bench"]),
                         ("false", "none", "true", "true"))
        self.assertEqual(devkit_families(out), engine_fams("qwen3_npu", users=True))

    def test_mixed(self):
        # Product suites and staged files: one test job per runtime runs the
        # union (devkit_stage.py), not a product and an overlay pass.
        out = self.outputs("flm-dev-kit/FLM_DLL/detail/d3_npu/d3_npu.cpp", "src/common/whisper/whisper.cpp")
        self.assertEqual((out["run_tests"], out["suites"], devkit_families(out), out["devkit_stage"]),
                         ("true", "asr", engine_fams("d3_npu", users=True), "true"))

    def test_new_model(self):
        """A new engine (engines.json entry), its kernels (kernel_assignment
        entry), the catalog entry and the link line, and no CI change: the
        new engine's families stage, the kernels are the plan's, and the new
        model is required."""
        head_engines = json.loads((changes.REPO_ROOT / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        base_engines = json.loads(json.dumps(head_engines))
        head_engines["engines"]["newm_npu"] = {"families": ["newm"], "models": ["newm:1b"], "uses": []}
        base_cat = json.loads((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))
        head_cat = json.loads(json.dumps(base_cat))
        head_cat["models"]["newm"] = {"1b": {"name": "NewM-1B-NPU2", "url": "u/NewM", "details": {"family": "newm"}}}
        git = FakeGit(base={changes.DEVKIT_ENGINES: json.dumps(base_engines),
                            changes.MODEL_LIST: json.dumps(base_cat)},
                      head={changes.MODEL_LIST: json.dumps(head_cat)})
        files = ["flm-dev-kit/FLM_DLL/detail/newm_npu/newm_npu.cpp", changes.DEVKIT_ENGINES,
                 "flm-dev-kit/FLM_Xclbin/kernel_assignment.json", "flm-dev-kit/FLM_Xclbin/kernel_assignment.md",
                 changes.MODEL_LIST, "src/CMakeLists.txt"]
        d = changes.decide(files, git, json.dumps(head_cat), changes.DevkitEngines.parse(json.dumps(head_engines)))
        out = d.outputs()
        self.assertEqual((out["devkit_families"], out["devkit_stage"], out["new_models"], out["devkit_catalog"]),
                         ("newm", "true", "newm:1b", "true"))
        self.assertIn("xclbin", out["devkit_areas"].split(","))
        self.assertIn("dll", out["devkit_areas"].split(","))
        # The link line does not stage every engine.
        self.assertNotIn("qwen3", out["devkit_families"])

    def test_verified_swap(self):
        out = cli("--files", "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "src/lib/xrt/libqwen3_npu.so",
                  "--swap-verified", "true")
        self.assertEqual((out["run_tests"], out["suites"], out["devkit_areas"], out["devkit_stage"],
                          out["devkit_bench"], out["devkit_catalog"]), ("false", "none", "", "false", "false", "true"))


class AfterSwap(unittest.TestCase):
    """A push after a swap commit stages nothing again unless dev-kit source
    changed since the swap (changes.after_swap)."""

    SRC = "flm-dev-kit/FLM_DLL/detail/gemma_npu/x.cpp"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(self._cleanup)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        self.git("config", "core.autocrlf", "false")
        self.commit({"README.txt": "base\n"}, "base")
        self.base = self.git("rev-parse", "HEAD")
        self.commit({self.SRC: "int x;\n"}, "engine change")

    def _cleanup(self):
        import stat

        def fix(func, p, _exc):
            os.chmod(p, stat.S_IWRITE)
            func(p)
        if sys.version_info >= (3, 12):
            shutil.rmtree(self.tmp, onexc=fix)
        else:
            shutil.rmtree(self.tmp, onerror=fix)

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.tmp), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    def commit(self, files: dict, message: str) -> str:
        for rel, text in files.items():
            (self.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / rel).write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def decide(self) -> changes.Decision:
        git = changes.Git(self.tmp, self.base, "HEAD")
        engines = changes.load_devkit_engines()
        d = changes.decide(git.files(), git, None, engines)
        if d.devkit_stage():
            changes.after_swap(d, git, None, engines)
        return d

    def swap(self) -> str:
        return self.commit({"src/lib/xrt/gemma_npu.dll": "dll\n", "src/lib/xrt/libgemma_npu.so": "so\n"},
                           "dev kit: swap\n\nDevkit-Swap-Run: 1\nDevkit-Swap-Tested: abc\n")

    def test_a_later_hrx_pin_change_builds_hrx_only(self):
        self.swap()
        self.commit({"hrx-integration/hrx-release.env": "TAG=new\n"}, "bump the HRX pin")
        d = self.decide()
        self.assertTrue(d.devkit_stage())
        self.assertEqual(d.devkit_runtimes, ("hrx",))
        # Engine source after the swap: both runtimes again.
        self.commit({self.SRC: "int y;\n"}, "engine change")
        self.assertEqual(self.decide().devkit_runtimes, ("xrt", "hrx"))

    def test_before_the_swap_it_stages(self):
        d = self.decide()
        self.assertTrue(d.devkit_stage())
        self.assertEqual(d.devkit_families, engine_fams("gemma_npu", users=True))

    def test_a_later_product_or_docs_push_stages_nothing(self):
        swap = self.swap()
        self.commit({"docs/a.md": "x\n", "src/server/server.cpp": "y\n"}, "review fix")
        d = self.decide()
        self.assertFalse(d.devkit_stage())
        self.assertFalse(d.bench())
        self.assertEqual((d.devkit_families, d.devkit_areas), (set(), set()))
        self.assertTrue(any(f"swap commit {swap[:10]}" in r for r in d.reasons), d.reasons)
        # The product tests still run, on the committed binaries.
        self.assertTrue(d.run_tests)
        self.assertEqual(changes.Git(self.tmp, self.base, "HEAD").last_swap(), swap)

    def test_dev_kit_source_after_the_swap_stages_again(self):
        self.swap()
        self.commit({self.SRC: "int y;\n"}, "engine fix")
        d = self.decide()
        self.assertTrue(d.devkit_stage())
        self.assertEqual(d.devkit_families, engine_fams("gemma_npu", users=True))

    def test_a_later_devkit_ci_change_is_a_smoke_build(self):
        # Before the swap the engine beside the engine build CI builds every
        # engine; after it, only the CI changed since: the smoke build for the
        # dev-kit CI, every engine again for the engine build CI.
        self.commit({".github/workflows/devkit-engines.yml": "x\n"}, "the engine build")
        self.assertEqual(self.decide().outputs()["devkit_engines"], "all")
        self.swap()
        self.commit({".github/workflows/devkit-xclbins.yml": "y\n"}, "review fix")
        d = self.decide()
        self.assertFalse(d.devkit_stage())
        self.assertEqual((d.devkit_areas, d.outputs()["devkit_engines"]), (changes.ALL_DEVKIT_AREAS, "smoke"))
        self.commit({".github/workflows/devkit-engines.yml": "y\n"}, "another review fix")
        d = self.decide()
        self.assertFalse(d.devkit_stage())
        self.assertEqual((d.devkit_areas, d.outputs()["devkit_engines"]), (changes.ALL_DEVKIT_AREAS, "all"))

    def test_no_swap_commit(self):
        self.commit({"docs/a.md": "x\n"}, "docs")
        self.assertIsNone(changes.Git(self.tmp, self.base, "HEAD").last_swap())
        self.assertTrue(self.decide().devkit_stage())


class HrxPin(unittest.TestCase):
    """hrx-integration/ (HRX_PIN): only the HRX builds read it, so when
    nothing else selects the dll area the HRX dev-kit engines alone are
    built and staged (devkit_runtimes "hrx"). The product suites are not
    narrowed."""

    def out(self, *files: str) -> dict:
        return changes.decide(list(files)).outputs()

    def test_pin_alone(self):
        for path in ("hrx-integration/hrx-release.env", "hrx-integration/fetch-hrx-release.sh",
                     "hrx-integration/fetch-hrx-release.ps1"):
            with self.subTest(path=path):
                o = self.out(path)
                self.assertEqual((o["devkit_runtimes"], o["devkit_areas"], o["devkit_stage"]), ("hrx", "dll", "true"))
                # Every engine family and every product suite, as before; no
                # HIPEP: the HRX pin is not in the Windows XRT package.
                self.assertEqual(devkit_families(o), changes.load_devkit_engines().all_families())
                self.assertEqual((o["run_tests"], o["suites"], o["hipep"]), ("true", "all", "false"))

    def test_anything_else_selecting_dll_builds_both(self):
        for other in ("flm-dev-kit/FLM_DLL/detail/qwen2_npu/qwen2_npu.cpp", "flm-dev-kit/FLM_DLL/hrx.mk",
                      "src/lib/xrt/libaiebu.a", ".github/script/ci/devkit_stage.py",
                      ".github/windows-deps/xrt_coreutil.def"):
            with self.subTest(other=other):
                self.assertEqual(self.out("hrx-integration/hrx-release.env", other)["devkit_runtimes"], "xrt,hrx")

    def test_swapped_xrt_libraries_build_both(self):
        # A library an earlier swap brought in: rebuilt from the current
        # source, so a stale one asks for a swap again.
        for lib in ("src/lib/xrt/libqwen2_npu.so", "src/lib/xrt/qwen2_npu.dll"):
            with self.subTest(lib=lib):
                self.assertEqual(self.out("hrx-integration/hrx-release.env", lib)["devkit_runtimes"], "xrt,hrx")

    def test_other_changes_that_do_not_select_dll(self):
        for other in ("src/server/server.cpp", "flm-dev-kit/FLM_Xclbin/Dequant_Q4_1_w128x512/kernel/x.cc",
                      "docs/x.md", "hrx-integration/README.md",
                      # dll-area files that build no engine
                      "flm-dev-kit/FLM_DLL/build_qwen3.sh", "flm-dev-kit/FLM_DLL/model_list.json"):
            with self.subTest(other=other):
                self.assertEqual(self.out("hrx-integration/hrx-release.env", other)["devkit_runtimes"], "hrx")

    def test_no_pin_no_narrowing(self):
        self.assertEqual(self.out("flm-dev-kit/FLM_DLL/detail/qwen2_npu/qwen2_npu.cpp")["devkit_runtimes"], "xrt,hrx")
        self.assertEqual(self.out("hrx-integration/.gitignore")["devkit_runtimes"], "xrt,hrx")
        self.assertEqual(changes.decide(None).outputs()["devkit_runtimes"], "xrt,hrx")

    def test_no_xrt_build_reads_the_pin(self):
        # What the narrowing relies on: the XRT dev-kit builds never name
        # hrx-integration (build.sh, and build.ps1 and the engine build files
        # only under FLM_USE_HRX / -Runtime HRX).
        hits = subprocess.run(["git", "-C", str(HERE.parents[2]), "grep", "-ln", "hrx-integration", "--",
                               "flm-dev-kit/FLM_DLL/build.sh", "flm-dev-kit/FLM_DLL/detail/*/Makefile",
                               "flm-dev-kit/FLM_DLL/detail/*/CMakeLists.txt"],
                              capture_output=True, text=True).stdout.split()
        self.assertEqual(hits, [])
        root = HERE.parents[2]
        lin = (root / ".github/actions/devkit-build-lib-lin/action.yml").read_text(encoding="utf-8")
        # build_manylinux.sh (which fetches the pin) only in the HRX build.
        self.assertRegex(lin, r"runtime == 'hrx'")


REPO = HERE.parents[2]
DLL = "flm-dev-kit/FLM_DLL/"
XB = "flm-dev-kit/FLM_Xclbin/"


def tracked(*pathspecs: str) -> list[str]:
    return subprocess.run(["git", "-C", str(REPO), "ls-files", "--", *pathspecs],
                          capture_output=True, text=True, check=True).stdout.split()


class DevKitNoStage(unittest.TestCase):
    """Dev-kit files no engine or bitstream build reads (DEVKIT_DLL_NO_BUILD,
    xclbin_no_bitstream) and kernels no catalog model loads
    (DEVKIT_XCLBIN_UNSTAGED): no engine family, no staging, no bench, so no
    rebuilt (not byte-reproducible) binary asks for a swap."""

    def out(self, *files: str) -> dict:
        return changes.decide(list(files)).outputs()

    def assert_unstaged(self, path: str, areas: str) -> None:
        o = self.out(path)
        self.assertEqual((o["devkit_areas"], o["devkit_families"], o["devkit_stage"], o["devkit_bench"]),
                         (areas, "", "false", "false"), path)
        self.assertEqual(o["run_tests"], "false", path)

    def test_dll_files_no_engine_compiles(self):
        for path in (f"{DLL}common/modules/sampler.cpp",
                     f"{DLL}tests/hrx_executable_ownership_test.cpp",
                     f"{DLL}detail/d3_npu/tools/vision_bench.cpp",
                     f"{DLL}detail/lfm3_npu/tools/check_goldens.py",
                     f"{DLL}detail/d3_npu/tools/fixtures/case.json",
                     f"{DLL}detail/minicpm_ocr_npu/host_ref/compare_engine.py",
                     f"{DLL}detail/minicpm_ocr_npu/host_ref/Makefile",
                     f"{DLL}detail/qwen3_asr_npu/audio/test/conv_cache_test.cpp",
                     f"{DLL}detail/qwen3_asr_npu/audio/test/Makefile",
                     f"{DLL}detail/qwen3_asr_npu/decoder/test_decoder_goldens.cpp",
                     f"{DLL}detail/qwen3_asr_npu/decoder/Makefile"):
            with self.subTest(path=path):
                # The dll area still builds (devkit-engines; its lin-hrx job runs tests/).
                self.assert_unstaged(path, "dll")

    def test_dll_files_an_engine_may_compile_still_stage(self):
        for path, fams in ((f"{DLL}detail/d3_npu/tools/x.hpp", {"d3"}),
                           (f"{DLL}detail/d3_npu/tools/x.HPP", {"d3"}),
                           (f"{DLL}detail/d3_npu/tools/x.cuh", {"d3"}),
                           (f"{DLL}detail/d3_npu/tools/CMakeLists.txt", {"d3"}),
                           (f"{DLL}detail/qwen3_asr_npu/audio/test/x.hpp", {"r2t2", "qwen3-asr", "qwen3-tts"}),
                           (f"{DLL}detail/qwen3_asr_npu/decoder/qwen3_asr_cpu_decoder.cpp", {"r2t2", "qwen3-asr", "qwen3-tts"}),
                           (f"{DLL}detail/qwen3_asr_npu/audio/qwen3_asr_audio_encoder.cpp", {"r2t2", "qwen3-asr", "qwen3-tts"}),
                           (f"{DLL}detail/d3_npu/d3_npu.cpp", {"d3"})):
            with self.subTest(path=path):
                o = self.out(path)
                self.assertEqual(devkit_families(o), fams)
                self.assertEqual(o["devkit_stage"], "true")
        # qwen3_5_omni globs recursively: its tools/ is engine source.
        self.assertIsNone(changes.DEVKIT_DLL_NO_BUILD.match(f"{DLL}detail/qwen3_5_omni/tools/x.cpp"))
        # FLM_DLL/common/ only: an engine's own common/ is its source.
        self.assertEqual(devkit_families(self.out(f"{DLL}detail/qwen3_8mtp_npu/common/layer.cpp")),
                         engine_fams("qwen3_8mtp_npu", users=True))

    def test_kernel_host_programs_and_viewers(self):
        for path in (f"{XB}Dequant_Q4_1_w128x512/host/dequant.cpp",
                     f"{XB}Dequant_Q4_1_w128x512/visualize.py",
                     f"{XB}Gemma4/decoding/host/host.cpp"):
            with self.subTest(path=path):
                o = self.out(path)
                self.assertEqual((o["devkit_areas"], o["devkit_stage"], o["devkit_bench"], o["run_tests"]),
                                 ("", "false", "false", "false"))
                # devkit-static still runs: the notice check of an added file.
                self.assertEqual(o["devkit_catalog"], "true")
        # With a kernel source, the kernel still stages.
        o = self.out(f"{XB}Dequant_Q4_1_w128x512/host/dequant.cpp", f"{XB}Dequant_Q4_1_w128x512/kernel/x.cc")
        self.assertEqual((o["devkit_areas"], o["devkit_stage"]), ("xclbin", "true"))
        # Its bitstream recipe writes and compares these.
        o = self.out(f"{XB}minicpm_ocr/vision_overlay/host/op_configs.hpp")
        self.assertEqual((o["devkit_areas"], o["devkit_stage"]), ("xclbin", "true"))
        o = self.out(f"{XB}MiniCPM_V_Q80/vision_overlay/host/op_configs.hpp")
        self.assertEqual((o["devkit_areas"], o["devkit_stage"]), ("xclbin", "true"))
        o = self.out(f"{XB}MiniCPM_V_Q80/vision_overlay2/host/op_configs.hpp")
        self.assertEqual((o["devkit_areas"], o["devkit_stage"]), ("xclbin", "true"))
        o = self.out(f"{XB}MiniCPM_V_Q80/prefill_overlay/host/op_configs.hpp")
        self.assertEqual((o["devkit_areas"], o["devkit_stage"]), ("xclbin", "true"))
        # Not a C/C++ source: host.mk -includes host/*.d during make bitstream.
        self.assertEqual(self.out(f"{XB}Dequant_Q4_1_w128x512/host/host.d")["devkit_stage"], "true")

    def test_host_must_sit_in_the_deepest_unit(self):
        nb = changes.xclbin_no_bitstream
        self.assertTrue(nb(f"{XB}MM/host/host.cpp", {"MM"}))
        # A unit named host, or a host/ inside a unit's sources: kernel source.
        self.assertFalse(nb(f"{XB}MM/host/kernel/mm.cc", {"MM", "MM/host"}))
        self.assertFalse(nb(f"{XB}MM/kernel/host/x.cc", {"MM"}))
        self.assertFalse(nb(f"{XB}MM/sub/visualize.py", {"MM"}))
        # Outside any unit, or units unknown: kernel source.
        self.assertFalse(nb(f"{XB}Nope/host/host.cpp", {"MM"}))
        self.assertFalse(nb(f"{XB}MM/host/host.cpp", None))

    def test_every_tracked_match_is_in_a_unit(self):
        units = changes.load_build_units(REPO)
        self.assertIsNotNone(units)
        shaped = [f for f in tracked(XB) if changes.XCLBIN_NO_BITSTREAM.match(f)]
        self.assertGreater(len(shaped), 100)
        self.assertEqual([f for f in shaped if not changes.xclbin_no_bitstream(f, units)], [])

    def test_smolvla_kernels_build_but_stage_nothing(self):
        self.assert_unstaged(f"{XB}SMOLVLA/expert_attn/Makefile", "xclbin")
        o = self.out(f"{XB}SMOLVLA/expert_attn/Makefile", f"{XB}Dequant_Q4_1_w128x512/kernel/x.cc")
        self.assertEqual(o["devkit_stage"], "true")


class DevKitNoStageGuards(unittest.TestCase):
    """What DEVKIT_DLL_NO_BUILD, XCLBIN_NO_BITSTREAM and DEVKIT_XCLBIN_UNSTAGED
    rely on. A failure here means a build started reading such a file: widen
    what counts as source (changes.py) before changing the test."""

    def lines(self, path: str):
        for n, line in enumerate((REPO / path).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.lstrip().startswith("#"):
                yield n, line

    def grep(self, pattern: str, *where: str) -> list[str]:
        return subprocess.run(["git", "-C", str(REPO), "grep", "-nE", pattern, "--", *where],
                              capture_output=True, text=True).stdout.splitlines()

    ENGINE_BUILD = (f"{DLL}detail/*/CMakeLists.txt", f"{DLL}detail/*/Makefile", f"{DLL}detail/*/*.mk")
    DLL_BUILD = (f"{DLL}*.mk", f"{DLL}cmake/*", f"{DLL}build*.sh", f"{DLL}build.ps1", f"{DLL}CMakeLists.txt")

    @staticmethod
    def top(paths: list[str], depth: int) -> list[str]:
        """Only the files depth directories below FLM_DLL (a pathspec * also
        matches across "/")."""
        return [p for p in paths if p[len(DLL):].count("/") == depth]

    def test_engine_globs_do_not_reach_subdirectories(self):
        # Recursive, or one level down from the engine's own directory
        # ("*/*.cpp"): either would compile tools/ or host_ref/. Globs into
        # ../../include/*/ are other directories.
        bad = []
        for path in self.top(tracked(*self.ENGINE_BUILD), 2) + self.top(tracked(*self.DLL_BUILD[:1], *self.DLL_BUILD[2:]), 0) \
                + self.top(tracked(self.DLL_BUILD[1]), 1):
            if path.startswith(f"{DLL}detail/qwen3_5_omni/"):
                continue
            for n, line in self.lines(path):
                if re.search(r"GLOB_RECURSE|\$\(shell\s+find\b|rwildcard|Get-ChildItem\b.*-Recurse", line) \
                        or (re.search(r"wildcard|GLOB", line) and re.search(r"""[\s"'(]\*/""", line)):
                    bad.append(f"{path}:{n}: {line.strip()}")
        self.assertEqual(bad, [])

    def test_no_engine_library_build_names_the_excluded_dirs(self):
        # CMakeLists.txt build the Windows libraries: none may name them, not
        # even as add_subdirectory(tools). A Makefile may in the recipes of
        # its own opt-in programs (d3_npu, lfm3_npu build tools/ into
        # $(BIN_DIR)), never in a variable, a prerequisite, or a recipe of the
        # library or all.
        excluded = r"\b(tools|host_ref)\b|audio/test\b|\btest_[^/\s]*\.cpp\b"
        bad = []
        for path in self.top(tracked(*self.ENGINE_BUILD), 2):
            cmake = path.endswith("CMakeLists.txt")
            target = ""
            for n, line in self.lines(path):
                if not cmake and not line.startswith("\t") and re.match(r"^[^\s=#][^=]*:(?!=)", line):
                    target = line.split(":", 1)[0]
                if not re.search(excluded, line):
                    continue
                recipe = line.startswith("\t")
                library = re.search(r"^all$|\$\((TARGET|LIB\w*)\)|\.(so|dll|a)$", target.strip())
                if cmake or not recipe or library:
                    bad.append(f"{path}:{n}: {line.strip()}")
        self.assertEqual(bad, [])

    def test_nothing_reads_flm_dll_common_or_tests(self):
        hits = self.grep(r"FLM_DLL\w*\)?\}?/(common|tests)\b", "flm-dev-kit", "src", ".github/workflows",
                         ".github/actions", "CMakeLists.txt")
        # From detail/<engine>/, ../(../)common and tests are FLM_DLL's.
        hits += [h for h in self.grep(r"\.\./(\.\./)*(common|tests)\b", *self.ENGINE_BUILD)
                 if h.split(":", 1)[0][len(DLL):].count("/") == 2]
        # FLM_DLL's own build files and scripts, every engine includes or runs.
        hits += [h for h in self.grep(r"\b(common|tests)\b", *self.DLL_BUILD)
                 if h.split(":", 1)[0][len(DLL):].count("/") <= 1 and not h.split(":", 1)[0].startswith(f"{DLL}detail/")]
        # devkit-build-lib-lin compiles and runs tests/ on its own (the dll area keeps running it).
        hits = [h for h in hits if not h.startswith(".github/actions/devkit-build-lib-lin/")]
        self.assertEqual(hits, [])

    def test_no_source_includes_an_excluded_file(self):
        # A quoted #include reaches any directory: no C/C++ source outside the
        # excluded files includes one (a .cpp is on the allowlist, and
        # host/*.hpp is excluded).
        bad = []
        for path in tracked("flm-dev-kit"):
            if not re.search(r"\.(c|cc|cpp|cxx|h|hh|hpp|hxx|inl)$", path, re.I) \
                    or changes.DEVKIT_DLL_NO_BUILD.match(path) or changes.XCLBIN_NO_BITSTREAM.match(path):
                continue
            for n, line in enumerate((REPO / path).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                m = re.match(r"\s*#\s*include\s*[\"<]([^\">]+)", line)
                if m and re.search(r"(^|/)(tools|host_ref|host)/|audio/test/|(^|/)\.\./(\.\./)*(common|tests)/",
                                   m.group(1)):
                    bad.append(f"{path}:{n}: {line.strip()}")
        self.assertEqual(bad, [])

    def test_only_known_units_reach_host_outside_host_mk(self):
        # make bitstream parses each unit's Makefile and its makefiles/*.mk.
        # These name host/ (or -Ihost) outside host.mk, and were checked: the
        # Hy_*, MiniCPM5, Flint, Qwen4, Gemma4_26B_A4B and MuseGlimmer prefill_overlay regs and run.exe
        # targets (no bitstream prerequisite), and vision_overlay / vision_overlay2, which
        # XCLBIN_NO_BITSTREAM leaves out.
        known = {"Hy_MT2_1.8B/prefill_overlay", "Hy_mem_30BA3B/prefill_overlay", "MiniCPM5/prefill_overlay",
                 "Flint/prefill_overlay", "Qwen4/prefill_overlay", "minicpm_ocr/vision_overlay", "MiniCPM_V_Q80/vision_overlay",
                 "MiniCPM_V_Q80/vision_overlay2", "MiniCPM_V_Q80/prefill_overlay", "Gemma4_26B_A4B/prefill_overlay",
                 "Bonsai/prefill_overlay", "MuseGlimmer/prefill_overlay"}
        seen = set()
        for path in tracked(f"{XB}**/Makefile", f"{XB}**/*.mk"):
            unit = path[len(XB):].rsplit("/", 1)[0].removesuffix("/makefiles")
            if path.endswith("/host.mk"):
                # Its rules build the host program only, never a kernel.
                for n, line in self.lines(path):
                    if not line.startswith("\t") and re.match(r"^[^\s=#][^=]*:(?!=)", line):
                        self.assertNotRegex(line.split(":", 1)[0], r"(?i)xclbin|bitstream|insts|kernel|mlir",
                                            f"{path}:{n}")
                continue
            if any(re.search(r"(^|[^A-Za-z0-9_])host/|-I\s*(\S*/)?host\b(?!_)", line) for _, line in self.lines(path)):
                seen.add(unit)
        self.assertEqual(seen - known, set())
        # Kernel and IRON sources read no host/ file (a string naming one, or an include).
        bad = []
        for path in tracked(f"{XB}**/kernel/*", f"{XB}**/iron/*"):
            text = (REPO / path).read_text(encoding="utf-8", errors="replace")
            for n, line in enumerate(text.splitlines(), 1):
                if re.search(r"""#\s*include\s*["<][^">]*\bhost/|["'][^"'\s]*\bhost/""", line):
                    bad.append(f"{path}:{n}: {line.strip()}")
        self.assertEqual(bad, [])

    def test_visualize_runs_only_for_route(self):
        # visualize.py renders route.json ("make route"): no other target
        # runs it, and no Python imports it.
        bad = []
        for path in tracked(f"{XB}**/Makefile", f"{XB}**/*.mk"):
            target = ""
            for n, line in self.lines(path):
                if not line.startswith("\t") and re.match(r"^[^\s=#][^=]*:(?!=)", line):
                    target = line.split(":", 1)[0].strip()
                if "visualize" in line and not (line.startswith("\t") and target in ("route", "viz")):
                    bad.append(f"{path}:{n}: {line.strip()}")
        bad += self.grep(r"^\s*(import\s+visualize|from\s+visualize\b)", f"{XB}**/*.py")
        self.assertEqual(bad, [])

    def test_no_catalog_model_loads_a_smolvla_kernel(self):
        units = json.loads((REPO / changes.BUILD_UNITS).read_text())["units"]
        smol = {f"xclbins-{u.replace('/', '_')}" for u in units if u.startswith("SMOLVLA/")}
        self.assertTrue(smol)
        assignment = json.loads((REPO / f"{XB}kernel_assignment.json").read_text())["models"]
        users = sorted(m for m, e in assignment.items()
                       if any(a == s or a.startswith(s + "_") for a in (e.get("kernels") or {}).values() for s in smol))
        served_elsewhere = set(json.loads((REPO / changes.DEVKIT_ENGINES).read_text()).get("served_elsewhere") or [])
        self.assertEqual([m for m in users if m not in served_elsewhere], [])
        # And no other unit builds from SMOLVLA/.
        refs = subprocess.run(["git", "-C", str(REPO), "grep", "-ln", "SMOLVLA", "--", f"{XB}*Makefile", f"{XB}*.mk"],
                              capture_output=True, text=True).stdout.split()
        self.assertEqual([r for r in refs if not r.startswith(f"{XB}SMOLVLA/")], [])


class DebInputs(unittest.TestCase):
    """deb: a pull request builds the Ubuntu 24.04 .debs only when a .deb
    input changed (DEB_INPUTS); package_plan.py turns it into the distributions
    built."""

    def test_deb_inputs_build_the_deb(self):
        for f in ("debian/control", "debian/rules", "debian/changelog.in",
                  "THIRD_PARTY_NOTICES.txt", ".github/script/ci/check_no_copyleft_libs.sh",
                  ".github/workflows/lin-build.yml", ".github/actions/lin-build/action.yml",
                  "src/CMakeLists.txt", "src/CMakePresets.json", "src/cmake/FlmAudioCodecs.cmake"):
            with self.subTest(f=f):
                out = cli("--files", f)
                self.assertEqual(out["deb"], "true")
                self.assertEqual(out["run_tests"], "true")

    def test_other_changes_do_not(self):
        for files in (("src/server/server.cpp",), ("src/detail/CMakeLists.txt",), ("src/wix/flm.wxs",),
                      ("src/inno/get_files.bat",), (".github/workflows/win-build.yml",),
                      (".github/workflows/build-and-test.yml",), ("docs/index.md",),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",),
                      (".github/script/ci/msi_smoke.py",)):
            with self.subTest(files=files):
                self.assertEqual(cli("--files", *files)["deb"], "false")

    def test_beside_other_code(self):
        out = cli("--files", "src/server/server.cpp", "debian/control")
        self.assertEqual((out["deb"], out["suites"]), ("true", "all"))

    def test_unknown_or_no_files_build_it(self):
        self.assertTrue(changes.decide(None).deb)
        self.assertTrue(changes.decide([]).deb)
        self.assertEqual(cli("--files")["deb"], "true")

    def test_swap_verified_builds_nothing(self):
        out = cli("--files", "debian/control", "src/lib/xrt/libqwen3_npu.so", "--swap-verified", "true")
        self.assertEqual((out["deb"], out["run_tests"]), ("false", "false"))

    def test_msi_smoke_script_is_packaging_only(self):
        out = cli("--files", ".github/script/ci/msi_smoke.py")
        self.assertEqual((out["run_tests"], out["suites"], out["hipep"], out["devkit"]),
                         ("true", "none", "false", "false"))
        self.assertIn("packaging only", out["summary"])


class MsiInputs(unittest.TestCase):
    """msi: a pull request smoke-tests its MSI on a hosted runner only when
    an MSI input changed (MSI_INPUTS); every other run always does."""

    def test_msi_inputs_smoke_test_the_msi(self):
        for f in ("src/wix/flm.wxs", "src/wix/get_files.bat", "src/inno/get_files.bat",
                  "src/inno/logo.ico", "THIRD_PARTY_NOTICES.txt",
                  ".github/workflows/win-build.yml", ".github/actions/win-build/action.yml",
                  ".github/actions/win-msi/action.yml", ".github/actions/sign-msi/action.yml",
                  ".github/actions/remove-package/action.yml", ".github/script/ci/msi_smoke.py",
                  ".github/script/ci/test_msi_smoke.py"):
            with self.subTest(f=f):
                self.assertEqual(cli("--files", f)["msi"], "true")

    def test_other_changes_do_not(self):
        for files in (("src/server/server.cpp",), ("src/CMakeLists.txt",), ("debian/control",),
                      ("src/inno/flm.iss",), ("src/lib/xrt/libqwen3_npu.so",),
                      (".github/workflows/build-and-test.yml",), ("docs/index.md",),
                      ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp",)):
            with self.subTest(files=files):
                self.assertEqual(cli("--files", *files)["msi"], "false")

    def test_unknown_or_no_files_smoke_test_it(self):
        self.assertTrue(changes.decide(None).msi)
        self.assertTrue(changes.decide([]).msi)
        self.assertEqual(cli("--files")["msi"], "true")

    def test_swap_verified_smoke_tests_nothing(self):
        out = cli("--files", "src/wix/flm.wxs", "src/lib/xrt/libqwen3_npu.so", "--swap-verified", "true")
        self.assertEqual(out["msi"], "false")


class Build(unittest.TestCase):
    """build: "false" only on a pull request none of whose files a product
    package is built from (builds_from), so main's packages are its own byte
    for byte and its NPU tests may install them (reuse_main.py). Any doubt
    builds."""

    NO_BUILD = (".github/script/npu_test/harness.py", ".github/script/npu_test/suites/chat.py",
                ".github/script/npu_test/known_failures.json", ".github/script/npu_test/assets/x.wav",
                ".github/ci/budgets.yml", ".github/ci/manifest.yml", ".github/hipep-machines.json",
                "src/test/openai_api_test/test_chat.py", "src/test/openai_usage/usage.py",
                "src/test/d3_video/fixtures/a.u8", "docs/index.md", "README.md", "assets/logo.png",
                ".github/CODEOWNERS", ".github/actionlint.yaml",
                ".github/actions/install-package/action.yml", ".github/workflows/cpu-tests.yml",
                ".github/workflows/ci-alert.yml", ".github/workflows/devkit-bench.yml",
                ".github/script/devkit-bench/resolve.py", ".github/script/assets/d3_goldens_flash.jsonl",
                ".github/script/ci/test_changes.py", ".github/script/ci/test_reuse_main.py",
                ".github/script/ci/auto_label.py")
    BUILD = ("src/server/server.cpp", "src/model_list.json", "src/README.md", "src/test/CMakeLists.txt",
             "src/test/phi4_core/test.cpp", "src/test/model_extension_gemma4e/x.cpp",
             "src/test/d3_video/test_d3_video.cpp", "src/CMakeLists.txt", "src/lib/xrt/libqwen3_npu.so",
             "src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin", "src/wix/flm.wxs", "third_party/curl/x.h",
             "debian/control", "docker/aie-build.Dockerfile", "Dockerfile", "hrx-integration/hrx-release.env",
             "THIRD_PARTY_NOTICES.txt", ".gitmodules",
             "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "flm-dev-kit/README.md",
             ".github/windows-deps/boost_program_options/x.lib", ".github/workflows/build-and-test.yml",
             ".github/workflows/lin-build.yml", ".github/workflows/win-build.yml",
             ".github/workflows/model-extension-build.yml", ".github/workflows/devkit-engines.yml",
             ".github/workflows/devkit-xclbins.yml", ".github/actions/lin-build/action.yml",
             ".github/actions/win-build/action.yml", ".github/actions/win-msi/action.yml",
             ".github/actions/devkit-stage-apply/action.yml", ".github/actions/remove-package/action.yml",
             ".github/script/ci/setup_windows_deps.ps1", ".github/script/ci/check_no_copyleft_libs.sh",
             ".github/script/ci/msi_smoke.py", ".github/script/ci/devkit_stage.py", ".github/script/ci/lib/x.py",
             ".github/actions/", ".github/new.json", "newdir/x.txt",
             # What decides the reuse, as the pull request's own copy judges it
             # (main's copy does not count them: BuildJudge).
             ".github/script/ci/reuse_main.py", ".github/script/ci/changes.py",
             ".github/actions/detect-changes/action.yml")

    def build(self, *files, event="pull_request"):
        return cli("--files", *files, "--event", event)["build"]

    def test_files_no_package_is_built_from(self):
        for f in self.NO_BUILD:
            with self.subTest(f=f):
                self.assertEqual(self.build(f), "false")
        self.assertEqual(self.build(*self.NO_BUILD), "false")

    def test_build_inputs_and_unknown_paths(self):
        for f in self.BUILD:
            with self.subTest(f=f):
                self.assertEqual(self.build(f), "true")
                self.assertEqual(self.build(".github/script/npu_test/harness.py", f), "true")

    def test_only_a_pull_request(self):
        for event in ("push", "schedule", "workflow_dispatch", "workflow_call", "merge_group", ""):
            with self.subTest(event=event):
                self.assertEqual(self.build("docs/index.md", event=event), "true")
        self.assertEqual(cli("--files", "docs/index.md")["build"], "true")

    def test_unknown_or_no_files_build(self):
        for files in (None, []):
            d = changes.decide(files)
            d.pull_request = True
            self.assertTrue(d.builds())
        self.assertEqual(cli("--files", "--event", "pull_request")["build"], "true")
        self.assertEqual(cli("--base", "0" * 40, "--event", "pull_request")["build"], "true")

    def test_guards_keep_their_builds(self):
        """A rule that one day lets a no-build file run the source builds, a
        .deb, the MSI smoke test or staging still builds."""
        for attr in ("source_build", "deb", "msi"):
            with self.subTest(attr=attr):
                d = changes.decide(["docs/index.md"])
                d.pull_request = True
                d.deb = d.msi = False
                self.assertFalse(d.builds())
                setattr(d, attr, True)
                self.assertTrue(d.builds())
        d = changes.decide(["docs/index.md"])
        d.pull_request, d.deb, d.msi = True, False, False
        d.devkit_areas, d.devkit_families = {"dll"}, {"qwen3"}
        self.assertTrue(d.devkit_stage())
        self.assertTrue(d.builds())
        # The npu-test action builds no package, but the models-from-source
        # tests run for it (source), and only this run builds their packages.
        out = cli("--files", ".github/actions/npu-test/action.yml", "--event", "pull_request")
        self.assertEqual((out["source"], out["build"]), ("true", "true"))

    def test_no_build_paths_hold_nothing_a_build_reads(self):
        """No CMake file builds or installs a NO_BINARY directory under src/
        (a test may name it as its argument), and the NPU test jobs get each
        of them (a test input, not a build input): the one list of test
        scripts, which the Linux jobs check out and the Windows jobs download
        as the changes job collected it."""
        root = changes.REPO_ROOT
        dirs = re.findall(r"src/test/\(([^)]*)\)/", changes.NO_BINARY.pattern)[0].split("|")
        cmake = [p for p in (root / "src").rglob("*") if p.name == "CMakeLists.txt" or p.suffix == ".cmake"]
        for d in dirs:
            with self.subTest(d=d):
                self.assertFalse(any((root / "src/test" / d).rglob("CMakeLists.txt")))
                self.assertFalse(any((root / "src/test" / d).rglob("*.cmake")))
                leaf = d.split("/")[-1]
                for p in cmake:
                    rel = p.relative_to(root).as_posix()
                    if "/" in d and not rel.startswith(f"src/test/{d.split('/')[0]}/"):
                        continue  # "fixtures" elsewhere is another test's
                    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                        code = line.split("#", 1)[0]
                        if leaf in code:
                            self.assertTrue(code.strip().startswith("add_test("), f"{rel}: {line}")
        bat = (root / ".github/workflows/build-and-test.yml").read_text(encoding="utf-8").replace("\r\n", "\n")
        listed = listed_test_scripts(bat)
        for d in dirs:
            with self.subTest(listed=d):
                self.assertIn(f"src/test/{d}", listed)
        # The Linux checkout is that list; the Windows jobs download what the
        # changes job collects from it, and check out nothing.
        checkout = bat[bat.index("      - &checkout-tests\n"):]
        checkout = checkout[:checkout.index("filter: blob:none")]
        self.assertIn("          sparse-checkout: *test-scripts\n", checkout)
        changes_job = bat[bat.index("\n  changes:\n"):bat.index("\n  ci-checks:\n")]
        collect = changes_job[changes_job.index("      - name: Collect test scripts\n"):]
        collect = collect[:collect.index("\n      - name:")]
        self.assertIn('done <<< "${DIRS}"', collect)
        self.assertIn('--prefix="${out}/"', collect)
        upload = changes_job[changes_job.index("      - name: Upload test scripts\n"):]
        self.assertIn("          path: ${{ runner.temp }}/test-scripts/\n", upload[:upload.index("\n\n")])
        for job in ("test-win-xrt", "test-win-hrx", "test-win-hipep", "test-win-source",
                    "test-win-extension-xrt", "test-win-extension-hrx"):
            block = bat[bat.index(f"\n  {job}:\n") + 1:]
            block = block[:re.search(r"\n  [\w-]+:\n", block).start()]
            with self.subTest(job=job):
                self.assertNotIn("actions/checkout", block)
                self.assertNotIn("*checkout-tests", block)
                self.assertRegex(block, r"\n      - [&*]download-test-scripts\n")

    # Files a build input may name a NO_BINARY path in without putting it in
    # a package: the selectors and reports, which decide what runs or say
    # what ran, and the .deb's licence notes, which list the test data's
    # licences. Each entry is a reviewed exception; a new mention fails the
    # test below until it is either made a build input (taken out of
    # NO_BINARY) or reviewed and added here.
    NAMES_NO_BINARY = {
        ".github/script/ci/changes.py": "selects the jobs and suites a change runs",
        ".github/script/ci/ci_select.py": "the shadow selector; reads .github/ci/manifest.yml to decide what runs",
        ".github/script/ci/platform_hunks.py": "ci_select.py's Windows-hunk detector; a docstring names the manifest",
        ".github/script/ci/npu_scope.py": "the NPU scope: picks the NPU test jobs and suites a run leaves out; "
                                          "names the manifest and the per-OS ASR expectations as paths a change "
                                          "may touch",
        ".github/script/ci/devkit_swap.py": "selects what a dev-kit swap commit may touch",
        ".github/script/ci/devkit_xclbin_plan.py": "selects the xclbins a change rebuilds",
        ".github/script/ci/devkit_check.py": "checks dev-kit sources; reads no NO_BINARY file",
        ".github/script/ci/devkit_symbol_clash.py": "an error message naming its own README",
        ".github/script/ci/ci_alert.py": "reports failures; names known_failures.json",
        ".github/script/ci/hipep_machines.py": "picks HIPEP test machines from hipep-machines.json",
        ".github/script/ci/merge_reports.py": "merges test reports; reads .github/ci/budgets.yml",
        "debian/copyright": "licence notes for test data; installs none of it",
    }

    def test_no_build_input_names_a_no_build_path(self):
        """A build input that read a NO_BINARY path would make a change to
        that path change the package while the pull request reuses main's.
        So no build workflow, build action, script they run, CMake file,
        debian/ or docker/ file names one, outside comments and the reviewed
        NAMES_NO_BINARY."""
        root = changes.REPO_ROOT
        tracked = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                                 check=True).stdout.split()
        closure = changes.build_closure()
        self.assertIsNotNone(closure)
        files = [f for f in tracked
                 if any(f == c or (c.endswith("/") and f.startswith(c)) for c in closure)
                 or re.search(r"(^|/)CMakeLists\.txt$|\.cmake$|^debian/|^docker/|^Dockerfile$"
                              r"|^\.github/windows-deps/", f)]
        self.assertIn(".github/workflows/lin-build.yml", files)
        self.assertIn("src/CMakeLists.txt", files)
        # A NO_BINARY path as a path, not the tail of another
        # (flm-dev-kit/docs/, src/assets/), but after a variable or "../"
        # (${CMAKE_SOURCE_DIR}/../docs/, ${{ github.workspace }}/docs/).
        named = re.compile(
            r"(?:(?<![\w.\-/])|(?<=[})]/)|(?<=\.\./))(?:\./)?(docs/|assets/|[A-Za-z_]+\.md\b|\.mailmap|\.gitignore"
            r"|\.github/(?:ISSUE_TEMPLATE|PULL_REQUEST_TEMPLATE|CODEOWNERS|FUNDING|dependabot|actionlint"
            r"|hipep-machines|ci/|script/(?:npu_test|devkit-bench|assets))"
            r"|script/(?:npu_test|devkit-bench|assets)/"
            r"|src/test/(?:openai_api_test|openai_usage|d3_video/fixtures))")
        found = []
        for f in files:
            if f in self.NAMES_NO_BINARY or (root / f).suffix in (".lib", ".dll", ".a", ".so", ".exe"):
                continue
            try:
                text = (root / f).read_text(encoding="utf-8")
            except (UnicodeDecodeError, FileNotFoundError):
                continue
            for n, line in enumerate(text.splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                code = line.split(" #", 1)[0] if not f.endswith(".py") else line
                found += [f"{f}:{n}: {m.group(0)}" for m in named.finditer(code)]
        self.assertEqual(found, [])
        for f in self.NAMES_NO_BINARY:
            with self.subTest(exception=f):
                self.assertIn(f, files)

    def test_every_tracked_file_under_src_builds_but_the_test_inputs(self):
        out = subprocess.run(["git", "-C", str(changes.REPO_ROOT), "ls-files", "src", "flm-dev-kit", "third_party",
                              "debian", "hrx-integration", ".github/windows-deps"],
                             capture_output=True, text=True, check=True).stdout.split()
        allowed = ("src/test/openai_api_test/", "src/test/openai_usage/", "src/test/d3_video/fixtures/")
        closure = changes.build_closure()
        self.assertIsNotNone(closure)
        wrong = [f for f in out if not f.startswith(allowed) and not changes.builds_from(f, closure)]
        self.assertEqual(wrong, [])

    def test_build_closure(self):
        c = changes.build_closure()
        for path in (".github/workflows/lin-build.yml", ".github/workflows/win-build.yml",
                     ".github/actions/lin-build/", ".github/actions/win-build/", ".github/actions/win-msi/",
                     ".github/script/ci/setup_windows_deps.ps1", ".github/script/ci/check_no_copyleft_libs.sh"):
            with self.subTest(path=path):
                self.assertIn(path, c)
        for path in (".github/workflows/build-and-test.yml", ".github/workflows/cpu-tests.yml",
                     ".github/actions/npu-test/", ".github/actions/install-package/",
                     ".github/script/ci/reuse_main.py"):
            with self.subTest(path=path):
                self.assertNotIn(path, c)
        # A script a build starts to call, or deletes while it still names it, builds.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            shutil.copytree(changes.REPO_ROOT / ".github", repo / ".github")
            lin = repo / ".github/workflows/lin-build.yml"
            lin.write_text(lin.read_text(encoding="utf-8") + "# runs new_step.py\n", encoding="utf-8")
            (repo / ".github/script/ci/new_step.py").write_text("x = 1\n", encoding="utf-8")
            (repo / ".github/script/ci/check_no_copyleft_libs.sh").unlink()
            changes.build_closure.cache_clear()
            try:
                self.assertEqual(changes.binary_files([".github/script/ci/new_step.py",
                                                       ".github/script/ci/check_no_copyleft_libs.sh",
                                                       ".github/script/ci/auto_label.py"], repo),
                                 [".github/script/ci/new_step.py", ".github/script/ci/check_no_copyleft_libs.sh"])
                # A build workflow gone: every CI file builds.
                lin.unlink()
                changes.build_closure.cache_clear()
                self.assertIsNone(changes.build_closure(repo))
                self.assertEqual(changes.binary_files([".github/script/ci/auto_label.py"], repo),
                                 [".github/script/ci/auto_label.py"])
            finally:
                changes.build_closure.cache_clear()

    def test_reuse_is_a_pull_request_only_decision_in_the_action(self):
        action = (changes.REPO_ROOT / ".github/actions/detect-changes/action.yml").read_text(encoding="utf-8")
        self.assertIn('--event "${EVENT}"', action)
        self.assertIn("EVENT: ${{ github.event_name }}", action)


BUILD_BAT = """name: Build and Test
on:
  pull_request:
permissions:
  contents: read
jobs:
  changes:
    runs-on: ubuntu-latest
    outputs:
      build: ${{ steps.detect.outputs.build }}
    steps:
      - run: echo changes
  build-lin-xrt-portable:
    needs: changes
    uses: ./.github/workflows/lin-build.yml
    with:
      variants: XRT-portable
  build-win-xrt:
    needs: changes
    uses: ./.github/workflows/win-build.yml
    with:
      variants: XRT
  build-lin-extension-xrt:
    needs: [changes, build-lin-xrt-portable]
    if: needs.changes.outputs.source == 'true'
    uses: ./.github/workflows/model-extension-build.yml
  test-lin-xrt-portable:
    needs: [changes, build-lin-xrt-portable]
    runs-on: linux
    steps:
      - run: echo linux
  summary:
    runs-on: ubuntu-latest
"""


# A module (x, for script/ci's x.py) a command line runs (python3 -m x) or
# inline Python imports (import x, y; from x import y), for code_names.
RUNS_MODULE = re.compile(r"(?<![\w-])-m\s+([A-Za-z_]\w*)")
IMPORTS_MODULES = re.compile(r"\bimport\s+([A-Za-z_][\w.]*(?:\s+as\s+\w+)?(?:\s*,\s*[A-Za-z_][\w.]*(?:\s+as\s+\w+)?)*)")
FROM_MODULE = re.compile(r"\bfrom\s+([A-Za-z_][\w.]*)\s+import\b")


def code_names(path: Path, names: set) -> set:
    """The file names among names that path names where it can run, read or
    import them: in a Python script, in a string that is no docstring; in
    any other file, in a line of changes.code_text (no comment, no YAML
    description). A module names its file (x.py) where such a string or
    line runs it (python3 -m x) or imports it (import x, y; from x import y:
    inline Python), and where a Python script imports it (every module of
    an import statement) or a list there runs it ([..., "-m", "x"]). A
    build script that reads a sibling by its bare name (HERE / "x.json"),
    runs one from that directory (python3 -m x), imports one after the
    first module of an import line or imports one in inline Python names it
    so, and the judged build closure's walk (changes.runs_closure, which
    reads the first module of a .py file's import lines: PY_IMPORT) does
    not follow that."""
    if not names:
        return set()
    text = path.read_text(encoding="utf-8", errors="replace")
    modules: set = set()
    if path.suffix == ".py":
        tree = ast.parse(text)
        kinds = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, kinds) and n.body
                and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        texts = [n.value for n in ast.walk(tree)
                 if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                modules.update(a.name for a in n.names)
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                modules.add(n.module)
            elif isinstance(n, (ast.List, ast.Tuple)):
                args = [e.value if isinstance(e, ast.Constant) else None for e in n.elts]
                modules.update(m for flag, m in zip(args, args[1:]) if flag == "-m" and isinstance(m, str))
    else:
        texts = [changes.code_text(text, path.suffix in (".yml", ".yaml"))]
    for t in texts:
        modules.update(RUNS_MODULE.findall(t) + FROM_MODULE.findall(t))
        modules.update(m.split()[0] for found in IMPORTS_MODULES.findall(t) for m in found.split(","))
    named = re.compile(r"(?<![\w-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
                       + r")(?!\w)")
    return {m for t in texts for m in named.findall(t)} | ({m.split(".")[0] + ".py" for m in modules} & names)


def judged_walk_misses(root: Path) -> list:
    """A "path: name" line for each script/ci file a file of root's judged
    build closure names where it can run, read or import it (code_names)
    that the closure leaves out, bar the deciding code (changes.DECIDERS),
    which is no judged build input wherever the closure stands
    (builds_from)."""
    judged = changes.build_closure(root, judged=True)
    ci = root / ".github/script/ci"
    names = {p.name for p in ci.iterdir() if p.is_file()}
    files = [f for p in sorted(judged) for f in ((root / p).rglob("*") if p.endswith("/") else [root / p])
             if f.is_file()]
    return sorted(f"{f.relative_to(root).as_posix()}: {n}" for f in files for n in code_names(f, names)
                  if f".github/script/ci/{n}" not in judged and not changes.DECIDERS.match(f".github/script/ci/{n}"))


class BuildJudge(unittest.TestCase):
    """build as main's copy judges a pull request (--build-judge, Build and
    Test's "Judge the build from main's copy"): the code that decides the
    reuse (DECIDERS) is no build input, nor the CI no build runs (the build
    closure, judged, is what the build workflows run: changes.runs_closure),
    and build-and-test.yml one only when a job that builds a package changed
    (bat_build_change). The pull request's own copy keeps the old rule, the
    answer while main has no judge: DECIDERS and build-and-test.yml are
    build inputs whatever changed, and so is every CI file a build names,
    comments included."""

    def judged(self, files, git=None, judged=True) -> dict:
        d = changes.decide(list(files), git, judged=judged)
        d.pull_request = True
        return d.outputs()

    def bat(self, head: str, judged: bool = True) -> dict:
        git = FakeGit(base={changes.BUILD_AND_TEST: BUILD_BAT}, head={changes.BUILD_AND_TEST: head})
        return self.judged([changes.BUILD_AND_TEST], git, judged)

    def test_the_deciding_code_alone(self):
        # changes.py, reuse_main.py, detect-changes: no dev-kit area, and main's packages.
        for path in (".github/script/ci/changes.py", ".github/script/ci/reuse_main.py",
                     ".github/actions/detect-changes/action.yml"):
            with self.subTest(path=path):
                out = self.judged([path])
                self.assertEqual((out["build"], out["run_tests"], out["devkit"], out["source"]),
                                 ("false", "true", "false", "false"))
                # Its own copy's answer (while main has no judge): the old rule.
                self.assertEqual(self.judged([path], judged=False)["build"], "true")
        out = self.judged([".github/script/ci/changes.py", ".github/actions/detect-changes/action.yml",
                           ".github/script/npu_test/harness.py", "docs/index.md"])
        self.assertEqual(out["build"], "false")
        self.assertEqual(changes.binary_files([".github/script/ci/changes.py"], judged=True), [])
        self.assertEqual(changes.binary_files([".github/script/ci/changes.py"]), [".github/script/ci/changes.py"])

    def test_ci_no_build_runs(self):
        """Judged, the build closure is what the build workflows run, not
        every file they or what they take in name: ci_select.py and
        ci_alert.py, which only changes.py's comments and docstrings name
        (the dev-kit build scripts import it), are no build input, alone or
        beside a change that runs the NPU tests, nor are the other scripts
        so named, package_plan.py (a comment in lin-build.yml) included. The
        pull request's own copy counts them, as before."""
        harness = ".github/script/npu_test/harness.py"
        for path in (".github/script/ci/ci_select.py", ".github/script/ci/ci_alert.py"):
            with self.subTest(path=path):
                self.assertEqual(changes.binary_files([path], judged=True), [])
                self.assertEqual(changes.binary_files([path]), [path])
                for files in ([path], [path, harness]):
                    self.assertEqual(self.judged(files)["build"], "false")
                    self.assertEqual(self.judged(files, judged=False)["build"], "true")
        own, judged = changes.build_closure(), changes.build_closure(judged=True)
        self.assertLess(judged, own)
        self.assertLessEqual({f".github/script/ci/{n}" for n in (
            "check_internal_refs.py", "ci_alert.py", "ci_select.py", "hipep_machines.py", "merge_reports.py",
            "mq_sweep.py", "msi_smoke.py", "oga_hipep_tests.ps1", "package_plan.py", "platform_hunks.py")},
            own - judged)
        # What a build workflow or action runs, and what a script it runs
        # imports, stays: devkit_stage.py (devkit_check.py imports it; the
        # staging action's description alone names it), the seconds
        # devkit_engine_shards.py and devkit_xclbin_plan.py read (changes.py
        # names them by their path), and what changes.py imports, the bench
        # selection included.
        for name in ("check_no_copyleft_libs.sh", "setup_windows_deps.ps1", "devkit_stage.py",
                     "devkit_engine_shards.py", "devkit_engine_seconds.json", "devkit_xclbin_plan.py",
                     "devkit_xclbin_seconds.json",
                     "devkit_check.py", "devkit_swap.py", "devkit_overlay.py", "devkit_rtp_lock.py",
                     "aie_image_hash.py", "devkit_bench_select.py"):
            path = f".github/script/ci/{name}"
            with self.subTest(stays=path):
                self.assertIn(path, judged)
                self.assertEqual(changes.binary_files([path], judged=True), [path])
                self.assertEqual(self.judged([path, harness])["build"], "true")
        self.assertIn(".github/script/ci/changes.py", judged)

    def test_a_build_runs_what_it_names_in_code(self):
        """Judged, a script/ci file is a build input when a build workflow or
        action runs it by its path, or a script so taken in, the deciding
        code included, imports it; not when only a comment or a description
        names it, or a docstring by its bare name. A module a build script
        imports that the checkout lacks (the pull request deletes it)
        counts, and a build workflow gone makes every CI file one. The pull
        request's own copy counts every file named."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            gh, ci = repo / ".github", repo / ".github/script/ci"
            for d in (gh / "workflows", gh / "actions/build", ci):
                d.mkdir(parents=True)
            for w in changes.BUILD_WORKFLOWS:
                (gh / "workflows" / w).write_text("jobs: {}\n", encoding="utf-8")
            (gh / "workflows/lin-build.yml").write_text(
                "# picks commented.py\njobs:\n  build:\n    steps:\n      - uses: ./.github/actions/build\n"
                "      - run: python3 .github/script/ci/runs.py\n", encoding="utf-8")
            (gh / "actions/build/action.yml").write_text(
                "description: after described.py\nruns:\n  steps:\n    - run: bash .github/script/ci/step.sh\n",
                encoding="utf-8")
            (ci / "runs.py").write_text('"""Names docstring.py."""\nimport changes\nimport imported\nimport deleted\n',
                                        encoding="utf-8")
            (ci / "changes.py").write_text('"""Names decider_doc.py."""\n# decider_comment.py\nimport bench\n',
                                           encoding="utf-8")
            for name in ("imported.py", "bench.py", "step.sh", "commented.py", "described.py", "docstring.py",
                         "decider_doc.py", "decider_comment.py"):
                (ci / name).write_text("x = 1\n", encoding="utf-8")
            files = [f".github/script/ci/{n}" for n in (
                "runs.py", "imported.py", "step.sh", "bench.py", "deleted.py", "commented.py", "described.py",
                "docstring.py", "decider_doc.py", "decider_comment.py")]
            changes.build_closure.cache_clear()
            try:
                self.assertEqual(changes.binary_files(files, repo, judged=True), files[:5])
                self.assertEqual(changes.binary_files(files, repo), files)
                self.assertIn(".github/script/ci/changes.py", changes.build_closure(repo, judged=True))
                self.assertEqual(changes.binary_files([".github/script/ci/changes.py"], repo, judged=True), [])
                (gh / "workflows/devkit-xclbins.yml").unlink()
                changes.build_closure.cache_clear()
                self.assertIsNone(changes.build_closure(repo, judged=True))
                self.assertEqual(changes.binary_files(files[5:], repo, judged=True), files[5:])
            finally:
                changes.build_closure.cache_clear()

    def test_no_build_reads_what_the_judged_walk_leaves_out(self):
        """The judged walk follows the paths a line that can run something
        names, and the first module of a .py file's import lines. A build
        script that ran, read or imported a script/ci file otherwise (by its
        bare name: HERE / "x.json", python3 x.py or python3 -m x in that
        directory; import json, x; inline Python in a workflow) would use a
        file the walk can leave out, and a change to that file would test
        main's packages. So every script/ci file a file of the judged
        closure names where it can run, read or import it (code_names: not
        in a comment, a description or a docstring) is in that closure, bar
        the deciding code, no judged build input wherever it stands
        (judged_walk_misses): devkit_engine_shards.py reads
        devkit_engine_seconds.json by its name, and devkit_xclbin_plan.py
        devkit_xclbin_seconds.json, which changes.py names by their
        paths."""
        root = changes.REPO_ROOT
        judged = changes.build_closure(judged=True)
        self.assertIsNotNone(judged)
        ci = root / ".github/script/ci"
        names = {p.name for p in ci.iterdir() if p.is_file()}
        for script, seconds in (("devkit_engine_shards.py", "devkit_engine_seconds.json"),
                                ("devkit_xclbin_plan.py", "devkit_xclbin_seconds.json")):
            self.assertIn(f".github/script/ci/{script}", judged)
            self.assertIn(seconds, code_names(ci / script, names))
            self.assertIn(f".github/script/ci/{seconds}", judged)
        self.assertEqual(judged_walk_misses(root), [],
                         "files of the judged build closure name these where they could run, read or import them, "
                         "by a name the judged walk (changes.runs_closure) does not follow: if a build does use one, "
                         "name it by its .github/script/ci/ path in a line of code, or in a .py file import it on a "
                         "line of its own, so the walk takes it in; if only a message shows the name, put it in a "
                         "comment or a docstring")
        # What code_names counts, and what it does not.
        with tempfile.TemporaryDirectory() as tmp:
            py, yml = Path(tmp) / "x.py", Path(tmp) / "x.yml"
            py.write_text('"""Names a.py; import a."""\n# b.py\n# import b\nimport json, f\nfrom g import x\n'
                          'SECONDS = HERE / "c.json"\n\n\n'
                          'def f():\n    """d.py, python3 -m d"""\n    run([sys.executable, "-m", "h"])\n'
                          '    run("python3 -m i", shell=True)\n    run(["python3", "-c", "import sys; import j"])\n'
                          '    return run(["python3", f"{HERE}/e.py"])\n', encoding="utf-8")
            yml.write_text("description: a.py, or python3 -m a\n# b.py\n# import b\nruns:\n  steps:\n"
                           "    - name: c.json\n      working-directory: .github/script/ci\n"
                           "      run: python3 e.py && python3 -m f\n"
                           "    - run: |\n        python3 - <<'PY'\n        import sys, g\n        from h import x\n"
                           "        PY\n", encoding="utf-8")
            some = {"a.py", "b.py", "c.json", "d.py", "e.py", "f.py", "g.py", "h.py", "i.py", "j.py"}
            self.assertEqual(code_names(py, some), {"c.json", "e.py", "f.py", "g.py", "h.py", "i.py", "j.py"})
            self.assertEqual(code_names(yml, some), {"c.json", "e.py", "f.py", "g.py", "h.py"})
        # A checkout whose build runs a script that imports a module after
        # the first of its import line, runs one with -m from script/ci and
        # imports one in inline Python: each is in the judged closure or a
        # miss; a script naming the reuse's code (DECIDERS) in a message is
        # no miss.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            gh, ci = repo / ".github", repo / ".github/script/ci"
            for d in (gh / "workflows", ci):
                d.mkdir(parents=True)
            for w in changes.BUILD_WORKFLOWS:
                (gh / "workflows" / w).write_text("jobs: {}\n", encoding="utf-8")
            (gh / "workflows/lin-build.yml").write_text(
                "jobs:\n  build:\n    steps:\n      - run: python3 .github/script/ci/runs.py\n"
                "      - run: python3 -m modrun\n        working-directory: .github/script/ci\n"
                "      - run: |\n          python3 - <<'PY'\n"
                "          import sys; sys.path.insert(0, '.github/script/ci')\n"
                "          import inlined\n          PY\n", encoding="utf-8")
            (ci / "runs.py").write_text('import json, helper\nHINT = "main\'s packages: reuse_main.py"\n',
                                        encoding="utf-8")
            for name in ("helper.py", "modrun.py", "inlined.py", "reuse_main.py"):
                (ci / name).write_text("x = 1\n", encoding="utf-8")
            changes.build_closure.cache_clear()
            try:
                closure, misses = changes.build_closure(repo, judged=True), judged_walk_misses(repo)
                for where, name in ((".github/script/ci/runs.py", "helper.py"),
                                    (".github/workflows/lin-build.yml", "modrun.py"),
                                    (".github/workflows/lin-build.yml", "inlined.py")):
                    with self.subTest(name=name):
                        self.assertTrue(f".github/script/ci/{name}" in closure or f"{where}: {name}" in misses,
                                        misses)
                self.assertIn("reuse_main.py", code_names(ci / "runs.py", {"reuse_main.py"}))
                self.assertNotIn(".github/script/ci/runs.py: reuse_main.py", misses)
            finally:
                changes.build_closure.cache_clear()

    def test_build_and_test_by_the_jobs_that_build(self):
        for old, new, build in (
                # A test job, changes, summary, a comment: main's packages.
                ("echo linux", "echo linux --fast", "false"),
                ("echo changes", "echo changes2", "false"),
                ("  summary:\n    runs-on: ubuntu-latest", "  summary:\n    runs-on: ubuntu-24.04", "false"),
                ("jobs:\n", "# a comment\njobs:\n", "false"),
                # A job that builds a package, what it passes the build, the lines every job reads.
                ("variants: XRT\n", "variants: XRT,HRX\n", "true"),
                ("    uses: ./.github/workflows/win-build.yml\n",
                 "    uses: ./.github/workflows/win-build.yml\n    permissions: {contents: read}\n", "true"),
                ("  contents: read\njobs:", "  contents: read\n  actions: read\njobs:", "true")):
            with self.subTest(new=new):
                head = BUILD_BAT.replace(old, new)
                self.assertNotEqual(head, BUILD_BAT)
                self.assertEqual(self.bat(head)["build"], build)
                # Its own copy: a build, whatever changed.
                self.assertEqual(self.bat(head, judged=False)["build"], "true")
        # A new job that builds a package.
        head = BUILD_BAT.replace("  summary:", "  build-lin-hrx-portable:\n    uses: ./.github/workflows/lin-build.yml\n"
                                               "  summary:")
        self.assertEqual(self.bat(head)["build"], "true")
        self.assertEqual(changes.build_bat_jobs(BUILD_BAT),
                         {"build-lin-xrt-portable", "build-win-xrt", "build-lin-extension-xrt"})
        # Unreadable: a build.
        self.assertEqual(self.judged([changes.BUILD_AND_TEST], None)["build"], "true")
        self.assertEqual(changes.bat_build_change(None), "the changed lines cannot be read")
        nothing = BUILD_BAT.replace("uses: ./.github/workflows/", "uses: ./.github/other/")
        git = FakeGit(base={changes.BUILD_AND_TEST: nothing}, head={changes.BUILD_AND_TEST: nothing})
        self.assertEqual(changes.bat_build_change(git), "no job builds a package")

    def test_everything_that_builds_still_builds(self):
        for path in (".github/workflows/lin-build.yml", ".github/workflows/win-build.yml",
                     ".github/workflows/model-extension-build.yml", ".github/actions/lin-build/action.yml",
                     ".github/actions/win-build/action.yml", ".github/actions/win-msi/action.yml",
                     ".github/script/ci/setup_windows_deps.ps1", "src/server/server.cpp", "src/CMakeLists.txt",
                     "third_party/curl/x.h", "debian/control", "src/wix/flm.wxs", "THIRD_PARTY_NOTICES.txt",
                     "flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "flm-dev-kit/FLM_Xclbin/MM/iron/mm_aie.py",
                     "src/lib/xrt/libqwen3_npu.so", "hrx-integration/hrx-release.env"):
            with self.subTest(path=path):
                self.assertEqual(self.judged([path])["build"], "true")

    def test_the_real_workflow(self):
        text = (changes.REPO_ROOT / changes.BUILD_AND_TEST).read_text(encoding="utf-8").replace("\r\n", "\n")
        jobs = changes.build_bat_jobs(text)
        self.assertLessEqual({"build-lin-xrt-portable", "build-lin-hrx-portable", "build-win-xrt", "build-win-hrx",
                              "msi-win-xrt", "build-lin-source-portable", "build-win-source",
                              "build-lin-xrt-deb", "build-lin-extension-xrt", "build-win-extension-hrx"}, jobs)
        self.assertEqual(jobs & {"changes", "summary", "devkit-engines", "devkit-stage", "test-win-xrt"}, set())
        for job, want in (("test-win-xrt", None), ("summary", None), ("changes", None),
                          ("build-win-hrx", "job build-win-hrx changed")):
            head = text.replace(f"\n  {job}:\n", f"\n  {job}:\n    continue-on-error: true\n", 1)
            git = FakeGit(base={changes.BUILD_AND_TEST: text}, head={changes.BUILD_AND_TEST: head})
            with self.subTest(job=job):
                self.assertEqual(changes.bat_build_change(git), want)
                d = changes.decide([changes.BUILD_AND_TEST], git, judged=True)
                d.pull_request = True
                self.assertEqual(d.builds(), want is not None)

    def test_the_cli(self):
        args = ("--files", ".github/script/ci/changes.py", "--event", "pull_request")
        self.assertEqual(cli(*args, "--build-judge")["build"], "false")
        self.assertEqual(cli(*args)["build"], "true")

    def test_mains_copy_runs_on_its_own(self):
        # As the changes job runs it: a copy of .github/script/ci (git
        # archive origin/main), with python3 -I, judging the checkout.
        with tempfile.TemporaryDirectory() as tmp:
            judge = Path(tmp) / ".github/script/ci"
            shutil.copytree(HERE, judge, ignore=shutil.ignore_patterns("test_*", "fixtures", "__pycache__"))
            res = subprocess.run([sys.executable, "-I", str(judge / "changes.py"), "--repo", str(changes.REPO_ROOT),
                                  "--files", ".github/script/ci/reuse_main.py", "--event", "pull_request",
                                  "--build-judge"],
                                 cwd=tmp, capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("build=false", res.stdout.splitlines())


class ApiModules(unittest.TestCase):
    """api_modules: the API test modules a change adds or edits, whose every
    case but the manual ones the api suite runs on its pull request."""

    def test_changed_modules(self):
        out = cli("--files", "src/test/openai_api_test/test_errors.py",
                  "src/test/openai_api_test/test_connections.py", "src/test/openai_api_test/flm_api.py",
                  "src/test/openai_api_test/run_all.py", "src/test/openai_api_test/README.md",
                  "src/test/openai_usage/test_usage_contract.py", "src/server/server.cpp")
        self.assertEqual(out["api_modules"], "openai_usage,test_connections,test_errors")
        self.assertIn("API test module(s) openai_usage, test_connections, test_errors changed",
                      " ".join(changes.decide(["src/test/openai_api_test/test_errors.py",
                                               "src/test/openai_api_test/test_connections.py",
                                               "src/test/openai_usage/test_usage_contract.py"]).reasons))

    def test_none(self):
        for files in (("src/server/server.cpp",), ("src/test/openai_api_test/flm_api.py",),
                      ("src/test/openai_api_test/sub/test_x.py",), ("src/test/test_x.py",)):
            with self.subTest(files=files):
                self.assertEqual(cli("--files", *files)["api_modules"], "")
        self.assertEqual(changes.decide(None).api_modules, [])
        self.assertEqual(cli("--files")["api_modules"], "")
        out = cli("--files", "src/test/openai_api_test/test_errors.py", "--swap-verified", "true")
        self.assertEqual(out["api_modules"], "")


# A checkout whose shared wiring knows four model families: alpha; gpufam,
# which also has an oga-hipep entry; speech, behind FLM_NO_AUDIO; gemma4e,
# whose engine the models-from-source build defines (src/detail); and newm,
# whose catalog entry, engine, frontend header and timings are in but whose
# registrations and link line are not: what ModelWiring's pull requests add.
# Beside them, the dev-kit engine and kernel build timings, a dev-kit CI
# script and an API test module.
WIRING_FRONTENDS = """/// \\file builtin_frontends.cpp
#include "AutoModel/model_frontend.hpp"

#include "AutoModel/modeling_alpha.hpp"
#include "AutoModel/modeling_gpufam.hpp"
#ifndef FLM_NO_AUDIO
#include "AutoModel/modeling_speech.hpp"
#endif

#include "AutoEmbeddingModel/modeling_gemma_embedding.hpp"

namespace flm::frontend {
namespace {

template <class Frontend>
void Register(FrontendRegistry& registry, const char* family) {
    registry.register_frontend(family, [](void* device) { return own(device); });
}

}  // namespace

void register_builtin_frontends(FrontendRegistry& registry) {
    registry.register_embedding("embed-gemma", [](void* device) {
        return std::make_unique<Gemma_Embedding>(static_cast<flm_rt::device*>(device));
    });
    Register<Alpha>(registry, "alpha");
    Register<Gpu>(registry, "gpufam");   // its oga-hipep entry too
#ifndef FLM_NO_AUDIO
    Register<Speech>(registry, "speech");
#endif
}

}  // namespace flm::frontend
"""
WIRING_BACKENDS = """/// \\file builtin_backends.cpp
#include "AutoModel/flm_backend.hpp"
#include "models/alpha/flm/aie2p/alpha_npu.hpp"
#include "models/gpufam/flm/aie2p/gpufam_npu.hpp"
#ifndef FLM_NO_AUDIO
#include "models/speech/flm/aie2p/speech_npu.hpp"
#endif
#if defined(FLM_ENABLE_OGA_HIPEP)
#include "oga/oga_hipep_backend.hpp"
#endif

namespace flm::backend {
namespace {

template <class Engine>
void RegisterFlm(BackendRegistry& registry, const char* family) {
    registry.register_backend(family, kFlmBackendId, flm_factory<Engine>());
}

}  // namespace

void register_builtin_backends(BackendRegistry& registry) {
    RegisterFlm<alpha_npu>(registry, "alpha");
    RegisterFlm<gpufam_npu>(registry, "gpufam");
#ifndef FLM_NO_AUDIO
    RegisterFlm<speech_npu>(registry, "speech");
#endif
#if defined(FLM_ENABLE_OGA_HIPEP)
    registry.register_backend("gpufam", flm::backend::kOgaHipepBackendId,
                              flm::oga::hipep_factory(),
                              flm::oga::hipep_traits());
#endif
}

}  // namespace flm::backend
"""
WIRING_CMAKE = """cmake_minimum_required(VERSION 3.22)
# Defines gemma4e_npu, which the link list below resolves to.
if(FLM_BUILD_GEMMA4E)
    add_subdirectory(detail)
endif()
target_compile_definitions(flm PRIVATE __FLM_VERSION__=\\\\"${FLM_VERSION}\\\\")

set(FLM_ENGINE_LINK_LIBS
    q4_npu_eXpress
    alpha_npu
    gpufam_npu
)

list(APPEND FLM_ENGINE_LINK_LIBS gemma4e_npu)  # the source build's own when it builds one

list(APPEND FLM_ENGINE_LINK_LIBS
    speech_npu
)

if(NOT FLM_ENABLE_AUDIO)
    list(REMOVE_ITEM FLM_ENGINE_LINK_LIBS speech_npu)
endif()
install(CODE "message(STATUS \\\\"list(APPEND FLM_ENGINE_LINK_LIBS x)\\\\")")
target_link_libraries(flm PUBLIC ${FLM_ENGINE_LINK_LIBS})
"""
WIRING_SECONDS = {"_doc": "Measured build seconds of the dev-kit engine units.",
                  "lin-xrt": {"setup": 54, "tail": 5, "units": {"alpha_npu": 9, "dequant": 4, "newm_npu": 12}},
                  "win-xrt": {"setup": 90, "tail": 7, "units": {"alpha_npu": 20, "dequant": 6, "newm_npu": 30}}}
WIRING_XCLBIN_SECONDS = {"_doc": "Measured seconds of the dev kit's kernel builds.", "default": 25,
                         "shared": {"Fam": 200}, "builds": {"xclbins-Alpha_decoding": 30, "xclbins-Fam_a_X": 4}}
WIRING_CLASH = '''#!/usr/bin/env python3
"""Fails when two engine libraries define the same symbol."""
import sys

# The symbols every engine compiles from one header.
ALLOWED_PREFIXES = {
    "flm::npu::ert_failure_detail",
}


def main() -> int:
    return 0 if ALLOWED_PREFIXES else 1


if __name__ == "__main__":
    sys.exit(main())
'''
WIRING_API_TEST = '''"""Alpha's API cases."""


def test_alpha(client):
    # the reply has a body
    assert client.get("/v1/models")
'''


def wiring_files() -> dict:
    """ModelWiring's base checkout: repository path -> text."""
    def entry(name: str, family: str, **extra) -> dict:
        return {"name": name, "details": {"family": family}, **extra}

    catalog = {"model_path": "models", "models": {
        "alpha": {"a": entry("Alpha-NPU2", "alpha")}, "gpufam": {"a": entry("Gpu-NPU2", "gpufam")},
        "gpufam-oga-hipep": {"a": entry("Gpu-OGA", "gpufam", size=1)},
        "speech": {"a": entry("Speech-NPU2", "speech")}, "gemma4e": {"a": entry("Gemma4e-NPU2", "gemma4e")},
        "newm": {"a": entry("NewM-NPU2", "newm")}}}
    engines = {"shared": ["q4nx"], "engines": {
        f"{name}_npu": {"families": [name], "models": [f"{name}:a"], "uses": []}
        for name in ("alpha", "gpufam", "speech", "gemma4e", "newm")}}
    files = {changes.MODEL_LIST: json.dumps(catalog, indent=1), changes.DEVKIT_ENGINES: json.dumps(engines, indent=1),
             changes.BUILTIN_FRONTENDS: WIRING_FRONTENDS, changes.BUILTIN_BACKENDS: WIRING_BACKENDS,
             changes.PRODUCT_CMAKE: WIRING_CMAKE,
             "src/detail/CMakeLists.txt": "add_library(gemma4e_npu SHARED ${GEMMA4E_SOURCES})\n",
             changes.ENGINE_SECONDS: json.dumps(WIRING_SECONDS, indent=2),
             changes.XCLBIN_SECONDS: json.dumps(WIRING_XCLBIN_SECONDS, indent=2),
             ".github/script/ci/devkit_symbol_clash.py": WIRING_CLASH,
             "src/test/openai_api_test/test_alpha.py": WIRING_API_TEST}
    for name, cls in (("alpha", "Alpha"), ("gpufam", "Gpu"), ("speech", "Speech"), ("newm", "NewM")):
        files[changes.FRONTEND_HEADER.format(name)] = f"class {cls} : public AutoModel {{\n}};\n"
    return files


class WiringRepo:
    """A throwaway repository holding wiring_files() at its base commit,
    whose head commit each test edits (ModelWiring; test_select.py's
    agreement test reuses it)."""

    def __init__(self, root: Path):
        self.root = root
        self.git("init", "-q")
        for rel, text in wiring_files().items():
            self.write(rel, text)
        self.base = self.commit()

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def edit(self, rel: str, old: str, new: str) -> None:
        """Replaces old (which must be there once) with new in rel."""
        text = (self.root / rel).read_text(encoding="utf-8")
        assert text.count(old) == 1, (rel, old)
        self.write(rel, text.replace(old, new))

    def commit(self) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "c")
        return self.git("rev-parse", "HEAD")

    def reset(self) -> None:
        """Back to the base commit, for the next head."""
        self.git("reset", "-q", "--hard", self.base)

    def inputs(self) -> tuple:
        """(Git for base...head, the head catalog's text, its engines.json)."""
        git = changes.Git(self.root, self.base, self.commit())
        return git, git.show("head", changes.MODEL_LIST), changes.DevkitEngines.parse(
            git.show("head", changes.DEVKIT_ENGINES))


class ModelWiring(unittest.TestCase):
    """On a pull request, a new model's lines in the shared registries and
    the engine link list reach its families alone (model_wiring), and
    comment-only Python and dev-kit build timings are no change
    (drop_unchanged); anything else in those files, no git, and every other
    event decide by the path, as before. A real repository: both rules read
    the two sides from git."""

    FRONTENDS, BACKENDS, CMAKE = changes.BUILTIN_FRONTENDS, changes.BUILTIN_BACKENDS, changes.PRODUCT_CMAKE
    CLASH = ".github/script/ci/devkit_symbol_clash.py"
    API_TEST = "src/test/openai_api_test/test_alpha.py"
    # A merge queue entry reads the change as its pull request does
    # (changes.py main, Decision.pr_selection); every other event by the path.
    PR_EVENTS = ("pull_request", "merge_group")
    EVENTS = ("push", "schedule", "workflow_dispatch", "")
    # The outputs that tell a family's change from code no family owns.
    KEYS = ("families", "one_model_families", "suites", "hipep", "hipep_families", "source", "families_only",
            "panel", "run_tests", "devkit", "devkit_areas", "devkit_engines", "deb", "build", "api_modules")

    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        self.repo = WiringRepo(root)

    def decide(self, *files: str) -> changes.Decision:
        """A pull request's decision for files changed between the base and
        the head as it stands."""
        git, catalog_text, engines = self.repo.inputs()
        return changes.decide(list(files), git, catalog_text, engines, frozenset(), self.repo.root,
                              pull_request=True)

    def outs(self, *files: str) -> dict:
        """event -> the outputs (KEYS) changes.py main gives on that event for
        files changed between the base and the head as it stands: a pull
        request's and its merge queue entry's decision, which agree on every
        output but build (only a pull request may test main's packages), and
        every other event's."""
        git, catalog_text, engines = self.repo.inputs()
        out = {}
        for pull_request in (True, False):
            d = changes.decide(list(files), git, catalog_text, engines, frozenset(), self.repo.root,
                               pull_request=pull_request)
            for event in self.PR_EVENTS if pull_request else self.EVENTS:
                d.pull_request, d.merge_group, d.push = (event == "pull_request", event == "merge_group",
                                                         event == "push")
                outputs = d.outputs()
                out[event] = {k: outputs[k] for k in self.KEYS}
        pr, mq = out["pull_request"], out["merge_group"]
        self.assertEqual([k for k in pr if pr[k] != mq[k]], ["build"] if pr["build"] == "false" else [])
        return out

    def out(self, *files: str) -> dict:
        """A pull request's outputs (KEYS)."""
        outputs = self.decide(*files).outputs()
        return {k: outputs[k] for k in self.KEYS}

    def assert_by_path(self, *files: str) -> None:
        """Every event, the pull request's too, decides files by their paths:
        shared code (every suite, the server panel, Test Windows HIPEP)."""
        for event, out in self.outs(*files).items():
            with self.subTest(files=files, event=event):
                self.assertEqual((out["suites"], out["hipep"], out["families_only"], out["families"],
                                  out["one_model_families"]), ("all", "true", "false", "", ""))
                self.assertEqual(out["panel"], "server" if event in self.PR_EVENTS else "")

    def add_newm(self) -> None:
        """newm's registrations and #includes, as its pull request adds them."""
        self.repo.edit(self.FRONTENDS, '#include "AutoModel/modeling_gpufam.hpp"\n',
                       '#include "AutoModel/modeling_gpufam.hpp"\n#include "AutoModel/modeling_newm.hpp"\n')
        self.repo.edit(self.FRONTENDS, '    Register<Alpha>(registry, "alpha");\n',
                       '    Register<Alpha>(registry, "alpha");\n    Register<NewM>(registry, "newm");\n')
        self.repo.edit(self.BACKENDS, '#include "models/gpufam/flm/aie2p/gpufam_npu.hpp"\n',
                       '#include "models/gpufam/flm/aie2p/gpufam_npu.hpp"\n'
                       '#include "models/newm/flm/aie2p/newm_npu.hpp"\n')
        self.repo.edit(self.BACKENDS, '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n',
                       '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n'
                       '    RegisterFlm<newm_npu>(registry, "newm");\n')

    def test_a_new_models_registrations_reach_its_family_alone(self):
        self.add_newm()
        # The backend registry's family is its engine's, the frontend
        # registry's its frontend's: one model of it either way.
        for files, fams, one in (((self.FRONTENDS,), "", "newm"), ((self.BACKENDS,), "", "newm"),
                                 ((self.FRONTENDS, self.BACKENDS), "", "newm")):
            with self.subTest(files=files):
                d = self.decide(*files)
                out = d.outputs()
                self.assertEqual((out["families"], out["one_model_families"], out["suites"], out["families_only"],
                                  out["panel"], out["hipep"], out["source"]),
                                 (fams, one, "chat,prefix_cache,api", "true", "", "false", "false"))
                self.assertIn(f"{files[0]}: only a model's wiring changed (registrations and #includes: +#include ",
                              "\n".join(d.reasons))
        # Every other event, the merge queue's too, decides the registries by their path: code no
        # family owns, no family in full or one model each.
        for event, out in self.outs(self.FRONTENDS, self.BACKENDS).items():
            if event not in self.PR_EVENTS:
                with self.subTest(event=event):
                    self.assertEqual((out["families"], out["one_model_families"], out["suites"], out["hipep"],
                                      out["families_only"], out["panel"]), ("", "", "all", "true", "false", ""))

    def test_a_family_with_an_oga_hipep_entry_keeps_test_windows_hipep(self):
        # Its oga-hipep registration gains a feature: gpufam, as its engine's (one model), and
        # its smallest oga-hipep model beside the smoke model.
        self.repo.edit(self.BACKENDS, "flm::oga::hipep_traits());",
                       "flm::oga::hipep_traits(flm::backend::BackendFeature::kChatBatch));")
        out = self.decide(self.BACKENDS).outputs()
        self.assertEqual((out["one_model_families"], out["hipep"], out["hipep_families"], out["hipep_smoke"],
                          out["families_only"], out["panel"]),
                         ("gpufam", "true", "gpufam", f"{changes.HIPEP_SMOKE_MODEL},gpufam-oga-hipep:a", "true", ""))

    def test_registries_fail_closed(self):
        for why, path, old, new in (
                ("a family that is no string", self.BACKENDS, '    RegisterFlm<alpha_npu>(registry, "alpha");\n',
                 '    RegisterFlm<alpha_npu>(registry, "alpha");\n    RegisterFlm<newm_npu>(registry, kNewm);\n'),
                ("another registry call", self.BACKENDS, '    RegisterFlm<alpha_npu>(registry, "alpha");\n',
                 '    RegisterFlm<alpha_npu>(registry, "alpha");\n    RegisterAll(registry);\n'),
                ("lines that stay reordered", self.FRONTENDS,
                 '    Register<Alpha>(registry, "alpha");\n'
                 '    Register<Gpu>(registry, "gpufam");   // its oga-hipep entry too\n',
                 '    Register<Gpu>(registry, "gpufam");\n    Register<Alpha>(registry, "alpha");\n'),
                ("an #include no family is found for", self.FRONTENDS, '#include "AutoModel/model_frontend.hpp"\n',
                 '#include "AutoModel/model_frontend.hpp"\n#include "AutoModel/model_helpers.hpp"\n'),
                ("code besides the registrations", self.FRONTENDS, "return own(device);", "return own(device, 1);"),
                ("the body of a brace-less if", self.BACKENDS, '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n',
                 '    if (gpu()) RegisterFlm<gpufam_npu>(registry, "gpufam");\n'),
                ("a new conditional block", self.FRONTENDS, '    Register<Alpha>(registry, "alpha");\n',
                 '    Register<Alpha>(registry, "alpha");\n#ifdef FLM_NEWM\n    Register<NewM>(registry, "newm");\n'
                 '#endif\n')):
            with self.subTest(why=why):
                self.repo.edit(path, old, new)
                self.assert_by_path(path)
                self.assertIn(f"{path}: not only a model's wiring (", "\n".join(self.decide(path).reasons))
                self.repo.reset()

    def test_wiring_that_reaches_no_listed_family_is_decided_by_its_path(self):
        # Comments alone, or the line of a family no catalog entry has, reach
        # nothing a run could test: the path decides, as before, not every
        # suite with no panel.
        for why, path, old, new in (
                ("a comment", self.BACKENDS, "    RegisterFlm<alpha_npu>", "    // alpha first\n    RegisterFlm<alpha_npu>"),
                ("a comment in the link list", self.CMAKE, "    alpha_npu\n", "    alpha_npu  # the first engine\n"),
                ("an unlisted family", self.FRONTENDS, '    Register<Alpha>(registry, "alpha");\n',
                 '    Register<Alpha>(registry, "alpha");\n    Register<Alpha>(registry, "ghost");\n')):
            with self.subTest(why=why):
                self.repo.edit(path, old, new)
                self.assert_by_path(path)
                self.assertIn("which reaches no family the head catalog lists): decided by its path",
                              "\n".join(self.decide(path).reasons))
                self.repo.reset()

    def test_registry_lines_read_two_ways_fail_closed(self):
        # A // comment that ends in a backslash and then spaces takes the next
        # line on GCC and Clang, not on an older MSVC; a registry call inside
        # a registration's arguments registers a family unseen.
        for why, path, old, new in (
                ("a backslash and then spaces", self.FRONTENDS, '    Register<Alpha>(registry, "alpha");\n',
                 '    Register<Alpha>(registry, "alpha");   // see docs\\  \n'),
                ("a registry call in the arguments", self.BACKENDS, "flm::oga::hipep_factory(),",
                 '(registry.replace_backend("alpha", kFlmBackendId, flm::oga::hipep_factory()), '
                 "flm::oga::hipep_factory()),"),
                ("a registration in a lambda", self.FRONTENDS, "return std::make_unique<Gemma_Embedding>(",
                 'Register<Alpha>(registry, "gpufam"); return std::make_unique<Gemma_Embedding>('),
                ("a NUL byte", self.FRONTENDS, "// its oga-hipep entry too", "// its oga-hipep entry\0 too")):
            with self.subTest(why=why):
                self.repo.edit(path, old, new)
                self.assert_by_path(path)
                self.assertIn(f"{path}: not only a model's wiring (", "\n".join(self.decide(path).reasons))
                self.repo.reset()
        # A backslash right before the newline takes the next line on every
        # compiler: that registration is gone, so its family counts.
        self.repo.edit(self.FRONTENDS, '    Register<Alpha>(registry, "alpha");\n',
                       '    Register<Alpha>(registry, "alpha");   // see docs\\\n')
        self.assertEqual(self.out(self.FRONTENDS)["one_model_families"], "gpufam")
        self.assertEqual(changes.link_list_items(WIRING_CMAKE + "\0x\n"), (None, "a NUL byte"))

    def test_lines_moved_into_another_block(self):
        # The same lines in another order, one moved into the #ifndef block:
        # which registration wins can depend on it.
        self.repo.edit(self.BACKENDS, '    RegisterFlm<alpha_npu>(registry, "alpha");\n', "")
        self.repo.edit(self.BACKENDS, '#ifndef FLM_NO_AUDIO\n    RegisterFlm<speech_npu>',
                       '#ifndef FLM_NO_AUDIO\n    RegisterFlm<alpha_npu>(registry, "alpha");\n    RegisterFlm<speech_npu>')
        self.assert_by_path(self.BACKENDS)
        self.assertIn("(the same lines in another order)", "\n".join(self.decide(self.BACKENDS).reasons))
        # Beside a new line, the moved one reads as removed and added: its family counts too.
        self.repo.edit(self.BACKENDS, '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n',
                       '    RegisterFlm<gpufam_npu>(registry, "gpufam");\n    RegisterFlm<newm_npu>(registry, "newm");\n')
        out = self.out(self.BACKENDS)
        self.assertEqual((out["one_model_families"], out["families_only"], out["panel"]), ("alpha,newm", "true", ""))

    def test_a_registration_with_more_string_arguments(self):
        # The aie4 dev kit's RegisterFlm<engine>(registry, "family", "library").
        self.repo.edit(self.BACKENDS, 'RegisterFlm<alpha_npu>(registry, "alpha");',
                       'RegisterFlm<alpha_npu>(registry, "alpha", "alpha_npu_aie4");')
        out = self.out(self.BACKENDS)
        self.assertEqual((out["one_model_families"], out["families_only"], out["panel"]), ("alpha", "true", ""))
        self.assertEqual(changes.registry_items(WIRING_BACKENDS.replace(
            '(registry, "alpha");', '(registry, "alpha", kAie4);'))[0], None)

    def add_speech_engine(self) -> None:
        """A speech engine (qwen3_asr_npu, ASR_ONLY) serving r2t2 in the head's
        engines.json and catalog, which its pull request wires in."""
        engines = json.loads((self.repo.root / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        engines["engines"]["qwen3_asr_npu"] = {"families": ["r2t2"], "models": ["r2t2:a"], "uses": []}
        self.repo.write(changes.DEVKIT_ENGINES, json.dumps(engines, indent=1))
        catalog = json.loads((self.repo.root / changes.MODEL_LIST).read_text(encoding="utf-8"))
        catalog["models"]["r2t2"] = {"a": {"name": "R2T2-NPU2", "details": {"family": "r2t2"}}}
        self.repo.write(changes.MODEL_LIST, json.dumps(catalog, indent=1))

    def test_wiring_of_a_family_speech_code_serves(self):
        self.add_speech_engine()
        self.repo.edit(self.BACKENDS, '    RegisterFlm<speech_npu>(registry, "speech");\n',
                       '    RegisterFlm<speech_npu>(registry, "speech");\n'
                       '    RegisterFlm<qwen3_asr_npu>(registry, "r2t2");\n')
        self.repo.edit(self.CMAKE, "    speech_npu\n)", "    speech_npu\n    qwen3_asr_npu\n)")
        for files in ((self.BACKENDS,), (self.CMAKE,), (self.BACKENDS, self.CMAKE)):
            with self.subTest(files=files):
                d = self.decide(*files)
                out = d.outputs()
                # As an ASR_ONLY file of the engine's: the whole ASR set and the
                # server panel, the change unconfined; still no every suite or HIPEP.
                self.assertEqual((out["one_model_families"], out["asr_full"], out["suites"], out["panel"],
                                  out["families_only"], out["hipep"]),
                                 ("r2t2", "true", "asr", "server", "false", "false"))
                # the CMake line names every family of the engine, the registry line its own
                self.assertRegex(d.unconfined, r"wires the speech code of (qwen3-asr, )?r2t2,")
                # As speech code (UNCONFINE_KINDS), so never the stand-in panel.
                self.assertEqual((d.unconfined_kinds, d.model_panel()), ({"speech"}, False))
        for event, out in self.outs(self.BACKENDS).items():
            if event not in self.PR_EVENTS:
                with self.subTest(event=event):
                    self.assertEqual((out["families"], out["suites"], out["hipep"]), ("", "all", "true"))

    def test_a_speech_familys_wiring_that_fails_closed(self):
        """A speech family's registration in an #ifndef FLM_NO_AUDIO block of
        its own does not read as wiring (a new conditional block): the
        registry's path decides it, code no family owns, beside the family
        the catalog entry or the engines.json row touches. Speech code serves
        that family, so the registry may be its wiring, and counts as speech
        code too (add_unread_wiring): the server panel and the whole ASR set,
        as the wiring read gives (test_wiring_of_a_family_speech_code_serves),
        not the stand-in, whose asr suites run no fixed model. Beside a family
        no speech code serves, a registry that fails closed runs the stand-in
        (test_the_stand_in_panel_beside_a_models_wiring), and every other
        event keeps the path's rules alone."""
        self.add_speech_engine()
        self.repo.edit(self.BACKENDS, '    RegisterFlm<speech_npu>(registry, "speech");\n#endif\n',
                       '    RegisterFlm<speech_npu>(registry, "speech");\n#endif\n'
                       '#ifndef FLM_NO_AUDIO\n    RegisterFlm<qwen3_asr_npu>(registry, "r2t2");\n#endif\n')
        for touched in (changes.MODEL_LIST, changes.DEVKIT_ENGINES):
            with self.subTest(touched=touched):
                d = self.decide(self.BACKENDS, touched)
                out = d.outputs()
                self.assertIn("r2t2", set(out["families"].split(",")) | set(out["devkit_families"].split(",")))
                self.assertEqual((out["asr_full"], out["panel"], out["families_only"], out["suites"]),
                                 ("true", "server", "false", "all"))
                self.assertEqual((d.unconfined_kinds, d.model_panel(), d.unconfined),
                                 ({"shared", "speech"}, False, f"{self.BACKENDS} belongs to no model family"))
                self.assertIn(f"{self.BACKENDS}: not read as a model's wiring, beside r2t2, which speech code serves",
                              "\n".join(d.reasons))
        # Without a touched speech family the path's rules alone: no family, so the server panel.
        d = self.decide(self.BACKENDS)
        self.assertEqual((d.unconfined_kinds, d.asr_full, d.panel()), ({"shared"}, False, "server"))
        # Every other event decides the registry by its path alone.
        git, catalog_text, engines = self.repo.inputs()
        d = changes.decide([self.BACKENDS, changes.MODEL_LIST], git, catalog_text, engines, frozenset(),
                           self.repo.root, pull_request=False)
        self.assertEqual((d.unconfined_kinds, d.asr_full), ({"shared"}, False))
        self.assertNotIn("not read as a model's wiring", "\n".join(d.reasons))

    def test_the_stand_in_panel_beside_a_models_wiring(self):
        """Decision.model_panel: a model's wiring unconfines nothing, so its
        families stand beside code no family owns (minja.hpp, the Jinja
        engine) as their own files' would, and the pull request runs the
        stand-in panel (model); the HTTP plumbing keeps its panel (http
        alone, server beside other such code). A registry edit model_wiring
        does not read as wiring keeps its path's rule, code no family owns,
        so beside a family the change touches it runs the stand-in too. A
        speech family's wiring unconfines as speech code: the server panel.
        Every other event keeps the whole tier."""
        minja, guard = "src/include/minja/minja.hpp", "src/server/http_guard.hpp"
        self.repo.write(minja, "// The Jinja engine every chat template goes through.\n")
        self.repo.write(guard, "// Request checks the HTTP server applies before a handler runs.\n")
        self.add_newm()
        for shared, panel in (((minja,), "model"), ((guard,), "http"), ((guard, minja), "server")):
            with self.subTest(shared=shared):
                d = self.decide(self.FRONTENDS, self.BACKENDS, *shared)
                out = d.outputs()
                self.assertEqual((out["one_model_families"], out["panel"], out["families_only"], out["suites"]),
                                 ("newm", panel, "false", "all"))
                self.assertEqual(d.unconfined_kinds, {"shared"})
                self.assertEqual(d.unconfined, f"{shared[0]} belongs to no model family")
        for shared, panel in (((minja,), "model"), ((guard,), "http"), ((guard, minja), "server")):
            for event, out in self.outs(self.FRONTENDS, self.BACKENDS, *shared).items():
                with self.subTest(shared=shared, event=event):
                    self.assertEqual((out["panel"], out["families_only"], out["suites"]),
                                     (panel if event in self.PR_EVENTS else "", "false", "all"))
        # The frontend registry's other code changed too: its path decides it, code no family owns
        # beside the backend registry's newm.
        self.repo.edit(self.FRONTENDS, "return own(device);", "return own(device, 1);")
        d = self.decide(self.FRONTENDS, self.BACKENDS)
        self.assertEqual((d.outputs()["one_model_families"], d.panel(), d.unconfined_kinds, d.unconfined),
                         ("newm", "model", {"shared"}, f"{self.FRONTENDS} belongs to no model family"))
        # A speech family's wiring beside minja.hpp: speech code, the server panel.
        self.repo.reset()
        self.add_speech_engine()
        self.repo.write(minja, "// The Jinja engine every chat template goes through.\n")
        self.repo.edit(self.BACKENDS, '    RegisterFlm<speech_npu>(registry, "speech");\n',
                       '    RegisterFlm<speech_npu>(registry, "speech");\n'
                       '    RegisterFlm<qwen3_asr_npu>(registry, "r2t2");\n')
        d = self.decide(self.BACKENDS, minja)
        self.assertEqual((d.outputs()["one_model_families"], d.asr_full, d.panel(), d.unconfined_kinds),
                         ("r2t2", True, "server", {"speech", "shared"}))

    def test_a_library_the_models_from_source_packages_link_against_their_own(self):
        # gemma4e_flash compiles the code of gemma4e_npu, which the
        # models-from-source build builds: those packages link it against it.
        engines = json.loads((self.repo.root / changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        engines["engines"]["gemma4e_flash"] = {"families": ["gemma4e-flash"], "models": [], "uses": ["gemma4e_npu"]}
        self.repo.write(changes.DEVKIT_ENGINES, json.dumps(engines, indent=1))
        catalog = json.loads((self.repo.root / changes.MODEL_LIST).read_text(encoding="utf-8"))
        catalog["models"]["gemma4e-flash"] = {"a": {"name": "Gemma4e-Flash-NPU2", "details": {"family": "gemma4e-flash"}}}
        self.repo.write(changes.MODEL_LIST, json.dumps(catalog, indent=1))
        self.repo.edit(self.CMAKE, "list(APPEND FLM_ENGINE_LINK_LIBS gemma4e_npu)",
                       "list(APPEND FLM_ENGINE_LINK_LIBS gemma4e_npu)\nlist(APPEND FLM_ENGINE_LINK_LIBS gemma4e_flash)")
        out = self.out(self.CMAKE)
        self.assertEqual((out["one_model_families"], out["source"], out["families_only"]),
                         ("gemma4e-flash", "true", "true"))
        # One whose code the built library compiles, too.
        self.repo.reset()
        engines["engines"] = {**json.loads(wiring_files()[changes.DEVKIT_ENGINES])["engines"]}
        engines["engines"]["gemma4e_npu"]["uses"] = ["alpha_npu"]
        self.repo.write(changes.DEVKIT_ENGINES, json.dumps(engines, indent=1))
        self.repo.edit(self.CMAKE, "    alpha_npu\n", "")
        out = self.out(self.CMAKE)
        self.assertEqual((out["one_model_families"], out["source"]), ("alpha", "true"))
        self.assertEqual(changes.source_build_reach(None, frozenset({"gemma4e_npu"})), None)

    def test_the_engine_link_list(self):
        for where, old, new in (
                ("in a block", "    gpufam_npu\n)\n", "    gpufam_npu\n    newm_npu\n)\n"),
                ("a statement beside the others", "list(APPEND FLM_ENGINE_LINK_LIBS gemma4e_npu)",
                 "list(APPEND FLM_ENGINE_LINK_LIBS gemma4e_npu)\nlist(APPEND FLM_ENGINE_LINK_LIBS newm_npu)")):
            with self.subTest(where=where):
                self.repo.edit(self.CMAKE, old, new)
                d = self.decide(self.CMAKE)
                out = d.outputs()
                # Still a build and .deb input; no models-from-source, Test Windows HIPEP or every suite.
                self.assertEqual((out["one_model_families"], out["suites"], out["source"], out["hipep"], out["deb"],
                                  out["build"], out["families_only"], out["panel"]),
                                 ("newm", "chat,prefix_cache,api", "false", "false", "true", "true", "true", ""))
                self.assertIn(f"{self.CMAKE}: only a model's wiring changed (engine link list: +newm_npu)",
                              "\n".join(d.reasons))
                for event, out in self.outs(self.CMAKE).items():
                    if event not in self.PR_EVENTS:
                        self.assertEqual((out["families"], out["suites"], out["source"], out["hipep"], out["deb"]),
                                         ("", "all", "true", "true", "true"), event)
                self.repo.reset()
        # A library the models-from-source build defines (src/detail: add_library) still runs those jobs.
        self.repo.edit(self.CMAKE, "list(APPEND FLM_ENGINE_LINK_LIBS gemma4e_npu)", "")
        out = self.out(self.CMAKE)
        self.assertEqual((out["one_model_families"], out["source"], out["families_only"]), ("gemma4e", "true", "true"))
        self.repo.reset()
        # A family with an oga-hipep entry keeps Test Windows HIPEP.
        self.repo.edit(self.CMAKE, "    gpufam_npu\n", "")
        out = self.out(self.CMAKE)
        self.assertEqual((out["one_model_families"], out["hipep"], out["hipep_families"], out["panel"]),
                         ("gpufam", "true", "gpufam", ""))

    def test_the_engine_link_list_fails_closed(self):
        for why, old, new in (
                ("a library no engine is", "    gpufam_npu\n)", "    gpufam_npu\n    mystery_npu\n)"),
                ("a shared library", "    q4_npu_eXpress\n", ""),
                ("another per-engine list", "REMOVE_ITEM FLM_ENGINE_LINK_LIBS speech_npu",
                 "REMOVE_ITEM FLM_ENGINE_LINK_LIBS speech_npu newm_npu"),
                ("a variable", "    gpufam_npu\n)", "    gpufam_npu\n    ${NEWM_LIB}\n)"),
                ("set became append", "set(FLM_ENGINE_LINK_LIBS", "list(APPEND FLM_ENGINE_LINK_LIBS"),
                ("lines that stay reordered", "    alpha_npu\n    gpufam_npu\n", "    gpufam_npu\n    alpha_npu\n"),
                ("a line elsewhere", "cmake_minimum_required(VERSION 3.22)", "cmake_minimum_required(VERSION 3.24)")):
            with self.subTest(why=why):
                self.repo.edit(self.CMAKE, old, new)
                self.assert_by_path(self.CMAKE)
                self.assertEqual(self.out(self.CMAKE)["source"], "true")
                self.repo.reset()

    def test_engine_build_timings(self):
        seconds = json.loads(json.dumps(WIRING_SECONDS))
        seconds["lin-xrt"]["units"]["alpha_npu"] = 11.5
        seconds["win-xrt"]["units"].pop("newm_npu")
        seconds["lin-xrt"]["units"]["flint_npu"] = 16
        self.repo.write(changes.ENGINE_SECONDS, json.dumps(seconds, indent=2))
        d = self.decide(changes.ENGINE_SECONDS)
        out = d.outputs()
        self.assertEqual((out["run_tests"], out["suites"], out["devkit"], out["devkit_engines"], out["build"]),
                         ("false", "none", "false", "", "false"))
        self.assertEqual(d.inert, [changes.ENGINE_SECONDS])
        self.assertIn("dev-kit build timings", out["summary"])
        self.assertIn("only engine build timings changed", " ".join(d.reasons))
        # Beside a model's own change it unconfines nothing.
        out = self.out(changes.ENGINE_SECONDS, "src/include/models/newm/flm/aie2p/newm_npu.hpp")
        self.assertEqual((out["one_model_families"], out["families_only"], out["panel"], out["suites"],
                          out["devkit"]), ("newm", "true", "", "chat,prefix_cache,api", "false"))
        for event, out in self.outs(changes.ENGINE_SECONDS).items():
            if event not in self.PR_EVENTS:
                with self.subTest(event=event):
                    self.assertEqual((out["run_tests"], out["suites"], out["devkit_areas"], out["devkit_engines"]),
                                     ("true", "all", "xclbin,dll,converter,pybind,launchlib", "all"))

    def test_timing_table_edits_fail_closed(self):
        base = json.dumps(WIRING_SECONDS)
        self.assertIsNone(changes.timing_table_edit(base, base))
        for why, edit in (("a runtime added", lambda s: s.update({"lin-hrx": s["lin-xrt"]})),
                          ("a setup key added", lambda s: s["lin-xrt"].update({"cache": 3})),
                          ("the _doc edited", lambda s: s.update({"_doc": "refreshed"})),
                          ("seconds that are a string", lambda s: s["lin-xrt"]["units"].update({"alpha_npu": "9"})),
                          ("seconds that are true", lambda s: s["lin-xrt"]["units"].update({"alpha_npu": True})),
                          ("negative seconds", lambda s: s["lin-xrt"]["units"].update({"newm_npu": -1})),
                          ("seconds that are a list", lambda s: s["lin-xrt"].update({"tail": [5]}))):
            with self.subTest(why=why):
                seconds = json.loads(base)
                edit(seconds)
                self.assertIsNotNone(changes.timing_table_edit(base, json.dumps(seconds)))
        for head in (None, "{", "[]", base.replace('"setup": 54', '"setup": NaN')):
            with self.subTest(head=head):
                self.assertIsNotNone(changes.timing_table_edit(base, head))
        self.repo.write(changes.ENGINE_SECONDS, json.dumps({**WIRING_SECONDS, "_doc": "refreshed"}))
        out = self.out(changes.ENGINE_SECONDS)
        self.assertEqual((out["devkit_engines"], out["suites"], out["panel"]), ("all", "all", "server"))

    def test_kernel_build_timings(self):
        # A new kernel build's row, a refreshed one, a family whose builds
        # share a compile, the default: devkit_xclbin_plan.py only packs the
        # builds it planned into shards by them.
        self.repo.edit(changes.XCLBIN_SECONDS, '"xclbins-Fam_a_X": 4',
                       '"xclbins-Fam_a_X": 3.5,\n    "xclbins-NewM_decoding": 12')
        self.repo.edit(changes.XCLBIN_SECONDS, '"Fam": 200', '"Fam": 230,\n    "Other": 90')
        self.repo.edit(changes.XCLBIN_SECONDS, '"default": 25', '"default": 20')
        d = self.decide(changes.XCLBIN_SECONDS)
        out = d.outputs()
        self.assertEqual((out["run_tests"], out["suites"], out["devkit"], out["devkit_areas"], out["devkit_engines"],
                          out["build"]), ("false", "none", "false", "", "", "false"))
        self.assertEqual(d.inert, [changes.XCLBIN_SECONDS])
        self.assertIn("dev-kit build timings", out["summary"])
        self.assertIn("only kernel build timings changed", " ".join(d.reasons))
        # Beside a model's own change it unconfines nothing, and beside the
        # engine timings both are no change.
        out = self.out(changes.XCLBIN_SECONDS, "src/include/models/newm/flm/aie2p/newm_npu.hpp")
        self.assertEqual((out["one_model_families"], out["families_only"], out["panel"], out["suites"],
                          out["devkit"]), ("newm", "true", "", "chat,prefix_cache,api", "false"))
        self.repo.edit(changes.ENGINE_SECONDS, '"newm_npu": 12', '"newm_npu": 13')
        d = self.decide(changes.ENGINE_SECONDS, changes.XCLBIN_SECONDS)
        self.assertEqual((d.inert, d.outputs()["run_tests"]),
                         ([changes.ENGINE_SECONDS, changes.XCLBIN_SECONDS], "false"))
        # Every other event decides it by the path: dev-kit CI (a smoke build), shared code.
        for event, out in self.outs(changes.XCLBIN_SECONDS).items():
            if event not in self.PR_EVENTS:
                with self.subTest(event=event):
                    self.assertEqual((out["run_tests"], out["suites"], out["devkit_areas"], out["devkit_engines"]),
                                     ("true", "all", "xclbin,dll,converter,pybind,launchlib", "smoke"))
        # More than timings: as before, on a pull request too.
        self.repo.reset()
        self.repo.write(changes.XCLBIN_SECONDS, json.dumps({**WIRING_XCLBIN_SECONDS, "target": 300}))
        d = self.decide(changes.XCLBIN_SECONDS)
        out = d.outputs()
        self.assertEqual((out["devkit_engines"], out["suites"], out["panel"]), ("smoke", "all", "server"))
        self.assertIn("more than kernel build timings changed (keys added or removed at the top)", " ".join(d.reasons))

    def test_kernel_timing_table_edits(self):
        base = json.dumps(WIRING_XCLBIN_SECONDS)
        for why, edit, inert in (
                ("a build added", lambda s: s["builds"].update({"xclbins-NewM_decoding": 9}), True),
                ("a build removed", lambda s: s["builds"].pop("xclbins-Alpha_decoding"), True),
                ("every build removed", lambda s: s["builds"].clear(), True),
                ("a family sharing a compile added", lambda s: s["shared"].update({"Other": 60}), True),
                ("the default", lambda s: s.update({"default": 30.5}), True),
                ("a top key added", lambda s: s.update({"target": 300}), False),
                ("the _doc edited", lambda s: s.update({"_doc": "refreshed"}), False),
                ("a default that is a string", lambda s: s.update({"default": "25"}), False),
                ("a negative compile", lambda s: s["shared"].update({"Fam": -1}), False),
                ("builds that are a list", lambda s: s.update({"builds": [30]}), False)):
            with self.subTest(why=why):
                seconds = json.loads(base)
                edit(seconds)
                self.assertEqual(changes.timing_table_edit(base, json.dumps(seconds)) is None, inert)

    def test_comment_only_python(self):
        self.repo.edit(self.CLASH, "# The symbols every engine compiles from one header.",
                       "# The symbols every engine (alpha_npu, newm_npu) compiles\n# from one header.")
        self.repo.edit(self.API_TEST, "    # the reply has a body\n", "\n    # the reply has a body, a list\n")
        d = self.decide(self.CLASH, self.API_TEST)
        out = d.outputs()
        self.assertEqual((out["run_tests"], out["devkit"], out["hipep"], out["api_modules"], out["build"]),
                         ("false", "false", "false", "", "false"))
        self.assertEqual(d.inert, [self.CLASH, self.API_TEST])
        for event, out in self.outs(self.CLASH, self.API_TEST).items():
            if event not in self.PR_EVENTS:
                with self.subTest(event=event):
                    self.assertEqual((out["run_tests"], out["suites"], out["devkit_engines"], out["api_modules"]),
                                     ("true", "all", "all", "test_alpha"))

    def test_python_that_runs_differently_fails_closed(self):
        clash = WIRING_CLASH
        shebang = "#!/usr/bin/env python3\n"
        for why, head in (("a docstring", clash.replace("Fails when", "Fails if").encode()),
                          ("code", clash.replace('"flm::npu::ert_failure_detail",',
                                                 '"flm::npu::ert_failure_detail",\n    "x",').encode()),
                          ("its #! line", clash.replace(shebang, "#!/usr/bin/env python2\n").encode()),
                          # The kernel reads python3\r as the interpreter's name.
                          ("its #! line ending", clash.replace("\n", "\r\n").encode()),
                          ("a byte order mark", changes.UTF8_BOM + clash.encode()),
                          ("a coding declaration", clash.replace(shebang, shebang + "# -*- coding: latin-1 -*-\n")
                           .encode()),
                          ("text that is not UTF-8", clash.replace("# The symbols", "# The symbols \xe9")
                           .encode("latin-1")),
                          ("text that does not parse", (clash + "def (\n").encode()),
                          ("quotes", clash.replace('"flm::npu::ert_failure_detail",',
                                                   "'flm::npu::ert_failure_detail',").encode())):
            with self.subTest(why=why):
                (self.repo.root / self.CLASH).write_bytes(head)
                self.assertIsNotNone(changes.comment_only_python(self.repo.inputs()[0], self.CLASH))
                self.assertEqual(self.out(self.CLASH)["devkit_engines"], "all")
        # A file made executable or a symlink, one a side lacks (added,
        # deleted), git showing no change, or no git at all.
        self.repo.write(self.CLASH, clash)
        os.chmod(self.repo.root / self.CLASH, 0o700)
        self.assertEqual(changes.comment_only_python(self.repo.inputs()[0], self.CLASH),
                         "its file mode changed, or it is no regular file")
        self.repo.reset()
        (self.repo.root / self.CLASH).unlink()
        os.symlink("devkit_symbol_clash_v2.py", self.repo.root / self.CLASH)
        self.assertEqual(changes.comment_only_python(self.repo.inputs()[0], self.CLASH), "its type changed (T)")
        self.repo.reset()
        self.repo.write("tools/new_tool.py", "# a new tool\n")
        self.assertEqual(changes.comment_only_python(self.repo.inputs()[0], "tools/new_tool.py"), "it is added")
        self.assertEqual(changes.comment_only_python(self.repo.inputs()[0], self.API_TEST), "git shows no change to it")
        self.assertIsNotNone(changes.comment_only_python(None, self.CLASH))

    def test_python_change(self):
        # The same syntax tree and tokens: comments, blank lines, indentation,
        # line breaks inside brackets or after a backslash, line endings
        # (no #! line). Anything else, the syntax tree aside, counts too: a
        # quote or bracket an older Python reads apart.
        base = 'def f(a, b):\n  """Adds."""\n  return (a +\n          b)  # sum\n'
        for why, head in (("comments", 'def f(a, b):\n  """Adds."""\n  # the sum\n  return (a +\n          b)\n'),
                          ("indentation", 'def f(a, b):\n    """Adds."""\n    return (a +\n            b)\n'),
                          ("line breaks", 'def f(a, b):\n\n  """Adds."""\n  return (a + b)\n'),
                          ("a backslash", 'def f(a, b):\n  """Adds."""\n  return (a + \\\n b)\n'),
                          ("line endings", base.replace("\n", "\r\n"))):
            with self.subTest(why=why):
                self.assertIsNone(changes.python_change(base.encode(), head.encode()))
        for why, head in (("a docstring", base.replace("Adds.", "Sums.")),
                          ("quotes", base.replace('"""Adds."""', "'''Adds.'''")),
                          ("brackets", base.replace("return (a +\n          b)", "return a + b")),
                          ("a semicolon", base.replace("b)  # sum", "b);  # sum")),
                          ("strings joined", base.replace('"""Adds."""', '"Ad" "ds."'))):
            with self.subTest(why=why):
                self.assertIsNotNone(changes.python_change(base.encode(), head.encode()))
        # Nested quotes in an f-string: one syntax tree on Python 3.12, which
        # alone reads the second; parenthesized with-items, before 3.10.
        f_old, f_new = 'x = f"{d[\'a\']}"\n', 'x = f"{d["a"]}"\n'
        self.assertIsNotNone(changes.python_change(f_old.encode(), f_new.encode()))
        w_old, w_new = "with open(p) as fh:\n    pass\n", "with (open(p) as fh):\n    pass\n"
        self.assertIsNotNone(changes.python_change(w_old.encode(), w_new.encode()))
        # A space inside an f-string's braces, which Python 3.12 alone reads;
        # an f-string kept as it is beside a comment is no change.
        self.assertIsNotNone(changes.python_change(b'x = f"{x!r}"\n', b'x = f"{x!r }"\n'))
        self.assertIsNone(changes.python_change(b'x = f"{x!r}"\n', b'x = f"{x!r}"  # repr\n'))

    def test_python_sides_are_read_in_a_fixed_number_of_git_calls(self):
        # One diff --raw for the modes, one cat-file --batch for the blobs
        # (and the partial clone's prefetch), however many files changed.
        paths = [f"tools/tool_{i}.py" for i in range(5)]
        for path in paths:
            self.repo.write(path, "X = 1  # one\n")
        self.repo.base = self.repo.commit()
        for path in paths:
            self.repo.edit(path, "# one", "# the first")
        git = self.repo.inputs()[0]
        calls = []
        for name in ("_git", "_git_bytes"):
            method = getattr(git, name)
            setattr(git, name, lambda *args, method=method, **kw: calls.append(args[0]) or method(*args, **kw))
        d = changes.Decision(pull_request=True)
        self.assertEqual(changes.drop_unchanged(d, paths, git), [])
        self.assertEqual(d.inert, paths)
        self.assertEqual(calls, ["diff", "diff", "cat-file"])

    def test_without_git_the_paths_decide(self):
        # --files with no base: no side to read, so every rule falls back to the path.
        out = cli("--files", self.CMAKE, self.BACKENDS, changes.ENGINE_SECONDS, self.CLASH, "--event", "pull_request")
        self.assertEqual((out["suites"], out["hipep"], out["source"], out["panel"], out["devkit_engines"]),
                         ("all", "true", "true", "server", "all"))


class WiringGuards(unittest.TestCase):
    """The checkout's registries and link list parse as model_wiring reads
    them: a refactor that stops them (a registration form it does not know,
    a variable in the link list) would quietly send every model pull request
    back to the whole tier."""

    def text(self, path: str) -> str:
        return (changes.REPO_ROOT / path).read_text(encoding="utf-8")

    def test_the_registries_parse(self):
        for path in (changes.BUILTIN_FRONTENDS, changes.BUILTIN_BACKENDS):
            with self.subTest(path=path):
                parsed, why = changes.registry_items(self.text(path))
                self.assertIsNotNone(parsed, why)
                registered = [key for run in parsed[1] for kind, key, _ in run if kind == "register"]
                code = changes.cpp_code(self.text(path))
                body = code[code.index("register_builtin_"):]
                calls = re.findall(r'\bRegister\w*\s*<[^>]*>\s*\(\s*registry\s*,\s*"([^"]+)"', body)
                calls += re.findall(r'\bregistry\s*\.\s*(?:register|replace)_\w+\s*\(\s*"([^"]+)"', body)
                self.assertEqual(sorted(registered), sorted(calls))
                self.assertTrue(registered)
                # The file against itself: no line changed, no family.
                wiring, _ = changes.registry_change(path, self.text(path), self.text(path), {},
                                                    changes.checkout_family_tables())
                self.assertEqual(wiring.families, ())

    def test_the_link_list_parses(self):
        text = self.text(changes.PRODUCT_CMAKE)
        parsed, why = changes.link_list_items(text)
        self.assertIsNotNone(parsed, why)
        names = [n for run in parsed[1] for _, statement in run for n in statement]
        self.assertIn("q4_npu_eXpress", names)
        listed = re.findall(r"^\s*(?:set|list)\s*\(\s*(?:APPEND\s+)?FLM_ENGINE_LINK_LIBS\b([^)]*)\)",
                            changes.cmake_code(text), re.MULTILINE)
        self.assertEqual(names, [n for body in listed for n in body.split()])
        engines = changes.load_devkit_engines()
        wiring, _ = changes.link_list_change(text, text, changes.checkout_family_tables(), changes.REPO_ROOT, engines)
        self.assertEqual((wiring.families, wiring.source), ((), False))
        # The models-from-source build defines the gemma4e engine the list
        # links, and links every engine that compiles its code against it.
        built = changes.source_build_libraries(changes.REPO_ROOT)
        self.assertIn("gemma4e_npu", built)
        users = {name for name, entry in engines.engines.items() if "gemma4e_npu" in entry["uses"]}
        self.assertTrue(users)
        self.assertLessEqual(users | {"gemma4e_npu"}, changes.source_build_reach(engines, built))

    def test_speech_engines_are_found(self):
        # Every engine whose library is speech code (ASR_ONLY) serves only
        # speech families (speech_families), so its wiring runs the ASR set.
        tables = changes.checkout_family_tables()
        speech = changes.speech_families(tables)
        asr = [name for name in tables.engines if changes.ASR_ONLY.match(f"src/lib/xrt/lib{name}_npu.so")]
        self.assertTrue(asr)
        for name in asr:
            with self.subTest(engine=name):
                self.assertLessEqual(set(tables.engine(name) or ()), speech)


if __name__ == "__main__":
    unittest.main()
