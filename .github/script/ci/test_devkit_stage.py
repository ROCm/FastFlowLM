# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for devkit_stage.py: python3 -m unittest discover -s ci -p 'test_*.py' -t ci

A throwaway checkout (the dev kit's JSON and Makefiles, src/lib with real
prebuilt libraries from this repository, src/xclbins, the catalog), the
dev-kit build artifacts as the stage job downloads them, and
devkit_stage.main."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devkit_overlay  # noqa: E402
import devkit_stage as st  # noqa: E402
import devkit_swap as ds  # noqa: E402

REPO = HERE.parents[2]
HEAD, BASE = "a" * 40, "b" * 40


def prebuilt(runtime: str, name: str) -> Path:
    path = REPO / "src" / "lib" / runtime / name
    if not path.is_file():
        raise unittest.SkipTest(f"{path} is not in the checkout")
    return path


def makefile(lib: str) -> str:
    return (f"ifeq ($(OS),Linux)\nTARGET = $(LIB_DIR)/lib{lib}.so\nelse\nTARGET = $(BUILD_DIR)/{lib}.dll\n"
            "endif\nLDFLAGS += -Wl,-Bsymbolic-functions\n")


ENGINES = {"shared": ["mha"], "engines": {
    "qwen3_npu": {"families": ["qwen3"], "models": ["qwen3:0.6b"], "uses": []}},
    "served_elsewhere": {"smolvla:500m": "a pybind module"}}
ASSIGNMENT = {"models": {
    "qwen3:0.6b": {"folder": "Qwen3-0.6B-NPU2", "kernels": {"attn.xclbin": "xclbins-a", "mm.xclbin": "xclbins-m"}},
    "smolvla:500m": {"folder": "SmolVLA", "kernels": {"expert.xclbin": "xclbins-s"}}}}
CATALOG = {"models": {
    "qwen3": {"0.6b": {"name": "Qwen3-0.6B-NPU2", "details": {"family": "qwen3"}}},
    "d3": {"lite": {"name": "D3-Lite-NPU2", "details": {"family": "d3"}}}}}


class StageCase(unittest.TestCase):
    """qwen3_npu and the shared mha ship in src/lib, Qwen3-0.6B-NPU2's kernels
    in src/xclbins. add_new_model() adds newm_npu (a new engine) and newm:1b
    (a new model, kernels in NewM-1B-NPU2), whose binaries src/ lacks."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.repo = self.tmp / "repo"
        self.write_json("flm-dev-kit/FLM_DLL/engines.json", ENGINES)
        self.write_json("flm-dev-kit/FLM_Xclbin/kernel_assignment.json", ASSIGNMENT)
        self.write_json("src/model_list.json", CATALOG)
        for unit in ("qwen3_npu", "mha"):
            self.write(f"flm-dev-kit/FLM_DLL/detail/{unit}/Makefile", makefile(unit))
        for rt in ("xrt", "hrx"):
            for name in ("libmha.so", "libqwen3_npu.so", "mha.dll", "mha.lib", "qwen3_npu.dll", "qwen3_npu.lib"):
                self.copy(prebuilt("xrt", name), f"src/lib/{rt}/{name}")
        self.copy(prebuilt("xrt", "libaiebu.a"), "src/lib/xrt/libaiebu.a")
        self.write("src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin", "old attn")
        self.write("src/xclbins/Qwen3-0.6B-NPU2/mm.xclbin", "old mm")
        # The dev-kit builds' artifacts, as download-artifact lays them out.
        self.libs = self.tmp / "devkit-libs"
        for short, rt in (("lin", "xrt"), ("lin", "hrx"), ("win", "xrt"), ("win", "hrx")):
            d = self.libs / f"devkit-libs-{short}-{rt}"
            d.mkdir(parents=True)
            names = (("libmha.so", "libqwen3_npu.so") if short == "lin"
                     else ("mha.dll", "mha.lib", "qwen3_npu.dll", "qwen3_npu.lib"))
            for name in names:
                shutil.copyfile(prebuilt("xrt", name), d / name)
            # The new engine: the build of another engine stands in for it.
            for name, src in ((("libnewm_npu.so", "libqwen3_npu.so"),) if short == "lin" else
                              (("newm_npu.dll", "qwen3_npu.dll"), ("newm_npu.lib", "qwen3_npu.lib"))):
                shutil.copyfile(prebuilt("xrt", src), d / name)
        self.xclbins = self.tmp / "devkit-xclbins"
        for rel, text in (("Qwen3-0.6B-NPU2/attn.xclbin", "new attn"), ("NewM-1B-NPU2/layer.xclbin", "new layer"),
                          ("NewM-1B-NPU2/stray.xclbin", "not assigned"), ("SmolVLA/expert.xclbin", "expert")):
            p = self.xclbins / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        self.out = self.tmp / "out"

    def add_new_model(self) -> None:
        engines, assignment, catalog = (json.loads(json.dumps(x)) for x in (ENGINES, ASSIGNMENT, CATALOG))
        engines["engines"]["newm_npu"] = {"families": ["newm"], "models": ["newm:1b"], "uses": []}
        assignment["models"]["newm:1b"] = {"folder": "NewM-1B-NPU2", "kernels": {"layer.xclbin": "xclbins-n"}}
        catalog["models"]["newm"] = {"1b": {"name": "NewM-1B-NPU2", "details": {"family": "newm"}}}
        self.write_json("flm-dev-kit/FLM_DLL/engines.json", engines)
        self.write_json("flm-dev-kit/FLM_Xclbin/kernel_assignment.json", assignment)
        self.write_json("src/model_list.json", catalog)
        self.write("flm-dev-kit/FLM_DLL/detail/newm_npu/Makefile", makefile("newm_npu"))

    def write(self, rel: str, text: str) -> None:
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def write_json(self, rel: str, data: dict) -> None:
        self.write(rel, json.dumps(data))

    def copy(self, src: Path, rel: str) -> None:
        p = self.repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, p)

    def stage(self, *extra: str, families: str = "qwen3", kernels: list | None = None,
              libs: bool = True, xclbins: bool = True) -> tuple[int, str, dict]:
        if self.out.exists():
            shutil.rmtree(self.out)
        args = ["--repo", str(self.repo), "--out", str(self.out), "--head-sha", HEAD, "--base-sha", BASE,
                "--families", families, "--kernel-models", json.dumps(kernels if kernels is not None else [])]
        if libs:
            for d in sorted(self.libs.iterdir()):
                args += ["--libs", f"{d.name[len('devkit-libs-'):]}={d}"]
        if xclbins:
            args += ["--xclbins", str(self.xclbins)]
        buf = io.StringIO()
        env = {"GITHUB_RUN_ID": "100", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_STEP_SUMMARY": ""}
        with contextlib.redirect_stdout(buf), mock.patch.dict(os.environ, env):
            code = st.main(args + list(extra))
        text = buf.getvalue()
        outputs = dict(line.split("=", 1) for line in text.splitlines()
                       if "=" in line and line.split("=", 1)[0] in ("staged", "suites", "hrx-suites", "families",
                                                                    "one-model-families", "required",
                                                                    "hrx-required", "kernel-models", "count"))
        return code, text, outputs

    def manifest(self, os_name: str, runtime: str) -> ds.Manifest:
        path = self.out / f"manifest-{os_name}-{runtime}" / ds.MANIFEST_FILE
        return ds.parse_manifest(path.read_bytes(), os_name, runtime)

    def tree(self, short: str, runtime: str) -> dict[str, str]:
        """repo path -> sha256 of the stage tree, checked against its list."""
        root = self.out / f"stage-{short}-{runtime}"
        listed = {}
        for line in (root / st.SUMS_FILE).read_text(encoding="utf-8").splitlines():
            digest, path = line.split("  ", 1)
            listed[path] = digest
        present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {st.SUMS_FILE}
        self.assertEqual(present, set(listed))
        for path, digest in listed.items():
            self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), digest, path)
        return listed


class Engines(StageCase):
    def test_replaces_the_engines_of_the_families(self):
        code, text, out = self.stage(families="")
        self.assertEqual((code, out["staged"]), (0, "false"), text)
        code, text, out = self.stage()
        self.assertEqual(code, 0, text)
        self.assertEqual(out["staged"], "true")
        # Every family (qwen3 is the only one here): every engine and the
        # shared unit, and the pr tier picks one model per family.
        self.assertEqual(sorted(self.tree("lin", "xrt")), ["src/lib/xrt/libmha.so", "src/lib/xrt/libqwen3_npu.so"])
        self.assertEqual(sorted(self.tree("win", "hrx")), ["src/lib/hrx/mha.dll", "src/lib/hrx/mha.lib",
                                                           "src/lib/hrx/qwen3_npu.dll", "src/lib/hrx/qwen3_npu.lib"])
        self.assertEqual(out["families"], "")
        m = self.manifest("windows", "xrt")
        self.assertEqual((m.run_id, m.head_sha, m.base_sha, m.full_refresh), ("100", HEAD, BASE, False))
        got = {e.repo_path: (e.artifact, e.artifact_path, e.new) for e in m.files}
        self.assertEqual(got["src/lib/xrt/qwen3_npu.dll"], ("devkit-libs-win-xrt", "qwen3_npu.dll", False))
        self.assertEqual(got["src/lib/xrt/qwen3_npu.lib"], ("devkit-libs-win-xrt", "qwen3_npu.lib", False))
        e = next(f for f in m.files if f.repo_path == "src/lib/xrt/qwen3_npu.dll")
        self.assertEqual(e.sha256, hashlib.sha256(prebuilt("xrt", "qwen3_npu.dll").read_bytes()).hexdigest())
        self.assertNotIn(b"\r\n", (self.out / "manifest-windows-xrt" / ds.MANIFEST_FILE).read_bytes())
        # The selection its test jobs test (the merge queue carry reads it),
        # the same in every manifest: the outputs SELECTION_OUTPUTS names.
        self.assertEqual(m.selection, {k: out[k] for k in st.SELECTION_OUTPUTS})
        self.assertEqual({tuple(sorted(self.manifest(*k).selection.items())) for k in ds.TEST_JOBS},
                         {tuple(sorted(m.selection.items()))})
        # The swap reads exactly these: both systems of each runtime.
        manifests = {k: self.manifest(*k) for k in ds.TEST_JOBS}
        entries, _, errors = ds.plan_swap(manifests, "100", HEAD)
        self.assertEqual(errors, [])
        self.assertEqual(len(entries), 12)

    def test_only_the_engines_serving_the_families(self):
        self.add_new_model()
        code, text, out = self.stage(families="newm", kernels=["newm:1b"])
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(self.tree("lin", "hrx")), ["src/lib/hrx/libnewm_npu.so",
                                                           "src/xclbins/NewM-1B-NPU2/layer.xclbin"])
        # The staged engine's family is tested through one model, and its
        # staged kernels' model is a kernel model (npu_test plan.py requires
        # one per family), as changes.py gives a pull request's.
        self.assertEqual((out["families"], out["one-model-families"], out["kernel-models"], out["required"]),
                         ("", "newm", "newm:1b", ""))

    def test_a_new_model(self):
        """newm_npu has no file in src/lib and newm:1b none in src/xclbins
        yet: allowed, as engines.json and kernel_assignment.json declare
        them, and recorded as new; the new model is required (changes.py
        new_models), and its family, whose catalog entry the change adds,
        tested in full (changes.py families)."""
        self.add_new_model()
        code, text, out = self.stage("--new-models", "newm:1b", "--product-families", "newm", families="newm",
                                     kernels=["newm:1b"])
        self.assertEqual(code, 0, text)
        self.assertEqual({e.repo_path: e.new for e in self.manifest("linux", "hrx").files},
                         {"src/lib/hrx/libnewm_npu.so": True, "src/xclbins/NewM-1B-NPU2/layer.xclbin": True})
        # The unassigned file beside the new kernel is not staged.
        self.assertEqual(sorted(self.tree("win", "xrt")), ["src/lib/xrt/newm_npu.dll", "src/lib/xrt/newm_npu.lib",
                                                           "src/xclbins/NewM-1B-NPU2/layer.xclbin"])
        self.assertEqual((out["required"], out["hrx-required"], out["families"], out["one-model-families"]),
                         ("newm:1b", "newm:1b", "newm", ""))
        self.assertIn("7 file(s) new to src/ (pending their swap)", text)

    def test_missing_library_stages_nothing(self):
        (self.libs / "devkit-libs-win-hrx" / "qwen3_npu.lib").unlink()
        code, text, _ = self.stage()
        self.assertEqual(code, 1)
        self.assertIn("windows hrx: qwen3_npu.lib is not in the dev-kit libraries (devkit-libs-win-hrx)", text)
        self.assertFalse(self.out.exists())

    def test_no_libraries_for_a_runtime(self):
        shutil.rmtree(self.libs / "devkit-libs-lin-hrx")
        code, text, _ = self.stage()
        self.assertEqual(code, 1)
        self.assertIn("linux hrx: engines to stage (mha, qwen3_npu) but no dev-kit libraries", text)

    def test_hrx_runtime_only(self):
        # Only the pinned HRX package changed (changes.py devkit_runtimes):
        # devkit-engines built no XRT library, and none is staged.
        shutil.rmtree(self.libs / "devkit-libs-lin-xrt")
        shutil.rmtree(self.libs / "devkit-libs-win-xrt")
        code, text, out = self.stage("--runtimes", "hrx")
        self.assertEqual(code, 0, text)
        self.assertEqual(out["staged"], "true")
        self.assertEqual(self.tree("lin", "xrt"), {})
        self.assertEqual(self.tree("win", "xrt"), {})
        self.assertEqual(sorted(self.tree("lin", "hrx")), ["src/lib/hrx/libmha.so", "src/lib/hrx/libqwen3_npu.so"])
        self.assertIn("hrx runtime(s) only", text)
        # The swap: every manifest is there, the XRT ones empty.
        manifests = {k: self.manifest(*k) for k in ds.TEST_JOBS}
        self.assertEqual([k for k, m in manifests.items() if m.files], [("linux", "hrx"), ("windows", "hrx")])
        entries, _, errors = ds.plan_swap(manifests, "100", HEAD)
        self.assertEqual((errors, len(entries)), ([], 6))
        self.assertTrue(all(p.startswith("src/lib/hrx/") for p in entries))
        # Without --runtimes, the missing XRT libraries are an error, as before.
        code, text, _ = self.stage()
        self.assertEqual(code, 1)
        self.assertIn("linux xrt: engines to stage (mha, qwen3_npu) but no dev-kit libraries", text)

    def test_runtimes_argument(self):
        for bad in ("", "xrt,gpu", "XRT"):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.stage("--runtimes", bad)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.stage("--runtimes", "hrx", "--full-refresh")

    def test_not_a_library(self):
        (self.libs / "devkit-libs-lin-xrt" / "libqwen3_npu.so").write_bytes(b"MZ not an ELF")
        (self.libs / "devkit-libs-win-xrt" / "qwen3_npu.lib").write_bytes(b"MZ not an archive")
        code, text, _ = self.stage()
        self.assertEqual(code, 1)
        self.assertIn("linux xrt: the dev-kit libqwen3_npu.so is not a linux library", text)
        self.assertIn("windows xrt: the dev-kit qwen3_npu.lib is not a windows import library", text)

    def test_symbolic_link_is_refused(self):
        # Seen as a link (creating one needs a privilege Windows runners lack).
        link = self.libs / "devkit-libs-lin-xrt" / "libqwen3_npu.so"
        real = Path.is_symlink
        with mock.patch.object(Path, "is_symlink", lambda p: p == link or real(p)):
            code, text, _ = self.stage()
        self.assertEqual(code, 1)
        self.assertIn("libqwen3_npu.so is not in the dev-kit libraries", text)

    def test_abi_check(self):
        # A libmha.so that lost what libqwen3_npu.so takes from it.
        shutil.copyfile(prebuilt("xrt", "libgemm.so"), self.libs / "devkit-libs-lin-xrt" / "libmha.so")
        code, text, _ = self.stage()
        self.assertEqual(code, 1)
        self.assertIn("linux xrt: the dev-kit libmha.so lacks", text)
        self.assertFalse(self.out.exists())


class Kernels(StageCase):
    def test_declared_slots_only(self):
        code, text, out = self.stage(families="", kernels=["qwen3:0.6b", "newm:1b", "smolvla:500m"])
        self.assertEqual(code, 0, text)
        tree = self.tree("lin", "xrt")
        # A rebuilt slot replaces the shipped one (mm.xclbin, not rebuilt,
        # stays); every system and runtime gets the same kernels.
        self.assertEqual(sorted(tree), ["src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin"])
        self.assertEqual(sorted(self.tree("win", "hrx")), sorted(tree))
        self.assertEqual({e.repo_path: (e.new, e.artifact, e.artifact_path)
                          for e in self.manifest("windows", "hrx").files},
                         {"src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin":
                          (False, "devkit-xclbins", "Qwen3-0.6B-NPU2/attn.xclbin")})
        # Not assigned (newm:1b here), or served elsewhere: never staged.
        self.assertIn("newm:1b: no kernel_assignment.json entry", text)
        self.assertIn("smolvla:500m: not an NPU catalog model", text)
        # The staged kernel runs on its model, a kernel model: npu_test
        # plan.py requires it, so it is not required here.
        self.assertEqual((out["kernel-models"], out["required"]), ("qwen3:0.6b", ""))

    def add_shared_kernels(self) -> None:
        """big:8b (another family, 8 GB) ships the artifact of qwen3:0.6b's
        attn.xclbin (0.6 GB), and a layer.xclbin of its own; the dev kit
        rebuilt both artifacts."""
        assignment, catalog = json.loads(json.dumps(ASSIGNMENT)), json.loads(json.dumps(CATALOG))
        assignment["models"]["big:8b"] = {"folder": "Big-8B-NPU2",
                                          "kernels": {"attn.xclbin": "xclbins-a", "layer.xclbin": "xclbins-b"}}
        catalog["models"]["qwen3"]["0.6b"]["size"] = 6e8
        catalog["models"]["big"] = {"8b": {"name": "Big-8B-NPU2", "size": 8e9, "details": {"family": "big"}}}
        self.write_json("flm-dev-kit/FLM_Xclbin/kernel_assignment.json", assignment)
        self.write_json("src/model_list.json", catalog)
        for rel, text in (("Big-8B-NPU2/attn.xclbin", "attn"), ("Big-8B-NPU2/layer.xclbin", "layer")):
            self.write(f"src/xclbins/{rel}", f"old {text}")
            self.write_xclbin(rel, f"new {text}")

    def write_xclbin(self, rel: str, text: str) -> None:
        p = self.xclbins / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def test_each_staged_output_runs_on_the_smallest_model_that_loads_it(self):
        """xclbins-a, staged into both folders, runs on qwen3:0.6b alone;
        xclbins-b, big:8b's own, on big:8b. One model per family would run
        big:8b for both."""
        self.add_shared_kernels()
        code, text, out = self.stage(families="", kernels=["big:8b", "qwen3:0.6b"])
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(self.tree("lin", "xrt")), ["src/xclbins/Big-8B-NPU2/attn.xclbin",
                                                           "src/xclbins/Big-8B-NPU2/layer.xclbin",
                                                           "src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin"])
        self.assertEqual(out["kernel-models"], "big:8b,qwen3:0.6b")
        self.assertIn("staged kernels: 2 build output(s) loaded by 2 catalog model(s), each run on the smallest "
                      "that loads it unless a model the run tests anyway does: big:8b for xclbins-b; qwen3:0.6b for "
                      "xclbins-a", text)
        # big:8b's layer alone: big:8b; the shared one alone, staged into big:8b's folder only
        # (qwen3:0.6b loads its shipped copy): big:8b as well.
        shutil.rmtree(self.xclbins / "Qwen3-0.6B-NPU2")
        code, text, out = self.stage(families="", kernels=["big:8b", "qwen3:0.6b"])
        self.assertEqual((code, out["kernel-models"]), (0, "big:8b"), text)
        # A model the run tests anyway covers the outputs it loads: big:8b, its family in full or
        # a new model, both; qwen3:0.6b, among the product's kernel models, the shared one.
        self.write_xclbin("Qwen3-0.6B-NPU2/attn.xclbin", "new attn")
        for extra, kernels in ((("--product-families", "big"), ""),
                               (("--new-models", "big:8b"), ""),
                               (("--product-kernel-models", "qwen3:0.6b"), "big:8b,qwen3:0.6b")):
            with self.subTest(extra=extra):
                code, text, out = self.stage(*extra, families="", kernels=["big:8b", "qwen3:0.6b"])
                self.assertEqual((code, out["kernel-models"]), (0, kernels), text)

    def test_the_same_rule_as_changes_py(self):
        """Committed by the swap, the staged kernels are changed src/xclbins
        files to changes.py, which runs them on the same models."""
        self.add_shared_kernels()
        code, text, out = self.stage(families="", kernels=["big:8b", "qwen3:0.6b"])
        self.assertEqual(code, 0, text)
        files = sorted(self.tree("lin", "xrt"))
        d = st.changes.decide(files, None, (self.repo / "src/model_list.json").read_text(encoding="utf-8"),
                              repo=self.repo, pull_request=True)
        d.pull_request = True
        self.assertEqual(d.outputs()["kernel_models"], out["kernel-models"])

    def test_unsafe_folder(self):
        bad = json.loads(json.dumps(ASSIGNMENT))
        bad["models"]["qwen3:0.6b"]["folder"] = "../Qwen3"
        self.write_json("flm-dev-kit/FLM_Xclbin/kernel_assignment.json", bad)
        code, text, _ = self.stage(families="", kernels=["qwen3:0.6b"])
        self.assertEqual(code, 1)
        self.assertIn("'src/xclbins/../Qwen3/attn.xclbin' is no plain relative path", text)

    def test_no_kernels_artifact(self):
        code, text, _ = self.stage(families="", kernels=["qwen3:0.6b"], xclbins=False)
        self.assertEqual(code, 1)
        self.assertIn("no dev-kit kernels (devkit-xclbins)", text)


class Pending(StageCase):
    """What src/ lacks (devkit_check.py's pending binaries) must be staged."""

    def test_the_new_engine_must_be_staged(self):
        self.add_new_model()
        code, text, _ = self.stage(families="", kernels=["newm:1b"])
        self.assertEqual(code, 1)
        self.assertIn("src/lib/hrx/libnewm_npu.so is required (an assigned slot or an engine library) and not "
                      "in src/, and this run does not stage it", text)
        self.assertFalse(self.out.exists())

    def test_the_new_kernels_must_be_staged(self):
        self.add_new_model()
        code, text, _ = self.stage(families="newm", kernels=[])
        self.assertEqual(code, 1)
        self.assertIn("src/xclbins/NewM-1B-NPU2/layer.xclbin is required", text)

    def test_nothing_pending_on_a_complete_tree(self):
        code, text, _ = self.stage(families="", kernels=[])
        self.assertEqual(code, 0, text)
        self.assertNotIn("pending their swap", text)


class Selection(StageCase):
    def test_union_with_the_product(self):
        code, text, out = self.stage("--suites", "asr", "--product-families", "d3", "--new-models", "d3:lite",
                                     families="", kernels=["qwen3:0.6b"])
        self.assertEqual(code, 0, text)
        self.assertEqual(out["suites"], "chat,prefix_cache,api,decision,asr")
        self.assertEqual(out["hrx-suites"], "chat,prefix_cache,decision,asr")
        self.assertEqual(out["families"], "d3")
        self.assertEqual((out["required"], out["kernel-models"]), ("d3:lite", "qwen3:0.6b"))
        # The staged engines' families choose suites too; HRX skips api.
        self.add_new_model()
        code, text, out = self.stage("--suites", "api", "--product-families", "d3", families="newm",
                                     kernels=["newm:1b"])
        self.assertEqual(code, 0, text)
        self.assertEqual((out["suites"], out["hrx-suites"], out["families"], out["one-model-families"]),
                         ("chat,prefix_cache,api", "chat,prefix_cache", "d3", "newm"))
        # The product's one-model families and kernel models join the dev
        # kit's; a family tested in full is in neither.
        code, text, out = self.stage("--suites", "api", "--product-families", "d3", "--one-model-families",
                                     "lfm3,d3", "--product-kernel-models", "qwen3:0.6b", families="newm",
                                     kernels=["newm:1b"])
        self.assertEqual(code, 0, text)
        self.assertEqual((out["families"], out["one-model-families"], out["kernel-models"]),
                         ("d3", "lfm3,newm", "newm:1b,qwen3:0.6b"))

    def test_every_suite_stays_every_suite(self):
        code, _, out = self.stage("--suites", "all")
        self.assertEqual(code, 0)
        self.assertEqual((out["suites"], out["hrx-suites"]), ("all", st.HRX_ALL))

    def test_suite_helpers(self):
        self.assertEqual(st.hrx_suites("chat,api,serving"), "chat")
        self.assertEqual(st.union_suites("api", "", True), "api")
        # Something staged always tests: flm loads every engine at start-up.
        self.assertEqual(st.union_suites("none", "", True), "chat")
        self.assertEqual(st.union_suites("none", "", False), "none")

    def test_every_engine_staged_requires_the_unpicked_ones(self):
        """Every engine staged gives the tests no families, so they load the
        pr tier's models only: an engine none of whose models is one of them
        gets its smallest model required, or its new library would be
        swapped with no test loading it."""
        code, text, out = self.stage()
        self.assertEqual(code, 0, text)
        self.assertEqual((out["families"], out["required"], out["hrx-required"]), ("", "", ""))
        unpicked = {"qwen3": None}
        no_suite_model = {k: {"pr": []} for k in st.SUITE_MODELS}
        with mock.patch.dict(st.PR_CHAT, unpicked), mock.patch.dict(st.SUITE_MODELS, no_suite_model):
            code, text, out = self.stage()
        self.assertEqual(code, 0, text)
        self.assertEqual((out["families"], out["required"], out["hrx-required"]), ("", "qwen3:0.6b", "qwen3:0.6b"))
        self.assertIn("the pr tier loads no model of these engines, so each is required once (hrx, xrt jobs): "
                      "qwen3:0.6b", text)
        # An HRX pin bump stages the HRX engines only: the XRT jobs need not load it.
        with mock.patch.dict(st.PR_CHAT, unpicked), mock.patch.dict(st.SUITE_MODELS, no_suite_model):
            code, text, out = self.stage("--runtimes", "hrx")
        self.assertEqual(code, 0, text)
        self.assertEqual((out["required"], out["hrx-required"]), ("", "qwen3:0.6b"))

    def test_jobs_that_run_a_panel_get_no_unpicked_models(self):
        """--panel: test jobs that run a panel on this pull request
        (changes.py panel; the stand-in, model, beside the touched families
        too) load the panel's models only; the merge queue loads the other
        staged engines."""
        unpicked = {"qwen3": None}
        no_suite_model = {k: {"pr": []} for k in st.SUITE_MODELS}
        for panel, required in (("server", ""), ("http", ""), ("model", ""), ("", "qwen3:0.6b")):
            with self.subTest(panel=panel):
                with mock.patch.dict(st.PR_CHAT, unpicked), mock.patch.dict(st.SUITE_MODELS, no_suite_model):
                    code, text, out = self.stage("--panel", panel)
                self.assertEqual(code, 0, text)
                self.assertEqual((out["required"], out["hrx-required"]), (required, required))
                if panel:
                    self.assertIn(f"the test jobs run the {panel} panel and load its models only: the merge "
                                  "queue loads the other staged engines", text)
        # The new models and the staged kernels' models stay required.
        with mock.patch.dict(st.PR_CHAT, unpicked), mock.patch.dict(st.SUITE_MODELS, no_suite_model):
            code, text, out = self.stage("--panel", "server", "--new-models", "qwen3:0.6b")
        self.assertEqual((code, out["required"], out["hrx-required"]), (0, "qwen3:0.6b", "qwen3:0.6b"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.stage("--panel", "gpu")

    def test_pr_tier_models(self):
        def model(family, size):
            return {"details": {"family": family}, "size": size}
        catalog = {"a:1b": model("a", 1), "a:8b": model("a", 8), "b:2b": model("b", 2), "b:9b": model("b", 9),
                   "c:1b": model("c", 1), "asr:1b": model("asr", 1), "emb:1b": model("emb", 1)}
        suites = {"embedding": {"pr": ["emb:1b"], "full": None}, "x": {"pr": ["gone:1b"]}}
        # a's pick; b is not listed: its smallest; c is None; asr is non-chat with no
        # suite model; emb's suite lists it; a suite model the catalog lacks is dropped.
        self.assertEqual(st.pr_tier_models(catalog, {"a": "a:8b", "c": None}, suites, {"asr", "emb"}),
                         {"a:8b", "b:2b", "emb:1b"})

    def test_unpicked_engine_models(self):
        engines = st.changes.DevkitEngines(shared=frozenset(["mha"]), engines={
            "picked_npu": {"families": ["picked"], "models": ["picked:1b"]},
            "big_npu": {"families": ["big"], "models": ["big:70b", "big:8b", "nosize:1b"]},
            # A family it shares with picked_npu does not cover it: its own models do.
            "alias_npu": {"families": ["alias", "picked"], "models": ["alias:1b"]},
            "nomodels_npu": {"families": ["pair-a", "pair-b"], "models": []},  # its families' models
            "gone_npu": {"families": ["gone"], "models": ["gone:1b"]},          # no NPU catalog model
            "draft_npu": {"families": ["plain", "draft"], "models": ["plain:17b", "draft:1b"]},
        })
        def model(family, size):
            return {"details": {"family": family}, "size": size}
        catalog = {"picked:1b": model("picked", 1), "big:70b": model("big", 70), "big:8b": model("big", 8),
                   "nosize:1b": {"details": {"family": "big"}}, "alias:1b": model("alias", 1),
                   "pair-a:5b": model("pair-a", 5), "pair-b:3b": model("pair-b", 3),
                   # The draft is small, but it is pulled with its 17 GB base.
                   "plain:17b": model("plain", 17), "draft:1b": {**model("draft", 0.5), "base_model": "plain:17b"}}
        units = sorted(engines.engines) + ["mha"]
        self.assertEqual(st.unpicked_engine_models(catalog, engines, units, loaded={"picked:1b"}),
                         ["alias:1b", "big:8b", "pair-b:3b", "plain:17b"])
        self.assertEqual(st.unpicked_engine_models(catalog, engines, units,
                                                   loaded={"picked:1b", "alias:1b", "big:70b", "pair-a:5b",
                                                           "draft:1b"}), [])

    def test_full_refresh_requires_every_catalog_model(self):
        code, text, out = self.stage("--require-all", "--full-refresh", kernels=["qwen3:0.6b"])
        self.assertEqual(code, 0, text)
        self.assertEqual(out["required"], "d3:lite,qwen3:0.6b")
        self.assertTrue(self.manifest("linux", "xrt").full_refresh)
        # It splits nothing: the staged engines' families in full, every
        # model required, no one-model family or kernel model.
        self.add_new_model()
        code, text, out = self.stage("--require-all", "--full-refresh", "--product-families", "d3",
                                     "--one-model-families", "lfm3", "--product-kernel-models", "d3:lite",
                                     families="newm", kernels=["newm:1b"])
        self.assertEqual(code, 0, text)
        self.assertEqual((out["families"], out["one-model-families"], out["kernel-models"], out["required"]),
                         ("d3,newm", "", "", "d3:lite,newm:1b,qwen3:0.6b"))

    def select(self, catalog: dict, engines, families: set, kernels: list, staged: tuple = (),
               assignment: dict | None = None, **given) -> dict:
        """select()'s outputs for a staging that staged an engine library and
        the kernel files staged (repo paths) for kernels, with assignment
        (kernel_assignment.json's models); its notes in self.notes."""
        args = argparse.Namespace(suites="none", product_families="", one_model_families="",
                                  product_kernel_models="", new_models="", require_all=False, full_refresh=False,
                                  runtimes="xrt,hrx", panel="")
        vars(args).update(given)
        files = [st.Staged("engine", "src/lib/xrt/libx.so", Path("libx.so"), "devkit-libs-lin-xrt", "libx.so")]
        files += [st.Staged("kernel", p, Path(p), ds.XCLBINS_ARTIFACT, p[len("src/xclbins/"):]) for p in staged]
        plan = st.Plan(files={("linux", "xrt"): files})
        units, every = devkit_overlay.units_to_overlay(engines, families)
        st.select(plan, catalog, engines, families, every, units, kernels, args, assignment)
        self.notes = plan.notes
        return plan.outputs

    # PR 1551's dev-kit kernels (Build and Test run 50328288730): the 19
    # builds devkit_xclbin_plan.py --mode changed planned (its lm_head,
    # lm_head8, dflash2 and verify sources, the Qwen3.8 verify kernels, every
    # build of qwen3.5:9b's changed assignment entry), staged into the slots
    # holding one of them of the nine models devkit-xclbins gave kernels (its
    # bench-models, PR1551_SERVED).
    PR1551_BUILDS = (
        "xclbins-MM_host7_mt_variant_bias_QWEN3_5_9B-VISION-MM", "xclbins-Qwen3_5_conv1d_prefill",
        "xclbins-Qwen3_5_dflash2_layer", "xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill",
        "xclbins-Qwen3_5_gated_attention_prefill", "xclbins-Qwen3_5_lm_head8",
        "xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_0_8B", "xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_2B",
        "xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_4B", "xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_4B_Q4K",
        "xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_9B", "xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_9B_Q4K",
        "xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_9B", "xclbins-Qwen3_5_verify_switches",
        "xclbins-Qwen3_5_verify_switches_9b", "xclbins-Qwen3_8_gate_delta_net_verify",
        "xclbins-Qwen3_8_gated_attention_verify",
        "xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_9B-VISION-ATTENTION",
        "xclbins-dequant_mm_512x512x512")
    PR1551_SERVED = ("minicpm-ocr:1.0", "minicpm-v-4.7-moe:35b-a3b", "minicpm-v-4.7:1b", "qwen3.5:0.8b",
                     "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "qwen3.6-moe:35b-a3b", "qwen3.8-mtp:27b")

    def test_pr_1551(self):
        """#1551's devkit-stage: the qwen3_5vl and d3 engines staged
        (devkit_families d3, qwen3.5, qwen3.5-dflash2), the kernels of nine
        models, a new qwen3.5-dflash2:9b (its family in families, a catalog
        change). The staged engines' families come out one model each, not
        every d3 and qwen3.5 model. The staged kernels' outputs run on
        qwen3.5:0.8b (the 0.8B lm_head, which minicpm-v-4.7:1b and
        minicpm-ocr:1.0 ship too), qwen3.5:2b (the 2B lm_head, which
        minicpm-v-4.7-moe:35b-a3b and qwen3.6-moe:35b-a3b ship) and
        qwen3.8-mtp:27b (the Qwen3.8 verify kernels); the draft packages the
        run tests in full load the 4B's and 9B's folders, and with them every
        other output. One model per family of the nine ran the 22 GB and
        35 GB MoE models for the 2B lm_head."""
        catalog = devkit_overlay.npu_catalog(REPO / "src")
        engines = st.changes.load_devkit_engines()
        assignment = st.changes.load_assignment(
            (REPO / st.changes.KERNEL_ASSIGNMENT).read_text(encoding="utf-8")) or {}
        missing = [m for m in self.PR1551_SERVED if m not in catalog or m not in assignment]
        if missing or engines is None:
            self.skipTest(f"the checkout's catalog, assignment or engines.json lacks #1551's models: {missing}")
        # The entry the pull request adds: a draft package that names its base's folder.
        catalog.setdefault("qwen3.5-dflash2:9b", {
            "name": "Qwen3.5-9B-DFlash2-NPU2", "base_model": "qwen3.5:9b", "xclbin_folder": "Qwen3.5-9B-NPU2",
            "size": 1104819663, "supported_platforms": ["aie2p"], "details": {"family": "qwen3.5-dflash2"}})
        staged = tuple(sorted({f"src/xclbins/{assignment[m]['folder']}/{slot}" for m in self.PR1551_SERVED
                               for slot, art in assignment[m]["kernels"].items() if art in self.PR1551_BUILDS}))
        out = self.select(catalog, engines, {"d3", "qwen3.5", "qwen3.5-dflash2"}, list(self.PR1551_SERVED), staged,
                          assignment, suites="all", product_families="qwen3.5-dflash2",
                          new_models="qwen3.5-dflash2:9b", panel="model")
        self.assertEqual({k: out[k] for k in ("suites", "families", "one-model-families", "required",
                                              "hrx-required", "kernel-models")},
                         {"suites": "all", "families": "qwen3.5-dflash2", "one-model-families": "d3,qwen3.5",
                          "required": "qwen3.5-dflash2:9b", "hrx-required": "qwen3.5-dflash2:9b",
                          "kernel-models": "qwen3.5:0.8b,qwen3.5:2b,qwen3.8-mtp:27b"})
        note = next(n for n in self.notes if n.startswith("staged kernels: "))
        self.assertIn("qwen3.5:2b for xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_2B;", note)
        self.assertIn("on models the run tests anyway (qwen3.5-dflash2:4b, qwen3.5-dflash2:9b)", note)

    def test_speculative_kernels_and_designs(self):
        """On the checkout's catalog and assignment: a staged verify kernel,
        which the base's entry assigns but only a draft package loads
        (changes.DRAFT_ONLY_SLOTS), runs on the smallest draft package that
        loads it (the 9B's on ornith1.5-dflash:9b), not on a base or an
        alias that is no draft package (qwen4-lowmem:35b-a3b, ornith1.5:9b,
        which runs the 9B's other staged kernels); the
        Qwen3.8 MTP head, which a DFlash2 drafter replaces
        (changes.UNDRAFTED_SLOTS), on qwen3.8-mtp:27b though the draft
        package over it runs in full; and an artifact of several designs,
        parakeet_tdt/dec_loop's, staged into v2's dec_loop.xclbin and
        dec_loop_e.xclbin and v3's dec_loop_v3.xclbin, on both models
        (changes.slot_outputs)."""
        catalog = devkit_overlay.npu_catalog(REPO / "src")
        engines = st.changes.load_devkit_engines()
        assignment = st.changes.load_assignment(
            (REPO / st.changes.KERNEL_ASSIGNMENT).read_text(encoding="utf-8")) or {}
        for served, staged, given, kernels in (
                (["qwen4:35b-a3b"], ("Qwen4-35B-A3B-NPU2/verify.xclbin",), {}, "qwen4-lowmem-dflash2:35b-a3b"),
                (["qwen3.5:4b"], ("Qwen3.5-4B-NPU2/qwen3_5_verify.switches", "Qwen3.5-4B-NPU2/verify.xclbin"), {},
                 "qwen3.5-dflash2:4b"),
                (["qwen3.5:9b"], ("Qwen3.5-9B-NPU2/qwen3_5_verify.switches", "Qwen3.5-9B-NPU2/verify.xclbin",
                                  "Qwen3.5-9B-NPU2/layer.xclbin"), {}, "ornith1.5-dflash:9b,ornith1.5:9b"),
                (["lfm3:1.7b"], ("LFM3-1.7B-NPU2/dspark.xclbin", "LFM3-1.7B-NPU2/lm_head_8.xclbin",
                                 "LFM3-1.7B-NPU2/verify.xclbin", "LFM3-1.7B-NPU2/layer.xclbin"), {},
                 "lfm3-dspark:1.7b,lfm3:1.7b"),
                (["qwen3.8-mtp:27b"], ("Qwen3.8-27B-NPU2/MTP_layer.xclbin", "Qwen3.8-27B-NPU2/lm_head_8.xclbin"),
                 {"product_families": "qwen3.8-dflash2"}, "qwen3.8-mtp:27b"),
                (["parakeet-tdt-v2:0.6b", "parakeet-tdt-v3:0.6b"],
                 ("Parakeet-TDT-0.6B-v2-NPU2/dec_loop.xclbin", "Parakeet-TDT-0.6B-v2-NPU2/dec_loop_e.xclbin",
                  "Parakeet-TDT-0.6B-v3-NPU2/dec_loop_v3.xclbin"), {}, "parakeet-tdt-v2:0.6b,parakeet-tdt-v3:0.6b")):
            missing = [m for m in served if m not in catalog or m not in assignment]
            if missing or engines is None:
                self.skipTest(f"the checkout's catalog, assignment or engines.json lacks {missing}")
            with self.subTest(staged=staged):
                out = self.select(catalog, engines, set(), served, tuple(f"src/xclbins/{p}" for p in staged),
                                  assignment, **given)
                self.assertEqual(out["kernel-models"], kernels, self.notes)

    def test_a_model_of_another_family_its_drafting_engine_runs(self):
        """A model of a family of its own with a folder and an entry of its
        own copied from qwen3.5:9b's, whose family engines.json puts on the
        Qwen3.5 engine (as ornith1.5's), loads its folder's verify kernels
        no more than the 9B does (changes.kernel_loads goes by the engine's
        families): the 9B's verify artifact staged into both folders runs on
        the smallest draft package over the 9B's folder (ornith1.5-dflash:9b),
        though the model downloads less, and the model's other staged kernel
        on the model."""
        catalog = devkit_overlay.npu_catalog(REPO / "src")
        assignment = st.changes.load_assignment(
            (REPO / st.changes.KERNEL_ASSIGNMENT).read_text(encoding="utf-8")) or {}
        data = json.loads((REPO / st.changes.DEVKIT_ENGINES).read_text(encoding="utf-8"))
        unit = next((e for e in data["engines"].values() if "qwen3.5" in e["families"]), None)
        if not {"qwen3.5:9b", "qwen3.5-dflash2:9b"} <= set(catalog) or "qwen3.5:9b" not in assignment or not unit:
            self.skipTest("the checkout's catalog, assignment or engines.json lacks qwen3.5:9b's")
        catalog["tuned:9b"] = dict(catalog["qwen3.5:9b"], name="Tuned-9B-NPU2", size=5e9, details={"family": "tuned"})
        catalog["tuned:9b"].pop("xclbin_folder", None)
        assignment = dict(assignment, **{"tuned:9b": dict(assignment["qwen3.5:9b"], folder="Tuned-9B-NPU2")})
        unit["families"].append("tuned")
        unit["models"].append("tuned:9b")
        engines = st.changes.DevkitEngines.parse(json.dumps(data))
        staged = tuple(f"src/xclbins/{folder}/{slot}" for folder in ("Qwen3.5-9B-NPU2", "Tuned-9B-NPU2")
                       for slot in ("verify.xclbin", "qwen3_5_verify.switches"))
        out = self.select(catalog, engines, set(), ["qwen3.5:9b", "tuned:9b"],
                          staged + ("src/xclbins/Tuned-9B-NPU2/layer.xclbin",), assignment)
        self.assertEqual(out["kernel-models"], "ornith1.5-dflash:9b,tuned:9b", self.notes)
        note = next(n for n in self.notes if n.startswith("staged kernels: "))
        verify = assignment["qwen3.5:9b"]["kernels"]["verify.xclbin"]
        self.assertIn(f"ornith1.5-dflash:9b for {verify}/qwen3_5_verify.switches, {verify}/verify.xclbin;", note)

    def test_a_draft_family_of_two_kinds_of_drafter_stays_in_full(self):
        """A family whose frontend serves two kinds of drafter
        (changes.TWO_DRAFTER_FAMILIES) is tested in full when its engine is
        staged or its models load a staged kernel: one model would test one
        kind. Its models, tested anyway, run the kernels they load."""
        draft = sorted(st.changes.TWO_DRAFTER_FAMILIES)[0]
        engines = st.changes.DevkitEngines(shared=frozenset(), engines={
            "base_npu": {"families": ["base", draft], "models": []},
            "other_npu": {"families": ["other"], "models": []}})
        catalog = {"base:1b": {"name": "Base", "size": 2, "details": {"family": "base"}},
                   "mtp:1b": {"name": "Mtp", "size": 1, "details": {"family": draft}}}
        assignment = {"base:1b": {"folder": "Base", "kernels": {"k.xclbin": "xclbins-k", "b.xclbin": "xclbins-b"}},
                      "mtp:1b": {"folder": "Mtp", "kernels": {"k.xclbin": "xclbins-k"}}}
        staged = ("src/xclbins/Base/b.xclbin", "src/xclbins/Base/k.xclbin", "src/xclbins/Mtp/k.xclbin")
        for families in ({"base", draft}, set()):
            with self.subTest(families=families):
                out = self.select(catalog, engines, families, ["base:1b", "mtp:1b"], staged, assignment,
                                  one_model_families=draft)
                self.assertEqual((out["families"], out["one-model-families"], out["kernel-models"], out["required"]),
                                 (draft, "base" if families else "", "base:1b", ""))
                self.assertIn("1 on models the run tests anyway (mtp:1b)", self.notes[0])

    def test_an_output_that_cannot_be_told_falls_back(self):
        """No assignment, or two entries of a folder that put different
        artifacts in a staged slot: one model per family of the models the
        kernels were staged for, PR_CHAT's pick when it is one of them, as
        before, and a note says so."""
        engines = st.changes.DevkitEngines(shared=frozenset(), engines={})
        catalog = {m: {"name": m, "size": size, "details": {"family": m.split(":")[0]}}
                   for m, size in (("qwen3:0.6b", 6), ("qwen3:8b", 8), ("qwen3:1.7b", 1.7), ("big:8b", 8))}
        good = {"qwen3:8b": {"folder": "qwen3:8b", "kernels": {"a.xclbin": "xclbins-a"}},
                "qwen3:0.6b": {"folder": "qwen3:0.6b", "kernels": {"a.xclbin": "xclbins-a"}},
                "big:8b": {"folder": "big:8b", "kernels": {"a.xclbin": "xclbins-a"}}}
        disagree = dict(good, other={"folder": "big:8b", "kernels": {"a.xclbin": "xclbins-z"}})
        staged = ("src/xclbins/big:8b/a.xclbin", "src/xclbins/qwen3:0.6b/a.xclbin", "src/xclbins/qwen3:8b/a.xclbin")
        served = ["big:8b", "qwen3:0.6b", "qwen3:8b"]
        self.assertEqual(self.select(catalog, engines, set(), served, staged, good)["kernel-models"], "qwen3:0.6b")
        for assignment in (None, disagree):
            with self.subTest(assignment=assignment):
                out = self.select(catalog, engines, set(), served, staged, assignment)
                self.assertEqual(out["kernel-models"], "big:8b,qwen3:0.6b")
                self.assertIn("a staged kernel's output cannot be told", "\n".join(self.notes))
        # PR_CHAT's pick for the family, though another of the models is smaller.
        with mock.patch.dict(st.PR_CHAT, {"qwen3": "qwen3:8b"}):
            out = self.select(catalog, engines, set(), served + ["qwen3:1.7b"], staged, None)
        self.assertEqual(out["kernel-models"], "big:8b,qwen3:8b")

    def test_nothing_to_stage(self):
        code, text, out = self.stage(families="", kernels=["smolvla:500m"])
        self.assertEqual(code, 0, text)
        self.assertEqual((out["staged"], out["count"], out["suites"]), ("false", "0", "none"))
        self.assertEqual(self.manifest("linux", "xrt").files, [])

    def test_out_must_be_empty(self):
        (self.out / "x").mkdir(parents=True)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            st.main(["--repo", str(self.repo), "--out", str(self.out), "--head-sha", HEAD])


if __name__ == "__main__":
    unittest.main()
