"""Tests for whether a pull request runs its product builds and NPU test
jobs, as main's copy of changes.py judges it (--npu-judge: add_npu, the NPU
view of build-and-test.yml, npu_runs_closure), and for Build and Test's
"Judge the NPU tests from main's copy" step that asks it.

    python -m unittest test_npu_judge
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import test_merge_queue as mq  # noqa: E402  (the workflow's text and GitHub's expressions)
from test_changes import FakeGit, cli  # noqa: E402

WORKFLOW = HERE.parents[1] / "workflows" / "build-and-test.yml"
STEP = "Judge the NPU tests from main's copy"

# build-and-test.yml in small: the changes job (with the steps that collect
# the test scripts), the gates, a package build and an extension build (on
# the models-from-source path), two NPU test jobs (one defines the step the
# other aliases, and both alias the changes job's scalar), the bench and
# summary, which need npu-gate but test no package.
NPU_BAT = """name: Build and Test
on:
  pull_request:
env:
  CI_MQ_LIVE: ${{ vars.CI_MQ_LIVE == 'true' }}
permissions:
  contents: read
jobs:
  changes:
    runs-on: ubuntu-latest
    outputs:
      run: ${{ steps.detect.outputs.run }}
    steps:
      - name: Detect
        id: detect
        run: echo detect
      - name: Collect test scripts
        env:
          DIRS: &test-scripts |
            .github/actions
            .github/script
        run: echo collect
      - name: Upload test scripts
        uses: actions/upload-artifact@v7
        with:
          name: test-scripts
      - name: Find main's packages
        run: echo reuse
  npu-gate:
    runs-on: ubuntu-latest
    steps:
      - run: echo gate
  npu-approve:
    needs: [changes, npu-gate]
    runs-on: ubuntu-latest
    steps:
      - run: echo approve
  build-lin-xrt-portable:
    needs: changes
    uses: ./.github/workflows/lin-build.yml
    with:
      variants: XRT-portable
  build-lin-extension-xrt:
    needs: [changes, build-lin-xrt-portable]
    if: needs.changes.outputs.source == 'true'
    uses: ./.github/workflows/model-extension-build.yml
  test-lin-xrt-portable:
    needs: [changes, npu-gate, npu-approve, build-lin-xrt-portable]
    runs-on: linux
    steps:
      - &checkout-tests
        name: Checkout test scripts
        uses: actions/checkout@v7
        with:
          sparse-checkout: *test-scripts
      - name: Test
        uses: ./.github/actions/npu-test
  test-win-xrt:
    needs: [changes, npu-gate, build-lin-xrt-portable]
    runs-on: windows
    steps:
      - *checkout-tests
      - run: echo windows
  devkit-bench:
    needs: [changes, npu-gate]
    runs-on: npu
    steps:
      - run: echo bench
  summary:
    needs: [changes, npu-gate, test-lin-xrt-portable]
    runs-on: ubuntu-latest
    steps:
      - run: echo summary
"""


def bat_git(head: str, base: str = NPU_BAT) -> FakeGit:
    return FakeGit(base={changes.BUILD_AND_TEST: base}, head={changes.BUILD_AND_TEST: head})


class NpuView(unittest.TestCase):
    """build-and-test.yml as the NPU test jobs see it (npu_bat_view): the
    jobs that need npu-gate but summary and the bench, the gates, the lines
    outside the jobs and the steps that collect the test scripts."""

    def test_the_jobs(self):
        self.assertEqual(changes.npu_bat_jobs(NPU_BAT),
                         {"test-lin-xrt-portable", "test-win-xrt", "npu-gate", "npu-approve"})
        self.assertEqual(changes.npu_bat_jobs(NPU_BAT.replace("npu-gate", "gate")), set())
        view = changes.npu_bat_view(NPU_BAT)
        self.assertEqual(set(view) - {None}, {"test-lin-xrt-portable", "test-win-xrt", "npu-gate", "npu-approve",
                                              "changes: Collect test scripts", "changes: Upload test scripts"})
        # The step alias is the anchored step; the scalar alias stays as written.
        self.assertIn("        name: Checkout test scripts", view["test-win-xrt"])
        self.assertIn("          sparse-checkout: (alias test-scripts)", view["test-win-xrt"])

    def test_what_changes_an_npu_test(self):
        for old, new, want in (
                # Changes, which decides what runs, summary, the bench, a comment.
                ("run: echo detect", "run: echo detect --fast", None),
                ("run: echo reuse", "run: echo reuse2", None),
                ("run: echo summary", "run: echo summary2", None),
                ("run: echo bench", "run: echo bench2", None),
                ("jobs:\n", "# a comment\njobs:\n", None),
                ("      - run: echo windows", "      # a `- *name` step alias, in a comment\n      - run: echo windows",
                 None),
                # A package build changes no NPU test here (bat_build_change's).
                ("variants: XRT-portable", "variants: XRT", None),
                # What the NPU test jobs run, check out or read.
                ("run: echo windows", "run: echo windows2", "job test-win-xrt changed"),
                ("uses: ./.github/actions/npu-test", "uses: ./.github/actions/npu-test2",
                 "job test-lin-xrt-portable changed"),
                ("uses: actions/checkout@v7", "uses: actions/checkout@v8", "job test-lin-xrt-portable changed"),
                ("            .github/script\n", "            .github/script\n            src/test\n",
                 "job changes: Collect test scripts changed"),
                ("run: echo collect", "run: echo collect2", "job changes: Collect test scripts changed"),
                ("name: test-scripts", "name: test-scripts2", "job changes: Upload test scripts changed"),
                ("run: echo gate", "run: echo gate2", "job npu-gate changed"),
                ("run: echo approve", "run: echo approve2", "job npu-approve changed"),
                ("  contents: read\njobs:", "  contents: read\n  actions: read\njobs:", "a line outside the jobs changed"),
                ("    needs: [changes, npu-gate, build-lin-xrt-portable]\n    runs-on: windows",
                 "    needs: [changes, build-lin-xrt-portable]\n    runs-on: windows", "job test-win-xrt changed")):
            with self.subTest(new=new):
                head = NPU_BAT.replace(old, new)
                self.assertNotEqual(head, NPU_BAT)
                self.assertEqual(changes.bat_npu_change(bat_git(head)), want)

    def test_fails_closed(self):
        self.assertEqual(changes.bat_npu_change(None), "the changed lines cannot be read")
        self.assertEqual(changes.bat_npu_change(FakeGit(base={changes.BUILD_AND_TEST: NPU_BAT})),
                         "the changed lines cannot be read")
        no_gate = NPU_BAT.replace("npu-gate", "gate")
        self.assertEqual(changes.bat_npu_change(bat_git(no_gate, no_gate)), "no job needs npu-gate")
        gone = NPU_BAT.replace("- name: Upload test scripts", "- name: Upload the scripts")
        self.assertEqual(changes.bat_npu_change(bat_git(gone, gone)), "job changes has no step 'Upload test scripts'")
        # An alias to an anchor outside the view, or a flow-style job key.
        other = NPU_BAT.replace("      - run: echo windows", "      - run: *elsewhere")
        self.assertIn("alias", changes.bat_npu_change(bat_git(other)))
        flow = NPU_BAT.replace("  summary:\n", '  "summary":\n')
        self.assertIn("not a plain", changes.bat_npu_change(bat_git(flow)))

    def test_step_lines(self):
        lines = changes.workflow_jobs(NPU_BAT)["changes"]
        self.assertEqual(changes.step_lines(lines, "Upload test scripts")[0], "      - name: Upload test scripts")
        self.assertEqual(len(changes.step_lines(lines, "Collect test scripts")), 6)
        self.assertIsNone(changes.step_lines(lines, "Nothing"))
        test = changes.workflow_jobs(NPU_BAT)["test-lin-xrt-portable"]
        self.assertEqual(changes.step_lines(test, "Checkout test scripts")[:2],
                         ["      - &checkout-tests", "        name: Checkout test scripts"])
        # A name: under with: is the action's input, not the step's.
        self.assertIsNone(changes.step_lines(lines, "test-scripts"))

    def test_the_real_workflow(self):
        text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")
        jobs = changes.npu_bat_jobs(text)
        self.assertLessEqual({"test-lin-xrt-portable", "test-lin-hrx-portable", "test-win-xrt", "test-win-hrx",
                              "test-win-hipep", "test-lin-source-portable", "test-win-source",
                              "test-lin-extension-xrt", "test-win-extension-hrx", "install-lin-xrt-deb",
                              "install-win-msi", "npu-gate", "npu-approve"}, jobs)
        self.assertEqual(jobs & {"changes", "summary", "ci-checks", "devkit-bench", "build-win-xrt", "devkit-stage"},
                         set())
        view = changes.npu_bat_view(text)
        for job, want in (("test-win-xrt", "job test-win-xrt changed"), ("npu-gate", "job npu-gate changed"),
                          ("summary", None), ("changes", None), ("ci-checks", None), ("devkit-bench", None)):
            head = text.replace(f"\n  {job}:\n", f"\n  {job}:\n    continue-on-error: true\n", 1)
            self.assertNotEqual(head, text)
            with self.subTest(job=job):
                self.assertEqual(changes.bat_npu_change(bat_git(head, text)), want)
        head = text.replace("        id: detect\n", "        id: detect\n        continue-on-error: true\n", 1)
        self.assertIsNone(changes.bat_npu_change(bat_git(head, text)))
        head = text.replace("            .github/script\n", "            .github/script\n            src/test\n", 1)
        self.assertEqual(changes.bat_npu_change(bat_git(head, text)), "job changes: Collect test scripts changed")
        self.assertIn("changes: Upload test scripts", view)

    def test_what_the_npu_jobs_take_from_other_jobs_is_in_their_view(self):
        # An anchor an NPU test job aliases is defined in the view (an NPU
        # test job or NPU_INPUT_STEPS), and an artifact one downloads that
        # changes uploads comes from NPU_INPUT_STEPS: a new step of changes
        # the NPU test jobs depend on must be added there.
        text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")
        jobs = changes.workflow_jobs(text)
        npu = changes.npu_bat_jobs(text)
        inputs = [changes.step_lines(jobs[job], name) for job, names in changes.NPU_INPUT_STEPS.items()
                  for name in names]
        aliases = {a for job in npu for line in jobs[job] if not line.strip().startswith("#")
                   for a in re.findall(r"(?:^|[\s\[{,:-])\*([A-Za-z0-9_-]+)", line)}
        inside = "\n".join(line for job in npu for line in jobs[job]) + "\n" + "\n".join(map("\n".join, inputs))
        self.assertIn("test-scripts", aliases)
        for alias in sorted(aliases):
            with self.subTest(alias=alias):
                self.assertIn(f"&{alias}", inside)

        def artifacts(lines: list, action: str) -> set:
            starts = [i for i, line in enumerate(lines) if line.startswith("      - ")]
            out = set()
            for n, i in enumerate(starts):
                step = "\n".join(lines[i:starts[n + 1] if n + 1 < len(starts) else len(lines)])
                m = re.search(r"^          name: (\S+)\s*$", step, re.M)
                if f"uses: actions/{action}@" in step and m:
                    out.add(m.group(1))
            return out

        downloads = set().union(*(artifacts(jobs[job], "download-artifact") for job in npu))
        from_changes = artifacts(jobs["changes"], "upload-artifact") & downloads
        self.assertIn("test-scripts", from_changes)
        self.assertLessEqual(from_changes, set().union(*(artifacts(step, "upload-artifact") for step in inputs)))


class RunsClosure(unittest.TestCase):
    """npu_runs_closure: the CI files the product package builds and the NPU
    test jobs run, by uses:, by a path in a line that runs something, or
    by an import: not a file a comment, a description or a docstring names."""

    def test_code_text(self):
        text = ("description: |\n  runs .github/script/ci/a.py\n  more\ninputs:\n  x:\n"
                "    description: see .github/script/ci/b.py\n    default: c\nruns:\n"
                "  # .github/script/ci/c.py\n  steps:\n    - run: python3 .github/script/ci/d.py\n")
        code = changes.code_text(text, yaml=True)
        self.assertEqual(changes.CI_SCRIPT_PATH.findall(code), ["d.py"])
        self.assertIn("    default: c", code)
        self.assertIn("description:", changes.code_text("description: x\n", yaml=False))

    def test_a_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".github/workflows").mkdir(parents=True)
            (root / ".github/actions/build").mkdir(parents=True)
            (root / ".github/actions/other").mkdir(parents=True)
            ci = root / ".github/script/ci"
            ci.mkdir(parents=True)
            (root / ".github/workflows/w.yml").write_text(
                "# .github/script/ci/named.py\njobs:\n  a:\n    steps:\n      - uses: ./.github/actions/build\n",
                encoding="utf-8")
            (root / ".github/actions/build/action.yml").write_text(
                "description: calls .github/script/ci/described.py\nruns:\n  steps:\n"
                "    - run: .github\\script\\ci\\run.ps1\n    - run: python3 .github/script/ci/main.py\n",
                encoding="utf-8")
            (ci / "main.py").write_text('"""Mentions other.py."""\nimport helper\n# import ignored\n',
                                        encoding="utf-8")
            for name in ("helper.py", "named.py", "described.py", "other.py", "run.ps1", "ignored.py"):
                (ci / name).write_text("x = 1\n", encoding="utf-8")
            closure = changes.runs_closure(root, ("w.yml",))
            self.assertEqual(closure, {".github/workflows/w.yml", ".github/actions/build/",
                                       ".github/script/ci/run.ps1", ".github/script/ci/main.py",
                                       ".github/script/ci/helper.py"})
            self.assertEqual(changes.runs_closure(root, (), ("- uses: ./.github/actions/other",)),
                             {".github/actions/other/"})

    def test_the_real_closure(self):
        closure = changes.npu_runs_closure()
        self.assertLessEqual({".github/workflows/lin-build.yml", ".github/workflows/win-build.yml",
                              ".github/workflows/model-extension-build.yml", ".github/actions/lin-build/",
                              ".github/actions/win-build/", ".github/actions/win-msi/", ".github/actions/npu-test/",
                              ".github/actions/install-package/", ".github/actions/devkit-stage-apply/",
                              ".github/script/ci/setup_windows_deps.ps1",
                              ".github/script/ci/check_no_copyleft_libs.sh"}, closure)
        # The CI that decides and reports, and the dev-kit CI: none runs there.
        self.assertEqual(closure & {".github/script/ci/changes.py", ".github/script/ci/reuse_main.py",
                                    ".github/script/ci/devkit_swap.py", ".github/script/ci/devkit_stage.py",
                                    ".github/script/ci/hipep_machines.py", ".github/script/ci/package_plan.py",
                                    ".github/actions/detect-changes/", ".github/workflows/devkit-engines.yml",
                                    ".github/workflows/build-and-test.yml"}, set())

    def test_unreadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(changes.npu_runs_closure(Path(tmp)))


class AddNpu(unittest.TestCase):
    """npu as main's copy judges a pull request (add_npu)."""

    def judge(self, files, git=None, event="pull_request") -> changes.Decision:
        d = changes.decide(None if files is None else list(files), git, pull_request=event == "pull_request",
                           judged=True)
        d.pull_request = event == "pull_request"
        changes.add_npu(d, None if files is None else list(files), git)
        return d

    def test_ci_that_decides_and_reports(self):
        for files in ((".github/script/ci/changes.py",), (".github/script/ci/reuse_main.py",),
                      (".github/actions/detect-changes/action.yml",), (".github/script/ci/devkit_swap.py",),
                      (".github/script/ci/hipep_machines.py", ".github/hipep-machines.json"),
                      (".github/script/ci/package_plan.py",), (".github/script/ci/check_sampler_defaults.py",),
                      (".github/workflows/devkit-engines.yml", ".github/script/ci/devkit_stage.py"),
                      (".github/script/ci/changes.py", ".github/script/ci/test_changes.py", "docs/index.md")):
            with self.subTest(files=files):
                d = self.judge(files)
                self.assertTrue(d.run_tests)
                self.assertIs(d.npu, False)
                self.assertIn("the pull request builds no package and runs no NPU test job (as main's copy judges "
                              "it); its merge queue entry runs them unless main's copy judges it so there too",
                              d.reasons[-1])
                self.assertEqual(d.outputs()["npu"], "false")

    def test_what_the_packages_or_the_tests_take(self):
        # (.github/script/assets/ is OUTSIDE_BUILD_AND_TEST in changes.py, so
        # it is set aside before this rule, as it is for every event.)
        for path, why in ((".github/script/npu_test/harness.py", "NPU_TEST_FILES"),
                          ("src/test/openai_api_test/test_errors.py", "NPU_TEST_FILES"),
                          (".github/actions/install-package/action.yml", "npu_runs_closure"),
                          (".github/actions/devkit-stage-apply/action.yml", "npu_runs_closure"),
                          (".github/script/ci/check_no_copyleft_libs.sh", "msi, deb"),
                          ("src/server/server.cpp", "a product package is built from it"),
                          # The hosted MSI smoke test and the .deb builds need run "true" too.
                          (".github/script/ci/msi_smoke.py", "msi, deb"),
                          ("debian/control", "msi, deb"),
                          # What the extension builds take runs the models-from-source jobs.
                          (".github/actions/win-msi/action.yml", "models-from-source"),
                          ("third_party/curl/x.h", "models-from-source"),
                          (".github/script/ci/setup_windows_deps.ps1", "models-from-source"),
                          (".github/actions/npu-test/action.yml", "models-from-source")):
            with self.subTest(path=path):
                d = self.judge([path, ".github/script/ci/changes.py"])
                self.assertIs(d.npu, True)
                self.assertIn(why, d.reasons[-1])
                self.assertIn("runs its product builds and NPU test jobs", d.reasons[-1])

    def test_only_a_pull_request_with_something_selected(self):
        ci = [".github/script/ci/changes.py"]
        for event in ("merge_group", "push", "schedule"):
            with self.subTest(event=event):
                self.assertIs(self.judge(ci, event=event).npu, True)
        d = self.judge(["docs/index.md"])
        self.assertFalse(d.run_tests)
        self.assertIs(d.npu, True)
        self.assertIn("no NPU test is selected", d.reasons[-1])
        self.assertIs(self.judge(None).npu, True)
        # Dev-kit source that stages into the product builds.
        d = self.judge(["flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", ".github/script/ci/changes.py"])
        self.assertTrue(d.devkit_stage())
        self.assertIs(d.npu, True)
        # Not asked: no npu output.
        self.assertNotIn("npu", changes.decide(ci).outputs())

    def test_build_and_test(self):
        for old, new, npu in (("run: echo detect", "run: echo detect --fast", False),
                              ("run: echo summary", "run: echo summary2", False),
                              ("run: echo windows", "run: echo windows2", True),
                              ("            .github/script\n", "            .github/script\n            src/test\n",
                               True),
                              ("variants: XRT-portable", "variants: XRT", True)):
            with self.subTest(new=new):
                d = self.judge([changes.BUILD_AND_TEST], bat_git(NPU_BAT.replace(old, new)))
                self.assertIs(d.npu, npu, d.reasons)
        self.assertIs(self.judge([changes.BUILD_AND_TEST], None).npu, True)

    def test_the_cli(self):
        args = ("--files", ".github/script/ci/changes.py", "--event", "pull_request")
        self.assertEqual(cli(*args, "--npu-judge")["npu"], "false")
        self.assertNotIn("npu", cli(*args))
        self.assertEqual(cli("--files", "src/server/server.cpp", "--event", "pull_request", "--npu-judge")["npu"],
                         "true")

    def test_mains_copy_runs_on_its_own(self):
        # As the changes job runs it: a copy of .github/script/ci (git
        # archive origin/main), with python3 -I, judging the checkout.
        with tempfile.TemporaryDirectory() as tmp:
            judge = Path(tmp) / ".github/script/ci"
            shutil.copytree(HERE, judge, ignore=shutil.ignore_patterns("test_*", "fixtures", "__pycache__"))
            res = subprocess.run([sys.executable, "-I", str(judge / "changes.py"), "--repo", str(changes.REPO_ROOT),
                                  "--files", ".github/script/ci/reuse_main.py", "--event", "pull_request",
                                  "--npu-judge"],
                                 cwd=tmp, capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("npu=false", res.stdout.splitlines())


class QueueJudge(unittest.TestCase):
    """npu as main's copy judges a merge queue entry (--queue-judge, add_npu
    queue): CI no package build or NPU test job runs, as for a pull request,
    and NPU test code its pull request's own run tested on the NPU build and
    test nothing there; anything else keeps the pull request's selection.
    A pull request keeps running its NPU tests for NPU test code."""

    # CI that decides and reports, as AddNpu's, and the CI #1541 changed.
    CI = ((".github/script/ci/changes.py",), (".github/script/ci/devkit_swap.py",),
          (".github/actions/detect-changes/action.yml", ".github/script/ci/reuse_main.py"),
          (".github/script/ci/hipep_machines.py", ".github/hipep-machines.json"),
          (".github/workflows/devkit-engines.yml", ".github/script/ci/devkit_stage.py"),
          (".github/script/ci/changes.py", ".github/script/ci/test_changes.py", "docs/index.md"))
    # NPU test code no package is built from (NPU_TEST_FILES): the harness,
    # a suite, the test assets, the API test scripts, alone or beside the CI
    # unit tests (nothing for either judge), documentation and CI the judge
    # skips; #1563 was the second.
    TEST_CODE = ((".github/script/npu_test/harness.py",),
                 (".github/script/npu_test/suites/chat.py", ".github/script/ci/test_chat_suite.py",
                  ".github/script/npu_test/README.md"),
                 (".github/script/npu_test/plan.py", ".github/script/ci/changes.py",
                  ".github/script/ci/test_plan.py"),
                 (".github/script/npu_test/suites/shutdown.py",),
                 (".github/script/npu_test/assets/d3_goldens.jsonl",), ("src/test/d3_video/fixtures/anim.gif",),
                 ("src/test/openai_api_test/test_errors.py", "src/test/openai_api_test/README.md"),
                 ("src/test/openai_usage/test_usage_contract.py",))

    def judge(self, files, event="merge_group", git=None) -> changes.Decision:
        d = changes.decide(None if files is None else list(files), git,
                           pull_request=event in ("pull_request", "merge_group"), judged=True)
        d.pull_request, d.merge_group = event == "pull_request", event == "merge_group"
        changes.add_npu(d, None if files is None else list(files), git, queue=event != "pull_request")
        return d

    def test_ci_only_builds_and_tests_nothing(self):
        for files in self.CI:
            with self.subTest(files=files):
                d = self.judge(files)
                self.assertTrue(d.run_tests)
                self.assertIs(d.npu, False, d.reasons)
                self.assertIn("neither the packages the NPU test jobs test nor how they test them", d.reasons[-1])
                self.assertIn("-> the merge queue entry builds no package and runs no NPU test job (as main's copy "
                              "judges it); the nightly tests main whole", d.reasons[-1])
                self.assertEqual(d.outputs()["npu"], "false")

    def test_npu_test_code_runs_on_the_pull_request_only(self):
        for files in self.TEST_CODE:
            with self.subTest(files=files):
                entry = self.judge(files)
                self.assertTrue(entry.run_tests)
                self.assertIs(entry.npu, False, entry.reasons)
                self.assertIn("NPU test code its pull request's run tested on the NPU (NPU_TEST_FILES, e.g. "
                              f"{files[0]})", entry.reasons[-1])
                self.assertIn("the merge queue entry builds no package and runs no NPU test job", entry.reasons[-1])
                pull = self.judge(files, event="pull_request")
                self.assertIs(pull.npu, True, pull.reasons)
                self.assertIn(f"{files[0]}: the NPU test jobs run or read it (NPU_TEST_FILES) -> the pull request "
                              "runs its product builds and NPU test jobs", pull.reasons[-1])
        # Both kinds in one entry: the line counts each.
        d = self.judge((".github/script/ci/changes.py", ".github/script/npu_test/harness.py",
                        ".github/script/npu_test/run.py"))
        self.assertIs(d.npu, False)
        self.assertIn("3 changed file(s): 1 alters neither the packages the NPU test jobs test nor how they test "
                      "them (e.g. .github/script/ci/changes.py); 2 are NPU test code", d.reasons[-1])

    def test_anything_else_keeps_the_pull_requests_selection(self):
        # Product code, the catalog, the prebuilt binaries, the dev kit, the
        # builds, the npu-test and install-package actions, an MSI or .deb
        # input: beside NPU test code, the entry runs as its pull request did.
        for path, why in (("src/server/server.cpp", "a product package is built from it"),
                          ("src/model_list.json", "a product package is built from it"),
                          ("src/lib/xrt/qwen3_npu.dll", "a product package is built from it"),
                          ("src/xclbins/Qwen3-0.6B-NPU2/attn.xclbin", "a product package is built from it"),
                          ("flm-dev-kit/FLM_DLL/detail/qwen3_npu/qwen3_npu.cpp", "stages dev-kit files"),
                          (".github/workflows/lin-build.yml", "models-from-source"),
                          (".github/actions/npu-test/action.yml", "models-from-source"),
                          (".github/actions/install-package/action.yml", "npu_runs_closure"),
                          (".github/actions/devkit-stage-apply/action.yml", "npu_runs_closure"),
                          (".github/script/ci/msi_smoke.py", "msi, deb"), ("debian/control", "msi, deb")):
            with self.subTest(path=path):
                d = self.judge([".github/script/npu_test/harness.py", path])
                self.assertIs(d.npu, True)
                self.assertIn(why, d.reasons[-1])
                self.assertIn("-> the merge queue entry runs its product builds and NPU test jobs", d.reasons[-1])
        # The changed files unknown, or none selected (documentation alone).
        self.assertIn("the changed files are unknown", self.judge(None).reasons[-1])
        d = self.judge(["docs/index.md"])
        self.assertFalse(d.run_tests)
        self.assertIs(d.npu, True)

    def test_build_and_test(self):
        # The NPU job wiring keeps the tests; changes and summary do not.
        for old, new, npu in (("run: echo detect", "run: echo detect --fast", False),
                              ("run: echo summary", "run: echo summary2", False),
                              ("run: echo windows", "run: echo windows2", True),
                              ("            .github/script\n", "            .github/script\n            src/test\n",
                               True),
                              ("variants: XRT-portable", "variants: XRT", True)):
            with self.subTest(new=new):
                d = self.judge([changes.BUILD_AND_TEST, ".github/script/npu_test/harness.py"],
                               git=bat_git(NPU_BAT.replace(old, new)))
                self.assertIs(d.npu, npu, d.reasons)
        self.assertIs(self.judge([changes.BUILD_AND_TEST]).npu, True)

    def test_each_judge_its_own_event(self):
        # --npu-judge judges a pull request, --queue-judge its merge queue
        # entry; either on the other event (or a push) runs the tests.
        for event, queue in (("merge_group", False), ("pull_request", True), ("push", True), ("push", False)):
            with self.subTest(event=event, queue=queue):
                d = changes.decide([".github/script/ci/changes.py"], pull_request=event != "push", judged=True)
                d.pull_request, d.merge_group = event == "pull_request", event == "merge_group"
                changes.add_npu(d, [".github/script/ci/changes.py"], queue=queue)
                self.assertIs(d.npu, True)
                self.assertIn("not a merge queue entry" if queue else "not a pull request", d.reasons[-1])

    def test_every_other_output_is_the_pull_requests(self):
        # A judged entry keeps its pull request's selection in every output
        # but npu and build (only a pull request may test main's packages).
        for files in self.CI[:2] + self.TEST_CODE[:3] + ((".github/script/npu_test/harness.py",
                                                         "src/server/server.cpp"),):
            with self.subTest(files=files):
                pull = cli("--files", *files, "--event", "pull_request", "--npu-judge")
                entry = cli("--files", *files, "--event", "merge_group", "--queue-judge")
                self.assertEqual({k for k in pull if pull[k] != entry[k]} - {"build"},
                                 {"npu"} if pull["npu"] != entry["npu"] else set())

    def test_the_cli(self):
        harness = ("--files", ".github/script/npu_test/harness.py")
        self.assertEqual(cli(*harness, "--event", "merge_group", "--queue-judge")["npu"], "false")
        self.assertEqual(cli(*harness, "--event", "pull_request", "--npu-judge")["npu"], "true")
        self.assertEqual(cli(*harness, "--event", "pull_request", "--queue-judge")["npu"], "true")
        self.assertEqual(cli(*harness, "--event", "merge_group", "--npu-judge")["npu"], "true")
        self.assertNotIn("npu", cli(*harness, "--event", "merge_group"))
        res = subprocess.run([sys.executable, str(HERE / "changes.py"), *harness, "--event", "merge_group",
                              "--npu-judge", "--queue-judge"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("give one", res.stderr)

    def test_mains_copy_runs_on_its_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            judge = Path(tmp) / ".github/script/ci"
            shutil.copytree(HERE, judge, ignore=shutil.ignore_patterns("test_*", "fixtures", "__pycache__"))
            res = subprocess.run([sys.executable, "-I", str(judge / "changes.py"), "--repo", str(changes.REPO_ROOT),
                                  "--files", ".github/script/npu_test/suites/chat.py", "--event", "merge_group",
                                  "--queue-judge"],
                                 cwd=tmp, capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("npu=false", res.stdout.splitlines())


class NpuJudgeStep(unittest.TestCase):
    """Build and Test's "Judge the NPU tests from main's copy": main's copy
    of changes.py judges, never the pull request's or the merge queue
    entry's; run is "false" for a pull request it judges CI only, and for an
    entry it judges CI or NPU test code only, and "Find main's packages"
    does not run for it; until main's changes.py has the judge (--npu-judge
    for a pull request, --queue-judge for an entry), the tests run.
    CI_ONLY_NPU "run" turns the pull request's judge off, CI_MQ_JUDGE "off"
    the entry's."""

    @classmethod
    def setUpClass(cls):
        cls.wf = mq.read(WORKFLOW)
        cls.changes = mq.job(cls.wf, "changes")
        cls.step = mq.step(cls.changes, STEP)
        cls.reuse = mq.step(cls.changes, "Find main's packages")

    def test_main_judges(self):
        self.assertIn("        id: npu-judge\n", self.step)
        self.assertEqual(mq.value(self.step, "continue-on-error", 8), "true")
        self.assertIn('git archive --prefix=.github/script/ci/ origin/main:.github/script/ci | tar -x -C "${judge}"',
                      self.step)
        call = self.step.split('python3 -I "${ci}/changes.py"', 1)[1].split(");", 1)[0]
        self.assertEqual(set(re.findall(r"(--[a-z-]+)", call)), {"--base", "--head", "--event", "--repo"})
        self.assertIn('--event "${EVENT}"', call)
        self.assertTrue(call.rstrip().endswith('"${FLAG}"'), call)
        self.assertIn('grep -q -- "${FLAG}" "${ci}/changes.py"', self.step)
        text = (HERE / "changes.py").read_text(encoding="utf-8")
        self.assertIn('"--npu-judge"', text)
        self.assertIn('"--queue-judge"', text)
        # After the build judge, before the reuse it holds back.
        self.assertLess(self.changes.index("- name: Judge the build from main's copy"),
                        self.changes.index(f"- name: {STEP}"))
        self.assertLess(self.changes.index(f"- name: {STEP}"), self.changes.index("- name: Find main's packages"))

    def test_its_inputs(self):
        # The event and the judge's flag by event; the base and head are the
        # event-aware pair (test_merge_queue checks them on every event): an
        # entry's own change, merge_group.base_sha to its head.
        event, flag = mq.value(self.step, "EVENT", 10), mq.value(self.step, "FLAG", 10)
        base, head = mq.value(self.step, "BASE", 10), mq.value(self.step, "HEAD", 10)
        for name, want_flag, want_base, want_head in (("pull_request", "--npu-judge", "b" * 40, "c" * 40),
                                                      ("merge_group", "--queue-judge", "a" * 40, "d" * 40)):
            with self.subTest(event=name):
                ctx = mq.context(name)
                self.assertEqual(mq.text(mq.render(event, ctx)), name)
                self.assertEqual(mq.text(mq.render(flag, ctx)), want_flag)
                self.assertEqual(mq.text(mq.render(base, ctx)), want_base)
                self.assertEqual(mq.text(mq.render(head, ctx)), want_head)

    def test_when_it_runs(self):
        # A pull request unless CI_ONLY_NPU is "run"; a merge queue entry
        # unless CI_MQ_JUDGE is "off" (the legacy value: today's queue, never
        # judged); never another event, a release or a run with nothing to test.
        cond = mq.value(self.step, "if", 8)
        for event in mq.EVENTS:
            for variables in ({}, {"CI_ONLY_NPU": "skip"}, {"CI_ONLY_NPU": "run"}, {"CI_MQ_JUDGE": "on"},
                              {"CI_MQ_JUDGE": "off"}, {"CI_ONLY_NPU": "run", "CI_MQ_JUDGE": "on"},
                              {"CI_ONLY_NPU": "skip", "CI_MQ_JUDGE": "off"}):
                for run in ("true", "false"):
                    with self.subTest(event=event, variables=variables, run=run):
                        ctx = mq.context(event, variables=variables)
                        ctx["steps"] = {"detect": {"outputs": {"run": run}}}
                        want = run == "true" and (
                            (event == "pull_request" and variables.get("CI_ONLY_NPU") != "run")
                            or (event == "merge_group" and variables.get("CI_MQ_JUDGE") != "off"))
                        self.assertEqual(mq.truthy(mq.evaluate(cond, ctx)), want)
                        ctx["inputs"] = {"release": True}
                        self.assertFalse(mq.truthy(mq.evaluate(cond, ctx)))

    def test_what_it_sets(self):
        outputs = self.changes.split("    outputs:\n", 1)[1].split("    steps:\n", 1)[0]
        run = re.search(r"^      run: (.+)$", outputs, re.M).group(1)
        only = re.search(r"^      ci-only: (.+)$", outputs, re.M).group(1)
        for event in ("pull_request", "merge_group"):
            for npu, detect, want_run, want_only in (("false", "true", "false", True),
                                                     ("true", "true", "true", False),
                                                     ("", "true", "true", False), ("", "false", "false", False)):
                with self.subTest(event=event, npu=npu, detect=detect):
                    ctx = mq.context(event)
                    ctx["steps"] = {"npu-judge": {"outputs": {"npu": npu}}, "detect": {"outputs": {"run": detect}}}
                    self.assertEqual(mq.render(run, ctx), want_run)
                    self.assertEqual(mq.render(only, ctx), want_only)
        # No reuse for it: with run "false" and no reuse run, nothing builds and no NPU job runs.
        cond = mq.value(self.reuse, "if", 8)
        ctx = mq.context("pull_request", variables={"CI_REUSE_MAIN_PACKAGES": "on"})
        ctx["steps"] = {"judge": {"outputs": {"build": "false"}}, "npu-judge": {"outputs": {"npu": "false"}},
                        "detect": {"outputs": {"run": "true", "source": "false", "devkit-stage": "false",
                                               "msi": "false"}}}
        self.assertFalse(mq.truthy(mq.evaluate(cond, ctx)))
        ctx["steps"]["npu-judge"]["outputs"]["npu"] = ""
        self.assertTrue(mq.truthy(mq.evaluate(cond, ctx)))

    def test_every_npu_test_job_waits_for_a_build_or_main_packages(self):
        # What makes run "false" enough: an NPU test job runs only after a
        # package build that run holds back succeeded, or on main's packages
        # (reuse-run), which the judge holds back too.
        text = mq.read(WORKFLOW)
        builds = changes.build_bat_jobs(text)
        for job in sorted(changes.npu_bat_jobs(text) - set(changes.NPU_GATE_JOBS)):
            cond = mq.value(mq.job(text, job), "if", 4)
            with self.subTest(job=job):
                waits = [b for b in builds if f"needs.{b}.result == 'success'" in cond]
                self.assertTrue(waits, f"{job} runs without a package build")
                for b in waits:
                    if f"needs.{b}.result == 'skipped'" in cond:
                        self.assertIn("needs.changes.outputs.reuse-run != ''", cond)
                # Each build it waits for runs only on run "true", or, for the
                # extension builds, on source "true", which a CI-only verdict
                # rules out (add_npu: no models-from-source job).
                for b in waits:
                    build = mq.job(text, b)
                    self.assertTrue("needs.changes.outputs.run == 'true'" in build
                                    or "needs.changes.outputs.source == 'true'" in build, b)

    def test_summary_says_so(self):
        summary = mq.job(self.wf, "summary")
        step = mq.step(summary, "Main's packages")
        self.assertIn("CI_ONLY: ${{ needs.changes.outputs.ci-only }}", step)
        self.assertIn("::notice title=CI only::", step)
        self.assertIn("::notice title=Merge queue: nothing to test::", step)
        cond = mq.value(step, "if", 8)
        for event in mq.EVENTS:
            with self.subTest(event=event):
                self.assertEqual(mq.truthy(mq.render(cond, mq.context(event))),
                                 event in ("pull_request", "merge_group"))

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_summary_notes(self):
        # The pull request's note says whether its queue entry will run the
        # tests (CI_MQ_JUDGE); the entry's says it ran none and why. Neither
        # fails the job.
        step = mq.step(mq.job(self.wf, "summary"), "Main's packages")
        script = "\n".join(l[10:] for l in step.split("        run: |\n", 1)[1].splitlines())
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        for event, judge, want, unwanted in (
                ("pull_request", "", "its merge queue entry will not either (CI_MQ_JUDGE)", "runs them before"),
                ("pull_request", "on", "its merge queue entry will not either (CI_MQ_JUDGE)", "runs them before"),
                ("pull_request", "off", "its merge queue entry runs them before it merges", "will not either"),
                ("merge_group", "", "so this entry built no package and ran no NPU test job", "CI only,")):
            with self.subTest(event=event, judge=judge):
                summary = tmp / f"{event}-{judge}.md"
                env = {"PATH": os.environ["PATH"], "EVENT": event, "CI_ONLY": "true", "MQ_JUDGE": judge,
                       "GITHUB_STEP_SUMMARY": str(summary)}
                res = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], env=env,
                                     capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn(want, res.stdout)
                self.assertNotIn(unwanted, res.stdout)
                self.assertIn(want, summary.read_text(encoding="utf-8"))

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar") and shutil.which("git"),
                         "needs bash, tar and git")
    def test_the_script_of_the_step(self):
        # Run as the runner runs it, in a checkout whose own changes.py would
        # fail: main's copy judges a change to changes.py CI only on a pull
        # request and in the merge queue, and one beside the npu_test harness
        # CI and NPU test code only in the merge queue alone; a main without
        # the event's judge (--npu-judge, --queue-judge), one whose copy fails
        # or one that cannot be read runs the tests.
        script = "\n".join(l[10:] for l in self.step.split("        run: |\n", 1)[1].splitlines())
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        work, hooks, bin_dir = tmp / "work", tmp / "hooks", tmp / "bin"
        hooks.mkdir()
        bin_dir.mkdir()
        shutil.copytree(HERE, work / ".github/script/ci", ignore=shutil.ignore_patterns("test_*", "fixtures",
                                                                                        "__pycache__"))
        for part in ("workflows", "actions"):
            shutil.copytree(HERE.parents[1] / part, work / ".github" / part)
        script_ci = work / ".github/script/ci/changes.py"

        def posix(path) -> str:
            # Git Bash (Windows): its tar cannot -C into C:\..., so the
            # runner's paths go in as /c/...; elsewhere as they are.
            if os.name != "nt" or not shutil.which("cygpath"):
                return str(path)
            return subprocess.run(["cygpath", "-u", str(path)], capture_output=True, text=True,
                                  check=True).stdout.strip()

        # python3, as on the runner (on Windows it may be the store's stub).
        (bin_dir / "python3").write_text(f'#!/bin/sh\nexec "{posix(sys.executable)}" "$@"\n', encoding="utf-8")
        (bin_dir / "python3").chmod(0o755)

        def git(*args, check=True):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c",
                                   "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c",
                                   f"core.hooksPath={hooks}", *args], cwd=work, capture_output=True,
                                  text=True, check=check).stdout.strip()

        def commit_on(base, text, message, harness=False):
            git("checkout", "-q", "--detach", base)
            script_ci.write_text(text, encoding="utf-8")
            if harness:
                path = work / ".github/script/npu_test/harness.py"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# the npu_test harness\n", encoding="utf-8")
                git("add", str(path))
            git("commit", "-q", "-am", message)
            return git("rev-parse", "HEAD")

        git("init", "-q", "-b", "main")
        git("add", "-A")
        git("commit", "-q", "-m", "main")
        main = git("rev-parse", "HEAD")
        old = commit_on(main, "print('npu=false')\n", "a main without either judge")
        # The main #1553 left: a pull request's judge, no merge queue entry's.
        pr_only = commit_on(main, "# --npu-judge\nprint('npu=false')\n", "a main without the queue's judge")
        broken = commit_on(main, "# --npu-judge --queue-judge\nraise SystemExit(3)\n", "a main whose judge fails")
        # The pull request: it changes changes.py alone, and its copy must not
        # run; the second also changes the npu_test harness.
        head = commit_on(main, "raise SystemExit('the pull request copy ran')\n", "the pull request")
        tests = commit_on(main, "raise SystemExit('the pull request copy ran')\n", "and its tests", harness=True)

        def run(origin_main, event="pull_request", change=head):
            if origin_main:
                git("update-ref", "refs/remotes/origin/main", origin_main)
            else:
                git("update-ref", "-d", "refs/remotes/origin/main", check=False)
            runner = Path(tempfile.mkdtemp(dir=tmp))
            out = runner / "output"
            out.write_text("", encoding="utf-8")
            # The step's EVENT and FLAG, as GitHub sets them on the event.
            flag = mq.text(mq.render(mq.value(self.step, "FLAG", 10), mq.context(event)))
            env = {"PATH": os.environ["PATH"], "HOME": str(tmp), "RUNNER_TEMP": posix(runner),
                   "GITHUB_WORKSPACE": str(work), "GITHUB_OUTPUT": str(out), "BASE": main, "HEAD": change,
                   "EVENT": event, "FLAG": flag}
            res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c",
                                  f'PATH="{posix(bin_dir)}:$PATH"\n{script}'], cwd=work,
                                 env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertNotIn("the pull request copy ran", res.stdout + res.stderr)
            return dict(l.split("=", 1) for l in out.read_text(encoding="utf-8").splitlines()), res.stdout

        values, log = run(main)
        self.assertEqual(values, {"npu": "false"}, log)
        self.assertIn("NPU judge: main's copy says npu=false", log)
        self.assertIn("changes: NPU tests: 1 changed file(s), e.g. .github/script/ci/changes.py", log)
        values, log = run(old)
        self.assertEqual(values, {"npu": "true"}, log)
        self.assertIn("main's changes.py has no --npu-judge yet", log)
        values, log = run(broken)
        self.assertEqual(values, {"npu": "true"}, log)
        self.assertIn("::warning::NPU judge: main's changes.py failed", log)
        values, log = run("")
        self.assertEqual(values, {"npu": "true"}, log)
        self.assertIn("main's .github/script/ci cannot be read", log)
        # The npu_test harness beside it: the pull request runs its NPU tests.
        values, log = run(main, change=tests)
        self.assertEqual(values, {"npu": "true"}, log)
        self.assertIn(".github/script/npu_test/harness.py: the NPU test jobs run or read it", log)

        # The merge queue entry: CI and NPU test code its pull request's run
        # tested build and test nothing there.
        for change in (head, tests):
            values, log = run(main, "merge_group", change)
            self.assertEqual(values, {"npu": "false"}, log)
            self.assertIn("NPU judge: main's copy says npu=false", log)
            self.assertIn("-> the merge queue entry builds no package and runs no NPU test job", log)
        self.assertIn("1 is NPU test code its pull request's run tested on the NPU", log)
        # The bootstrap: a main without --queue-judge (this change's own
        # entry: main's copy then has the pull request's judge alone), whose
        # copy fails or that cannot be read runs the tests, as before.
        for origin_main, words in ((pr_only, "main's changes.py has no --queue-judge yet: the NPU tests run"),
                                   (old, "main's changes.py has no --queue-judge yet: the NPU tests run"),
                                   (broken, "::warning::NPU judge: main's changes.py failed"),
                                   ("", "main's .github/script/ci cannot be read")):
            with self.subTest(origin_main=origin_main):
                values, log = run(origin_main, "merge_group", tests)
                self.assertEqual(values, {"npu": "true"}, log)
                self.assertIn(words, log)
        # The main #1553 left judges a pull request as before.
        values, log = run(pr_only)
        self.assertEqual(values, {"npu": "false"}, log)


if __name__ == "__main__":
    unittest.main()
