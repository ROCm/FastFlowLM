"""Tests for whether a pull request runs its product builds and NPU test
jobs, as main's copy of changes.py judges it (--npu-judge: add_npu, the NPU
view of build-and-test.yml, npu_runs_closure), and its merge queue entry
(--queue-judge, with pr_npu_run reading the pull request's own runs from the
GitHub API), and for Build and Test's "Judge the NPU tests from main's copy"
step that asks it.

    python -m unittest test_npu_judge
"""
from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carry_verdict  # noqa: E402
import changes  # noqa: E402
import test_merge_queue as mq  # noqa: E402  (the workflow's text and GitHub's expressions)
from test_changes import FakeGit, cli  # noqa: E402

WORKFLOW = HERE.parents[1] / "workflows" / "build-and-test.yml"
STEP = "Judge the NPU tests from main's copy"

# A merge queue entry's ref, its pull request and that pull request's head.
QUEUE_REF = mq.QUEUE_REF
# What a process given a bare environment needs on Windows to open a socket.
WINDOWS_ENV = {k: os.environ[k] for k in ("SYSTEMROOT",) if k in os.environ}
PR, PR_HEAD = 1432, "c" * 40
# A run's jobs (filter=latest): one that ran an NPU test job that passed, a
# draft's (npu-gate held every NPU job; summary passes), one whose summary
# failed.
TESTED = [{"name": "Linux XRT portable / build", "conclusion": "success"},
          {"name": "Test Linux XRT portable", "conclusion": "success"},
          {"name": "Test Windows XRT", "conclusion": "success"}, {"name": "summary", "conclusion": "success"}]
# A pull request's run the NPU scope's Windows XRT gate left Windows XRT out
# of (CI_WIN_XRT_GATE): its Linux XRT passed, its Windows XRT was skipped.
GATED = [{"name": "Linux XRT portable / build", "conclusion": "success"},
         {"name": "Test Linux XRT portable", "conclusion": "success"},
         {"name": "Test Linux XRT portable (chat)", "conclusion": "success"},
         {"name": "Test Windows XRT", "conclusion": "skipped"},
         {"name": "Test Windows XRT (chat)", "conclusion": "skipped"}, {"name": "summary", "conclusion": "success"}]
DRAFT = [{"name": "Linux XRT portable / build", "conclusion": "success"},
         {"name": "Test Linux XRT portable", "conclusion": "skipped"},
         {"name": "Test Windows XRT", "conclusion": "skipped"}, {"name": "summary", "conclusion": "success"}]
FAILED = [{"name": "Test Linux XRT portable", "conclusion": "failure"}, {"name": "summary", "conclusion": "failure"}]


def pr_run(run_id: int, created: str, status: str = "completed", attempt: int = 1, head: str = PR_HEAD,
           event: str = "pull_request") -> dict:
    return {"id": run_id, "created_at": created, "status": status, "run_attempt": attempt, "head_sha": head,
            "event": event}


class FakeApi:
    """GitHub's REST API as pr_npu_run reads it: the pull request, the runs
    of Build and Test on a head and each run's jobs (filter=latest, a page
    at a time). status: path -> an HTTP status to answer it with instead.
    calls: each (path, params) asked."""

    def __init__(self, runs=(), jobs=None, head: str = PR_HEAD, status=None):
        self.runs, self.jobs, self.head = list(runs), dict(jobs or {}), head
        self.status = dict(status or {})
        self.calls: list = []

    def answer(self, path: str, params: dict) -> tuple[int, object]:
        self.calls.append((path, dict(params)))
        if path in self.status:
            return self.status[path], {"message": "no"}
        if path == f"pulls/{PR}":
            return 200, {"number": PR, "head": {"sha": self.head}}
        if path == "actions/workflows/build-and-test.yml/runs":
            return 200, {"workflow_runs": [r for r in self.runs if r["head_sha"] == params.get("head_sha")
                                           and r["event"] == params.get("event", r["event"])]}
        m = re.fullmatch(r"actions/runs/([0-9]+)/jobs", path)
        if m and params.get("filter") == "latest":
            page, per = int(params.get("page", 1)), int(params.get("per_page", 30))
            return 200, {"jobs": self.jobs.get(int(m.group(1)), [])[(page - 1) * per:page * per]}
        return 404, {"message": "Not Found"}

    def get(self, path: str, params=None):
        status, body = self.answer(path, dict(params or {}))
        if status != 200:
            raise changes.GitHubError(f"GitHub API {path}: HTTP {status}")
        return body


class ApiServer:
    """A FakeApi on a local port, for changes.py run as a process
    (GITHUB_API_URL). headers: the Authorization each request sent."""

    def __init__(self, api: FakeApi, repository: str = "ROCm/FastFlowLM"):
        self.api, self.headers = api, []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                outer.headers.append(self.headers.get("Authorization"))
                prefix = f"/repos/{repository}/"
                if url.path == "/moved":
                    status, body = 200, {"moved": True}
                    outer.api.calls.append(("moved", {}))
                elif not url.path.startswith(prefix):
                    status, body = 404, {"message": "Not Found"}
                else:
                    params = {k: v[-1] for k, v in urllib.parse.parse_qs(url.query).items()}
                    status, body = outer.api.answer(url.path[len(prefix):], params)
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                if status in (301, 302):
                    self.send_header("Location", "/moved")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    def env(self, **more) -> dict:
        """A process environment that reads this API, without any proxy."""
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        env.update({"GITHUB_API_URL": self.url, "GH_TOKEN": "token", "GITHUB_REPOSITORY": "ROCm/FastFlowLM"})
        env.update(more)
        return env

    def __enter__(self) -> "ApiServer":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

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
        # The NPU start gate's steps, anchored in two NPU test jobs, are in
        # every one's view but the install tests' (test_early_exit.py).
        for job in jobs - set(changes.NPU_GATE_JOBS):
            with self.subTest(gate=job):
                self.assertEqual("        name: NPU start gate" in view[job], not job.startswith("install-"))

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
    and NPU test code its pull request's own run tested on the NPU (as
    pr_npu_run finds it: npu_run) build and test nothing there; anything
    else keeps the pull request's selection, NPU test code no run of its
    pull request is known to have tested among it. A pull request keeps
    running its NPU tests for NPU test code."""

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
    # What pr_npu_run answers for a pull request whose own run tested its
    # head on the NPU, and for a draft's run.
    TESTED_RUN = ("77", f"run 77 on pull request #{PR}'s head {PR_HEAD[:10]}")
    DRAFT_RUN = (None, f"run 76, the newest completed one on pull request #{PR}'s head {PR_HEAD[:10]}, ran no NPU "
                       "test job that passed (e.g. a draft's run without the run-npu label)")

    def judge(self, files, event="merge_group", git=None, found=TESTED_RUN, asked=None) -> changes.Decision:
        """add_npu's answer; found is what its npu_run answers (None: no
        npu_run), and asked, a list, gets one item per call of it."""
        d = changes.decide(None if files is None else list(files), git,
                           pull_request=event in ("pull_request", "merge_group"), judged=True)
        d.pull_request, d.merge_group = event == "pull_request", event == "merge_group"

        def npu_run():
            if asked is not None:
                asked.append(1)
            return found
        changes.add_npu(d, None if files is None else list(files), git, queue=event != "pull_request",
                        npu_run=None if found is None else npu_run)
        return d

    def test_ci_only_builds_and_tests_nothing(self):
        for files in self.CI:
            with self.subTest(files=files):
                asked: list = []
                d = self.judge(files, asked=asked)
                self.assertTrue(d.run_tests)
                self.assertIs(d.npu, False, d.reasons)
                self.assertRegex(d.reasons[-1], r": [12] (is|are) no part of a package build or an NPU test job "
                                                r"\(e\.g\. \.github/")
                self.assertIn("-> the merge queue entry builds no package and runs no NPU test job (as main's copy "
                              "judges it); they next run with this change on the next pull request or entry that "
                              "runs them, and on the nightly", d.reasons[-1])
                self.assertEqual(d.outputs()["npu"], "false")
                # No NPU test code: its pull request's runs are not read.
                self.assertEqual(asked, [])
                self.assertIs(self.judge(files, found=None).npu, False)

    def test_npu_test_code_its_pull_request_tested_runs_on_the_pull_request_only(self):
        for files in self.TEST_CODE:
            with self.subTest(files=files):
                asked: list = []
                entry = self.judge(files, asked=asked)
                self.assertTrue(entry.run_tests)
                self.assertIs(entry.npu, False, entry.reasons)
                self.assertEqual(asked, [1])
                self.assertIn(f"NPU test code its pull request's own run tested on the NPU (run 77 on pull request "
                              f"#{PR}'s head {PR_HEAD[:10]}; NPU_TEST_FILES, e.g. {files[0]})", entry.reasons[-1])
                self.assertIn("the merge queue entry builds no package and runs no NPU test job", entry.reasons[-1])
                pull = self.judge(files, event="pull_request")
                self.assertIs(pull.npu, True, pull.reasons)
                self.assertIn(f"{files[0]}: the NPU test jobs run or read it (NPU_TEST_FILES) -> the pull request "
                              "runs its product builds and NPU test jobs", pull.reasons[-1])
        # Both kinds in one entry: the line counts each.
        d = self.judge((".github/script/ci/changes.py", ".github/script/npu_test/harness.py",
                        ".github/script/npu_test/run.py"))
        self.assertIs(d.npu, False)
        self.assertIn("3 changed file(s): 1 is no part of a package build or an NPU test job (e.g. "
                      ".github/script/ci/changes.py); 2 are NPU test code", d.reasons[-1])

    def test_npu_test_code_no_run_of_its_pull_request_tested_runs_in_the_queue(self):
        # A draft's run passes summary with every NPU job held, and the pull
        # request can be queued on it before the run marking it ready has a
        # summary: no run found, or none asked for, runs the entry's tests.
        for found, why in ((self.DRAFT_RUN, self.DRAFT_RUN[1]),
                           ((None, "GitHub API pulls/1432: HTTP 502"), "GitHub API pulls/1432: HTTP 502"),
                           (None, "no merge queue ref names its pull request (--queue-ref)")):
            for files in self.TEST_CODE[:3] + ((".github/script/ci/changes.py", ".github/script/npu_test/run.py"),):
                with self.subTest(found=found, files=files):
                    asked: list = []
                    d = self.judge(files, found=found, asked=asked)
                    self.assertIs(d.npu, True, d.reasons)
                    self.assertEqual(asked, [] if found is None else [1])
                    test_code = next(f for f in files if changes.NPU_TEST_FILES.match(f))
                    self.assertIn(f"NPU tests: {test_code}: NPU test code (NPU_TEST_FILES) no run of its pull "
                                  f"request is known to have tested on the NPU ({why}) -> the merge queue entry "
                                  "runs its product builds and NPU test jobs", d.reasons[-1])
                    self.assertEqual(d.outputs()["npu"], "true")
        # Something else runs the entry's tests anyway: nothing is read.
        asked = []
        d = self.judge([".github/script/npu_test/harness.py", "src/server/server.cpp"], asked=asked)
        self.assertIs(d.npu, True)
        self.assertEqual(asked, [])

    def test_anything_else_keeps_the_pull_requests_selection(self):
        # Product code, the catalog, the prebuilt binaries, the dev kit, the
        # builds, the npu-test and install-package actions, an MSI or .deb
        # input: beside NPU test code its pull request tested, the entry runs
        # as its pull request did.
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
        # but npu and build (only a pull request may test main's packages),
        # whether its pull request's run tested its NPU test code or not.
        api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
        with ApiServer(api) as server:
            for files in self.CI[:2] + self.TEST_CODE[:3] + ((".github/script/npu_test/harness.py",
                                                             "src/server/server.cpp"),):
                for found in (True, False):
                    with self.subTest(files=files, found=found):
                        pull = cli("--files", *files, "--event", "pull_request", "--npu-judge", env=server.env())
                        entry = cli("--files", *files, "--event", "merge_group", "--queue-judge",
                                    *(("--queue-ref", QUEUE_REF) if found else ()), env=server.env())
                        self.assertEqual({k for k in pull if pull[k] != entry[k]} - {"build"},
                                         {"npu"} if pull["npu"] != entry["npu"] else set())

    def test_the_cli(self):
        harness = ("--files", ".github/script/npu_test/harness.py")
        tested = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
        # The draft's run, and the one marking it ready, still running.
        draft = FakeApi([pr_run(76, "2026-12-18T19:00:00Z"), pr_run(78, "2026-12-18T21:00:00Z", "in_progress")],
                        {76: DRAFT})
        for api, want in ((tested, "false"), (draft, "true")):
            with ApiServer(api) as server, self.subTest(want=want):
                res = subprocess.run([sys.executable, str(HERE / "changes.py"), *harness, "--event", "merge_group",
                                      "--queue-judge", "--queue-ref", QUEUE_REF], capture_output=True, text=True,
                                     env=server.env(), check=True)
                self.assertIn(f"npu={want}", res.stdout.splitlines())
                self.assertEqual(set(server.headers), {"Bearer token"})
                self.assertIn((f"pulls/{PR}", {}), api.calls)
        self.assertIn("ran no NPU test job that passed", res.stdout)
        # Without --queue-ref no run is known: the entry's tests run.
        self.assertEqual(cli(*harness, "--event", "merge_group", "--queue-judge")["npu"], "true")
        self.assertEqual(cli(*harness, "--event", "pull_request", "--npu-judge")["npu"], "true")
        self.assertEqual(cli(*harness, "--event", "pull_request", "--queue-judge")["npu"], "true")
        self.assertEqual(cli(*harness, "--event", "merge_group", "--npu-judge")["npu"], "true")
        self.assertNotIn("npu", cli(*harness, "--event", "merge_group"))
        for extra, words in ((("--npu-judge", "--queue-judge"), "give one"),
                             (("--npu-judge", "--queue-ref", QUEUE_REF), "--queue-ref is for --queue-judge")):
            with self.subTest(extra=extra):
                res = subprocess.run([sys.executable, str(HERE / "changes.py"), *harness, "--event", "merge_group",
                                      *extra], capture_output=True, text=True)
                self.assertEqual(res.returncode, 2)
                self.assertIn(words, res.stderr)

    def test_mains_copy_runs_on_its_own(self):
        # As the changes job runs it: a copy of .github/script/ci with
        # python3 -I, reading the pull request's runs from the API.
        api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
        with tempfile.TemporaryDirectory() as tmp, ApiServer(api) as server:
            judge = Path(tmp) / ".github/script/ci"
            shutil.copytree(HERE, judge, ignore=shutil.ignore_patterns("test_*", "fixtures", "__pycache__"))
            res = subprocess.run([sys.executable, "-I", str(judge / "changes.py"), "--repo", str(changes.REPO_ROOT),
                                  "--files", ".github/script/npu_test/suites/chat.py", "--event", "merge_group",
                                  "--queue-judge", "--queue-ref", QUEUE_REF],
                                 cwd=tmp, capture_output=True, text=True,
                                 env={"PATH": os.environ["PATH"], **WINDOWS_ENV,
                                      **{k: v for k, v in server.env().items() if k.startswith(("GITHUB_", "GH_"))}})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("npu=false", res.stdout.splitlines())


class PrNpuRun(unittest.TestCase):
    """pr_npu_run: whether the pull request a merge queue entry's ref names
    had its head tested on the NPU by its own run, as the GitHub API shows
    it: the newest completed pull_request run on that head passed summary
    and ran an NPU test job that passed."""

    def ask(self, api, ref=QUEUE_REF):
        return changes.pr_npu_run(api, ref)

    def test_a_run_that_tested_it(self):
        api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
        self.assertEqual(self.ask(api), ("77", f"run 77 on pull request #{PR}'s head {PR_HEAD[:10]}"))
        self.assertEqual(api.calls[:2], [(f"pulls/{PR}", {}),
                                         ("actions/workflows/build-and-test.yml/runs",
                                          {"event": "pull_request", "head_sha": PR_HEAD, "per_page": 100})])
        self.assertEqual(api.calls[2], ("actions/runs/77/jobs", {"filter": "latest", "per_page": 30, "page": 1}))
        # The chat part of a product test job, Test Windows HIPEP and the
        # install tests are NPU test jobs too; a build is not. Linux XRT
        # without Windows XRT is the Windows XRT gate's run (below).
        for name, want in (("Test Linux HRX portable (chat)", "77"), ("Test Windows XRT (chat)", "77"),
                           ("Test Windows HIPEP (stx-halo)", "77"), ("Install test Linux XRT .deb", "77"),
                           ("Linux XRT portable / build", None), ("Test Linux XRT portable (chat)", None)):
            with self.subTest(name=name):
                jobs = [{"name": name, "conclusion": "success"}, {"name": "summary", "conclusion": "success"}]
                self.assertEqual(self.ask(FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: jobs}))[0], want)

    def test_a_run_the_windows_xrt_gate_left_out(self):
        # Its Linux XRT passed and its Windows XRT did not run: the NPU test
        # code was tested on Linux only, so the entry runs its selection
        # (Windows XRT among it). One part of Windows XRT that passed is
        # enough, and so is a run that tested no Linux XRT (Test Windows
        # HIPEP alone).
        run, why = self.ask(FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: GATED}))
        self.assertIsNone(run)
        self.assertEqual(why, f"run 77, the newest completed one on pull request #{PR}'s head {PR_HEAD[:10]}, "
                              "did not run its Test Windows XRT (the Windows XRT gate, CI_WIN_XRT_GATE): the entry "
                              "runs its selection")
        for name in ("Test Windows XRT", "Test Windows XRT (chat)"):
            with self.subTest(name=name):
                jobs = [dict(j, conclusion="success") if j["name"] == name else j for j in GATED]
                self.assertEqual(self.ask(FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: jobs}))[0], "77")
        hipep = [{"name": "Test Windows HIPEP (npu-runners)", "conclusion": "success"},
                 {"name": "Test Linux XRT portable", "conclusion": "skipped"},
                 {"name": "Test Windows XRT", "conclusion": "skipped"}, {"name": "summary", "conclusion": "success"}]
        self.assertEqual(self.ask(FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: hipep}))[0], "77")

    def test_a_drafts_run_tested_nothing(self):
        # Its summary passed with every NPU job held: marked ready, the pull
        # request can be queued on it while the new run has no summary yet.
        for runs in ([pr_run(76, "2026-12-18T19:00:00Z")],
                     [pr_run(76, "2026-12-18T19:00:00Z"), pr_run(78, "2026-12-18T21:00:00Z", "in_progress")],
                     [pr_run(76, "2026-12-18T19:00:00Z"), pr_run(78, "2026-12-18T21:00:00Z", "queued")]):
            with self.subTest(runs=[r["id"] for r in runs]):
                run, why = self.ask(FakeApi(runs, {76: DRAFT, 78: TESTED}))
                self.assertIsNone(run)
                self.assertEqual(why, f"run 76, the newest completed one on pull request #{PR}'s head "
                                      f"{PR_HEAD[:10]}, ran no NPU test job that passed (e.g. a draft's run without "
                                      "the run-npu label)")

    def test_the_newest_completed_run_counts(self):
        # An older run that tested the head does not stand for a newer one
        # that did not; a newer run still at its first attempt is passed
        # over; one being re-run is not, as its result is not known yet.
        tested, draft = pr_run(75, "2026-12-18T18:00:00Z"), pr_run(76, "2026-12-18T19:00:00Z")
        running = pr_run(78, "2026-12-18T21:00:00Z", "in_progress")
        jobs = {75: TESTED, 76: DRAFT, 78: TESTED}
        self.assertIsNone(self.ask(FakeApi([tested, draft], jobs))[0])
        self.assertEqual(self.ask(FakeApi([draft, tested], {75: TESTED, 76: TESTED}))[0], "76")
        self.assertEqual(self.ask(FakeApi([tested, running], jobs))[0], "75")
        rerun = pr_run(78, "2026-12-18T21:00:00Z", "in_progress", attempt=2)
        self.assertEqual(self.ask(FakeApi([tested, rerun], jobs)),
                         (None, f"run 78 on pull request #{PR}'s head {PR_HEAD[:10]} is being re-run: its result "
                                "is not known yet"))
        # The same created_at: the higher run id is the newer.
        self.assertEqual(self.ask(FakeApi([pr_run(75, "2026-12-18T18:00:00Z"), pr_run(79, "2026-12-18T18:00:00Z")],
                                          {75: DRAFT, 79: TESTED}))[0], "79")
        # Runs of another head or event, and a run with no id, are not the pull request's.
        others = [pr_run(80, "2026-12-18T22:00:00Z", head="e" * 40), pr_run(81, "2026-12-18T22:00:00Z",
                                                                             event="workflow_dispatch")]
        self.assertEqual(self.ask(FakeApi([tested] + others, {75: TESTED, 80: DRAFT, 81: DRAFT}))[0], "75")

    def test_a_summary_that_did_not_pass(self):
        for jobs, words in ((FAILED, "did not pass its summary job (failure)"),
                            ([{"name": "summary", "conclusion": "cancelled"}], "(cancelled)"),
                            (TESTED[:-1], "did not pass its summary job (not listed)")):
            with self.subTest(words=words):
                run, why = self.ask(FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: jobs}))
                self.assertIsNone(run)
                self.assertIn(words, why)

    def test_the_jobs_of_a_large_run(self):
        # 30 a page, as GitHub lists a large run's without a 502.
        jobs = [{"name": f"devkit {i}", "conclusion": "success"} for i in range(45)] + TESTED
        api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: jobs})
        self.assertEqual(self.ask(api)[0], "77")
        self.assertEqual([c[1].get("page") for c in api.calls if c[0].endswith("/jobs")], [1, 2])

    def test_what_it_cannot_read_finds_nothing(self):
        self.assertEqual(self.ask(FakeApi(), "refs/heads/main"),
                         (None, "the merge queue ref refs/heads/main names no pull request"))
        self.assertEqual(self.ask(FakeApi(), ""), (None, "the merge queue ref (none) names no pull request"))
        self.assertEqual(self.ask(FakeApi(head="")), (None, f"pull request #{PR} names no head commit"))
        self.assertEqual(self.ask(FakeApi()),
                         (None, f"no completed pull_request run of Build and Test on pull request #{PR}'s head "
                                f"{PR_HEAD[:10]}"))
        for path in (f"pulls/{PR}", "actions/workflows/build-and-test.yml/runs", "actions/runs/77/jobs"):
            with self.subTest(path=path):
                api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED}, status={path: 502})
                self.assertEqual(self.ask(api), (None, f"GitHub API {path}: HTTP 502"))

    def test_the_same_names_as_elsewhere(self):
        # The NPU test jobs as the carried verdict names them; the queue ref
        # as npu-gate reads it, and as GitHub names one.
        self.assertEqual(changes.NPU_TEST_JOB.pattern, carry_verdict.NPU_TEST_JOB.pattern)
        gate = mq.job(mq.read(WORKFLOW), "npu-gate")
        self.assertIn(f'[[ "${{MQ_REF}}" =~ {changes.QUEUE_REF.pattern} ]]', gate)
        m = changes.QUEUE_REF.match("refs/heads/gh-readonly-queue/main/pr-1563-4c2c417ebf10beb8f971ceb8979f315644afe6fd")
        self.assertEqual(m.group(1), "1563")


class GitHubClient(unittest.TestCase):
    """changes.GitHub, the reads pr_npu_run makes: the token, a 5xx tried
    again, no redirect followed."""

    def test_reads(self):
        api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
        with ApiServer(api) as server:
            gh = changes.GitHub("ROCm/FastFlowLM", "token", server.url + "/")
            self.assertEqual(gh.get(f"pulls/{PR}")["head"]["sha"], PR_HEAD)
            runs = gh.get("actions/workflows/build-and-test.yml/runs", {"event": "pull_request", "head_sha": PR_HEAD})
            self.assertEqual([r["id"] for r in runs["workflow_runs"]], [77])
            self.assertEqual(server.headers, ["Bearer token", "Bearer token"])

    def test_tries_a_5xx_again(self):
        api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
        answer = api.answer
        failures = [502]

        def flaky(path, params):
            if failures:
                api.calls.append((path, dict(params)))
                return failures.pop(), {"message": "busy"}
            return answer(path, params)
        api.answer = flaky
        with ApiServer(api) as server, mock.patch.object(changes, "GITHUB_PAUSES", (0, 0)):
            gh = changes.GitHub("ROCm/FastFlowLM", "token", server.url)
            self.assertEqual(gh.get(f"pulls/{PR}")["number"], PR)
            self.assertEqual(len(api.calls), 2)
            # Every try failing: an error, after the pauses.
            api.status[f"pulls/{PR}"] = 503
            with self.assertRaisesRegex(changes.GitHubError, f"GitHub API pulls/{PR}: HTTP 503"):
                gh.get(f"pulls/{PR}")
            self.assertEqual(len(api.calls), 5)

    def test_fails_at_once_on_a_4xx_or_a_redirect(self):
        for status in (404, 301):
            with self.subTest(status=status):
                api = FakeApi(status={f"pulls/{PR}": status})
                with ApiServer(api) as server, mock.patch.object(changes, "GITHUB_PAUSES", (0, 0)):
                    with self.assertRaisesRegex(changes.GitHubError, f"HTTP {status}"):
                        changes.GitHub("ROCm/FastFlowLM", "token", server.url).get(f"pulls/{PR}")
                # Asked once, and a redirect is not followed (it would carry the token).
                self.assertEqual(api.calls, [(f"pulls/{PR}", {})])


class NpuJudgeStep(unittest.TestCase):
    """Build and Test's "Judge the NPU tests from main's copy": main's copy
    of changes.py judges, never the pull request's or the merge queue
    entry's; run is "false" for a pull request it judges CI only, and for an
    entry it judges CI, or NPU test code its pull request's own run tested
    (read from the API through the queue ref), only, and "Find main's
    packages" does not run for it; until main's changes.py has the judge
    (--npu-judge for a pull request, --queue-judge for an entry), the tests
    run. CI_ONLY_NPU "run" turns the pull request's judge off, CI_MQ_JUDGE
    "off" the entry's."""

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
        self.assertTrue(call.rstrip().endswith('"${FLAG}" "${entry[@]}"'), call)
        # The queue ref goes to an entry's judge alone: main's copy has
        # --queue-ref only where it has --queue-judge, and a pull request's
        # judge (#1553's main among them) takes neither.
        self.assertIn('entry=()\n          if [ "${EVENT}" = merge_group ]; then entry=(--queue-ref "${QUEUE_REF}"); fi',
                      self.step)
        self.assertIn('grep -q -- "${FLAG}" "${ci}/changes.py"', self.step)
        text = (HERE / "changes.py").read_text(encoding="utf-8")
        self.assertIn('"--npu-judge"', text)
        self.assertIn('"--queue-judge"', text)
        self.assertIn('"--queue-ref"', text)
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
        queue_ref = mq.value(self.step, "QUEUE_REF", 10)
        for name, want_flag, want_base, want_head, want_ref in (
                ("pull_request", "--npu-judge", "b" * 40, "c" * 40, ""),
                ("merge_group", "--queue-judge", "a" * 40, "d" * 40, QUEUE_REF)):
            with self.subTest(event=name):
                ctx = mq.context(name)
                self.assertEqual(mq.text(mq.render(event, ctx)), name)
                self.assertEqual(mq.text(mq.render(flag, ctx)), want_flag)
                self.assertEqual(mq.text(mq.render(base, ctx)), want_base)
                self.assertEqual(mq.text(mq.render(head, ctx)), want_head)
                self.assertEqual(mq.text(mq.render(queue_ref, ctx)), want_ref)
        # The token reads the pull request and its runs: the changes job
        # may read pull requests and actions, as release.yml grants (and
        # issues, for the NPU scope's opt-in).
        self.assertEqual(mq.value(self.step, "GH_TOKEN", 10), "${{ github.token }}")
        self.assertEqual(mq.permissions(self.changes, 4),
                         {"contents": "read", "actions": "read", "pull-requests": "read", "issues": "read"})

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
        # An entry that tested: nothing about main's packages, which no entry
        # tests (a pull request that built its own says so).
        for event, want in (("merge_group", ""), ("pull_request", "Built this run's own packages (changes build: "
                                                                  "true; CI_REUSE_MAIN_PACKAGES: unset)\n")):
            with self.subTest(event=event, ci_only=False):
                env = {"PATH": os.environ["PATH"], "EVENT": event, "CI_ONLY": "false", "BUILD": "true",
                       "REUSE_RUN": "", "GITHUB_STEP_SUMMARY": str(tmp / "tested.md")}
                res = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], env=env,
                                     capture_output=True, text=True)
                self.assertEqual((res.returncode, res.stdout), (0, want), res.stderr)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar") and shutil.which("git"),
                         "needs bash, tar and git")
    def test_the_script_of_the_step(self):
        # Run as the runner runs it, in a checkout whose own changes.py would
        # fail: main's copy judges a change to changes.py CI only on a pull
        # request and in the merge queue, and one beside the npu_test harness
        # CI and NPU test code only in the merge queue alone, once the API
        # (a local fake, through the queue ref) shows the pull request's own
        # run tested it on the NPU; a main without the event's judge
        # (--npu-judge, --queue-judge), one whose copy fails or one that
        # cannot be read runs the tests.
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
        # The main #1553 left: a pull request's judge, no merge queue entry's
        # (nor --queue-ref, which it would refuse).
        pr_only = commit_on(main, "# --npu-judge\nimport sys\nif '--queue-ref' in sys.argv:\n    raise SystemExit(4)\n"
                                  "print('npu=false')\n", "a main without the queue's judge")
        broken = commit_on(main, "# --npu-judge --queue-judge\nraise SystemExit(3)\n", "a main whose judge fails")
        # The pull request: it changes changes.py alone, and its copy must not
        # run; the second also changes the npu_test harness.
        head = commit_on(main, "raise SystemExit('the pull request copy ran')\n", "the pull request")
        tests = commit_on(main, "raise SystemExit('the pull request copy ran')\n", "and its tests", harness=True)

        def run(origin_main, event="pull_request", change=head, api=None):
            if origin_main:
                git("update-ref", "refs/remotes/origin/main", origin_main)
            else:
                git("update-ref", "-d", "refs/remotes/origin/main", check=False)
            runner = Path(tempfile.mkdtemp(dir=tmp))
            out = runner / "output"
            out.write_text("", encoding="utf-8")
            # The step's EVENT, FLAG and QUEUE_REF, as GitHub sets them on the
            # event, and the API (api, a FakeApi) the runner's token reads.
            flag = mq.text(mq.render(mq.value(self.step, "FLAG", 10), mq.context(event)))
            queue_ref = mq.text(mq.render(mq.value(self.step, "QUEUE_REF", 10), mq.context(event)))
            server = ApiServer(api or FakeApi())
            env = {"PATH": os.environ["PATH"], "HOME": str(tmp), "RUNNER_TEMP": posix(runner),
                   "GITHUB_WORKSPACE": str(work), "GITHUB_OUTPUT": str(out), "BASE": main, "HEAD": change,
                   "EVENT": event, "FLAG": flag, "QUEUE_REF": queue_ref, "GH_TOKEN": "token",
                   "GITHUB_API_URL": server.url, "GITHUB_REPOSITORY": "ROCm/FastFlowLM", **WINDOWS_ENV}
            with server:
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

        # The merge queue entry: CI, and NPU test code its pull request's own
        # run tested on the NPU, build and test nothing there. A CI-only
        # entry reads nothing from the API.
        for change in (head, tests):
            api = FakeApi([pr_run(77, "2026-12-18T20:00:00Z")], {77: TESTED})
            values, log = run(main, "merge_group", change, api)
            self.assertEqual(values, {"npu": "false"}, log)
            self.assertIn("NPU judge: main's copy says npu=false", log)
            self.assertIn("-> the merge queue entry builds no package and runs no NPU test job", log)
            self.assertEqual(api.calls == [], change == head, api.calls)
        self.assertIn(f"1 is NPU test code its pull request's own run tested on the NPU (run 77 on pull request "
                      f"#{PR}'s head {PR_HEAD[:10]}", log)
        # Its pull request's run did not test it (a draft's, the run marking
        # it ready still going), or the API cannot say: the entry's tests run.
        for api, words in ((FakeApi([pr_run(76, "2026-12-18T19:00:00Z"),
                                     pr_run(78, "2026-12-18T21:00:00Z", "in_progress")], {76: DRAFT}),
                            "run 76, the newest completed one on pull request #1432's head cccccccccc, ran no NPU "
                            "test job that passed"),
                           (FakeApi(status={f"pulls/{PR}": 404}), f"GitHub API pulls/{PR}: HTTP 404")):
            with self.subTest(words=words):
                values, log = run(main, "merge_group", tests, api)
                self.assertEqual(values, {"npu": "true"}, log)
                self.assertIn(".github/script/npu_test/harness.py: NPU test code (NPU_TEST_FILES) no run of its "
                              f"pull request is known to have tested on the NPU ({words}", log)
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
        # The main #1553 left judges a pull request as before, given no
        # queue ref.
        values, log = run(pr_only)
        self.assertEqual(values, {"npu": "false"}, log)


if __name__ == "__main__":
    unittest.main()
