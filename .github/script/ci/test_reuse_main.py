# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for reuse_main.py: python3 -m unittest test_reuse_main (from .github/script/ci)."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reuse_main  # noqa: E402

REPO = "ROCm/FastFlowLM"
NOW = datetime(2026, 12, 14, 12, tzinfo=timezone.utc)
WORKFLOW = HERE.parents[1] / "workflows" / "build-and-test.yml"


def stamp(delta: timedelta) -> str:
    return (NOW + delta).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeApi:
    """main_runs, jobs and artifacts from tables; records the runs it looked at."""

    def __init__(self):
        self.runs, self.job_table, self.artifact_table, self.asked = [], {}, {}, []

    def add_run(self, run_id, sha, event="push", branch="main", repo=REPO, head_repo=REPO,
                jobs=None, artifacts=None):
        self.runs.append({"id": run_id, "head_sha": sha, "event": event, "head_branch": branch,
                          "repository": {"full_name": repo}, "head_repository": {"full_name": head_repo}})
        self.job_table[run_id] = jobs if jobs is not None else [
            {"name": f"{p} (x)", "status": "completed", "conclusion": "success"} for p in reuse_main.BUILD_JOBS]
        self.artifact_table[run_id] = artifacts if artifacts is not None else [
            {"name": a.format(sha=sha), "expired": False, "expires_at": stamp(timedelta(days=7))}
            for a in reuse_main.ARTIFACTS]

    def main_runs(self):
        return list(reversed(self.runs))

    def jobs(self, run_id):
        self.asked.append(run_id)
        return self.job_table[run_id]

    def artifacts(self, run_id):
        return self.artifact_table[run_id]


class Resolve(unittest.TestCase):
    """A throwaway repository: main (first parents) and a pull request merged
    into it the way GitHub's refs/pull/<n>/merge is."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.git("init", "-q", "-b", "main")
        self.write("src/server/server.cpp", "int main() {}\n")
        self.main = [self.commit()]
        self.api = FakeApi()
        self.log = []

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

    def on_main(self, rel, text="x\n"):
        self.git("checkout", "-q", "main")
        self.write(rel, text)
        self.main.append(self.commit())
        return self.main[-1]

    def merge(self, *changed):
        """The pull request (changed files, from main's first commit) merged
        into main's tip: the merge commit's sha."""
        self.git("checkout", "-q", "-b", "pr", self.main[0])
        for rel in changed:
            self.write(rel, "pr\n")
        self.commit()
        self.git("checkout", "-q", "--detach", "main")
        self.git("merge", "-q", "--no-ff", "-m", "merge", "pr")
        return self.git("rev-parse", "HEAD")

    def resolve(self, head, **kw):
        return reuse_main.resolve(self.api, self.repo, REPO, head, now=NOW, log=self.log.append, **kw)

    def test_main_tip_with_packages(self):
        self.api.add_run(1, self.main[0])
        head = self.merge(".github/script/npu_test/harness.py", "docs/a.md")
        self.assertEqual(self.resolve(head), {"run-id": "1", "sha": self.main[0]})

    def test_older_run_across_commits_that_build_nothing(self):
        self.api.add_run(1, self.main[0])
        self.on_main("docs/b.md")
        tip = self.on_main(".github/script/npu_test/suites/chat.py")
        self.api.add_run(2, tip, jobs=[{"name": "Windows XRT / build (XRT)", "status": "in_progress",
                                        "conclusion": None}])
        head = self.merge("src/test/openai_api_test/test_x.py")
        self.assertEqual(self.resolve(head)["run-id"], "1")
        self.assertIn(2, self.api.asked)

    def test_a_build_input_on_main_since_stops_the_walk(self):
        self.api.add_run(1, self.main[0])
        self.on_main("src/server/server.cpp", "int main() { return 1; }\n")
        head = self.merge("docs/a.md")
        self.assertIsNone(self.resolve(head))
        self.assertEqual(self.api.asked, [])
        self.assertTrue(any("src/server/server.cpp" in l for l in self.log))

    def test_a_build_input_in_the_pull_request(self):
        # changes.py would not ask, but the merge commit is checked as a whole.
        self.api.add_run(1, self.main[0])
        head = self.merge("src/common/x.cpp")
        self.assertIsNone(self.resolve(head))

    def test_runs_that_do_not_count(self):
        sha = self.main[0]
        self.api.add_run(1, sha, head_repo="someone/FastFlowLM")
        self.api.add_run(2, sha, repo="someone/FastFlowLM")
        self.api.add_run(3, sha, event="pull_request")
        self.api.add_run(4, sha, event="workflow_dispatch")
        self.api.add_run(5, sha, branch="feature")
        failed = [{"name": f"{p} (x)", "status": "completed", "conclusion": "success"}
                  for p in reuse_main.BUILD_JOBS[1:]]
        self.api.add_run(6, sha, jobs=failed + [{"name": "Linux XRT portable / build (x)",
                                                 "status": "completed", "conclusion": "failure"}])
        self.api.add_run(7, sha, jobs=failed)  # no Linux XRT build at all
        head = self.merge("docs/a.md")
        self.assertIsNone(self.resolve(head))
        self.assertEqual(sorted(self.api.asked), [6, 7])
        # A schedule run (the nightly) counts.
        self.api.add_run(8, sha, event="schedule")
        self.assertEqual(self.resolve(head)["run-id"], "8")

    def test_artifacts_missing_expired_or_expiring(self):
        sha = self.main[0]
        good = [{"name": a.format(sha=sha), "expired": False, "expires_at": stamp(timedelta(days=3))}
                for a in reuse_main.ARTIFACTS]
        self.api.add_run(1, sha, artifacts=good[1:])
        self.api.add_run(2, sha, artifacts=good[:-1] + [dict(good[-1], expired=True)])
        self.api.add_run(3, sha, artifacts=good[:-1] + [dict(good[-1], expires_at=stamp(timedelta(hours=2)))])
        # The Windows names carry the run's own commit.
        self.api.add_run(4, sha, artifacts=good[:2] + [{"name": a.format(sha="0" * 40), "expired": False,
                                                       "expires_at": stamp(timedelta(days=3))}
                                                      for a in reuse_main.ARTIFACTS[2:]])
        head = self.merge("docs/a.md")
        self.assertIsNone(self.resolve(head))
        self.api.add_run(5, sha, artifacts=good)
        self.assertEqual(self.resolve(head)["run-id"], "5")

    def test_search_depth(self):
        self.api.add_run(1, self.main[0])
        for i in range(3):
            self.on_main(f"docs/{i}.md")
        head = self.merge("docs/a.md")
        self.assertIsNone(self.resolve(head, max_commits=2))
        self.assertEqual(self.resolve(head, max_commits=4)["run-id"], "1")

    def test_git_cannot_answer(self):
        self.api.add_run(1, self.main[0])
        self.assertIsNone(self.resolve("no-such-commit"))

    def test_main_never_fails_the_job(self):
        class Broken(FakeApi):
            def main_runs(self):
                raise reuse_main.ReuseError("HTTP 502")
        out = io.StringIO()
        real = reuse_main.Api
        reuse_main.Api = lambda *a, **k: Broken()
        try:
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(out):
                target = Path(tmp) / "out"
                os.environ["GITHUB_OUTPUT"] = str(target)
                try:
                    rc = reuse_main.main(["--repository", REPO, "--repo", str(self.repo), "--github-output"])
                finally:
                    del os.environ["GITHUB_OUTPUT"]
                self.assertFalse(target.exists())
        finally:
            reuse_main.Api = real
        self.assertEqual(rc, 0)
        self.assertIn("::warning::", out.getvalue())


class Workflow(unittest.TestCase):
    """What build-and-test.yml must keep for the reuse to be sound."""

    def setUp(self):
        self.text = WORKFLOW.read_text(encoding="utf-8")

    def job(self, name):
        m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", self.text, re.M | re.S)
        self.assertIsNotNone(m, name)
        return m.group(1)

    def test_names_match_the_builds(self):
        for job, prefix in (("build-lin-xrt-portable", "Linux XRT portable"),
                            ("build-lin-hrx-portable", "Linux HRX portable"),
                            ("build-win-xrt", "Windows XRT"), ("build-win-hrx", "Windows HRX")):
            with self.subTest(job=job):
                self.assertIn(f"    name: {prefix}\n", self.job(job))
                self.assertIn(f"{prefix} / build", reuse_main.BUILD_JOBS)
                self.assertIn("needs.changes.outputs.reuse-run == ''", self.job(job))

    def test_reuse_only_on_a_pull_request(self):
        step = self.text[self.text.index("- name: Find main's packages"):]
        step = step[:step.index("\n\n")]
        for need in ("github.event_name == 'pull_request'", "!inputs.release",
                     "vars.CI_REUSE_MAIN_PACKAGES != 'off'", "steps.detect.outputs.build == 'false'"):
            with self.subTest(need=need):
                self.assertIn(need, step)

    def test_test_jobs_download_from_the_reused_run(self):
        for job, artifact in (("test-lin-xrt-portable", "portable"), ("test-lin-hrx-portable", "HRX-portable"),
                              ("test-win-xrt", "fastflowlm-windows-"), ("test-win-hrx", "HRX-fastflowlm-windows-"),
                              ("test-win-hipep", "fastflowlm-windows-")):
            with self.subTest(job=job):
                body = self.job(job)
                self.assertIn("needs.changes.outputs.reuse-run != ''", body)
                self.assertIn("run-id: ${{ needs.changes.outputs.reuse-run || github.run_id }}", body)
                self.assertIn("actions: read", body)
                self.assertTrue(any(a.startswith(artifact) or artifact in a
                                    for a in reuse_main.ARTIFACTS))


if __name__ == "__main__":
    unittest.main()
