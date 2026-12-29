# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for reuse_main.py: python3 -m unittest test_reuse_main (from .github/script/ci)."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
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
import test_merge_queue as mq  # noqa: E402  (the workflow's text and GitHub's expressions)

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

    def test_the_deciding_code_is_no_build_input(self):
        # This runs as main's copy, which judges a pull request's build:
        # changes.py, this script and detect-changes build no package.
        self.api.add_run(1, self.main[0])
        head = self.merge(".github/script/ci/changes.py", ".github/script/ci/reuse_main.py",
                          ".github/actions/detect-changes/action.yml", ".github/script/npu_test/harness.py")
        self.assertEqual(self.resolve(head), {"run-id": "1", "sha": self.main[0]})

    def merge_texts(self, files: dict) -> str:
        """The pull request (these files' texts, from main's tip) merged into
        main's tip: the merge commit's sha."""
        self.git("checkout", "-q", "-B", "pr", self.main[-1])
        for rel, text in files.items():
            self.write(rel, text)
        self.commit()
        self.git("checkout", "-q", "--detach", "main")
        self.git("merge", "-q", "--no-ff", "-m", "merge", "pr")
        return self.git("rev-parse", "HEAD")

    def test_build_and_test_by_the_jobs_that_build(self):
        rel = ".github/workflows/build-and-test.yml"
        text = ("jobs:\n  build-lin-xrt-portable:\n    uses: ./.github/workflows/lin-build.yml\n"
                "  test-lin-xrt-portable:\n    runs-on: linux\n    steps:\n      - run: echo test\n")
        tip = self.on_main(rel, text)
        self.api.add_run(1, tip)
        # A test job's edit: main's packages.
        head = self.merge_texts({rel: text.replace("echo test", "echo test --more")})
        self.assertEqual(self.resolve(head), {"run-id": "1", "sha": tip})
        # A build job's: none.
        head = self.merge_texts({rel: text.replace("lin-build.yml\n", "lin-build.yml\n    with: {x: 1}\n")})
        self.assertIsNone(self.resolve(head))
        self.assertTrue(any(l.startswith(f"reuse: {rel} changed since") for l in self.log), self.log)

    def test_ci_no_build_runs(self):
        # With the real CI in the checkout: ci_alert.py and ci_select.py,
        # which no build runs (changes.py, which the dev-kit build scripts
        # import, only names them), are no build input as main's copy judges
        # (changes.py build_closure, judged: what the builds run), on main
        # since C or in the pull request; devkit_stage.py, which a build
        # script imports, is one.
        for sub in ("workflows", "actions", "script/ci"):
            shutil.copytree(HERE.parents[1] / sub, self.repo / ".github" / sub,
                            ignore=shutil.ignore_patterns("__pycache__", "test_*", "fixtures"))
        self.main.append(self.commit())
        self.api.add_run(1, self.main[-1])
        self.on_main(".github/script/ci/ci_alert.py", "# main's change\n")
        changes = reuse_main.changes
        self.addCleanup(changes.build_closure.cache_clear)
        changes.build_closure.cache_clear()
        head = self.merge_texts({".github/script/ci/ci_select.py": "# the pull request's\n"})
        self.assertEqual(self.resolve(head), {"run-id": "1", "sha": self.main[1]})
        # The pull request's own copy (the old rule) counts what changes.py names.
        self.assertEqual(changes.binary_files([".github/script/ci/ci_select.py"], self.repo),
                         [".github/script/ci/ci_select.py"])
        changes.build_closure.cache_clear()
        head = self.merge_texts({".github/script/ci/devkit_stage.py": "# the pull request's\n"})
        self.assertIsNone(self.resolve(head))
        self.assertTrue(any(l.startswith("reuse: .github/script/ci/devkit_stage.py changed since") for l in self.log),
                        self.log)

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
                     "vars.CI_REUSE_MAIN_PACKAGES == 'on'", "steps.judge.outputs.build == 'false'"):
            with self.subTest(need=need):
                self.assertIn(need, step)
        self.assertNotIn("steps.detect.outputs.build", step)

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


class JudgeStep(unittest.TestCase):
    """Build and Test's "Judge the build from main's copy" and "Find main's
    packages": main's copies of changes.py and this script judge a pull
    request's reuse, never the pull request's own; while main's changes.py
    has no --build-judge, the pull request's own answer (the old rule)."""

    @classmethod
    def setUpClass(cls):
        cls.wf = mq.read(WORKFLOW)
        cls.changes = mq.job(cls.wf, "changes")
        cls.judge = mq.step(cls.changes, "Judge the build from main's copy")
        cls.reuse = mq.step(cls.changes, "Find main's packages")

    def test_no_step_archives_a_commit_of_main(self):
        # git archive of a commit reads the commit's whole tree and so, in the
        # changes job's blob:none sparse clone, fetches every prebuilt binary
        # the checkout left out (about 1 GB, 50-60 s on every run); main's
        # script tree (origin/main:.github/script/ci) fetches the scripts
        # alone. The two judge steps, the carry-verdict job and the queue
        # carry take main's code this way, and the carried push and the
        # queue-merged Test models lines main's before the push
        # (event.before's script tree, test_push_carry.py).
        text = WORKFLOW.read_text(encoding="utf-8")
        archives = [line.strip() for line in text.splitlines()
                    if "git archive" in line and not line.lstrip().startswith("#")]
        self.assertEqual(len(archives), 6, archives)
        for line in archives:
            with self.subTest(line=line):
                self.assertRegex(line, r"git archive --prefix=\.github/script/ci/ "
                                       r"(origin/main:\.github/script/ci|\"\$\{BEFORE\}:\.github/script/ci\") ")

    def test_main_judges(self):
        self.assertIn("        id: judge\n", self.judge)
        self.assertEqual(mq.value(self.judge, "continue-on-error", 8), "true")
        self.assertIn('git archive --prefix=.github/script/ci/ origin/main:.github/script/ci | tar -x -C "${judge}"',
                      self.judge)
        self.assertIn('python3 -I "${ci}/changes.py"', self.judge)
        self.assertIn('--repo "${GITHUB_WORKSPACE}" --build-judge', self.judge)
        self.assertIn("OWN_BUILD: ${{ steps.detect.outputs.build }}", self.judge)
        self.assertIn('python3 -I "${RUNNER_TEMP}/build-judge/.github/script/ci/reuse_main.py"', self.reuse)
        self.assertIn('--repo "${GITHUB_WORKSPACE}"', self.reuse)
        # No step runs the pull request's own copy of this script; its
        # changes.py decides what runs (detect-changes), not the reuse.
        self.assertNotRegex(self.wf, r"python3 (-\w+ )*\.github/script/ci/reuse_main\.py")
        self.assertIn("      build: ${{ steps.judge.outputs.build || steps.detect.outputs.build }}\n", self.changes)
        # The flags it passes are changes.py's.
        call = self.judge.split('python3 -I "${ci}/changes.py"', 1)[1].split(");", 1)[0]
        flags = set(re.findall(r"(--[a-z-]+)", call))
        self.assertEqual(flags, {"--base", "--head", "--event", "--repo", "--build-judge"})
        self.assertIn("--build-judge", (HERE / "changes.py").read_text(encoding="utf-8"))

    def test_when_the_steps_run(self):
        judge, reuse = mq.value(self.judge, "if", 8), mq.value(self.reuse, "if", 8)
        on = {"CI_REUSE_MAIN_PACKAGES": "on"}
        for event in mq.EVENTS:
            for variables in ({}, on):
                with self.subTest(event=event, variables=variables):
                    ctx = mq.context(event, variables=variables)
                    ctx["steps"] = {"detect": {"outputs": {"run": "true"}}}
                    self.assertEqual(mq.truthy(mq.evaluate(judge, ctx)), event == "pull_request" and bool(variables))
        good = {"judge": {"outputs": {"build": "false"}},
                "detect": {"outputs": {"run": "true", "source": "false", "devkit-stage": "false", "msi": "false",
                                       "build": "true"}}}
        ctx = mq.context("pull_request", variables=on)
        ctx["steps"] = good
        self.assertTrue(mq.truthy(mq.evaluate(reuse, ctx)))
        # Main's copy says build, or the pull request's own selection needs
        # this run's packages: no reuse, whatever its own build says.
        for step, key, value in (("judge", "build", "true"), ("judge", "build", ""), ("detect", "run", "false"),
                                 ("detect", "source", "true"), ("detect", "devkit-stage", "true"),
                                 ("detect", "msi", "true")):
            with self.subTest(step=step, key=key, value=value):
                ctx = mq.context("pull_request", variables=on)
                ctx["steps"] = json.loads(json.dumps(good))
                ctx["steps"][step]["outputs"][key] = value
                self.assertFalse(mq.truthy(mq.evaluate(reuse, ctx)))
        for event, variables in (("pull_request", {}), ("push", on), ("merge_group", on)):
            with self.subTest(event=event, variables=variables):
                ctx = mq.context(event, variables=variables)
                ctx["steps"] = good
                self.assertFalse(mq.truthy(mq.evaluate(reuse, ctx)))

    def test_mains_copy_of_this_script_runs_on_its_own(self):
        # As "Find main's packages" runs it: from the copy the judge step
        # extracted, with python3 -I, importing that copy's changes.py.
        with tempfile.TemporaryDirectory() as tmp:
            judge = Path(tmp) / ".github/script/ci"
            shutil.copytree(HERE, judge, ignore=shutil.ignore_patterns("test_*", "fixtures", "__pycache__"))
            res = subprocess.run([sys.executable, "-I", "-c",
                                  "import runpy, sys; sys.argv = [sys.argv[1]]; "
                                  "runpy.run_path(sys.argv[0], run_name='probe'); "
                                  "print(sys.modules['changes'].__file__)", str(judge / "reuse_main.py")],
                                 cwd=tmp, capture_output=True, text=True, env={"PATH": os.environ["PATH"]})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(Path(res.stdout.strip()).resolve(), (judge / "changes.py").resolve())

    @unittest.skipUnless(shutil.which("bash") and shutil.which("tar"), "needs bash and tar")
    def test_the_script_of_the_judge_step(self):
        # Run as the runner runs it, in a checkout whose own changes.py would
        # fail: main's copy judges; a main without --build-judge leaves the
        # pull request's own answer; a main that cannot be read, or whose
        # copy fails, builds.
        script = "\n".join(l[10:] for l in self.judge.split("        run: |\n", 1)[1].splitlines())
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        work, hooks = tmp / "work", tmp / "hooks"
        hooks.mkdir()
        shutil.copytree(HERE, work / ".github/script/ci", ignore=shutil.ignore_patterns("test_*", "fixtures",
                                                                                        "__pycache__"))
        script_ci = work / ".github/script/ci/changes.py"

        def git(*args, check=True):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c",
                                   "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c",
                                   f"core.hooksPath={hooks}", *args], cwd=work, capture_output=True,
                                  text=True, check=check).stdout.strip()

        def commit_on(base, text, message):
            git("checkout", "-q", "--detach", base)
            script_ci.write_text(text, encoding="utf-8")
            git("commit", "-q", "-am", message)
            return git("rev-parse", "HEAD")

        git("init", "-q", "-b", "main")
        git("add", "-A")
        git("commit", "-q", "-m", "main")
        main = git("rev-parse", "HEAD")
        old = commit_on(main, "print('build=false')\n", "a main without the judge")
        broken = commit_on(main, "# --build-judge\nraise SystemExit(3)\n", "a main whose judge fails")
        # The pull request: it changes changes.py alone, and its copy must not run.
        head = commit_on(main, "raise SystemExit('the pull request copy ran')\n", "the pull request")

        def run(origin_main, own_build="true"):
            if origin_main:
                git("update-ref", "refs/remotes/origin/main", origin_main)
            else:
                git("update-ref", "-d", "refs/remotes/origin/main", check=False)
            runner = Path(tempfile.mkdtemp(dir=tmp))
            out = runner / "output"
            out.write_text("", encoding="utf-8")
            env = {"PATH": os.environ["PATH"], "HOME": str(tmp), "RUNNER_TEMP": str(runner),
                   "GITHUB_WORKSPACE": str(work), "GITHUB_OUTPUT": str(out), "BASE": main, "HEAD": head,
                   "EVENT": "pull_request", "OWN_BUILD": own_build}
            res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script], cwd=work,
                                 env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertNotIn("the pull request copy ran", res.stdout + res.stderr)
            return dict(l.split("=", 1) for l in out.read_text(encoding="utf-8").splitlines()), res.stdout

        # Main's copy: changes.py builds no package, so main's packages.
        values, log = run(main)
        self.assertEqual(values, {"build": "false"}, log)
        self.assertIn("build judge: main's copy says build=false", log)
        # A main without --build-judge: the pull request's own answer, the old rule.
        for own in ("true", "false", ""):
            with self.subTest(own=own):
                values, log = run(old, own)
                self.assertEqual(values, {"build": own or "true"}, log)
                self.assertIn("main's changes.py has no --build-judge yet", log)
        # Main's copy fails, or main cannot be read: a build.
        values, log = run(broken)
        self.assertEqual(values, {"build": "true"}, log)
        self.assertIn("::warning::build judge: main's changes.py failed", log)
        values, log = run("")
        self.assertEqual(values, {"build": "true"}, log)
        self.assertIn("main's .github/script/ci cannot be read", log)


if __name__ == "__main__":
    unittest.main()
