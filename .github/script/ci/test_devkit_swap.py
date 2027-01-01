# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for devkit_swap.py (the manifests devkit_stage.py writes are
tested in test_devkit_stage.py):
python3 -m unittest discover -s ci -p 'test_*.py' -t ci

The GitHub API is FakeApi (devkit_swap.Api's methods over in-memory runs,
jobs and artifact zips); git is real, on throwaway repositories with a bare
"origin"."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devkit_check as dc  # noqa: E402
import devkit_swap as ds  # noqa: E402

REPO = "o/r"
RUN = "100"
PR = 7
XRT_LIN, XRT_WIN, KERNEL = "src/lib/xrt/libfoo_npu.so", "src/lib/xrt/foo_npu.dll", "src/xclbins/M-NPU2/attn.xclbin"
XRT_LIB = "src/lib/xrt/foo_npu.lib"


def rmtree(path: Path) -> None:
    """shutil.rmtree that also removes read-only files (git objects on Windows)."""
    def fix(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=fix)
    else:
        shutil.rmtree(path, onerror=fix)


def git_version() -> tuple:
    """The git on PATH as (major, minor); (0, 0) when it cannot tell."""
    out = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout
    m = re.search(r"(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


# verify --carry redoes a merge of main with git merge-tree --write-tree.
MERGE_TREE = git_version() >= (2, 38)
NEEDS_MERGE_TREE = "git merge-tree --write-tree needs git 2.38 or later"


def blob(tag: str, size: int = 64) -> bytes:
    """Binary-looking bytes (NUL bytes: no line-ending conversion applies)."""
    return (tag.encode() + b"\0\x7f\r\n") * (size // (len(tag) + 4) + 1)


def digests(data: bytes) -> dict:
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "git_sha1": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()}


def zip_of(files: dict[str, bytes], symlinks: tuple = ()) -> bytes:
    """A zip holding exactly these entry names (ZipInfo would turn a
    backslash into a slash on Windows; an artifact need not)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in list(files.items()) + [(n, b"target") for n in symlinks]:
            info = zipfile.ZipInfo("x")
            info.filename = info.orig_filename = name
            if name in symlinks:
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, data)
    return buf.getvalue()


def manifest(os_name: str, runtime: str, files: dict[str, bytes], *, head: str, base: str,
             run_id: str = RUN, full_refresh: bool = False) -> dict:
    """A schema 2 manifest as devkit_stage.py writes it, for repo path -> bytes."""
    entries = []
    for path, data in sorted(files.items()):
        kind = "kernel" if path.startswith("src/xclbins/") else "engine"
        prefix = "src/xclbins/" if kind == "kernel" else f"src/lib/{runtime}/"
        artifact = ds.XCLBINS_ARTIFACT if kind == "kernel" else ds.libs_artifact(os_name, runtime)
        entries.append({"kind": kind, "repo_path": path, "artifact": artifact,
                        "artifact_path": path[len(prefix):], **digests(data), "new": False})
    return {"schema": 2, "os": os_name, "runtime": runtime, "run_id": run_id, "run_attempt": "1",
            "head_sha": head, "base_sha": base, "full_refresh": full_refresh, "files": entries}


def summary_job(pending: bool) -> dict:
    """Build and Test's summary job as the jobs API lists it: failed at
    PENDING_STEP alone while a swap is pending."""
    steps = [{"name": "Set up job", "conclusion": "success"}, {"name": "Gate and verdict", "conclusion": "success"},
             {"name": "Dev-kit checks", "conclusion": "success"},
             {"name": ds.PENDING_STEP, "conclusion": "failure" if pending else "success"},
             {"name": "Complete job", "conclusion": "success"}]
    return {"name": "summary", "conclusion": "failure" if pending else "success", "steps": steps}


class FakeApi:
    """devkit_swap.Api over dictionaries; download_artifact writes the zip's bytes."""

    def __init__(self):
        self.pulls, self.runs, self.jobs_by_run, self.artifacts_by_run = {}, {}, {}, {}
        self.zips: dict[int, bytes] = {}
        self.downloads: list[int] = []

    def pull(self, number):
        if number not in self.pulls:
            raise ds.SwapError(f"GitHub API pulls/{number}: HTTP 404")
        return self.pulls[number]

    def pulls_for_branch(self, owner, branch):
        return [p for p in self.pulls.values() if p["head"]["ref"] == branch]

    def run(self, run_id):
        if str(run_id) not in self.runs:
            raise ds.SwapError(f"GitHub API actions/runs/{run_id}: HTTP 404")
        return self.runs[str(run_id)]

    def runs_for_sha(self, sha):
        return [r for r in self.runs.values() if r["head_sha"] == sha]

    def jobs(self, run_id):
        return self.jobs_by_run.get(str(run_id), [])

    def artifacts(self, run_id):
        return self.artifacts_by_run.get(str(run_id), [])

    def download_artifact(self, artifact_id, dest, limit):
        self.downloads.append(artifact_id)
        data = self.zips[artifact_id]
        if len(data) > limit:
            raise ds.SwapError("too large")
        Path(dest).write_bytes(data)

    def add_artifact(self, run_id: str, name: str, data: bytes, expired: bool = False) -> None:
        aid = len(self.zips) + 1
        self.zips[aid] = data
        self.artifacts_by_run.setdefault(run_id, []).append(
            {"id": aid, "name": name, "size_in_bytes": len(data), "expired": expired})


class Repo:
    """A git repository with a bare origin: main (base) and feature (tested)."""

    def __init__(self, root: Path):
        self.root, self.path, self.origin = root, root / "work", root / "origin.git"
        hooks = root / "hooks"
        hooks.mkdir()
        self.git_raw("init", "--bare", "-b", "main", str(self.origin), cwd=root)
        self.path.mkdir()
        self.git("init", "-b", "main")
        for key, value in (("user.name", "t"), ("user.email", "t@example.com"), ("commit.gpgsign", "false"),
                           ("core.autocrlf", "false"), ("core.hooksPath", str(hooks))):
            self.git("config", key, value)
        self.git("remote", "add", "origin", str(self.origin))

    def git_raw(self, *args: str, cwd: Path) -> str:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout

    def git(self, *args: str) -> str:
        return self.git_raw(*args, cwd=self.path).strip()

    def write(self, files: dict[str, bytes]) -> None:
        for rel, data in files.items():
            p = self.path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

    def commit(self, files: dict[str, bytes], message: str = "change") -> str:
        self.write(files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")


DEVKIT_DATA = {
    "flm-dev-kit/FLM_Xclbin/kernel_assignment.json": json.dumps(
        {"models": {"m:1": {"folder": "M-NPU2", "kernels": {"attn.xclbin": "xclbins-a"}}}}).encode(),
    "flm-dev-kit/FLM_DLL/engines.json": json.dumps(
        {"shared": [], "engines": {"foo_npu": {"families": ["m"], "models": ["m:1"], "uses": []}}}).encode(),
    "flm-dev-kit/FLM_DLL/detail/foo_npu/Makefile": b"TARGET = $(LIB_DIR)/libfoo_npu.so\n",
}
OLD = {XRT_LIN: blob("old-so"), XRT_WIN: blob("old-dll"), XRT_LIB: blob("old-lib"), KERNEL: blob("old-k"),
       "src/lib/xrt/libaiebu.a": blob("aiebu"), "src/lib/zlib1.dll": blob("zlib"),
       "src/xclbins/M-NPU2/extra.xclbin": blob("extra")}
NEW = {XRT_LIN: blob("new-so", 200), XRT_WIN: blob("new-dll", 300), XRT_LIB: blob("new-lib", 90),
       KERNEL: blob("new-k", 150)}


class SwapCase(unittest.TestCase):
    """A pull request (feature, #7) whose head changed dev-kit source and whose
    Build and Test run 100 staged the Linux and Windows XRT builds' files,
    passed every job and failed only at summary's PENDING_STEP (the swap is
    pending, as it always is before fetch)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, self.tmp)
        self.repo = Repo(self.tmp)
        self.base = self.repo.commit({**DEVKIT_DATA, **OLD}, "base")
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "-b", "feature")
        self.head = self.repo.commit({"flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp": b"int f();\n"}, "source")
        self.repo.git("push", "-q", "origin", "feature")
        self.repo.git("fetch", "-q", "origin")
        self.api = FakeApi()
        self.api.pulls[PR] = {"number": PR, "state": "open",
                              "head": {"ref": "feature", "sha": self.head, "repo": {"full_name": REPO}}}
        self.add_run(RUN)
        cwd = os.getcwd()
        os.chdir(self.repo.path)
        self.addCleanup(os.chdir, cwd)

    def add_run(self, run_id: str, *, event: str = "pull_request", head: str | None = None,
                full_refresh: bool = False, staged: tuple = (("linux", "xrt"), ("windows", "xrt")),
                new: dict | None = None, manifests: dict | None = None, jobs: list | None = None,
                pending: bool = True, **run_fields) -> None:
        head = head or self.head
        new = NEW if new is None else new
        self.api.runs[run_id] = {
            "id": int(run_id), "path": ds.WORKFLOW_PATH, "repository": {"full_name": REPO},
            "head_repository": {"full_name": REPO}, "head_sha": head, "head_branch": "feature",
            "status": "completed", "conclusion": "failure" if pending else "success", "event": event,
            "pull_requests": [{"number": PR}] if event == "pull_request" else [], **run_fields}
        self.api.jobs_by_run[run_id] = jobs if jobs is not None else (
            [summary_job(pending), {"name": ds.STAGE_JOB, "conclusion": "success"},
             {"name": "devkit-engines / Linux XRT", "conclusion": "success"},
             {"name": "devkit-xclbins / assemble", "conclusion": "success"}]
            + [{"name": name, "conclusion": "success"} for name in ds.TEST_JOBS.values()])
        # The staging step uploads a manifest for every system and runtime,
        # empty where it staged nothing.
        for os_name, runtime in ds.TEST_JOBS:
            mine = {p: d for p, d in new.items() if (os_name, runtime) in staged and (
                p.startswith("src/xclbins/")
                or (p.startswith(f"src/lib/{runtime}/") and (p.endswith(".so") == (os_name == "linux"))))}
            m = (manifests or {}).get((os_name, runtime)) or manifest(
                os_name, runtime, mine, head=head, base=self.base, run_id=run_id, full_refresh=full_refresh)
            self.api.add_artifact(run_id, ds.manifest_artifact(os_name, runtime),
                                  zip_of({ds.MANIFEST_FILE: json.dumps(m).encode()}))
            libs = {p.rsplit("/", 1)[1]: d for p, d in mine.items() if p.startswith("src/lib/")}
            if libs and not any(a["name"] == ds.libs_artifact(os_name, runtime)
                                for a in self.api.artifacts(run_id)):
                self.api.add_artifact(run_id, ds.libs_artifact(os_name, runtime), zip_of(libs))
        kernels = {p[len("src/xclbins/"):]: d for p, d in new.items() if p.startswith("src/xclbins/")}
        if kernels:
            self.api.add_artifact(run_id, ds.XCLBINS_ARTIFACT, zip_of(kernels))

    def main(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ds.main(list(argv), api=self.api)
        return code, out.getvalue(), err.getvalue()

    def fetch(self, *extra: str) -> tuple[int, str, str]:
        return self.main("fetch", "--repo", REPO, "--no-git-fetch", *extra)

    def refused(self, needle: str, *extra: str) -> None:
        before = self.repo.git("rev-parse", "HEAD")
        code, out, err = self.fetch(*extra)
        self.assertEqual(code, 1, out + err)
        self.assertIn(needle, err)
        self.assertEqual(self.repo.git("rev-parse", "HEAD"), before)
        self.assertEqual(self.repo.git("status", "--porcelain"), "")

    def verify(self, head: str | None = None, base: str | None = None) -> tuple[bool, str]:
        code, out, err = self.main("verify", "--head", head or self.repo.git("rev-parse", "HEAD"),
                                   "--base", base or self.base, "--pr", str(PR), "--head-ref", "feature",
                                   "--head-repo", REPO, "--repo", REPO, "--repo-root", str(self.repo.path))
        self.assertEqual(code, 0)
        return "swap-verified=true" in out, out + err

    def check(self, base: str | None = None) -> tuple[int, str]:
        code, out, err = self.main("check", "--head", self.repo.git("rev-parse", "HEAD"),
                                   "--base", base or self.base, "--pr", str(PR), "--head-ref", "feature",
                                   "--head-repo", REPO, "--repo", REPO, "--repo-root", str(self.repo.path))
        return code, out + err


class Fetch(SwapCase):
    def test_swap_commit(self):
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)
        new = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.repo.git("rev-parse", "HEAD^"), self.head)
        message = self.repo.git("log", "-1", "--format=%B")
        self.assertIn(f"{ds.TRAILER_RUN}: {RUN}", message)
        self.assertIn(f"{ds.TRAILER_TESTED}: {self.head}", message)
        changed = sorted(self.repo.git("diff", "--name-only", self.head, new).splitlines())
        self.assertEqual(changed, sorted(NEW))
        for path, data in NEW.items():
            self.assertEqual((self.repo.path / path).read_bytes(), data, path)
        self.assertEqual(self.repo.git("status", "--porcelain"), "")
        self.assertIn("git push", out)
        # Nothing is pushed.
        self.assertEqual(self.repo.git("rev-parse", "origin/feature"), self.head)

    def test_defaults_find_the_pull_request_and_run(self):
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)
        self.assertIn(f"pull request #{PR} at {self.head[:10]}, Build and Test run {RUN}", out)

    def test_dry_run_changes_nothing(self):
        code, out, err = self.fetch("--dry-run")
        self.assertEqual(code, 0, out + err)
        self.assertIn("--dry-run", out)
        for path in NEW:
            self.assertIn(path, out)
        self.assertEqual(self.repo.git("rev-parse", "HEAD"), self.head)
        self.assertEqual(self.repo.git("status", "--porcelain"), "")
        self.assertEqual(sorted(self.api.downloads), [a["id"] for a in self.api.artifacts(RUN)
                                                      if a["name"].startswith("devkit-stage-manifest-")])

    def test_pending_is_the_one_failure_allowed(self):
        # The run failed, at summary's PENDING_STEP alone: that is the swap.
        self.assertEqual(self.api.runs[RUN]["conclusion"], "failure")
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)

    def test_run_without_pending_failure(self):
        self.api.runs.clear()
        self.api.artifacts_by_run.clear()
        self.add_run(RUN, pending=False)
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)

    def test_full_refresh_run(self):
        self.add_run("200", event="workflow_dispatch", full_refresh=True, staged=tuple(ds.TEST_JOBS),
                     new={**NEW, "src/lib/hrx/libfoo_npu.so": blob("h-so"), "src/lib/hrx/foo_npu.dll": blob("h-dll"),
                          "src/lib/hrx/foo_npu.lib": blob("h-lib")})
        code, out, err = self.fetch("--run", "200")
        self.assertEqual(code, 0, out + err)
        self.assertIn("src/lib/hrx/foo_npu.lib", self.repo.git("show", "--name-only", "--format=", "HEAD"))
        ok, why = self.verify(base=self.base)
        self.assertTrue(ok, why)

    # ── Refusals ──

    def test_dirty_tree(self):
        (self.repo.path / XRT_LIN).write_bytes(b"edited")
        code, _, err = self.fetch()
        self.assertEqual(code, 1)
        self.assertIn("uncommitted changes", err)

    def test_untracked_binary(self):
        (self.repo.path / "src/xclbins/M-NPU2/stray.xclbin").write_bytes(b"x")
        code, _, err = self.fetch()
        self.assertEqual(code, 1)
        self.assertIn("untracked files under src/lib or src/xclbins", err)

    def test_head_after_the_tested_commit(self):
        self.repo.commit({"README.md": b"more\n"})
        self.refused("is not pull request #7's head")

    def test_pull_request_moved_on(self):
        self.api.pulls[PR]["head"]["sha"] = "f" * 40
        self.refused("is not pull request #7's head")

    def test_fork(self):
        self.api.pulls[PR]["head"]["repo"] = {"full_name": "someone/r"}
        self.refused("comes from someone/r")

    def test_closed(self):
        self.api.pulls[PR]["state"] = "closed"
        self.refused("is not open")

    def test_run_of_another_commit(self):
        self.api.runs[RUN]["head_sha"] = "e" * 40
        self.refused(f"tested {'e' * 10}", "--run", RUN)

    def test_run_of_another_workflow(self):
        self.api.runs[RUN]["path"] = ".github/workflows/release.yml"
        self.refused("is not of .github/workflows/build-and-test.yml", "--run", RUN)

    def test_run_still_going(self):
        self.api.runs[RUN]["status"] = "in_progress"
        self.refused("is still in_progress")

    def test_push_run(self):
        self.api.runs[RUN]["event"] = "push"
        self.refused("is a push run", "--run", RUN)

    def test_run_of_another_pull_request(self):
        self.api.runs[RUN]["pull_requests"] = [{"number": 8}]
        self.refused("not #7", "--run", RUN)

    def test_summary_failed(self):
        # Another summary step failed beside the pending one.
        self.api.jobs_by_run[RUN][0]["steps"][1]["conclusion"] = "failure"
        self.refused("its summary job did not pass (failure): Gate and verdict")

    def test_summary_cancelled(self):
        self.api.jobs_by_run[RUN][0]["conclusion"] = "cancelled"
        self.refused("its summary job did not pass (cancelled)")

    def test_test_job_failed(self):
        name = ds.TEST_JOBS[("linux", "xrt")]
        next(j for j in self.api.jobs_by_run[RUN] if j["name"] == name)["conclusion"] = "failure"
        self.refused(f"{name} (failure)")

    def test_staged_but_untested(self):
        name = ds.TEST_JOBS[("windows", "xrt")]
        next(j for j in self.api.jobs_by_run[RUN] if j["name"] == name)["conclusion"] = "skipped"
        self.refused(f"the windows xrt build staged 3 file(s), but {name} did not pass (skipped): they are untested")

    def test_build_failed(self):
        self.api.jobs_by_run[RUN].append({"name": "devkit-xclbins / build (3)", "conclusion": "failure"})
        self.refused("devkit-xclbins / build (3) (failure)")

    def test_a_failed_bench_alone_does_not_block_the_swap(self):
        # summary only warns about it, so fetch does not count it either.
        self.api.jobs_by_run[RUN].append({"name": "devkit-bench / Bench lin-xrt m:1", "conclusion": "failure"})
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)

    def test_a_failed_carry_verdict_alone_does_not_block_the_swap(self):
        # The carried verdict's shadow job fails no run: a lost runner under
        # it (failure) or the job's timeout (cancelled) does not count either.
        for conclusion in ("failure", "cancelled"):
            with self.subTest(conclusion=conclusion):
                jobs = self.api.jobs_by_run[RUN] + [{"name": ds.CARRY_VERDICT_JOB, "conclusion": conclusion}]
                self.assertEqual(ds.check_jobs(jobs)[0], [])
        self.api.jobs_by_run[RUN].append({"name": ds.CARRY_VERDICT_JOB, "conclusion": "failure"})
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)

    def test_bench_hard_gate_failure_is_refused(self):
        # A model failing the accuracy hard gate fails summary's Dev-kit checks.
        self.api.jobs_by_run[RUN].append({"name": "devkit-bench / Report", "conclusion": "failure"})
        self.api.jobs_by_run[RUN][0]["steps"][2]["conclusion"] = "failure"
        self.refused("its summary job did not pass (failure): Dev-kit checks")

    def test_nothing_staged(self):
        self.api.jobs_by_run[RUN] = [j for j in self.api.jobs_by_run[RUN] if j["name"] != ds.STAGE_JOB]
        self.refused("its devkit-stage job did not run or pass (not found)")

    def test_a_manifests_selection(self):
        """devkit_stage.py's selection, read for the merge queue carry
        alone: names and strings, else none; nothing else reads it."""
        base = manifest("linux", "xrt", {}, head="a" * 40, base="b" * 40)
        for selection, want in (({"staged": "true", "suites": "all"}, {"staged": "true", "suites": "all"}),
                                (None, {}), ({"staged": True}, {}), (["x"], {})):
            with self.subTest(selection=selection):
                data = dict(base) if selection is None else {**base, "selection": selection}
                self.assertEqual(ds.parse_manifest(json.dumps(data).encode(), "linux", "xrt").selection, want)

    def test_empty_manifests(self):
        self.api.artifacts_by_run[RUN] = []
        self.add_run(RUN, staged=())
        self.refused("staged no dev-kit file: nothing to swap")

    def test_manifest_expired(self):
        for a in self.api.artifacts(RUN):
            if a["name"].startswith("devkit-stage-manifest-"):
                a["expired"] = True
        self.refused("is missing, expired or too large")

    def test_artifacts_expired(self):
        for a in self.api.artifacts(RUN):
            if a["name"] == ds.XCLBINS_ARTIFACT:
                a["expired"] = True
        self.refused("re-run the Build and Test workflow")

    def test_main_moved(self):
        self.repo.git("checkout", "-q", "main")
        self.repo.commit({"flm-dev-kit/FLM_Xclbin/x/kernel.cc": b"//\n"})
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "feature")
        self.repo.git("fetch", "-q", "origin")
        self.refused("main gained 1 commit(s) touching the dev-kit sources or binaries")

    def test_main_moved_elsewhere_is_fine(self):
        self.repo.git("checkout", "-q", "main")
        self.repo.commit({"src/server/x.cpp": b"//\n"})
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "feature")
        self.repo.git("fetch", "-q", "origin")
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)

    def test_nothing_to_swap(self):
        self.repo.commit(NEW, "already")
        self.repo.git("push", "-q", "origin", "feature")
        new_head = self.repo.git("rev-parse", "HEAD")
        self.api.pulls[PR]["head"]["sha"] = new_head
        self.api.artifacts_by_run.clear()
        self.add_run("300", head=new_head)
        self.refused("nothing to swap")

    def test_hash_mismatch_writes_nothing(self):
        for a in self.api.artifacts(RUN):
            if a["name"] == ds.XCLBINS_ARTIFACT:
                self.api.zips[a["id"]] = zip_of({"M-NPU2/attn.xclbin": b"y" * len(NEW[KERNEL])})
        self.refused("is not the bytes the manifest records: nothing written")
        self.assertEqual((self.repo.path / KERNEL).read_bytes(), OLD[KERNEL])

    def test_size_mismatch(self):
        for a in self.api.artifacts(RUN):
            if a["name"] == ds.XCLBINS_ARTIFACT:
                self.api.zips[a["id"]] = zip_of({"M-NPU2/attn.xclbin": b"short"})
        self.refused("the manifest says")

    def test_unsafe_zip_entry(self):
        for a in self.api.artifacts(RUN):
            if a["name"] == ds.XCLBINS_ARTIFACT:
                self.api.zips[a["id"]] = zip_of({"M-NPU2/attn.xclbin": NEW[KERNEL], "../evil.xclbin": b"x"})
        self.refused("unsafe entry name")
        self.assertFalse((self.repo.path.parent / "evil.xclbin").exists())

    def test_symlink_in_zip(self):
        for a in self.api.artifacts(RUN):
            if a["name"] == ds.XCLBINS_ARTIFACT:
                self.api.zips[a["id"]] = zip_of({"M-NPU2/attn.xclbin": NEW[KERNEL]}, symlinks=("M-NPU2/l",))
        self.refused("is a symbolic link")

    def test_manifest_naming_outside_the_binaries(self):
        bad = manifest("linux", "xrt", {XRT_LIN: NEW[XRT_LIN]}, head=self.head, base=self.base)
        bad["files"][0]["repo_path"] = "src/server/server.cpp"
        self.api.artifacts_by_run[RUN] = []
        self.add_run(RUN, manifests={("linux", "xrt"): bad})
        self.refused("an engine file must be src/lib/xrt/<file>")

    def test_half_updated_runtime(self):
        self.api.artifacts_by_run[RUN] = []
        self.add_run(RUN, staged=(("linux", "xrt"),))
        self.refused("did not both stage the engines foo_npu")

    def test_dispatch_that_is_no_full_refresh(self):
        self.add_run("200", event="workflow_dispatch", staged=tuple(ds.TEST_JOBS))
        self.refused("is a dispatch but not a dev-kit full refresh", "--run", "200")

    def test_full_refresh_needs_all_four_test_jobs(self):
        self.add_run("200", event="workflow_dispatch", full_refresh=True)
        name = ds.TEST_JOBS[("linux", "hrx")]
        next(j for j in self.api.jobs_by_run["200"] if j["name"] == name)["conclusion"] = "skipped"
        self.refused("not all four product test jobs passed", "--run", "200")


class Verify(SwapCase):
    def swapped(self) -> str:
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)
        return self.repo.git("rev-parse", "HEAD")

    def test_verified(self):
        self.swapped()
        ok, why = self.verify()
        self.assertTrue(ok, why)
        self.assertIn("4 file(s) are exactly the bytes run 100 built and tested", why)

    def test_github_output(self):
        self.swapped()
        out = self.tmp / "out.txt"
        with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
            code, _, _ = self.main("verify", "--head", self.repo.git("rev-parse", "HEAD"), "--base", self.base,
                                   "--pr", str(PR), "--head-ref", "feature", "--head-repo", REPO, "--repo", REPO,
                                   "--repo-root", str(self.repo.path), "--github-output")
        self.assertEqual(code, 0)
        self.assertEqual(out.read_text(encoding="utf-8"), "swap-verified=true\n")

    def test_not_a_swap_commit(self):
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("no Devkit-Swap-Run trailer", why)
        self.assertEqual(self.api.downloads, [])

    def test_author_does_not_matter_but_parent_does(self):
        self.swapped()
        self.repo.git("commit", "-q", "--amend", "--no-edit", "--author", "Someone <s@example.com>")
        ok, why = self.verify()
        self.assertTrue(ok, why)
        self.repo.commit({"README.md": b"x\n"}, f"again\n\n{ds.TRAILER_RUN}: {RUN}\n{ds.TRAILER_TESTED}: {self.head}")
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("not the tested", why)

    def test_extra_file(self):
        self.swapped()
        self.repo.write({"src/runner/x.cpp": b"//\n"})
        self.repo.git("add", "-A")
        self.repo.git("commit", "-q", "--amend", "--no-edit")
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("changes src/runner/x.cpp, which run 100's manifests do not list", why)

    def test_other_bytes(self):
        self.swapped()
        self.repo.write({KERNEL: blob("tampered", 150)})
        self.repo.git("add", "-A")
        self.repo.git("commit", "-q", "--amend", "--no-edit")
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn(f"{KERNEL} at", why)

    def test_deletion(self):
        self.swapped()
        self.repo.git("rm", "-q", XRT_LIB)
        self.repo.git("commit", "-q", "--amend", "--no-edit")
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn(f"deletes {XRT_LIB}", why)

    def test_malformed_trailers(self):
        self.repo.commit({"README.md": b"x\n"}, f"x\n\n{ds.TRAILER_RUN}: soon\n{ds.TRAILER_TESTED}: {self.head}")
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("needs exactly one", why)

    def test_run_failed_after_all(self):
        self.swapped()
        self.api.jobs_by_run[RUN][0]["steps"][2]["conclusion"] = "failure"
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("summary job did not pass (failure): Dev-kit checks", why)

    def test_a_failed_carry_verdict_in_the_run_does_not_count(self):
        self.swapped()
        self.api.jobs_by_run[RUN].append({"name": ds.CARRY_VERDICT_JOB, "conclusion": "failure"})
        ok, why = self.verify()
        self.assertTrue(ok, why)

    def test_fork(self):
        self.swapped()
        code, out, _ = self.main("verify", "--head", self.repo.git("rev-parse", "HEAD"), "--base", self.base,
                                 "--pr", str(PR), "--head-ref", "feature", "--head-repo", "x/r", "--repo", REPO,
                                 "--repo-root", str(self.repo.path))
        self.assertIn("swap-verified=false", out)
        self.assertIn("from a fork", out)

    def test_main_moved_since(self):
        self.swapped()
        self.repo.git("checkout", "-q", "main")
        later = self.repo.commit({"src/xclbins/M-NPU2/attn.xclbin": blob("main-k")})
        self.repo.git("checkout", "-q", "feature")
        ok, why = self.verify(base=later)
        self.assertFalse(ok)
        self.assertIn("merge main and let CI test again", why)

    def test_partial_swap(self):
        # The Windows half of the engine left out: Linux would ship a new
        # build beside an old Windows one.
        self.swapped()
        self.repo.git("checkout", "-q", self.head, "--", XRT_WIN, XRT_LIB)
        self.repo.git("commit", "-q", "--amend", "--no-edit")
        self.assertEqual(sorted(self.repo.git("diff", "--name-only", self.head, "HEAD").splitlines()),
                         sorted([XRT_LIN, KERNEL]))
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("tested 2 file(s)", why)
        self.assertIn("does not carry", why)
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn(f"::error::{XRT_LIN}", out)

    def test_pull_request_that_changes_swap_ci(self):
        # The pull request's own code writes and checks the manifests: a
        # swap that comes with a change to it is not trusted.
        self.head = self.repo.commit({".github/script/ci/devkit_swap.py": b"# changed\n"}, "ci")
        self.repo.git("push", "-q", "origin", "feature")
        self.api.pulls[PR]["head"]["sha"] = self.head
        self.api.runs.clear()
        self.api.artifacts_by_run.clear()
        self.add_run(RUN)
        self.swapped()
        self.api.downloads.clear()
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("also changes the dev-kit CI that checks a swap (.github/script/ci/devkit_swap.py)", why)
        self.assertEqual(self.api.downloads, [])
        code, out = self.check()
        self.assertIn("not trusted, the pull request also changes the dev-kit CI", out)
        self.assertIn(f"::error::{XRT_LIN}", out)

    def test_harness_change_is_swap_ci(self):
        # The product test jobs run the pull request's own harness: a change
        # to it cannot come with a swap its tests vouch for.
        for path in (".github/script/npu_test/plan.py", ".github/actions/npu-test/action.yml",
                     ".github/actions/install-package/action.yml"):
            with self.subTest(path=path):
                self.assertTrue(any(path.startswith(p) for p in ds.SWAP_CI_PATHS), path)
        self.head = self.repo.commit({".github/script/npu_test/plan.py": b"# changed\n"}, "harness")
        self.repo.git("push", "-q", "origin", "feature")
        self.api.pulls[PR]["head"]["sha"] = self.head
        self.api.runs.clear()
        self.api.artifacts_by_run.clear()
        self.add_run(RUN)
        self.swapped()
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("also changes the dev-kit CI that checks a swap (.github/script/npu_test/plan.py)", why)

    def test_unexpected_error_is_not_verified(self):
        self.swapped()
        with mock.patch.object(ds, "verify_swap", side_effect=AttributeError("'list' object has no attribute 'get'")):
            ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("unexpected AttributeError", why)

    def test_api_unreachable(self):
        self.swapped()
        self.api.runs.clear()
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("HTTP 404", why)


PRODUCT = "src/server/x.cpp"
CI_TEST = ".github/script/ci/test_example.py"
LINES = b"".join(b"line %d\n" % i for i in range(1, 9))


class Carry(SwapCase):
    """verify --carry: a head after the pull request's newest swap commit
    carries its verdict when nothing changed since needs a test. main has a
    product file and a CI unit test the pull request also changes (their
    first line) beside its dev-kit source, so a merge of main has both
    sides to merge."""

    def setUp(self):
        super().setUp()
        self.repo.git("checkout", "-q", "main")
        self.base = self.repo.commit({PRODUCT: LINES, CI_TEST: LINES, "docs/guide.md": b"# guide\n"}, "product")
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "-B", "feature", self.base)
        first = LINES.replace(b"line 1\n", b"line 1 (pr)\n")
        self.retest({"flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp": b"int f();\n", PRODUCT: first, CI_TEST: first})

    def retest(self, files: dict) -> None:
        """A new tested head with files, pushed, and run RUN of it alone."""
        self.head = self.repo.commit(files, "source")
        self.repo.git("push", "-q", "-f", "origin", "feature")
        self.api.pulls[PR]["head"]["sha"] = self.head
        self.api.runs.clear()
        self.api.artifacts_by_run.clear()
        self.add_run(RUN)

    def swapped(self, tested: dict | None = None) -> str:
        """The swap commit of run RUN (of a new tested head with tested).
        api.downloads then lists what verify downloads alone."""
        if tested:
            self.retest(tested)
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)
        self.api.downloads.clear()
        return self.repo.git("rev-parse", "HEAD")

    def resolve(self, path: str, data: bytes) -> None:
        """Resolves the conflicted merge by hand: path gets data."""
        self.repo.write({path: data})
        self.repo.git("add", path)
        self.repo.git("commit", "-q", "--no-edit")

    def keep_ours(self, path: str) -> None:
        """Resolves the conflicted merge to the pull request's side of path
        (git checkout --ours): main's change to it is dropped."""
        self.repo.git("checkout", "--ours", path)
        self.repo.git("add", path)
        self.repo.git("commit", "-q", "--no-edit")

    def on_main(self, files: dict) -> str:
        self.repo.git("checkout", "-q", "main")
        commit = self.repo.commit(files, "main moves on")
        self.repo.git("push", "-q", "origin", "main")
        self.repo.git("checkout", "-q", "feature")
        return commit

    def merge_main(self, *options: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "merge", "-q", "--no-edit", *options, "main"], cwd=self.repo.path,
                              capture_output=True, text=True)

    def carry(self, base: str | None = None, *extra: str, head_repo: str = REPO) -> tuple[bool, str, str]:
        """(verified, swap-carried, output) of verify --carry at HEAD."""
        code, out, err = self.main("verify", "--head", self.repo.git("rev-parse", "HEAD"), "--base",
                                   base or self.base, "--pr", str(PR), "--head-ref", "feature", "--head-repo",
                                   head_repo, "--repo", REPO, "--repo-root", str(self.repo.path), "--carry", *extra)
        self.assertEqual(code, 0)
        lines = out.splitlines()
        carried = [l.split("=", 1)[1] for l in lines if l.startswith("swap-carried=")]
        self.assertEqual(len(carried), 1, out + err)
        return "swap-verified=true" in lines, carried[0], out + err

    def test_a_docs_push_carries(self):
        swap = self.swapped()
        self.repo.commit({"docs/notes.md": b"x\n", "flm-dev-kit/FLM_DLL/README.md": b"# dll\n"}, "docs")
        ok, carried, why = self.carry()
        self.assertTrue(ok, why)
        self.assertEqual(carried, swap)
        self.assertIn(f"carries the verdict of swap commit {swap[:10]}: its 4 file(s) are exactly the bytes run "
                      "100 built and tested", why)
        self.assertIn("none of the 2 file(s) changed since needs a test (2 used by no Build and Test job)", why)

    def test_a_ci_unit_test_push_carries(self):
        swap = self.swapped()
        self.repo.commit({CI_TEST: LINES + b"line 9\n", ".github/script/ci/test_new.py": b"# test\n"}, "tests")
        ok, carried, why = self.carry()
        self.assertTrue(ok, why)
        self.assertEqual(carried, swap)

    def test_a_deleted_doc_carries(self):
        swap = self.swapped()
        self.repo.git("rm", "-q", "docs/guide.md")
        self.repo.git("commit", "-q", "-m", "drop the guide")
        self.assertEqual(self.carry()[:2], (True, swap))

    def test_without_carry_the_head_is_not_verified(self):
        # The auto-swap's merge job runs verify this way: a head after the
        # swap commit is never merged by it.
        self.swapped()
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn("no Devkit-Swap-Run trailer", why)
        self.assertNotIn("swap-carried", why)

    def test_the_swap_commit_itself_is_verified_not_carried(self):
        self.swapped()
        ok, carried, why = self.carry()
        self.assertTrue(ok, why)
        self.assertEqual(carried, "")
        self.assertIn("4 file(s) are exactly the bytes run 100 built and tested", why)

    def test_no_swap_commit(self):
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        summary = self.tmp / "summary.md"
        with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}):
            ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn("(no Devkit-Swap-Run trailer)", why)
        self.assertFalse(summary.exists())
        self.assertEqual(self.api.downloads, [])

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_merge_of_main_carries(self):
        swap = self.swapped()
        # main changes the product file's last line (the pull request changed
        # its first), adds a file and edits a doc: git merges all of it.
        later = self.on_main({PRODUCT: LINES.replace(b"line 8\n", b"line 8 (main)\n"), "src/server/y.cpp": b"//\n",
                              "docs/guide.md": b"# guide, again\n"})
        self.assertEqual(self.merge_main().returncode, 0)
        self.assertIn(b"line 1 (pr)", (self.repo.path / PRODUCT).read_bytes())
        ok, carried, why = self.carry(later)
        self.assertTrue(ok, why)
        self.assertEqual(carried, swap)
        self.assertIn("(2 as git's merge of main writes them, 1 used by no Build and Test job)", why)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_hand_resolved_conflict_in_a_ci_unit_test_carries(self):
        # As in #1495: the merge of main's only hand edit is a conflict in a
        # CI unit test, which no Build and Test job runs.
        swap = self.swapped()
        later = self.on_main({CI_TEST: LINES.replace(b"line 1\n", b"line 1 (main)\n")})
        self.assertNotEqual(self.merge_main().returncode, 0)
        self.resolve(CI_TEST, LINES.replace(b"line 1\n", b"line 1 (pr and main)\n"))
        ok, carried, why = self.carry(later)
        self.assertTrue(ok, why)
        self.assertEqual(carried, swap)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_hand_resolved_conflict_in_product_code_is_not_carried(self):
        swap = self.swapped()
        later = self.on_main({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (main)\n")})
        self.assertNotEqual(self.merge_main().returncode, 0)
        self.resolve(PRODUCT, LINES.replace(b"line 1\n", b"line 1 (pr and main)\n"))
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"carries no verdict of swap commit {swap[:10]}", why)
        self.assertIn(f"{PRODUCT}: a conflict merging main, resolved by hand", why)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_hand_edit_in_a_clean_merge_is_not_carried(self):
        swap = self.swapped()
        later = self.on_main({"src/server/y.cpp": b"//\n"})
        self.assertEqual(self.merge_main().returncode, 0)
        self.repo.write({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (pr)\n").replace(b"line 4\n", b"line 4 (edit)\n")})
        self.repo.git("commit", "-q", "-a", "--amend", "--no-edit")
        ok, _, why = self.carry(later)
        self.assertFalse(ok)
        self.assertIn(f"{PRODUCT}: changed since {swap[:10]}, not as git's merge of main writes it", why)
        self.assertNotIn("src/server/y.cpp:", why)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_change_the_merge_dropped_is_not_carried(self):
        # The head has main's file, but the pull request had changed it: the
        # change its run tested is gone, so it is no change main brought in.
        swap = self.swapped()
        mains = LINES.replace(b"line 8\n", b"line 8 (main)\n")
        later = self.on_main({PRODUCT: mains})
        self.assertEqual(self.merge_main().returncode, 0)
        self.repo.write({PRODUCT: mains})
        self.repo.git("commit", "-q", "-a", "--amend", "--no-edit")
        self.assertEqual(self.repo.git("rev-parse", f"HEAD:{PRODUCT}"), self.repo.git("rev-parse", f"{later}:{PRODUCT}"))
        ok, _, why = self.carry(later)
        self.assertFalse(ok)
        self.assertIn(f"{PRODUCT}: changed since {swap[:10]}, not as git's merge of main writes it", why)

    # A merge that drops main's change to a file leaves it as at the swap
    # commit, so the files the head changes since do not show it; the pull
    # request's diff against its new merge base then reverts main's change.

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_conflict_resolved_to_the_pull_requests_side_is_not_carried(self):
        swap = self.swapped()
        later = self.on_main({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (main)\n"), "src/server/y.cpp": b"//\n"})
        self.assertNotEqual(self.merge_main().returncode, 0)
        self.keep_ours(PRODUCT)
        self.assertEqual(self.repo.git("diff", "--name-only", swap, "HEAD"), "src/server/y.cpp")
        self.assertIn("-line 1 (main)", self.repo.git("diff", f"{later}...HEAD", "--", PRODUCT))
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"{PRODUCT}: a conflict merging main, resolved by hand", why)
        self.assertNotIn("src/server/y.cpp:", why)

    def test_a_conflict_resolved_to_the_pull_requests_side_beside_docs_is_not_carried(self):
        # All else main brought in is documentation, so no file a test uses
        # changed since the swap commit: the merge is checked all the same,
        # and nothing carries when git cannot make it again.
        swap = self.swapped()
        later = self.on_main({PRODUCT: LINES.replace(b"line 1\n", b"line 1 (main)\n"),
                              "docs/guide.md": b"# guide, again\n"})
        self.assertNotEqual(self.merge_main().returncode, 0)
        self.keep_ours(PRODUCT)
        self.assertEqual(self.repo.git("diff", "--name-only", swap, "HEAD"), "docs/guide.md")
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"{PRODUCT}: a conflict merging main, resolved by hand" if MERGE_TREE
                      else "git cannot make that merge again", why)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_merge_that_keeps_none_of_main_is_not_carried(self):
        # git merge -s ours: the head has the swap commit's files.
        swap = self.swapped()
        later = self.on_main({PRODUCT: LINES.replace(b"line 8\n", b"line 8 (main)\n"), "src/server/y.cpp": b"//\n"})
        self.assertEqual(self.merge_main("-s", "ours").returncode, 0)
        self.assertEqual(self.repo.git("rev-parse", "HEAD^{tree}"), self.repo.git("rev-parse", f"{swap}^{{tree}}"))
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"{PRODUCT}: not changed since {swap[:10]}, but git's merge of main changes it", why)
        self.assertIn(f"src/server/y.cpp: not changed since {swap[:10]}, but git's merge of main changes it", why)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_file_main_added_that_the_head_deletes_is_not_carried(self):
        swap = self.swapped()
        later = self.on_main({PRODUCT: LINES.replace(b"line 8\n", b"line 8 (main)\n"), "src/server/y.cpp": b"//\n"})
        self.assertEqual(self.merge_main().returncode, 0)
        self.repo.git("rm", "-q", "src/server/y.cpp")
        self.repo.git("commit", "-q", "-m", "drop y.cpp")
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"src/server/y.cpp: not changed since {swap[:10]}, but git's merge of main changes it", why)
        self.assertNotIn(f"{PRODUCT}:", why)

    @unittest.skipUnless(MERGE_TREE, NEEDS_MERGE_TREE)
    def test_a_reverted_merge_of_main_is_not_carried(self):
        swap = self.swapped()
        later = self.on_main({PRODUCT: LINES.replace(b"line 8\n", b"line 8 (main)\n"), "src/server/y.cpp": b"//\n"})
        self.assertEqual(self.merge_main().returncode, 0)
        self.repo.git("revert", "--no-edit", "-m", "1", "HEAD")
        self.assertEqual(self.repo.git("diff", "--name-only", swap, "HEAD"), "")
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"{PRODUCT}: not changed since {swap[:10]}, but git's merge of main changes it", why)
        self.assertIn(f"src/server/y.cpp: not changed since {swap[:10]}", why)

    def test_git_that_cannot_redo_the_merge_carries_nothing(self):
        swap = self.swapped()
        later = self.on_main({"src/server/y.cpp": b"//\n"})
        self.assertEqual(self.merge_main().returncode, 0)
        with mock.patch.object(ds.Git, "merge_tree", return_value=None):
            ok, _, why = self.carry(later)
        self.assertFalse(ok)
        self.assertIn(f"main ({later[:10]}) was merged since swap commit {swap[:10]}, and git cannot make that "
                      "merge again", why)

    def test_main_changed_dev_kit_source(self):
        swap = self.swapped()
        later = self.on_main({"flm-dev-kit/FLM_DLL/detail/foo_npu/bar.cpp": b"int g();\n"})
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"swap commit {swap[:10]}, the newest of the pull request, does not verify", why)
        self.assertIn("main gained 1 commit(s) touching the dev-kit sources or binaries", why)
        # Merged in, it is a dev-kit build input changed since the swap.
        self.assertEqual(self.merge_main().returncode, 0)
        ok, carried, why = self.carry(later)
        self.assertEqual((ok, carried), (False, ""))
        if MERGE_TREE:
            self.assertIn(f"what changed since {swap[:10]} stages dev-kit files again", why)

    def test_a_product_change_since_is_not_carried(self):
        swap = self.swapped()
        self.repo.commit({"src/server/y.cpp": b"//\n", "docs/notes.md": b"x\n"}, "review fix")
        ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"src/server/y.cpp: changed since swap commit {swap[:10]}", why)
        self.assertNotIn("docs/notes.md:", why)
        # Decided before the run is read.
        self.assertEqual(self.api.downloads, [])

    def test_dev_kit_source_since_is_not_carried(self):
        swap = self.swapped()
        self.repo.commit({"flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp": b"int f(int);\n"}, "engine fix")
        ok, _, why = self.carry()
        self.assertFalse(ok)
        self.assertIn(f"flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp: changed since swap commit {swap[:10]}", why)

    def test_binaries_and_gitlinks_since_are_not_carried(self):
        # Under src/lib and src/xclbins even documentation counts, and a
        # gitlink is compared like any file.
        swap = self.swapped()
        self.repo.commit({"src/xclbins/M-NPU2/NOTES.md": b"x\n"}, "a note beside the kernels")
        ok, _, why = self.carry()
        self.assertFalse(ok)
        self.assertIn(f"src/xclbins/M-NPU2/NOTES.md: changed since swap commit {swap[:10]}", why)
        self.repo.git("reset", "-q", "--hard", swap)
        self.repo.git("update-index", "--add", "--cacheinfo", f"160000,{self.base},third_party/sub")
        self.repo.git("commit", "-q", "-m", "a submodule")
        ok, _, why = self.carry()
        self.assertFalse(ok)
        self.assertIn(f"third_party/sub: changed since swap commit {swap[:10]}", why)

    def test_too_many_files_are_counted(self):
        self.swapped()
        self.repo.commit({f"src/server/f{i}.cpp": b"//\n" for i in range(8)}, "many")
        ok, _, why = self.carry()
        self.assertFalse(ok)
        self.assertIn("src/server/f4.cpp: changed since", why)
        self.assertNotIn("src/server/f5.cpp", why)
        self.assertIn("and 3 more", why)

    def test_a_swap_ci_change_is_not_carried(self):
        self.swapped({".github/actions/detect-changes/action.yml": b"# changed\n"})
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn("changes the CI that checks a swap or decides what a later push needs "
                      "(.github/actions/detect-changes/action.yml)", why)
        self.assertEqual(self.api.downloads, [])

    def test_a_change_to_the_deciding_code_is_not_carried(self):
        # changes.py decides what the push since the swap needs: a pull
        # request changing it does not judge its own push.
        self.swapped({".github/script/ci/changes.py": b"# changed\n"})
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn("(.github/script/ci/changes.py)", why)

    def test_a_swap_that_came_with_a_swap_ci_change_is_not_carried(self):
        # The swap commit must verify as it would as the head. Its run tested
        # with the pull request's known failure (a matching FAIL is only a
        # WARN), so a later push that drops the entry carries nothing either.
        known = ".github/script/npu_test/known_failures.json"
        swap = self.swapped({known: b'{"failures": []}\n'})
        ok, why = self.verify()
        self.assertFalse(ok)
        self.assertIn(f"also changes the dev-kit CI that checks a swap ({known})", why)
        self.repo.git("rm", "-q", known)
        self.repo.git("commit", "-q", "-m", "drop the known failure")
        self.assertEqual(ds.swap_ci_changed(ds.Git(self.repo.path), self.base, "HEAD"), [])
        ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"swap commit {swap[:10]}, the newest of the pull request, does not verify: up to it the pull "
                      f"request also changes the dev-kit CI that checks a swap ({known})", why)
        self.assertEqual(self.api.downloads, [])

    def test_a_fork_is_not_carried(self):
        self.swapped()
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        ok, carried, why = self.carry(head_repo="x/r")
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn("from a fork", why)

    def test_a_swap_that_no_longer_verifies(self):
        swap = self.swapped()
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        self.api.jobs_by_run[RUN][0]["steps"][2]["conclusion"] = "failure"
        ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn(f"swap commit {swap[:10]}, the newest of the pull request, does not verify: its summary job "
                      "did not pass", why)

    def test_the_newest_swap_is_read_from_the_trailers(self):
        swap = self.swapped()
        notes = self.repo.commit({"docs/notes.md": b"x\n"},
                                 f"notes\n\n{ds.TRAILER_RUN}: 5 is the run we compared with\n\nNothing else.")
        # A search of the message takes the notes commit for a swap commit.
        self.assertEqual(self.repo.git("rev-list", "-n", "1", f"--grep=^{ds.TRAILER_RUN}:", f"{self.base}..HEAD"),
                         notes)
        self.assertEqual(ds.Git(self.repo.path).newest_swap(self.base, "HEAD"), swap)
        self.assertEqual(self.carry()[:2], (True, swap))

    def test_outputs_and_summary(self):
        swap = self.swapped()
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        out, summary = self.tmp / "out.txt", self.tmp / "summary.md"
        env = {"GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary)}
        with mock.patch.dict(os.environ, env):
            ok, _, why = self.carry(None, "--github-output")
        self.assertTrue(ok, why)
        self.assertEqual(out.read_text(encoding="utf-8"), f"swap-verified=true\nswap-carried={swap}\n")
        text = summary.read_text(encoding="utf-8")
        self.assertIn(f"### Dev-kit swap: carried from swap commit {swap[:10]}", text)
        self.assertIn("No product build, NPU test, dev-kit build or staging runs for it.", text)
        # Not carried: the summary says why.
        self.repo.commit({"src/server/y.cpp": b"//\n"}, "fix")
        out.unlink()
        summary.unlink()
        with mock.patch.dict(os.environ, env):
            ok, _, why = self.carry(None, "--github-output")
        self.assertEqual(out.read_text(encoding="utf-8"), "swap-verified=false\nswap-carried=\n")
        text = summary.read_text(encoding="utf-8")
        self.assertIn("### Dev-kit swap: not verified", text)
        self.assertIn("src/server/y.cpp: changed since swap commit", text)

    def test_an_unexpected_error_carries_nothing(self):
        self.swapped()
        self.repo.commit({"docs/notes.md": b"x\n"}, "docs")
        with mock.patch.object(ds, "untested_changes", side_effect=KeyError("x")):
            ok, carried, why = self.carry()
        self.assertEqual((ok, carried), (False, ""))
        self.assertIn("unexpected KeyError", why)

    def test_changes_py_is_imported_only_to_carry(self):
        # main_moved keeps its own NON_CODE; changes.py is read only once the
        # pull request is known not to change it.
        self.assertEqual(ds.CARRY_PATHS, (".github/script/ci/changes.py",))
        self.assertNotIn("changes", vars(ds))


class Check(SwapCase):
    def test_nothing_changed(self):
        code, out = self.check()
        self.assertEqual(code, 0)
        self.assertIn("no prebuilt binary changed", out)
        self.assertEqual(self.api.downloads, [])

    def test_hand_edit_fails(self):
        self.assertTrue(ds.SWAP_ENFORCE)
        self.repo.commit({XRT_LIN: b"hand"})
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn(f"::error::{XRT_LIN} is not the bytes a verified swap commit", out)
        self.assertIn("devkit_swap.py fetch", out)

    def test_not_enforced_warns(self):
        self.repo.commit({XRT_LIN: b"hand"})
        with mock.patch.object(ds, "SWAP_ENFORCE", False):
            code, out = self.check()
        self.assertEqual(code, 0)
        self.assertIn(f"::warning::{XRT_LIN}", out)

    def test_verified_swap_passes(self):
        code, out, err = self.fetch()
        self.assertEqual(code, 0, out + err)
        code, out = self.check()
        self.assertEqual(code, 0)
        self.assertNotIn("::error::", out)
        self.assertIn("4 file(s) verified", out)

    def test_edit_after_the_swap(self):
        self.fetch()
        self.repo.commit({KERNEL: blob("later", 150)})
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn(f"::error::{KERNEL}", out)
        self.assertNotIn(f"::error::{XRT_LIN}", out)

    def test_deletions(self):
        self.repo.git("rm", "-q", "src/xclbins/M-NPU2/extra.xclbin")
        self.repo.git("commit", "-q", "-m", "drop an unassigned kernel")
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.repo.git("rm", "-q", KERNEL)
        self.repo.git("commit", "-q", "-m", "drop an assigned kernel")
        code, out = self.check()
        self.assertIn(f"::error::{KERNEL} is deleted, but the dev kit still assigns or builds it", out)

    def test_third_party(self):
        self.repo.commit({"src/lib/xrt/libaiebu.a": b"new aiebu", "src/lib/zlib1.dll": b"new zlib"})
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.assertIn("third-party", out)

    def test_unexpected_error_fails_when_enforced(self):
        self.repo.commit({XRT_LIN: b"hand"})
        with mock.patch.object(ds.devkit_check, "required_binaries", side_effect=ValueError("bad data")):
            code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("unexpected ValueError: bad data", out)
        with mock.patch.object(ds.devkit_check, "required_binaries", side_effect=ValueError("bad data")), \
                mock.patch.object(ds, "SWAP_ENFORCE", False):
            code, out = self.check()
        self.assertEqual(code, 0)
        self.assertIn("::warning::devkit_swap check could not run: unexpected ValueError: bad data", out)

    def test_fake_trailers_do_not_excuse(self):
        self.repo.commit({XRT_LIN: b"hand"}, f"x\n\n{ds.TRAILER_RUN}: {RUN}\n{ds.TRAILER_TESTED}: {self.head}")
        code, out = self.check()
        self.assertIn(f"::error::{XRT_LIN}", out)
        self.assertIn("does not verify", out)


class Pending(SwapCase):
    """summary's PENDING_STEP: fails while the branch lacks the staged files."""

    def write_manifests(self, new: dict) -> Path:
        d = self.tmp / "manifests"
        for os_name, runtime in ds.TEST_JOBS:
            mine = {p: v for p, v in new.items() if runtime == "xrt" and (
                p.startswith("src/xclbins/") or p.endswith(".so") == (os_name == "linux"))}
            m = manifest(os_name, runtime, mine, head=self.head, base=self.base)
            (d / ds.manifest_artifact(os_name, runtime)).mkdir(parents=True)
            (d / ds.manifest_artifact(os_name, runtime) / ds.MANIFEST_FILE).write_text(json.dumps(m))
        return d

    def pending(self, d: Path, *extra: str) -> tuple[int, str]:
        summary = self.tmp / "summary.md"
        code, out, _ = self.main("pending", "--manifests", str(d), "--head", self.head, "--run", RUN,
                                 "--summary", str(summary), "--repo-root", str(self.repo.path), *extra)
        self.summary = summary.read_text(encoding="utf-8") if summary.is_file() else ""
        return code, out

    def test_fails_with_the_command_when_files_differ(self):
        code, out = self.pending(self.write_manifests(NEW))
        self.assertEqual(code, 1)
        self.assertIn(f"python .github/script/ci/devkit_swap.py fetch --run {RUN}", out)
        self.assertIn("4 dev-kit file(s)", out)
        self.assertIn(f"::error title={ds.PENDING_STEP}::", out)
        self.assertIn("runs no NPU test again", out)
        self.assertIn("### Dev-kit swap pending", self.summary)
        self.assertNotIn("pull request of its own", out)
        self.assertNotIn("fork", out)

    def test_a_fork_gets_no_command_but_a_maintainer(self):
        d = self.write_manifests(NEW)
        code, out = self.pending(d, "--repo", "ROCm/FastFlowLM", "--head-repo", "someone/FastFlowLM")
        self.assertEqual(code, 1)
        self.assertNotIn("devkit_swap.py fetch", out + self.summary)
        self.assertIn("from a fork (someone/FastFlowLM): a maintainer needs to move its commits", self.summary)
        self.assertIn(f"::error title={ds.PENDING_STEP}::4 staged dev-kit file(s) are not committed: this pull "
                      "request is from a fork, and a maintainer needs to move its commits", out)
        # The workflow always passes --head-repo: a branch of this repository still gets the command.
        code, out = self.pending(d, "--repo", "ROCm/FastFlowLM", "--head-repo", "ROCm/FastFlowLM")
        self.assertIn(f"python .github/script/ci/devkit_swap.py fetch --run {RUN}", out)
        self.assertNotIn("fork", out)

    def test_passes_when_the_branch_has_them(self):
        self.repo.commit(NEW)
        self.head = self.repo.git("rev-parse", "HEAD")
        code, out = self.pending(self.write_manifests(NEW))
        self.assertEqual(code, 0, out)
        self.assertIn("no swap pending", out)
        self.assertEqual(self.summary, "")

    def test_passes_without_manifests(self):
        code, _ = self.pending(self.tmp / "none")
        self.assertEqual(code, 0)

    def test_missing_manifest_fails_when_staged(self):
        # devkit-stage said it staged: a lost or expired download must not
        # turn the pending verdict green.
        code, out = self.pending(self.tmp / "none", "--expect-staged")
        self.assertEqual(code, 1)
        self.assertIn("devkit-stage-manifest-linux-xrt/manifest.json is missing", out)
        d = self.write_manifests(NEW)
        (d / ds.manifest_artifact("windows", "hrx") / ds.MANIFEST_FILE).unlink()
        code, out = self.pending(d, "--expect-staged")
        self.assertEqual(code, 1)
        self.assertIn("devkit-stage-manifest-windows-hrx/manifest.json is missing", out)
        self.repo.commit(NEW)
        self.head = self.repo.git("rev-parse", "HEAD")
        code, out = self.pending(self.write_manifests_again(NEW), "--expect-staged")
        self.assertEqual(code, 0, out)

    def write_manifests_again(self, new: dict) -> Path:
        import shutil
        shutil.rmtree(self.tmp / "manifests")
        return self.write_manifests(new)

    def test_names_a_swap_ci_change(self):
        self.head = self.repo.commit({".github/workflows/build-and-test.yml": b"x: 1\n"}, "ci")
        code, out = self.pending(self.write_manifests(NEW), "--base", self.base)
        self.assertEqual(code, 1)
        self.assertIn("`.github/workflows/build-and-test.yml`", out)
        self.assertIn("move that change to a pull request of its own first", out)

    def test_broken_manifest_fails(self):
        d = self.write_manifests(NEW)
        (d / ds.manifest_artifact("linux", "xrt") / ds.MANIFEST_FILE).write_text("{")
        code, out = self.pending(d)
        self.assertEqual(code, 1)
        self.assertIn("::error::devkit_swap pending:", out)


class Manifests(unittest.TestCase):
    """parse_manifest: the manifest is data from the pull request's own job."""

    HEAD, BASE = "a" * 40, "b" * 40

    def good(self) -> dict:
        return manifest("windows", "xrt", {XRT_WIN: b"d", XRT_LIB: b"l", KERNEL: b"k"}, head=self.HEAD,
                        base=self.BASE)

    def parse(self, m: dict, os_name: str = "windows", runtime: str = "xrt") -> ds.Manifest:
        return ds.parse_manifest(json.dumps(m).encode(), os_name, runtime)

    def test_good(self):
        m = self.parse(self.good())
        self.assertEqual(sorted(e.repo_path for e in m.files), sorted([XRT_WIN, XRT_LIB, KERNEL]))
        self.assertFalse(any(e.new for e in m.files))

    def test_bad(self):
        cases = {
            "absolute": ("repo_path", "/src/lib/xrt/x.dll"),
            "dotdot": ("repo_path", "src/lib/xrt/../../../x.dll"),
            "backslash": ("repo_path", "src\\lib\\xrt\\x.dll"),
            "drive": ("repo_path", "C:/src/lib/xrt/x.dll"),
            "other runtime": ("repo_path", "src/lib/hrx/foo_npu.dll"),
            "nested lib": ("repo_path", "src/lib/xrt/sub/foo_npu.dll"),
            "extension": ("repo_path", "src/lib/xrt/foo_npu.exe"),
            "linux name on windows": ("repo_path", "src/lib/xrt/libfoo.so"),
            "artifact": ("artifact", "devkit-libs-lin-xrt"),
            "artifact path": ("artifact_path", "../foo_npu.dll"),
            "size": ("size", -1),
            "bool size": ("size", True),
            "sha256": ("sha256", "zz"),
            "kind": ("kind", "script"),
            "new": ("new", "yes"),
        }
        for why, (key, value) in cases.items():
            with self.subTest(why):
                m = self.good()
                entry = next(e for e in m["files"] if e["repo_path"] == XRT_WIN)
                entry[key] = value
                with self.assertRaises(ds.ManifestError):
                    self.parse(m)
        with self.assertRaises(ds.ManifestError):
            self.parse(self.good(), "linux")
        m = self.good()
        m["files"].append(dict(m["files"][0]))
        with self.assertRaisesRegex(ds.ManifestError, "listed twice"):
            self.parse(m)
        for path in ("src/xclbins/attn.xclbin", "src/xclbins/M-NPU2/sub/attn.xclbin"):
            with self.subTest(kernel=path):
                bad_kernel = self.good()
                entry = next(e for e in bad_kernel["files"] if e["repo_path"] == KERNEL)
                entry["repo_path"], entry["artifact_path"] = path, path[len("src/xclbins/"):]
                with self.assertRaisesRegex(ds.ManifestError, "src/xclbins/<folder>/<slot>.xclbin"):
                    self.parse(bad_kernel)
        # A control-packet switch file is a kernel slot too.
        sw = self.good()
        entry = next(e for e in sw["files"] if e["repo_path"] == KERNEL)
        entry["repo_path"], entry["artifact_path"] = "src/xclbins/M-NPU2/m.switches", "M-NPU2/m.switches"
        self.parse(sw)
        # A third-party file is no dev-kit build, whatever its name.
        third = manifest("windows", "xrt", {"src/lib/xrt/aiebu_static.lib": b"a"}, head=self.HEAD, base=self.BASE)
        with self.assertRaisesRegex(ds.ManifestError, "third-party"):
            self.parse(third)
        # An import library comes with its DLL.
        lone = manifest("windows", "xrt", {XRT_LIB: b"l", KERNEL: b"k"}, head=self.HEAD, base=self.BASE)
        with self.assertRaisesRegex(ds.ManifestError, "no foo_npu.dll beside it"):
            self.parse(lone)
        # And a DLL with its import library: the build links the one.
        lone = manifest("windows", "xrt", {XRT_WIN: b"d"}, head=self.HEAD, base=self.BASE)
        with self.assertRaisesRegex(ds.ManifestError, "no foo_npu.lib beside it"):
            self.parse(lone)
        # A manifest from before the staging (schema 1).
        old = self.good()
        old["schema"] = 1
        with self.assertRaisesRegex(ds.ManifestError, "not a schema 2 manifest"):
            self.parse(old)
        with self.assertRaises(ds.ManifestError):
            ds.parse_manifest(b"{", "windows", "xrt")
        with self.assertRaises(ds.ManifestError):
            ds.parse_manifest(b" " * (ds.MAX_MANIFEST_BYTES + 1), "windows", "xrt")

    def test_every_staged_entry_is_swapped(self):
        lin = manifest("linux", "xrt", {KERNEL: b"k", "src/xclbins/N-NPU2/a.xclbin": b"n"}, head=self.HEAD,
                       base=self.BASE)
        entries, notes, errors = ds.plan_swap({("linux", "xrt"): self.parse(lin, "linux")}, RUN, self.HEAD)
        self.assertEqual((sorted(entries), notes, errors), ([KERNEL, "src/xclbins/N-NPU2/a.xclbin"], [], []))

    def test_disagreeing_manifests(self):
        lin = manifest("linux", "xrt", {KERNEL: b"k1"}, head=self.HEAD, base=self.BASE)
        win = manifest("windows", "xrt", {KERNEL: b"k2"}, head=self.HEAD, base=self.BASE)
        _, _, errors = ds.plan_swap({("linux", "xrt"): self.parse(lin, "linux"),
                                     ("windows", "xrt"): self.parse(win)}, RUN, self.HEAD)
        self.assertIn(f"{KERNEL}: the manifests disagree on its bytes", errors)

    def test_other_run(self):
        m = self.parse(self.good())
        _, _, errors = ds.plan_swap({("windows", "xrt"): m}, "999", self.HEAD)
        self.assertTrue(errors and "not run 999" in errors[0])


class Zips(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, self.tmp)

    def read(self, data: bytes, member: str = "a/b.xclbin", size: int | None = 3) -> bytes:
        path = self.tmp / "z.zip"
        path.write_bytes(data)
        return ds.read_zip_member(path, member, size)

    def test_reads_one_member(self):
        self.assertEqual(self.read(zip_of({"a/b.xclbin": b"abc", "a/c.xclbin": b"x"})), b"abc")

    def test_rejects(self):
        # Any unsafe entry fails the whole zip, even beside a good member.
        for name in ("/abs.xclbin", "a/../b", "a\\b", "C:/x", "a//b", "./a"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ds.SwapError, "unsafe entry name"):
                    self.read(zip_of({"a/b.xclbin": b"abc", name: b"x"}))
        with self.assertRaisesRegex(ds.SwapError, "the manifest says"):
            self.read(zip_of({"a/b.xclbin": b"abcd"}))
        with self.assertRaisesRegex(ds.SwapError, "missing"):
            self.read(zip_of({"other": b"x"}))
        with self.assertRaisesRegex(ds.SwapError, "symbolic link"):
            self.read(zip_of({"a/b.xclbin": b"abc"}, symlinks=("a/l",)))
        with self.assertRaisesRegex(ds.SwapError, "unreadable"):
            self.read(b"not a zip")


class Redirects(unittest.TestCase):
    """Api sends its token to the API host only: no redirect is followed."""

    def test_api_call_does_not_follow_a_redirect(self):
        import http.server
        import threading
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get("Authorization")))
                if self.path.startswith("/elsewhere"):
                    body = b"{}"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(301)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        api = ds.Api(REPO, "secret", base=f"http://127.0.0.1:{server.server_port}")
        with self.assertRaisesRegex(ds.SwapError, r"HTTP 301 \(a redirect, not followed"):
            api.run("1")
        self.assertEqual([p for p, _ in seen], [f"/repos/{REPO}/actions/runs/1"])


class Retries(unittest.TestCase):
    """A server error or a dropped connection is retried; a client error is
    an answer. GitHub answered a 73-job run's jobs list with 502s."""

    def serve(self, codes: list[int]) -> tuple["ds.Api", list[str]]:
        import http.server
        import threading
        seen, codes = [], list(codes)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append(self.path)
                code = codes.pop(0) if codes else 200
                body = b'{"jobs": [{"id": 7}]}' if code == 200 else b"{}"
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        sleep = mock.patch.object(ds.time, "sleep")
        self.sleeps = sleep.start()
        self.addCleanup(sleep.stop)
        return ds.Api(REPO, "secret", base=f"http://127.0.0.1:{server.server_port}"), seen

    def test_server_errors_are_retried(self):
        api, seen = self.serve([502, 503])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(api.jobs("1"), [{"id": 7}])
        self.assertEqual(len(seen), 3)
        self.assertEqual([c.args[0] for c in self.sleeps.call_args_list], list(ds.RETRY_PAUSES[:2]))
        self.assertIn("HTTP 502; retrying", err.getvalue())

    def test_a_client_error_is_not_retried(self):
        api, seen = self.serve([404])
        with self.assertRaisesRegex(ds.SwapError, "HTTP 404"):
            api.run("1")
        self.assertEqual(len(seen), 1)
        self.sleeps.assert_not_called()

    def test_gives_up_after_the_last_pause(self):
        api, seen = self.serve([502] * (len(ds.RETRY_PAUSES) + 1))
        with contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaisesRegex(ds.SwapError, r"actions/runs/1: HTTP 502$"):
            api.run("1")
        self.assertEqual(len(seen), len(ds.RETRY_PAUSES) + 1)

    def test_a_dropped_connection_is_retried(self):
        calls = []

        def attempt():
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionResetError("reset by peer")
            return "ok"
        with mock.patch.object(ds.time, "sleep"), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ds._retrying("x", attempt), "ok")
        self.assertEqual(len(calls), 2)

    def test_a_swap_error_is_not_retried(self):
        def attempt():
            raise ds.SwapError("artifact 1: larger than 10 bytes")
        with mock.patch.object(ds.time, "sleep") as sleep, self.assertRaises(ds.SwapError):
            ds._retrying("x", attempt)
        sleep.assert_not_called()


class JobsPages(unittest.TestCase):
    """A run's jobs are listed JOBS_PER_PAGE (30) at a time. GitHub answers
    502 to 100 of a large run's every time: #1529's run 50162178531, 92 jobs
    on its third attempt, failed at 100 and listed at 60, and
    devkit-auto-swap's plan, which read it 100 at a time, swapped nothing."""

    def test_jobs_are_listed_30_at_a_time(self):
        calls = []

        def fake_get(self, path, params=None):
            calls.append((path, dict(params or {})))
            count = ds.JOBS_PER_PAGE if params["page"] < 4 else 2
            return {"jobs": [{"id": params["page"] * 100 + i} for i in range(count)]}
        with mock.patch.object(ds.Api, "_get", fake_get):
            jobs = ds.Api(REPO, "t").jobs("1")
        self.assertEqual(ds.JOBS_PER_PAGE, 30)
        self.assertEqual(len(jobs), 92)
        self.assertEqual([(c[1]["page"], c[1]["per_page"], c[1]["filter"]) for c in calls],
                         [(1, 30, "latest"), (2, 30, "latest"), (3, 30, "latest"), (4, 30, "latest")])
        self.assertEqual({c[0] for c in calls}, {"actions/runs/1/jobs"})

    def test_no_jobs_list_in_the_ci_asks_for_100(self):
        """Every request for a run's jobs in the CI's scripts, workflows and
        actions asks for fewer than 100 a page (gh api and GitHub default to
        30); a _paged call names its per_page."""
        import re
        root = HERE.parents[2]
        files = [*(root / ".github/script").rglob("*.py"), *(root / ".github/workflows").glob("*.yml"),
                 *(root / ".github/actions").rglob("*.yml")]
        seen, bad = 0, []
        for path in files:
            if path.name.startswith("test_"):
                continue
            lines = path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if not re.search(r"actions/runs/[^\s\"']*/jobs", line):
                    continue
                seen += 1
                window = " ".join(lines[i:i + 3])
                if re.search(r"per_page[\"']?\s*[:=]\s*100\b", window) \
                        or ("_paged(" in window and "per_page" not in window):
                    bad.append(f"{path.relative_to(root).as_posix()}:{i + 1}")
        self.assertGreaterEqual(seen, 5)
        self.assertEqual(bad, [])


class Targets(unittest.TestCase):
    def test_symlinked_directory_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        (tmp / "outside").mkdir()
        (tmp / "repo" / "src").mkdir(parents=True)
        try:
            os.symlink(tmp / "outside", tmp / "repo" / "src" / "xclbins", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("cannot create a symbolic link here")
        with self.assertRaisesRegex(ds.SwapError, "symbolic link"):
            ds.safe_target(tmp / "repo", "src/xclbins/M/a.xclbin")


class MainMoved(unittest.TestCase):
    """main_moved: which commits on main since a run's base make its swap
    stale (documentation under SOURCE_PATHS does not; code, build inputs and
    binaries do)."""

    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        self.repo = Repo(tmp)
        self.base = self.repo.commit({**DEVKIT_DATA, **OLD}, "base")
        self.git = ds.Git(self.repo.path)

    def moved(self, files: dict[str, bytes]) -> list[str]:
        commit = self.repo.commit(files)
        moved = ds.main_moved(self.git, self.base, "main")
        self.assertIn(moved, ([], [commit]))
        return moved

    def test_docs_only_does_not_count(self):
        # Like a pull request editing only the Markdown under FLM_DLL.
        self.assertEqual(self.moved({"flm-dev-kit/FLM_DLL/README.md": b"# x\n",
                                     "flm-dev-kit/FLM_DLL/detail/foo_npu/NOTES.md": b"x\n",
                                     "flm-dev-kit/FLM_Xclbin/.gitignore": b"build/\n"}), [])

    def test_elsewhere_does_not_count(self):
        self.assertEqual(self.moved({"src/server/x.cpp": b"//\n", "flm-dev-kit/FLM_Pybind/x.cpp": b"//\n"}), [])

    def test_code_counts(self):
        for path in ("flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp", "flm-dev-kit/FLM_DLL/detail/foo_npu/Makefile",
                     "flm-dev-kit/FLM_Xclbin/x/gen.py"):
            with self.subTest(path=path):
                self.assertEqual(len(self.moved({path: path.encode()})), 1)
                self.base = self.repo.git("rev-parse", "HEAD")

    def test_docs_beside_code_counts(self):
        self.assertEqual(len(self.moved({"flm-dev-kit/FLM_DLL/README.md": b"# y\n",
                                         "flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp": b"//\n"})), 1)

    def test_binaries_count(self):
        # Anything under src/lib and src/xclbins, even a Markdown file.
        for path, data in ((KERNEL, blob("main-k")), (XRT_LIN, blob("main-so")),
                           ("src/xclbins/M-NPU2/README.md", b"# x\n"), ("src/lib/xrt/notes.md", b"x\n")):
            with self.subTest(path=path):
                self.assertEqual(len(self.moved({path: data})), 1)
                self.base = self.repo.git("rev-parse", "HEAD")

    def test_merged_side_branch(self):
        self.repo.git("checkout", "-q", "-b", "side")
        code = self.repo.commit({"flm-dev-kit/FLM_DLL/detail/foo_npu/foo.cpp": b"//\n"})
        docs = self.repo.commit({"flm-dev-kit/FLM_DLL/README.md": b"# x\n"})
        self.repo.git("checkout", "-q", "main")
        self.repo.commit({"src/server/x.cpp": b"//\n"})
        self.repo.git("merge", "-q", "--no-ff", "-m", "merge", "side")
        moved = ds.main_moved(self.git, self.base, "main")
        self.assertIn(code, moved)
        self.assertNotIn(docs, moved)

    def test_unknown_or_unrelated_base(self):
        with self.assertRaisesRegex(ds.SwapError, "not in this clone"):
            ds.main_moved(self.git, "0" * 40, "main")
        self.repo.git("checkout", "-q", "--orphan", "other")
        other = self.repo.commit({"x.txt": b"x\n"})
        with self.assertRaisesRegex(ds.SwapError, "is not a commit of main"):
            ds.main_moved(self.git, other, "main")

    def test_non_code_is_changes_pys(self):
        # verify runs the pull request's code, and changes.py is not in
        # SWAP_CI_PATHS: main_moved keeps its own copy of NON_CODE, which
        # must stay equal to changes.py's.
        import changes
        self.assertEqual((ds.NON_CODE.pattern, ds.NON_CODE.flags),
                         (changes.NON_CODE.pattern, changes.NON_CODE.flags))
        self.assertNotIn("changes", vars(ds))


class Wiring(unittest.TestCase):
    """devkit_check.py's swap wiring rule, on this tree and on a broken copy."""

    def test_tree(self):
        errors: list = []
        self.assertEqual(dc.check_swap_wiring(dc.REPO_ROOT, errors), 4)
        self.assertEqual(errors, [])

    def test_a_split_test_job_counts_every_part(self):
        # Each product test job runs its chat suite as a job of its own: both must pass.
        self.assertEqual(set(ds.TEST_JOB_PARTS), set(ds.TEST_JOBS))
        base = [summary_job(False), {"name": ds.STAGE_JOB, "conclusion": "success"}]
        base += [{"name": n, "conclusion": "success"} for n in ds.TEST_JOBS.values()]
        for key, name in ds.TEST_JOBS.items():
            with self.subTest(job=name):
                chat = f"{name} (chat)"
                self.assertEqual(ds.TEST_JOB_PARTS[key], (chat,))
                _, tests = ds.check_jobs(base + [{"name": chat, "conclusion": "success"}])
                self.assertEqual(tests[key], "success")
                _, tests = ds.check_jobs(base + [{"name": chat, "conclusion": "failure"}])
                self.assertEqual(tests[key], "failure")
                self.assertEqual({k for k, v in tests.items() if v != "success"}, {key})
                # A run from before the split has no chat part.
                _, tests = ds.check_jobs(base)
                self.assertEqual(tests[key], "success")

    def test_the_workflow_makes_every_part(self):
        # devkit_check.py: the job TEST_JOBS names makes each of its TEST_JOB_PARTS.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        rel = dc.BUILD_WORKFLOW
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        text = (dc.REPO_ROOT / rel).read_text(encoding="utf-8")
        name = "    name: Test Linux HRX portable${{ matrix.part == 'chat' && ' (chat)' || '' }}\n"
        matrix = "      matrix:\n        part: [chat, rest]\n"
        job = text.split("\n  test-lin-hrx-portable:\n", 1)[1].split("\n  test-", 1)[0]
        self.assertIn(name, job)
        self.assertIn(matrix, job)
        for old, new in ((name, name.replace("' (chat)'", "' [chat]'")),
                         (matrix, matrix.replace("[chat, rest]", "[talk, rest]"))):
            with self.subTest(new=new):
                (tmp / rel).write_text(text.replace(job, job.replace(old, new)), encoding="utf-8")
                errors: list = []
                dc.check_swap_wiring(tmp, errors)
                self.assertEqual(errors, [f'{rel}: devkit_swap.py TEST_JOB_PARTS expects the job named '
                                          '"Test Linux HRX portable" to run a part named "Test Linux HRX portable '
                                          '(chat)" (a matrix part whose name adds " (chat)")'])
        (tmp / rel).write_text(text, encoding="utf-8")
        errors = []
        dc.check_swap_wiring(tmp, errors)
        self.assertEqual(errors, [])

    def test_stage_artifact_names(self):
        # The staged files' artifact: uploaded by devkit-stage, mapped by
        # devkit-stage-apply, named by the build workflows.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        texts = {}
        for rel in (dc.BUILD_WORKFLOW, dc.STAGE_APPLY_ACTION, dc.LIN_BUILD_WORKFLOW, dc.WIN_BUILD_WORKFLOW):
            texts[rel] = (dc.REPO_ROOT / rel).read_text(encoding="utf-8")
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        cases = [
            (dc.BUILD_WORKFLOW, "name: devkit-stage-win-hrx\n", "name: devkit-stage-windows-hrx\n",
             "must upload the staged files as devkit-stage-win-hrx"),
            (dc.STAGE_APPLY_ACTION, "devkit-stage-lin-hrx)", "devkit-stage-linux-hrx)",
             "must map devkit-stage-lin-hrx"),
            (dc.LIN_BUILD_WORKFLOW, "artifact: devkit-stage-lin-${{", "artifact: devkit-stage-linux-${{",
             "must name the artifact devkit-stage-lin-<xrt|hrx>"),
            (dc.WIN_BUILD_WORKFLOW, "&& 'hrx' || 'xrt' }}", "&& 'HRX' || 'xrt' }}",
             "must name the artifact devkit-stage-win-<xrt|hrx>"),
            # The MSI stages the XRT files by their literal name.
            (dc.WIN_BUILD_WORKFLOW, "artifact: devkit-stage-win-xrt\n", "artifact: devkit-stage-windows-xrt\n",
             "the msi job's devkit-stage-apply step must name the artifact devkit-stage-win-xrt"),
        ]
        for broken, old, new, needle in cases:
            with self.subTest(file=broken, old=old):
                for rel, text in texts.items():
                    if rel == broken:
                        self.assertIn(old, text)
                        text = text.replace(old, new)
                    (tmp / rel).write_text(text, encoding="utf-8")
                errors: list = []
                self.assertEqual(dc.check_swap_wiring(tmp, errors), 4)
                self.assertTrue(any(needle in e for e in errors), errors)

    def test_broken(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        rel = dc.BUILD_WORKFLOW
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        text = (dc.REPO_ROOT / rel).read_text(encoding="utf-8")
        text = text.replace("name: devkit-stage-manifest-windows-hrx", "name: stage-manifest-windows-hrx")
        text = text.replace("    name: Test Windows HRX${{", "    name: Test Win HRX${{")
        text = text.replace(f"- name: {ds.PENDING_STEP}", "- name: Swap pending")
        text = text.replace("devkit_swap.py check", "devkit_swap.py chek")
        (tmp / rel).write_text(text, encoding="utf-8")
        errors: list = []
        dc.check_swap_wiring(tmp, errors)
        joined = "\n".join(errors)
        self.assertIn("as devkit-stage-manifest-windows-hrx", joined)
        self.assertIn('exactly one job named "Test Windows HRX"', joined)
        self.assertIn(f'a step named "{ds.PENDING_STEP}"', joined)
        self.assertIn("must run devkit_swap.py check", joined)

    def test_the_shadow_job_check_jobs_passes_over(self):
        # CARRY_VERDICT_JOB is the name the jobs API lists for the job: its
        # id, as it has no name of its own. It continues on error, so its
        # failure fails no run.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        rel = dc.BUILD_WORKFLOW
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        text = (dc.REPO_ROOT / rel).read_text(encoding="utf-8")
        key = f"\n  {ds.CARRY_VERDICT_JOB}:\n"
        block = re.search(rf"(?ms)^  {re.escape(ds.CARRY_VERDICT_JOB)}:\n.*?(?=^  [\w-]+:\n)", text).group(0)
        self.assertEqual(text.count(key), 1)
        self.assertEqual(block.count("\n    continue-on-error: true\n"), 1)
        broken = {"renamed": text.replace(key, f"\n  {ds.CARRY_VERDICT_JOB}-shadow:\n"),
                  "named": text.replace(key, f"{key}    name: Carried verdict\n"),
                  "fails the run": text.replace(block, block.replace("\n    continue-on-error: true\n", "\n"))}
        for case, new in broken.items():
            with self.subTest(case=case):
                (tmp / rel).write_text(new, encoding="utf-8")
                errors: list = []
                dc.check_swap_wiring(tmp, errors)
                self.assertEqual(errors, [f"{rel}: the {ds.CARRY_VERDICT_JOB} job must exist, keep its id as its "
                                          f"name and continue on error (devkit_swap.py CARRY_VERDICT_JOB: "
                                          "check_jobs passes over its failure; delete that with the job)"])

    def test_pending_without_expect_staged(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(rmtree, tmp)
        rel = dc.BUILD_WORKFLOW
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        text = (dc.REPO_ROOT / rel).read_text(encoding="utf-8")
        self.assertIn(" --expect-staged", text)
        (tmp / rel).write_text(text.replace(" --expect-staged", ""), encoding="utf-8")
        errors: list = []
        dc.check_swap_wiring(tmp, errors)
        self.assertIn("devkit_swap.py pending --expect-staged", "\n".join(errors))

    def test_build_and_test(self):
        text = (dc.REPO_ROOT / dc.BUILD_WORKFLOW).read_text(encoding="utf-8")
        jobs = {k: "\n".join(v) for k, v in dc._jobs(text).items()}
        self.assertIn("      devkit-full-refresh:\n", text)
        changes_job = jobs["changes"]
        self.assertLess(changes_job.index("devkit_swap.py verify"),
                        changes_job.index("uses: ./.github/actions/detect-changes"))
        self.assertIn("swap-verified: ${{ steps.swap.outputs.swap-verified }}", changes_job)
        self.assertIn("if: github.event_name == 'pull_request'", changes_job)
        # A later head may carry the newest swap commit's verdict: the
        # verify step's swap-carried reaches changes.py (detect-changes) and
        # the shadow selector, and the job passes changes.py's on.
        self.assertIn('--head-repo "${HEAD_REPO}" --carry --github-output', changes_job)
        self.assertIn("swap-carried: ${{ steps.swap.outputs.swap-carried }}", changes_job)
        self.assertIn('--swap-carried "${SWAP_CARRIED}"', changes_job)
        self.assertIn("swap-carried: ${{ steps.detect.outputs.swap-carried }}", changes_job)
        detect = (dc.REPO_ROOT / ".github/actions/detect-changes/action.yml").read_text(encoding="utf-8")
        self.assertIn('--swap-carried "${SWAP_CARRIED}"', detect)
        self.assertIn("value: ${{ steps.changes.outputs.swap_carried }}", detect)
        # The full refresh tests on the dispatch's tier (default pr), every
        # catalog model required; it does not force the full tier.
        self.assertIn("tier: ${{ inputs.tier }}", changes_job)
        self.assertNotIn("inputs.devkit-full-refresh && 'full'", changes_job)
        stage = jobs[ds.STAGE_JOB]
        for line in ('[ "${FULL_REFRESH}" = true ] && args+=(--require-all --full-refresh)',
                     "HEAD_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
                     "BASE_SHA: ${{ needs.changes.outputs.devkit-base }}",
                     # Only the pull request's dev-kit builds: pushes and the
                     # nightly (the -main callers) leave the product builds
                     # waiting for nothing.
                     "    needs: [changes, devkit-engines, devkit-xclbins]"):
            self.assertIn(line, stage)
        for job, area in (("devkit-engines-main", "dll"), ("devkit-xclbins-main", "xclbin")):
            with self.subTest(job=job):
                self.assertIn("github.event_name != 'pull_request'", jobs[job])
                # Nightly always; a push or dispatch only when it selects
                # the area (a dispatch selects every area), not every push.
                self.assertIn("github.event_name == 'schedule'", jobs[job])
                self.assertIn(f"contains(format(',{{0}},', needs.changes.outputs.devkit-areas), ',{area},')",
                              jobs[job])
                self.assertNotIn("github.event_name == 'push'", jobs[job])
        # smolvla-package.yml takes its bitstreams from the newest run whose
        # devkit-xclbins-main build shards and assemble job all succeeded
        # (assemble also runs after a failed shard, with a partial tree),
        # whatever the run's conclusion (the nightly's often fails on a
        # product test), and checks SmolVLA's kernels are all there.
        smolvla = (dc.REPO_ROOT / ".github/workflows/smolvla-package.yml").read_text(encoding="utf-8")
        self.assertIn('"devkit-xclbins-main / assemble"', smolvla)
        self.assertIn('"devkit-xclbins-main / build (shard "', smolvla)
        self.assertIn('all(j["conclusion"] == "success" for j in mine)', smolvla)
        self.assertIn('["models"]["smolvla:500m"]', smolvla)
        self.assertNotIn("status=success", smolvla)
        xclbins = dc._jobs((dc.REPO_ROOT / ".github/workflows/devkit-xclbins.yml").read_text(encoding="utf-8"))
        self.assertIn("assemble", xclbins)
        for job in ("build-lin-xrt-portable", "build-lin-hrx-deb", "build-win-xrt", "build-win-source"):
            with self.subTest(job=job):
                self.assertIn("    needs: [changes, devkit-stage]", jobs[job])
                self.assertIn("(needs.devkit-stage.result == 'success' || needs.devkit-stage.result == 'skipped')",
                              jobs[job])
                self.assertIn("devkit-stage: ${{ needs.devkit-stage.outputs.staged == 'true' }}", jobs[job])
        # The binaries check fails summary, not the changes job.
        self.assertIn("continue-on-error: true", changes_job)
        self.assertIn("binaries-check: ${{ steps.binaries.outcome }}", changes_job)
        self.assertIn("&& 'refresh'", jobs["devkit-bench"])
        summary = jobs["summary"]
        self.assertIn('[ "${SWAP_VERIFIED}" = true ] && STAGE_REQUESTED=false', summary)
        self.assertIn('if [ "${BINARIES}" = failure ]; then', summary)
        self.assertIn("devkit_swap.py pending", summary)
        # Nothing here writes: no grant of a write permission.
        self.assertNotRegex(text, r"(?m)^\s+[a-z-]+: write\s*$")

    def test_required_binaries(self):
        req = dc.required_binaries(dc.REPO_ROOT)
        self.assertIn("src/lib/hrx/qwen3_npu.lib", req)
        self.assertIn("src/lib/xrt/libq4_npu_eXpress.so", req)
        self.assertTrue(any(p.startswith("src/xclbins/") for p in req))
        self.assertNotIn("src/lib/xrt/libaiebu.a", req)
        self.assertNotIn("src/xclbins/MiniCPM-OCR-1.0-NPU2/conv.xclbin", req)


if __name__ == "__main__":
    unittest.main()
