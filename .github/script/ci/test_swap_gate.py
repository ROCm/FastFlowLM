# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for swap_gate.py: python3 -m unittest test_swap_gate (from .github/script/ci).
cpu-tests.yml's wiring of the gate is test_cpu_tests.py's."""

from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devkit_swap as ds  # noqa: E402
import swap_gate  # noqa: E402

REPO = "ROCm/FastFlowLM"
WORKFLOW = "cpu-tests.yml"
LIB = "src/lib/xrt/flm_qwen3.dll"
XCLBIN = "src/xclbins/Qwen3-NPU2/mm.xclbin"
RUN = "52199135777"


def run(sha, conclusion="success", run_id=1, created="2026-12-27T10:00:00Z", status="completed",
        event="pull_request"):
    return {"id": run_id, "head_sha": sha, "event": event, "status": status, "conclusion": conclusion,
            "created_at": created}


class FakeApi:
    """runs() answers its table whatever it is asked (the gate picks the
    runs of its sha), or raises error; what it was asked is in .asked."""

    def __init__(self, runs=(), error=None):
        self.table, self.error, self.asked = list(runs), error, []

    def runs(self, workflow, sha):
        self.asked.append((workflow, sha))
        if self.error:
            raise self.error
        return self.table


class Repo:
    """A throwaway repository; git with no user configuration."""

    def __init__(self, root: Path):
        self.root = root
        self.hooks = root.parent / f"{root.name}-hooks"
        self.root.mkdir()
        self.hooks.mkdir()
        self.git("init", "-q", "-b", "main")

    def git(self, *args, stdin=None):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                               "-c", "core.autocrlf=false", "-c", f"core.hooksPath={self.hooks}", "-C",
                               str(self.root), *args], input=stdin, capture_output=True, text=True,
                              check=True).stdout.strip()

    def write(self, files: dict):
        for rel, data in files.items():
            path = self.root / rel
            if data is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))

    def commit(self, files: dict, message: str = "c") -> str:
        self.write(files)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-F", "-", stdin=message)
        return self.git("rev-parse", "HEAD")


def swap_message(run_id: str, tested: str, paths) -> str:
    """The message devkit_swap.py fetch commits a swap with."""
    entries = [SimpleNamespace(kind="engine" if p.startswith("src/lib/") else "kernel", repo_path=p) for p in paths]
    return ds.commit_message(run_id, tested, entries)


class Base(unittest.TestCase):
    """main, then the pull request's tested commit (a dev-kit source change)."""

    def setUp(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        self.repo = Repo(Path(tmp) / "repo")
        self.main = self.repo.commit({"src/server/server.cpp": "int main() {}\n", LIB: b"\x00old",
                                      XCLBIN: b"\x00old", "flm-dev-kit/FLM_DLL/qwen3.cpp": "int x;\n",
                                      "README.md": "x\n"}, "main")
        self.tested = self.repo.commit({"flm-dev-kit/FLM_DLL/qwen3.cpp": "int x = 1;\n"}, "the change")
        self.api = FakeApi([run(self.tested)])

    def swap(self, files=None, run_id=RUN, tested=None, message=None):
        """A swap commit on HEAD, as fetch makes it: files (path -> bytes,
        None deletes) and its message, or message."""
        files = {LIB: b"\x00new", XCLBIN: b"\x00new"} if files is None else files
        tested = tested or self.repo.git("rev-parse", "HEAD")
        return self.repo.commit(files, message if message is not None else swap_message(run_id, tested, files))

    def decide(self, head):
        return swap_gate.decide(self.repo.root, head, self.api, WORKFLOW)


class Decide(Base):

    def test_a_swap_commit_on_a_tested_commit_that_passed(self):
        head = self.swap()
        skip, why = self.decide(head)
        self.assertTrue(skip, why)
        self.assertEqual(self.api.asked, [(WORKFLOW, self.tested)])
        self.assertIn(f"Build and Test run {RUN}", why)
        self.assertIn("2 file(s) under src/lib/ and src/xclbins/", why)
        # devkit_swap.py reads the same trailers off the same commit.
        self.assertEqual(ds.trailer_values(ds.Git(self.repo.root), head), (RUN, self.tested))

    def test_a_deletion_under_the_roots_counts(self):
        self.assertTrue(self.decide(self.swap({XCLBIN: None}))[0])

    def test_no_swap_commit(self):
        skip, why = self.decide(self.tested)
        self.assertFalse(skip)
        self.assertIn("is no dev-kit swap commit", why)
        # A binaries-only commit without the trailers is a hand edit
        # (devkit_swap.py check), no swap.
        head = self.repo.commit({LIB: b"\x00hand"}, "update the dll")
        self.assertFalse(self.decide(head)[0])
        self.assertEqual(self.api.asked, [])

    def test_exactly_one_trailer_of_each(self):
        tested = self.tested
        bad = {
            "two runs": f"x\n\n{ds.TRAILER_RUN}: 1\n{ds.TRAILER_RUN}: 2\n{ds.TRAILER_TESTED}: {tested}\n",
            "two tested": f"x\n\n{ds.TRAILER_RUN}: 1\n{ds.TRAILER_TESTED}: {tested}\n{ds.TRAILER_TESTED}: {tested}\n",
            "no tested": f"x\n\n{ds.TRAILER_RUN}: 1\n",
            "no run": f"x\n\n{ds.TRAILER_TESTED}: {tested}\n",
            "a run that is no id": f"x\n\n{ds.TRAILER_RUN}: soon\n{ds.TRAILER_TESTED}: {tested}\n",
            "a short sha": f"x\n\n{ds.TRAILER_RUN}: 1\n{ds.TRAILER_TESTED}: {tested[:12]}\n",
            "another key's case": f"x\n\ndevkit-swap-run: 1\n{ds.TRAILER_TESTED}: {tested}\n",
        }
        for name, message in bad.items():
            with self.subTest(name):
                self.repo.git("reset", "-q", "--hard", tested)
                head = self.swap(message=message)
                skip, why = self.decide(head)
                self.assertFalse(skip, why)
                self.assertIn("needs exactly one", why)
                # Nor is it a swap commit to devkit_swap.py.
                with self.assertRaises(ds.SwapError):
                    ds.trailer_values(ds.Git(self.repo.root), head)
        # Trailers that are not the message's last paragraph are none.
        self.repo.git("reset", "-q", "--hard", tested)
        head = self.swap(message=f"x\n\n{ds.TRAILER_RUN}: 1\n{ds.TRAILER_TESTED}: {tested}\n\nmore text\n")
        self.assertIn("is no dev-kit swap commit", self.decide(head)[1])
        self.assertIsNone(ds.trailer_values(ds.Git(self.repo.root), head))
        self.assertEqual(self.api.asked, [])

    def test_its_only_parent_is_the_tested_commit(self):
        # It names another commit than its parent.
        skip, why = self.decide(self.swap(tested=self.main))
        self.assertFalse(skip)
        self.assertIn(f"are not its tested commit {self.main[:10]} alone", why)
        # A commit came between the tested one and the swap.
        self.repo.git("reset", "-q", "--hard", self.tested)
        self.repo.commit({"src/server/server.cpp": "int main() { return 1; }\n"}, "later")
        self.assertFalse(self.decide(self.swap(tested=self.tested))[0])
        # A merge commit with the trailers (its parents: the tested commit and main).
        self.repo.git("checkout", "-q", "-b", "side", self.main)
        side = self.repo.commit({"docs/a.md": "a\n"}, "side")
        self.repo.git("checkout", "-q", "--detach", self.tested)
        self.repo.git("merge", "-q", "--no-ff", "--no-commit", side)
        self.repo.write({LIB: b"\x00new"})
        self.repo.git("add", "-A")
        self.repo.git("commit", "-q", "-F", "-", stdin=swap_message(RUN, self.tested, [LIB]))
        head = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(len(self.repo.git("rev-list", "--parents", "-n", "1", head).split()), 3)
        skip, why = self.decide(head)
        self.assertFalse(skip)
        self.assertIn("parents", why)
        self.assertEqual(self.api.asked, [])

    def test_only_files_under_src_lib_and_src_xclbins(self):
        for name, files in (("code", {LIB: b"\x00new", "src/server/server.cpp": "int main() { return 2; }\n"}),
                            ("documentation", {XCLBIN: b"\x00new", "README.md": "y\n"}),
                            ("a name that starts like a root", {"src/library/x.dll": b"\x00"}),
                            ("another", {"src/lib.cpp": "x\n"}),
                            ("and another", {"src/xclbins_old/F/mm.xclbin": b"\x00"}),
                            ("a CI file", {LIB: b"\x00new", ".github/workflows/cpu-tests.yml": "name: x\n"})):
            with self.subTest(name):
                self.repo.git("reset", "-q", "--hard", self.tested)
                skip, why = self.decide(self.swap(files))
                self.assertFalse(skip, why)
                self.assertIn("outside src/lib/ and src/xclbins/", why)
        self.assertEqual(self.api.asked, [])

    def test_no_third_party_file(self):
        # No swap commit holds one (devkit_swap.py's third_party()), and
        # oga-hipep-windows runs with the runtime libraries directly under
        # src/lib/: a change of one is no swap, whatever the trailers say.
        for name, files in (("a runtime library", {"src/lib/libcurl.dll": b"\x00new"}),
                            ("beside a swapped engine", {LIB: b"\x00new", "src/lib/zlib1.dll": b"\x00new"}),
                            ("a new one", {"src/lib/libnew.so": b"\x00"}),
                            ("the assembler", {"src/lib/xrt/libaiebu.a": b"\x00new"}),
                            ("the assembler on Windows",
                             {XCLBIN: b"\x00new", "src/lib/xrt/aiebu_static.lib": b"\x00"})):
            with self.subTest(name):
                self.repo.git("reset", "-q", "--hard", self.tested)
                skip, why = self.decide(self.swap(files))
                self.assertFalse(skip, why)
                self.assertIn("1 file(s) no swap commit holds (outside src/lib/ and src/xclbins/, or third-party): "
                              f"{next(p for p in files if p not in (LIB, XCLBIN))}", why)
        self.assertEqual(self.api.asked, [])

    def test_a_file_moved_into_src_lib_is_also_a_deletion(self):
        # With rename detection, git would list src/lib/xrt/server.cpp alone.
        self.repo.git("mv", "src/server/server.cpp", "src/lib/xrt/server.cpp")
        skip, why = self.decide(self.swap({}))
        self.assertFalse(skip)
        self.assertIn("1 file(s) no swap commit holds", why)
        self.assertIn("src/server/server.cpp", why)

    def test_a_commit_that_changes_nothing(self):
        skip, why = self.decide(self.swap({}))
        self.assertFalse(skip)
        self.assertIn("changes no file", why)

    def test_the_tested_commits_run(self):
        head = self.swap()
        t = self.tested
        for name, runs, want in (
                ("none", [], False),
                ("another commit's", [run(self.main)], False),
                ("still going", [run(t, status="in_progress", conclusion=None)], False),
                ("not a pull request's", [run(t, event="workflow_dispatch")], False),
                ("failed", [run(t, "failure")], False),
                ("cancelled", [run(t, "cancelled")], False),
                ("failed after one that passed",
                 [run(t, run_id=1), run(t, "failure", run_id=2, created="2026-12-27T11:00:00Z")], False),
                ("passed after one that failed",
                 [run(t, "failure", run_id=1), run(t, run_id=2, created="2026-12-27T11:00:00Z")], True),
                # The newest run decides, whatever its status: one still going
                # (after a reopen, say, or the one this push cancels, its
                # cancel not done yet) has not passed, whatever an older did.
                ("passed, a newer one still going",
                 [run(t, run_id=1), run(t, status="queued", conclusion=None, run_id=2,
                                        created="2026-12-27T11:00:00Z")], False),
                ("passed, a newer one cancelled",
                 [run(t, run_id=1), run(t, "cancelled", run_id=2, created="2026-12-27T11:00:00Z")], False),
                # A re-run keeps its id and creation time and goes back to queued.
                ("failed, being re-run", [run(t, status="in_progress", conclusion=None)], False),
                ("the same second: the higher id", [run(t, run_id=7), run(t, "failure", run_id=8)], False)):
            with self.subTest(name):
                self.api = FakeApi(runs)
                skip, why = self.decide(head)
                self.assertEqual(skip, want, why)
                self.assertEqual(self.api.asked, [(WORKFLOW, t)])
        self.api = FakeApi([run(t, "failure", run_id=52132882698)])
        self.assertEqual(self.decide(head)[1],
                         f"{WORKFLOW} run 52132882698 on the tested commit {t[:10]} concluded failure")
        self.api = FakeApi([run(t, run_id=1), run(t, status="in_progress", conclusion=None, run_id=52132882698,
                                                  created="2026-12-27T11:00:00Z")])
        self.assertEqual(self.decide(head)[1],
                         f"{WORKFLOW} run 52132882698 on the tested commit {t[:10]} is in_progress, not completed")
        self.api = FakeApi([])
        self.assertEqual(self.decide(head)[1], f"no pull_request run of {WORKFLOW} on the tested commit {t[:10]}: "
                                               "nothing here tested its code")

    def test_git_or_the_api_failing_raises(self):
        with self.assertRaises(swap_gate.GateError):
            self.decide("f" * 40)
        self.api = FakeApi(error=swap_gate.GateError("GitHub API: HTTP 403"))
        with self.assertRaises(swap_gate.GateError):
            self.decide(self.swap())

    def test_a_head_that_is_no_commit_id(self):
        for head in ("HEAD", self.tested[:12], self.tested.upper(), f"--output={self.tested}"):
            with self.subTest(head=head):
                skip, why = self.decide(head)
                self.assertFalse(skip)
                self.assertIn("is not a 40-hex commit", why)


class AsTheJobChecksItOut(Base):
    """The job's checkout of the head: depth 2, blob:none, no file in the work
    tree. Its remote then points nowhere, so reading a file's bytes would
    fail: the gate reads commits and trees alone."""

    def test_a_shallow_blobless_checkout_is_enough(self):
        head = self.swap()
        self.repo.git("config", "uploadpack.allowFilter", "true")
        self.repo.git("config", "uploadpack.allowAnySHA1InWant", "true")
        clone = Repo(self.repo.root.parent / "head")
        clone.git("remote", "add", "origin", self.repo.root.as_uri())
        clone.git("config", "core.sparseCheckout", "true")
        sparse = clone.root / clone.git("rev-parse", "--git-path", "info/sparse-checkout")
        sparse.parent.mkdir(parents=True, exist_ok=True)
        sparse.write_text("\n!/*\n", encoding="utf-8")
        clone.git("fetch", "-q", "--no-tags", "--filter=blob:none", "--depth=2", "origin", head)
        clone.git("checkout", "-q", "--force", head)
        clone.git("remote", "set-url", "origin", (self.repo.root.parent / "gone").as_uri())
        self.assertEqual([p.name for p in clone.root.iterdir()], [".git"])
        blob = clone.git("rev-parse", f"{head}:{LIB}")
        self.assertNotEqual(subprocess.run(["git", "-C", str(clone.root), "cat-file", "-e", blob],
                                           capture_output=True).returncode, 0, "the clone holds a blob")
        skip, why = swap_gate.decide(clone.root, head, self.api, WORKFLOW)
        self.assertTrue(skip, why)
        self.assertFalse(swap_gate.decide(clone.root, self.tested, self.api, WORKFLOW)[0])


class Main(Base):
    """main(): the output holds skip=true|false and nothing else, the
    decision goes to the log and the step summary, and it exits 0 whatever
    happens, an error being skip=false."""

    def gate(self, head, *extra, api=None):
        """main() as the job runs it: (exit code, output, step summary, log,
        the Api objects it made)."""
        out, summary = self.repo.root.parent / "output", self.repo.root.parent / "summary"
        out.write_text("", encoding="utf-8")
        summary.write_text("", encoding="utf-8")
        environ = {"GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(summary), "GH_TOKEN": "t"}
        made = []

        def make_api(repository, token):
            made.append((repository, token))
            return api or self.api

        log = io.StringIO()
        with mock.patch.dict(os.environ, environ), mock.patch.object(swap_gate, "Api", make_api), \
                redirect_stdout(log):
            code = swap_gate.main(["--head", head, "--repository", REPO, "--repo-root", str(self.repo.root),
                                   "--github-output", *extra])
        return code, out.read_text(encoding="utf-8"), summary.read_text(encoding="utf-8"), log.getvalue(), made

    def test_skip(self):
        code, out, summary, log, made = self.gate(self.swap())
        self.assertEqual((code, out), (0, "skip=true\n"))
        self.assertEqual(made, [(REPO, "t")])
        self.assertTrue(log.startswith("swap gate: skip=true: "), log)
        self.assertTrue(summary.startswith("**Swap gate: skip=true, every job skips.**"), summary)

    def test_no_skip(self):
        code, out, summary, log, _ = self.gate(self.tested)
        self.assertEqual((code, out), (0, "skip=false\n"))
        self.assertIn("is no dev-kit swap commit", log)
        self.assertIn("every job runs", summary)

    def test_an_error_runs_every_job(self):
        for name, head, api, extra in (
                ("an API error", None, FakeApi(error=swap_gate.GateError("GitHub API: HTTP 502")), ()),
                ("an unexpected one", None, FakeApi(error=KeyError("conclusion")), ()),
                ("a commit the checkout lacks", "e" * 40, None, ()),
                ("a malformed repository", None, None, ("--repository", "not a repository"))):
            with self.subTest(name):
                self.repo.git("reset", "-q", "--hard", self.tested)
                code, out, summary, log, _ = self.gate(head or self.swap(), *extra, api=api)
                self.assertEqual((code, out), (0, "skip=false\n"), log)
                self.assertIn("the gate failed", log)
                self.assertIn("every job runs", summary)

    def test_a_path_writes_no_output_line(self):
        # A file name is anyone's text: it may hold a newline and an output line.
        head = self.swap({LIB: b"\x00new", "src/a\nskip=true": "x\n", "src/b\n::error::x": "x\n"})
        code, out, summary, log, _ = self.gate(head)
        self.assertEqual((code, out), (0, "skip=false\n"))
        self.assertEqual(len(log.splitlines()), 1, log)
        self.assertEqual(len(summary.splitlines()), 1, summary)
        self.assertIn("src/a?skip=true", log)

    def test_no_output_file(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), redirect_stdout(out), \
                mock.patch.object(swap_gate, "Api", lambda repository, token: self.api), \
                mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertEqual(swap_gate.main(["--head", self.tested, "--repository", REPO,
                                             "--repo-root", str(self.repo.root), "--github-output"]), 2)
            self.assertEqual(swap_gate.main(["--head", self.tested, "--repository", REPO,
                                             "--repo-root", str(self.repo.root)]), 0)

    def test_the_file_runs_alone(self):
        # The job checks out swap_gate.py alone and runs it with python3 -I.
        alone = self.repo.root.parent / "alone"
        alone.mkdir()
        shutil.copy(HERE / "swap_gate.py", alone / "swap_gate.py")
        out = alone / "output"
        out.write_text("", encoding="utf-8")
        res = subprocess.run([sys.executable, "-I", str(alone / "swap_gate.py"), "--head", self.tested,
                              "--repository", REPO, "--repo-root", str(self.repo.root), "--github-output"],
                             cwd=alone, capture_output=True, text=True,
                             env={"PATH": os.environ.get("PATH", ""), "GITHUB_OUTPUT": str(out)})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(out.read_text(encoding="utf-8"), "skip=false\n")
        self.assertIn("is no dev-kit swap commit", res.stdout)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(code):
    return urllib.error.HTTPError("https://api.github.com/x", code, "x", {}, io.BytesIO(b"{}"))


class ApiCall(unittest.TestCase):
    """The REST call itself, with urllib's opener stubbed."""

    def call(self, answers, token="t"):
        """Api.runs on an opener that answers each request with the next of
        answers (bytes, or an exception to raise): (result or the error, the
        requests made, the handlers the opener was built with)."""
        requests, handlers = [], []

        class Opener:
            def open(self, req, timeout=None):
                requests.append((req.get_method(), req.full_url, req.get_header("Authorization"), timeout))
                answer = answers.pop(0)
                if isinstance(answer, BaseException):
                    raise answer
                return FakeResponse(answer)

        def build_opener(*given):
            handlers.extend(given)
            return Opener()

        with mock.patch.object(swap_gate.urllib.request, "build_opener", build_opener), \
                mock.patch.object(swap_gate.time, "sleep", lambda s: None):
            try:
                result = swap_gate.Api(REPO, token, base="https://api.example").runs(WORKFLOW, "a" * 40)
            except swap_gate.GateError as exc:
                result = exc
        return result, requests, handlers

    def test_the_request(self):
        body = json.dumps({"total_count": 1, "workflow_runs": [run("a" * 40)]}).encode()
        result, requests, handlers = self.call([body])
        self.assertEqual(result, [run("a" * 40)])
        method, url, auth, timeout = requests[0]
        self.assertEqual((method, auth, timeout), ("GET", "Bearer t", swap_gate.API_TIMEOUT))
        self.assertTrue(url.startswith(f"https://api.example/repos/{REPO}/actions/workflows/{WORKFLOW}/runs?"), url)
        for part in (f"head_sha={'a' * 40}", "event=pull_request"):
            self.assertIn(part, url)
        # Runs of any status: the newest decides even while it is going.
        self.assertNotIn("status=", url)
        # No redirect is followed: it would carry the token elsewhere.
        self.assertTrue(any(h is swap_gate._NoRedirect or isinstance(h, swap_gate._NoRedirect) for h in handlers))
        self.assertIsNone(swap_gate._NoRedirect().redirect_request(None, None, 301, "Moved", {}, "https://x.example"))
        # No token, no header (a public repository answers all the same).
        self.assertIsNone(self.call([body], token="")[1][0][2])

    def test_server_and_network_errors_are_retried(self):
        body = json.dumps({"workflow_runs": []}).encode()
        for first in (http_error(502), urllib.error.URLError("reset"), TimeoutError("timed out"),
                      http.client.IncompleteRead(b"x")):
            with self.subTest(first=type(first).__name__):
                result, requests, _ = self.call([first, body])
                self.assertEqual((result, len(requests)), ([], 2))
        result, requests, _ = self.call([http_error(503)] * (len(swap_gate.RETRY_PAUSES) + 1))
        self.assertIsInstance(result, swap_gate.GateError)
        self.assertEqual(len(requests), len(swap_gate.RETRY_PAUSES) + 1)

    def test_an_answer_is_not_retried(self):
        for answer, error in ((http_error(404), "HTTP 404"), (http_error(301), "HTTP 301"),
                              (b"<html>", "not JSON"), (b'{"message": "x"}', "no workflow_runs")):
            with self.subTest(error=error):
                result, requests, _ = self.call([answer])
                self.assertIsInstance(result, swap_gate.GateError)
                self.assertIn(error, str(result))
                self.assertEqual(len(requests), 1)


class SameAsDevkitSwap(unittest.TestCase):
    """What the gate copies from devkit_swap.py rather than importing it."""

    def test_the_trailers_and_the_roots(self):
        self.assertEqual((swap_gate.TRAILER_RUN, swap_gate.TRAILER_TESTED), (ds.TRAILER_RUN, ds.TRAILER_TESTED))
        self.assertEqual((swap_gate.RUN_ID.pattern, swap_gate.SHA1.pattern), (ds.RUN_ID.pattern, ds.SHA1.pattern))
        self.assertEqual(swap_gate.BINARY_ROOTS, ds.BINARY_ROOTS)

    def test_the_third_party_files(self):
        # A file a swap commit may hold: under the roots, and none that
        # devkit_swap.py's third_party() names.
        self.assertEqual(swap_gate.THIRD_PARTY, set(ds.THIRD_PARTY))
        for path in (LIB, XCLBIN, "src/lib/xrt/libflm_qwen3.so", "src/lib/hrx/flm_qwen3.lib",
                     "src/xclbins/Qwen3-NPU2/mm.switches", "src/xclbins/mm.xclbin", "src/lib/xrt/a/b.dll",
                     "src/lib/libcurl.dll", "src/lib/zlib1.dll", "src/lib/msvcp140.dll", "src/lib/libnew.so",
                     *ds.THIRD_PARTY, "src/server/server.cpp", "src/library/x.dll", "src/lib.cpp", "README.md"):
            with self.subTest(path=path):
                self.assertEqual(swap_gate.dev_kit_build(path),
                                 path.startswith(ds.BINARY_ROOTS) and ds.third_party(path) is None)

    def test_no_import_of_a_script_beside_it(self):
        text = (HERE / "swap_gate.py").read_text(encoding="utf-8")
        siblings = {p.stem for p in HERE.glob("*.py")}
        imported = set()
        for line in text.splitlines():
            words = line.split()
            if words[:1] == ["import"] or (words[:1] == ["from"] and "import" in words):
                imported.add(words[1].split(".")[0])
        self.assertEqual(imported & siblings, set())


if __name__ == "__main__":
    unittest.main()
