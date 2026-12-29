# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for ci_checks_scope.py and its step in build-and-test.yml:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import ast
import contextlib
import io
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
import ci_checks_scope as ccs  # noqa: E402

REPO = HERE.parents[2]
WORKFLOW = REPO / ".github/workflows/build-and-test.yml"
GIT = shutil.which("git")


class Repo:
    """A throwaway repository: commit() writes files (None deletes one) and
    returns the new commit."""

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
                path.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")


BASE_TREE = {
    "README.md": "# FastFlowLM\n", "docs/index.md": "# Docs\n", "notes/old.md": "old\n",
    "third_party/lib/README.md": "lib\n", "skills/s/SKILL.md": "skill\n", "skills/s/run.py": "x = 1\n",
    ".github/script/ci/tool.py": "x = 1\n", ".github/notes.md": "ci\n", "src/a.cpp": "int a;\n",
    "src/notes.md": "src\n", "flm-dev-kit/README.md": "kit\n", "debian/control": "Source: flm\n",
    "docker/notes.md": "image\n", "assets/logo.png": "png\n",
}


@unittest.skipUnless(GIT, "needs git")
class Scope(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Repo(Path(tmp.name))
        self.base = self.repo.commit(BASE_TREE, "base")

    def scope(self, head: str, base: str = "", switch: str = "") -> tuple[str, str]:
        scope, why, tests = ccs.decide(self.repo.path, base or self.base, head, switch)
        self.assertEqual(tests, ())
        return scope, why

    def test_documentation_only(self):
        head = self.repo.commit({
            "docs/index.md": "# Docs, again\n", "docs/models/new/page.md": "new\n", "assets/new.png": "png\n",
            "README.md": "# FastFlowLM, again\n", "notes/second.md": "two\n", "NOTES.md": "root\n",
            "third_party/lib/CHANGES.md": "lib\n", "skills/s/run.py": "x = 2\n", "skills/t/SKILL.md": "new\n",
            "assets/logo.png": None})
        scope, why = self.scope(head)
        self.assertEqual(scope, "docs", why)
        self.assertIn("every changed file (10) is documentation", why)

    def test_a_deletion_outside_the_docs_roots(self):
        """test_merge_queue.py's test_collecting_the_real_list needs
        README.md, read through git ls-files: deleting a .md file outside
        docs/, assets/ and skills/, or moving it there, runs everything."""
        for files in ({"README.md": None}, {"notes/old.md": None}, {"README.md": None, "docs/README.md": "x\n"}):
            with self.subTest(files=files):
                self.repo.git("checkout", "-q", "-f", "-B", "case", self.base)
                head = self.repo.commit(files)
                gone = next(path for path, text in files.items() if text is None)
                self.assertEqual(self.scope(head), ("full", f"{gone} (deleted) is not documentation no CI unit "
                                                            "test reads"))
        self.repo.git("checkout", "-q", "-f", "-B", "case", self.base)
        self.repo.git("mv", "README.md", "docs/README.md")
        self.repo.git("commit", "-q", "-m", "move")
        self.assertEqual(self.scope(self.repo.git("rev-parse", "HEAD")),
                         ("full", "README.md (deleted) is not documentation no CI unit test reads"))

    @unittest.skipIf(os.name == "nt", "needs symbolic links")
    def test_links_and_submodules(self):
        """Outside the docs roots only a plain file counts (a test that
        reads it may follow a link); inside them anything but a submodule."""
        def case(*how: tuple, files: dict = None) -> tuple:
            self.repo.git("checkout", "-q", "-f", "-B", "case", self.base)
            for path, target in how:
                (self.repo.path / path).unlink(missing_ok=True)
                os.symlink(target, self.repo.path / path)
            return self.scope(self.repo.commit(files or {}))
        self.assertEqual(case(("NOTES.md", "src/notes.md")),
                         ("full", "NOTES.md (no plain file) is not documentation no CI unit test reads"))
        self.assertEqual(case(("README.md", "docs/index.md")),
                         ("full", "README.md (its type changed) is not documentation no CI unit test reads"))
        self.assertEqual(case(("docs/latest.md", "index.md"))[0], "docs")
        self.repo.git("checkout", "-q", "-f", "-B", "case", self.base)
        self.repo.git("update-index", "--add", "--cacheinfo", f"160000,{self.base},docs/theme")
        self.repo.git("commit", "-q", "-m", "submodule")
        self.assertEqual(self.scope(self.repo.git("rev-parse", "HEAD")),
                         ("full", "docs/theme (a submodule) is not documentation no CI unit test reads"))
        # An edit that makes a plain .md file executable is still one.
        self.repo.git("checkout", "-q", "-f", "-B", "case", self.base)
        self.repo.git("update-index", "--chmod=+x", "README.md")
        self.repo.git("commit", "-q", "-m", "mode")
        self.assertEqual(self.scope(self.repo.git("rev-parse", "HEAD"))[0], "docs")

    def test_a_code_change_beside_it(self):
        head = self.repo.commit({"docs/index.md": "# Docs, again\n", "src/a.cpp": "int a = 1;\n"})
        self.assertEqual(self.scope(head), ("full", "src/a.cpp is not documentation no CI unit test reads"))
        before = head
        head = self.repo.commit({"docs/index.md": "# Docs\n", "notes/x.txt": "x\n", "src/b.cpp": "int b;\n"})
        self.assertEqual(self.scope(head, base=before),
                         ("full", "notes/x.txt (and 1 more) is not documentation no CI unit test reads"))

    def test_md_where_the_unit_tests_read(self):
        for path in (".github/notes.md", ".github/script/npu_test/README.md", "src/notes.md", "src/new.md",
                     "flm-dev-kit/README.md", "flm-dev-kit/FLM_Xclbin/kernel_assignment.md", "debian/NOTES.md",
                     "docker/notes.md", "src/xclbins/Some-NPU2/README.md", "src/lib/README.md"):
            with self.subTest(path=path):
                head = self.repo.commit({path: f"{path} changed\n"})
                self.assertEqual(self.scope(head, base=self.repo.git("rev-parse", "HEAD~1"))[0], "full")

    def test_md_in_a_directory_the_base_lacks(self):
        # test_devkit_bench.py takes every directory under
        # flm-dev-kit/FLM_DLL/include/models for an engine's headers: a new
        # one, even of documentation only, fails it.
        for path in ("notes/new/README.md", "third_party/new/README.md", "new/README.md"):
            with self.subTest(path=path):
                head = self.repo.commit({path: "new\n"})
                scope, why = self.scope(head, base=self.repo.git("rev-parse", "HEAD~1"))
                self.assertEqual((scope, why), ("full", f"{path} is not documentation no CI unit test reads"))
        # Beside an existing one, and anywhere under docs/, it is.
        head = self.repo.commit({"notes/also.md": "x\n", "docs/brand/new/dir/page.md": "x\n"})
        self.assertEqual(self.scope(head, base=self.repo.git("rev-parse", "HEAD~1"))[0], "docs")

    def test_a_move_out_of_github_into_docs(self):
        self.repo.git("mv", ".github/script/ci/tool.py", "docs/tool.py")
        self.repo.git("commit", "-q", "-m", "move")
        head = self.repo.git("rev-parse", "HEAD")
        # With rename detection the diff would show docs/tool.py alone.
        self.assertEqual(self.repo.git("diff", "--name-only", "-M", f"{self.base}...{head}"), "docs/tool.py")
        self.assertEqual(self.scope(head),
                         ("full", ".github/script/ci/tool.py (deleted) is not documentation no CI unit test reads"))

    def test_names_a_test_could_misread(self):
        posix = ("notes/tab\tname.md", "notes/new\nline.md") if os.name != "nt" else ()
        for path in ("docs/my notes.md", "docs/CMakeLists.txt", "docs/x.cmake", "notes/café.md", *posix):
            with self.subTest(path=path):
                head = self.repo.commit({path: "x\n"})
                scope, why = self.scope(head, base=self.repo.git("rev-parse", "HEAD~1"))
                self.assertEqual(scope, "full")
                self.assertNotIn("\n", why)

    def test_no_base(self):
        head = self.repo.commit({"docs/index.md": "# Docs, again\n"})
        for base in ("", "0" * 40, " "):
            with self.subTest(base=base):
                scope, why, _ = ccs.decide(self.repo.path, base, head)
                self.assertEqual(scope, "full")
                self.assertIn("no base", why)

    def test_git_cannot_tell(self):
        head = self.repo.commit({"docs/index.md": "# Docs, again\n"})
        scope, why = self.scope(head, base="1" * 40)
        self.assertEqual(scope, "full")
        self.assertIn("cannot tell what changed (git diff", why)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ccs.decide(Path(tmp), self.base, head)[0], "full")
            self.assertEqual(ccs.decide(Path(tmp), self.base, head, swap_verified="true")[0], "full")

    def test_nothing_changed(self):
        self.assertEqual(self.scope(self.base)[0], "full")
        head = self.repo.commit({})
        self.assertEqual(self.scope(head), ("full", f"git finds no change between {self.base[:10]} and "
                                                    f"{head[:10]}"))

    def test_only_the_heads_side_counts(self):
        # main moved on after the branch: its code is not the change's.
        branch = self.base
        main = self.repo.commit({"src/a.cpp": "int a = 2;\n"})
        self.repo.git("checkout", "-q", "-b", "docs", branch)
        head = self.repo.commit({"docs/index.md": "# Docs, again\n"})
        self.assertEqual(self.scope(head, base=main)[0], "docs")

    def test_the_switch(self):
        head = self.repo.commit({"docs/index.md": "# Docs, again\n"})
        self.assertEqual(self.scope(head, switch="on")[0], "docs")
        self.assertEqual(self.scope(head, switch="")[0], "docs")
        self.assertEqual(self.scope(head, switch="off"), ("full", "CI_CHECKS_SCOPE is off: every CI unit test runs"))
        self.assertEqual(self.scope(head, switch="maybe")[0], "full")

    def test_the_command(self):
        head = self.repo.commit({"docs/index.md": "# Docs, again\n"})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            for args, want in (([], "docs"), (["--switch", "off"], "full")):
                with self.subTest(args=args), mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}), \
                        contextlib.redirect_stdout(io.StringIO()) as printed:
                    out.write_text("", encoding="utf-8")
                    rc = ccs.main(["scope", "--base", self.base, "--head", head, "--repo", str(self.repo.path), *args])
                    self.assertEqual(rc, 0)
                    lines = out.read_text(encoding="utf-8").splitlines()
                    self.assertEqual(lines[0], f"scope={want}")
                    self.assertTrue(lines[1].startswith("reason="))
                    self.assertEqual(lines[2:], ["tests="])
                    self.assertIn(f"scope={want}: ", printed.getvalue())
                    self.assertEqual("::notice title=CI checks scope::docs: " in printed.getvalue(), want == "docs")

    def test_a_crash_runs_everything(self):
        with mock.patch.object(ccs, "decide", side_effect=RuntimeError("boom")), \
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": ""}), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ccs.main(["scope", "--base", self.base, "--head", self.base]), 0)
        self.assertIn("scope=full: the scope check failed (RuntimeError: boom)", out.getvalue())


SWAP = "Devkit-Swap-Run: 123\nDevkit-Swap-Tested: {tested}"
BINARIES = {"src/xclbins/M-NPU2/attn.xclbin": "new kernel", "src/lib/xrt/libm_npu.so": "new library",
            "src/xclbins/N-NPU2/attn.xclbin": "a new model's kernel"}


def swap_test_stubs() -> dict:
    """Test modules with the classes SWAP_TESTS names, as the checkout of a
    swap commit has them."""
    modules: dict = {}
    for name in ccs.SWAP_TESTS:
        module, _, cls = name.partition(".")
        modules.setdefault(module, ["import unittest\n"])
        if cls:
            modules[module].append(f"\n\nclass {cls}(unittest.TestCase):\n    pass\n")
    return {f"{ccs.CI_DIR}/{m}.py": "".join(parts) for m, parts in modules.items()}


@unittest.skipUnless(GIT, "needs git")
class Swap(unittest.TestCase):
    """A pull request's head the changes job verified as a swap commit: its
    tested commit (dev-kit source), then exactly the binaries."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Repo(Path(tmp.name))
        self.base = self.repo.commit({**BASE_TREE, **swap_test_stubs(), "src/xclbins/M-NPU2/attn.xclbin": "old kernel",
                                      "src/lib/xrt/libm_npu.so": "old library"}, "base")
        self.repo.git("checkout", "-q", "-b", "feature")
        self.tested = self.repo.commit({"flm-dev-kit/FLM_DLL/detail/m/m.cpp": "int m;\n"}, "source")
        self.swap = self.swap_commit()

    def swap_commit(self, files: dict = None, trailers: str = None) -> str:
        trailers = SWAP.format(tested=self.tested) if trailers is None else trailers
        return self.repo.commit(BINARIES if files is None else files, f"dev kit: swap\n\n{trailers}\n")

    def on_main(self, files: dict, message: str = "main") -> str:
        self.repo.git("checkout", "-q", "main")
        head = self.repo.commit(files, message)
        self.repo.git("checkout", "-q", "feature")
        return head

    def scope(self, head: str = "", base: str = "", verified: str = "true", carried: str = "",
              switch: str = "") -> tuple:
        return ccs.decide(self.repo.path, base or self.base, head or self.swap, switch, verified, carried)

    def test_a_swap_commit_on_its_base(self):
        scope, why, tests = self.scope()
        self.assertEqual((scope, tests), ("swap", ccs.SWAP_TESTS))
        self.assertEqual(why, f"a verified swap commit of {self.tested[:10]}, which has the base: only the tests that "
                              "read src/lib and src/xclbins run")

    def test_main_moved_with_documentation_alone(self):
        self.on_main({"docs/index.md": "# Docs, again\n", "notes/more.md": "more\n"}, "docs")
        base = self.on_main({"README.md": "# FastFlowLM, again\n"}, "more docs")
        scope, why, tests = self.scope(base=base)
        self.assertEqual((scope, tests), ("swap", ccs.SWAP_TESTS))
        self.assertIn("main changed documentation alone since (3 file(s))", why)

    def test_main_moved_with_anything_else(self):
        for files in ({"src/a.cpp": "int a = 2;\n"}, {".github/script/ci/tool.py": "x = 2\n"},
                      {"notes/new/README.md": "a new directory\n"}, {"src/notes.md": "src\n, again"},
                      {"README.md": None}):
            with self.subTest(files=files):
                self.repo.git("branch", "-f", "main", self.base)
                self.on_main({"docs/index.md": f"{files}\n"}, "docs")
                base = self.on_main(files)
                scope, why, tests = self.scope(base=base)
                self.assertEqual((scope, tests), ("full", ()))
                path, text = next(iter(files.items()))
                self.assertIn(f"main changed {path}{' (deleted)' if text is None else ''} since its tested commit "
                              f"{self.tested[:10]} branched (not documentation)", why)
        # A deletion under docs/ is documentation still.
        self.repo.git("branch", "-f", "main", self.base)
        base = self.on_main({"docs/index.md": None, "assets/logo.png": None}, "docs")
        self.assertEqual(self.scope(base=base)[0], "swap")

    def test_main_changed_code_and_back(self):
        """Every commit main made counts, not its net diff alone: the tested
        run may have had the change."""
        self.on_main({"src/a.cpp": "int a = 2;\n"})
        base = self.on_main({"src/a.cpp": BASE_TREE["src/a.cpp"]}, "revert")
        self.assertEqual(self.repo.git("diff", "--name-only", self.base, base), "")
        self.assertEqual(self.scope(base=base)[0], "full")

    def test_a_tested_commit_with_main_merged_in(self):
        base = self.on_main({"src/a.cpp": "int a = 2;\n"})
        self.repo.git("checkout", "-q", "-b", "merged", self.tested)
        self.repo.git("merge", "-q", "--no-edit", base)
        self.tested = self.repo.git("rev-parse", "HEAD")
        swap = self.swap_commit()
        self.assertEqual(self.scope(head=swap, base=base)[0], "swap")

    def test_not_a_verified_swap(self):
        for verified in ("false", "", "True", "yes"):
            with self.subTest(verified=verified):
                self.assertEqual(self.scope(verified=verified), (
                    "full", "flm-dev-kit/FLM_DLL/detail/m/m.cpp (and 3 more) is not documentation no CI unit test "
                            "reads", ()))

    def test_a_head_carrying_a_swaps_verdict(self):
        scope, why, tests = self.scope(carried=self.swap)
        self.assertEqual((scope, tests), ("full", ()))
        self.assertIn(f"carries the verdict of swap commit {self.swap[:10]}", why)

    def test_what_the_head_must_be(self):
        twice = SWAP.format(tested=self.tested) + f"\nDevkit-Swap-Tested: {self.base}"
        cases = (("no trailers", self.tested, {"message": "dev kit: swap"},
                  "the head has no single Devkit-Swap-Run and Devkit-Swap-Tested: <sha> trailer"),
                 ("two tested", self.tested, {"trailers": twice}, "the head has no single"),
                 ("short sha", self.tested, {"trailers": SWAP.format(tested=self.tested[:10])},
                  "the head has no single"),
                 ("not its parent", self.swap, {}, "the head's only parent is not the tested commit"),
                 ("more than binaries", self.tested, {"files": {**BINARIES, "docs/index.md": "docs too\n"}},
                  "the head changes docs/index.md, not a prebuilt binary"))
        for name, start, how, want in cases:
            with self.subTest(name):
                self.repo.git("checkout", "-q", "-B", "case", start)
                if "message" in how:
                    head = self.repo.commit(BINARIES, how["message"])
                else:
                    head = self.swap_commit({**BINARIES, "src/lib/xrt/libm_npu.so": name}
                                            if "files" not in how else how["files"], how.get("trailers"))
                scope, why, tests = self.scope(head=head)
                self.assertEqual((scope, tests), ("full", ()))
                self.assertIn(want, why)

    def test_a_pull_request_that_changes_the_scope(self):
        """Main's copy decides with its own SWAP_TESTS: one the pull request
        changes may name more, so it runs everything."""
        self.repo.git("checkout", "-q", "-B", "feature", self.base)
        self.tested = self.repo.commit({"flm-dev-kit/FLM_DLL/detail/m/m.cpp": "int m;\n",
                                        ccs.SELF: "SWAP_TESTS = ()\n"}, "source and scope")
        scope, why, tests = self.scope(head=self.swap_commit())
        self.assertEqual((scope, tests), ("full", ()))
        self.assertEqual(why, "a verified swap commit, but its pull request changes .github/script/ci/"
                              "ci_checks_scope.py, whose SWAP_TESTS may name more than main's: every CI unit test runs")

    def test_a_swap_test_the_checkout_lacks(self):
        """Main's SWAP_TESTS on the pull request's tree: a test renamed or
        gone there, or a module that does not parse, runs everything (it
        would fail run_unit_tests.py, as a name no test has)."""
        name = ccs.SWAP_TESTS[0]
        module, _, cls = name.partition(".")
        path = self.repo.path / ccs.CI_DIR / f"{module}.py"
        text = path.read_text(encoding="utf-8")
        whole = next(n for n in ccs.SWAP_TESTS if "." not in n)
        for case, edit in (("renamed", lambda: path.write_text(text.replace(f"class {cls}(", f"class {cls}Old("),
                                                                     encoding="utf-8")),
                           ("unparsable", lambda: path.write_text(text + "\ndef (\n", encoding="utf-8")),
                           ("module gone", lambda: (self.repo.path / ccs.CI_DIR / f"{whole}.py").unlink())):
            with self.subTest(case):
                self.repo.git("checkout", "-q", "-f", self.swap)
                self.assertEqual(self.scope()[0], "swap")
                edit()
                scope, why, tests = self.scope()
                self.assertEqual((scope, tests), ("full", ()))
                self.assertRegex(why, r"^a verified swap commit, but the checkout has no test_\w+(\.\w+)?"
                                      r"(, test_\w+(\.\w+)?)*, which SWAP_TESTS names: every CI unit test runs$")
                self.assertIn(whole if case == "module gone" else name, why)
        self.repo.git("checkout", "-q", "-f", self.swap)

    def test_the_switch_and_the_base(self):
        self.assertEqual(self.scope(switch="off")[0], "full")
        self.assertEqual(self.scope(base="0" * 40)[0], "full")
        self.assertEqual(self.scope(base="1" * 40)[0], "full")

    def test_the_command_writes_the_tests(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as printed:
            out = Path(tmp) / "out"
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out)}):
                ccs.main(["scope", "--base", self.base, "--head", self.swap, "--repo", str(self.repo.path),
                          "--swap-verified", "true", "--swap-carried", ""])
            lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual((lines[0], lines[2]), ("scope=swap", "tests=" + " ".join(ccs.SWAP_TESTS)))
        self.assertIn("::notice title=CI checks scope::swap: ", printed.getvalue())


class Rules(unittest.TestCase):

    def test_the_swap_tests_exist(self):
        """A class renamed or moved would leave the swap's tests silently
        (main's copy then runs everything on a swap commit, and
        run_unit_tests.py fails on a name that matches no test)."""
        self.assertEqual(HERE, REPO / ccs.CI_DIR)
        for name in ccs.SWAP_TESTS:
            module, _, cls = name.partition(".")
            with self.subTest(name=name):
                self.assertTrue((HERE / f"{module}.py").is_file())
                self.assertFalse(ccs.lacks(REPO, name))
                if cls:
                    tree = ast.parse((HERE / f"{module}.py").read_text(encoding="utf-8"))
                    self.assertIn(cls, {n.name for n in tree.body if isinstance(n, ast.ClassDef)})
        self.assertTrue(ccs.lacks(REPO, "test_changes.NoSuchClass"))
        self.assertTrue(ccs.lacks(REPO, "test_no_such_module"))

    def test_the_trailers_and_binaries_are_the_swaps(self):
        import devkit_swap  # noqa: E402 (the dev-kit swap's own: here alone)
        self.assertEqual((ccs.TRAILER_RUN, ccs.TRAILER_TESTED), (devkit_swap.TRAILER_RUN, devkit_swap.TRAILER_TESTED))
        self.assertEqual(ccs.BINARIES, devkit_swap.BINARY_ROOTS)

    def test_is_doc(self):
        trees = {"", "notes", "third_party/lib"}
        for path, want in (("docs/a/b.png", True), ("assets/x.svg", True), ("skills/s/run.py", True),
                           ("README.md", True), ("notes/x.MD", True), ("third_party/lib/README.md", True),
                           ("notes/x.txt", False), ("third_party/README.md", False), ("src/README.md", False),
                           (".github/README.md", False), ("debian/README.md", False), ("docker/a.md", False),
                           ("flm-dev-kit/README.md", False), ("docs/CMakeLists.txt", False),
                           ("docs/a b.md", False), ("Dockerfile", False)):
            with self.subTest(path=path):
                self.assertEqual(ccs.is_doc(path, trees), want)
        # By how it changes: outside the docs roots, an added or edited
        # plain file alone; inside them, anything but a submodule.
        for path, status, mode, want in (("README.md", "A", "100644", True), ("README.md", "M", "100755", True),
                                         ("README.md", "D", "000000", False), ("README.md", "T", "120000", False),
                                         ("README.md", "A", "120000", False), ("README.md", "A", "160000", False),
                                         ("docs/a.md", "D", "000000", True), ("docs/a.md", "T", "120000", True),
                                         ("docs/theme", "A", "160000", False), ("assets/x.png", "D", "000000", True)):
            with self.subTest(path=path, status=status, mode=mode):
                self.assertEqual(ccs.is_doc(path, trees, status, mode), want)

    def test_raw_changes(self):
        out = (":100644 100644 1111111 2222222 M\0README.md\0:000000 120000 0000000 3333333 A\0docs/l.md\0"
               "\0:100644 000000 4444444 0000000 D\0a b.md\0")
        self.assertEqual(ccs.raw_changes(out), {ccs.Change("README.md", "M", "100644"),
                                                ccs.Change("docs/l.md", "A", "120000"),
                                                ccs.Change("a b.md", "D", "000000")})
        self.assertEqual(ccs.raw_changes(""), set())

    def test_the_md_files_tests_read_are_not_docs(self):
        for path in ccs.TEST_READ_MD:
            with self.subTest(path=path):
                self.assertTrue((REPO / path).is_file(), "the audit's file is gone: drop it, or re-run the audit")
                self.assertFalse(ccs.is_doc(path, {"", path.rsplit("/", 1)[0]}))

    def test_the_trees_of_the_repository(self):
        """The directories a .md file may sit in are those of the base: here,
        the checkout's own HEAD."""
        if not GIT:
            self.skipTest("needs git")
        found = ccs.trees_at(REPO, "HEAD", ["docs", "src/common", "no/such/dir", "README.md"])
        self.assertEqual(found, {"", "docs", "src/common"})


def ci_checks() -> str:
    text = WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")
    return re.search(r"^  ci-checks:\n(.*?)(?=^  [\w-]+:\n|\Z)", text, re.M | re.S).group(1)


def step(job: str, name: str) -> str:
    lines = job[job.index(f"      - name: {name}\n"):].split("\n")
    out = [lines[0]]
    for line in lines[1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= 6:
            break
        out.append(line)
    return "\n".join(out)


class Workflow(unittest.TestCase):
    """ci-checks decides the scope first and runs its unit tests and the
    drift check by it; its scans run whatever it says."""

    def setUp(self):
        self.job = ci_checks()

    def test_the_job_waits_for_changes(self):
        """swap-verified comes from changes; ci-checks runs whatever changes
        did (it fails, and swap-verified is empty: everything runs), and only
        a cancelled run skips it, or a merge queue entry whose changes failed
        while CI_MQ_FAST_DROP is not "off" (test_merge_queue.py FastDrop
        evaluates it), both of which summary fails."""
        head = self.job.split("    steps:\n", 1)[0]
        self.assertIn("    needs: changes\n", head)
        self.assertIn("    if: ${{ !cancelled() && !(github.event_name == 'merge_group' && needs.changes.result == "
                      "'failure' && vars.CI_MQ_FAST_DROP != 'off') }}\n", head)
        block = step(self.job, "Decide the CI unit-test scope")
        self.assertIn("SWAP_VERIFIED: ${{ needs.changes.outputs.swap-verified }}", block)
        self.assertIn("SWAP_CARRIED: ${{ needs.changes.outputs.swap-carried }}", block)
        self.assertIn('--swap-verified "${SWAP_VERIFIED}" --swap-carried "${SWAP_CARRIED}"', block)

    def test_the_scope_step(self):
        block = step(self.job, "Decide the CI unit-test scope")
        self.assertIn("id: scope", block)
        self.assertIn("continue-on-error: true", block)
        self.assertIn("timeout-minutes: 5", block)
        self.assertIn("SWITCH: ${{ vars.CI_CHECKS_SCOPE }}", block)
        self.assertIn("EVENT: ${{ github.event_name }}", block)
        # Main's copy, never the checkout's (ScopeStep runs the script).
        self.assertIn('git show "${rev}:.github/script/ci/ci_checks_scope.py"', block)
        self.assertIn('python3 -I "${ci}/ci_checks_scope.py" scope --repo "${GITHUB_WORKSPACE}" --base "${BASE}" '
                      '--head "${HEAD}"', block)
        self.assertNotIn("python3 .github/script/ci/ci_checks_scope.py", block)
        tests = step(self.job, "Test change detection and the test plan")
        for key in ("BASE", "HEAD"):
            with self.subTest(key=key):
                self.assertEqual(re.findall(rf"^\s+{key}: (.*)$", block, re.M),
                                 re.findall(rf"^\s+{key}: (.*)$", tests, re.M))
        self.assertLess(self.job.index(block), self.job.index("      - name: Start the manifest selector drift check"))
        self.assertNotIn("${{", block.split("run:", 1)[1])

    def test_what_runs_by_the_scope(self):
        # A scope the step did not write (it crashed) runs everything.
        tests = step(self.job, "Test change detection and the test plan")
        self.assertIn("if: ${{ steps.scope.outputs.scope != 'docs' }}", tests)
        self.assertIn("TESTS: ${{ steps.scope.outputs.tests }}", tests)
        self.assertIn('read -ra names <<< "${TESTS}"', tests)
        self.assertIn('python3 ci/run_unit_tests.py "${names[@]}"', tests)
        for name in ("Start the manifest selector drift check", "Manifest selector drift (shadow, warns only)"):
            with self.subTest(step=name):
                self.assertIn("steps.scope.outputs.scope != 'docs' && steps.scope.outputs.scope != 'swap'",
                              " ".join(step(self.job, name).split()))
        for name in ("Check npu_test imports on Linux", "Check for internal references",
                     "Check sampler penalty defaults"):
            with self.subTest(step=name):
                self.assertNotIn("if:", step(self.job, name))


# A copy of the scope that ran from the checkout would say so.
CHECKOUT_COPY = ('import os\nprint("scope=docs: the checkout copy ran")\n'
                 'with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:\n'
                 '    fh.write("scope=docs\\nreason=x\\ntests=\\n")\n')


@unittest.skipUnless(GIT and shutil.which("bash"), "needs git and bash")
class ScopeStep(unittest.TestCase):
    """The step's script, run as the runner runs it: main's copy of
    ci_checks_scope.py decides (origin/main's; on a push, the base's), not
    the change's own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "work").mkdir()
        self.repo = Repo(self.tmp / "work")
        self.empty = self.repo.commit(BASE_TREE, "before the scope")
        self.main = self.repo.commit({ccs.SELF: (HERE / "ci_checks_scope.py").read_text(encoding="utf-8")}, "scope")
        self.origin(self.main)
        self.script = "\n".join(line[10:] for line in
                                step(ci_checks(), "Decide the CI unit-test scope").split("        run: |\n", 1)[1]
                                .splitlines())

    def origin(self, rev: str) -> None:
        self.repo.git("update-ref", "refs/remotes/origin/main", rev)

    def run_step(self, base: str, head: str, event: str = "pull_request") -> tuple:
        """(what it printed, what it wrote to GITHUB_OUTPUT), the head
        checked out."""
        self.repo.git("checkout", "-q", "-f", head)
        runner = self.tmp / "runner"
        shutil.rmtree(runner, ignore_errors=True)
        runner.mkdir()
        (runner / "output").write_text("", encoding="utf-8")
        env = {"PATH": os.environ["PATH"], "HOME": str(runner), "RUNNER_TEMP": str(runner),
               "GITHUB_WORKSPACE": str(self.repo.path), "GITHUB_OUTPUT": str(runner / "output"), "BASE": base,
               "HEAD": head, "EVENT": event, "SWITCH": "", "SWAP_VERIFIED": "", "SWAP_CARRIED": ""}
        res = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", self.script],
                             cwd=self.repo.path, env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertNotIn("the checkout copy ran", res.stdout)
        return res.stdout, (runner / "output").read_text(encoding="utf-8")

    def branch(self, files: dict, start: str = "") -> str:
        self.repo.git("checkout", "-q", "-f", "-B", "pr", start or self.main)
        return self.repo.commit(files)

    def test_mains_copy_decides(self):
        head = self.branch({"docs/index.md": "# Docs, again\n"})
        printed, output = self.run_step(self.main, head)
        self.assertIn("The scope, by ci_checks_scope.py as origin/main has it:\nscope=docs: ", printed)
        self.assertTrue(output.startswith("scope=docs\nreason="), output)

    def test_a_change_to_the_scope_does_not_judge_itself(self):
        head = self.branch({"docs/index.md": "# Docs, again\n", ccs.SELF: CHECKOUT_COPY})
        printed, output = self.run_step(self.main, head)
        self.assertIn("scope=full: .github/script/ci/ci_checks_scope.py is not documentation no CI unit test reads",
                      printed)
        self.assertTrue(output.startswith("scope=full\n"), output)

    def test_main_without_a_copy_runs_everything(self):
        self.origin(self.empty)
        head = self.branch({"docs/index.md": "# Docs, again\n"}, self.empty)
        printed, output = self.run_step(self.empty, head)
        self.assertIn("scope=full: main's .github/script/ci/ci_checks_scope.py cannot be read (origin/main): every "
                      "CI unit test runs", printed)
        # No scope: the steps after it run everything.
        self.assertEqual(output, "")

    def test_a_push_is_judged_by_main_before_it(self):
        # origin/main is the push itself, which the checkout's copy would
        # call documentation.
        head = self.branch({"docs/index.md": "# Docs, again\n", ccs.SELF: CHECKOUT_COPY})
        self.origin(head)
        printed, output = self.run_step(self.main, head, event="push")
        self.assertIn(f"The scope, by ci_checks_scope.py as {self.main} has it:", printed)
        self.assertTrue(output.startswith("scope=full\n"), output)
        for base in ("", "0" * 40):
            with self.subTest(base=base):
                printed, output = self.run_step(base, head, event="push")
                self.assertIn("scope=full: main's .github/script/ci/ci_checks_scope.py cannot be read", printed)
                self.assertEqual(output, "")

    def test_no_base_runs_everything(self):
        printed, output = self.run_step("", self.main, event="schedule")
        self.assertIn("scope=full: no base to diff against", printed)
        self.assertTrue(output.startswith("scope=full\n"), output)


if __name__ == "__main__":
    unittest.main()
