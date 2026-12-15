# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""A case that touches the OS says so: python3 .github/script/ci/test_sensitive_tags.py

The Windows XRT job runs every case marked sensitive=("os",) on a pull
request, whatever its tier (npu_test/harness.py), so a check of code that
differs between Windows and Linux is not left to the merge queue or the
nightly. A heuristic finds the cases that may be such checks: one whose body,
or a function the body reaches (of its module, or one an API module imports
from a sibling test module: from test_x import f), uses

    subprocess, signal, socket, shutil, pathlib (Path), http.client, os.path,
    open(), sys.platform or os.name, os.kill or os.getpid, a CTRL_*_EVENT,
    or a non-ASCII string other than a docstring,

or that lives in a suite or module about processes and connections (serving,
shutdown, test_connections). Each must declare sensitive=(...) or say in
os_reviewed="..." why it needs none. The reason is read by a person; the
check only makes the question get asked.

It reads the npu_test suites and the API modules (src/test/openai_api_test);
it is the one OS lint for both.
"""

from __future__ import annotations

import ast
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_case_tiers as tiers  # noqa: E402

# Names whose use is a process, socket, path or signal.
OS_NAMES = {"subprocess", "signal", "socket", "shutil", "pathlib", "Path"}
# Dotted names that are: os.path.join, sys.platform, ...
OS_ATTRIBUTES = {("os", "path"), ("sys", "platform"), ("os", "name"), ("http", "client"),
                 ("os", "kill"), ("os", "getpid")}
CTRL_EVENT = re.compile(r"^CTRL_\w+_EVENT$")
# Suites and API modules about processes and connections: every case declares.
OS_SUITES = {"serving.py", "shutdown.py", "test_connections.py"}


def os_uses(nodes: list) -> list[str]:
    """What in these statements is OS-facing, by the heuristic above (sorted, unique)."""
    found = set()
    for top in nodes:
        if (isinstance(top, ast.Expr) and isinstance(top.value, ast.Constant)
                and isinstance(top.value.value, str)):
            continue  # a docstring: its text is not sent anywhere
        for node in ast.walk(top):
            if isinstance(node, ast.Name):
                if node.id in OS_NAMES:
                    found.add(node.id)
                elif CTRL_EVENT.match(node.id):
                    found.add(node.id)
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and (node.value.id, node.attr) in OS_ATTRIBUTES:
                    found.add(f"{node.value.id}.{node.attr}")
                elif CTRL_EVENT.match(node.attr):
                    found.add(node.attr)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    found.add("open()")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if any(ord(ch) > 127 for ch in node.value):
                    found.add("a non-ASCII string")
    return sorted(found)


def declared(site: tiers.CaseSite) -> bool:
    """sensitive=(...) that is not empty, or an os_reviewed reason."""
    sensitive = site.values("sensitive")
    if sensitive and all(v is None or v for v in sensitive):  # a computed one (None) counts
        return True
    reason = site.literal("os_reviewed")
    return isinstance(reason, str) and bool(reason.strip()) or (
        "os_reviewed" in site.keywords and reason is None)


def undeclared(sites: list) -> list[str]:
    out = []
    for site in sites:
        if declared(site):
            continue
        why = os_uses(site.reach())
        if site.path.name in OS_SUITES:
            why = [f"the {site.path.stem} suite"] + why
        if why:
            out.append(f"{site.where}: uses {', '.join(why)}; declare sensitive=(\"os\",) "
                       f"or os_reviewed=\"<why not>\"")
    return out


class SensitiveTags(unittest.TestCase):
    def test_npu_test_cases(self):
        self.assertEqual(undeclared(tiers.npu_sites()), [])

    def test_api_modules(self):
        if not tiers.API_MODULES_TAGGED:
            self.skipTest("the API modules' @case takes no sensitive= or os_reviewed= yet "
                          "(test_case_tiers.API_MODULES_TAGGED)")
        self.assertEqual(undeclared(tiers.api_sites()), [])

    def test_the_os_sensitive_cases_keep_their_tag(self):
        """The npu_test cases of the CI plan's list of OS-sensitive cases (appendix A):
        a pull request runs them on Windows XRT whatever their tier."""
        tagged = {(s.path.stem, s.label) for s in tiers.npu_sites()
                  if any(v and "os" in v for v in s.values("sensitive"))}
        for want in (("serving", "'load'"), ("serving", "'client-disconnect'"), ("api", "'load'"),
                     ("decision", "'track'"), ("shutdown", "name")):
            self.assertIn(want, tagged)


class Heuristic(unittest.TestCase):
    """The scan itself, on small sources."""

    def scan(self, source: str, name: str = "x.py", api: bool = False) -> list[str]:
        path = tiers.NPU_TEST / "suites" / name
        return undeclared(tiers.Module(path, source, api=api).sites)

    def test_each_trigger(self):
        for body in ("subprocess.run(['flm'])", "signal.SIGINT", "socket.socket()",
                     "shutil.rmtree(p)", "Path('a')", "pathlib.Path('a')", "os.path.join(a, b)",
                     "open(p)", "sys.platform", "os.name == 'nt'", "http.client.HTTPConnection(h)",
                     "CTRL_C_EVENT", "console.CTRL_BREAK_EVENT", "send('Hello 世界')",
                     "os.kill(pid, 9)", "os.getpid()"):
            with self.subTest(body=body):
                found = self.scan("def run(ctx):\n    with ctx.case('s', 'a', tier='core'):\n"
                                  f"        {body}\n")
                self.assertEqual(len(found), 1)

    def test_plain_cases_pass(self):
        self.assertEqual(self.scan("def run(ctx):\n    with ctx.case('s', 'a', tier='core'):\n"
                                   "        reply = server.client.chat(m, [])\n"
                                   "        expect(reply.content, 'empty: ascii only')\n"), [])

    def test_through_helpers(self):
        source = ("import subprocess\n"
                  "def helper():\n    return deeper()\n"
                  "def deeper():\n    subprocess.run(['x'])\n"
                  "class R:\n"
                  "    def go(self):\n"
                  "        with self.ctx.case('s', 'a', tier='core'):\n            self.step()\n"
                  "    def step(self):\n        helper()\n"
                  "def run(ctx):\n    with ctx.case('s', 'b', tier='core'):\n        helper()\n")
        self.assertEqual(len(self.scan(source)), 2)

    def test_declared(self):
        for tags in ("sensitive=('os',)", "sensitive=('runtime',)",
                     "os_reviewed='a path in the report only'"):
            with self.subTest(tags=tags):
                self.assertEqual(self.scan("def run(ctx):\n"
                                           f"    with ctx.case('s', 'a', tier='core', {tags}):\n"
                                           "        open(p)\n"), [])
        for tags in ("sensitive=()", "os_reviewed=''", "os_reviewed='  '"):
            with self.subTest(tags=tags):
                self.assertEqual(len(self.scan("def run(ctx):\n"
                                                f"    with ctx.case('s', 'a', tier='core', {tags}):\n"
                                                "        open(p)\n")), 1)

    def test_os_suites_declare_every_case(self):
        source = "def run(ctx):\n    with ctx.case('s', 'a', tier='core'):\n        pass\n"
        self.assertEqual(self.scan(source), [])
        for name in ("serving.py", "shutdown.py"):
            self.assertEqual(len(self.scan(source, name)), 1)
        api = "@case(tier='core')\ndef a(api):\n    pass\n"
        self.assertEqual(len(self.scan(api, "test_connections.py", api=True)), 1)
        self.assertEqual(self.scan(api, "test_models.py", api=True), [])

    def test_api_modules_scan(self):
        source = ("@case(tier='core')\ndef a(api):\n    subprocess.run([])\n"
                  "@case(tier='core', os_reviewed='why not')\ndef b(api):\n    subprocess.run([])\n"
                  "@case\ndef c(api):\n    sys.platform\n")
        found = self.scan(source, "test_x.py", api=True)
        self.assertEqual([f.split(" ")[1] for f in found], ["a:", "c:"])

    def test_a_docstring_is_not_text_sent(self):
        source = ("@case(tier='core')\ndef a(api):\n    'Docstring with ü.'\n    api.ok({})\n"
                  "@case(tier='core')\ndef b(api):\n    api.ok({'content': 'Hello 世界'})\n")
        found = self.scan(source, "test_x.py", api=True)
        self.assertEqual([f.split(" ")[1] for f in found], ["b:"])

    def test_helpers_imported_from_a_sibling_test_module(self):
        """from test_x import f and import test_x reach test_x's functions,
        and the helpers those call in turn, as a case's own module's do."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test_helpers.py").write_text(
                "import http.client\n"
                "def call(api):\n    return connect(api)\n"
                "def connect(api):\n    return http.client.HTTPConnection('h')\n"
                "def plain(api):\n    return 1\n", encoding="utf-8")
            (root / "test_x.py").write_text(
                "import test_helpers\n"
                "import test_helpers as th\n"
                "from test_helpers import call, plain as p\n"
                "from flm_api import case\n"
                "@case(tier='core')\ndef a(api):\n    call(api)\n"
                "@case(tier='core')\ndef b(api):\n    test_helpers.call(api)\n"
                "@case(tier='core')\ndef c(api):\n    th.connect(api)\n"
                "@case(tier='core')\ndef d(api):\n    p(api)\n"
                "@case(tier='core', os_reviewed='only reads status')\ndef e(api):\n    call(api)\n"
                "@case(tier='core')\ndef f(api):\n    test_missing.call(api)\n", encoding="utf-8")
            # undeclared()'s report names a path in the checkout; these are not.
            found = {s.label: os_uses(s.reach()) for s in tiers.Module(root / "test_x.py", api=True).sites
                     if not declared(s)}
        self.assertEqual(found, {"a": ["http.client"], "b": ["http.client"], "c": ["http.client"],
                                 "d": [], "f": []})


if __name__ == "__main__":
    unittest.main()
