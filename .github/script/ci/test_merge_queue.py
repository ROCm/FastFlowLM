# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The merge queue's wiring in Build and Test (build-and-test.yml), P6a of
the CI refactor plan: the job and step conditions, the workflow env and the
concurrency groups, evaluated for each event and each value of the
repository variable CI_MQ_LIVE with a small evaluator of GitHub's expression
language (Expr below), so a condition is tested as GitHub would read it and
not as text.

What they hold: while CI_MQ_LIVE is unset or "false" every event runs what it
ran before the merge_group trigger, but for a push to main the queue tested,
which runs no NPU test job (only Test Windows HIPEP on a kind the queue left
out, and the three Linux NPU test jobs when it merged a pull request with a
Test models line: the merge queue's scope, PinnedPush) unless
CI_PUSH_RETEST is "true", and for a bypass push's Windows jobs
its pull request's run passed on the same tree (the carried push, whose
conditions test_push_carry.py holds); whatever CI_MQ_LIVE says, it narrows
only the cases of a pull request and its merge queue entry, which selects
as the pull request does, so a bypass push and a dispatch test every
variant; a merge queue entry (merge_group) is gated and judged by summary
as a pull request is, and an entry's run never cancels another's. One main's
copy judges CI or NPU test code only (CI_MQ_JUDGE; the judge step itself is
test_npu_judge.py's) builds and tests nothing, and its summary passes. A
fork's entry fails in the changes job, and an entry whose changes job failed
runs no ci-checks, while CI_MQ_FAST_DROP is not "off"; summary still fails
both (FastDrop).
"""

from __future__ import annotations

import fnmatch
import json
import math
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
import ci_select  # noqa: E402

REPO = HERE.parents[2]
WORKFLOW = REPO / ".github/workflows/build-and-test.yml"
DETECT = REPO / ".github/actions/detect-changes/action.yml"
BASH = shutil.which("bash")

# ---------------------------------------------------------------------------
# GitHub's expression language, as much of it as build-and-test.yml uses:
# literals, property paths, ! && || == != < > <= >=, parentheses and the
# functions below. Loose equality and truthiness follow GitHub's rules:
# strings compare case-insensitively, other mixed types as numbers (null and
# '' are 0), and null, false, 0, '' and NaN are falsy.

TOKEN = re.compile(r"\s*(?:(?P<num>\d+(?:\.\d+)?)|(?P<str>'(?:[^']|'')*')"
                   r"|(?P<op>==|!=|<=|>=|&&|\|\||[!<>().,\[\]])|(?P<id>[A-Za-z_][\w-]*))")


def tokens(text: str) -> list:
    out, pos, text = [], 0, text.strip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read the expression at {text[pos:pos + 30]!r}")
        pos = m.end()
        kind = m.lastgroup
        value = m.group(kind)
        if kind == "num":
            out.append(("lit", float(value)))
        elif kind == "str":
            out.append(("lit", value[1:-1].replace("''", "'")))
        elif kind == "id" and value in ("true", "false", "null"):
            out.append(("lit", {"true": True, "false": False, "null": None}[value]))
        else:
            out.append((kind, value))
    return out


def number(v) -> float:
    if v is None:
        return 0.0
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        if not v.strip():
            return 0.0
        try:
            return float(v)
        except ValueError:
            return math.nan
    return math.nan


def truthy(v) -> bool:
    if isinstance(v, float) and math.isnan(v):
        return False
    return v not in (None, False, 0, "")


def loose_eq(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    if type(a) is type(b) and not isinstance(a, (int, float)):
        return a == b
    return number(a) == number(b)


def text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else str(v)
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return str(v)


def fmt(template: str, *args) -> str:
    out, i = [], 0
    while i < len(template):
        if template.startswith("{{", i) or template.startswith("}}", i):
            out.append(template[i])
            i += 2
        elif template[i] == "{":
            end = template.index("}", i)
            out.append(text(args[int(template[i + 1:end])]))
            i = end + 1
        else:
            out.append(template[i])
            i += 1
    return "".join(out)


class Expr:
    """Parses and evaluates one expression against a context (nested dicts;
    a missing property is null) and a job status (for success() and
    cancelled())."""

    def __init__(self, source: str):
        source = source.strip()
        if source.startswith("${{") and source.endswith("}}"):
            source = source[3:-2]
        self.toks = tokens(source)
        self.pos = 0

    def evaluate(self, ctx: dict, needs_ok: bool = True):
        self.ctx, self.needs_ok, self.pos = ctx, needs_ok, 0
        value = self.or_()
        if self.pos != len(self.toks):
            raise ValueError(f"unread tokens: {self.toks[self.pos:]}")
        return value

    def peek(self, *ops):
        if self.pos < len(self.toks) and self.toks[self.pos][0] == "op" and self.toks[self.pos][1] in ops:
            return self.toks[self.pos][1]
        return None

    def take(self, op):
        if self.peek(op) is None:
            raise ValueError(f"expected {op} at {self.toks[self.pos:self.pos + 3]}")
        self.pos += 1

    def or_(self):
        left = self.and_()
        while self.peek("||"):
            self.pos += 1
            right = self.and_()
            left = left if truthy(left) else right
        return left

    def and_(self):
        left = self.cmp()
        while self.peek("&&"):
            self.pos += 1
            right = self.cmp()
            left = right if truthy(left) else left
        return left

    def cmp(self):
        left = self.unary()
        while True:
            op = self.peek("==", "!=", "<", ">", "<=", ">=")
            if not op:
                return left
            self.pos += 1
            right = self.unary()
            if op == "==":
                left = loose_eq(left, right)
            elif op == "!=":
                left = not loose_eq(left, right)
            else:
                a, b = number(left), number(right)
                left = {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]

    def unary(self):
        if self.peek("!"):
            self.pos += 1
            return not truthy(self.unary())
        return self.primary()

    def primary(self):
        kind, value = self.toks[self.pos]
        self.pos += 1
        if kind == "lit":
            return value
        if kind == "op" and value == "(":
            inner = self.or_()
            self.take(")")
            return inner
        if kind != "id":
            raise ValueError(f"unexpected {value!r}")
        if self.peek("("):
            self.pos += 1
            args = []
            while not self.peek(")"):
                args.append(self.or_())
                if self.peek(","):
                    self.pos += 1
            self.take(")")
            return self.call(value, args)
        node = self.ctx.get(value)
        while self.peek(".", "["):
            if self.peek("."):
                self.pos += 1
                name = self.toks[self.pos][1]
                self.pos += 1
            else:
                self.pos += 1
                name = text(self.or_())
                self.take("]")
            node = node.get(name) if isinstance(node, dict) else None
        return node

    def call(self, name, args):
        name = name.lower()
        if name == "contains":
            hay, needle = args
            if isinstance(hay, list):
                return any(loose_eq(x, needle) for x in hay)
            return text(needle).lower() in text(hay).lower()
        if name == "startswith":
            return text(args[0]).lower().startswith(text(args[1]).lower())
        if name == "endswith":
            return text(args[0]).lower().endswith(text(args[1]).lower())
        if name == "format":
            return fmt(text(args[0]), *args[1:])
        if name == "fromjson":
            return json.loads(text(args[0]))
        if name == "tojson":
            return json.dumps(args[0])
        if name == "always":
            return True
        if name == "cancelled":
            return False
        if name == "success":
            return self.needs_ok
        if name == "failure":
            return not self.needs_ok
        raise ValueError(f"no function {name}")


def evaluate(source: str, ctx: dict, needs_ok: bool = True):
    return Expr(source).evaluate(ctx, needs_ok)


def render(template: str, ctx: dict):
    """A value with ${{ }} in it: the expression's value when it is the whole
    of it, else the text with each one replaced."""
    template = template.strip()
    whole = re.fullmatch(r"\$\{\{(.*?)\}\}", template, re.S)
    if whole and "${{" not in whole.group(1):
        return evaluate(whole.group(1), ctx)
    return re.sub(r"\$\{\{(.*?)\}\}", lambda m: text(evaluate(m.group(1), ctx)), template)


# ---------------------------------------------------------------------------
# The workflow's text: jobs, their conditions, steps.

def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def job(workflow: str, name: str) -> str:
    m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", workflow, re.M | re.S)
    if not m:
        raise KeyError(name)
    return m.group(1)


def value(block: str, key: str, indent: int):
    """A key's value at an indent: one line, or a folded (>-) block."""
    pad = " " * indent
    m = re.search(rf"^{pad}{re.escape(key)}:[ ]?(.*)$", block, re.M)
    if not m:
        return None
    first = m.group(1).strip()
    if first not in (">-", ">", "|"):
        return first
    lines = []
    for line in block[m.end() + 1:].split("\n"):
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        lines.append(line.strip())
    return " ".join(lines).strip()


def step(block: str, name: str) -> str:
    """A step of a job, up to the next line at the steps' indent (the next
    step, or the comment above it)."""
    lines = block[block.index(f"      - name: {name}\n"):].split("\n")
    out = [lines[0]]
    for line in lines[1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= 6:
            break
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# The contexts each event gives.

QUEUE_REF = "refs/heads/gh-readonly-queue/main/pr-1432-" + "a" * 40
EVENTS = {
    "pull_request": {"ref": "refs/pull/1432/merge", "ref_type": "branch",
                     "event": {"pull_request": {"base": {"sha": "b" * 40}, "head": {"sha": "c" * 40}}}},
    "merge_group": {"ref": QUEUE_REF, "ref_type": "branch",
                    "event": {"merge_group": {"base_sha": "a" * 40, "head_sha": "d" * 40,
                                              "head_ref": QUEUE_REF}}},
    "push": {"ref": "refs/heads/main", "ref_type": "branch", "event": {"before": "e" * 40}},
    "push-tag": {"ref": "refs/tags/v1.0.0", "ref_type": "tag", "event": {"before": "0" * 40}},
    "schedule": {"ref": "refs/heads/main", "ref_type": "branch", "event": {"schedule": "17 6 * * *"}},
    "workflow_dispatch": {"ref": "refs/heads/main", "ref_type": "branch", "event": {}},
}
GATED = {"pull_request", "merge_group"}
LIVE_VALUES = (None, "", "false", "true")
SELF_HOSTED = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-lin-source-portable",
               "test-lin-extension-xrt", "test-lin-extension-hrx", "test-win-xrt", "test-win-hipep",
               "test-win-hrx", "test-win-source", "test-win-extension-xrt", "test-win-extension-hrx")


def context(event: str, live=None, outputs: dict | None = None, gate: str | None = None,
            variables: dict | None = None) -> dict:
    """The context a job's condition sees: the event, the variables, and
    needs where every job before it succeeded and changes selected
    everything (outputs overrides). gate is npu-gate's result: success
    (trusted) on a gated event, skipped on the others."""
    e = EVENTS[event]
    name = "push" if event == "push-tag" else event
    out = {"run": "true", "suites": "all", "hrx-suites": "chat", "source": "true", "hipep": "true",
           "hipep-machines": '[{"id": "npu-runners"}]', "reuse-run": "", "install-tests": "false",
           "devkit-areas": "", "devkit-stage": "false", "devkit-full-refresh": "false", "weekly": "false",
           "tier": "pr", "new-models": "", "msi": "true"}
    out.update(outputs or {})
    gate = gate or ("success" if event in GATED else "skipped")
    needs = {j: {"result": "success", "outputs": {}} for j in (
        "build-lin-xrt-portable", "build-lin-hrx-portable", "build-lin-source-portable", "build-win-xrt",
        "build-win-hrx", "build-win-source", "build-lin-extension-xrt", "build-lin-extension-hrx",
        "build-win-extension-xrt", "build-win-extension-hrx", "build-lin-xrt-deb", "build-lin-hrx-deb",
        "msi-win-xrt")}
    needs.update({
        "changes": {"result": "success", "outputs": out},
        "npu-gate": {"result": gate, "outputs": {"trusted": "true" if gate == "success" else ""}},
        "npu-approve": {"result": "skipped", "outputs": {}},
        "devkit-stage": {"result": "skipped", "outputs": {}},
        "devkit-engines": {"result": "skipped", "outputs": {}},
        "devkit-xclbins": {"result": "skipped", "outputs": {}},
        "devkit-engines-check": {"result": "skipped", "outputs": {}},
        "devkit-xclbins-check": {"result": "skipped", "outputs": {}},
    })
    var = dict(variables or {})
    if live is not None:
        var["CI_MQ_LIVE"] = live
    return {"github": {"event_name": name, "ref": e["ref"], "ref_type": e["ref_type"], "event": e["event"],
                       "run_id": "4242", "sha": "d" * 40, "repository": "ROCm/FastFlowLM"},
            "vars": var, "inputs": {}, "needs": needs, "env": {}, "matrix": {"id": "npu-runners"}}


def runs(workflow: str, name: str, ctx: dict) -> bool:
    return truthy(evaluate(value(job(workflow, name), "if", 4), ctx))


class Evaluator(unittest.TestCase):
    """The evaluator itself, on GitHub's documented cases."""

    def test_rules(self):
        ctx = {"a": {"b": "X"}, "vars": {}}
        for source, want in (("'abc' == 'ABC'", True), ("null == ''", True), ("null == 0", True),
                             ("a.b == 'x'", True), ("a.missing == ''", True), ("vars.NONE != 'true'", True),
                             ("!a.missing", True), ("'' || 'y'", "y"), ("'x' && 'y'", "y"),
                             ("false && 'y'", False), ("contains('a,dll,b', ',dll,')", True),
                             ("contains(fromJSON('[\"push\", \"schedule\"]'), 'push')", True),
                             ("format('x{0}-{1}', 'a', 1)", "xa-1"), ("format('{{0}}')", "{0}"),
                             ("startsWith('refs/tags/v1', 'refs/tags/')", True),
                             ("!(true || false) || (1 == 1 && 'a' != 'b')", True),
                             ("${{ 'q' }}", "q")):
            with self.subTest(source=source):
                self.assertEqual(evaluate(source, ctx), want)


class MergeGroupRun(unittest.TestCase):
    """merge_group: scoped to the entry's change and run as its pull
    request's (the same cases), gated, judged by summary like a pull
    request, never cancelled by another."""

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)
        cls.detect = read(DETECT)

    def test_the_trigger(self):
        on = self.wf.split("\non:\n", 1)[1].split("\n\n", 1)[0]
        self.assertRegex(on, r"(?m)^  merge_group:\n    types: \[checks_requested\]$")

    def test_diff_base_is_the_entry_base(self):
        """detect-changes, the changes job's selector steps and ci-checks'
        test step diff merge_group.base_sha to the head (github.sha, the
        entry's commit); every other event as before."""
        sources = re.findall(r"^\s+BASE: (\$\{\{.*\}\})$", self.detect, re.M)
        heads = re.findall(r"^\s+HEAD: (\$\{\{.*\}\})$", self.detect, re.M)
        for name in ("changes", "ci-checks"):
            sources += re.findall(r"^\s+BASE: (\$\{\{.*\}\})$", job(self.wf, name), re.M)
            heads += re.findall(r"^\s+HEAD: (\$\{\{.*\}\})$", job(self.wf, name), re.M)
        # detect-changes, the manifest selector, the NPU scope, main's build
        # and NPU judges, ci-checks' scope and unit tests.
        self.assertEqual(len(sources), 7)
        self.assertEqual(len(heads), 7)
        want = {"pull_request": "b" * 40, "merge_group": "a" * 40, "push": "e" * 40, "push-tag": "",
                "schedule": "", "workflow_dispatch": ""}
        for event, base in want.items():
            ctx = context(event)
            for source in sources:
                with self.subTest(event=event, source=source):
                    self.assertEqual(text(evaluate(source, ctx)), base)
            for source in heads:
                with self.subTest(event=event, head=source):
                    head = "c" * 40 if event == "pull_request" else "d" * 40
                    # On merge_group GitHub sets github.sha to the entry's
                    # commit (merge_group.head_sha).
                    self.assertEqual(text(evaluate(source, ctx)), head)

    def test_summary_needs_ci_checks(self):
        summary = job(self.wf, "summary")
        needs = summary.split("    needs:\n", 1)[1].split("    if:", 1)[0]
        self.assertIn("      - ci-checks\n", needs)
        self.assertIn("CI_CHECKS: ${{ needs.ci-checks.result }}", step(summary, "Verdict"))

    @unittest.skipUnless(BASH, "needs bash")
    def test_verdict_holds_a_release_back_unless_ci_checks_passed(self):
        """release.yml signs and publishes on xrt-passed and hrx-passed: a red
        or skipped ci-checks makes both false, whatever the packages did."""
        block = step(job(self.wf, "summary"), "Verdict")
        script = block.split("        run: |\n", 1)[1]
        script = "\n".join(line[10:] for line in script.splitlines() if line.startswith(" " * 10) or not line.strip())
        for checks, xrt, want in (("success", "success skipped", ("true", "true")),
                                  ("success", "success failure", ("false", "true")),
                                  ("failure", "success skipped", ("false", "false")),
                                  ("skipped", "success skipped", ("false", "false")),
                                  ("cancelled", "success", ("false", "false"))):
            with self.subTest(checks=checks, xrt=xrt), TempOutput() as out:
                env = dict(os.environ, CI_CHECKS=checks, XRT=xrt, HRX="success skipped", GITHUB_OUTPUT=str(out))
                res = subprocess.run([BASH, "-e", "-c", script], env=env, capture_output=True, text=True,
                                     check=False)
                self.assertEqual(res.returncode, 0, res.stderr)
                values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
                self.assertEqual((values["xrt"], values["hrx"]), want)

    @unittest.skipUnless(BASH, "needs bash")
    def test_the_tier_step_scopes_an_entry_like_a_pull_request(self):
        block = self.detect.split("    - name: Pick tier\n", 1)[1]
        script = block.split("      run: |\n", 1)[1]
        script = "\n".join(line[8:] for line in script.splitlines() if line.startswith(" " * 8) or not line.strip())
        for event, want in (("pull_request", "asr"), ("push", "asr"), ("merge_group", "asr"),
                            ("schedule", "all"), ("workflow_dispatch", "all")):
            with self.subTest(event=event), TempOutput() as out:
                env = dict(os.environ, REQUESTED="", EVENT=event, SHA="d" * 40, SUITES="asr", HIPEP="false",
                           SOURCE="false", GITHUB_OUTPUT=str(out))
                res = subprocess.run([BASH, "-e", "-c", script], env=env, capture_output=True, text=True,
                                     check=False)
                self.assertEqual(res.returncode, 0, res.stderr)
                values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
                self.assertEqual(values["suites"], want)
                self.assertEqual(values["hipep"], "false" if want == "asr" else "true")
                # The models-from-source jobs: changes.py's answer where the
                # diff decides, every time on the other events.
                self.assertEqual(values["source"], "false" if want == "asr" else "true")
                self.assertEqual(values["tier"], "full" if event == "schedule" else "pr")

    def test_gated_and_on_every_job(self):
        for name in SELF_HOSTED:
            for live in LIVE_VALUES:
                with self.subTest(job=name, live=live):
                    self.assertTrue(runs(self.wf, name, context("merge_group", live)))
                    # npu-gate failed (a fork's entry): nothing runs.
                    self.assertFalse(runs(self.wf, name, context("merge_group", live, gate="failure")))
        self.assertTrue(runs(self.wf, "npu-gate", context("merge_group")))

    def test_no_dev_kit_build_or_bench(self):
        for name, area in (("devkit-engines-main", "dll"), ("devkit-xclbins-main", "xclbin"),
                           ("devkit-engines", "dll"), ("devkit-xclbins", "xclbin"),
                           ("devkit-engines-check", "dll"), ("devkit-xclbins-check", "xclbin")):
            with self.subTest(job=name):
                self.assertFalse(runs(self.wf, name, context("merge_group", outputs={"devkit-areas": area})))
                if name.endswith("-main"):
                    # A push that selects the area still builds it.
                    self.assertTrue(runs(self.wf, name, context("push", outputs={"devkit-areas": area})))
        for name in ("devkit-bench", "devkit-bench-nightly", "devkit-stage"):
            with self.subTest(job=name):
                self.assertFalse(runs(self.wf, name, context("merge_group", outputs={
                    "devkit-bench": "true", "devkit-stage": "true"})))

    def test_the_queue_narrows_the_cases_as_a_pull_request(self):
        """The workflow env CI_MQ_LIVE, which the npu-test action passes on:
        true only where the variable is "true" and the run is a pull
        request's or its merge queue entry's, which runs what the pull
        request ran. A push to main and a dispatch (a pr-tier one too) run
        the variant cases on every job."""
        source = re.search(r"^env:\n  CI_MQ_LIVE: (.*)$", self.wf, re.M).group(1)
        for event in EVENTS:
            for live in LIVE_VALUES:
                with self.subTest(event=event, live=live):
                    want = live == "true" and event in ("pull_request", "merge_group")
                    self.assertEqual(text(evaluate(source, context(event, live))), text(want))

    def test_the_msi_smoke_test_as_a_pull_request(self):
        """msi-smoke, on a hosted runner: a pull request and its merge
        queue entry smoke-test their MSI when an MSI input changed (changes
        msi; empty is no answer), every other run whatever changed."""
        for event in EVENTS:
            for msi in ("true", "false", ""):
                with self.subTest(event=event, msi=msi):
                    want = msi != "false" or event not in ("pull_request", "merge_group")
                    self.assertEqual(runs(self.wf, "msi-smoke", context(event, outputs={"msi": msi})), want)

    def test_summary_judges_an_entry_like_a_pull_request(self):
        summary = job(self.wf, "summary")
        for name in ("Gate and verdict", "Dev-kit checks"):
            cond = value(step(summary, name), "if", 8)
            for event in ("pull_request", "merge_group"):
                with self.subTest(step=name, event=event):
                    self.assertTrue(truthy(evaluate(cond, context(event))))
        self.assertEqual(value(summary, "if", 4), "always()")
        # Ungated runs (a push to main) are not judged, so skipped NPU jobs
        # cannot fail them.
        gate = value(step(summary, "Gate and verdict"), "if", 8)
        for event in ("push", "schedule", "workflow_dispatch", "push-tag"):
            with self.subTest(event=event):
                self.assertFalse(truthy(evaluate(gate, context(event))))

    @unittest.skipUnless(BASH, "needs bash")
    def test_an_entry_judged_to_need_no_npu_test_passes_with_nothing_run(self):
        """An entry main's copy judges CI or NPU test code only (changes run
        "false", ci-only "true": "Judge the NPU tests from main's copy" with
        --queue-judge) builds no package, MSI or .deb and runs no NPU test
        job, and summary passes it, as for documentation: every such job
        skipped counts as passed, and the gate holds nothing (npu-gate trusts
        the entry). Its summary passing is what makes the push to main
        queue-tested (test_the_provenance_script)."""
        outputs = {"run": "false", "ci-only": "true", "source": "false", "msi": "false", "deb": "none",
                   "hipep": "true", "suites": "all"}
        ctx = context("merge_group", outputs=outputs)
        builds = ("build-lin-xrt-portable", "build-lin-hrx-portable", "build-lin-source-portable",
                  "build-win-xrt", "build-win-hrx", "build-win-source", "build-lin-xrt-deb", "build-lin-hrx-deb",
                  "build-lin-extension-xrt", "build-lin-extension-hrx", "build-win-extension-xrt",
                  "build-win-extension-hrx")
        for name in builds:
            with self.subTest(job=name):
                self.assertFalse(runs(self.wf, name, ctx))
        for name in builds + ("msi-win-xrt",):
            ctx["needs"][name] = {"result": "skipped", "outputs": {}}
        for name in SELF_HOSTED + ("msi-win-xrt", "msi-smoke", "install-lin-xrt-deb", "install-lin-hrx-deb",
                                   "install-win-msi", "npu-approve"):
            with self.subTest(job=name):
                self.assertFalse(runs(self.wf, name, ctx))
        summary = job(self.wf, "summary")

        def script(name: str) -> str:
            block = step(summary, name).split("        run: |\n", 1)[1]
            return "\n".join(line[10:] for line in block.splitlines() if line.startswith(" " * 10)
                             or not line.strip())

        skipped = " ".join(["skipped"] * 14)
        with TempOutput() as out:
            env = dict(os.environ, CI_CHECKS="success", XRT=skipped, HRX=skipped, GITHUB_OUTPUT=str(out))
            res = subprocess.run([BASH, "-e", "-c", script("Verdict")], env=env, capture_output=True, text=True,
                                 check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
            self.assertEqual((values["xrt"], values["hrx"]), ("true", "true"))
        with TempOutput() as summary_file:
            env = dict(os.environ, GATE="success", APPROVE="skipped", TRUSTED="true", XRT_OK="true", HRX_OK="true",
                       RUN="false", STAGED="", NPU="true", GITHUB_STEP_SUMMARY=str(summary_file))
            res = subprocess.run([BASH, "-e", "-c", script("Gate and verdict")], env=env, capture_output=True,
                                 text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertNotIn("::error", res.stdout)

    def test_an_entry_never_cancels_another(self):
        top = re.search(r"^concurrency:\n  group: (.*)\n  cancel-in-progress: (.*)$", self.wf, re.M)
        ctx = context("merge_group")
        self.assertEqual(render(top.group(1), ctx), "build-and-test-4242")
        for name in SELF_HOSTED:
            body = job(self.wf, name)
            group = value(body, "group", 6)
            cancel = value(body, "cancel-in-progress", 6)
            with self.subTest(job=name):
                self.assertIn("4242", text(render(group, ctx)))
                self.assertFalse(truthy(render(cancel, ctx)))


# Stands in for gh in "Refuse a fork's queue entry": logs its arguments to
# $GH_LOG, answers a pull request (pulls/<n>) with $PR_HEAD_REPO, the --jq
# the step asks for, and fails when $GH_FAILS is set.
FAKE_GH = r"""#!/usr/bin/env bash
printf '%s\n' "$*" >> "${GH_LOG}"
[ -n "${GH_FAILS}" ] && exit 1
case "$1 $2" in
  "api repos/${GITHUB_REPOSITORY}/pulls/"*) echo "${PR_HEAD_REPO}"; exit 0 ;;
esac
exit 2
"""


class FastDrop(unittest.TestCase):
    """CI_MQ_FAST_DROP: a fork's merge queue entry fails in the changes job
    ("Refuse a fork's queue entry") instead of at summary once everything
    built, and ci-checks skips an entry whose changes job failed. summary,
    the required check, keeps its needs and its verdict: it still fails both
    (Dev-kit checks, CI checks, and npu-gate's own failure for a fork's)."""

    FORK_STEP = "Refuse a fork's queue entry"
    SWITCH = (None, "", "on", "off", "OFF")

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)
        cls.changes = job(cls.wf, "changes")
        cls.summary = job(cls.wf, "summary")

    def script(self, block: str) -> str:
        run = block.split("        run: |\n", 1)[1]
        return "\n".join(line[10:] for line in run.splitlines() if line.startswith(" " * 10) or not line.strip())

    def ctx(self, event: str, switch, changes: str = "success") -> dict:
        c = context(event, variables={} if switch is None else {"CI_MQ_FAST_DROP": switch})
        c["needs"]["changes"]["result"] = changes
        return c

    def test_ci_checks_skips_an_entry_whose_changes_failed(self):
        cond = value(job(self.wf, "ci-checks"), "if", 4)
        for event in EVENTS:
            for result in ("success", "failure"):
                for switch in self.SWITCH:
                    with self.subTest(event=event, changes=result, switch=switch):
                        want = not (event == "merge_group" and result == "failure"
                                    and str(switch).lower() != "off")
                        self.assertEqual(truthy(evaluate(cond, self.ctx(event, switch, result))), want)
        # A pull request whose changes failed still runs them: its author
        # sees every check that can fail before the next push.
        self.assertTrue(truthy(evaluate(cond, self.ctx("pull_request", None, "failure"))))

    def test_the_fork_step_comes_right_after_the_description(self):
        names = [l.strip()[len("- name: "):] for l in self.changes.splitlines() if l.startswith("      - name: ")]
        at = names.index(self.FORK_STEP)
        self.assertEqual(names[at - 1], "Read the pull request's description")
        self.assertEqual(names[at + 1], "Detect changes")
        block = step(self.changes, self.FORK_STEP)
        self.assertNotIn("continue-on-error", block)
        self.assertNotIn("${{", block.split("        run: |\n", 1)[1])
        cond = value(block, "if", 8)
        for event in EVENTS:
            for switch in self.SWITCH:
                with self.subTest(event=event, switch=switch):
                    want = event == "merge_group" and str(switch).lower() != "off"
                    self.assertEqual(truthy(evaluate(cond, self.ctx(event, switch))), want)

    def run_fork_step(self, head_repo="ROCm/FastFlowLM", ref=QUEUE_REF, gh_fails=False):
        with tempfile.TemporaryDirectory() as tmp:
            fake, log = Path(tmp) / "gh", Path(tmp) / "gh.log"
            fake.write_text(FAKE_GH, encoding="utf-8")
            fake.chmod(0o755)
            log.write_text("", encoding="utf-8")
            env = {**os.environ, "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}", "GH_LOG": str(log),
                   "GITHUB_REPOSITORY": "ROCm/FastFlowLM", "GH_TOKEN": "t", "QUEUE_REF": ref,
                   "PR_HEAD_REPO": head_repo, "GH_FAILS": "1" if gh_fails else ""}
            res = subprocess.run([BASH, "-e", "-c", self.script(step(self.changes, self.FORK_STEP))], env=env,
                                 capture_output=True, text=True, check=False)
            return res, log.read_text(encoding="utf-8").splitlines()

    @unittest.skipUnless(BASH and shutil.which("timeout"), "needs bash and timeout")
    def test_a_fork_s_entry_fails_with_npu_gate_s_words(self):
        gate = re.search(r'echo "::error::(pull request #\$\{pr\} is from a fork .*?)"\n',
                         job(self.wf, "npu-gate")).group(1)
        for head_repo, shown in (("someone/FastFlowLM", "someone/FastFlowLM"), ("", "deleted")):
            with self.subTest(head_repo=head_repo):
                res, asked = self.run_fork_step(head_repo)
                self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
                want = gate.replace("${pr}", "1432").replace("${head_repo:-deleted}", shown)
                self.assertTrue(want.endswith("."))
                self.assertIn(f"::error::{want[:-1]}; do not add it to the queue again.\n", res.stdout)
                self.assertEqual(asked, ["api repos/ROCm/FastFlowLM/pulls/1432 --jq .head.repo.full_name // \"\""])

    @unittest.skipUnless(BASH and shutil.which("timeout"), "needs bash and timeout")
    def test_it_fails_open(self):
        """A branch of this repository passes; what cannot be read only
        warns: npu-gate, which fails closed, decides then."""
        res, _ = self.run_fork_step()
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("Pull request #1432 is from a branch of this repository, not a fork", res.stdout)
        for name, kwargs in (("gh fails", {"gh_fails": True}),
                             ("no pull request in the ref", {"ref": "refs/heads/gh-readonly-queue/main/x"}),
                             ("not a queue ref", {"ref": "refs/heads/main"})):
            with self.subTest(name):
                res, _ = self.run_fork_step("someone/FastFlowLM", **kwargs)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIn("::warning title=Merge queue::", res.stdout)
                self.assertIn("npu-gate", res.stdout)
                self.assertNotIn("::error::", res.stdout)

    @unittest.skipUnless(BASH, "needs bash")
    def test_summary_still_fails_them(self):
        """The CI checks step: a queue entry whose changes failed fails
        there with a line of its own (ci_alert.py SUMMARY_NAMED reads it as
        a restatement of changes); every other non-success as before."""
        block = step(self.summary, "CI checks")
        for line in ("CI_CHECKS: ${{ needs.ci-checks.result }}", "CHANGES: ${{ needs.changes.result }}",
                     "EVENT: ${{ github.event_name }}"):
            self.assertIn(line, block)
        for checks, changes, event, rc, says in (
                ("skipped", "failure", "merge_group", 1, "::error::ci-checks did not run: the changes job failed"),
                ("skipped", "failure", "pull_request", 1, "::error::ci-checks did not pass (skipped)"),
                ("skipped", "success", "merge_group", 1, "::error::ci-checks did not pass (skipped)"),
                ("failure", "failure", "merge_group", 1, "::error::ci-checks did not pass (failure)"),
                ("cancelled", "success", "push", 1, "::error::ci-checks did not pass (cancelled)"),
                ("success", "failure", "merge_group", 0, "ci-checks: success")):
            with self.subTest(checks=checks, changes=changes, event=event):
                env = dict(os.environ, CI_CHECKS=checks, CHANGES=changes, EVENT=event)
                res = subprocess.run([BASH, "-e", "-c", self.script(block)], env=env, capture_output=True,
                                     text=True, check=False)
                self.assertEqual(res.returncode, rc, res.stdout + res.stderr)
                self.assertIn(says, res.stdout)
        # Dev-kit checks fails an entry whose changes failed, and Gate and
        # verdict one whose npu-gate failed (a fork's), as before.
        devkit = step(self.summary, "Dev-kit checks")
        self.assertIn('case "${CHANGES}" in success) ;; *) echo "::error::changes did not succeed', devkit)
        gate = step(self.summary, "Gate and verdict")
        self.assertIn('*) echo "::error::npu-gate did not succeed', gate)
        for name in ("Dev-kit checks", "Gate and verdict", "CI checks"):
            with self.subTest(step=name):
                ctx = self.ctx("merge_group", None, "failure")
                self.assertTrue(truthy(evaluate(value(step(self.summary, name), "if", 8), ctx)))

    # The jobs summary does not need: itself, carry-verdict (pull requests
    # only; nothing waits for it) and the two source builds, which it
    # waits for through their test jobs (test-lin-source-portable,
    # test-win-source).
    NOT_SUMMARY_NEEDS = {"summary", "carry-verdict", "build-lin-source-portable", "build-win-source"}

    def jobs(self) -> list:
        return re.findall(r"(?m)^  ([\w-]+):\n", self.wf.split("\njobs:\n", 1)[1])

    def needs(self, name: str) -> list:
        """A job's needs: needs: x, needs: [x, y] or a list under needs:."""
        block = job(self.wf, name)
        m = re.search(r"(?m)^    needs:(.*)$", block)
        if not m:
            return []
        if m.group(1).strip():
            return re.findall(r"[\w-]+", m.group(1))
        out = []
        for line in block[m.end() + 1:].split("\n"):
            item = re.fullmatch(r"      - ([\w-]+)", line)
            if not item:
                break
            out.append(item.group(1))
        return out

    def test_summary_keeps_its_needs(self):
        """The required check's meaning does not change: summary runs
        always() and needs every job but NOT_SUMMARY_NEEDS, Windows ones
        included, so it judges each job an entry runs. A new job is one
        more need of summary, or a change to what the required check means."""
        self.assertEqual(value(self.summary, "if", 4), "always()")
        self.assertEqual(sorted(self.needs("summary")), sorted(set(self.jobs()) - self.NOT_SUMMARY_NEEDS))
        self.assertIn("test-win-xrt", self.needs("summary"))
        self.assertEqual(self.wf.count("\n  summary:\n"), 1)
        self.assertNotRegex(self.wf, r"(?m)^    name: .*summary")

    def test_an_entry_s_run_ends_with_summary(self):
        """Every job a merge_group run can start is among summary's needs,
        directly or through another job's, so an entry's run has ended once
        summary, the check the queue merges on, has passed: the push of the
        queue's merge finds that run completed and leaves it alone, though
        its branch is gone (mq_sweep.py; test_mq_sweep.py
        test_a_merged_entry_s_run_is_left_alone). A job outside them must
        have an if: that a merge_group run reads as false."""
        graph = {name: self.needs(name) for name in self.jobs()}
        waited, todo = set(), ["summary"]
        while todo:
            for name in graph[todo.pop()]:
                if name not in waited:
                    waited.add(name)
                    todo.append(name)
        self.assertLessEqual(set(graph) - {"summary"} - waited, self.NOT_SUMMARY_NEEDS)
        outside = sorted(set(graph) - {"summary"} - waited)
        self.assertEqual(outside, ["carry-verdict"])
        for name in outside:
            cond = value(job(self.wf, name), "if", 4)
            for variables in ({}, {"CI_CARRY_VERDICT": "shadow"}, {"CI_CARRY_VERDICT": "off"}):
                with self.subTest(job=name, variables=variables):
                    self.assertIsNotNone(cond)
                    self.assertFalse(truthy(evaluate(cond, context("merge_group", variables=variables))))


class DevkitBuildCallers(unittest.TestCase):
    """A pull request's dev-kit build that stages something is
    devkit-engines' or devkit-xclbins': devkit-stage, and so every product
    build, waits for it. One that stages nothing is the -check caller's,
    which only summary waits for: a skipped devkit-stage still waits for its
    needs, so the product builds would wait for a build they never read."""

    CALLERS = ("devkit-engines", "devkit-engines-check", "devkit-engines-main",
               "devkit-xclbins", "devkit-xclbins-check", "devkit-xclbins-main")

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)

    def callers(self, event, **outputs):
        ctx = context(event, outputs=outputs)
        return {name for name in self.CALLERS if runs(self.wf, name, ctx)}

    def test_a_pull_request(self):
        both = "xclbin,dll,converter,pybind,launchlib"
        for outputs, want in (
            # The dev-kit CI or shared dev-kit code alone: every area built
            # to exercise it, nothing staged (#1520's run: product builds
            # 10 minutes late).
            ({"devkit-areas": both}, {"devkit-engines-check", "devkit-xclbins-check"}),
            # An engine's own code: its families' engines staged; a kernel
            # build beside it stages with them (changes.py cannot tell a
            # canary kernel build from a staged one here).
            ({"devkit-areas": both, "devkit-stage": "true", "devkit-families": "qwen3"},
             {"devkit-engines", "devkit-xclbins"}),
            # Kernel source alone: kernels staged, no engine (no family).
            ({"devkit-areas": both, "devkit-stage": "true"}, {"devkit-engines-check", "devkit-xclbins"}),
            ({"devkit-areas": "xclbin", "devkit-stage": "true"}, {"devkit-xclbins"}),
            # Nothing staged: the -check caller whatever the families say
            # (after a swap commit changes.py clears them too, keep_swap).
            ({"devkit-areas": "dll", "devkit-families": "qwen3"}, {"devkit-engines-check"}),
            ({"devkit-areas": "dll"}, {"devkit-engines-check"}),
            ({"devkit-areas": ""}, set()),
        ):
            with self.subTest(outputs=outputs):
                self.assertEqual(self.callers("pull_request", **outputs), want)

    def test_the_full_refresh_and_the_other_events(self):
        refresh = {"devkit-areas": "xclbin,dll", "devkit-full-refresh": "true"}
        self.assertEqual(self.callers("workflow_dispatch", **refresh), {"devkit-engines", "devkit-xclbins"})
        for event, want in (("push", {"devkit-engines-main", "devkit-xclbins-main"}),
                            ("schedule", {"devkit-engines-main", "devkit-xclbins-main"}),
                            ("merge_group", set())):
            with self.subTest(event=event):
                self.assertEqual(self.callers(event, **{"devkit-areas": "xclbin,dll"}), want)

    def test_only_the_staging_callers_hold_up_the_product_builds(self):
        self.assertEqual(value(job(self.wf, "devkit-stage"), "needs", 4),
                         "[changes, devkit-engines, devkit-xclbins]")
        for name in ("build-lin-xrt-portable", "build-lin-hrx-portable", "build-win-xrt", "build-win-hrx",
                     "build-win-source"):
            with self.subTest(job=name):
                self.assertEqual(value(job(self.wf, name), "needs", 4), "[changes, devkit-stage]")
        for name in ("devkit-engines-check", "devkit-xclbins-check"):
            with self.subTest(job=name):
                block = job(self.wf, name)
                self.assertEqual(value(block, "needs", 4), "changes")
                self.assertIsNone(re.search(rf"needs:.*\b{name}\b", self.wf.replace(block, "")
                                            .replace(job(self.wf, "summary"), "")))
        # summary waits for them and fails on them, as on the staging builds.
        summary = job(self.wf, "summary")
        checks = step(summary, "Dev-kit checks")
        for name, var in (("devkit-engines-check", "DEVKIT_ENGINES_CHECK"),
                          ("devkit-xclbins-check", "DEVKIT_XCLBINS_CHECK")):
            with self.subTest(job=name):
                self.assertRegex(summary, rf"\n      - {name}\n")
                self.assertIn(f"{var}: ${{{{ needs.{name}.result }}}}", checks)
                self.assertIn(f'case "${{{var}}}" in success|skipped) ;; *) echo "::error::{name} did not pass"; '
                              "rc=1 ;; esac", checks)

    def test_the_check_callers_build_what_the_staging_ones_would(self):
        staging, check = job(self.wf, "devkit-engines"), job(self.wf, "devkit-engines-check")
        self.assertIn("needs.changes.outputs.devkit-engines || 'all'", staging)
        self.assertIn("engines: ${{ needs.changes.outputs.devkit-engines || 'all' }}", check)
        self.assertIn("runtimes: ${{ needs.changes.outputs.devkit-runtimes || 'xrt,hrx' }}", check)
        staging, check = job(self.wf, "devkit-xclbins"), job(self.wf, "devkit-xclbins-check")
        for line in ("mode: changed", "base: ${{ github.event.pull_request.base.sha }}",
                     "head: ${{ github.event.pull_request.head.sha }}"):
            self.assertIn(line, check)
        self.assertIn("mode: ${{ github.event_name == 'pull_request' && 'changed' || 'assigned' }}", staging)


class PushToMain(unittest.TestCase):
    """A push to main the queue tested runs no NPU test, whatever CI_MQ_LIVE
    says, and its summary names the merge_group run that tested it;
    CI_PUSH_RETEST "true" re-tests it, the rollback. Any other push, and
    every other event, as before."""

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)

    def test_every_other_push_and_event_runs_as_before(self):
        for event in ("pull_request", "push", "push-tag", "schedule", "workflow_dispatch"):
            for live in LIVE_VALUES:
                for tested in ("", "true"):
                    if event == "push" and tested == "true":
                        continue  # the queue-tested push, below
                    ctx = context(event, live, outputs={"mq-tested": tested})
                    for name in SELF_HOSTED:
                        with self.subTest(event=event, live=live, tested=tested, job=name):
                            self.assertTrue(runs(self.wf, name, ctx))

    def test_a_queued_push_runs_no_npu_test(self):
        for live in LIVE_VALUES:
            for name in SELF_HOSTED + ("install-lin-xrt-deb", "install-lin-hrx-deb", "install-win-msi"):
                with self.subTest(job=name, live=live):
                    # Test Windows HIPEP's matrix on such a push is what the
                    # queue left out ("Pick HIPEP machines" --queue-tested): usually none.
                    ctx = context("push", live, outputs={"mq-tested": "true", "install-tests": "true",
                                                         "hipep-machines": "[]"})
                    self.assertFalse(runs(self.wf, name, ctx))
        # A kind the queue left out for size (the Halo, for gpt-oss): HIPEP runs it.
        ctx = context("push", outputs={"mq-tested": "true", "hipep-machines": '[{"id": "stx-halo"}]'})
        self.assertTrue(runs(self.wf, "test-win-hipep", ctx))
        for name in SELF_HOSTED:
            with self.subTest(job=name, why="bypass"):
                # Not tested by the queue (a bypass, or no answer): as before.
                self.assertTrue(runs(self.wf, name, context("push", outputs={"mq-tested": ""})))
            for event in ("push-tag", "schedule", "workflow_dispatch", "pull_request", "merge_group"):
                with self.subTest(job=name, event=event):
                    ctx = context(event, "true", outputs={"mq-tested": "true"})
                    self.assertTrue(runs(self.wf, name, ctx))

    def test_a_bypass_push_runs_every_variant(self):
        """A push the queue did not test runs every NPU test job (but for
        the Windows ones it carries from its pull request's run, changes
        win-carried-*: test_push_carry.py) with the variant cases on every
        variant, whatever CI_MQ_LIVE says: the workflow env the npu-test
        action reads is false on any push, so none of them narrows the pr
        tier as a pull request's or a merge queue entry's job does. A
        queue-tested push that CI_PUSH_RETEST re-tests runs them all too."""
        source = re.search(r"^env:\n  CI_MQ_LIVE: (.*)$", self.wf, re.M).group(1)
        for live in LIVE_VALUES:
            for tested, retest in (("", None), ("true", "true")):
                ctx = context("push", live, outputs={"mq-tested": tested},
                              variables={} if retest is None else {"CI_PUSH_RETEST": retest})
                with self.subTest(live=live, tested=tested):
                    self.assertEqual(text(evaluate(source, ctx)), "false")
                for name in SELF_HOSTED:
                    with self.subTest(live=live, tested=tested, job=name):
                        self.assertTrue(runs(self.wf, name, ctx))

    def test_the_retest_switch(self):
        """CI_PUSH_RETEST "true" (the old path) re-tests a queue-tested push;
        anything else skips it. Each job's rule reads it, not CI_MQ_LIVE."""
        others = tuple(n for n in SELF_HOSTED if n != "test-win-hipep")
        for setting, want in (("true", True), ("false", False), ("", False), (None, False)):
            variables = {} if setting is None else {"CI_PUSH_RETEST": setting}
            for name in others + ("install-lin-xrt-deb", "install-lin-hrx-deb", "install-win-msi"):
                with self.subTest(setting=setting, job=name):
                    ctx = context("push", outputs={"mq-tested": "true", "install-tests": "true"},
                                  variables=variables)
                    self.assertEqual(runs(self.wf, name, ctx), want)
        for name in others + ("install-lin-xrt-deb", "install-lin-hrx-deb", "install-win-msi"):
            with self.subTest(job=name):
                cond = value(job(self.wf, name), "if", 4)
                # The three Linux NPU test jobs also run a pinned push
                # (PinnedPush below).
                term = ("(vars.CI_PUSH_RETEST == 'true' || needs.changes.outputs.mq-tested != 'true' "
                        "|| needs.changes.outputs.mq-pinned == 'true')" if name in PINNED_LINUX else
                        "(vars.CI_PUSH_RETEST == 'true' || needs.changes.outputs.mq-tested != 'true')")
                self.assertIn(term, cond)
                self.assertNotIn("CI_MQ_LIVE", cond)
        # Test Windows HIPEP leaves it to its matrix: "Pick HIPEP machines"
        # passes --queue-tested exactly when the other jobs skip the push.
        cond = value(job(self.wf, "test-win-hipep"), "if", 4)
        self.assertNotIn("mq-tested", cond)
        self.assertIn("(needs.changes.outputs.hipep-machines != '[]')", cond)
        pick = step(job(self.wf, "changes"), "Pick HIPEP machines")
        source = value(pick, "QUEUE_TESTED", 10)
        self.assertIn('if [ "${QUEUE_TESTED}" = "true" ]; then mq=(--queue-tested); fi', pick)
        for event in EVENTS:
            for tested in ("", "true"):
                for setting in (None, "", "false", "true"):
                    with self.subTest(event=event, tested=tested, setting=setting):
                        ctx = context(event, variables={} if setting is None else {"CI_PUSH_RETEST": setting})
                        ctx["steps"] = {"provenance": {"outputs": {"tested": tested}}}
                        want = event == "push" and tested == "true" and setting != "true"
                        self.assertEqual(truthy(evaluate(source, ctx)), want)

    def test_the_builds_still_run_on_a_queued_push(self):
        ctx = context("push", outputs={"mq-tested": "true"})
        for name in ("build-lin-xrt-portable", "build-lin-hrx-portable", "build-win-xrt", "build-win-hrx"):
            with self.subTest(job=name):
                self.assertTrue(runs(self.wf, name, ctx))

    def test_the_provenance_output(self):
        changes = job(self.wf, "changes")
        self.assertIn("mq-tested: ${{ steps.provenance.outputs.tested }}", changes)
        self.assertIn("mq-run: ${{ steps.provenance.outputs.run }}", changes)
        cond = value(step(changes, "Merge queue provenance"), "if", 8)
        for event in EVENTS:
            with self.subTest(event=event):
                self.assertEqual(truthy(evaluate(cond, context(event))), event == "push")

    @unittest.skipUnless(BASH, "needs bash")
    def test_the_provenance_script(self):
        block = step(job(self.wf, "changes"), "Merge queue provenance")
        script = "\n".join(line[10:] for line in block.split("        run: |\n", 1)[1].splitlines())
        # The one rule (shared with ci_alert.py bypass_entry): queue-tested
        # iff a merge_group run with exactly the pushed SHA has a summary job
        # that concluded success. The fake gh prints what each query's --jq
        # would: the runs' ids, then per run the id of a passed summary job
        # (empty when summary failed or is missing). None: the call fails.
        # A tested push also names the run whose summary passed (run, which
        # summary's "Queue-tested push" names). Of the bypasses, only one with
        # no merge_group run listed at all says bypass=true, the one the
        # carried push acts on (test_push_carry.py): not one whose run
        # failed, nor an answer the API did not give.
        bypass, unknown = "bypass", "unknown"
        for name, queue, runs, jobs, want, warns in (
                ("no queue (today)", "false", "11", {"11": "7"}, {}, None),
                ("rules unreadable", None, "11", {"11": "7"}, {}, unknown),
                ("summary passed", "true", "11", {"11": "7"}, {"tested": "true", "run": "11"}, None),
                ("summary failed, run failed or passed", "true", "11", {"11": ""}, {}, bypass),
                ("no merge_group run on the sha", "true", "", {}, {"bypass": "true"}, bypass),
                ("runs unreadable", "true", None, {}, {}, bypass),
                ("jobs unreadable", "true", "11", {"11": None}, {}, bypass),
                ("an earlier run failed, a later one passed", "true", "11\n12", {"11": "", "12": "7"},
                 {"tested": "true", "run": "12"}, None)):
            with self.subTest(name), TempOutput() as out:
                fake = out.parent / "gh"
                lines = ["#!/usr/bin/env bash", 'case "$2" in']
                lines.append("  */rules/branches/main) "
                             + ("exit 1 ;;" if queue is None else f"echo '{queue}' ;;"))
                lines.append('  */actions/workflows/build-and-test.yml/runs\\?*event=merge_group*'
                             'head_sha=${GITHUB_SHA}*) '
                             + ("exit 1 ;;" if runs is None else f"printf '%s' '{runs}' ;;"))
                for run_id, passed in jobs.items():
                    lines.append(f"  */actions/runs/{run_id}/jobs*) "
                                 + ("exit 1 ;;" if passed is None else f"printf '%s' '{passed}' ;;"))
                lines += ["  *) exit 2 ;;", "esac", ""]
                fake.write_bytes("\n".join(lines).encode())
                fake.chmod(0o755)
                env = dict(os.environ, GITHUB_OUTPUT=str(out), GITHUB_SHA="d" * 40,
                           GITHUB_REPOSITORY="ROCm/FastFlowLM", GH_TOKEN="token",
                           PATH=str(out.parent) + os.pathsep + os.environ["PATH"])
                res = subprocess.run([BASH, "-e", "-c", script], env=env, capture_output=True, text=True,
                                     check=False)
                self.assertEqual(res.returncode, 0, res.stderr)
                values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
                self.assertEqual(values, want)
                self.assertEqual("::warning title=Merge queue bypass::merge queue bypass" in res.stdout,
                                 warns == bypass, res.stdout)
                self.assertEqual("::warning title=Merge queue provenance::" in res.stdout, warns == unknown,
                                 res.stdout)
                # The warning names the carried push only where it may act.
                self.assertEqual("this push runs the NPU tests, but for any Windows one the step Carried push "
                                 "carries\n" in res.stdout, "bypass" in want, res.stdout)
                if warns == bypass and "bypass" not in want:
                    self.assertIn("); this push runs the NPU tests\n", res.stdout)

    def test_the_provenance_rule(self):
        """Exact SHA, the summary job's conclusion; no whole-run status."""
        script = step(job(self.wf, "changes"), "Merge queue provenance")
        self.assertNotIn("status=success", script)
        self.assertIn("head_sha=${GITHUB_SHA}", script)
        self.assertIn('select(.head_sha == \\"${GITHUB_SHA}\\")', script)
        self.assertIn('select(.name == "summary" and .conclusion == "success")', script)

    def test_summary_names_the_queue_run(self):
        """summary's "Queue-tested push" step runs on a push to main the
        queue tested, and only there, with the run changes found, the switch
        as the NPU test jobs read it, and what decided what the push ran:
        changes run and Test Windows HIPEP's result."""
        block = step(job(self.wf, "summary"), "Queue-tested push")
        cond = value(block, "if", 8)
        for event in EVENTS:
            for tested in ("", "true"):
                with self.subTest(event=event, tested=tested):
                    ctx = context(event, outputs={"mq-tested": tested, "mq-run": "11"})
                    self.assertEqual(truthy(evaluate(cond, ctx)), event == "push" and tested == "true")
        # changes failed after the provenance step: the jobs were skipped for that.
        ctx = context("push", outputs={"mq-tested": "true", "mq-run": "11"})
        ctx["needs"]["changes"]["result"] = "failure"
        self.assertFalse(truthy(evaluate(cond, ctx)))
        ctx = context("push", outputs={"mq-tested": "true", "mq-run": "11",
                                       "hipep-machines": '[{"id": "stx-halo"}]'})
        self.assertEqual(text(render(value(block, "MQ_RUN", 10), ctx)), "11")
        self.assertEqual(text(render(value(block, "HIPEP", 10), ctx)), '[{"id": "stx-halo"}]')
        # A kind in the matrix is no job that ran: Test Windows HIPEP also
        # needs changes hipep and Windows XRT's package, and a newer push
        # cancels it. summary waits for it, so its result is final here.
        self.assertIn("\n      - test-win-hipep\n", job(self.wf, "summary"))
        for built in ("true", "false"):
            for result in ("success", "failure", "cancelled", "skipped"):
                with self.subTest(run=built, result=result):
                    ctx = context("push", outputs={"mq-tested": "true", "run": built})
                    ctx["needs"]["test-win-hipep"] = {"result": result, "outputs": {}}
                    self.assertEqual(text(render(value(block, "RUN", 10), ctx)), built)
                    self.assertEqual(text(render(value(block, "HIPEP_RESULT", 10), ctx)), result)
        for setting in (None, "", "false", "true"):
            with self.subTest(setting=setting):
                ctx = context("push", outputs={"mq-tested": "true"},
                              variables={} if setting is None else {"CI_PUSH_RETEST": setting})
                self.assertEqual(text(render(value(block, "RETEST", 10), ctx)), text(setting == "true"))
        # Not a check: a push to main is not judged, and the note never fails it.
        self.assertNotIn("exit 1", block)
        self.assertNotIn("::error", block)

    @unittest.skipUnless(BASH and shutil.which("jq"), "needs bash and jq")
    def test_the_summary_note_of_a_pinned_push(self):
        """A push that merged a pull request with a Test models line (changes
        mq-pinned) ran its Linux NPU test jobs: the note names those that
        ran, with their results; as before when none did (a newer push
        cancelled them before a runner took them is still a result)."""
        block = step(job(self.wf, "summary"), "Queue-tested push")
        ctx = context("push", outputs={"mq-tested": "true", "mq-pinned": "true"})
        for name, result in (("test-lin-xrt-portable", "success"), ("test-lin-hrx-portable", "failure"),
                             ("test-lin-source-portable", "skipped")):
            ctx["needs"][name] = {"result": result, "outputs": {}}
        linux = text(render(value(block, "LINUX", 10), ctx))
        self.assertEqual(text(render(value(block, "PINNED", 10), ctx)), "true")
        script = "\n".join(line[10:] for line in block.split("        run: |\n", 1)[1].splitlines())
        for pinned, given, want, unwanted in (
                ("true", linux, "A pull request it merged has a Test models line, so this push ran its builds and "
                 "its Linux NPU test jobs, the whole pr tier (Test Linux XRT portable (success), Test Linux HRX "
                 "portable (failure); \"Queue-merged Test models lines\"), and none of its Windows ones (that run's "
                 "summary has their reports). CI_PUSH_RETEST", "none of its NPU test jobs"),
                ("true", "Test_Linux_XRT_portable=skipped Test_Linux_HRX_portable=skipped "
                 "Test_Linux_models-from-source_portable=skipped", "none of its NPU test jobs", "Test models line"),
                ("false", linux, "none of its NPU test jobs", "Test models line")):
            with self.subTest(pinned=pinned, linux=given), TempOutput() as summary:
                env = dict(os.environ, MQ_RUN="11", RETEST="false", RUN="true", HIPEP="[]", HIPEP_RESULT="skipped",
                           PINNED=pinned, LINUX=given, GITHUB_SHA="d" * 40, GITHUB_SERVER_URL="https://github.com",
                           GITHUB_REPOSITORY="ROCm/FastFlowLM", GITHUB_STEP_SUMMARY=str(summary))
                res = subprocess.run([BASH, "-e", "-o", "pipefail", "-c", script], env=env, capture_output=True,
                                     text=True, check=False)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(want, res.stdout)
                self.assertNotIn(unwanted, res.stdout)

    @unittest.skipUnless(BASH and shutil.which("jq"), "needs bash and jq")
    def test_the_summary_note(self):
        """The note, as a notice and in the job summary: the merge_group run
        and its link, what the push skipped (or re-ran under CI_PUSH_RETEST),
        and the HIPEP kinds it still ran, only when Test Windows HIPEP did
        not skip; no build and no NPU test when its change selects none.
        That run may have tested nothing (main's copy judged its change CI
        or NPU test code only), so the note sends the reader to its summary,
        not to its reports alone."""
        block = step(job(self.wf, "summary"), "Queue-tested push")
        script = "\n".join(line[10:] for line in block.split("        run: |\n", 1)[1].splitlines())
        run = "merge_group run 11 (https://github.com/ROCm/FastFlowLM/actions/runs/11) has it as its head"
        skipped = ("This push ran its builds and none of its NPU test jobs (that run's summary has their reports, "
                   "or says why it needed none)")
        left_out = " Test Windows HIPEP on stx-halo, a kind of machine the queue left out"
        retest = 'CI_PUSH_RETEST "true" (a repository variable) re-tests such a push.'
        nothing = ('This push built no package and ran no NPU test job: its change selects none '
                   '(changes run is "false").')
        halo = json.dumps([{"id": "stx-halo", "runs-on": ["self-hosted", "windows", "x64", "oga-hipep"]}])
        for name, built, retested, hipep, result, want, unwanted in (
                ("skipped", "true", "false", "[]", "skipped", (skipped + ". " + retest,), ("HIPEP", "again")),
                ("no HIPEP answer", "true", "false", "", "skipped", (skipped + ". " + retest,), ("HIPEP",)),
                ("not JSON", "true", "false", "{", "skipped", (skipped + ". " + retest,), ("HIPEP",)),
                ("a kind the queue left out", "true", "false", halo, "success",
                 (skipped + " but" + left_out + ". " + retest,), ("again", "cancelled")),
                ("that kind failed", "true", "false", halo, "failure",
                 (skipped + " but" + left_out + ". " + retest,), ("cancelled",)),
                # Picked, but the job skipped: changes hipep "false", or
                # Windows XRT's package failed to build.
                ("that kind skipped", "true", "false", halo, "skipped", (skipped + ". " + retest,), ("HIPEP",)),
                # A newer push to main cancelled it (its concurrency group).
                ("that kind cancelled", "true", "false", halo, "cancelled",
                 (skipped + ";" + left_out + ", was cancelled. " + retest,), (" but ",)),
                ("re-tested", "true", "true", halo, "success",
                 ('CI_PUSH_RETEST is "true", so this push ran its NPU test jobs again.',),
                 ("none of its", "HIPEP")),
                # Documentation, CI no build uses or the dev kit alone
                # (changes run "false"): no package build and no NPU test
                # job, whatever the switch says.
                ("no build selected", "false", "false", "[]", "skipped", (nothing,),
                 ("builds", "reports", "HIPEP", "CI_PUSH_RETEST")),
                ("no build selected, re-tested", "false", "true", halo, "skipped", (nothing,),
                 ("builds", "again", "HIPEP", "CI_PUSH_RETEST"))):
            with self.subTest(name), TempOutput() as summary:
                env = dict(os.environ, MQ_RUN="11", RETEST=retested, RUN=built, HIPEP=hipep, HIPEP_RESULT=result,
                           GITHUB_SHA="d" * 40, GITHUB_SERVER_URL="https://github.com",
                           GITHUB_REPOSITORY="ROCm/FastFlowLM", GITHUB_STEP_SUMMARY=str(summary))
                res = subprocess.run([BASH, "-e", "-o", "pipefail", "-c", script], env=env, capture_output=True,
                                     text=True, check=False)
                self.assertEqual(res.returncode, 0, res.stderr)
                notices = [line for line in res.stdout.splitlines()
                           if line.startswith("::notice title=Queue-tested push::")]
                self.assertEqual(len(notices), 1, res.stdout)
                note = summary.read_text(encoding="utf-8")
                self.assertTrue(note.startswith("> [!NOTE]\n> The merge queue tested " + "d" * 40 + ": "), note)
                self.assertEqual(note.count("\n"), 2, note)
                for shown in (notices[0], note):
                    self.assertIn(run + " and its summary passed.", shown)
                    for words in want:
                        self.assertIn(words, shown)
                    for words in unwanted:
                        self.assertNotIn(words, shown)


# The Linux NPU test jobs a pinned queue-tested push runs (changes mq-pinned:
# the merge queue's scope, "Queue-merged Test models lines").
PINNED_LINUX = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-lin-source-portable")


class PinnedPush(unittest.TestCase):
    """A push the merge queue tested that merged a pull request with a Test
    models line (changes mq-pinned "true") runs the three Linux NPU test
    jobs, the whole pr tier, while every other self-hosted test job skips
    it as any queue-tested push; CI_PUSH_RETEST "true" runs them all, and
    nothing changes on another event. The step that decides runs only on
    such a push while CI_MQ_SCOPE is not "pr" (test_push_carry.py
    PinnedStep runs its script), and its output fails open."""

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)
        cls.changes = job(cls.wf, "changes")

    def test_the_jobs(self):
        for live in LIVE_VALUES:
            for pinned in ("true", "false", ""):
                for retest in (None, "true"):
                    ctx = context("push", live, outputs={"mq-tested": "true", "mq-pinned": pinned,
                                                         "hipep-machines": "[]"},
                                  variables={} if retest is None else {"CI_PUSH_RETEST": retest})
                    for name in SELF_HOSTED:
                        with self.subTest(live=live, pinned=pinned, retest=retest, job=name):
                            want = retest == "true" and name != "test-win-hipep" or (
                                pinned == "true" and name in PINNED_LINUX)
                            self.assertEqual(runs(self.wf, name, ctx), want)
        # Every other event as before, whatever the output says.
        for event in ("pull_request", "merge_group", "schedule", "workflow_dispatch", "push-tag"):
            for name in PINNED_LINUX:
                with self.subTest(event=event, job=name):
                    ctx = context(event, outputs={"mq-tested": "true", "mq-pinned": "true"})
                    self.assertTrue(runs(self.wf, name, ctx))

    def test_the_output_fails_open(self):
        expr = value(self.changes, "mq-pinned", 6)
        for outcome, said, want in (("skipped", "", "false"), ("success", "false", "false"),
                                    ("success", "true", "true"), ("failure", "", "true"),
                                    ("failure", "false", "false"), ("cancelled", "", "true")):
            with self.subTest(outcome=outcome, said=said):
                ctx = context("push")
                ctx["steps"] = {"mq-pinned": {"outcome": outcome, "outputs": {"pinned": said}}}
                self.assertEqual(text(render(expr, ctx)), want)

    def test_when_the_step_runs(self):
        """On a queue-tested push to main that builds and tests something
        (detect run: a documentation push's Linux jobs skip with their
        builds, so it would only say they run), while CI_MQ_SCOPE is not
        pr and CI_PUSH_RETEST not true."""
        block = step(self.changes, "Queue-merged Test models lines")
        cond = value(block, "if", 8)
        for event in EVENTS:
            for tested in ("", "true"):
                for scope in (None, "", "chat", "pr", "PR"):
                    for retest in (None, "true", "false"):
                        for run in ("true", "false", ""):
                            with self.subTest(event=event, tested=tested, scope=scope, retest=retest, run=run):
                                variables = {k: v for k, v in (("CI_MQ_SCOPE", scope), ("CI_PUSH_RETEST", retest))
                                             if v is not None}
                                ctx = context(event, variables=variables)
                                ctx["steps"] = {"provenance": {"outputs": {"tested": tested}},
                                                "detect": {"outputs": {"run": run}}}
                                want = (event == "push" and tested == "true" and (scope or "").lower() != "pr"
                                        and retest != "true" and run == "true")
                                self.assertEqual(truthy(evaluate(cond, ctx)), want)
        self.assertEqual(value(block, "continue-on-error", 8), "true")
        self.assertEqual(value(block, "timeout-minutes", 8), "3")
        self.assertIn("        id: mq-pinned\n", block)
        upload = step(self.changes, "Upload the queue-merged Test models lines")
        self.assertIn("          name: mq-pinned\n", upload)
        self.assertIn("path: ${{ runner.temp }}/mq-pinned/report.json", upload)
        self.assertIn('--report "${RUNNER_TEMP}/mq-pinned/report.json"', block)
        self.assertEqual(value(upload, "continue-on-error", 8), "true")


LINUX_NPU = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-lin-source-portable",
             "test-lin-extension-xrt", "test-lin-extension-hrx")
WINDOWS_NPU = ("test-win-xrt", "test-win-hrx", "test-win-source", "test-win-extension-xrt",
               "test-win-extension-hrx")


def runner_labels(workflow: str, name: str, ctx: dict) -> list:
    """A job's runs-on list, its expressions evaluated."""
    flow = value(job(workflow, name), "runs-on", 4)
    items = re.findall(r'"[^"]*"|[^,\[\]\s]+', flow.strip("[]"))
    return [text(render(item.strip('"'), ctx)) for item in items]


class ReservedRunners(unittest.TestCase):
    """CI_MQ_RUNNER_LABEL: a merge queue entry's Linux and Windows NPU jobs
    ask for it instead of sweep; nothing else changes, and while it is unset
    nothing asks for a label the runners lack."""

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)

    def test_labels(self):
        for names, system in ((LINUX_NPU, "linux"), (WINDOWS_NPU, "windows")):
            for name in names:
                for event in EVENTS:
                    for label in (None, "", "ci-mq"):
                        ctx = context(event, variables={} if label is None else {"CI_MQ_RUNNER_LABEL": label})
                        want = "ci-mq" if event == "merge_group" and label == "ci-mq" else "sweep"
                        with self.subTest(job=name, event=event, label=label):
                            self.assertEqual(runner_labels(self.wf, name, ctx),
                                             ["self-hosted", system, "x64", "npu", want])

    def test_the_others_keep_their_runners(self):
        for name in ("install-lin-xrt-deb", "install-lin-hrx-deb", "install-win-msi"):
            with self.subTest(job=name):
                self.assertNotIn("CI_MQ_RUNNER_LABEL", value(job(self.wf, name), "runs-on", 4))
        # HIPEP's runners come from .github/hipep-machines.json: the shared
        # oga-hipep ones, which no reserved runner is.
        self.assertEqual(value(job(self.wf, "test-win-hipep"), "runs-on", 4), "${{ matrix.runs-on }}")
        self.assertEqual(self.wf.count("vars.CI_MQ_RUNNER_LABEL"), len(LINUX_NPU) + len(WINDOWS_NPU))


class Registry(unittest.TestCase):
    """The manifest says what CI_MQ_LIVE, CI_PUSH_RETEST and CI_MQ_JUDGE
    do, and that CI_MQ_RUNNER_LABEL is a setting, not a dual path
    (test_switches.py checks the rest)."""

    def test_entries(self):
        data = ci_select.Manifest.load(REPO / ci_select.MANIFEST).data
        live = data["switches"]["CI_MQ_LIVE"]
        self.assertEqual((live["default"], live["legacy"]), ("false", "false"))
        for words in ("variant cases on the primary", "and so does its merge_group run",
                      "today's coverage", "Only a pull request and a merge_group run read it", "a bypass",
                      "CI_PUSH_RETEST", "CI_MQ_JUDGE"):
            self.assertIn(words, live["note"])
        # Unset skips a queue-tested push; "true", the old path, re-tests it.
        retest = data["switches"]["CI_PUSH_RETEST"]
        self.assertEqual((retest["default"], retest["legacy"]), ("false", "true"))
        for words in ("mq-tested", "runs no NPU test job", "bypass push"):
            self.assertIn(words, retest["note"])
        # Unset or "on" judges a merge queue entry; "off", the old path,
        # judges none (every entry runs its pull request's selection).
        judge = data["switches"]["CI_MQ_JUDGE"]
        self.assertEqual((judge["values"], judge["default"], judge["legacy"]), (["off", "on"], "on", "off"))
        for words in ("--queue-judge", "NPU test code", "still queue-tested", "off: no merge_group run is judged"):
            self.assertIn(words, judge["note"])
        self.assertIn("CI_MQ_JUDGE", data["switches"]["CI_ONLY_NPU"]["note"])
        self.assertIn("CI_MQ_RUNNER_LABEL", data["variables"])
        self.assertNotIn("CI_MQ_RUNNER_LABEL", data["switches"])


# ---------------------------------------------------------------------------
# What a release grants the workflows it calls.

LEVEL = {"none": 0, "read": 1, "write": 2}


def permissions(block: str, indent: int) -> dict | None:
    """A permissions: map at an indent ({} for permissions: {}), or None
    when the block has none. read-all and write-all are not used here."""
    pad = " " * indent
    m = re.search(rf"^{pad}permissions:[ ]?(.*)$", block, re.M)
    if not m:
        return None
    inline = m.group(1).split("#", 1)[0].strip()
    if inline:
        if inline != "{}":
            raise ValueError(f"permissions: {inline} is not handled")
        return {}
    perms = {}
    for line in block[m.end() + 1:].split("\n"):
        if line.strip().startswith("#"):
            continue
        hit = re.match(rf"^{pad}  ([\w-]+):\s*(\w+)", line)
        if not hit:
            break
        perms[hit.group(1)] = hit.group(2)
    return perms


def jobs(workflow: str) -> dict:
    """Each job's text, by name."""
    body = workflow.split("\njobs:\n", 1)[1]
    names = re.findall(r"^  ([\w-]+):\n", body, re.M)
    return {name: job(body, name) for name in names}


def over_grant(path: Path, grant: dict, trail: str = "") -> list:
    """Every job in path (and in the workflows its jobs call) whose
    permissions ask for more than grant: GitHub checks them all, skipped
    or not, before a calling run starts."""
    text = read(path)
    top = permissions(text, 0)
    found = []
    for name, block in jobs(text).items():
        own = permissions(block, 4)
        asked = own if own is not None else top
        where = f"{trail}{path.name}:{name}"
        for scope, level in (asked or {}).items():
            if LEVEL[level] > LEVEL[grant.get(scope, "none")]:
                found.append(f"{where} asks for {scope}: {level}")
        called = value(block, "uses", 4)
        if called and called.startswith("./.github/workflows/"):
            found += over_grant(REPO / called[2:], asked if asked is not None else grant, where + " -> ")
    return found


class ReleaseGrant(unittest.TestCase):
    """release.yml calls build-and-test.yml with a grant of its own; a job
    anywhere below it that asks for more fails every release at startup,
    skipped or not (npu-gate's pull-requests: read did)."""

    def test_nested_jobs_within_the_grant(self):
        release = read(REPO / ".github/workflows/release.yml")
        callers = {name: block for name, block in jobs(release).items()
                   if (value(block, "uses", 4) or "").startswith("./.github/workflows/")}
        self.assertIn("build-and-test", callers)
        for name, block in callers.items():
            with self.subTest(name):
                grant = permissions(block, 4)
                self.assertIsNotNone(grant)
                self.assertEqual(over_grant(REPO / value(block, "uses", 4)[2:], grant), [])

    def test_the_check_sees_an_over_ask(self):
        build = read(WORKFLOW)
        self.assertIn("pull-requests: read", jobs(build)["npu-gate"])
        grant = {"contents": "read", "packages": "read", "actions": "read"}
        self.assertIn("build-and-test.yml:npu-gate asks for pull-requests: read",
                      over_grant(WORKFLOW, grant))


class TempOutput:
    """A temporary $GITHUB_OUTPUT file."""

    def __enter__(self) -> Path:
        self.dir = tempfile.TemporaryDirectory()
        path = Path(self.dir.name) / "out"
        path.write_text("", encoding="utf-8")
        return path

    def __exit__(self, *exc):
        self.dir.cleanup()


class HipepSmokeWiring(unittest.TestCase):
    """Test Windows HIPEP runs changes.py's smoke models, the smoke model's
    core cases alone when it stands in for shared code."""

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)

    def test_changes_outputs_and_the_job(self):
        changes_job = job(self.wf, "changes")
        for out in ("hipep-smoke", "hipep-core-only"):
            with self.subTest(output=out):
                self.assertIn(f"      {out}: ${{{{ steps.packaging.outputs.weekly != 'true' && "
                              f"steps.detect.outputs.{out} || '' }}}}\n", changes_job)
        hipep = job(self.wf, "test-win-hipep")
        # A Test models line's oga-hipep models instead, and every case of
        # theirs (test_models_line.py Workflow).
        self.assertIn("          models: ${{ needs.changes.outputs.test-models-hipep || needs.changes.outputs.hipep-smoke "
                      "|| inputs.models }}\n", hipep)
        self.assertIn("          core-only-models: ${{ needs.changes.outputs.test-models-list == '' && "
                      "needs.changes.outputs.hipep-core-only || '' }}\n", hipep)
        detect = read(REPO / ".github/actions/detect-changes/action.yml")
        self.assertIn("    value: ${{ steps.changes.outputs.hipep_core_only }}\n", detect)
        action = read(REPO / ".github/actions/npu-test/action.yml")
        self.assertIn("\n  core-only-models:\n", action)
        self.assertEqual(action.count("CORE_ONLY_MODELS: ${{ inputs.core-only-models }}"), 2)
        self.assertIn('[ -n "${CORE_ONLY_MODELS}" ] && args+=(--core-only-models "${CORE_ONLY_MODELS}")', action)
        self.assertIn('if ($env:CORE_ONLY_MODELS) { $cmdArgs += "--core-only-models=$env:CORE_ONLY_MODELS" }',
                      action)


class TestJobParts(unittest.TestCase):
    """Each portable test job runs as two jobs: chat, and the rest of the
    suites; the HRX ones on the HRX suites."""

    # job id -> (name, label, the changes output its suites come from)
    JOBS = {"test-lin-xrt-portable": ("Test Linux XRT portable", "linux-xrt-portable", "suites"),
            "test-win-xrt": ("Test Windows XRT", "windows-xrt", "suites"),
            "test-lin-hrx-portable": ("Test Linux HRX portable", "linux-hrx-portable", "hrx-suites"),
            "test-win-hrx": ("Test Windows HRX", "windows-hrx", "hrx-suites")}
    # The output that, when set, replaces a job's suites output (the NPU
    # scope's narrower set, test_npu_scope.py HrxRest, and the merge queue's
    # scope's, QueueScope): the same selection through it must run the same
    # parts.
    NARROWED = {"test-win-xrt": "win-xrt-suites", "test-lin-xrt-portable": "lin-xrt-suites"}

    @classmethod
    def feeds(cls, jid: str, output: str, suites: str, staged: bool) -> list:
        """The changes outputs that select suites for a job: through its
        own output, and through the one that replaces it."""
        own = {output: "none" if staged else suites}
        if jid not in cls.NARROWED:
            return [own]
        return [own, {output: "none" if staged else "all", cls.NARROWED[jid]: "" if staged else suites}]

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)

    def test_the_matrix_and_names(self):
        for jid, (name, label, _) in self.JOBS.items():
            with self.subTest(job=jid):
                block = job(self.wf, jid)
                self.assertIn("      matrix:\n        part: [chat, rest]\n", block)
                self.assertIn(f"    name: {name}${{{{ matrix.part == 'chat' && ' (chat)' || '' }}}}\n", block)
                self.assertIn(f"label: ${{{{ matrix.part == 'chat' && '{label}-chat' || '{label}' }}}}", block)
                self.assertIn("part: ${{ matrix.part }}", block)
                # Each part keeps a concurrency group of its own, on a push too.
                self.assertIn(f"format('npu-test-{{0}}-{jid}-{{1}}', github.run_id, matrix.part)", block)
                self.assertIn(f"format('npu-test-push-{jid}-{{0}}', matrix.part)", block)
                # A part with nothing selected skips every step but the Linux
                # jobs' checkout (the Windows jobs' first steps: WindowsTestScripts).
                self.assertEqual(block.count("        if: env.PART_RUNS == 'true'\n"), 3)

    def test_the_panel(self):
        # Every job runs changes.py's panel, but with a Test models line,
        # which leaves it out (test_models_line.py Workflow).
        for jid in self.JOBS:
            with self.subTest(job=jid):
                self.assertIn("          panel: ${{ needs.changes.outputs.test-models-list == '' && "
                              "needs.changes.outputs.panel || '' }}\n", job(self.wf, jid))
        self.assertNotIn("hrx-panel", self.wf)
        # devkit-stage tops up no engine when the jobs run a panel.
        stage = job(self.wf, "devkit-stage")
        self.assertIn("          PANEL: ${{ needs.changes.outputs.panel }}\n", stage)
        self.assertIn('--panel "${PANEL}"', stage)

    def test_a_part_runs_only_what_is_selected(self):
        cases = (("all", {"chat": True, "rest": True}),
                 ("chat", {"chat": True, "rest": False}),
                 ("api", {"chat": False, "rest": True}),
                 ("chat,api", {"chat": True, "rest": True}),
                 ("chat,prefix_cache,embedding,rerank,decision,asr", {"chat": True, "rest": True}),
                 ("asr", {"chat": False, "rest": True}))
        for jid, (_, _, output) in self.JOBS.items():
            source = job(self.wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
            source = " ".join(l.strip() for l in source.splitlines())
            for suites, want in cases:
                for part, expected in want.items():
                    for staged in (False, True):
                        for outputs in self.feeds(jid, output, suites, staged):
                            with self.subTest(job=jid, suites=suites, part=part, staged=staged, outputs=outputs):
                                # devkit-stage's selection when it staged files, the product's otherwise.
                                ctx = context("pull_request", outputs=outputs)
                                if staged:
                                    ctx["needs"]["devkit-stage"] = {"result": "success",
                                                                    "outputs": {"staged": "true", output: suites}}
                                ctx["matrix"] = {"part": part}
                                self.assertEqual(text(evaluate(source.strip()[3:-2], ctx)), str(expected).lower())


class PartRunsAgreesWithRunPy(unittest.TestCase):
    """PART_RUNS repeats run.py's part split (part_suites, chat_part): for
    every selection of one or two suites and all of them, with and without
    a panel (each of plan.py PANELS, the stand-in "model" too), from changes
    (through the NPU scope's win-xrt-suites too, for Test Windows XRT) or
    from devkit-stage, a part runs iff run.py gives it a suite. The HRX
    jobs' selections never hold api or serving (detect-changes and
    devkit_stage.py drop them)."""

    JOBS = TestJobParts.JOBS

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)
        sys.path.insert(0, str(REPO / ".github/script"))

    def test_every_selection(self):
        from npu_test.plan import PANELS
        from npu_test.run import part_suites
        from npu_test.suites import ORDER
        self.assertIn("model", PANELS)
        for jid, (_, _, output) in self.JOBS.items():
            pool = [s for s in ORDER if output == "suites" or s not in ("api", "serving")]
            selections = ([[s] for s in pool] + [[a, b] for i, a in enumerate(pool) for b in pool[i + 1:]]
                          + [pool])
            source = job(self.wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
            source = " ".join(l.strip() for l in source.splitlines()).strip()[3:-2]
            for names in selections:
                suites = ",".join(names)
                for panel in ("", *PANELS):
                    for staged in (False, True):
                        for part in ("chat", "rest"):
                            for outputs in TestJobParts.feeds(jid, output, suites, staged):
                                with self.subTest(job=jid, suites=suites, panel=panel, staged=staged, part=part,
                                                  outputs=outputs):
                                    ctx = context("pull_request", outputs={**outputs, "panel": panel})
                                    if staged:
                                        ctx["needs"]["devkit-stage"] = {"result": "success",
                                                                        "outputs": {"staged": "true", output: suites}}
                                    ctx["matrix"] = {"part": part}
                                    want = bool(part_suites(names, part, panel))
                                    self.assertEqual(text(evaluate(source, ctx)), str(want).lower())
        # "all" is the same as every suite.
        for jid, (_, _, output) in self.JOBS.items():
            for panel in ("", *PANELS):
                for part in ("chat", "rest"):
                    ctx = context("pull_request", outputs={output: "all", "panel": panel})
                    ctx["matrix"] = {"part": part}
                    source = job(self.wf, jid).split("      PART_RUNS: >-\n", 1)[1].split("\n    steps:", 1)[0]
                    source = " ".join(l.strip() for l in source.splitlines()).strip()[3:-2]
                    self.assertEqual(text(evaluate(source, ctx)), "true")


class WindowsTestScripts(unittest.TestCase):
    """The Windows test jobs download the test scripts the changes job
    collects (the test-scripts artifact) instead of checking them out:
    the files the Linux jobs' cone-mode checkout of the same list gives.
    Each job first stops a stale flm and clears its workspace, then
    downloads and checks them: three steps anchored in test-win-xrt, which
    a part with nothing to run skips."""

    JOBS = ("test-win-xrt", "test-win-hrx", "test-win-hipep", "test-win-source",
            "test-win-extension-xrt", "test-win-extension-hrx")
    STEPS = (("clear-workspace", "Clear the workspace"), ("download-test-scripts", "Download test scripts"),
             ("check-test-scripts", "Check the test scripts"))
    # The runner's work directory, with a separator at its end, that the
    # Windows checks match an flm's path against.
    WORK_DIR = "$work = (Split-Path (Split-Path $env:GITHUB_WORKSPACE)) + [IO.Path]::DirectorySeparatorChar"

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)
        cls.xrt = job(cls.wf, "test-win-xrt")

    def anchored(self, anchor: str) -> str:
        """test-win-xrt's step anchored as anchor, up to the next line at the
        steps' indent."""
        lines = self.xrt[self.xrt.index(f"      - &{anchor}\n"):].split("\n")
        out = [lines[0]]
        for line in lines[1:]:
            if line.strip() and len(line) - len(line.lstrip()) <= 6:
                break
            out.append(line)
        return "\n".join(out)

    @staticmethod
    def run_block(block: str) -> str:
        return "\n".join(line[10:] for line in block.split("        run: |\n", 1)[1].splitlines())

    def listed(self) -> list:
        """The list anchored as &test-scripts in the changes job."""
        block = job(self.wf, "changes").split("          DIRS: &test-scripts |\n", 1)[1]
        out = []
        for line in block.split("\n"):
            if not line.startswith(" " * 12):
                break
            out.append(line.strip())
        return out

    def collect(self, cwd: Path, dirs: list, runner_temp: Path) -> list:
        """Runs changes' Collect test scripts in cwd; the files it collected."""
        script = self.run_block(step(job(self.wf, "changes"), "Collect test scripts"))
        env = dict(os.environ, DIRS="".join(f"{d}\n" for d in dirs), RUNNER_TEMP=str(runner_temp))
        res = subprocess.run([BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", script], cwd=cwd, env=env,
                             capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        out = runner_temp / "test-scripts"
        return sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())

    def test_every_windows_test_job_starts_with_them(self):
        steps = self.xrt.split("    steps:\n", 1)[1]
        # Then the NPU start gate, which runs the downloaded early_exit.py
        # (test_early_exit.py Workflow holds its steps), then the package.
        first = re.findall(r"^      - (\S.*)$", steps, re.M)[:6]
        self.assertEqual(first, [f"&{a}" for a, _ in self.STEPS] + ["&npu-start-gate-win", "&npu-start-stop-win",
                                                                    "name: Download package"])
        for anchor, name in self.STEPS:
            self.assertIn(f"      - &{anchor}\n        name: {name}\n", steps)
        aliases = "".join(f"      - *{a}\n" for a, _ in self.STEPS)
        for jid in self.JOBS[1:]:
            with self.subTest(job=jid):
                self.assertIn("    steps:\n" + aliases, job(self.wf, jid))
        for jid in self.JOBS:
            with self.subTest(job=jid):
                self.assertNotIn("actions/checkout", job(self.wf, jid))
                self.assertNotIn("*checkout-tests", job(self.wf, jid))
        # Defined once; install-win-msi (weekly) still checks out.
        for anchor, _ in self.STEPS:
            self.assertEqual(self.wf.count(f"&{anchor}\n"), 1)
        self.assertIn("    steps:\n      - *checkout-tests\n", job(self.wf, "install-win-msi"))

    def test_a_part_with_nothing_to_run_skips_them(self):
        # != 'false', not == 'true': HIPEP, models-from-source and the
        # extension jobs have no parts and set no PART_RUNS.
        for anchor, _ in self.STEPS:
            cond = value(self.anchored(anchor), "if", 8)
            self.assertEqual(cond, "env.PART_RUNS != 'false'")
            for env, want in (({}, True), ({"PART_RUNS": ""}, True), ({"PART_RUNS": "true"}, True),
                              ({"PART_RUNS": "false"}, False)):
                with self.subTest(step=anchor, env=env):
                    self.assertEqual(truthy(evaluate(cond, {"env": env})), want)

    def test_clearing_stops_a_stale_flm_then_deletes_everything(self):
        block = self.anchored("clear-workspace")
        self.assertEqual(value(block, "shell", 8), "powershell")
        script = self.run_block(block)
        self.assertTrue(script.startswith("$ErrorActionPreference = 'Stop'\n"))
        # Every entry, hidden ones (an old .git) too, and no error ignored but
        # the first two tries'.
        wipe = "Get-ChildItem -Force -LiteralPath $env:GITHUB_WORKSPACE | Remove-Item -Recurse -Force"
        self.assertEqual(script.count(wipe), 1)
        self.assertLess(script.index("$stale | Stop-Process -Force"), script.index(wipe))
        self.assertNotIn("SilentlyContinue", script[script.index("foreach ($attempt"):])
        self.assertIn("if ($attempt -eq 3) { throw }", script)
        # The processes the npu-test action's own check stops: flm under the
        # runner's work directory, never one a person started.
        action = read(REPO / ".github/actions/npu-test/action.yml")
        own = action.split("    - name: Clear stale flm processes (Windows)\n", 1)[1].split("\n    - name:", 1)[0]
        for line in (self.WORK_DIR,
                     "Get-Process -Name flm -ErrorAction SilentlyContinue |",
                     "Where-Object { $_.Path -and $_.Path.StartsWith($work, [StringComparison]::OrdinalIgnoreCase) }"):
            with self.subTest(line=line):
                self.assertIn(line, script)
                self.assertIn(line, own)

    def test_the_work_directory_ends_in_a_separator(self):
        # StartsWith is a prefix match: the work directory without a
        # separator at its end would also take a sibling such as _work2.
        github = REPO / ".github"
        texts = {p.relative_to(github).as_posix(): read(p)
                 for p in sorted(github.glob("workflows/*.yml")) + sorted(github.glob("actions/*/action.yml"))}
        users = {name: text for name, text in texts.items() if "StartsWith($work," in text}
        self.assertLessEqual({"workflows/build-and-test.yml", "workflows/devkit-bench.yml",
                              "actions/npu-test/action.yml"}, set(users))
        for name, text in users.items():
            with self.subTest(file=name):
                self.assertEqual({l.strip() for l in text.splitlines() if l.strip().startswith("$work =")},
                                 {self.WORK_DIR})

    def test_the_check_names_a_file_of_each_listed_directory(self):
        sys.path.insert(0, str(REPO / ".github/script"))
        from npu_test.suites.decision import TRACK_CLIP
        script = self.run_block(self.anchored("check-test-scripts"))
        files = re.findall(r"'([^']+)'", script.split("$missing = @(", 1)[1].split(")", 1)[0])
        listed = self.listed()
        tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", *listed], capture_output=True,
                                 text=True, check=True).stdout.split()
        for d in listed:
            with self.subTest(directory=d):
                self.assertTrue(any(f.startswith(f"{d}/") for f in files))
        for f in files:
            with self.subTest(file=f):
                self.assertIn(f, tracked)
        # The clip whose absence only skips decision's track case.
        self.assertIn(TRACK_CLIP, files)
        self.assertIn("exit 1", script)

    def test_the_upload_and_the_download(self):
        changes_job = job(self.wf, "changes")
        names = re.findall(r"^      - name: (.+)$", changes_job, re.M)
        self.assertEqual(names[:3], ["Checkout code", "Collect test scripts", "Upload test scripts"])
        upload = step(changes_job, "Upload test scripts") + "\n"
        for line in ("          name: test-scripts", "          path: ${{ runner.temp }}/test-scripts/",
                     "          include-hidden-files: true", "          if-no-files-found: error",
                     "          overwrite: true"):
            with self.subTest(line=line):
                self.assertIn(line + "\n", upload)
        # A failed upload fails changes, which "Re-run failed jobs" runs again.
        self.assertNotIn("continue-on-error", upload + step(changes_job, "Collect test scripts"))
        # Kept as long as the Windows packages: neither sets a retention, so
        # both get the repository's.
        self.assertNotIn("retention-days", upload)
        self.assertNotIn("retention-days", read(REPO / ".github/workflows/win-build.yml"))
        # This run's scripts, wherever the package comes from (reuse-run).
        download = self.anchored("download-test-scripts") + "\n"
        self.assertIn("          name: test-scripts\n", download)
        for key in ("run-id", "github-token", "path"):
            self.assertNotIn(f"          {key}:", download)

    def test_no_pattern_download_takes_it(self):
        """summary downloads every npu-test-* artifact into its reports and
        merge_reports.py reads each results.json there as a test report: no
        download by pattern may take the scripts. Every workflow and action
        is read, as the workflows build-and-test.yml calls and release.yml,
        which calls it, share a run's artifacts; an expression in a pattern
        may expand to anything."""
        name = value(step(job(self.wf, "changes"), "Upload test scripts"), "name", 10)
        self.assertEqual(value(self.anchored("download-test-scripts"), "name", 10), name)
        patterns = []
        for path in sorted([*(REPO / ".github/workflows").glob("*.yml"),
                            *(REPO / ".github/actions").glob("*/action.yml")]):
            for pattern in re.findall(r"^ +pattern: *(\S.*?)(?: +#.*)?$", read(path), re.M):
                patterns.append((path.relative_to(REPO).as_posix(), pattern.strip(" '\"")))
        self.assertIn((".github/workflows/build-and-test.yml", "npu-test-*"), patterns)
        for where, pattern in patterns:
            with self.subTest(where=where, pattern=pattern):
                self.assertFalse(fnmatch.fnmatchcase(name, re.sub(r"\$\{\{.*?\}\}", "*", pattern)))

    def test_the_linux_checkout_takes_the_same_list(self):
        checkout = self.wf[self.wf.index("      - &checkout-tests\n"):]
        checkout = checkout[:checkout.index("filter: blob:none")]
        self.assertIn("          sparse-checkout: *test-scripts\n", checkout)
        # Cone mode (the default), which Collect test scripts reproduces.
        self.assertNotIn("sparse-checkout-cone-mode", checkout)
        self.assertEqual(self.listed(), [".github/actions", ".github/script", "src/test/openai_api_test",
                                         "src/test/openai_usage", "src/test/d3_video/fixtures"])

    @unittest.skipUnless(BASH and shutil.which("git"), "needs bash and git")
    def test_the_collected_files_are_a_cone_mode_checkout(self):
        """What git's cone mode checks out for the same directories: each
        one's tree and the files directly inside every directory above one,
        the root's and hidden ones included; tracked files only."""
        with tempfile.TemporaryDirectory() as tmp:
            repo, clone, temp = Path(tmp) / "repo", Path(tmp) / "clone", Path(tmp) / "temp"
            for f in ("README.md", ".gitignore", "top/x.txt", "a/f.txt", "a/b/f.txt", "a/b/c/f.txt",
                      "a/b/c/d/f.txt", "a/b/other/f.txt", "a/sibling/f.txt", ".hidden/f.txt", ".hidden/x/f.txt",
                      ".hidden/y/f.txt", "z/f.txt"):
                (repo / f).parent.mkdir(parents=True, exist_ok=True)
                (repo / f).write_text(f"# {f}\n", encoding="utf-8")  # a comment: .gitignore ignores nothing

            def git(*args, cwd=repo):
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
                                "-c", "commit.gpgsign=false", *args], cwd=cwd, capture_output=True, text=True,
                               check=True)

            git("init", "-q")
            git("add", "-A")
            git("commit", "-q", "-m", "files")
            (repo / "a/b/c/untracked.txt").write_text("not tracked\n", encoding="utf-8")
            temp.mkdir()
            got = self.collect(repo, ["a/b/c", ".hidden/x"], temp)
            git("clone", "-q", "--sparse", str(repo), str(clone), cwd=tmp)
            git("sparse-checkout", "set", "--cone", "a/b/c", ".hidden/x", cwd=clone)
            want = sorted(p.relative_to(clone).as_posix() for p in clone.rglob("*")
                          if p.is_file() and p.relative_to(clone).parts[0] != ".git")
        self.assertEqual(got, want)
        self.assertEqual(got, [".gitignore", ".hidden/f.txt", ".hidden/x/f.txt", "README.md", "a/b/c/d/f.txt",
                               "a/b/c/f.txt", "a/b/f.txt", "a/f.txt"])

    @unittest.skipUnless(BASH and shutil.which("git"), "needs bash and git")
    def test_collecting_the_real_list(self):
        listed = self.listed()
        with tempfile.TemporaryDirectory() as tmp:
            got = set(self.collect(REPO, listed, Path(tmp)))
        for d in listed:
            tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", f"{d}/"], capture_output=True,
                                     text=True, check=True).stdout.split()
            with self.subTest(directory=d):
                self.assertTrue(tracked)
                self.assertLessEqual(set(tracked), got)
        # The files directly inside the directories above them, as the Linux jobs get.
        for f in ("README.md", ".github/hipep-machines.json", "src/model_list.json", "src/test/CMakeLists.txt"):
            with self.subTest(parent_file=f):
                self.assertIn(f, got)
        self.assertFalse([f for f in got if f.startswith(("src/lib/", "src/xclbins/", "src/server/", "flm-dev-kit/"))
                          or "__pycache__" in f])


class DraftPullRequests(unittest.TestCase):
    """A draft pull request runs its builds and CPU checks but no NPU job,
    unless it has the run-npu label; marking it ready runs them."""

    NPU_JOBS = ("test-lin-xrt-portable", "test-lin-hrx-portable", "test-lin-source-portable",
                "test-lin-extension-xrt", "test-lin-extension-hrx", "install-lin-xrt-deb",
                "install-lin-hrx-deb", "test-win-xrt", "test-win-hipep", "test-win-hrx", "test-win-source",
                "test-win-extension-xrt", "test-win-extension-hrx", "install-win-msi", "devkit-bench")

    @classmethod
    def setUpClass(cls):
        cls.wf = read(WORKFLOW)

    def test_the_triggers(self):
        pr = self.wf.split("\n  pull_request:\n", 1)[1].split("\n  merge_group:", 1)[0]
        types = re.search(r"(?m)^    types: \[(.*)\]$", pr).group(1).split(", ")
        self.assertEqual(types, ["opened", "synchronize", "reopened", "ready_for_review"])
        # no labeled: any label would start a run that cancels the one in progress

    def test_every_self_hosted_job_is_in_the_list(self):
        names = re.findall(r"(?m)^  ([a-z0-9-]+):\n", self.wf)
        hosted = {n for n in names if re.search(r"runs-on:.*(self-hosted|matrix\.runs-on)", job(self.wf, n))}
        self.assertLessEqual(hosted, set(self.NPU_JOBS))

    def test_no_npu_job_runs_for_a_draft(self):
        for name in self.NPU_JOBS:
            with self.subTest(job=name):
                ctx = context("pull_request", outputs={"install-tests": "true", "devkit-stage": "true"})
                ctx["needs"]["devkit-stage"] = {"result": "success", "outputs": {"staged": "true"}}
                ctx["needs"]["npu-gate"]["outputs"]["npu"] = "false"
                self.assertFalse(runs(self.wf, name, ctx))
        # npu-approve does not ask for a draft either
        ctx = context("pull_request", gate="success")
        ctx["needs"]["npu-gate"]["outputs"] = {"trusted": "false", "npu": "false"}
        self.assertFalse(runs(self.wf, "npu-approve", ctx))
        ctx["needs"]["npu-gate"]["outputs"]["npu"] = "true"
        self.assertTrue(runs(self.wf, "npu-approve", ctx))

    def test_a_ready_pull_request_runs_them(self):
        ctx = context("pull_request")
        ctx["needs"]["npu-gate"]["outputs"]["npu"] = "true"
        for name in ("test-lin-xrt-portable", "test-win-xrt", "test-lin-hrx-portable", "test-win-hrx"):
            with self.subTest(job=name):
                self.assertTrue(runs(self.wf, name, ctx))

    def test_the_npu_output(self):
        gate = job(self.wf, "npu-gate")
        self.assertIn("npu: ${{ steps.npu.outputs.npu || 'true' }}", gate)
        # Read from the pull request as it is now: a re-run replays the event's copy.
        self.assertNotIn("github.event.pull_request.labels", gate)
        self.assertEqual(value(step(gate, "Draft without run-npu"), "if", 8), "github.event_name == 'pull_request'")

    @unittest.skipUnless(BASH, "needs bash")
    def test_the_npu_step_reads_the_live_pull_request(self):
        block = step(job(self.wf, "npu-gate"), "Draft without run-npu")
        script = "\n".join(line[10:] for line in block.split("        run: |\n", 1)[1].splitlines())
        # The fake gh prints what the call's --jq would ("<draft> <has run-npu>"); None: it fails.
        for state, want in (("true false", "false"), ("true true", "true"), ("false false", "true"),
                            ("false true", "true"), (None, "true")):
            with self.subTest(state=state), TempOutput() as out:
                fake = out.parent / "gh"
                body = "exit 1" if state is None else f"echo '{state}'"
                fake.write_bytes(f"#!/usr/bin/env bash\n{body}\n".encode())
                fake.chmod(0o755)
                env = dict(os.environ, GITHUB_OUTPUT=str(out), GITHUB_REPOSITORY="ROCm/FastFlowLM", PR="7",
                           GH_TOKEN="token", PATH=str(out.parent) + os.pathsep + os.environ["PATH"])
                res = subprocess.run([BASH, "-e", "-c", script], env=env, capture_output=True, text=True,
                                     check=False)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(out.read_text(encoding="utf-8").strip(), f"npu={want}")

    def test_summary_does_not_count_a_drafts_skipped_npu_jobs(self):
        summary = job(self.wf, "summary")
        self.assertIn('&& [ "${NPU}" != false ] && { [ "${RUN}" = true ]', step(summary, "Gate and verdict"))
        self.assertIn("&& needs.npu-gate.outputs.npu != 'false' }}", step(summary, "Main's packages"))
        self.assertIn('if [ "${STAGED}" = true ] && [ "${NPU}" != false ]; then', step(summary, "Dev-kit checks"))


if __name__ == "__main__":
    unittest.main()
