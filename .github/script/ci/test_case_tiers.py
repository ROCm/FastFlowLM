# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Every NPU test case names its tier: python3 .github/script/ci/test_case_tiers.py

A case's tier decides where it runs (npu_test/harness.py): core on every job,
variant on every job until the merge queue is live and on the primary variant
after, full on the nightly only. A case that names none would be full, so a
new case starts on the nightly; this makes the choice explicit. It reads the
suites' source (an AST scan, so nothing runs) and checks:

  - every case call (ctx.case(...), and a suite's own case() wrapper) passes
    tier=, with one of harness.CASE_TIERS where it is written out;
  - a case that is not core, or whose scope is once, starts with case.gate(),
    which leaves it out of a run that does not select it;
  - scope= and sensitive= hold known values.

The API modules in src/test/openai_api_test name their tiers on @case(...)
once the change that adds them there lands; API_MODULES_TAGGED turns their
checks on (here and in test_sensitive_tags.py, which shares this scanner).

The scanner is also what test_sensitive_tags.py walks: CaseSite.reach() is a
case's body and the module's functions it reaches.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NPU_TEST = HERE.parent / "npu_test"
API_TESTS = REPO / "src" / "test" / "openai_api_test"
sys.path.insert(0, str(HERE.parent))
from npu_test import harness  # noqa: E402
from npu_test.suites import api as api_suite  # noqa: E402

# Set to True by the change that adds tier= (and sensitive= / os_reviewed=)
# to the API modules' @case: until then they have none to check.
API_MODULES_TAGGED = True
# The API modules' tiers (flm_api.TIERS): the harness's, and manual for a
# case that needs an environment no CI job provides, which CI never runs.
API_CASE_TIERS = (*harness.CASE_TIERS, "manual")


def npu_test_files() -> list[Path]:
    """The npu_test sources whose cases run in CI: the suites and the harness's setup cases."""
    return [NPU_TEST / "harness.py", NPU_TEST / "run.py",
            *sorted((NPU_TEST / "suites").glob("*.py"))]


def api_test_files() -> list[Path]:
    return sorted(API_TESTS.glob("test_*.py"))


@dataclass
class CaseSite:
    """One case as written: a case call (npu_test) or an @case function (API modules)."""
    path: Path
    line: int
    label: str
    keywords: dict
    star: bool  # passes **kwargs on (a suite's own case() wrapper)
    body: list = field(default_factory=list)
    asname: str = ""
    in_with: bool = False
    module: "Module | None" = None
    owner_class: str = ""

    @property
    def where(self) -> str:
        return f"{self.path.relative_to(REPO).as_posix()}:{self.line} {self.label}"

    def literal(self, name: str):
        """A keyword's value where it is written out, else None (absent or computed)."""
        values = self.values(name)
        return values[0] if len(values) == 1 else None

    def values(self, name: str) -> list:
        """Every value a keyword can give: both arms of an a-if-c-else-b, None
        for one computed (AFTER_LOAD_TIERS[name] and the like); [] when absent."""
        node = self.keywords.get(name)
        if node is None:
            return []
        nodes = [node.body, node.orelse] if isinstance(node, ast.IfExp) else [node]
        values = []
        for n in nodes:
            try:
                values.append(ast.literal_eval(n))
            except ValueError:
                values.append(None)
        return values

    def tier_values(self) -> list:
        return self.values("tier")

    def reach(self) -> list:
        """The case's body and, transitively, the functions and methods it
        names: its module's, and those of a sibling test module it imports
        them from (from test_x import f, or import test_x and test_x.f),
        whose own helpers are followed in turn."""
        nodes, seen = list(self.body), set()
        queue = [(stmt, self.module) for stmt in self.body]
        while queue:
            top, module = queue.pop()
            for node in ast.walk(top):
                target, owner = None, module
                if isinstance(node, ast.Name):
                    target = module.functions.get(node.id)
                    if target is None and node.id in module.imported:
                        owner, name = module.imported[node.id]
                        owner = module.sibling(owner)
                        target = owner.functions.get(name) if owner else None
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    if node.value.id == "self" and self.owner_class and module is self.module:
                        target = module.methods.get((self.owner_class, node.attr))
                    elif node.value.id in module.imported_modules:
                        owner = module.sibling(module.imported_modules[node.value.id])
                        target = owner.functions.get(node.attr) if owner else None
                if target is not None and id(target) not in seen:
                    seen.add(id(target))
                    nodes += target.body
                    queue += [(stmt, owner) for stmt in target.body]
        return nodes


class Module:
    """One parsed source: its case sites, and its functions for CaseSite.reach()."""

    def __init__(self, path: Path, source: str | None = None, api: bool = False):
        self.path = path
        self.api = api
        self.tree = ast.parse(source if source is not None else path.read_text(encoding="utf-8"))
        self.functions = {n.name: n for n in self.tree.body
                          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.methods = {(c.name, n.name): n for c in self.tree.body if isinstance(c, ast.ClassDef)
                        for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        # What it imports from sibling test modules (test_*.py beside it):
        # local name -> (module, function) for from test_x import f, and
        # local name -> module for import test_x. The api suite reads the
        # same imports to run the modules that use a changed one's helpers.
        self.imported, self.imported_modules = api_suite.sibling_imports(self.tree)
        self.sites: list[CaseSite] = []
        self._with_calls: set[int] = set()
        if api:
            self._api_sites()
        else:
            self._visit(self.tree, None, "")

    def sibling(self, name: str) -> "Module | None":
        """The test module name beside this one, parsed once per run (so
        modules that import from each other reach each function once);
        None if there is none."""
        path = self.path.parent / f"{name}.py"
        if path not in _SIBLINGS:
            _SIBLINGS[path] = Module(path, api=self.api) if path.is_file() else None
        return _SIBLINGS[path]

    def _visit(self, node, function, owner_class) -> None:
        if isinstance(node, ast.ClassDef):
            owner_class = node.name
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if is_case_call(item.context_expr):
                    self._with_calls.add(id(item.context_expr))
                    asname = item.optional_vars.id if isinstance(item.optional_vars, ast.Name) else ""
                    self._add(item.context_expr, function, owner_class, node.body, asname, True)
        elif (isinstance(node, ast.Call) and is_case_call(node)
              and id(node) not in self._with_calls):
            self._add(node, function, owner_class, [], "", False)
        for child in ast.iter_child_nodes(node):
            self._visit(child, function, owner_class)

    def _add(self, call, function, owner_class, body, asname, in_with) -> None:
        # A suite's wrapper (asr's WhisperRun.case) passes its caller's tags
        # on; its callers are the case sites.
        if (function is not None and function.name == "case" and not in_with
                and any(k.arg is None for k in call.keywords)):
            return
        # The case's name: ctx.case(suite, name, ...), or a wrapper's case(name, ...).
        label = ast.unparse(call.args[1] if len(call.args) > 1 else call.args[0]) if call.args else "?"
        self.sites.append(CaseSite(self.path, call.lineno, label,
                                   {k.arg: k.value for k in call.keywords if k.arg},
                                   any(k.arg is None for k in call.keywords), body, asname,
                                   in_with, self, owner_class))

    def _api_sites(self) -> None:
        for node in self.tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for deco in node.decorator_list:
                call = deco if isinstance(deco, ast.Call) else None
                name = (call.func if call else deco)
                if isinstance(name, ast.Name) and name.id == "case":
                    keywords = {k.arg: k.value for k in call.keywords if k.arg} if call else {}
                    self.sites.append(CaseSite(self.path, node.lineno, node.name, keywords,
                                               False, node.body, "", False, self, ""))


_SIBLINGS: dict = {}  # Module.sibling's: path -> Module, or None


def is_case_call(node) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "case")


def npu_sites() -> list[CaseSite]:
    return [s for p in npu_test_files() for s in Module(p).sites]


def api_sites() -> list[CaseSite]:
    return [s for p in api_test_files() for s in Module(p, api=True).sites]


def first_statement(body: list):
    """The first statement that is not a docstring or a bare string."""
    for stmt in body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue
        return stmt
    return None


def problems(sites: list[CaseSite], gated: bool = True,
             known_tiers: tuple = harness.CASE_TIERS) -> list[str]:
    """What is wrong with these cases' tags; gated: npu_test cases, which call
    case.gate(); known_tiers: the tiers they may name."""
    out = []
    for s in sites:
        if "tier" not in s.keywords:
            out.append(f"{s.where}: no tier= (core, variant or full; a new case is full)")
            continue
        tiers = s.tier_values()
        bad = [t for t in tiers if t is not None and t not in known_tiers]
        if bad:
            out.append(f"{s.where}: tier {bad[0]!r} is not one of {', '.join(known_tiers)}")
        scope = s.literal("scope")
        if "scope" in s.keywords and scope not in harness.SCOPES:
            out.append(f"{s.where}: scope must be one of {', '.join(harness.SCOPES)}")
        for sensitive in s.values("sensitive"):
            if (not isinstance(sensitive, tuple)
                    or any(x not in harness.SENSITIVITIES for x in sensitive)):
                out.append(f"{s.where}: sensitive must be a tuple of "
                           f"{', '.join(harness.SENSITIVITIES)}, written out")
                break
        if not gated:
            continue
        needs_gate = any(t != "core" for t in tiers) or scope == "once"
        if needs_gate and s.in_with:
            stmt = first_statement(s.body)
            ok = (s.asname and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                  and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "gate"
                  and isinstance(stmt.value.func.value, ast.Name)
                  and stmt.value.func.value.id == s.asname)
            if not ok:
                out.append(f"{s.where}: a case that is not core (or is scope once) starts "
                           f"with `with ... as case: case.gate()`")
        elif needs_gate:
            out.append(f"{s.where}: a case that is not core is used as `with ... as case:` "
                       f"and calls case.gate() first")
    return out


class Tiers(unittest.TestCase):
    def test_npu_test_cases_name_their_tier(self):
        sites = npu_sites()
        self.assertGreater(len(sites), 60, "the scanner found too few cases; is it broken?")
        self.assertEqual(problems(sites), [])

    def test_api_modules_name_their_tier(self):
        if not API_MODULES_TAGGED:
            self.skipTest("the API modules' @case takes no tier yet (API_MODULES_TAGGED)")
        sites = api_sites()
        self.assertGreater(len(sites), 100)
        self.assertEqual(problems(sites, gated=False, known_tiers=API_CASE_TIERS), [])

    def test_a_case_left_untagged_is_full(self):
        """The harness's default, so a case the lint has not seen yet still starts on the nightly."""
        ctx = harness.Context.__new__(harness.Context)
        case = harness.Context.case(ctx, "chat", "x")
        self.assertEqual(case.tier, "full")


class ShutdownCases(unittest.TestCase):
    """suites/shutdown.py: /bye on every GPU model, the two Ctrl+C exits (one
    process-wide console handler, whatever the model) on the smallest below
    the full tier."""

    MODELS = {"big:27b": 27e9, "small:1b": 1e9, "mid:9b": 9e9}

    def run_suite(self, tier, required=()):
        from npu_test.suites import shutdown
        plan = SimpleNamespace(suite=lambda name: list(self.MODELS), required=list(required),
                               model=lambda m: SimpleNamespace(size=self.MODELS[m]))
        with tempfile.TemporaryDirectory() as tmp:
            ctx = harness.Context(flm_bin="flm", label="windows-hipep-x", tier=tier, plan=plan,
                                  out_dir=Path(tmp), request_timeout=1)
            with mock.patch.object(shutdown, "serve"), mock.patch.object(shutdown, "run_prompt"), \
                    contextlib.redirect_stdout(io.StringIO()):
                shutdown.run(ctx)
            ran = {(r.case, r.model) for r in ctx.results}
            left = {(d["case"], d["model"]) for d in ctx.deselected}
        return ran, left

    def test_below_the_full_tier(self):
        ran, left = self.run_suite("pr")
        ctrl_c = {"serve-ctrl-c", "run-ctrl-c"}
        self.assertEqual(ran, {("run-bye", m) for m in self.MODELS} | {(c, "small:1b") for c in ctrl_c})
        self.assertEqual(left, {(c, m) for c in ctrl_c for m in ("big:27b", "mid:9b")})
        # A model the change adds runs every case.
        ran, _ = self.run_suite("pr", required=["big:27b"])
        self.assertIn(("serve-ctrl-c", "big:27b"), ran)

    def test_the_full_tier_runs_every_case(self):
        ran, left = self.run_suite("full")
        self.assertEqual((len(ran), left), (9, set()))


class Selection(unittest.TestCase):
    """What a run selects (harness.Context.selects, Case.gate) and how run.py sets it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def ctx(self, tier="pr", **kw) -> "harness.Context":
        return harness.Context(flm_bin="flm", label="t", tier=tier, plan=None,
                               out_dir=Path(self.tmp.name), request_timeout=1, **kw)

    def run_case(self, ctx, tier, scope="model", sensitive=(), model="m") -> str:
        """The case's status, or "deselected"."""
        before = len(ctx.deselected)
        with contextlib.redirect_stdout(io.StringIO()):
            with ctx.case("s", "c", model, tier=tier, scope=scope, sensitive=sensitive) as case:
                case.gate()
        return "deselected" if len(ctx.deselected) > before else ctx.results[-1].status

    def test_until_the_merge_queue_is_live_only_full_leaves_the_pr_tier(self):
        ctx = self.ctx()
        self.assertEqual([self.run_case(ctx, t) for t in harness.CASE_TIERS],
                         [harness.PASS, harness.PASS, "deselected"])

    def test_once_it_is_live_variant_runs_on_the_primary_variant_only(self):
        self.assertEqual(self.run_case(self.ctx(mq_live=True), "variant"), "deselected")
        self.assertEqual(self.run_case(self.ctx(mq_live=True, primary=True), "variant"), harness.PASS)
        self.assertEqual(self.run_case(self.ctx(mq_live=True, primary=True), "full"), "deselected")
        self.assertEqual(self.run_case(self.ctx(mq_live=True), "core"), harness.PASS)

    def test_other_tiers_run_every_case(self):
        for tier in ("install", "full"):
            ctx = self.ctx(tier, mq_live=True)
            self.assertEqual({self.run_case(ctx, t) for t in harness.CASE_TIERS}, {harness.PASS})

    def test_a_core_only_model_leaves_its_variant_cases(self):
        """--core-only-models (Test Windows HIPEP's smoke model standing in for
        shared code): its variant cases are the nightly's, on the primary
        variant too; the run's other models keep theirs."""
        for primary in (False, True):
            ctx = self.ctx(primary=primary, core_only_models=("smoke",))
            self.assertEqual([self.run_case(ctx, t, model="smoke") for t in harness.CASE_TIERS],
                             [harness.PASS, "deselected", "deselected"])
            self.assertEqual(self.run_case(ctx, "variant", model="other"), harness.PASS)
        # A sensitive case still runs, and the full tier runs every case.
        ctx = self.ctx(sensitive=("os",), core_only_models=("smoke",))
        self.assertEqual(self.run_case(ctx, "variant", sensitive=("os",), model="smoke"), harness.PASS)
        ctx = self.ctx("full", core_only_models=("smoke",))
        self.assertEqual(self.run_case(ctx, "variant", model="smoke"), harness.PASS)

    def test_sensitive_selects_whatever_the_tier_and_the_switch(self):
        for mq_live in (False, True):
            ctx = self.ctx(sensitive=("os",), mq_live=mq_live)
            self.assertEqual(self.run_case(ctx, "full", sensitive=("os",)), harness.PASS)
            self.assertEqual(self.run_case(ctx, "variant", sensitive=("os", "runtime")), harness.PASS)
            self.assertEqual(self.run_case(ctx, "full", sensitive=("runtime",)), "deselected")
            self.assertEqual(self.run_case(ctx, "full"), "deselected")
        self.assertEqual(self.run_case(self.ctx(), "full", sensitive=("os",)), "deselected")

    def test_a_changed_case_runs_whatever_its_tier(self):
        """case.gate(changed=True): the suite says the change touches what
        the case runs (api's rules-only auto server), as for an added model."""
        ctx = self.ctx(mq_live=True)
        for tier in ("variant", "full"):
            with contextlib.redirect_stdout(io.StringIO()):
                with ctx.case("s", tier, "m", tier=tier) as case:
                    case.gate(changed=True)
            self.assertEqual((ctx.results[-1].case, ctx.results[-1].status), (tier, harness.PASS))
        self.assertEqual(self.run_case(ctx, "variant"), "deselected")

    def test_a_suite_asked_for_in_full(self):
        ctx = self.ctx(mq_live=True)
        ctx.full_suites.add("s")
        self.assertEqual(self.run_case(ctx, "full"), harness.PASS)
        self.assertFalse(ctx.selects("full", "other"))

    def test_scope_once(self):
        """A scope-once case runs with the job's first model only, on the pr
        tier whatever --mq-live says and on the full tier (Context.once_only);
        the install tier runs it with every model."""
        for kw in ({"mq_live": True}, {}, {"tier": "full"}):
            with self.subTest(**kw):
                ctx = self.ctx(**kw)
                self.assertEqual([self.run_case(ctx, "core", "once", model=m) for m in "abc"],
                                 [harness.PASS, "deselected", "deselected"])
                self.assertEqual(ctx.deselected[-1]["why"], "scope once: ran with an earlier model")
        ctx = self.ctx("install")
        self.assertEqual({self.run_case(ctx, "core", "once", model=m) for m in "abc"}, {harness.PASS})

    def test_a_deselected_case_is_reported_not_recorded(self):
        ctx = self.ctx()
        self.run_case(ctx, "full")
        self.assertEqual(ctx.results, [])
        self.assertEqual(ctx.deselected, [{"suite": "s", "case": "c", "model": "m", "tier": "full",
                                           "why": "full tier"}])
        with contextlib.redirect_stdout(io.StringIO()):
            self.run_case(ctx, "core")
        report = json.loads(ctx.write_report(["s"], 1.0).read_text(encoding="utf-8"))
        self.assertEqual(len(report["deselected"]), 1)
        self.assertEqual(report["results"][0]["tier"], "core")
        self.assertEqual(report["selection"], {"sensitive": [], "mq_live": False, "primary": False,
                                               "case_tiers": True, "api_modules": [], "core_only_models": []})
        self.assertIn("1 cases left to another tier", harness.render_markdown(report))

    def test_bad_tags_are_refused(self):
        ctx = self.ctx()
        for kw in ({"tier": "nightly"}, {"tier": "core", "scope": "job"},
                   {"tier": "core", "sensitive": "os"}, {"tier": "core", "sensitive": ("gpu",)}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                ctx.case("s", "c", **kw)
        with self.assertRaises(ValueError):
            ctx.selects("nightly")

    def test_the_folded_tier_checks_match_the_old_ones(self):
        """chat's reject-model and vision-photo checks moved from `ctx.tier != "pr"` to
        ctx.runs_full(...): the same answer on every tier, whatever the switches."""
        for tier in ("install", "pr", "full"):
            for mq_live in (False, True):
                for case_tiers in (False, True):
                    ctx = self.ctx(tier, mq_live=mq_live, case_tiers=case_tiers)
                    self.assertEqual(ctx.runs_full("chat"), tier != "pr")

    def test_the_rollback_switch_runs_every_case(self):
        """--case-tiers off (FLM_CASE_TIERS): the pr tier runs every case, as before tiers."""
        for mq_live in (False, True):
            ctx = self.ctx(mq_live=mq_live, case_tiers=False)
            self.assertEqual({self.run_case(ctx, t) for t in harness.CASE_TIERS}, {harness.PASS})
            self.assertEqual({self.run_case(ctx, "core", "once", model=m) for m in "abc"},
                             {harness.PASS})

    def test_a_model_the_change_adds_runs_every_case(self):
        """Its own pull request tests a new model in full (--required-models)."""
        ctx = self.ctx(mq_live=True)
        ctx.plan = SimpleNamespace(required=["new:1b"])
        self.assertEqual({self.run_case(ctx, t, model="new:1b") for t in harness.CASE_TIERS},
                         {harness.PASS})
        self.assertEqual([self.run_case(ctx, "core", "once", model=m) for m in ("old", "new:1b")],
                         [harness.PASS, harness.PASS])
        self.assertEqual(self.run_case(ctx, "full", model="old:1b"), "deselected")

    def test_run_arguments(self):
        from npu_test import run
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": ""}):
            args = run.parse_args(["--label", "x"])
        self.assertEqual((args.sensitive, args.mq_live, args.primary_variant), ((), "false", False))
        with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": ""}):
            self.assertEqual(run.parse_args(["--label", "x"]).case_tiers, "on")
        with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": "off"}):
            self.assertEqual(run.parse_args(["--label", "x"]).case_tiers, "off")
            self.assertEqual(run.parse_args(["--label", "x", "--case-tiers", "on"]).case_tiers, "on")
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": "true"}):
            self.assertEqual(run.parse_args(["--label", "x"]).mq_live, "true")
            self.assertEqual(run.parse_args(["--label", "x", "--mq-live", "false"]).mq_live, "false")
        args = run.parse_args(["--label", "x", "--sensitive", "os, runtime", "--primary-variant"])
        self.assertEqual((args.sensitive, args.primary_variant), (("os", "runtime"), True))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run.parse_args(["--label", "x", "--sensitive", "gpu"])


class Plumbing(unittest.TestCase):
    """The npu-test action and Build and Test hand the selection to run.py."""

    def setUp(self):
        self.action = (REPO / ".github/actions/npu-test/action.yml").read_text(encoding="utf-8")
        self.workflow = (REPO / ".github/workflows/build-and-test.yml").read_text(encoding="utf-8")

    def test_the_action_passes_each_option_on_both_systems(self):
        for name in ("sensitive:", "primary-variant:", "mq-live:", "case-tiers:"):
            self.assertIn(f"\n  {name}\n", self.action)
        self.assertEqual(self.action.count("MQ_LIVE: ${{ inputs.mq-live || env.CI_MQ_LIVE }}"), 2)
        self.assertEqual(
            self.action.count("CASE_TIERS: ${{ inputs.case-tiers || env.FLM_CASE_TIERS }}"), 2)
        for option in ('--sensitive "${SENSITIVE}"', "--primary-variant)", "--mq-live true",
                       '"--sensitive=$env:SENSITIVE"', "'--primary-variant'", "'--mq-live=true'",
                       "--case-tiers off)", "'--case-tiers=off'"):
            self.assertIn(option, self.action)

    def test_the_switch_and_the_selectors(self):
        """CI_MQ_LIVE from the repository variable on a pull request and a
        merge queue entry, off unless it is "true"; os on Windows XRT, runtime
        on Linux HRX, the primary variant on Linux XRT and, for the oga-hipep
        backend no other job runs, on Windows HIPEP."""
        # A pull request's and a merge queue entry's, which tests what its pull
        # request tested: a push to main (a bypass) and a dispatch run the
        # variant cases on every job (test_merge_queue.py evaluates it per event).
        self.assertIn("\nenv:\n  CI_MQ_LIVE: ${{ vars.CI_MQ_LIVE == 'true' && (github.event_name == 'pull_request'"
                      " || github.event_name == 'merge_group') }}\n",
                      self.workflow)
        # The rollback switch: on unless the variable says off; a release runs every case.
        self.assertIn("\n  FLM_CASE_TIERS: ${{ (inputs.release || vars.FLM_CASE_TIERS == 'off') && 'off' || 'on' }}\n",
                      self.workflow)

        def with_block(label: str) -> str:
            start = self.workflow.index(f"          label: {label}\n")
            return self.workflow[start:self.workflow.index("\n\n", start)]
        # Each portable test job's label is its part's; both parts keep its sensitivities.
        self.assertIn("sensitive: os", with_block("${{ matrix.part == 'chat' && 'windows-xrt-chat' || 'windows-xrt' }}"))
        self.assertIn("sensitive: runtime",
                      with_block("${{ matrix.part == 'chat' && 'linux-hrx-portable-chat' || 'linux-hrx-portable' }}"))
        self.assertIn('primary-variant: "true"',
                      with_block("${{ matrix.part == 'chat' && 'linux-xrt-portable-chat' || 'linux-xrt-portable' }}"))
        self.assertIn('primary-variant: "true"', with_block("windows-hipep-${{ matrix.id }}"))
        self.assertEqual(self.workflow.count("primary-variant:"), 2)


class Scanner(unittest.TestCase):
    """The checks themselves, on small sources."""

    def scan(self, source: str, api: bool = False) -> list[str]:
        return problems(Module(NPU_TEST / "suites" / "x.py", source, api=api).sites, gated=not api)

    def test_untagged(self):
        found = self.scan("def run(ctx):\n    with ctx.case('s', 'a', 'm') as case:\n        pass\n")
        self.assertEqual(len(found), 1)
        self.assertIn("no tier=", found[0])

    def test_unknown_values(self):
        found = self.scan("def run(ctx):\n"
                          "    with ctx.case('s', 'a', tier='nightly') as case:\n        case.gate()\n"
                          "    with ctx.case('s', 'b', tier='core', scope='job'):\n        pass\n"
                          "    with ctx.case('s', 'c', tier='core', sensitive='os'):\n        pass\n"
                          "    with ctx.case('s', 'd', tier='core', sensitive=('gpu',)):\n        pass\n"
                          "    with ctx.case('s', 'e', tier='core', sensitive=('os',) if c else ('x',)):\n"
                          "        pass\n")
        self.assertEqual([f.split(" ")[1] for f in found], ["'a':", "'b':", "'c':", "'d':", "'e':"])

    def test_not_core_needs_the_gate_first(self):
        found = self.scan("def run(ctx):\n"
                          "    with ctx.case('s', 'a', tier='variant') as case:\n"
                          "        x = 1\n        case.gate()\n"
                          "    with ctx.case('s', 'b', tier='full'):\n        pass\n"
                          "    with ctx.case('s', 'c', tier='core', scope='once') as case:\n"
                          "        pass\n"
                          "    with ctx.case('s', 'd', tier='variant') as case:\n"
                          "        other.gate()\n")
        self.assertEqual(len(found), 4)
        clean = self.scan("def run(ctx):\n"
                          "    with ctx.case('s', 'a', tier='full') as case:\n"
                          "        '''why'''\n        case.gate()\n"
                          "    with ctx.case('s', 'b', tier='core'):\n        pass\n")
        self.assertEqual(clean, [])

    def test_a_computed_tier_needs_the_gate(self):
        found = self.scan("def run(ctx):\n"
                          "    with ctx.case('s', n, tier=TIERS[n]):\n        pass\n"
                          "    with ctx.case('s', n, tier='core' if c else 'fll') as case:\n"
                          "        case.gate()\n")
        self.assertEqual(len(found), 2)

    def test_a_wrapper_passes_tags_on_and_its_callers_are_checked(self):
        found = self.scan("class R:\n"
                          "    def case(self, name, **tags):\n"
                          "        return self.ctx.case('s', name, **tags)\n"
                          "    def go(self):\n"
                          "        with self.case('a') as case:\n            pass\n"
                          "        with self.case('b', tier='core'):\n            pass\n")
        self.assertEqual(len(found), 1)
        self.assertIn("'a'", found[0])

    def test_api_decorator(self):
        found = self.scan("@case\ndef a(api):\n    pass\n"
                          "@case(tier='core')\ndef b(api):\n    pass\n"
                          "def helper():\n    pass\n", api=True)
        self.assertEqual(len(found), 1)
        self.assertIn(" a:", found[0])

    def test_manual_is_an_api_tier_only(self):
        """An API case may be manual (flm_api.TIERS); an npu_test case may not."""
        api = "@case(tier='manual')\ndef a(api):\n    pass\n"
        self.assertEqual(problems(Module(API_TESTS / "test_x.py", api, api=True).sites, gated=False,
                                  known_tiers=API_CASE_TIERS), [])
        found = self.scan("def run(ctx):\n"
                          "    with ctx.case('s', 'a', tier='manual') as case:\n        case.gate()\n")
        self.assertEqual(len(found), 1)
        self.assertIn("'manual' is not one of", found[0])


if __name__ == "__main__":
    unittest.main()
