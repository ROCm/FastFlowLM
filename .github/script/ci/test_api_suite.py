"""Tests for npu_test/suites/api.py: python3 .github/script/ci/test_api_suite.py

Checks that the api suite pins content/raw-output logging off on its server,
passes FLM_TEST_SERVER_LOG, FLM_TEST_MESSAGES_SERVER_LOG, and FLM_TEST_LOG_CONTENT
to run_all.py so request-ID and log-privacy log assertions actually run in CI,
and runs the separate rules-only --auto-model config pinned to the first planned model.

Also which cases each job asks run_all.py for (--tier, --sensitive,
--all-tiers), which it reports as left out, and that every case in
src/test/openai_api_test declares a tier. Whether a case that touches
sockets, files, processes or non-ASCII text is OS-sensitive is
test_sensitive_tags.py's check, the one OS lint for the API modules and the
npu_test suites."""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from npu_test.harness import FAIL, PASS, NotSelected  # noqa: E402
from npu_test.suites import api  # noqa: E402


class _FakeCase:
    def __init__(self) -> None:
        self.status = PASS
        self.data: dict = {}

    def __enter__(self) -> "_FakeCase":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def gate(self, changed: bool = False) -> None:
        """Every case is selected here (harness.Case.gate)."""


class _FakeServer:
    def __init__(self, log_path: Path, env: dict[str, str] | None = None,
                 args: list[str] | None = None) -> None:
        self.log_path = log_path
        self.env = dict(env or {})
        self.args = list(args or [])
        self.base_url = "http://127.0.0.1:52625"
        self.client = SimpleNamespace(chat=lambda *a, **kw: None)

    def __enter__(self) -> "_FakeServer":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def alive(self) -> bool:
        return True

    def died(self, grace: float = 0.0) -> bool:
        return False


class ApiSuiteServerLogEnv(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.out_dir = self.root / "out"
        self.out_dir.mkdir()
        self.ctx = SimpleNamespace(
            out_dir=self.out_dir,
            flm_bin="flm",
            request_timeout=30.0,
            repo_root=self.root,
            results=[],
            deselected=[],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _dump_env_script(self, name: str, extra_lines: list[str] | None = None) -> Path:
        script = self.root / name
        lines = [
            "import json, os",
            "keys = ('FLM_TEST_SERVER_LOG', 'FLM_TEST_MESSAGES_SERVER_LOG', 'FLM_TEST_LOG_CONTENT')",
            "print('ENV ' + json.dumps({k: os.environ.get(k) for k in keys}))",
        ] + list(extra_lines or [])
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return script

    def _parse_env(self, out: api.ScriptOutput) -> dict[str, str | None]:
        for line in out.lines:
            if line.startswith("ENV "):
                return json.loads(line[4:])
        self.fail(f"script did not print ENV line: {out.lines!r}")

    def test_run_script_exports_server_log_and_log_content(self) -> None:
        script = self._dump_env_script("dump_env.py")
        server_log = self.out_dir / "server-api.log"
        server_log.write_text("", encoding="utf-8")

        with mock.patch.dict(os.environ, {
            "FLM_TEST_SERVER_LOG": "/stale/server.log",
            "FLM_TEST_MESSAGES_SERVER_LOG": "/stale/messages.log",
            "FLM_TEST_LOG_CONTENT": "1",
        }), contextlib.redirect_stdout(io.StringIO()):
            out = api.run_script(self.ctx, script, [], "qwen3:0.6b", 30.0,
                                 server_log=server_log)

        self.assertEqual(out.returncode, 0)
        got = self._parse_env(out)
        expected_log = str(server_log.resolve())
        self.assertEqual(got, {
            "FLM_TEST_SERVER_LOG": expected_log,
            "FLM_TEST_MESSAGES_SERVER_LOG": expected_log,
            "FLM_TEST_LOG_CONTENT": "0",
        })

    def test_run_script_without_server_log_leaves_env_unset(self) -> None:
        script = self._dump_env_script("dump_env_no_log.py")
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ("FLM_TEST_SERVER_LOG", "FLM_TEST_MESSAGES_SERVER_LOG",
                                  "FLM_TEST_LOG_CONTENT")}
        with mock.patch.dict(os.environ, clean_env, clear=True), contextlib.redirect_stdout(io.StringIO()):
            out = api.run_script(self.ctx, script, [], "qwen3:0.6b", 30.0)

        self.assertEqual(out.returncode, 0)
        self.assertEqual(self._parse_env(out), {
            "FLM_TEST_SERVER_LOG": None,
            "FLM_TEST_MESSAGES_SERVER_LOG": None,
            "FLM_TEST_LOG_CONTENT": None,
        })

    def test_run_pins_server_logging_off_and_wires_run_all_env(self) -> None:
        run_all = self.root / "src" / "test" / "openai_api_test" / "run_all.py"
        auto_model = self.root / "src" / "test" / "openai_api_test" / "test_auto_model.py"
        usage = self.root / "src" / "test" / "openai_usage" / "test_usage_contract.py"
        run_all.parent.mkdir(parents=True)
        usage.parent.mkdir(parents=True)
        run_all.write_text(
            "import json, os\n"
            "keys = ('FLM_TEST_SERVER_LOG', 'FLM_TEST_MESSAGES_SERVER_LOG', 'FLM_TEST_LOG_CONTENT')\n"
            "print('ENV ' + json.dumps({k: os.environ.get(k) for k in keys}))\n"
            "print('== test_request_id')\n"
            "print('PASS  log_join_under_concurrency (0.1s)')\n"
            "print('1 passed, 0 failed, 0 skipped')\n",
            encoding="utf-8",
        )
        auto_model.write_text(
            "import json, os, sys\n"
            "keys = ('FLM_TEST_AUTO_MODEL', 'FLM_TEST_AUTO_D3', 'FLM_TEST_NO_ENGINE', 'FLM_TEST_AUTO_EMPTY')\n"
            "print('ENV ' + json.dumps({k: os.environ.get(k) for k in keys}))\n"
            "print('ARGV ' + json.dumps(sys.argv[1:]))\n"
            + "".join(f"print('PASS  test_auto_model.{name} (0.1s)')\n" for name in api.AUTO_MODEL_CASES)
            + f"print('{len(api.AUTO_MODEL_CASES)} passed, 0 failed, 0 skipped')\n",
            encoding="utf-8",
        )
        usage.write_text(
            "print('Test 1: non-stream')\n"
            "print('Test 1 PASSED')\n"
            "print('Test 2: stream')\n"
            "print('Test 2 PASSED')\n",
            encoding="utf-8",
        )

        started_servers: list[tuple[str, list[str], dict[str, str]]] = []

        @contextmanager
        def fake_server(name: str, args: list[str] | None = None,
                        env: dict[str, str] | None = None):
            started_servers.append((name, list(args or []), dict(env or {})))
            log_path = self.out_dir / f"server-{name}.log"
            log_path.write_text("", encoding="utf-8")
            yield _FakeServer(log_path, env=env, args=args)

        self.ctx.plan = SimpleNamespace(
            suite=lambda name: ["qwen3:0.6b", "gemma4-it:e2b"],
            model=lambda m: SimpleNamespace(always_thinks=False, reasoning_budget=None),
        )
        self.ctx.server = fake_server
        self.ctx.case = lambda *a, **kw: _FakeCase()
        self.ctx.record = self.ctx.results.append
        self.ctx.not_attempted = lambda *a, **kw: self.fail(f"unexpected not_attempted: {a}")

        with mock.patch.dict(os.environ, {
            "FLM_LOG_CONTENT": "1",
            "FLM_LOG_RAW_OUTPUT": "1",
            "FLM_TEST_SERVER_LOG": "/wrong/path.log",
            "FLM_TEST_LOG_CONTENT": "1",
            "FLM_TEST_AUTO_MODEL": "off",
            "FLM_TEST_AUTO_D3": "1",
            "FLM_TEST_NO_ENGINE": "1",
            "FLM_TEST_AUTO_EMPTY": "1",
        }), contextlib.redirect_stdout(io.StringIO()):
            api.run(self.ctx)

        self.assertEqual(len(started_servers), 2)
        first_name, first_args, first_env = started_servers[0]
        self.assertEqual(first_name, "api")
        self.assertEqual(first_args, [])
        self.assertEqual(first_env["FLM_TEST_PREFILL_FAULT"], "throw")
        self.assertEqual(first_env["FLM_LOG_CONTENT"], "0")
        self.assertEqual(first_env["FLM_LOG_RAW_OUTPUT"], "0")

        second_name, second_args, _ = started_servers[1]
        self.assertEqual(second_name, "api-auto-model")
        self.assertEqual(second_args, ["--auto-model", "--auto-models", "qwen3:0.6b"])
        self.assertNotIn("--decision", second_args)

        run_all_log = (self.out_dir / "api-run_all-qwen3_0.6b.log").read_text(encoding="utf-8")
        env_line = next(l for l in run_all_log.splitlines() if l.startswith("ENV "))
        got = json.loads(env_line[4:])
        expected_log = str((self.out_dir / "server-api.log").resolve())
        self.assertEqual(got, {
            "FLM_TEST_SERVER_LOG": expected_log,
            "FLM_TEST_MESSAGES_SERVER_LOG": expected_log,
            "FLM_TEST_LOG_CONTENT": "0",
        })

        auto_log = (self.out_dir / "api-test_auto_model-qwen3_0.6b.log").read_text(encoding="utf-8")
        self.assertFalse((self.out_dir / "api-test_auto_model-gemma4-it_e2b.log").exists())
        auto_env_line = next(l for l in auto_log.splitlines() if l.startswith("ENV "))
        self.assertEqual(json.loads(auto_env_line[4:]), api.AUTO_MODEL_ENV)
        auto_argv_line = next(l for l in auto_log.splitlines() if l.startswith("ARGV "))
        self.assertEqual(json.loads(auto_argv_line[5:]), [
            "qwen3:0.6b",
            "--endpoint", "http://127.0.0.1:52625",
            "--timeout", "30.0",
            *(arg for name in api.AUTO_MODEL_CASES for arg in ("-k", name)),
        ])

        auto_results = [r for r in self.ctx.results if r.case.startswith(api.AUTO_MODEL_CASE_PREFIX)]
        self.assertEqual([r.case for r in auto_results],
                         [f"{api.AUTO_MODEL_CASE_PREFIX}test_auto_model.{name}" for name in api.AUTO_MODEL_CASES])
        self.assertTrue(all(r.status == PASS and r.model == "qwen3:0.6b" for r in auto_results))
        self.assertFalse(any(r.status == FAIL for r in self.ctx.results))

    def test_auto_model_anchor_skips_excluded_and_handles_excluded_only_plan(self) -> None:
        auto_model = self.root / "src" / "test" / "openai_api_test" / "test_auto_model.py"
        auto_model.parent.mkdir(parents=True)
        auto_model.write_text(
            "import json, os, sys\n"
            "print('ENV ' + json.dumps({k: os.environ[k] for k in sorted(os.environ) if k.startswith('FLM_TEST_AUTO')}))\n"
            "cases = [sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == '-k']\n"
            "for c in cases: print(f'PASS  test_auto_model.{c} (0.1s)')\n"
            "print(f'{len(cases)} passed, 0 failed, 0 skipped')\n",
            encoding="utf-8",
        )
        seen: list[tuple[str, bool]] = []

        @contextmanager
        def fake_server(name: str, args: list[str] | None = None, env: dict[str, str] | None = None):
            log_path = self.out_dir / f"server-{name}.log"
            log_path.write_text("", encoding="utf-8")
            yield _FakeServer(log_path, env=env, args=args)

        self.ctx.server = fake_server
        self.ctx.case = lambda *a, **kw: _FakeCase()
        self.ctx.record = self.ctx.results.append

        # Excluded-only plan (e.g. families_only=['hunyuan'] -> ['hy-mt2-flash:1.8b']) runs empty-pool cases.
        self.ctx.plan = SimpleNamespace(
            suite=lambda name: ["hy-mt2-flash:1.8b"],
            model=lambda m: SimpleNamespace(always_thinks=False, single_turn=True, size=1.8),
        )
        api.test_auto_model_rules_only(self.ctx, "hy-mt2-flash:1.8b", auto_model, excluded_only=True)
        log = (self.out_dir / "api-test_auto_model-hy-mt2-flash_1.8b.log").read_text(encoding="utf-8")
        env_line = next(l for l in log.splitlines() if l.startswith("ENV "))
        self.assertEqual(json.loads(env_line[4:])["FLM_TEST_AUTO_EMPTY"], "1")
        self.assertEqual([r.case for r in self.ctx.results],
                         [f"{api.AUTO_MODEL_CASE_PREFIX}test_auto_model.{n}" for n in api.AUTO_MODEL_EMPTY_CASES])

        # Mixed plan prefers the conversational model over an excluded first entry.
        self.ctx.plan = SimpleNamespace(
            suite=lambda name: ["hy-mt2-flash:1.8b", "qwen3:0.6b"],
            model=lambda m: SimpleNamespace(always_thinks=False, single_turn=(m == "hy-mt2-flash:1.8b"), size=1.0),
        )
        with mock.patch.object(api, "test_model"),              mock.patch.object(api, "test_auto_model_rules_only",
                               side_effect=lambda c, m, p, excluded_only=False: seen.append((m, excluded_only))):
            (self.root / "src" / "test" / "openai_api_test" / "run_all.py").write_text("", encoding="utf-8")
            (self.root / "src" / "test" / "openai_usage").mkdir(parents=True)
            (self.root / "src" / "test" / "openai_usage" / "test_usage_contract.py").write_text("", encoding="utf-8")
            api.run(self.ctx)
        self.assertEqual(seen, [("qwen3:0.6b", False)])

    def test_auto_model_rules_only_rejects_skip_and_non_execution(self) -> None:
        auto_model = self.root / "src" / "test" / "openai_api_test" / "test_auto_model.py"
        auto_model.parent.mkdir(parents=True)

        @contextmanager
        def fake_server(name: str, args: list[str] | None = None,
                        env: dict[str, str] | None = None):
            log_path = self.out_dir / f"server-{name}.log"
            log_path.write_text("", encoding="utf-8")
            yield _FakeServer(log_path, env=env, args=args)

        self.ctx.plan = SimpleNamespace(
            suite=lambda name: ["qwen3:0.6b"],
            model=lambda m: SimpleNamespace(always_thinks=False),
        )
        self.ctx.server = fake_server
        self.ctx.case = lambda *a, **kw: _FakeCase()
        self.ctx.record = self.ctx.results.append

        for label, body in (
            ("non-execution", "print('0 passed, 0 failed, 0 skipped')\n"),
            # The routed case alone, as before the discovery and validation cases joined it.
            ("one case", f"print('PASS  test_auto_model.{api.AUTO_MODEL_CASE} (0.1s)')\n"
                         "print('1 passed, 0 failed, 0 skipped')\n"),
            ("skipped", f"print('SKIP  test_auto_model.{api.AUTO_MODEL_CASE}: off')\n"
                        "print('0 passed, 0 failed, 1 skipped')\n"),
        ):
            with self.subTest(label=label):
                auto_model.write_text(body, encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(AssertionError):
                    api.test_auto_model_rules_only(self.ctx, "qwen3:0.6b", auto_model)

    def test_a_changed_auto_model_module_runs_the_rules_only_server_whatever_the_tier(self) -> None:
        """The rules-only auto server case is variant, so a non-primary job
        skips it once the merge queue is live; a pull request that changes
        test_auto_model.py, or a module it imports from, runs it anyway."""
        auto_model = API_TESTS / "test_auto_model.py"
        for modules, changed in (
            (["test_auto_model"], True),
            (["test_connections", "test_auto_model"], True),
            # test_auto_model imports test_http_safety's helpers.
            (["test_http_safety"], True),
            (["test_connections"], False),
            (["openai_usage"], False),
            ([], False),
        ):
            with self.subTest(modules=modules):
                self.assertEqual(api.auto_model_changed(_ctx(api_modules=modules), auto_model), changed)
        self.assertFalse(api.auto_model_changed(_ctx(), auto_model))

        # What the case passes to its gate.
        fake_auto_model = self.root / "src" / "test" / "openai_api_test" / "test_auto_model.py"
        fake_auto_model.parent.mkdir(parents=True)
        fake_auto_model.write_text("print('0 passed, 0 failed, 0 skipped')\n", encoding="utf-8")

        @contextmanager
        def fake_server(name: str, args: list[str] | None = None,
                        env: dict[str, str] | None = None):
            log_path = self.out_dir / f"server-{name}.log"
            log_path.write_text("", encoding="utf-8")
            yield _FakeServer(log_path, env=env, args=args)

        gated: list[bool] = []

        class _GatedCase(_FakeCase):
            def gate(self, changed: bool = False) -> None:
                # As a non-primary job's gate once the merge queue is live.
                gated.append(changed)
                if not changed:
                    raise NotSelected("variant tier")

        self.ctx.plan = SimpleNamespace(model=lambda m: SimpleNamespace(always_thinks=False))
        self.ctx.server = fake_server
        self.ctx.case = lambda *a, **kw: _GatedCase()
        for modules, changed in ((["test_auto_model"], True), (["test_connections"], False)):
            with self.subTest(gate=modules):
                self.ctx.api_modules = modules
                with contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaises(AssertionError if changed else NotSelected):
                    api.test_auto_model_rules_only(self.ctx, "qwen3:0.6b", fake_auto_model)
                self.assertEqual(gated[-1], changed)


# What a job that runs every case asks run_all.py for: every case but the manual ones.
EVERY_CI_TIER = ["--tier", "core,variant,full"]


def _ctx(tier: str = "pr", label: str = "linux-xrt-portable", **extra) -> SimpleNamespace:
    return SimpleNamespace(tier=tier, label=label, **extra)


class ApiCaseSelection(unittest.TestCase):
    """What api.case_selection() asks run_all.py for, per tier and package."""

    def setUp(self) -> None:
        # Neither switch from the runner leaks in, nor the event of the run
        # that runs these tests (the nightly's Windows XRT rule reads it).
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("CI_MQ_LIVE", "FLM_CASE_TIERS", "GITHUB_EVENT_NAME"):
            os.environ.pop(name, None)

    def test_pr_tier_runs_core_and_variant_everywhere_until_the_merge_queue(self) -> None:
        for label in ("linux-xrt-portable", "windows-xrt", "windows-hipep-npu-runners", "linux-hrx-portable"):
            with self.subTest(label=label):
                sel = api.case_selection(_ctx(label=label))
                self.assertEqual(sel.tiers, ["core", "variant"])
                self.assertIn("--tier", sel.args())
                self.assertEqual(sel.args()[sel.args().index("--tier") + 1], "core,variant")

    def test_windows_xrt_always_adds_os_cases_and_hrx_runtime_cases(self) -> None:
        # A portable test job's chat part (<label>-chat) selects as the job does.
        for part in ("", "-chat"):
            with self.subTest(part=part):
                self.assertEqual(api.case_selection(_ctx(label=f"windows-xrt{part}")).sensitive, ["os"])
                self.assertEqual(api.case_selection(_ctx(label=f"linux-hrx-portable{part}")).sensitive, ["runtime"])
                self.assertIsNone(api.case_selection(_ctx(label=f"linux-xrt-portable{part}")).sensitive)
                self.assertIsNone(api.case_selection(_ctx(label=f"windows-hrx{part}")).sensitive)
        # Not behind CI_MQ_LIVE: the os cases stay on win-xrt either way.
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": "true"}):
            sel = api.case_selection(_ctx(label="windows-xrt"))
        self.assertEqual((sel.tiers, sel.sensitive), (["core"], ["os"]))
        self.assertEqual(sel.args(), ["--tier", "core", "--sensitive", "os"])

    def test_merge_queue_live_keeps_variant_cases_on_the_primary_package_only(self) -> None:
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": "true"}):
            self.assertEqual(api.case_selection(_ctx()).tiers, ["core", "variant"])
            self.assertEqual(api.case_selection(_ctx(label="linux-xrt-model-extension")).tiers,
                             ["core", "variant"])
            self.assertEqual(api.case_selection(_ctx(label="linux-hrx-portable")).tiers, ["core"])
        # Off, unset, or anything but "true": as today.
        for value in ("false", "", "on"):
            with self.subTest(value=value), mock.patch.dict(os.environ, {"CI_MQ_LIVE": value}):
                self.assertEqual(api.case_selection(_ctx(label="windows-xrt")).tiers, ["core", "variant"])

    def test_a_core_only_model_runs_its_core_cases(self) -> None:
        """--core-only-models: Test Windows HIPEP's smoke model, standing in
        for shared code, leaves its variant cases to the nightly; a touched
        family's model in the same run keeps them."""
        ctx = _ctx(label="windows-hipep-npu-runners", primary=True, core_only_models={"smoke:1b"})
        self.assertEqual(api.case_selection(ctx, "smoke:1b").args(), ["--tier", "core"])
        self.assertEqual(api.case_selection(ctx, "family:9b").tiers, ["core", "variant"])
        # A changed API module still runs in full on it, and a required model every case.
        ctx = _ctx(label="windows-hipep-npu-runners", primary=True, core_only_models={"smoke:1b"},
                   api_modules=["test_errors"])
        self.assertEqual(api.case_selection(ctx, "smoke:1b").args(), ["--tier", "core", "--all-tiers", "test_errors"])
        ctx = _ctx(label="windows-hipep-npu-runners", core_only_models={"smoke:1b"}, added=lambda m: True)
        self.assertIsNone(api.case_selection(ctx, "smoke:1b").tiers)

    def test_a_capped_pick_runs_the_shape_and_changed_modules_only(self) -> None:
        """A broad change's capped pick (plan.api_capped) runs only the
        response shape module and the changed modules, and no usage script;
        the other models of the job keep the full selection."""
        plan = SimpleNamespace(api_capped=lambda: {"fam:1b"})
        ctx = _ctx(label="windows-xrt", plan=plan, api_modules=["test_aux_endpoints"])
        sel = api.case_selection(ctx, "fam:1b")
        self.assertEqual(sel.args(), ["--tier", "core,variant", "--sensitive", "os",
                                      "--modules", "test_response_shape,test_aux_endpoints",
                                      "--all-tiers", "test_aux_endpoints"])
        self.assertFalse(sel.runs_usage("core"))
        full = api.case_selection(ctx, "qwen3:0.6b")
        self.assertIsNone(full.only_modules)
        self.assertNotIn("--modules", full.args())
        self.assertTrue(full.runs_usage("core"))
        # A changed usage module still runs the usage script on a capped pick.
        ctx = _ctx(plan=plan, api_modules=[api.USAGE_MODULE])
        self.assertTrue(api.case_selection(ctx, "fam:1b").runs_usage("core"))
        # A model the change adds runs every case, capped or not.
        ctx = _ctx(plan=plan, added=lambda m: True)
        self.assertIsNone(api.case_selection(ctx, "fam:1b").tiers)

    @staticmethod
    def line_plan(caps: dict, extra: list | None = None) -> SimpleNamespace:
        """A plan whose Test models line caps these models (plan.line_api_caps),
        and with these --api-extra-core models (plan.api_extra)."""
        return SimpleNamespace(line_api_caps=lambda: dict(caps), api_extra=lambda: list(extra or []),
                               api_capped=lambda: set())

    def test_a_line_runs_the_core_cases_on_a_familys_later_models(self) -> None:
        """A Test models line's models are all required (ctx.added), so each
        runs every case, but a later model of a family (plan.line_api_caps):
        its core cases, the job's sensitive cases and the changed modules
        ("core"), or, one of the nightly's api list, the response shape
        module's cases and the changed modules alone ("shape"). Its
        left-out cases name the line, and the log names its cut as it
        runs (selection_note)."""
        plan = self.line_plan({"b:2b": "core", "c:3b": "shape"})
        for label, sensitive in (("linux-xrt-portable", []), ("windows-xrt", ["--sensitive", "os"])):
            with self.subTest(label=label):
                ctx = _ctx(label=label, plan=plan, added=lambda m: True)
                self.assertEqual(api.case_selection(ctx, "a:1b").args(), EVERY_CI_TIER)
                self.assertEqual(api.selection_note(api.case_selection(ctx, "a:1b")), "")
                core = api.case_selection(ctx, "b:2b")
                self.assertEqual(core.args(), ["--tier", "core"] + sensitive)
                self.assertEqual((core.why, core.partial, core.only_modules), (api.LINE_CORE_WHY, True, None))
                self.assertTrue(core.runs_usage("core"))
                self.assertEqual(api.selection_note(core), "the core cases, the sensitive ones and the changed "
                                 "modules: a later model of its family on the Test models line (mark it (full api) "
                                 "on the line for every case)")
                shape = api.case_selection(ctx, "c:3b")
                self.assertEqual(shape.args(),
                                 ["--tier", "core,variant"] + sensitive + ["--modules", "test_response_shape"])
                self.assertEqual((shape.why, shape.capped_why, shape.partial), ("", api.LINE_CAPPED_WHY, True))
                self.assertFalse(shape.runs_usage("core"))
                self.assertTrue(api.selection_note(shape).startswith("test_response_shape and the changed modules: "))
        # A broad change's capped pick is no line's: the header counts those.
        broad = api.CaseSelection(["core", "variant"], None, [], list(api.API_CAPPED_MODULES), partial=True)
        self.assertEqual(api.selection_note(broad), "")
        # The modules the change edits run every case on both.
        ctx = _ctx(label="windows-xrt", plan=plan, added=lambda m: True, api_modules=["test_errors"])
        self.assertEqual(api.case_selection(ctx, "b:2b").args(),
                         ["--tier", "core", "--sensitive", "os", "--all-tiers", "test_errors"])
        self.assertEqual(api.case_selection(ctx, "c:3b").args(),
                         ["--tier", "core,variant", "--sensitive", "os", "--modules",
                          "test_response_shape,test_errors", "--all-tiers", "test_errors"])
        # Once the merge queue is live, the shape cap takes the job's tiers.
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": "true"}):
            self.assertEqual(api.case_selection(_ctx(label="windows-xrt", plan=plan, added=lambda m: True),
                                                "c:3b").tiers, ["core"])
        # The rollback switch: every case.
        for extra, env in (({"case_tiers": False}, {}), ({}, {"FLM_CASE_TIERS": "off"})):
            with self.subTest(extra=extra, env=env), mock.patch.dict(os.environ, env):
                ctx = _ctx(plan=plan, added=lambda m: True, **extra)
                for model in ("b:2b", "c:3b"):
                    self.assertEqual(api.case_selection(ctx, model).args(), EVERY_CI_TIER)

    def test_an_extra_model_runs_its_core_and_sensitive_cases_on_any_tier(self) -> None:
        """--api-extra-core (plan.api_extra): the core cases and the job's
        sensitive ones, on the pr and full tiers (the scheduled nightly's
        Windows XRT job too); the job's other models keep theirs."""
        plan = self.line_plan({}, ["x:4b"])
        for tier in ("pr", "full"):
            for label, sensitive in (("windows-xrt", ["--sensitive", "os"]), ("linux-xrt-portable", [])):
                with self.subTest(tier=tier, label=label):
                    sel = api.case_selection(_ctx(tier=tier, label=label, plan=plan), "x:4b")
                    self.assertEqual(sel.args(), ["--tier", "core"] + sensitive)
                    self.assertEqual((sel.why, sel.partial), (api.EXTRA_CORE_WHY, True))
                    self.assertTrue(sel.runs_usage("core"))
                    self.assertEqual(api.selection_note(sel), "the core cases and the sensitive ones "
                                                              "(--api-extra-core)")
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            ctx = _ctx(tier="full", label="windows-xrt", sensitive={"os"}, plan=plan)
            self.assertEqual(api.case_selection(ctx, "x:4b").args(), ["--tier", "core", "--sensitive", "os"])
            self.assertEqual(api.case_selection(ctx, "qwen3:0.6b").args(), EVERY_CI_TIER)
            self.assertEqual(api.case_selection(ctx, "qwen3:4b").why, api.NIGHTLY_WINDOWS_WHY)
        self.assertEqual(api.case_selection(_ctx(tier="full", plan=plan), "y:1b").args(), EVERY_CI_TIER)
        self.assertEqual(api.case_selection(_ctx(tier="full", plan=plan, case_tiers=False), "x:4b").args(),
                         EVERY_CI_TIER)

    def test_hipep_keeps_variant_cases_once_the_merge_queue_is_live(self) -> None:
        """Windows HIPEP is the only job of its backend, so it is that backend's
        primary package: the variant cases it alone can run on oga-hipep (the
        cancel paths in test_connections among them) stay on it."""
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": "true"}):
            for label in ("windows-hipep-halo", "windows-hipep-npu-runners"):
                with self.subTest(label=label):
                    sel = api.case_selection(_ctx(label=label))
                    self.assertEqual(sel.tiers, ["core", "variant"])
                    self.assertIsNone(sel.sensitive)
            # As the harness sees it: build-and-test.yml gives the job --primary-variant.
            sel = api.case_selection(_ctx(label="windows-hipep-halo", mq_live=True, primary=True,
                                          sensitive=set()))
            self.assertEqual(sel.args(), ["--tier", "core,variant"])
        listing = subprocess.run(
            [sys.executable, str(API_TESTS / "run_all.py"), "--list", *sel.args()],
            capture_output=True, text=True, encoding="utf-8", cwd=str(API_TESTS), check=True).stdout
        for name in ("test_connections.dropped_streams_release_their_slot",
                     "test_connections.dropped_non_streaming_requests"):
            self.assertIn(name, listing)

    def test_context_fields_win_over_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {"CI_MQ_LIVE": "true"}):
            sel = api.case_selection(_ctx(label="windows-xrt", mq_live=False))
        self.assertEqual(sel.tiers, ["core", "variant"])
        sel = api.case_selection(_ctx(label="windows-xrt", mq_live=True, primary=True))
        self.assertEqual(sel.tiers, ["core", "variant"])
        # The harness's own fields (npu_test.harness.Context): its sensitive
        # set wins over the label, even empty.
        sel = api.case_selection(_ctx(label="linux-xrt-portable", mq_live=True, primary=False,
                                      sensitive={"os", "runtime"},
                                      api_modules=["test_connections", "openai_usage"]))
        self.assertEqual(sel.args(), ["--tier", "core", "--sensitive", "os,runtime",
                                      "--all-tiers", "test_connections"])
        self.assertTrue(sel.runs_usage("full"))
        self.assertIsNone(api.case_selection(_ctx(label="windows-xrt", sensitive=set())).sensitive)
        self.assertFalse(api.case_selection(_ctx(api_modules=["test_errors"])).runs_usage("full"))

    def test_harness_switch_off_and_an_added_model_run_every_case(self) -> None:
        self.assertEqual(api.case_selection(_ctx(case_tiers=False)).args(), EVERY_CI_TIER)
        self.assertEqual(api.case_selection(_ctx(case_tiers=True)).args(), ["--tier", "core,variant"])
        ctx = _ctx(added=lambda m: m == "new:1b")
        self.assertEqual(api.case_selection(ctx, "new:1b").args(), EVERY_CI_TIER)
        self.assertEqual(api.case_selection(ctx, "old:1b").args(), ["--tier", "core,variant"])

    def test_full_and_install_tiers_and_the_switch_run_every_case(self) -> None:
        for ctx in (_ctx(tier="full"), _ctx(tier="install"), _ctx(tier="full", label="windows-xrt")):
            with self.subTest(tier=ctx.tier, label=ctx.label):
                sel = api.case_selection(ctx)
                self.assertEqual(sel.args(), EVERY_CI_TIER)
                self.assertTrue(sel.runs_usage("full"))
        with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": "off"}):
            self.assertEqual(api.case_selection(_ctx(label="windows-xrt")).args(), EVERY_CI_TIER)

    def test_the_nightly_windows_xrt_job_runs_every_case_on_two_models(self) -> None:
        """The scheduled nightly's Windows XRT job runs every case on
        NIGHTLY_WINDOWS_FULL_API; its other models run their core cases and
        the job's sensitivities (the full-tier #1160 guard among them), and
        gemma4-it:e2b its image modules in full, which no other Windows job
        runs. The Linux XRT nightly runs every case on every model."""
        os_core = ["--tier", "core", "--sensitive", "os"]
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            for ctx in (_ctx(tier="full", label="windows-xrt", sensitive={"os"}),
                        # Without the harness's set, the label's sensitivities.
                        _ctx(tier="full", label="windows-xrt")):
                with self.subTest(sensitive=getattr(ctx, "sensitive", None)):
                    sel = api.case_selection(ctx, "qwen3:4b")
                    self.assertEqual((sel.args(), sel.why), (os_core, api.NIGHTLY_WINDOWS_WHY))
                    self.assertTrue(sel.runs_usage("core"))
                    self.assertEqual(api.case_selection(ctx, "gemma4-it:e2b").args(),
                                     os_core + ["--all-tiers", "test_images,test_models"])
                    for model in api.NIGHTLY_WINDOWS_FULL_API:
                        self.assertEqual(api.case_selection(ctx, model).args(), EVERY_CI_TIER)
            # Linux XRT, Windows HIPEP, the install tier and no model: every case.
            for ctx, model in ((_ctx(tier="full"), "qwen3:4b"),
                               (_ctx(tier="full", label="windows-hipep-halo"), "qwen3.8-oga-hipep:27b"),
                               (_ctx(tier="install", label="windows-xrt"), "qwen3:4b"),
                               (_ctx(tier="full", label="windows-xrt"), "")):
                with self.subTest(label=ctx.label, tier=ctx.tier, model=model):
                    self.assertEqual(api.case_selection(ctx, model).args(), EVERY_CI_TIER)
        # A dispatch on the full tier, or no event (a run by hand): every case.
        for event in ("workflow_dispatch", "push", ""):
            with self.subTest(event=event), mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": event}):
                self.assertEqual(api.case_selection(_ctx(tier="full", label="windows-xrt"), "qwen3:4b").args(),
                                 EVERY_CI_TIER)

    def test_the_nightly_windows_rule_yields_to_the_run_and_the_change(self) -> None:
        """Named models (--models), required ones, a model the change adds,
        the rollback switch: every case. A changed module still runs every
        case of its own."""
        job = dict(tier="full", label="windows-xrt", sensitive={"os"})
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            for extra in ({"plan": SimpleNamespace(only_models=["qwen3:4b"], required=[])},
                          {"plan": SimpleNamespace(only_models=None, required=["new:1b"])},
                          {"added": lambda m: m == "qwen3:4b"},
                          {"case_tiers": False}):
                with self.subTest(extra=sorted(extra)):
                    self.assertEqual(api.case_selection(_ctx(**job, **extra), "qwen3:4b").args(), EVERY_CI_TIER)
            with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": "off"}):
                self.assertEqual(api.case_selection(_ctx(**job), "qwen3:4b").args(), EVERY_CI_TIER)
            ctx = _ctx(**job, api_modules=["test_errors"])
            self.assertEqual(api.case_selection(ctx, "qwen3:4b").args(),
                             ["--tier", "core", "--sensitive", "os", "--all-tiers", "test_errors"])
            self.assertEqual(api.case_selection(ctx, "gemma4-it:e2b").args(),
                             ["--tier", "core", "--sensitive", "os", "--all-tiers",
                              "test_errors,test_images,test_models"])

    def test_the_nightly_windows_lists_follow_the_plan(self) -> None:
        from npu_test.plan import SUITE_MODELS
        full = SUITE_MODELS["api"]["full"]
        self.assertLessEqual(set(api.NIGHTLY_WINDOWS_FULL_API), set(full))
        self.assertLessEqual(set(api.NIGHTLY_WINDOWS_EVERY_TIER), set(full) - set(api.NIGHTLY_WINDOWS_FULL_API))
        modules = api.run_all_modules(API_TESTS / "run_all.py")
        for model, names in api.NIGHTLY_WINDOWS_EVERY_TIER.items():
            with self.subTest(model=model):
                self.assertLessEqual(set(names), modules)

    def test_the_nightly_windows_rule_reports_its_own_reason(self) -> None:
        """On the real modules: the cases the rule leaves out say why, the
        #1160 guard and every os-sensitive case still run, and so do
        gemma4-it:e2b's image cases."""
        run_all = API_TESTS / "run_all.py"
        every = api.list_cases(run_all, [])
        sensitive = set(api.list_cases(run_all, ["--sensitive", "os"]))
        ctx = _ctx(tier="full", label="windows-xrt", sensitive={"os"}, deselected=[])
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            for model in ("qwen3:4b", "gemma4-it:e2b"):
                sel = api.case_selection(ctx, model)
                api.deselect(ctx, model, every, api.list_cases(run_all, sel.args()), why=sel.why)
        left = {(d["model"], d["case"]) for d in ctx.deselected}
        for model in ("qwen3:4b", "gemma4-it:e2b"):
            with self.subTest(model=model):
                self.assertFalse({(model, n) for n in sensitive} & left)
                self.assertIn((model, "test_reasoning.nested_thinking_ignored_elsewhere"), left)
        self.assertIn("test_device_load.activity_belongs_to_the_serving_process", sensitive)
        images = {n for n, t in every.items() if n.startswith(("test_images.", "test_models.")) and t != "manual"}
        self.assertFalse({("gemma4-it:e2b", n) for n in images} & left)
        self.assertLessEqual({("qwen3:4b", n) for n in images if every[n] != "core" and n not in sensitive}, left)
        for d in ctx.deselected:
            self.assertNotEqual(d["tier"], "core")
            self.assertEqual(d["why"], api.MANUAL_WHY if d["tier"] == "manual" else api.NIGHTLY_WINDOWS_WHY)

    def test_a_release_runs_every_case(self) -> None:
        # release.yml calls build-and-test.yml on the pr tier with release:
        # true; its workflow-level env turns the tiers off for that, so the
        # release's api suite still runs the full cases (no nightly gate yet).
        workflows = REPO / ".github" / "workflows"
        lines = (workflows / "build-and-test.yml").read_text(encoding="utf-8").splitlines()
        self.assertIn("env:", lines, "build-and-test.yml has no workflow-level env")
        env = lines[lines.index("env:") + 1:]
        env = env[:next(i for i, line in enumerate(env) if not line.startswith("  "))]
        self.assertIn("  FLM_CASE_TIERS: ${{ (inputs.release || vars.FLM_CASE_TIERS == 'off') && 'off' || 'on' }}", env)
        release = (workflows / "release.yml").read_text(encoding="utf-8")
        self.assertRegex(release, r"uses: \./\.github/workflows/build-and-test\.yml\s+with:"
                                  r"(?:\s+[\w-]+: \S+)*?\s+release: true")
        with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": "off"}):
            for label in ("linux-xrt-portable", "windows-xrt", "linux-hrx-portable"):
                with self.subTest(label=label):
                    sel = api.case_selection(_ctx(tier="pr", label=label))
                    self.assertEqual(sel.args(), EVERY_CI_TIER)
                    self.assertTrue(sel.runs_usage("full"))
        # Unset (vars.FLM_CASE_TIERS empty on any other run): tiers on.
        with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": ""}):
            self.assertEqual(api.case_selection(_ctx()).tiers, ["core", "variant"])

    def test_usage_runs_when_its_tier_is_picked(self) -> None:
        sel = api.case_selection(_ctx())
        self.assertTrue(sel.runs_usage("core"))
        self.assertTrue(sel.runs_usage("variant"))
        self.assertFalse(sel.runs_usage("full"))
        self.assertEqual(api.usage_tier(REPO / "src" / "test" / "openai_usage" / "test_usage_contract.py"),
                         "core")

    def test_selection_reaches_run_all_and_keeps_the_result_lines_parseable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            tests = root / "src" / "test"
            (tests / "openai_api_test").mkdir(parents=True)
            (tests / "openai_usage").mkdir(parents=True)
            (tests / "openai_api_test" / "run_all.py").write_text(
                "import json, sys\n"
                "print('ARGV ' + json.dumps(sys.argv[2:]))\n"
                "print('Selected 1 of 2 cases: tiers core,variant, sensitive os, 2 of 2 modules')\n"
                "print('== test_connections')\n"
                "print('PASS  test_connections.server_still_serves (0.1s)')\n"
                "print('1 passed, 0 failed, 0 skipped')\n", encoding="utf-8")
            (tests / "openai_api_test" / "test_auto_model.py").write_text("", encoding="utf-8")
            (tests / "openai_usage" / "test_usage_contract.py").write_text(
                'TIER = "full"\n', encoding="utf-8")
            results: list = []
            servers: list[str] = []

            @contextmanager
            def fake_server(name: str, args: list[str] | None = None, env: dict | None = None):
                servers.append(name)
                log = out_dir / f"server-{name}.log"
                log.write_text("", encoding="utf-8")
                yield _FakeServer(log, env=env, args=args)

            ctx = SimpleNamespace(
                tier="pr", label="windows-xrt", out_dir=out_dir, flm_bin="flm", request_timeout=30.0,
                repo_root=root, results=results, server=fake_server, record=results.append,
                deselected=[],
                case=lambda *a, **kw: _FakeCase(),
                not_attempted=lambda *a, **kw: self.fail(f"unexpected not_attempted: {a}"),
                plan=SimpleNamespace(suite=lambda name: ["qwen3:0.6b"],
                                     model=lambda m: SimpleNamespace(always_thinks=False,
                                                                     reasoning_budget=None)))
            with mock.patch.object(api, "test_auto_model_rules_only"), \
                    contextlib.redirect_stdout(io.StringIO()):
                api.run(ctx)
            log = (out_dir / "api-run_all-qwen3_0.6b.log").read_text(encoding="utf-8")
            argv = json.loads(next(l for l in log.splitlines() if l.startswith("ARGV "))[5:])
            self.assertEqual(argv[-4:], ["--tier", "core,variant", "--sensitive", "os"])
            self.assertEqual([r.case for r in results], ["test_connections.server_still_serves"])
            self.assertEqual(results[0].status, PASS)
            # A full-tier usage script is left to the nightly, not run and not failed,
            # and reported as left out.
            self.assertFalse((out_dir / "api-test_usage_contract-qwen3_0.6b.log").exists())
            self.assertEqual(ctx.deselected, [
                {"suite": "api", "case": name, "model": "qwen3:0.6b", "tier": "full", "why": "full tier"}
                for name in ("usage.non_stream", "usage.stream")])

    def test_usage_reaches_the_server_restarted_after_a_run_all_crash(self) -> None:
        # Issue #1590: flm serve crashed during run_all.py, the harness restarted it on a new
        # port, and test_usage_contract.py still asked the old one.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            tests = root / "src" / "test"
            (tests / "openai_api_test").mkdir(parents=True)
            (tests / "openai_usage").mkdir(parents=True)
            (tests / "openai_api_test" / "run_all.py").write_text(
                "print('== test_connections')\n"
                "print('PASS  test_connections.server_still_serves (0.1s)')\n"
                "print('1 passed, 0 failed, 0 skipped')\n", encoding="utf-8")
            (tests / "openai_api_test" / "test_auto_model.py").write_text("", encoding="utf-8")
            (tests / "openai_usage" / "test_usage_contract.py").write_text(
                'TIER = "core"\n'
                "import json, sys\n"
                "print('ARGV ' + json.dumps(sys.argv[1:]))\n"
                "for n in (1, 2):\n"
                "    print(f'Test {n}: usage')\n"
                "    print(f'Test {n} PASSED')\n", encoding="utf-8")
            results: list = []
            server = _FakeServer(out_dir / "server-api.log")
            server.log_path.write_text("", encoding="utf-8")

            @contextmanager
            def fake_server(name: str, args: list[str] | None = None, env: dict | None = None):
                yield server

            class _RestartingCase(_FakeCase):
                def __init__(self, name: str) -> None:
                    super().__init__()
                    self.name = name

                def __exit__(self, *exc) -> bool:
                    if self.name == "openai_api_test":
                        server.base_url = "http://127.0.0.1:63970"
                    return False

            ctx = SimpleNamespace(
                tier="pr", label="windows-hipep-npu-runners", out_dir=out_dir, flm_bin="flm",
                request_timeout=30.0, repo_root=root, results=results, server=fake_server,
                record=results.append, deselected=[],
                case=lambda suite, name, *a, **kw: _RestartingCase(name),
                not_attempted=lambda *a, **kw: self.fail(f"unexpected not_attempted: {a}"),
                plan=SimpleNamespace(suite=lambda name: ["qwen3:0.6b"],
                                     model=lambda m: SimpleNamespace(always_thinks=False,
                                                                     reasoning_budget=None)))
            with mock.patch.object(api, "test_auto_model_rules_only"), \
                    contextlib.redirect_stdout(io.StringIO()):
                api.run(ctx)
            log = (out_dir / "api-test_usage_contract-qwen3_0.6b.log").read_text(encoding="utf-8")
            argv = json.loads(next(l for l in log.splitlines() if l.startswith("ARGV "))[5:])
            self.assertEqual(argv[argv.index("--endpoint") + 1], "http://127.0.0.1:63970")
            self.assertEqual([(r.case, r.status) for r in results if r.case.startswith("usage.")],
                             [("usage.non_stream", PASS), ("usage.stream", PASS)])

    def _run_suite(self, run_all_source: str, modules: dict[str, str] | None = None,
                   **extra) -> tuple[SimpleNamespace, list[str]]:
        """api.run() for qwen3:0.6b on a pull request's Windows XRT job, with
        this run_all.py and these test modules beside it (name -> source);
        the job's ctx and the arguments the run got."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            tests = root / "src" / "test"
            (tests / "openai_api_test").mkdir(parents=True)
            (tests / "openai_usage").mkdir(parents=True)
            (tests / "openai_api_test" / "run_all.py").write_text(run_all_source, encoding="utf-8")
            (tests / "openai_api_test" / "test_auto_model.py").write_text("", encoding="utf-8")
            for name, source in (modules or {}).items():
                (tests / "openai_api_test" / f"{name}.py").write_text(source, encoding="utf-8")
            (tests / "openai_usage" / "test_usage_contract.py").write_text(
                'TIER = "full"\n', encoding="utf-8")

            @contextmanager
            def fake_server(name: str, args: list[str] | None = None, env: dict | None = None):
                log = out_dir / f"server-{name}.log"
                log.write_text("", encoding="utf-8")
                yield _FakeServer(log, env=env, args=args)

            results: list = []
            ctx = SimpleNamespace(
                tier="pr", label="windows-xrt", out_dir=out_dir, flm_bin="flm", request_timeout=30.0,
                repo_root=root, results=results, server=fake_server, record=results.append,
                deselected=[], case=lambda *a, **kw: _FakeCase(),
                not_attempted=lambda *a, **kw: self.fail(f"unexpected not_attempted: {a}"),
                plan=SimpleNamespace(suite=lambda name: ["qwen3:0.6b"],
                                     model=lambda m: SimpleNamespace(always_thinks=False,
                                                                     reasoning_budget=None)),
                **extra)
            with mock.patch.object(api, "test_auto_model_rules_only"), \
                    contextlib.redirect_stdout(io.StringIO()):
                api.run(ctx)
            log = (out_dir / "api-run_all-qwen3_0.6b.log").read_text(encoding="utf-8")
            return ctx, json.loads(next(l for l in log.splitlines() if l.startswith("ARGV "))[5:])

    # A run_all.py that runs test_connections only, and lists, or fails to
    # list, as LIST says.
    FAKE_RUN_ALL = (
        "import json, sys\n"
        "test_connections = None\n"
        "MODULES = [test_connections]\n"
        "LIST = {list!r}\n"
        "if '--list' in sys.argv:\n"
        "    if LIST is None:\n"
        "        sys.exit('cannot import test_x')\n"
        "    print(LIST)\n"
        "    sys.exit(0)\n"
        "print('ARGV ' + json.dumps(sys.argv[2:]))\n"
        "print('== test_connections')\n"
        "print('PASS  test_connections.server_still_serves (0.1s)')\n"
        "print('1 passed, 0 failed, 0 skipped')\n")

    @staticmethod
    def selecting_run_all(cases: dict[str, tuple[str, str]],
                          outcomes: dict[str, dict[str, str]] | None = None) -> str:
        """A run_all.py with these cases (name -> (tier, scope)), in this
        order, that picks them by --tier, --all-tiers and --skip-once as the
        real one does and lists them as its --list does. Run for a model, it
        passes each case it picks, but those outcomes[model] names: "fail",
        "skip", or "unreachable" (a FAIL that never reached the server)."""
        modules = list(dict.fromkeys(n.split(".")[0] for n in cases))
        return (
            "import json, sys\n"
            f"{' = '.join(modules)} = None\n"
            f"MODULES = [{', '.join(modules)}]\n"
            f"CASES = {cases!r}\n"
            f"OUTCOMES = {outcomes or {}!r}.get(sys.argv[1], {{}})\n"
            "def arg(name):\n"
            "    return sys.argv[sys.argv.index(name) + 1].split(',') if name in sys.argv else []\n"
            "tiers, every_tier = arg('--tier') or ['core', 'variant', 'full', 'manual'], arg('--all-tiers')\n"
            "skip = arg('--skip-once')\n"
            "picked = [n for n, (tier, scope) in CASES.items() if not (scope == 'once' and n in skip)\n"
            "          and tier in (['core', 'variant', 'full'] if n.split('.')[0] in every_tier else tiers)]\n"
            "if '--list' in sys.argv:\n"
            "    for n in picked:\n"
            "        print(f'{n} tier={CASES[n][0]} scope={CASES[n][1]}')\n"
            "    print(f'{len(picked)} cases')\n"
            "    sys.exit(0)\n"
            "print('ARGV ' + json.dumps(sys.argv[2:]))\n"
            "LINES = {'fail': 'FAIL  {} (0.1s): broken', 'skip': 'SKIP  {}: not this model',\n"
            "         'unreachable': 'FAIL  {}: cannot reach the server: refused'}\n"
            "last = None\n"
            "for n in picked:\n"
            "    if n.split('.')[0] != last:\n"
            "        last = n.split('.')[0]\n"
            "        print('== ' + last)\n"
            "    print(LINES.get(OUTCOMES.get(n), 'PASS  {} (0.1s)').format(n))\n"
            "failed = sum(OUTCOMES.get(n) in ('fail', 'unreachable') for n in picked)\n"
            "skipped = sum(OUTCOMES.get(n) == 'skip' for n in picked)\n"
            "print(f'{len(picked) - failed - skipped} passed, {failed} failed, {skipped} skipped')\n"
            "sys.exit(1 if failed else 0)\n")

    def _run_models(self, run_all_source: str, models: list[str],
                    **extra) -> tuple[SimpleNamespace, dict[str, list[str] | None]]:
        """api.run() for these models, by default on a pull request's Windows
        XRT job (extra sets the ctx's fields): the job's ctx and the
        arguments each model's run_all.py got (None: it did not run)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir()
            tests = root / "src" / "test"
            (tests / "openai_api_test").mkdir(parents=True)
            (tests / "openai_usage").mkdir(parents=True)
            (tests / "openai_api_test" / "run_all.py").write_text(run_all_source, encoding="utf-8")
            (tests / "openai_api_test" / "test_auto_model.py").write_text("", encoding="utf-8")
            (tests / "openai_usage" / "test_usage_contract.py").write_text(
                'TIER = "core"\nprint("Test 1: non-stream")\nprint("Test 1 PASSED")\n'
                'print("Test 2: stream")\nprint("Test 2 PASSED")\n', encoding="utf-8")

            @contextmanager
            def fake_server(name: str, args: list[str] | None = None, env: dict | None = None):
                log = out_dir / f"server-{name}.log"
                log.write_text("", encoding="utf-8")
                yield _FakeServer(log, env=env, args=args)

            results: list = []
            fields = dict(
                tier="pr", label="windows-xrt", out_dir=out_dir, flm_bin="flm", request_timeout=30.0,
                repo_root=root, results=results, server=fake_server, record=results.append,
                deselected=[], case=lambda *a, **kw: _FakeCase(),
                not_attempted=lambda *a, **kw: self.fail(f"unexpected not_attempted: {a}"),
                plan=SimpleNamespace(suite=lambda name: list(models),
                                     model=lambda m: SimpleNamespace(always_thinks=False,
                                                                     reasoning_budget=None)))
            ctx = SimpleNamespace(**{**fields, **extra})
            with mock.patch.object(api, "test_auto_model_rules_only"), \
                    contextlib.redirect_stdout(io.StringIO()):
                api.run(ctx)
            argv: dict[str, list[str] | None] = {}
            for model in models:
                log = out_dir / f"api-run_all-{model.replace(':', '_')}.log"
                argv[model] = (json.loads(next(l for l in log.read_text(encoding="utf-8").splitlines()
                                               if l.startswith("ARGV "))[5:]) if log.is_file() else None)
            return ctx, argv

    def test_the_nightly_windows_rule_reaches_run_all_and_the_report(self) -> None:
        cases = {"test_errors.server_still_serves": ("core", "model"),
                 "test_errors.unknown_model": ("variant", "model"),
                 "test_images.webp_data_url": ("variant", "model"),
                 "test_images.over_pixel_limit": ("full", "model")}
        with mock.patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            ctx, argv = self._run_models(self.selecting_run_all(cases), ["qwen3:0.6b", "qwen3:4b", "gemma4-it:e2b"],
                                         tier="full", sensitive={"os"})
        os_core = ["--tier", "core", "--sensitive", "os"]
        self.assertEqual(argv["qwen3:0.6b"][-2:], EVERY_CI_TIER)
        self.assertEqual(argv["qwen3:4b"][-4:], os_core)
        # test_models is not among this run_all.py's MODULES, so only test_images reaches --all-tiers.
        self.assertEqual(argv["gemma4-it:e2b"][-6:], os_core + ["--all-tiers", "test_images"])
        why = api.NIGHTLY_WINDOWS_WHY
        self.assertEqual(sorted((d["model"], d["case"], d["tier"], d["why"]) for d in ctx.deselected), [
            ("gemma4-it:e2b", "test_errors.unknown_model", "variant", why),
            ("qwen3:4b", "test_errors.unknown_model", "variant", why),
            ("qwen3:4b", "test_images.over_pixel_limit", "full", why),
            ("qwen3:4b", "test_images.webp_data_url", "variant", why)])
        # The usage script is core: it runs on every model.
        self.assertEqual(sorted({r.model for r in ctx.results if r.case.startswith("usage.")}),
                         ["gemma4-it:e2b", "qwen3:0.6b", "qwen3:4b"])
        # The summary counts them apart: no other tier runs them, Linux XRT does.
        from npu_test import harness
        report = {"label": "windows-xrt", "tier": "full", "flm_version": "v", "suites": ["api"], "seconds": 60,
                  "counts": {"pass": 1, "fail": 0, "warn": 0, "skip": 0}, "results": [],
                  "deselected": ctx.deselected + [{"suite": "api", "case": "m", "model": "qwen3:4b",
                                                   "tier": "manual", "why": api.MANUAL_WHY}]}
        self.assertIn(" 1 manual cases no CI job runs and 3 cases left to the Linux XRT nightly on 2 models "
                      "(results.json", harness.render_markdown(report))

    # Cases of both scopes, for the scope-once runs below.
    ONCE_CASES = {"test_errors.unknown_model": ("variant", "once"),
                  "test_errors.refused": ("core", "once"),
                  "test_errors.server_still_serves": ("core", "model"),
                  "test_images.not_an_image": ("variant", "once"),
                  "test_images.webp_data_url": ("variant", "model"),
                  "test_images.vision_only": ("variant", "once"),
                  "test_images.crashed": ("variant", "once")}

    def once_rows(self, ctx) -> dict[tuple[str, str], str]:
        """(model, case) -> why of the scope-once rows ctx.deselected has."""
        return {(d["model"], d["case"]): d["why"] for d in ctx.deselected if d["why"].startswith("scope once:")}

    def test_a_case_of_scope_once_runs_with_the_first_model_that_runs_it(self) -> None:
        """Each case anchors on its own run: a PASS, or a FAIL that reached
        the server. One that skipped (vision_only on a text model) or never
        reached the server (crashed) runs on the next model; the later ones
        leave each out naming the model it ran with."""
        outcomes = {"text:1b": {"test_errors.refused": "fail", "test_images.vision_only": "skip",
                                "test_images.crashed": "unreachable"}}
        for tier in ("pr", "full"):
            with self.subTest(tier=tier):
                ctx, argv = self._run_models(self.selecting_run_all(self.ONCE_CASES, outcomes),
                                             ["text:1b", "vision:2b", "third:3b"], tier=tier,
                                             label="linux-xrt-portable")
                self.assertNotIn("--skip-once", argv["text:1b"])
                first = ["test_errors.refused", "test_errors.unknown_model", "test_images.not_an_image"]
                self.assertEqual(argv["vision:2b"][-2:], ["--skip-once", ",".join(first)])
                self.assertEqual(argv["third:3b"][-2:], ["--skip-once", ",".join(
                    sorted(first + ["test_images.crashed", "test_images.vision_only"]))])
                why = api.ONCE_WHY.format
                self.assertEqual(self.once_rows(ctx), {
                    **{(m, n): why(model="text:1b") for m in ("vision:2b", "third:3b") for n in first},
                    ("third:3b", "test_images.vision_only"): why(model="vision:2b"),
                    ("third:3b", "test_images.crashed"): why(model="vision:2b")})
                # Every case of scope model runs on every model.
                ran = {(r.model, r.case) for r in ctx.results}
                for model in ("text:1b", "vision:2b", "third:3b"):
                    self.assertIn((model, "test_images.webp_data_url"), ran)
        # The summary counts them as run, with one model.
        from npu_test import harness
        report = {"label": "l", "tier": "full", "flm_version": "v", "suites": ["api"], "seconds": 60,
                  "counts": {"pass": 1, "fail": 0, "warn": 0, "skip": 0}, "results": [],
                  "deselected": ctx.deselected}
        self.assertIn(" 5 cases of scope once run with one model only (results.json",
                      harness.render_markdown(report))
        self.assertNotIn("left to another tier", harness.render_markdown(report))

    def test_a_cut_selection_anchors_nothing(self) -> None:
        """A --core-only-models smoke model and a broad change's capped pick
        run fewer cases than the job's other models: what they ran does not
        stand for the job, so the next model runs it and anchors it."""
        cases = self.selecting_run_all(self.ONCE_CASES)
        for name, extra in (
            ("core-only", {"label": "windows-hipep-npu-runners", "primary": True,
                           "core_only_models": {"first:1b"}}),
            ("capped", {"plan": SimpleNamespace(suite=lambda name: ["first:1b", "second:2b", "third:3b"],
                                                model=lambda m: SimpleNamespace(always_thinks=False,
                                                                                reasoning_budget=None),
                                                api_capped=lambda: {"first:1b"})}),
        ):
            with self.subTest(name):
                ctx, argv = self._run_models(cases, ["first:1b", "second:2b", "third:3b"], **extra)
                self.assertNotIn("--skip-once", argv["second:2b"])
                self.assertIn("--skip-once", argv["third:3b"])
                self.assertEqual({why for (model, _), why in self.once_rows(ctx).items()},
                                 {api.ONCE_WHY.format(model="second:2b")})

    def test_a_lines_capped_model_leaves_out_the_cases_of_scope_once(self) -> None:
        """Every model of a Test models line is added, but a capped one
        runs fewer cases: it anchors none of scope once, and leaves out
        those an earlier model ran, as any model does; its other left-out
        cases name the line (LINE_CORE_WHY)."""
        cases = self.selecting_run_all(self.ONCE_CASES)
        models = ["first:1b", "second:2b", "third:3b"]
        plan = SimpleNamespace(suite=lambda name: list(models), api_capped=lambda: set(),
                               model=lambda m: SimpleNamespace(always_thinks=False, reasoning_budget=None),
                               line_api_caps=lambda: {"first:1b": "core", "third:3b": "core"})
        ctx, argv = self._run_models(cases, models, plan=plan, added=lambda m: True, label="linux-xrt-portable")
        self.assertEqual(argv["first:1b"][-2:], ["--tier", "core"])
        self.assertNotIn("--skip-once", argv["first:1b"])
        self.assertEqual(argv["second:2b"][-2:], EVERY_CI_TIER)
        once = sorted(n for n, (_, scope) in self.ONCE_CASES.items() if scope == "once")
        self.assertEqual(argv["third:3b"][-2:], ["--skip-once", ",".join(once)])
        self.assertEqual(self.once_rows(ctx), {("third:3b", n): api.ONCE_WHY.format(model="second:2b")
                                               for n in once})
        for model in ("first:1b", "third:3b"):
            with self.subTest(model=model):
                self.assertEqual({d["why"] for d in ctx.deselected if d["model"] == model}
                                 - {api.ONCE_WHY.format(model="second:2b")}, {api.LINE_CORE_WHY})
        self.assertFalse([d for d in ctx.deselected if d["model"] == "second:2b"])
        # The usage script is core: every model runs it.
        self.assertEqual(sorted({r.model for r in ctx.results if r.case.startswith("usage.")}), models)

    def test_an_added_model_and_a_changed_module_run_every_case(self) -> None:
        cases = self.selecting_run_all(self.ONCE_CASES)
        ctx, argv = self._run_models(cases, ["a:1b", "new:2b", "c:3b"], added=lambda m: m == "new:2b")
        self.assertNotIn("--skip-once", argv["new:2b"])
        self.assertEqual({m for m, _ in self.once_rows(ctx)}, {"c:3b"})
        # A module the change touches runs every case on every model, its once cases too.
        ctx, argv = self._run_models(cases, ["a:1b", "b:2b"], api_modules=["test_errors"])
        self.assertEqual(argv["b:2b"][-2:], ["--skip-once", "test_images.crashed,test_images.not_an_image,"
                                                            "test_images.vision_only"])
        self.assertFalse({n for _, n in self.once_rows(ctx) if n.startswith("test_errors.")})

    def test_without_the_case_tiers_every_model_runs_every_case(self) -> None:
        """A release and the rollback (FLM_CASE_TIERS=off, ctx.case_tiers
        False) run every case on every model, as the install tier does."""
        cases = self.selecting_run_all(self.ONCE_CASES)
        for extra, env in (({"case_tiers": False}, {}), ({}, {"FLM_CASE_TIERS": "off"}),
                           ({"tier": "install"}, {})):
            with self.subTest(extra=extra, env=env), mock.patch.dict(os.environ, env):
                ctx, argv = self._run_models(cases, ["a:1b", "b:2b"], **extra)
                self.assertNotIn("--skip-once", argv["b:2b"])
                self.assertEqual(self.once_rows(ctx), {})

    def test_once_per_job_follows_the_harness(self) -> None:
        from npu_test import harness
        with tempfile.TemporaryDirectory() as tmp:
            for tier, case_tiers, expected in (("pr", True, True), ("full", True, True), ("install", True, False),
                                               ("pr", False, False), ("full", False, False)):
                with self.subTest(tier=tier, case_tiers=case_tiers):
                    ctx = harness.Context(flm_bin="flm", label="x", tier=tier, plan=None, out_dir=Path(tmp),
                                          request_timeout=1, case_tiers=case_tiers)
                    self.assertEqual(ctx.once_only(), expected)
                    self.assertEqual(api.once_per_job(ctx), expected)
            ctx = harness.Context(flm_bin="flm", label="x", tier="full", plan=None, out_dir=Path(tmp),
                                  request_timeout=1)
            with mock.patch.dict(os.environ, {"FLM_CASE_TIERS": "off"}):
                self.assertFalse(api.once_per_job(ctx))

    def test_the_listing_carries_each_cases_scope(self) -> None:
        tags = api.case_tags(API_TESTS / "run_all.py", [])
        self.assertEqual(tags["test_errors.bad_tool_choice_string"], ("core", "once"))
        self.assertEqual(tags["test_errors.server_still_serves"], ("core", "model"))
        self.assertEqual(api.list_cases(API_TESTS / "run_all.py", []),
                         {name: tier for name, (tier, _) in tags.items()})
        sel = api.CaseSelection(None, None)
        sel.skip_once = ["test_errors.bad_tool_choice_string", "test_errors.server_still_serves"]
        self.assertEqual(sel.args(), EVERY_CI_TIER + ["--skip-once", ",".join(sel.skip_once)])
        picked = api.list_cases(API_TESTS / "run_all.py", sel.args())
        # Only a case of scope once leaves by being named.
        self.assertNotIn("test_errors.bad_tool_choice_string", picked)
        self.assertIn("test_errors.server_still_serves", picked)

    def test_only_modules_run_all_runs_reach_all_tiers(self) -> None:
        """A changed module run_all.py does not run (test_backend_metadata)
        never reaches --all-tiers, which run_all.py would refuse."""
        listing = "test_connections.server_still_serves tier=core scope=model"
        ctx, argv = self._run_suite(self.FAKE_RUN_ALL.format(list=listing),
                                    api_modules=["test_backend_metadata", "test_connections"])
        self.assertEqual(argv[-2:], ["--all-tiers", "test_connections"])
        self.assertFalse(any(r.status == api.WARN for r in ctx.results), ctx.results)
        # With no MODULES list to check against, no module reaches --all-tiers,
        # and the job says so.
        source = self.FAKE_RUN_ALL.format(list=listing).replace("MODULES = ", "OTHER = ")
        ctx, argv = self._run_suite(source, api_modules=["test_connections"])
        self.assertNotIn("--all-tiers", argv)
        warns = [r for r in ctx.results if r.status == api.WARN]
        self.assertEqual([(r.suite, r.case, r.model) for r in warns], [("api", "case_listing", "qwen3:0.6b")])
        self.assertIn("no MODULES list in run_all.py", warns[0].detail)

    def test_modules_importing_a_changed_one_run_every_case(self) -> None:
        """A changed module's helpers run in the run_all.py modules that
        import them: those reach --all-tiers too, even when the changed
        module is not one run_all.py runs (test_two_devices)."""
        listing = "test_connections.server_still_serves tier=core scope=model"
        ctx, argv = self._run_suite(self.FAKE_RUN_ALL.format(list=listing), modules={
            "test_two_devices": "def read_stream():\n    pass\n",
            "test_connections": "from test_two_devices import read_stream\n",
        }, api_modules=["test_two_devices"])
        self.assertEqual(argv[-2:], ["--all-tiers", "test_connections"])
        self.assertFalse(any(r.status == api.WARN for r in ctx.results), ctx.results)

    def test_with_importers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, source in {
                "test_c": "def f():\n    pass\n",
                "test_b": "from test_c import f as g\n",
                "test_a": "import test_b as b\n",
                "test_d": "import flm_api\nfrom fixtures import user\n",
                "test_e": "def broken(:\n",
                "helper": "from test_c import f\n",  # not a test module
            }.items():
                (d / f"{name}.py").write_text(source, encoding="utf-8")
            # Through test_b, test_a uses test_c's helper too.
            self.assertEqual(api.with_importers(d, ["test_c"]), ["test_c", "test_a", "test_b"])
            self.assertEqual(api.with_importers(d, ["test_b", "openai_usage"]),
                             ["test_b", "openai_usage", "test_a"])
            self.assertEqual(api.with_importers(d, ["test_d"]), ["test_d"])
            self.assertEqual(api.with_importers(d, []), [])
        # The real modules: test_logprobs's helpers are test_sampling's and
        # test_continue_final_message's; test_two_devices's are test_connections's.
        self.assertEqual(api.with_importers(API_TESTS, ["test_logprobs"]),
                         ["test_logprobs", "test_continue_final_message", "test_sampling"])
        self.assertEqual(api.with_importers(API_TESTS, ["test_two_devices"]),
                         ["test_two_devices", "test_connections"])

    def test_a_failed_listing_is_a_warning(self) -> None:
        """When run_all.py --list fails, the job cannot report what it leaves
        out; it records a WARN for the model rather than an empty list."""
        ctx, argv = self._run_suite(self.FAKE_RUN_ALL.format(list=None))
        self.assertEqual(argv[-4:], ["--tier", "core,variant", "--sensitive", "os"])
        warns = [r for r in ctx.results if r.status == api.WARN]
        self.assertEqual([(r.suite, r.case, r.model) for r in warns], [("api", "case_listing", "qwen3:0.6b")])
        self.assertIn("exited 1: cannot import test_x", warns[0].detail)
        self.assertIn("the cases this job leaves out are not reported", warns[0].detail)
        # The cases still ran.
        self.assertIn(("test_connections.server_still_serves", PASS),
                      [(r.case, r.status) for r in ctx.results])

    def test_deselected_cases_are_reported(self) -> None:
        """What run_all.py --list picks with and without the job's arguments,
        on the real modules: the difference goes to ctx.deselected."""
        run_all = API_TESTS / "run_all.py"
        every = api.list_cases(run_all, [])
        self.assertGreater(len(every), 200)
        manual = {n for n, t in every.items() if t == "manual"}
        self.assertEqual(len(manual), 18)
        for ctx, left_out in (
            # The nightly leaves out the manual cases only.
            (_ctx(tier="full", deselected=[]), manual),
            # A pull request on Windows XRT: the full cases but the os ones, and the manual ones.
            (_ctx(label="windows-xrt", deselected=[]),
             {n for n, t in every.items() if t in ("full", "manual")} - {
                 "test_device_load.activity_belongs_to_the_serving_process"}),
            # A changed module runs all of its cases but the manual ones.
            (_ctx(api_modules=["test_device_load", "test_connections"], deselected=[]),
             {n for n, t in every.items() if t in ("full", "manual")
              and not (n.startswith(("test_device_load.", "test_connections.")) and t == "full")}),
        ):
            with self.subTest(tier=ctx.tier, label=ctx.label):
                picked = api.list_cases(run_all, api.case_selection(ctx).args())
                api.deselect(ctx, "m:1b", every, picked)
                self.assertEqual({d["case"] for d in ctx.deselected}, left_out)
                for d in ctx.deselected:
                    self.assertEqual((d["suite"], d["model"], d["tier"]), ("api", "m:1b", every[d["case"]]))
                    self.assertEqual(d["why"], api.MANUAL_WHY if d["tier"] == "manual" else f"{d['tier']} tier")
        # A listing that failed reports nothing rather than everything.
        ctx = _ctx(deselected=[])
        api.deselect(ctx, "m:1b", every, None)
        self.assertEqual(ctx.deselected, [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(api.list_cases(run_all, ["--tier", "nightly"]))

    def test_the_summary_counts_manual_cases_apart(self) -> None:
        from npu_test import harness

        def row(case: str, tier: str, model: str = "m:1b") -> dict:
            return {"suite": "api", "case": case, "model": model, "tier": tier}

        report = {"label": "l", "tier": "full", "flm_version": "v", "suites": ["api"], "seconds": 60,
                  "counts": {"pass": 1, "fail": 0, "warn": 0, "skip": 0}, "results": [],
                  "deselected": [row("a", "manual"), row("b", "manual"), row("c", "full")]}
        self.assertIn("1 cases left to another tier and 2 manual cases no CI job runs (results.json",
                      harness.render_markdown(report))
        report["deselected"] = report["deselected"][:2]
        self.assertIn(" 2 manual cases no CI job runs (results.json", harness.render_markdown(report))
        # deselected has a row per model; the summary counts distinct cases
        # (a 3-model HIPEP job read "18 ... and 39 manual" for 6 + 13).
        report["deselected"] = [row(c, t, m) for m in ("m:1b", "n:2b", "o:3b")
                                for c, t in (("a", "manual"), ("b", "manual"), ("c", "full"))]
        self.assertIn(" 1 cases left to another tier and 2 manual cases no CI job runs (results.json",
                      harness.render_markdown(report))
        # The same case name in two suites is two cases.
        report["deselected"] = [row("c", "full"), {**row("c", "full"), "suite": "chat"}]
        self.assertIn(" 2 cases left to another tier (results.json", harness.render_markdown(report))

    def test_a_capped_pick_reports_its_left_out_cases_as_capped(self) -> None:
        """A broad change's capped pick lists the cases of the modules it does
        not run with CAPPED_WHY, not their tier's, and the summary counts the
        capped models apart from the tier deselections."""
        from npu_test import harness
        run_all = API_TESTS / "run_all.py"
        every = api.list_cases(run_all, [])
        ctx = _ctx(label="windows-xrt", deselected=[], plan=SimpleNamespace(api_capped=lambda: {"m:1b"}),
                   api_modules=["test_aux_endpoints"])
        sel = api.case_selection(ctx, "m:1b")
        picked = api.list_cases(run_all, sel.args())
        self.assertTrue(picked)
        self.assertTrue(all(n.split(".")[0] in ("test_response_shape", "test_aux_endpoints") for n in picked))
        run_modules = set(sel.only_modules) | set(sel.modules)
        api.deselect(ctx, "m:1b", every, picked, run_modules)
        for d in ctx.deselected:
            module = d["case"].split(".")[0]
            if d["tier"] == "manual":
                self.assertEqual(d["why"], api.MANUAL_WHY)
            elif module in run_modules:
                self.assertEqual(d["why"], f"{d['tier']} tier")
            else:
                self.assertEqual(d["why"], api.CAPPED_WHY)
        self.assertTrue(any(d["why"] == api.CAPPED_WHY for d in ctx.deselected))
        report = {"label": "l", "tier": "pr", "flm_version": "v", "suites": ["api"], "seconds": 60,
                  "counts": {"pass": 1, "fail": 0, "warn": 0, "skip": 0}, "results": [],
                  "deselected": ctx.deselected}
        self.assertIn("api capped on 1 models of a broad change", harness.render_markdown(report))

    def test_a_lines_capped_models_report_their_left_out_cases_apart(self) -> None:
        """On the real modules: a line's core-capped model leaves out its
        variant and full cases with LINE_CORE_WHY; a shape-capped one the
        other modules' with LINE_CAPPED_WHY; an extra model with
        EXTRA_CORE_WHY. The summary counts each apart from the tiers'."""
        from npu_test import harness
        run_all = API_TESTS / "run_all.py"
        every = api.list_cases(run_all, [])
        ctx = _ctx(label="windows-xrt", deselected=[], added=lambda m: True,
                   plan=self.line_plan({"core:1b": "core", "shape:2b": "shape"}, ["extra:3b"]))
        sensitive = set(api.list_cases(run_all, ["--sensitive", "os"]))
        for model in ("core:1b", "shape:2b", "extra:3b"):
            sel = api.case_selection(ctx, model)
            picked = api.list_cases(run_all, sel.args())
            run_modules = None if sel.only_modules is None else set(sel.only_modules) | set(sel.modules)
            api.deselect(ctx, model, every, picked, run_modules, sel.why, capped_why=sel.capped_why)
            self.assertFalse(sensitive - set(picked) - {n for n in sensitive if run_modules is not None
                                                        and n.split(".")[0] not in run_modules})
        for d in ctx.deselected:
            module = d["case"].split(".")[0]
            with self.subTest(model=d["model"], case=d["case"]):
                if d["tier"] == "manual":
                    self.assertEqual(d["why"], api.MANUAL_WHY)
                elif d["model"] == "core:1b":
                    self.assertNotEqual(d["tier"], "core")
                    self.assertEqual(d["why"], api.LINE_CORE_WHY)
                elif d["model"] == "extra:3b":
                    self.assertEqual(d["why"], api.EXTRA_CORE_WHY)
                elif module == "test_response_shape":
                    self.assertEqual(d["why"], f"{d['tier']} tier")
                else:
                    self.assertEqual(d["why"], api.LINE_CAPPED_WHY)
        self.assertTrue(api.LINE_CORE_WHY.startswith(api.LINE_PREFIX))
        self.assertTrue(api.LINE_CAPPED_WHY.startswith(api.LINE_PREFIX))
        self.assertTrue(api.EXTRA_CORE_WHY.startswith(api.EXTRA_PREFIX))
        report = {"label": "l", "tier": "pr", "flm_version": "v", "suites": ["api"], "seconds": 60,
                  "counts": {"pass": 1, "fail": 0, "warn": 0, "skip": 0}, "results": [],
                  "deselected": ctx.deselected}
        summary = harness.render_markdown(report)
        self.assertIn("api capped on 2 later models of their family on the Test models line and api core cases only "
                      "on 1 extra models (results.json", summary)
        # Only the shape-capped model's response shape cases are left to another tier.
        left = {d["case"] for d in ctx.deselected if d["why"].endswith(" tier")}
        self.assertTrue(all(n.startswith("test_response_shape.") for n in left))
        self.assertEqual(f" {len(left)} cases left to another tier" in summary, bool(left))

    def test_the_nightly_measures_device_load_on_windows_xrt_and_hipep(self) -> None:
        """The #1160 guard (test_device_load.activity_belongs_to_the_serving_process)
        gets FLM_TEST_DEVICE_LOAD, naming the model's device, on those nightly jobs only."""
        plan = SimpleNamespace(model=lambda m: SimpleNamespace(
            backend="oga-hipep" if "hipep" in m else "flm"))
        for tier, label, model, env in (
            ("full", "windows-xrt", "qwen3:0.6b", {"FLM_TEST_DEVICE_LOAD": "npu"}),
            ("full", "windows-hipep-halo", "qwen3.8-oga-hipep:27b", {"FLM_TEST_DEVICE_LOAD": "gpu"}),
            ("pr", "windows-xrt", "qwen3:0.6b", {}),
            ("pr", "windows-hipep-halo", "qwen3.8-oga-hipep:27b", {}),
            ("full", "windows-hrx", "qwen3:0.6b", {}),
            ("full", "linux-xrt-portable", "qwen3:0.6b", {}),
        ):
            with self.subTest(tier=tier, label=label):
                self.assertEqual(api.device_load_env(_ctx(tier=tier, label=label, plan=plan), model), env)

    def test_a_pull_request_that_changes_the_device_load_module_measures_it(self) -> None:
        """A pull request that changes test_device_load.py runs the #1160 guard
        (every case of a changed module), so its Windows XRT and HIPEP jobs get
        FLM_TEST_DEVICE_LOAD too; another changed module does not."""
        plan = SimpleNamespace(model=lambda m: SimpleNamespace(
            backend="oga-hipep" if "hipep" in m else "flm"))
        for modules, label, model, env in (
            (["test_device_load"], "windows-xrt", "qwen3:0.6b", {"FLM_TEST_DEVICE_LOAD": "npu"}),
            (["test_x", "test_device_load"], "windows-hipep-npu-runners", "qwen3.8-oga-hipep:27b",
             {"FLM_TEST_DEVICE_LOAD": "gpu"}),
            (["test_device_load"], "linux-xrt-portable", "qwen3:0.6b", {}),
            (["test_device_load"], "windows-hrx", "qwen3:0.6b", {}),
            (["test_connections"], "windows-xrt", "qwen3:0.6b", {}),
            ([], "windows-xrt", "qwen3:0.6b", {}),
        ):
            with self.subTest(modules=modules, label=label):
                ctx = _ctx(tier="pr", label=label, plan=plan, api_modules=modules)
                self.assertEqual(api.device_load_env(ctx, model), env)


class ApiModulesPlumbing(unittest.TestCase):
    """changes.py api_modules reaches the api suite as ctx.api_modules: the
    detect-changes action, Build and Test's changes job and the test jobs
    that run the api suite, the npu-test action, run.py --api-modules."""

    def setUp(self) -> None:
        # As in ApiCaseSelection: no switch of the run that runs these tests
        # leaks in. A release run sets FLM_CASE_TIERS=off for the whole
        # workflow, which would make case_selection() pick every tier.
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("CI_MQ_LIVE", "FLM_CASE_TIERS", "GITHUB_EVENT_NAME"):
            os.environ.pop(name, None)

    def test_the_workflow_and_actions_hand_it_on(self) -> None:
        detect = (REPO / ".github/actions/detect-changes/action.yml").read_text(encoding="utf-8")
        self.assertIn("  api-modules:\n", detect)
        self.assertIn("value: ${{ steps.changes.outputs.api_modules }}", detect)
        action = (REPO / ".github/actions/npu-test/action.yml").read_text(encoding="utf-8")
        self.assertIn("\n  api-modules:\n", action)
        self.assertEqual(action.count("API_MODULES: ${{ inputs.api-modules }}"), 2)
        self.assertIn('[ -n "${API_MODULES}" ] && args+=(--api-modules "${API_MODULES}")', action)
        self.assertIn('if ($env:API_MODULES) { $cmdArgs += "--api-modules=$env:API_MODULES" }', action)
        workflow = (REPO / ".github/workflows/build-and-test.yml").read_text(encoding="utf-8")
        self.assertIn("      api-modules: ${{ steps.packaging.outputs.weekly != 'true' && "
                      "steps.detect.outputs.api-modules || '' }}\n", workflow)

        def with_block(label: str) -> str:
            start = workflow.index(f"          label: {label}\n")
            return workflow[start:workflow.index("\n\n", start)]
        # Every job whose suites can include api; the HRX packages' hrx-suites never do.
        # A portable test job's label is its part's (the api suite runs in the rest part).
        for label in ("${{ matrix.part == 'chat' && 'linux-xrt-portable-chat' || 'linux-xrt-portable' }}",
                      "${{ matrix.part == 'chat' && 'windows-xrt-chat' || 'windows-xrt' }}",
                      "windows-hipep-${{ matrix.id }}"):
            with self.subTest(label=label):
                self.assertIn("api-modules: ${{ needs.changes.outputs.api-modules }}", with_block(label))
        self.assertEqual(workflow.count("api-modules: ${{ needs.changes.outputs.api-modules }}"), 3)

    def test_run_py_sets_the_context(self) -> None:
        from npu_test import harness, run
        self.assertEqual(run.parse_args(["--label", "x"]).api_modules, "")
        args = run.parse_args(["--label", "x", "--api-modules", "test_errors, openai_usage"])
        self.assertEqual(args.api_modules, "test_errors, openai_usage")
        source = (HERE.parent / "npu_test" / "run.py").read_text(encoding="utf-8")
        self.assertIn('ctx.api_modules = [m.strip() for m in args.api_modules.split(",") if m.strip()]',
                      source)
        with tempfile.TemporaryDirectory() as tmp:
            ctx = harness.Context(flm_bin="flm", label="x", tier="pr", plan=None, out_dir=Path(tmp),
                                  request_timeout=1)
            self.assertEqual(ctx.api_modules, [])
            ctx.api_modules = ["test_errors", "openai_usage"]
            sel = api.case_selection(ctx)
            self.assertEqual(sel.args(), ["--tier", "core,variant", "--all-tiers", "test_errors"])
            self.assertTrue(sel.runs_usage("full"))
            # Off the pr tier every case of a CI tier runs anyway.
            ctx.tier = "full"
            self.assertEqual(api.case_selection(ctx).args(), EVERY_CI_TIER)


# ---------------------------------------------------------------- case tags

REPO = HERE.parents[2]
API_TESTS = REPO / "src" / "test" / "openai_api_test"
USAGE_SCRIPT = REPO / "src" / "test" / "openai_usage" / "test_usage_contract.py"

def case_modules() -> list:
    """Every module of src/test/openai_api_test that defines cases."""
    if str(API_TESTS) not in sys.path:
        sys.path.append(str(API_TESTS))
    names = sorted(p.stem for p in API_TESTS.glob("test_*.py")
                   if "flm_api.collect(" in p.read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):
        return [importlib.import_module(n) for n in names]


class ApiCaseTags(unittest.TestCase):
    """Every API case says where CI runs it (flm_api.TIERS) and, if it
    touches the OS, whether that makes it OS-sensitive."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.modules = case_modules()
        cls.flm_api = importlib.import_module("flm_api")
        cls.run_all = importlib.import_module("run_all")

    def test_every_case_declares_a_tier(self) -> None:
        missing = [f"{m.__name__}.{f.__name__}" for m in self.modules for f in m.CASES
                   if not getattr(f, "tier_declared", False)]
        self.assertEqual(missing, [], "give each @case a tier: @case(tier=\"core\"|\"variant\"|\"full\"|"
                                      "\"manual\"); a new case is full (nightly only) unless it must run on "
                                      "pull requests, or manual if no CI job can give it what it needs")

    def test_manual_cases_say_what_they_need(self) -> None:
        """No CI job runs a manual case (flm_api.CI_TIERS leaves it out, and
        --sensitive does not pick it), so its docstring says what would."""
        f = self.flm_api
        self.assertEqual(f.CI_TIERS, tuple(t for t in f.TIERS if t != "manual"))
        tiers = importlib.import_module("test_case_tiers")
        self.assertEqual(f.TIERS, tiers.API_CASE_TIERS)
        manual = {f"{m.__name__}.{c.__name__}": c for m in self.modules for c in m.CASES
                  if c.tier == "manual"}
        unsaid = [name for name, c in manual.items()
                  if not any(l.strip().startswith("Manual: needs ") for l in (c.__doc__ or "").splitlines())]
        self.assertEqual(unsaid, [], "say in the docstring of each manual case, on a line starting "
                                     "\"Manual: needs \", what a run needs to run it")
        # The cases #1404 left on the nightly that no nightly job can run
        # (issue #1410). A case leaves this list when a job gives it what it
        # needs and its tier says which.
        self.assertEqual(set(manual), {
            "test_connections.write_half_close_idle",
            "test_connections.write_half_close_queued",
            "test_models.context_length_follows_ctx_len",
            "test_messages.messages_manual_budget",
            "test_reasoning.openrouter_budget_template_errors",
            "test_response_shape.exact_retry_interleaved_aba_reuses_prompt",
            "test_log_privacy.test_embeddings_input_is_not_logged",
            "test_auto_model.preview_isolation_and_privacy",
            "test_auto_model.default_and_null_preview_match_chat_default",
            "test_auto_model.dual_device_busy_bypass",
            "test_auto_model.pinned_named_promotion_vs_routed_deferred",
            "test_auto_model.two_model_pinned_handoff_and_unavailable_control",
            "test_auto_model.disjoint_capabilities_return_400",
            "test_auto_model.q3_warm_r2t2_default_and_transcription",
            "test_auto_model.tool_image_history_routing",
            # #1327's, which needs a warm qwen3.5 resident on an auto-model server.
            "test_auto_model.candidate_context_fit_tool_history",
            # These two need a one-slot auto-model server and a second chat model.
            "test_auto_model.auto_keeps_model_in_use",
            "test_auto_model.auto_during_first_turn",
        })

    def test_run_all_runs_every_case_module_but_the_manual_ones(self) -> None:
        # test_backend_metadata needs a GPU server (see its docstring); test_rerank
        # needs a reranking server, and the rerank suite runs it; test_tts needs a text-to-speech
        # server, and the tts suite runs it.
        manual = {"test_backend_metadata", "test_rerank", "test_tts"}
        self.assertEqual({m.__name__ for m in self.run_all.MODULES},
                         {m.__name__ for m in self.modules} - manual)
        # What the api suite reads from run_all.py's source to filter --all-tiers.
        self.assertEqual(api.run_all_modules(API_TESTS / "run_all.py"),
                         {m.__name__ for m in self.run_all.MODULES})

    def test_appendix_a_os_cases_are_tagged(self) -> None:
        # The cases a Windows XRT job must always run, whatever their tier.
        expected = {
            "test_connections.dropped_streams_release_their_slot",
            "test_connections.dropped_streams_before_first_chunk",
            "test_connections.dropped_non_streaming_requests",
            "test_connections.idle_and_malformed_connections",
            "test_connections.closed_requests_and_errors_end_the_connection",
            "test_connections.connections_are_reused_up_to_the_cap",
            "test_connections.server_still_serves",
            "test_connections.write_half_close_idle",
            "test_connections.write_half_close_queued",
            "test_http_safety.over_connection_cap_reply_follows_cors",
            "test_request_id.log_join_under_concurrency",
            "test_aux_endpoints.resident_prompt",
            "test_device_load.device_load_snapshot",
            "test_device_load.activity_belongs_to_the_serving_process",
        }
        got = {f"{m.__name__}.{f.__name__}" for m in self.modules for f in m.CASES if "os" in f.sensitive}
        self.assertEqual(got, expected)

    def test_the_usage_script_declares_a_tier(self) -> None:
        self.assertIn(api.usage_tier(USAGE_SCRIPT), self.flm_api.TIERS)

    def test_the_cases_of_scope_once(self) -> None:
        """A case of scope once runs with one model per job (suites/api.py
        ONCE_WHY): the list is pinned, so a case joins or leaves it on
        purpose. What each model's own code runs stays per model."""
        once = {f"{m.__name__}.{f.__name__}" for m in self.modules for f in m.CASES if f.scope == "once"}
        expected = {
            "test_auto_model": ["off_by_default_contract"],
            "test_aux_endpoints": ["discovery"],
            # Tagged by #1404: no chat request, so no model's code.
            "test_connections": ["closed_requests_and_errors_end_the_connection", "idle_and_malformed_connections"],
            "test_device_load": ["activity_belongs_to_the_serving_process", "device_load_snapshot",
                                 "legacy_npu_status_remains_available"],
            "test_errors": ["bad_response_format_type", "bad_tool_choice_object", "bad_tool_choice_string",
                            "function_without_tools", "invalid_generation_parameters",
                            "invalid_parameters_precede_model_selection", "json_schema_without_schema",
                            "required_without_tools", "shape_follows_route", "unknown_function", "unknown_model",
                            "wrong_type_is_400"],
            "test_http_safety": ["any_origin_mode_is_wildcard", "cancel_rejects_non_string_request_id",
                                 "cors_off_writes_no_cors_headers", "foreign_host_refused", "foreign_origin_refused",
                                 "local_page_preflight_passes", "missing_fields_are_400_and_the_server_lives",
                                 "non_string_request_id_keeps_threads", "not_found_is_json",
                                 "over_connection_cap_reply_follows_cors", "query_and_trailing_slash_route"],
            "test_images": ["empty_url", "image_outside_user_message", "malformed_audio_fields",
                            "malformed_known_text", "malformed_parts", "media_validation_precedes_model_load",
                            "not_an_image", "not_base64", "one_bad_image_refuses_the_request", "over_pixel_limit",
                            "remote_url", "truncated_png", "unsupported_formats"],
            "test_logprobs": ["bad_logprobs", "bad_top_logprobs", "top_logprobs_needs_logprobs"],
            "test_messages": ["messages_browser_preflight", "messages_errors", "messages_invalid_image",
                              "messages_unknown_model", "messages_unsupported_budget"],
            "test_models": ["a_vision_model_lists_images_and_a_text_model_does_not", "every_entry_has_the_fields"],
            "test_request_id": ["cors_and_preflight_reuse", "log_join_under_concurrency",
                                "normalized_scope_and_errors", "retry_and_stream"],
            "test_responses": ["background_is_refused", "conversation_is_refused", "null_and_defaults_are_unset",
                               "previous_response_id_is_refused", "rejects_mixed_tool_lists",
                               "store_does_not_create_a_lookup_route", "unfinished_parallel_group_rejects_new_call",
                               "unknown_model_is_not_a_route_miss", "unsupported_controls_are_refused"],
            "test_sampling": ["bad_repeat_last_n", "bad_seed"],
        }
        self.assertEqual(once, {f"{m}.{f}" for m, names in expected.items() for f in names})
        # The cases of test_connections that send a chat request reach each
        # model's own code: its cancel checks (#608), the slots its requests
        # hold, its Ollama route. So do continue_final_message, the grammar
        # its tokenizer compiles and its route's logging.
        per_model = {f"test_connections.{f.__name__}" for f in importlib.import_module("test_connections").CASES
                     if f.scope != "once"} | {
            "test_images.legacy_empty_media_is_unset", "test_errors.uncompilable_schema",
            "test_log_privacy.test_generate_prompt_and_system_are_not_logged",
            # It checks qwen3.5:4b alone.
            "test_images.invalid_template_kwargs_still_precede_media"}
        self.assertLessEqual({"test_connections.dropped_streams_release_their_slot",
                              "test_connections.finished_requests_release_their_slot",
                              "test_connections.ollama_failures_end_the_connection"}, per_model)
        self.assertFalse(once & per_model)



class ApiCaseRunner(unittest.TestCase):
    """flm_api's tier, sensitive and module selection, without a server."""

    @classmethod
    def setUpClass(cls) -> None:
        case_modules()
        cls.flm_api = importlib.import_module("flm_api")

    def _cases(self):
        f = self.flm_api

        @f.case(tier="core")
        def a(api):
            pass

        @f.case(tier="variant", sensitive=("os",))
        def b(api):
            pass

        @f.case(tier="full", sensitive=("runtime",))
        def c(api):
            pass

        @f.case
        def d(api):
            pass

        @f.case(tier="manual", sensitive=("os",))
        def e(api):
            pass

        return [a, b, c, d, e]

    def _run(self, **kw) -> tuple[list[str], object]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tally = self.flm_api.run_cases(self._cases(), SimpleNamespace(), **kw)
        return [l.split()[1].rsplit(".", 1)[1] for l in out.getvalue().splitlines()], tally

    def test_an_undeclared_tier_is_full(self) -> None:
        d = self._cases()[3]
        self.assertEqual((d.tier, d.tier_declared), ("full", False))
        self.assertTrue(self._cases()[0].tier_declared)

    def test_bad_tags_are_refused(self) -> None:
        for kw in ({"tier": "nightly"}, {"scope": "job"}, {"sensitive": ("windows",)}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.flm_api.case(**kw)

    def test_selection(self) -> None:
        for kw, expected in (
            ({}, ["a", "b", "c", "d", "e"]),
            ({"tiers": ["core", "variant"]}, ["a", "b"]),
            ({"tiers": ["core"], "sensitive": ["runtime"]}, ["a", "c"]),
            # A manual case is never picked by its sensitivity, as on Windows XRT.
            ({"tiers": ["core"], "sensitive": ["os", "runtime"]}, ["a", "b", "c"]),
            ({"sensitive": ["os"]}, ["b"]),
            ({"tiers": ["full"]}, ["c", "d"]),
            ({"tiers": ["core", "variant", "full"]}, ["a", "b", "c", "d"]),
            ({"tiers": ["manual"]}, ["e"]),
            ({"tiers": ["core", "variant"], "only": "b"}, ["b"]),
            # -k repeated picks the cases matching any of them.
            ({"only": ["b", "d"]}, ["b", "d"]),
            ({"tiers": ["core", "variant"], "only": ["b", "d"]}, ["b"]),
        ):
            with self.subTest(kw=kw):
                ran, tally = self._run(**kw)
                self.assertEqual(ran, expected)
                self.assertEqual(tally.passed, len(expected))

    def test_skip_once_leaves_out_the_named_cases_of_scope_once(self) -> None:
        f = self.flm_api

        @f.case(tier="core", scope="once")
        def once(api):
            pass

        @f.case(tier="core")
        def per_model(api):
            pass

        names = [f.case_name(once), f.case_name(per_model)]
        for kw in ({}, {"tiers": ["core"]}):
            with self.subTest(**kw):
                self.assertFalse(f.selected(once, skip_once=names, **kw))
                self.assertTrue(f.selected(per_model, skip_once=names, **kw))
                self.assertTrue(f.selected(once, skip_once=[], **kw))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            tally = f.run_cases([once, per_model], SimpleNamespace(), skip_once=names)
        self.assertEqual((tally.passed, [l.split()[1] for l in out.getvalue().splitlines()]), (1, [names[1]]))
        # run_all.py: in a module --all-tiers names too.
        script = API_TESTS / "run_all.py"
        listing = subprocess.run(
            [sys.executable, str(script), "--list", "--tier", "core", "--all-tiers", "test_errors",
             "--skip-once", "test_errors.unknown_model,test_errors.server_still_serves"],
            capture_output=True, text=True, encoding="utf-8", cwd=str(API_TESTS), check=True).stdout
        picked = {l.split()[0] for l in listing.splitlines()[:-1]}
        self.assertNotIn("test_errors.unknown_model", picked)
        self.assertIn("test_errors.server_still_serves", picked)
        self.assertIn("test_errors.uncompilable_schema", picked)
        bad = subprocess.run([sys.executable, str(script), "--list", "--skip-once", "unknown_model"],
                             capture_output=True, text=True, cwd=str(API_TESTS))
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("not a case name", bad.stderr)

    def test_result_lines_still_match_the_api_suite_parser(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.flm_api.run_cases(self._cases()[:2], SimpleNamespace(), tiers=["core"], sensitive=["os"])
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertIsNotNone(api.CASE_LINE.match(line), line)

    def test_run_all_list_and_selection_header(self) -> None:
        script = API_TESTS / "run_all.py"
        listing = subprocess.run(
            [sys.executable, str(script), "--list", "--sensitive", "os"],
            capture_output=True, text=True, encoding="utf-8", cwd=str(API_TESTS), check=True).stdout
        lines = listing.splitlines()
        # The 14 os-sensitive cases less the two manual ones (write_half_close_*).
        self.assertEqual(lines[-1], "12 cases")
        self.assertTrue(all("sensitive=os" in l for l in lines[:-1]), listing)
        self.assertFalse(any("tier=manual" in l for l in lines), listing)
        bad = subprocess.run([sys.executable, str(script), "--list", "--tier", "nightly"],
                             capture_output=True, text=True, cwd=str(API_TESTS))
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("not one of core, variant, full, manual", bad.stderr)
        listing = subprocess.run(
            [sys.executable, str(script), "--list", "--modules", "test_device_load"],
            capture_output=True, text=True, encoding="utf-8", cwd=str(API_TESTS), check=True).stdout
        self.assertEqual(listing.splitlines()[-1], "3 cases")
        # --all-tiers: every case of a CI tier in the module, beside --tier's picks elsewhere.
        listing = subprocess.run(
            [sys.executable, str(script), "--list", "--tier", "core", "--all-tiers", "test_device_load,test_connections"],
            capture_output=True, text=True, encoding="utf-8", cwd=str(API_TESTS), check=True).stdout
        names = {l.split()[0]: l for l in listing.splitlines()[:-1]}
        self.assertIn("test_device_load.activity_belongs_to_the_serving_process", names)
        self.assertIn("test_device_load.device_load_snapshot", names)
        self.assertNotIn("test_connections.write_half_close_idle", names)  # manual
        self.assertTrue(all("tier=core" in l for n, l in names.items()
                            if not n.startswith(("test_device_load.", "test_connections."))), listing)
        # The rules-only --auto-model run's -k picks exactly its cases, in its
        # order, and none is manual (which that run would otherwise hide).
        auto_model = API_TESTS / "test_auto_model.py"
        listing = subprocess.run(
            [sys.executable, str(auto_model), "--list",
             *(arg for name in api.AUTO_MODEL_CASES for arg in ("-k", name))],
            capture_output=True, text=True, encoding="utf-8", cwd=str(API_TESTS), check=True).stdout
        lines = listing.splitlines()[:-1]
        self.assertEqual([l.split()[0] for l in lines],
                         [f"test_auto_model.{name}" for name in api.AUTO_MODEL_CASES])
        self.assertFalse(any("tier=manual" in l for l in lines), listing)
        # A model is still needed to run cases.
        none = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                              cwd=str(API_TESTS))
        self.assertNotEqual(none.returncode, 0)
        # Nothing before the first module line becomes a case in the api suite.
        self.assertIsNone(api.CASE_LINE.match("Selected 1 of 2 cases: tiers core, sensitive os, 1 of 1 modules"))


if __name__ == "__main__":
    unittest.main()
