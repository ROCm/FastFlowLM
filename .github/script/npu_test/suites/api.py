"""The OpenAI API contract: runs the live tests in src/test against our server.

src/test/openai_api_test (output parsing, streaming, tools, response_format,
logprobs, sampling, continue_final_message, errors) and
src/test/openai_usage (usage and cache token counts) are standalone scripts
that developers run by hand. Running them here, as subprocesses, keeps one
copy of each check. Every PASS/FAIL/SKIP line they print becomes its own case,
so a failure shows by name in the report rather than as "run_all.py exited 1".
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..harness import FAIL, PASS, SKIP, Result, ServerGone, expect

NAME = "api"
DESCRIPTION = "OpenAI API and usage contract tests from src/test, per model"

# A run_all.py pass is about a minute on qwen3:0.6b; the budget is for large
# models on the full tier, whose answers come after up to 1024 reasoning tokens.
# A model with a larger plan.REASONING_BUDGETS entry gets the longer one: Step
# 3.5 Flash at 4096 tokens takes 34 minutes on one STX Halo and about 80 on the
# CI's, which decodes it at 10 tokens/s rather than 23 (hipep_machines.py gives
# a job that tests such a model the time for it).
RUN_ALL_TIMEOUT = 30 * 60
LONG_REASONING_RUN_ALL_TIMEOUT = 120 * 60
AUTO_MODEL_TIMEOUT = 10 * 60
USAGE_TIMEOUT = 10 * 60

AUTO_MODEL_CASE = "routed_chat_json_sse_headers_and_named_isolation"
AUTO_MODEL_CASE_PREFIX = "auto_model."
AUTO_MODEL_ENV = {
    "FLM_TEST_AUTO_MODEL": "on",
    "FLM_TEST_AUTO_D3": "0",
    "FLM_TEST_NO_ENGINE": "0",
    "FLM_TEST_AUTO_EMPTY": "0",
}

# flm_api.run_cases(): "PASS  name (1.2s)", "FAIL  name (1.2s): why",
# "FAIL  name: cannot reach the server: why", "SKIP  name: why".
CASE_LINE = re.compile(r"^(PASS|FAIL|SKIP)  (\S+)(?: \(([\d.]+)s\))?(?:: ?(.*))?$")
MODULE_LINE = re.compile(r"^== (\S+)$")
SUMMARY_LINE = re.compile(r"^(\d+) passed, (\d+) failed, (\d+) skipped$")
STATUS = {"PASS": PASS, "FAIL": FAIL, "SKIP": SKIP}

# test_usage_contract.py: "Test 1: ...", "Test 1 PASSED", "FAIL: why".
USAGE_TESTS = {"1": "usage.non_stream", "2": "usage.stream"}
USAGE_START = re.compile(r"^Test (\d+): ")
USAGE_PASSED = re.compile(r"^Test (\d+) PASSED$")
USAGE_FAIL = re.compile(r"^FAIL: (.*)$")


# Which cases a job runs. Every case in src/test/openai_api_test names a tier
# (flm_api.TIERS): core runs on every package a pull request tests, variant
# on the primary package only once the merge queue tests the others
# (CI_MQ_LIVE=true; until then on every package, as before), full only on the
# nightly. Whatever the tier, a Windows XRT job also runs the cases sensitive
# to the OS and a Linux HRX job those sensitive to the runtime.
# FLM_CASE_TIERS=off runs every case on every tier, as before the tiers;
# build-and-test.yml sets it for a release, which runs on the pr tier but has
# no nightly to catch what the full cases would, and from vars.FLM_CASE_TIERS.
PR_CASE_TIERS = ["core", "variant"]
PRIMARY_LABEL = "linux-xrt"  # label prefix of the primary package
SENSITIVE_BY_LABEL = {"windows-xrt": ["os"], "linux-hrx": ["runtime"]}
USAGE_MODULE = "openai_usage"
USAGE_TIER_LINE = re.compile(r'^TIER = "(\w+)"', re.MULTILINE)


class CaseSelection:
    """The cases of this suite one job runs; tiers, sensitive or modules None
    means no restriction."""

    def __init__(self, tiers: list[str] | None, sensitive: list[str] | None,
                 modules: list[str] | None):
        self.tiers = tiers
        self.sensitive = sensitive
        self.modules = modules

    def args(self) -> list[str]:
        """run_all.py's arguments for this selection. Sensitive cases are
        picked on top of tiers, so without tiers (every case) they add nothing."""
        args = []
        if self.tiers is not None:
            args += ["--tier", ",".join(self.tiers)]
            if self.sensitive:
                args += ["--sensitive", ",".join(self.sensitive)]
        run_all_modules = self.run_all_modules()
        if run_all_modules:
            args += ["--modules", ",".join(run_all_modules)]
        return args

    def run_all_modules(self) -> list[str] | None:
        if self.modules is None:
            return None
        return [m for m in self.modules if m != USAGE_MODULE]

    def runs_run_all(self) -> bool:
        return self.modules is None or bool(self.run_all_modules())

    def runs_usage(self, tier: str | None) -> bool:
        """Whether the usage script, whose tests are of this tier, runs."""
        if self.modules is not None and USAGE_MODULE not in self.modules:
            return False
        return self.tiers is None or (tier or "full") in self.tiers


def case_selection(ctx, model: str = "") -> CaseSelection:
    """Which cases ctx's job runs for model.

    Every case runs off the pr tier, with the case tiers off (FLM_CASE_TIERS,
    or the harness's ctx.case_tiers False), and for a model the change adds
    (ctx.added). On the pr tier, core and variant run until the merge queue
    is live (ctx.mq_live), then core only except on the primary package
    (ctx.primary); the sensitivities the job names (ctx.sensitive) run
    whatever their tier. Without those harness fields they follow from the
    label and CI_MQ_LIVE. ctx.api_modules narrows the modules either way.
    """
    tier = getattr(ctx, "tier", None)
    label = getattr(ctx, "label", "") or ""
    modules = getattr(ctx, "api_modules", None)
    modules = list(modules) if modules else None
    added = getattr(ctx, "added", None)
    if (os.environ.get("FLM_CASE_TIERS", "on") == "off" or getattr(ctx, "case_tiers", True) is False
            or tier != "pr" or (model and callable(added) and added(model))):
        return CaseSelection(None, None, modules)
    mq_live = getattr(ctx, "mq_live", None)
    if mq_live is None:
        mq_live = os.environ.get("CI_MQ_LIVE", "") == "true"
    primary = getattr(ctx, "primary", None)
    if primary is None:
        primary = label.startswith(PRIMARY_LABEL)
    tiers = PR_CASE_TIERS if primary or not mq_live else ["core"]
    sensitive = getattr(ctx, "sensitive", None)
    if sensitive is None:
        sensitive = next((tags for prefix, tags in SENSITIVE_BY_LABEL.items()
                          if label.startswith(prefix)), None)
    return CaseSelection(list(tiers) if tiers is not None else None,
                         sorted(sensitive) if sensitive else None, modules)


def usage_tier(script: Path) -> str | None:
    """The tier test_usage_contract.py declares (TIER = "..."), if any."""
    m = USAGE_TIER_LINE.search(script.read_text(encoding="utf-8"))
    return m.group(1) if m else None


# Content logging mode pinned on this suite's server and declared to run_all.py
# so test_request_id.py and test_log_privacy.py match the server even if the
# runner environment sets FLM_LOG_CONTENT or FLM_LOG_RAW_OUTPUT.
LOG_CONTENT = "0"


def run(ctx) -> None:
    models = ctx.plan.suite(NAME)
    if not models:
        return
    tests = ctx.repo_root / "src" / "test"
    run_all = tests / "openai_api_test" / "run_all.py"
    auto_model_test = tests / "openai_api_test" / "test_auto_model.py"
    usage = tests / "openai_usage" / "test_usage_contract.py"
    with ctx.case(NAME, "scripts-present", tier="core", scope="once",
                  os_reviewed="checks the checkout holds the scripts") as case:
        case.gate()
        missing = [str(p) for p in (run_all, auto_model_test, usage) if not p.is_file()]
        # The workflow sparse-checks-out these directories; a path change there
        # would otherwise look like every model passing nothing.
        expect(not missing, f"missing: {', '.join(missing)}")
    if case.status != PASS:
        ctx.not_attempted(NAME, models, "API test scripts missing")
        return

    # The hook fails only prompts that contain FLM_TEST_PREFILL_FAULT, which only
    # test_errors.py's prefill_fault case sends; it skips without the hook.
    with ctx.server(NAME, env={
        "FLM_TEST_PREFILL_FAULT": "throw",
        "FLM_LOG_CONTENT": LOG_CONTENT,
        "FLM_LOG_RAW_OUTPUT": LOG_CONTENT,
    }) as server:
        for i, model in enumerate(models):
            try:
                test_model(ctx, server, model, run_all, usage)
            except ServerGone:
                ctx.not_attempted(NAME, models[i + 1:], "server could not be restarted")
                raise

    test_auto_model_rules_only(ctx, models[0], auto_model_test)


def test_auto_model_rules_only(ctx, model: str, auto_model_test: Path) -> None:
    """Runs the routed JSON/SSE/header contract on one rules-only --auto-model server.

    Pinned to the already-planned first model via --auto-models (no --decision /
    d3 sidecar, no new pulls), covering both NPU and GPU API plans.
    """
    server_args = ["--auto-model", "--auto-models", model]
    always_thinks = ["--always-thinks"] if ctx.plan.model(model).always_thinks else []
    expected_case = f"{AUTO_MODEL_CASE_PREFIX}test_auto_model.{AUTO_MODEL_CASE}"
    with ctx.server(f"{NAME}-auto-model", server_args) as server:
        args = [model, "--endpoint", server.base_url, "--timeout", str(ctx.request_timeout),
                *always_thinks, "-k", AUTO_MODEL_CASE]
        with ctx.case(NAME, "auto_model_rules_only", model, server, tier="variant",
                      os_reviewed="runs test_auto_model.py; routing is host logic") as case:
            case.gate()
            parser = RunAllParser(ctx, model, server, case_prefix=AUTO_MODEL_CASE_PREFIX)
            out = run_script(ctx, auto_model_test, args, model, AUTO_MODEL_TIMEOUT,
                             on_line=parser.feed, extra_env=AUTO_MODEL_ENV)
            case.data.update(out.data())
            parser.flush()
            expect(server.alive(),
                   f"flm serve exited during {auto_model_test.name}, after "
                   f"{parser.last_case or 'no case'}")
            parser.check(out)
            if parser.summary != (1, 0, 0) or parser.cases != [expected_case]:
                case.data["output_tail"] = out.tail()
            expect(parser.summary == (1, 0, 0),
                   f"expected 1 passed, 0 failed, 0 skipped from {auto_model_test.name}, "
                   f"got {parser.summary}")
            expect(parser.cases == [expected_case],
                   f"expected case {expected_case}, ran {parser.cases}")


def test_model(ctx, server, model: str, run_all: Path, usage: Path) -> None:
    # The first load on Windows: the model directory (SHGetFolderPathA or
    # FLM_MODEL_PATH), paths joined with backslashes and opened as ANSI, the
    # delay-loaded engine DLL. Every api case depends on it.
    with ctx.case(NAME, "load", model, server, tier="core", sensitive=("os",),
                  guards="#1066 / 72d54c0a (delay-loaded engine DLL), issue #83 (model "
                         "directory)") as case:
        # Loading (and downloading) gets its own case and timeout, so a model
        # that cannot load is one failure rather than every case timing out.
        server.client.chat(model, [{"role": "user", "content": "Hi"}], stream=False,
                           max_tokens=1, temperature=0, top_k=1)
    if case.status != PASS:
        return

    common = [model, "--endpoint", server.base_url, "--timeout", str(ctx.request_timeout)]
    info = ctx.plan.model(model)
    always_thinks = ["--always-thinks"] if info.always_thinks else []
    if info.reasoning_budget:
        always_thinks += ["--reasoning-budget", str(info.reasoning_budget)]
    selection = case_selection(ctx, model)
    if selection.runs_run_all():
        with ctx.case(NAME, "openai_api_test", model, server, tier="core",
                      os_reviewed="runs run_all.py as a process; its modules' cases carry "
                                  "their own sensitivities") as case:
            parser = RunAllParser(ctx, model, server)
            timeout = LONG_REASONING_RUN_ALL_TIMEOUT if info.reasoning_budget else RUN_ALL_TIMEOUT
            out = run_script(ctx, run_all, common + always_thinks + selection.args(), model, timeout,
                             on_line=parser.feed, server_log=server.log_path)
            case.data.update(out.data())
            parser.flush()
            # Before the output checks: after a crash, they would only blame run_all.py.
            expect(server.alive(), f"flm serve exited during run_all.py, in "
                                   f"{parser.module} after {parser.last_case or 'no case'}")
            parser.check(out)
    if not selection.runs_usage(usage_tier(usage)):
        return
    with ctx.case(NAME, "openai_usage", model, server, tier="core",
                  os_reviewed="runs test_usage_contract.py as a process; usage is host "
                              "logic") as case:
        out = run_script(ctx, usage, common, model, USAGE_TIMEOUT)
        case.data.update(out.data())
        check_usage(ctx, model, out)
        expect(server.alive(), f"flm serve exited during test_usage_contract.py "
                               f"({out.status_text()})")


class ScriptOutput:
    def __init__(self, script: Path, log: Path):
        self.script = script
        self.log = log
        self.lines: list[str] = []
        self.returncode: int | None = None
        self.killed = ""  # why run_script() stopped it, if it did
        self.seconds = 0.0

    def tail(self, count: int = 40) -> str:
        return "\n".join(self.lines[-count:])

    def last_line(self) -> str:
        return next((l.strip() for l in reversed(self.lines) if l.strip()), "(no output)")

    def status_text(self) -> str:
        if self.killed:
            return f"killed: {self.killed}"
        return f"exit code {self.returncode}"

    def data(self) -> dict:
        data = {"log": self.log.name, "exit_code": self.returncode,
                "seconds": round(self.seconds, 1)}
        if self.killed or self.returncode != 0:
            data["output_tail"] = self.tail()
        return data


def run_script(ctx, script: Path, args: list[str], model: str, timeout: float,
               on_line=None, *, server_log: Path | None = None,
               extra_env: dict[str, str] | None = None, suite: str = NAME) -> ScriptOutput:
    """Runs one test script to completion or timeout, keeping its output.

    on_line sees each line as it comes and may return a reason to stop the
    script early. The output also goes to a log file next to the server logs, since the
    report keeps only a tail of it.
    """
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    out = ScriptOutput(script, ctx.out_dir / f"{suite}-{script.stem}-{safe}.log")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    if server_log is not None:
        resolved_log = str(server_log.resolve())
        env["FLM_TEST_MESSAGES_SERVER_LOG"] = resolved_log
        env["FLM_TEST_SERVER_LOG"] = resolved_log
        env["FLM_TEST_LOG_CONTENT"] = LOG_CONTENT
    if extra_env:
        env.update(extra_env)
    # The catalog the package under test ships (beside flm in the Linux portable tarball
    # and the Windows zip): the test jobs check out only src/test, not src/model_list.json.
    # Absolute: the script runs in its own directory.
    flm = shutil.which(ctx.flm_bin) or ctx.flm_bin
    catalog = Path(flm).absolute().parent / "model_list.json"
    if catalog.is_file():
        env.setdefault("FLM_MODEL_LIST", str(catalog))
    cmd = [sys.executable, "-u", str(script)] + args
    print(f"  [{suite}] {model}: {script.name} (log: {out.log.name})", flush=True)
    started = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            cwd=str(script.parent), env=env)

    def kill(reason: str) -> None:
        if not out.killed:
            out.killed = reason
        proc.kill()

    # A timer rather than communicate(timeout=) so lines are seen as they come.
    timer = threading.Timer(timeout, kill, args=(f"timed out after {timeout:.0f}s",))
    timer.start()
    try:
        with open(out.log, "w", encoding="utf-8") as log:
            log.write(" ".join(cmd) + "\n\n")
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                out.lines.append(line)
                log.write(line + "\n")
                log.flush()
                stop = on_line(line) if on_line is not None else None
                if stop:
                    kill(stop)
        out.returncode = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    out.seconds = time.monotonic() - started
    return out


class RunAllParser:
    """Turns flm_api runner output into one case per result line, as it arrives.

    A FAIL's message can span lines, so each result is recorded when the
    next marker line (or the end of output) closes it.
    """

    def __init__(self, ctx, model: str, server, *, case_prefix: str = "", suite: str = NAME):
        self.ctx = ctx
        self.suite = suite
        self.model = model
        self.server = server
        self.case_prefix = case_prefix
        self.module = ""
        self.summary = None
        self.counts = {PASS: 0, FAIL: 0, SKIP: 0}
        self.last_case = ""
        self.cases: list[str] = []
        self._pending: Result | None = None

    def feed(self, line: str) -> str | None:
        m = CASE_LINE.match(line)
        if m:
            self.flush()
            mark, name, seconds, detail = m.groups()
            self._pending = Result(self.suite, f"{self.case_prefix}{name}", STATUS[mark], self.model,
                                   (detail or "").strip(), float(seconds or 0))
            if "cannot reach the server" in self._pending.detail and self.server.died(grace=3):
                # Every later case would fail the same way; the crash is the
                # one failure worth reporting, and the server needs a restart.
                return "flm serve died"
            return None
        m = MODULE_LINE.match(line) or SUMMARY_LINE.match(line)
        if m:
            self.flush()
            if len(m.groups()) == 1:
                self.module = m.group(1)
            else:
                self.summary = tuple(int(g) for g in m.groups())
            return
        if line.startswith("Traceback (most recent call last)"):
            # run_cases() lets anything but an assertion or a connection error
            # escape, which ends the run; check() reports that, not the case
            # that happened to print last.
            self.flush()
        elif self._pending is not None and self._pending.status == FAIL and line.strip():
            self._pending.detail += "\n" + line

    def flush(self) -> None:
        if self._pending is not None:
            self.ctx.record(self._pending)
            self.counts[self._pending.status] += 1
            self.last_case = self._pending.case
            self.cases.append(self._pending.case)
            self._pending = None

    def check(self, out: ScriptOutput) -> None:
        """Checks what the per-case lines cannot show: a timeout, a crash
        between cases, or output this parser did not understand."""
        script = out.script.name
        where = self.module or "startup"
        total = sum(self.counts.values())
        expect(not out.killed, f"{script} {out.status_text()}, in {where} "
                               f"after {self.last_case or 'no case'}")
        expect(total, f"{script} printed no result lines ({out.status_text()}): "
                      f"{out.last_line()}")
        expect(self.summary is not None,
               f"{script} stopped in {where} after {self.last_case} "
               f"({out.status_text()}): {out.last_line()}")
        parsed = (self.counts[PASS], self.counts[FAIL], self.counts[SKIP])
        expect(parsed == self.summary, f"parsed {parsed} pass/fail/skip but {script} "
                                       f"reported {self.summary}")
        expect((out.returncode != 0) == (self.counts[FAIL] > 0),
               f"{script} exit code {out.returncode} with {self.counts[FAIL]} failed cases")


def check_usage(ctx, model: str, out: ScriptOutput) -> None:
    """Records the usage script's two tests as cases.

    It stops at the first failure, printing "FAIL: why" for a contract
    violation or a traceback for anything else, so a test that started and
    did not pass failed with that message, and a later one never ran.
    """
    started, passed = [], set()
    reason = ""
    for line in out.lines:
        m = USAGE_START.match(line)
        if m:
            started.append(m.group(1))
        m = USAGE_PASSED.match(line)
        if m:
            passed.add(m.group(1))
        m = USAGE_FAIL.match(line)
        if m:
            reason = m.group(1)
    expect(started, f"test_usage_contract.py printed no tests ({out.status_text()}): "
                    f"{out.last_line()}")
    blocked = ""
    for number, name in USAGE_TESTS.items():
        if number in passed:
            ctx.record(Result(NAME, name, PASS, model))
        elif number in started:
            why = reason or out.last_line()
            if out.killed:
                why = f"{out.status_text()}; last line: {out.last_line()}"
            ctx.record(Result(NAME, name, FAIL, model, why,
                              data={"output_tail": out.tail(15)}))
            blocked = blocked or name
        elif blocked:
            ctx.record(Result(NAME, name, SKIP, model, f"not run: {blocked} failed first"))
        else:
            ctx.record(Result(NAME, name, FAIL, model,
                              f"never started ({out.status_text()}): {out.last_line()}"))
    expect(not out.killed, f"test_usage_contract.py {out.status_text()}")
    all_passed = all(n in passed for n in USAGE_TESTS)
    expect((out.returncode == 0) == all_passed,
           f"test_usage_contract.py exit code {out.returncode} but "
           f"{len(passed)} of {len(USAGE_TESTS)} tests passed")
