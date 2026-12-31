"""What every suite shares: the run context, cases, and the report.

A suite is a module in suites/ with NAME, a one-line DESCRIPTION, and
run(ctx). It records each check as a case:

    with ctx.case("chat", "stream-two-turns", model, tier="core") as case:
        reply = server.client.chat(model, messages)
        expect(reply.content, "empty content")
        case.data["tokens"] = reply.usage.get("completion_tokens")

An AssertionError (or expect()) in the block records FAIL, skip() records
SKIP, warn() records WARN, and any other exception records FAIL with its type.
The block never raises, so one broken model cannot stop the suite. Only a
pull request's pressure suite stops on purpose: once a case recorded FAIL,
it skips the hammer and reference-after of the models left, each a SKIP
(suites/pressure.py, run.py --pr-fail-fast). When the server dies under a
case, it is restarted for the next one; once restarts run out, ServerGone
ends the suite and its remaining models are reported as not attempted. A
request that times out restarts the server the same way: flm keeps working
on a request its client gave up on, and every later request would only
queue behind it.

Every case names its tier, which decides where it runs (ci/test_case_tiers.py
fails on a case that does not):
    core     every job that runs its suite, on every tier
    variant  on the pr tier, every job too until the merge queue is live
             (--mq-live); after that only the primary variant's job
             (--primary-variant), on a pull request and its merge queue
             entry alike, the nightly running the rest
    full     the full tier (nightly) only; a new case starts here
A case may also name what it is sensitive to: sensitive=("os",) runs it
wherever --sensitive os is given (the Windows XRT job), whatever its tier,
and "runtime" likewise (the Linux HRX job). A case whose code touches
processes, sockets, paths, encodings or signals names one, or says in
os_reviewed why it needs none (ci/test_sensitive_tags.py). scope is where
the check's subject lives: "model" (the default), "family", or "once" for a
check of the server that one model per job covers (a request it refuses
before any model sees it), which runs with the first model of a job that
runs it, on the pr and full tiers (Context.once_only); the api suite does
the same with the API tests' once cases (suites/api.py). The tier gates
nothing on the install and full tiers, whose own selection (plan.py, the
suites' install checks) is unchanged. A model the change adds
(--required-models) runs every case, whatever its tier and scope: its own
pull request is where it is tested in full (the api suite's own cases
too, but for a later model of a family on a Test models line, which runs
a part of them: its core cases, or only the response shape module for
one the nightly tests in full; suites/api.py case_selection). A case
whose suite says the change touches what it runs
(case.gate(changed=True)) runs whatever its tier.
--case-tiers off (the repository variable FLM_CASE_TIERS, the rollback
switch) turns the selection off, and every tier runs every case its suites
reach, as before tiers. A case other than core calls case.gate() first,
which ends it unrecorded when this run does not select it:

    with ctx.case("chat", "non-stream", model, tier="variant") as case:
        case.gate()
        ...
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from fnmatch import fnmatchcase
from pathlib import Path

from .client import is_timeout
from .plan import Plan
from .server import FlmServer, ServerError

PASS, FAIL, SKIP, WARN = "pass", "fail", "skip", "warn"

SCRIPT_DIR = Path(__file__).resolve().parent
ASSETS = SCRIPT_DIR / "assets"
REPO_ROOT = SCRIPT_DIR.parents[2]
KNOWN_FAILURES = SCRIPT_DIR / "known_failures.json"

# A case's tier, scope and sensitivities (see the module docstring).
CASE_TIERS = ("core", "variant", "full")
SCOPES = ("model", "family", "once")
SENSITIVITIES = ("os", "runtime")


class Skip(Exception):
    """Raised inside a case: the check does not apply here."""


class NotSelected(Exception):
    """Raised by Case.gate(): this run does not select the case, which is not recorded."""


class Warn(Exception):
    """Raised inside a case: worth a look, but not a failure."""


class ServerGone(Exception):
    """The suite's server died and could not be restarted."""


def expect(condition, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def skip(message: str):
    raise Skip(message)


def warn(message: str):
    raise Warn(message)


class KnownFailures:
    """Failures someone owns and is fixing, reported as WARN until they expire.

    known_failures.json is a list of entries:
        {"suite": "api", "case": "test_reasoning.*", "models": ["lfm2.5-tk:1.2b"],
         "labels": ["*"], "owner": "<login>", "issue": "<url>", "expires": "YYYY-MM-DD",
         "why": "<one line>"}
    case, models and labels (the job's --label) are fnmatch patterns; models
    and labels default to every one. A portable test job runs its chat
    part (the chat suite, and on a pull request whose chat suite runs a
    panel beside api, any of plan.py PANELS, the stand-in "model" too, also
    asr, embedding, rerank and decision: run.py chat_part) as a job of its
    own, labelled <label>-chat
    (build-and-test.yml): an entry for that part's failures names
    <label>-chat, or <label>* for both parts. An entry for asr, embedding,
    rerank or decision names <label>* (or "*"): which part runs them, and
    so their label, depends on the run. A FAIL that matches an entry whose
    expires is today or later becomes a WARN that names the entry, so the
    run (the nightly above all) stays green and a new failure stands out. An
    expired entry is ignored: its failure fails the run again, and ci-alert
    opens an issue for it. ci/test_known_failures.py checks the file.
    """

    FIELDS = ("suite", "case", "owner", "issue", "expires", "why")

    def __init__(self, entries: list, today: date | None = None):
        self.today = today or date.today()
        self.entries = [e for e in entries if date.fromisoformat(e["expires"]) >= self.today]

    @classmethod
    def load(cls, path: Path = KNOWN_FAILURES, today: date | None = None) -> "KnownFailures":
        if not path.is_file():
            return cls([], today)
        return cls(json.loads(path.read_text(encoding="utf-8")), today)

    def match(self, result: "Result", label: str) -> dict | None:
        for e in self.entries:
            if (e["suite"] == result.suite and fnmatchcase(result.case, e["case"])
                    and any(fnmatchcase(result.model, m) for m in e.get("models", ["*"]))
                    and any(fnmatchcase(label, l) for l in e.get("labels", ["*"]))):
                return e
        return None


@dataclass
class Result:
    suite: str
    case: str
    status: str
    model: str = ""
    detail: str = ""
    seconds: float = 0.0
    data: dict = field(default_factory=dict)
    # The case's tier; empty for the records a case does not make (setup,
    # server-crash, not-attempted, ...).
    tier: str = ""


class Case:
    def __init__(self, ctx: "Context", suite: str, name: str, model: str,
                 server: FlmServer | None, *, tier: str = "full", scope: str = "model",
                 sensitive: tuple = (), os_reviewed: str = "", guards: str = ""):
        if tier not in CASE_TIERS:
            raise ValueError(f"{suite}/{name}: tier {tier!r} is not one of {', '.join(CASE_TIERS)}")
        if scope not in SCOPES:
            raise ValueError(f"{suite}/{name}: scope {scope!r} is not one of {', '.join(SCOPES)}")
        unknown = set(sensitive) - set(SENSITIVITIES)
        if isinstance(sensitive, str) or unknown:
            raise ValueError(f"{suite}/{name}: sensitive must be a tuple of "
                             f"{', '.join(SENSITIVITIES)}, not {sensitive!r}")
        self.ctx = ctx
        self.suite = suite
        self.name = name
        self.model = model
        self.server = server
        self.tier = tier
        self.scope = scope
        self.sensitive = tuple(sensitive)
        self.os_reviewed = os_reviewed
        self.guards = guards
        self.data: dict = {}
        self.status = PASS
        self._started = 0.0

    def gate(self, changed: bool = False) -> None:
        """Ends the case, unrecorded, when this run does not select it.

        The first statement of every case that is not core: a with block
        cannot skip its own body, so the case leaves it this way. changed:
        the change touches what the case runs (the api suite's rules-only
        auto server when test_auto_model.py changes), which selects it
        whatever its tier, as a model the change adds does.
        """
        if not changed and not self.ctx.selects(self.tier, self.suite, self.sensitive, self.model):
            raise NotSelected(f"{self.tier} tier")
        if self.scope == "once" and self.ctx.once_only() and not self.ctx.added(self.model):
            key = (self.suite, self.name)
            if key in self.ctx.ran_once:
                raise NotSelected("scope once: ran with an earlier model")
            self.ctx.ran_once.add(key)

    def __enter__(self) -> "Case":
        self._started = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        seconds = time.monotonic() - self._started
        detail = ""
        if exc_type is not None and issubclass(exc_type, NotSelected):
            # Not a skip: the run does not ask for it. Counted in the report,
            # so a reader sees what the tier left out.
            self.status = SKIP
            self.ctx.deselected.append({"suite": self.suite, "case": self.name,
                                        "model": self.model, "tier": self.tier,
                                        "why": str(exc)})
            return True
        if exc_type is None:
            self.status = PASS
        elif issubclass(exc_type, Skip):
            self.status, detail = SKIP, str(exc)
        elif issubclass(exc_type, Warn):
            self.status, detail = WARN, str(exc)
        elif issubclass(exc_type, ServerGone):
            return False  # let the suite end
        elif issubclass(exc_type, AssertionError):
            self.status, detail = FAIL, str(exc) or "assertion failed"
        elif issubclass(exc_type, KeyboardInterrupt):
            return False
        else:
            self.status = FAIL
            detail = f"{exc_type.__name__}: {exc}"
            if self.ctx.verbose:
                traceback.print_exception(exc_type, exc, tb)
        # The server still holds a request that timed out (a model download,
        # a hung load), and every later request would wait out its own timeout
        # behind it. A restart drops it; it counts against the restart budget,
        # so a run of timeouts ends the suite instead of the job's time limit.
        timed_out = (exc is not None and is_timeout(exc) and self.server is not None
                     and self.server.alive())
        if timed_out:
            detail += "; flm serve restarted to drop the request"
        self.ctx.record(Result(self.suite, self.name, self.status, self.model, detail,
                               round(seconds, 2), self.data, tier=self.tier))
        if timed_out:
            print(f"[server:{self.server.name}] restarting after a request timed out",
                  flush=True)
            if not self.server.restart():
                raise ServerGone(f"server for {self.suite} could not be restarted "
                                 f"after a request timed out")
        elif self.status == FAIL and self.server is not None and self.server.died():
            self.ctx.record(Result(self.suite, "server-crash", FAIL, self.model,
                                   f"flm serve exited (code {self.server.proc.returncode}) "
                                   f"during {self.name}",
                                   data={"log_tail": self.server.log_tail()}))
            if not self.server.restart():
                raise ServerGone(f"server for {self.suite} could not be restarted")
        return True

    @property
    def ok(self) -> bool:
        return self.status in (PASS, WARN)


class Context:
    def __init__(self, *, flm_bin: str, label: str, tier: str, plan: Plan,
                 out_dir: Path, request_timeout: float, port: int | None = None,
                 verbose: bool = False,
                 model_extensions: list[str] | None = None,
                 sensitive: tuple = (), mq_live: bool = False, primary: bool = False,
                 case_tiers: bool = True, core_only_models: tuple = (),
                 switch_arrival_canary: bool = False):
        self.flm_bin = flm_bin
        self.label = label
        self.tier = tier
        # The rollback switch (FLM_CASE_TIERS): off, every case runs (see selects()).
        self.case_tiers = case_tiers
        # Which cases the pr tier selects beyond core (see selects()).
        self.sensitive = set(sensitive)
        self.mq_live = mq_live
        self.primary = primary
        # Models whose variant cases this run leaves to the nightly
        # (--core-only-models: Test Windows HIPEP's smoke model standing in
        # for shared code, changes.py hipep_core_only).
        self.core_only_models = set(core_only_models)
        # Suites that run every case whatever the tier (asr on --asr-full).
        self.full_suites: set[str] = set()
        # API test modules the change touches (--api-modules): the api suite
        # runs every case of theirs but the manual ones (suites/api.py).
        self.api_modules: list[str] = []
        self.switch_arrival_canary = switch_arrival_canary
        self.ran_once: set[tuple[str, str]] = set()
        self.deselected: list[dict] = []
        self.plan = plan
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.request_timeout = request_timeout
        self.port = port
        self.verbose = verbose
        self.model_extensions = list(model_extensions or [])
        self.results: list[Result] = []
        self.servers: list[FlmServer] = []
        self.known = KnownFailures.load()
        self.version = "unknown"
        self.assets = ASSETS
        self.repo_root = REPO_ROOT

    # -- servers and cases -----------------------------------------------------

    def server(self, name: str, args: list[str] | None = None, **kwargs) -> FlmServer:
        """A server for one suite, not yet started; use it as a context manager."""
        kwargs.setdefault("port", self.port)
        server_args = list(args or [])
        for manifest in self.model_extensions:
            server_args += ["--model-extension", manifest]
        server = FlmServer(self.flm_bin, name=name, log_dir=self.out_dir,
                           args=server_args,
                           request_timeout=self.request_timeout, **kwargs)
        self.servers.append(server)
        return server

    def case(self, suite: str, name: str, model: str = "",
             server: FlmServer | None = None, *, tier: str = "full", scope: str = "model",
             sensitive: tuple = (), os_reviewed: str = "", guards: str = "") -> Case:
        """One case; tier is required in practice (ci/test_case_tiers.py), full if left out."""
        return Case(self, suite, name, model, server, tier=tier, scope=scope,
                    sensitive=sensitive, os_reviewed=os_reviewed, guards=guards)

    def selects(self, tier: str, suite: str = "", sensitive: tuple = (),
                model: str = "") -> bool:
        """Whether this run runs a case of this tier (see the module docstring).

        Only the pr tier selects by case, and only with the case tiers on
        (--case-tiers): the install and full tiers run every case their
        suites reach. On the pr tier core always runs, and so does every
        case of a model the change adds; a case sensitive to what
        --sensitive names runs whatever its tier (the selector does not
        depend on --mq-live); variant runs on every job until the merge
        queue is live, then on the primary variant's only, and never on a
        --core-only-models model; full runs only in a suite this run asks
        for in full (asr on --asr-full).
        """
        if tier not in CASE_TIERS:
            raise ValueError(f"tier {tier!r} is not one of {', '.join(CASE_TIERS)}")
        if (not self.case_tiers or self.tier != "pr" or tier == "core"
                or suite in self.full_suites or self.added(model)):
            return True
        if self.sensitive & set(sensitive):
            return True
        if tier == "variant":
            return (not self.mq_live or self.primary) and model not in self.core_only_models
        return False

    def added(self, model: str) -> bool:
        """Whether the change adds this model (--required-models)."""
        return bool(model) and self.plan is not None and model in self.plan.required

    def runs_full(self, suite: str) -> bool:
        """Whether a suite runs its full-tier extras that are not cases
        (chat's reject sweep and photo models): off the pr tier, or in a
        suite asked for in full. The rollback switch does not change it,
        since these checks were tier checks before the case tiers."""
        return self.tier != "pr" or suite in self.full_suites

    def once_only(self) -> bool:
        """Whether a scope-once case runs with one model per job only: on the
        pr and full tiers, the case tiers on (the api suite asks the same of
        the API tests' scope-once cases, suites/api.py once_per_job)."""
        return self.case_tiers and self.tier in ("pr", "full")

    def record(self, result: Result) -> None:
        # A known failure is kept as a WARN copy: the caller's Result (a
        # suite may count its statuses, as api.RunAllParser does) is not changed.
        entry = self.known.match(result, self.label) if result.status == FAIL else None
        if entry:
            result = replace(result, status=WARN,
                             detail=f"known failure until {entry['expires']} ({entry['issue']}, "
                                    f"@{entry['owner']}): {result.detail}")
        self.results.append(result)
        mark = {PASS: "PASS", FAIL: "FAIL", SKIP: "SKIP", WARN: "WARN"}[result.status]
        where = f" [{result.model}]" if result.model else ""
        line = f"  {mark} {result.suite}/{result.case}{where} ({result.seconds:.1f}s)"
        if result.detail:
            line += f": {result.detail}"
        print(line, flush=True)

    def not_attempted(self, suite: str, models: list[str], reason: str) -> None:
        for model in models:
            self.record(Result(suite, "not-attempted", FAIL, model, reason))

    def pull(self, models: list[str], timeout: float, budget: float | None = None,
             required: bool = False) -> None:
        """Runs `flm pull` for each model before any suite, one setup case each.

        A model that does not pull is left out of the plan: its suites would
        only wait out their request timeouts on the same download. timeout
        bounds each download and is a failure; budget (seconds, None for no
        limit) bounds them all, and a model it leaves undownloaded is a
        warning: the runner lacks it, not the package. For required models (the
        ones the change adds) that is a failure too: they must be tested.
        """
        deadline = None if budget is None else time.monotonic() + budget
        for model in models:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                self.record(Result("setup", "pull", FAIL if required else WARN, model,
                                   f"not downloaded: the {budget / 60:g}-min download "
                                   f"budget is used up, so this runner does not test it"))
                self.plan.unavailable.add(model)
                continue
            limit = timeout if remaining is None else min(timeout, remaining)
            log = self.out_dir / f"pull-{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.log"
            print(f"  [setup] {model}: flm pull (log: {log.name})", flush=True)
            # Every job pulls what it lacks, whatever the tier. flm pull writes the
            # model directory, but every suite after it reads the same files, so
            # the Windows path handling is covered by api/load (sensitive os).
            with self.case("setup", "pull", model, tier="core",
                           os_reviewed="writes the model directory every later case reads; "
                                       "api/load covers its Windows paths") as case:
                case.data["log"] = log.name
                try:
                    with open(log, "wb") as out:
                        command = [self.flm_bin, "pull", model]
                        # A model an extension adds is unknown to flm without it.
                        for manifest in self.model_extensions:
                            command += ["--model-extension", manifest]
                        proc = subprocess.run(command, stdout=out,
                                              stderr=subprocess.STDOUT, timeout=limit)
                except subprocess.TimeoutExpired:
                    if required:
                        raise AssertionError(f"flm pull did not finish in the {budget / 60:g}-min "
                                             f"budget for the models this change adds")
                    if limit < timeout:
                        warn(f"not downloaded: the {budget / 60:g}-min download budget "
                             f"ran out, so this runner does not test it")
                    raise AssertionError(f"flm pull did not finish in {timeout / 60:.0f} min")
                expect(proc.returncode == 0, f"flm pull exited with code {proc.returncode}")
            if case.status != PASS:
                self.plan.unavailable.add(model)

    def run_suite(self, module) -> None:
        """Runs one suite module, turning a fatal error into a recorded failure."""
        print(f"\n== {module.NAME}: {module.DESCRIPTION}", flush=True)
        started = time.monotonic()
        try:
            module.run(self)
        except ServerGone as exc:
            self.record(Result(module.NAME, "server-gone", FAIL, detail=str(exc)))
        except ServerError as exc:
            self.record(Result(module.NAME, "server-start", FAIL, detail=str(exc)))
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            traceback.print_exc()
            self.record(Result(module.NAME, "suite-error", FAIL,
                               detail=f"{type(exc).__name__}: {exc}"))
        for server in self.servers:
            if server.unkillable:
                server.unkillable = False  # report it once
                self.record(Result(module.NAME, "server-stop", FAIL,
                                   detail=f"flm serve (pid {server.proc.pid}) survived SIGKILL, "
                                          f"likely stuck in the NPU driver; later suites may "
                                          f"find the NPU busy",
                                   data={"log_tail": server.log_tail()}))
        print(f"== {module.NAME} done in {time.monotonic() - started:.0f}s", flush=True)

    def asset(self, relative: str) -> Path:
        path = self.assets / relative
        if not path.is_file():
            raise FileNotFoundError(f"test asset missing: {path}")
        return path

    # -- report ----------------------------------------------------------------

    @property
    def failed(self) -> bool:
        return any(r.status == FAIL for r in self.results)

    def write_report(self, suites: list[str], seconds: float) -> Path:
        counts = {s: sum(1 for r in self.results if r.status == s)
                  for s in (PASS, FAIL, WARN, SKIP)}
        report = {
            "label": self.label,
            "tier": self.tier,
            "flm_version": self.version,
            "suites": suites,
            "seconds": round(seconds, 1),
            "counts": counts,
            "selection": {"sensitive": sorted(self.sensitive), "mq_live": self.mq_live,
                          "primary": self.primary, "case_tiers": self.case_tiers,
                          "api_modules": self.api_modules,
                          "core_only_models": sorted(self.core_only_models)},
            "results": [asdict(r) for r in self.results],
            # The cases the tier left out (Case.gate), for a reader asking where one went.
            "deselected": self.deselected,
        }
        path = self.out_dir / "results.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        (self.out_dir / "summary.md").write_text(render_markdown(report), encoding="utf-8")
        return path


def render_markdown(report: dict) -> str:
    """One package's results as Markdown: counts, then every non-pass case."""
    c = report["counts"]
    icon = "❌" if c["fail"] else ("⚠️" if c["warn"] else "✅")
    lines = [
        f"### {icon} {report['label']} ({report['tier']} tier, flm {report['flm_version']})",
        "",
        f"{c['pass']} passed, {c['fail']} failed, {c['warn']} warnings, {c['skip']} skipped "
        f"in {report['seconds'] / 60:.1f} min. Suites: {', '.join(report['suites'])}.",
        "",
    ]
    if report.get("deselected"):
        # The api suite's manual cases (src/test/openai_api_test) run in no CI
        # job: counted on their own, so they do not read as the nightly's.
        # deselected has a row per model; the counts are of distinct cases.
        # A broad change's capped api picks (plan.api_capped) leave out cases
        # for that reason, not their tier: counted by model on their own.
        capped = sorted({d.get("model") for d in report["deselected"]
                         if str(d.get("why", "")).startswith("broad change:")})
        # So do a Test models line's later models of a family
        # (plan.line_api_caps; suites/api.py LINE_PREFIX) and the models a
        # job adds for their api core cases (EXTRA_PREFIX).
        line = sorted({d.get("model") for d in report["deselected"]
                       if str(d.get("why", "")).startswith("Test models line:")})
        extra = sorted({d.get("model") for d in report["deselected"]
                        if str(d.get("why", "")).startswith("extra core:")})
        # The nightly's Windows XRT job leaves most api models' variant and
        # full cases to its Linux XRT job (suites/api.py NIGHTLY_WINDOWS_WHY),
        # not to another tier: counted on their own.
        linux = [d for d in report["deselected"] if str(d.get("why", "")).startswith("nightly: Linux XRT")]
        # A case of scope once ran in this job, with another model.
        once = {(d.get("suite"), d.get("case")) for d in report["deselected"]
                if str(d.get("why", "")).startswith("scope once:")}
        apart = ("broad change:", "nightly: Linux XRT", "scope once:", "Test models line:", "extra core:")
        rows = [d for d in report["deselected"] if not str(d.get("why", "")).startswith(apart)]
        cases = {(d.get("suite"), d.get("case")): d.get("tier") for d in rows}
        manual = sum(1 for tier in cases.values() if tier == "manual")
        tiered = len(cases) - manual
        left = [f"{tiered} cases left to another tier"] if tiered else []
        if manual:
            left.append(f"{manual} manual cases no CI job runs")
        if linux:
            left.append(f"{len({(d.get('suite'), d.get('case')) for d in linux})} cases left to the "
                        f"Linux XRT nightly on {len({d.get('model') for d in linux})} models")
        if once:
            left.append(f"{len(once)} cases of scope once run with one model only")
        if capped:
            left.append(f"api capped on {len(capped)} models of a broad change")
        if line:
            left.append(f"api capped on {len(line)} later models of their family on the Test models line")
        if extra:
            left.append(f"api core cases only on {len(extra)} extra models")
        lines[-2] += f" {' and '.join(left)} (results.json lists them)."
    notable = [r for r in report["results"] if r["status"] in (FAIL, WARN)]
    if notable:
        lines += ["| | Suite | Case | Model | Detail |", "|---|---|---|---|---|"]
        for r in notable:
            mark = "❌" if r["status"] == FAIL else "⚠️"
            detail = r["detail"].replace("|", "\\|").replace("\n", " ")[:300]
            lines.append(f"| {mark} | {r['suite']} | {r['case']} | {r['model']} | {detail} |")
        lines.append("")
    per_suite = {}
    for r in report["results"]:
        s = per_suite.setdefault(r["suite"], {PASS: 0, FAIL: 0, WARN: 0, SKIP: 0, "s": 0.0})
        s[r["status"]] += 1
        s["s"] += r["seconds"]
    if per_suite:
        lines += ["| Suite | Pass | Fail | Warn | Skip | Time |", "|---|---|---|---|---|---|"]
        for name, s in per_suite.items():
            lines.append(f"| {name} | {s[PASS]} | {s[FAIL]} | {s[WARN]} | {s[SKIP]} "
                         f"| {s['s'] / 60:.1f} min |")
        lines.append("")
    # A pressure hammer left elsewhere (suites/pressure.py hammer_skipped: a
    # Windows job's to Linux, a merge queue entry's Linux job's to its pull
    # request's run) is a SKIP, which the failures table leaves out: say
    # which models, so a reader of "pressure passed" knows it held no hammer.
    for prefix, where in (("windows hammer skipped", "on a pull request and a push to main the Windows jobs "
                                                     "leave it to Linux (CI_PRESSURE_WIN_HAMMER"),
                          ("linux hammer skipped: in a merge queue entry", "a merge queue entry's Linux jobs leave "
                                                                          "it to the pull request's own run "
                                                                          "(CI_MQ_SCOPE")):
        unhammered = [r["model"] for r in report["results"]
                      if (r["suite"], r["case"], r["status"]) == ("pressure", "hammer", SKIP)
                      and str(r.get("detail") or "").startswith(prefix)]
        if unhammered:
            lines += [f"No pressure hammer on {', '.join(unhammered)} in this job: {where}; results.json says "
                      "why).", ""]
    return "\n".join(lines)


def configure_stdout() -> None:
    # The live log is the only progress a CI watcher sees; block buffering would
    # hold it until the job ends. Model output can be any script, which the
    # Windows console code page cannot always encode, and a print must never
    # be what ends a suite.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True, encoding="utf-8", errors="backslashreplace")
