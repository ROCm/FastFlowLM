# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""CPU Tests (cpu-tests.yml): which changes start it and which push its jobs
skip, read from the file. Its paths filter, matched as GitHub matches one,
leaves out a change of documentation or of CI files alone and keeps every
file its jobs read. Every job needs swap-gate, the first job, and its
condition (not-swap-push), evaluated with test_merge_queue's evaluator of
GitHub's expressions, skips it when the gate passed and said skip, and on
the dev-kit auto-swap's push to a pull request, and nothing else: a gate
that failed, timed out or did not run runs every job. A job that also needs
another job writes its own if:, which skips it too when that job did not
pass. The gate runs on a pull request's run but the App's push, neither its
checkouts nor its decision can fail it, and it reads the pull request's head
with a token that reads contents and workflow runs, nothing more
(test_swap_gate.py tests swap_gate.py itself). A newer push to a pull
request cancels the older run, and no other run cancels one."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_merge_queue as mq  # noqa: E402

REPO = HERE.parents[2]
WORKFLOW = REPO / ".github/workflows/cpu-tests.yml"
# The dev-kit auto-swap App's bot user, which pushes the swap commit
# (devkit-auto-swap.yml: <app-slug>[bot]).
SWAP_APP = "fastflowlm-devkit-swap-github-app[bot]"
GATE = "swap-gate"
ANCHOR = "not-swap-push"
GATE_SCRIPT = ".github/script/ci/swap_gate.py"
# A status function in a job's if: turns off GitHub's implicit success() &&.
STATUS_FUNCTION = re.compile(r"\b(?:success|failure|always|cancelled)\s*\(", re.I)
# What a job's if: is tried on: events and actors; the gate's result and
# skip output (it passed; it failed, at a checkout say, timed out or did
# not run); and the result of each other job it needs.
EVENTS = (("pull_request", "a-contributor"), ("pull_request", "dependabot[bot]"), ("pull_request", SWAP_APP),
          # a direct merge by the App, were the queue off
          ("push", SWAP_APP), ("push", "github-merge-queue[bot]"),
          ("workflow_dispatch", SWAP_APP), ("workflow_dispatch", "a-maintainer"))
GATE_ENDS = (("success", "true"), ("success", "false"), ("success", ""),
             ("failure", ""), ("failure", "true"), ("cancelled", ""), ("skipped", ""))
OTHER_ENDS = ("success", "failure", "cancelled", "skipped")


def read() -> str:
    return WORKFLOW.read_text(encoding="utf-8").replace("\r\n", "\n")


def pattern_regex(pattern: str) -> re.Pattern:
    """One of GitHub's filter patterns as a regex, for the characters
    cpu-tests.yml uses: * any run of characters but /, ** any run, **/ any
    run of whole directories (none too). Others are refused, not guessed."""
    if re.search(r"[?+\[\]{}!]", pattern):
        raise ValueError(f"{pattern!r}: only * and ** are read here")
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out))


def starts(patterns: list[str], files: list[str]) -> bool:
    """Whether a change of these files starts the workflow: a file is in
    when the last pattern it matches has no !, and one file in is enough."""
    def kept(path: str) -> bool:
        state = False
        for p in patterns:
            negative = p.startswith("!")
            if pattern_regex(p[1:] if negative else p).fullmatch(path):
                state = not negative
        return state
    return any(kept(f) for f in files)


def events(text: str) -> dict[str, str]:
    """The on: block's events, each with its body."""
    block = re.search(r"^on:\n((?:(?:  .*)?\n)*)", text, re.M).group(1)
    return {m.group(1): m.group(2) for m in re.finditer(r"^  ([\w-]+):\n((?:(?:    .*)?\n)*)", block, re.M)}


def jobs(text: str) -> list[tuple[str, str]]:
    """Each job's name and body, in the file's order."""
    body = text.split("\njobs:\n", 1)[1]
    names = re.findall(r"^  ([\w-]+):$", body, re.M)
    return [(name, mq.job(body, name)) for name in names]


def needs_of(body: str) -> list[str]:
    """A job's needs: one name, a flow list or a block list."""
    value = mq.value(body, "needs", 4)
    if value is None:
        return []
    if value.startswith("["):
        return [n.strip() for n in value.strip("[]").split(",") if n.strip()]
    if value:
        return [value]
    m = re.search(r"^    needs:\n((?:      - .*\n)+)", body, re.M)
    return re.findall(r"^      - ([\w-]+)", m.group(1), re.M) if m else []


def condition_of(body: str) -> str | None:
    """A job's if:, without the anchor that names it (if: &name ...)."""
    raw = mq.value(body, "if", 4)
    if raw and raw.startswith(f"&{ANCHOR} "):
        return mq.value(body.replace(f"    if: &{ANCHOR} ", "    if: ", 1), "if", 4)
    return raw


class Run(mq.Expr):
    """mq's evaluator, with cancelled() as the run is."""

    def __init__(self, source: str, cancelled: bool):
        super().__init__(source)
        self.cancelled = cancelled

    def call(self, name, args):
        if name.lower() == "cancelled":
            return self.cancelled
        return super().call(name, args)


def job_runs(condition: str, github: dict, needs: dict | None = None, cancelled: bool = False) -> bool:
    """Whether GitHub runs a job with this if:, given the jobs it needs (name
    -> {"result", "outputs"}). An if: with no status function in it is
    success() && (if:), and success() holds when every needed job passed: a
    needed job skipped or failed skips the job."""
    needs = needs or {}
    source = condition.strip()
    if source.startswith("${{") and source.endswith("}}"):
        source = source[3:-2]
    if not STATUS_FUNCTION.search(source):
        source = f"success() && ({source})"
    ok = not cancelled and all(j["result"] == "success" for j in needs.values())
    return mq.truthy(Run(source, cancelled).evaluate({"github": github, "needs": needs}, ok))


def gate_end(result: str, skip: str) -> dict:
    """The gate as a job that needs it sees it."""
    return {"result": result, "outputs": {"skip": skip} if skip else {}}


def should_run(event: str, actor: str, result: str, skip: str, others: str = "success") -> bool:
    """Whether a job runs, by the top of cpu-tests.yml: not on the App's push
    to a pull request, nor when the gate passed and said skip, nor when
    another job it needs did not pass."""
    app_push = event == "pull_request" and actor == SWAP_APP
    return others == "success" and not app_push and not (result == "success" and skip == "true")


def misruns(condition: str, others: list[str]) -> list[str]:
    """The cases in which a job with this if:, needing the gate and the jobs
    others, runs when it should not or does not run when it should."""
    found = []
    for event, actor in EVENTS:
        for result, skip in GATE_ENDS:
            for other in OTHER_ENDS if others else ("success",):
                needs = {GATE: gate_end(result, skip), **{o: {"result": other, "outputs": {}} for o in others}}
                want = should_run(event, actor, result, skip, other)
                if job_runs(condition, {"event_name": event, "actor": actor}, needs) != want:
                    found.append(f"{'runs' if not want else 'skips'} on {event} by {actor} with the gate "
                                 f"{result} (skip={skip or 'empty'})"
                                 + (f" and {', '.join(others)} {other}" if others else ""))
    return found


class PathsFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read()
        m = re.search(r"^    paths: &([\w-]+)\n((?:      (?:- '[^']*'|#.*)\n)+)", cls.text, re.M)
        cls.anchor = m.group(1)
        cls.patterns = re.findall(r"^      - '([^']*)'$", m.group(2), re.M)

    def test_a_pull_request_and_a_push_filter_alike(self):
        ev = events(self.text)
        self.assertEqual(set(ev), {"push", "pull_request", "workflow_dispatch"})
        self.assertIn(f"    paths: &{self.anchor}\n", ev["push"])
        self.assertIn(f"    paths: *{self.anchor}\n", ev["pull_request"])
        # a tag push and a dispatch run every job
        self.assertIn("    tags:\n      - '*'\n", ev["push"])
        self.assertEqual(ev["workflow_dispatch"].strip(), "")

    def test_documentation_or_ci_alone_starts_nothing(self):
        for files in (["README.md"], ["docs/index.md", "docs/docs/models/qwen3.md"], ["assets/logo.png"],
                      ["src/test/openai_api_test/README.md", "flm-dev-kit/AGENTS.md", "CONTRIBUTING.md"],
                      [".github/script/ci/changes.py"], [".github/workflows/build-and-test.yml"],
                      [".github/script/npu_test/plan.py", ".github/ci/manifest.yml", ".github/CODEOWNERS"],
                      [".github/script/ci/test_cpu_tests.py", "docs/news.md"],
                      [".github/script/ci/test_swap_gate.py"]):
            with self.subTest(files=files):
                self.assertFalse(starts(self.patterns, files))

    def test_code_or_a_file_the_jobs_read_starts_it(self):
        for files in (["src/server/server.cpp"], ["src/model_list.json"], ["src/test/sampler/test_sampler.cpp"],
                      ["src/lib/xrt/flm_qwen3.lib"], ["src/xclbins/qwen3/attn.xclbin"], ["third_party/xgrammar"],
                      [".gitmodules"], ["hrx-integration/hrx-release.env"], ["flm-dev-kit/FLM_DLL/engines.json"],
                      ["src/test/openai_api_test/check_exact_retry_families.py"],
                      ["README.md", ".github/script/ci/changes.py", "src/include/modules/top_k.hpp"],
                      [".github/workflows/cpu-tests.yml"], [".github/script/ci/setup_windows_deps.ps1"],
                      [".github/windows-deps/manifest.json"], [".github/script/ci/oga_hipep_tests.ps1"],
                      [GATE_SCRIPT]):
            with self.subTest(files=files):
                self.assertTrue(starts(self.patterns, files))

    def test_every_ci_file_a_job_names_starts_it(self):
        """A job that reads another .github file must add it to paths:
        else a change of that file alone would test nothing."""
        body = self.text.split("\njobs:\n", 1)[1]
        named = {m.group(0).replace("\\", "/").rstrip("/.") for m in re.finditer(r"\.github[/\\][\w.\\/*-]+", body)}
        self.assertGreaterEqual(len(named), 3, named)
        for path in sorted(named):
            with self.subTest(path=path):
                self.assertTrue(starts(self.patterns, [path.replace("**", "x").replace("*", "x")]),
                                f"{path} is read by a job of cpu-tests.yml: add it to its paths filter")


def gate_problems(text: str) -> list[str]:
    """Why a job of the workflow text would not wait for the gate or skip by
    it, each with what to do; empty when every job does."""
    listed = jobs(text)
    names = [name for name, _ in listed]
    found = []
    if names[:1] != [GATE]:
        found.append(f"{GATE}: make it the first job (the first is {names[0] if names else 'none'}): every "
                     "other job needs it, so add a new job after it")
    after = names[names.index(GATE) + 1] if GATE in names[:-1] else None
    for name, body in listed:
        if name == GATE:
            continue
        needs = needs_of(body)
        others = [n for n in needs if n != GATE]
        if GATE not in needs:
            found.append(f"{name}: add needs: {GATE} (beside its other needs, if any), so it waits for the gate")
        condition = mq.value(body, "if", 4) or ""
        if condition.startswith(f"&{ANCHOR} "):
            if after and name != after:
                found.append(f"{name}: only the first job after {GATE} ({after}) writes the condition out "
                             f"(if: &{ANCHOR} ...): YAML reads no alias before its anchor")
            elif others:
                found.append(f"{name}: the job that writes the condition out (if: &{ANCHOR} ...), which every "
                             f"job names, needs {GATE} alone: a job that needs {', '.join(others)} goes after it, "
                             "with its own if:")
        elif others:
            # !cancelled() lifts the implicit success() of every job a job
            # needs: not-swap-push alone would run it when one failed.
            try:
                wrong = [f"its if: is *{ANCHOR}"] if condition == f"*{ANCHOR}" else misruns(condition, others)
            except (ValueError, IndexError, KeyError) as exc:
                wrong = [f"its if: does not read ({exc})"]
            if wrong:
                found.append(f"{name}: it also needs {', '.join(others)}: write its own if:, {ANCHOR}'s with "
                             + " && ".join(f"needs.{o}.result == 'success'" for o in others)
                             + f" added, else it runs when that job failed or was skipped ({wrong[0]})")
        elif condition != f"*{ANCHOR}":
            found.append(f"{name}: add if: *{ANCHOR}, so a dev-kit swap commit's push skips it and a gate that "
                         "failed runs it")
    if after and not (mq.value(dict(listed)[after], "if", 4) or "").startswith(f"&{ANCHOR} "):
        found.append(f"{after}: the first job after {GATE} writes the condition out (if: &{ANCHOR} ...)")
    return found


class SwapPush(unittest.TestCase):
    """Every job but the gate needs it, and its if: is one condition, written
    out on the first of them (&not-swap-push) and named on the others."""

    @classmethod
    def setUpClass(cls):
        cls.text = read()
        cls.jobs = jobs(cls.text)

    def condition(self) -> str:
        self.assertEqual(self.jobs[0][0], GATE)
        name, body = self.jobs[1]
        self.assertTrue((mq.value(body, "if", 4) or "").startswith(f"&{ANCHOR} "), name)
        return condition_of(body)

    def test_every_job_needs_the_gate_and_has_the_condition(self):
        self.assertGreaterEqual(len(self.jobs), 31)
        self.assertEqual(gate_problems(self.text), [])
        self.assertEqual(self.text.count(f"&{ANCHOR}"), 1)

    def added(self, edited: str) -> list[str]:
        """The problems of edited, this file with a job added, that the file
        itself does not have (a job of another open pull request may lack the
        gate: the test above names it)."""
        self.assertNotEqual(edited, self.text, "the edit changed nothing: a job it names was renamed or moved")
        before = gate_problems(self.text)
        return [p for p in gate_problems(edited) if p not in before]

    def among(self, job: str) -> str:
        return self.text.replace("\n  auto-route:\n", "\n" + job + "  auto-route:\n", 1)

    def test_a_job_added_without_the_gate_is_named(self):
        """As open pull requests add jobs: one with the old if: alone, among
        the others; one with no if:, before the gate; one right after the
        gate, naming the condition before it is written out."""
        job = "  new-job:\n    if: *not-swap-push\n    runs-on: ubuntu-latest\n    steps:\n      - run: 'true'\n\n"
        self.assertEqual(self.added(self.among(job)), [f"new-job: add needs: {GATE} (beside its other needs, if "
                                                       "any), so it waits for the gate"])
        before = self.added(self.text.replace("\njobs:\n", "\njobs:\n" + job.replace("    if: *not-swap-push\n", ""),
                                              1))
        self.assertEqual([p.split(":")[0] for p in before], [GATE, "new-job", "new-job"])
        self.assertIn("make it the first job (the first is new-job)", before[0])
        first = self.added(self.text.replace("\n  model-residency:\n", "\n" + job + "  model-residency:\n", 1))
        self.assertEqual([p.split(":")[0] for p in first], ["new-job", "model-residency", "new-job"])
        self.assertIn("YAML reads no alias before its anchor", first[1])

    def test_a_job_that_needs_another_writes_its_own_if(self):
        """!cancelled() in not-swap-push lifts the implicit success() of every
        job a job needs: with that if: alone, a job that also needs build
        would run when build failed or was skipped."""
        job = (f"  new-job:\n    needs: [build, {GATE}]\n    if: *not-swap-push\n    runs-on: ubuntu-latest\n"
               "    steps:\n      - run: 'true'\n\n")
        self.assertEqual(needs_of(dict(jobs(self.among(job)))["new-job"]), ["build", GATE])
        problems = self.added(self.among(job))
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(problems[0].startswith("new-job: it also needs build: write its own if:, not-swap-push's "
                                               "with needs.build.result == 'success' added"), problems[0])
        # not-swap-push's terms and build's success: no problem, needs as a
        # flow or a block list.
        anchored = self.condition()
        own = anchored.replace("!cancelled() && ", "!cancelled() && needs.build.result == 'success' && ", 1)
        self.assertNotEqual(own, anchored)
        good = job.replace("    if: *not-swap-push\n", f"    if: {own}\n")
        self.assertEqual(self.added(self.among(good)), [])
        block = good.replace(f"    needs: [build, {GATE}]\n", f"    needs:\n      - build\n      - {GATE}\n")
        self.assertEqual(needs_of(dict(jobs(self.among(block)))["new-job"]), ["build", GATE])
        self.assertEqual(self.added(self.among(block)), [])
        # An if: that leaves out build's success, the gate's skip or the
        # App's push, or has no status function (a failed gate skips it).
        build = "needs.build.result == 'success'"
        skip = f"!(needs.{GATE}.result == 'success' && needs.{GATE}.outputs.skip == 'true')"
        app = f"(github.event_name != 'pull_request' || github.actor != '{SWAP_APP}')"
        for name, wrong, case in (
                ("no build", anchored, "runs on pull_request by a-contributor with the gate success (skip=false) "
                                       "and build failure"),
                ("no skip", f"${{{{ !cancelled() && {build} && {app} }}}}",
                 "runs on pull_request by a-contributor with the gate success (skip=true) and build success"),
                ("no App", f"${{{{ !cancelled() && {build} && {skip} }}}}",
                 f"runs on pull_request by {SWAP_APP} with the gate success (skip=false) and build success"),
                ("implicit success()", f"{build} && {skip} && {app}",
                 "skips on pull_request by a-contributor with the gate failure (skip=empty) and build success")):
            with self.subTest(name):
                problems = self.added(self.among(job.replace("    if: *not-swap-push\n", f"    if: {wrong}\n")))
                self.assertEqual(len(problems), 1, problems)
                self.assertTrue(problems[0].endswith(f"({case})"), problems[0])
        # The job that writes the condition out needs the gate alone: every
        # job names its if:.
        first = self.text.replace("\n  model-residency:\n    needs: swap-gate\n",
                                  f"\n  model-residency:\n    needs: [build, {GATE}]\n", 1)
        problems = self.added(first)
        self.assertEqual([p.split(":")[0] for p in problems], ["model-residency"])
        self.assertIn(f"needs {GATE} alone: a job that needs build goes after it", problems[0])

    def test_what_runs_a_job(self):
        condition = self.condition()
        for event, actor in EVENTS:
            for result, skip in GATE_ENDS:
                with self.subTest(event=event, actor=actor, gate=result, skip=skip):
                    self.assertEqual(job_runs(condition, {"event_name": event, "actor": actor},
                                              {GATE: gate_end(result, skip)}),
                                     should_run(event, actor, result, skip))
        # The rule itself, spelled out: no job on the App's push to a pull
        # request, nor after a gate that passed and said skip; else every job.
        self.assertFalse(should_run("pull_request", SWAP_APP, "failure", ""))
        self.assertFalse(should_run("pull_request", "a-contributor", "success", "true"))
        self.assertTrue(should_run("pull_request", "a-contributor", "failure", "true"))
        self.assertTrue(should_run("push", SWAP_APP, "skipped", ""))
        self.assertEqual(misruns(condition, []), [])

    def test_a_cancelled_run_starts_no_job(self):
        condition = self.condition()
        for result in ("success", "failure", "skipped"):
            with self.subTest(gate=result):
                self.assertFalse(job_runs(condition, {"event_name": "pull_request", "actor": "a-contributor"},
                                          {GATE: {"result": result, "outputs": {}}}, cancelled=True))

    def test_from_the_event_to_the_jobs(self):
        """The gate's if: and the jobs' together: says is what the gate
        writes when it runs."""
        gate, condition = mq.value(dict(self.jobs)[GATE], "if", 4), self.condition()
        for event, actor, says, want in (("pull_request", "a-contributor", "false", True),
                                         ("pull_request", "a-contributor", "true", False),  # a swap commit
                                         ("pull_request", SWAP_APP, None, False),  # no gate, no job
                                         ("push", "a-maintainer", None, True),
                                         ("push", SWAP_APP, None, True),
                                         ("workflow_dispatch", "a-maintainer", None, True)):
            github = {"event_name": event, "actor": actor}
            with self.subTest(event=event, actor=actor, says=says):
                ran = job_runs(gate, github)
                self.assertEqual(ran, says is not None)
                needs = {GATE: {"result": "success", "outputs": {"skip": says}} if ran
                         else {"result": "skipped", "outputs": {}}}
                self.assertEqual(job_runs(condition, github, needs), want)


class SwapGate(unittest.TestCase):
    """The gate job (swap_gate.py itself is test_swap_gate.py's): when it
    runs, that neither its checkouts nor its decision can fail it and its
    timeouts bound how long the jobs wait, what it checks out, and its
    token."""

    STEPS = ("Check out the gate script", "Check out the pull request's head", "Decide")

    @classmethod
    def setUpClass(cls):
        cls.text = read()
        cls.gate = dict(jobs(cls.text))[GATE]

    def decide(self, checkouts: str) -> tuple[subprocess.CompletedProcess, str, str, list | None]:
        """Decide's script, run as the runner runs it (bash -e) in a
        workspace, after checkouts with these outcomes (CHECKOUTS), with a
        python3 that writes skip=true and keeps its arguments: (the process,
        the output, the step summary, python3's arguments or None)."""
        step = mq.step(self.gate, "Decide")
        script = "\n".join(line[10:] for line in step.split("        run: |\n", 1)[1].splitlines())
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "bin").mkdir()
            fake = work / "bin" / "python3"
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGS"\necho skip=true >> "$GITHUB_OUTPUT"\n',
                            encoding="utf-8")
            fake.chmod(0o755)
            for name in ("output", "summary"):
                (work / name).write_text("", encoding="utf-8")
            env = {"PATH": f"{work / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}", "ARGS": str(work / "args"),
                   "GITHUB_OUTPUT": str(work / "output"), "GITHUB_STEP_SUMMARY": str(work / "summary"),
                   "GITHUB_REPOSITORY": "ROCm/FastFlowLM", "HEAD_SHA": "c" * 40, "GH_TOKEN": "t",
                   "CHECKOUTS": checkouts}
            res = subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], cwd=work, env=env,
                                 capture_output=True, text=True)
            args = (work / "args").read_text(encoding="utf-8").splitlines() if (work / "args").exists() else None
            return (res, (work / "output").read_text(encoding="utf-8"),
                    (work / "summary").read_text(encoding="utf-8"), args)

    def test_a_pull_requests_run_but_the_apps_push(self):
        condition = mq.value(self.gate, "if", 4)
        for event, actor, want in (("pull_request", "a-contributor", True), ("pull_request", "dependabot[bot]", True),
                                   ("pull_request", SWAP_APP, False), ("push", "a-maintainer", False),
                                   ("push", SWAP_APP, False), ("workflow_dispatch", "a-maintainer", False)):
            with self.subTest(event=event, actor=actor):
                self.assertEqual(job_runs(condition, {"event_name": event, "actor": actor}), want)
        self.assertEqual(needs_of(self.gate), [])

    def test_it_fails_open(self):
        # Its steps continue on error and time out on their own, together
        # within the job's timeout with a minute left for Set up job: a
        # checkout that fails or stalls leaves Decide to say skip=false, and
        # the job fails only outside its steps. Then, as when it is cut off,
        # skip is empty and every job runs (SwapPush).
        timeout = int(mq.value(self.gate, "timeout-minutes", 4))
        self.assertEqual(timeout, 5)
        self.assertEqual(mq.value(self.gate, "skip", 6), "${{ steps.gate.outputs.skip }}")
        self.assertEqual(re.findall(r"^      - name: (.*)$", self.gate, re.M), list(self.STEPS))
        steps = [mq.step(self.gate, name) for name in self.STEPS]
        for name, step in zip(self.STEPS, steps):
            with self.subTest(step=name):
                self.assertEqual(mq.value(step, "continue-on-error", 8), "true")
                self.assertIsNone(mq.value(step, "if", 8))
        self.assertLessEqual(sum(int(mq.value(step, "timeout-minutes", 8)) for step in steps), timeout - 1)
        # Not the job: GitHub reports a job that continues on error as passed
        # to the jobs that need it, a failed gate's skip with it.
        self.assertIsNone(mq.value(self.gate, "continue-on-error", 4))
        self.assertEqual([mq.value(step, "id", 8) for step in steps], ["script", "head", "gate"])
        self.assertEqual(mq.value(steps[2], "CHECKOUTS", 10), "${{ steps.script.outcome }} ${{ steps.head.outcome }}")

    def test_decide_runs_the_script_only_after_both_checkouts(self):
        res, out, summary, args = self.decide("success success")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertEqual(args, ["-I", GATE_SCRIPT, "--head", "c" * 40, "--repository", "ROCm/FastFlowLM",
                                "--repo-root", "head", "--github-output"])
        self.assertEqual((out, summary), ("skip=true\n", ""))
        # A checkout that failed or timed out: skip=false, said in the log and
        # the summary, as swap_gate.py says it.
        for checkouts in ("failure success", "success failure", "failure failure", "success cancelled", " "):
            with self.subTest(checkouts=checkouts):
                res, out, summary, args = self.decide(checkouts)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertIsNone(args)
                self.assertEqual(out, "skip=false\n")
                why = f"a checkout failed or timed out (the script's, the head's: {checkouts})"
                self.assertEqual(res.stdout, f"swap gate: skip=false: {why}\n")
                self.assertEqual(summary, f"**Swap gate: skip=false, every job runs.** {why}\n")

    def test_what_it_checks_out(self):
        script = mq.step(self.gate, "Check out the gate script")
        head = mq.step(self.gate, "Check out the pull request's head")
        decide = mq.step(self.gate, "Decide")
        for step in (script, head):
            self.assertIn("uses: actions/checkout@", step)
            self.assertEqual(mq.value(step, "persist-credentials", 10), "false")
        # The script, alone, from the commit the workflow file is read from
        # (no ref: the pull request's merge commit).
        self.assertIsNone(mq.value(script, "ref", 10))
        self.assertIsNone(mq.value(script, "path", 10))
        self.assertEqual(mq.value(script, "sparse-checkout-cone-mode", 10), "false")
        self.assertEqual(mq.value(script, "sparse-checkout", 10), f"/{GATE_SCRIPT}")
        self.assertTrue((REPO / GATE_SCRIPT).is_file())
        # The head, whose only parent a swap commit's is, not the merge commit
        # (main and the head); its parent too; commits and trees, no file.
        self.assertEqual(mq.value(head, "ref", 10), "${{ github.event.pull_request.head.sha }}")
        self.assertEqual(mq.value(head, "fetch-depth", 10), "2")
        self.assertEqual(mq.value(head, "filter", 10), "blob:none")
        self.assertEqual(mq.value(head, "sparse-checkout-cone-mode", 10), "false")
        self.assertEqual(mq.value(head, "sparse-checkout", 10), "'!/*'")
        run = mq.value(decide, "run", 8) + " "
        self.assertIn(f" --repo-root {mq.value(head, 'path', 10)} ", run)
        self.assertIn(' --head "${HEAD_SHA}" ', run)
        self.assertEqual(mq.value(decide, "HEAD_SHA", 10), "${{ github.event.pull_request.head.sha }}")
        self.assertEqual(mq.value(decide, "GH_TOKEN", 10), "${{ github.token }}")
        # What comes from the event goes in through env:, never into the script.
        self.assertNotIn("${{", run)

    def test_its_token(self):
        # contents: read for the checkouts, actions: read for this workflow's
        # runs on the tested commit; the workflow's and the other jobs' stay
        # contents: read.
        self.assertEqual(mq.permissions(self.gate, 4), {"contents": "read", "actions": "read"})
        self.assertEqual(mq.permissions(self.text, 0), {"contents": "read"})
        for name, body in jobs(self.text):
            if name != GATE:
                with self.subTest(job=name):
                    self.assertIsNone(mq.permissions(body, 4))


class Concurrency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        block = re.search(r"^concurrency:\n((?:  .*\n)+)", read(), re.M).group(1)
        cls.group = mq.value(block, "group", 2)
        cls.cancel = mq.value(block, "cancel-in-progress", 2)

    def group_of(self, event: str, actor: str, run_id: int, ref: str = "refs/pull/7/merge") -> str:
        ctx = {"github": {"event_name": event, "actor": actor, "ref": ref, "run_id": run_id}}
        return mq.text(mq.render(self.group, ctx))

    def test_a_newer_push_to_a_pull_request_cancels_the_older_run(self):
        self.assertEqual(self.cancel, "true")
        self.assertEqual(self.group_of("pull_request", "a-contributor", 1), "cpu-tests-refs/pull/7/merge")
        self.assertEqual(self.group_of("pull_request", "a-maintainer", 2), "cpu-tests-refs/pull/7/merge")

    def test_no_other_run_cancels_one(self):
        """The swap push's run (no job) would cancel the tested commit's,
        a re-run of it say; a push to main or a tag, an earlier push's."""
        for event, actor, ref in (("pull_request", SWAP_APP, "refs/pull/7/merge"),
                                  ("push", "github-merge-queue[bot]", "refs/heads/main"),
                                  ("push", "a-maintainer", "refs/tags/v1.0.17"),
                                  ("workflow_dispatch", "a-maintainer", "refs/heads/a-branch")):
            with self.subTest(event=event, actor=actor):
                self.assertEqual(self.group_of(event, actor, 99, ref), "cpu-tests-99")


if __name__ == "__main__":
    unittest.main()
