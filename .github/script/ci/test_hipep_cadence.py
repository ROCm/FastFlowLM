# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for hipep_cadence.py, the HIPEP full-tier cadence:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci

The GitHub API is FakeApi, every call of it: Build and Test's schedule runs
(newest first, this run among them), each run's latest-attempt jobs and
their annotations. git is real: throwaway repositories for the triggers,
and this checkout for a push's selection (changes.decide on a gpt-oss
frontend, as the repository's catalog and machines have them). The
workflow tests read build-and-test.yml, its conditions evaluated with
test_merge_queue.py's evaluator."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import ci_alert  # noqa: E402
import devkit_swap as ds  # noqa: E402
import hipep_cadence as hc  # noqa: E402
import hipep_machines as hm  # noqa: E402
import test_merge_queue as tmq  # noqa: E402

NOW = datetime(2026, 12, 28, 6, 45, tzinfo=timezone.utc)
THIS = 900
HALO = "Test Windows HIPEP (stx-halo)"
SHARED = "Test Windows HIPEP (npu-runners)"
HALO_ENTRY = {"id": "stx-halo", "runs-on": ["self-hosted", "windows", "x64", "oga-hipep", "stx-halo"],
              "max-model-gb": 0, "standby": True, "full-every-days": 7}
SHARED_ENTRY = {"id": "npu-runners", "runs-on": ["self-hosted", "windows", "x64", "npu", "sweep", "oga-hipep"],
                "max-model-gb": 32, "max-tier": "pr", "changed-models": False}
CONFIG = json.dumps({"machines": [HALO_ENTRY, SHARED_ENTRY]})
MACHINES = hm.load(CONFIG)
KIND = MACHINES[0]
# oga-hipep entries as src/model_list.json has them (size in bytes), and an
# NPU one larger than the shared runners hold.
CATALOG = {"models": {
    "gpt-oss-oga-hipep": {"120b": {"name": "go", "size": 69.3e9, "details": {"family": "gpt-oss"}}},
    "gemma3-oga-hipep": {"4b": {"name": "g3", "size": 4.4e9, "details": {"family": "gemma3"}}},
    "minicpm-v-4.7-oga-hipep": {"1b": {"name": "mc", "size": 3.2e9, "details": {"family": "minicpm-v-4.7"}}},
    "gpt-oss": {"120b": {"name": "npu", "size": 70e9, "details": {"family": "gpt-oss"}}},
}}


def stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def nightly(rid: int, days: float, sha: str = "a" * 40, weekly: bool = False) -> dict:
    """A schedule run of main, created days before NOW."""
    return {"id": rid, "event": "schedule", "head_branch": "main", "created_at": stamp(NOW - timedelta(days=days)),
            "head_sha": sha, "html_url": f"https://x/runs/{rid}",
            "display_title": hc.WEEKLY_TITLE if weekly else "Build and Test"}


def job(name: str = HALO, conclusion="success", status="completed", jid: int = 7, test=None) -> dict:
    """A latest-attempt job, its steps as the jobs API lists them: its Test
    step ended as the job did (skipped when the job did not run to an end),
    or as test says."""
    if test is None:
        test = conclusion if conclusion in hc.RAN else "skipped"
    return {"id": jid, "name": name, "status": status, "conclusion": conclusion,
            "steps": [{"name": "Set up job", "conclusion": "success"}, {"name": hc.TEST_STEP, "conclusion": test}]}


class FakeApi:
    """hipep_cadence.Api's calls on fixed data: the schedule runs, newest
    first (this one, THIS, created this_days before NOW: minutes, or a
    re-run of an older nightly), a run by id, jobs by run id, annotations
    by job id; fail names the calls that raise as an HTTP error would."""

    def __init__(self, runs: list, jobs: dict | None = None, notes: dict | None = None, fail=(),
                 this_days: float = 0.01):
        self.runs = sorted([nightly(THIS, this_days)] + runs, key=lambda r: r["created_at"], reverse=True)
        self.jobs, self.notes, self.fail = jobs or {}, notes or {}, set(fail)
        self.calls: list = []

    def _call(self, what, *key):
        self.calls.append((what, *key))
        if what in self.fail:
            raise ds.SwapError(f"GitHub API {what}: HTTP 502")

    def run(self, run_id):
        self._call("run", run_id)
        found = [r for r in self.runs if str(r["id"]) == str(run_id)]
        if not found:
            raise ds.SwapError(f"GitHub API actions/runs/{run_id}: HTTP 404")
        return found[0]

    def schedule_runs(self, page):
        self._call("runs", page)
        return self.runs[(page - 1) * hc.RUNS_PER_PAGE:page * hc.RUNS_PER_PAGE]

    def jobs_page(self, run_id, page):
        self._call("jobs", run_id, page)
        return self.jobs.get(run_id, [])[(page - 1) * ds.JOBS_PER_PAGE:page * ds.JOBS_PER_PAGE]

    def annotations(self, job_id):
        self._call("annotations", job_id)
        return self.notes.get(job_id, [])

    def read(self, what: str) -> list:
        return [c[1] for c in self.calls if c[0] == what]


def judge(api, triggers=(), machines=MACHINES, kind=KIND, now=NOW):
    """judge_kind with triggers() mocked (git is the Triggers tests')."""
    runs = hc.nightlies(api, str(THIS), now, hc.WALK)
    with mock.patch.object(hc, "triggers", return_value=list(triggers)) as trig:
        out = hc.judge_kind(api, kind, machines, runs, now, Path("."), "HEAD")
    return out, trig


class LastFull(unittest.TestCase):
    def test_the_newest_nightly_that_ran_it(self):
        api = FakeApi([nightly(1, 1), nightly(2, 2)], {1: [job(conclusion="failure")], 2: [job()]})
        out, _ = judge(api)
        self.assertEqual(out.last.run["id"], 1)
        self.assertEqual(api.read("annotations"), [7])

    def test_cancelled_skipped_running_and_lost_runs_count_as_not_run(self):
        lost = [{"message": "The self-hosted runner: xconucstrhalo86 lost communication with the server."}]
        shutdown = [{"message": "The runner has received a shutdown signal."}]
        api = FakeApi([nightly(i, i) for i in range(1, 7)],
                      {1: [job(conclusion="cancelled")], 2: [job(conclusion="skipped")],
                       3: [job(conclusion=None, status="in_progress")], 4: [job(conclusion="failure", jid=40)],
                       5: [job(conclusion="failure", jid=50)], 6: [job(conclusion="failure", jid=60)]},
                      notes={40: lost, 50: shutdown, 60: [{"message": "Process completed with exit code 1."}]})
        out, _ = judge(api)
        self.assertEqual(out.last.run["id"], 6)
        self.assertEqual(len(out.passed), 5)
        self.assertIn("cancelled, not run to an end", out.passed[0])
        self.assertIn("in_progress, not run to an end", out.passed[2])
        self.assertIn("lost its runner", out.passed[3])

    def test_a_job_that_did_not_run_its_test_step_ran_no_tier(self):
        """A failed download, package or runner set-up skips the Test step:
        no model was tested, so the next night runs the full tier. A job
        whose steps the API does not list counts the same (fails open)."""
        early = [{"name": "Download package", "conclusion": "failure"}, {"name": hc.TEST_STEP, "conclusion": "skipped"},
                 {"name": "Bench", "conclusion": "skipped"}]
        api = FakeApi([nightly(1, 1), nightly(2, 2), nightly(3, 3)],
                      {1: [{**job(conclusion="failure", jid=10), "steps": early}], 2: [{**job(jid=20), "steps": []}],
                       3: [job(conclusion="failure", jid=30)]})
        out, _ = judge(api)
        self.assertEqual(out.last.run["id"], 3)
        self.assertEqual(out.passed, [
            f"nightly 1 ({nightly(1, 1)['created_at'][:10]}): {HALO} failure with its Test step skipped "
            "(it failed in Download package): no tier ran",
            f"nightly 2 ({nightly(2, 2)['created_at'][:10]}): {HALO} success with its Test step not listed: "
            "no tier ran"])
        # Only the failure that ran its Test step has its annotations read.
        self.assertEqual(api.read("annotations"), [30])
        out, _ = judge(FakeApi([nightly(1, 1)], {1: [{**job(conclusion="failure"), "steps": early}]}))
        self.assertTrue(out.due)
        self.assertIn("no nightly of the last 1 ran its full tier to an end", out.why)

    def test_a_nightly_without_the_job_is_passed_over(self):
        # A night the cadence left the Halo out: only the shared runners ran.
        api = FakeApi([nightly(1, 1), nightly(2, 2)], {1: [job(SHARED)], 2: [job()]})
        self.assertEqual(judge(api)[0].last.run["id"], 2)

    def test_this_run_the_weekly_run_and_later_runs_are_not_read(self):
        later = nightly(5, -1)
        api = FakeApi([later, nightly(6, 0.3, weekly=True), nightly(1, 1)],
                      {THIS: [job()], 5: [job()], 6: [job()], 1: [job()]})
        out, _ = judge(api)
        self.assertEqual(out.last.run["id"], 1)
        self.assertEqual(api.read("jobs"), [1])

    def test_a_rerun_of_an_older_nightly_reads_the_nightlies_before_it(self):
        """Re-run all jobs on a nightly 8 days old: the nightly after it,
        which ran the Halo on commits this one lacks, is no earlier run,
        and the ages count from this run's creation, not the clock."""
        api = FakeApi([nightly(950, 1, sha="e" * 40), nightly(800, 9, sha="b" * 40)],
                      {950: [job()], 800: [job()]}, this_days=8)
        ref = hc.run_created(api, str(THIS), NOW)
        self.assertEqual(ref, NOW - timedelta(days=8))
        runs = hc.nightlies(api, str(THIS), ref, hc.WALK)
        self.assertEqual([r["id"] for r in runs], [800])
        with mock.patch.object(hc, "triggers", return_value=[]) as trig:
            out = hc.judge_kind(api, KIND, MACHINES, runs, ref, Path("."), "HEAD")
        self.assertEqual(out.last.run["id"], 800)
        self.assertEqual(trig.call_args.args[3], "b" * 40)
        self.assertIn("(bbbbbbbbbb, 1.0 days ago, success); not due, next on 2026-12-26", out.line(ref))
        self.assertNotIn(950, api.read("jobs"))
        # A replay without a run counts from now, and asks for no run.
        api = FakeApi([])
        self.assertEqual(hc.run_created(api, "", NOW), NOW)
        self.assertEqual(api.calls, [])

    def test_it_reads_at_least_full_every_days_nightlies(self):
        runs = [nightly(i, i) for i in range(1, 31)]
        api = FakeApi(runs)
        self.assertEqual([r["id"] for r in hc.nightlies(api, str(THIS), NOW, hc.WALK)], list(range(1, 13)))
        self.assertEqual(api.read("runs"), [1])
        api = FakeApi(runs)
        self.assertEqual(len(hc.nightlies(api, str(THIS), NOW, 28)), 28)
        self.assertEqual(api.read("runs"), [1, 2])
        # The weekly run is no nightly: the walk reads past it.
        api = FakeApi([nightly(i, i, weekly=i % 7 == 0) for i in range(1, 20)])
        self.assertEqual(len(hc.nightlies(api, str(THIS), NOW, hc.WALK)), 12)

    def test_jobs_are_read_a_page_at_a_time_until_found(self):
        filler = [job(f"Test {i}", jid=100 + i) for i in range(45)]
        api = FakeApi([nightly(1, 1), nightly(2, 2)], {1: filler, 2: filler[:40] + [job()]})
        out, _ = judge(api)
        self.assertEqual(out.last.run["id"], 2)
        self.assertEqual([c[1:] for c in api.calls if c[0] == "jobs"], [(1, 1), (1, 2), (2, 1), (2, 2)])


class Due(unittest.TestCase):
    def test_no_earlier_nightly_is_due(self):
        out, trig = judge(FakeApi([]))
        self.assertTrue(out.due)
        self.assertIn("no earlier nightly", out.why)
        trig.assert_not_called()
        out, _ = judge(FakeApi([nightly(1, 1)], {1: [job(conclusion="cancelled")]}))
        self.assertTrue(out.due)
        self.assertIn("no nightly of the last 1 ran its full tier to an end", out.line(NOW))

    def test_six_point_four_days_is_not_due_and_six_point_six_is(self):
        out, trig = judge(FakeApi([nightly(1, 6.4, sha="b" * 40)], {1: [job()]}))
        self.assertFalse(out.due)
        trig.assert_called_once()
        self.assertEqual(trig.call_args.args[3:5], ("b" * 40, "HEAD"))
        # 6.5 days after 12-21 21:09 is 12-28 09:09, after the nightly's 06:17.
        self.assertEqual(out.next, date(2026, 12, 29))
        self.assertIn("not due, next on 2026-12-29", out.line(NOW))
        self.assertIn("https://x/runs/1 (bbbbbbbbbb, 6.4 days ago, success)", out.line(NOW))
        out, trig = judge(FakeApi([nightly(1, 6.6)], {1: [job()]}))
        self.assertTrue(out.due)
        self.assertEqual(out.why, "its 7-day cadence")
        trig.assert_not_called()

    def test_next_is_the_first_nightly_half_a_day_short_of_the_cadence(self):
        sunday = datetime(2026, 12, 27, 6, 29, tzinfo=timezone.utc)
        self.assertEqual(hc.next_date(sunday, 7), date(2027, 1, 3))
        self.assertEqual(hc.next_date(datetime(2026, 12, 27, 18, 0, tzinfo=timezone.utc), 7), date(2027, 1, 3))
        self.assertEqual(hc.next_date(datetime(2026, 12, 27, 18, 30, tzinfo=timezone.utc), 7), date(2027, 1, 4))

    def test_a_trigger_since_makes_it_due(self):
        out, _ = judge(FakeApi([nightly(1, 1)], {1: [job()]}), triggers=["the hip-ep and OGA runtime changed since"])
        self.assertTrue(out.due)
        self.assertIn("due: the hip-ep and OGA runtime changed since", out.line(NOW))

    def test_any_error_makes_it_due(self):
        for fail in ("jobs", "annotations"):
            with self.subTest(fail=fail):
                out, _ = judge(FakeApi([nightly(1, 1)], {1: [job(conclusion="failure")]}, fail={fail}))
                self.assertTrue(out.due)
                self.assertIn("could not be decided (GitHub API", out.why)
        for exc in (ds.SwapError("git: x"), ValueError("bad"), changes.ConfigError("catalog")):
            with self.subTest(exc=exc):
                api = FakeApi([nightly(1, 1)], {1: [job()]})
                runs = hc.nightlies(api, str(THIS), NOW, hc.WALK)
                with mock.patch.object(hc, "triggers", side_effect=exc):
                    out = hc.judge_kind(api, KIND, MACHINES, runs, NOW, Path("."), "HEAD")
                self.assertTrue(out.due)
                self.assertIn("could not be decided", out.why)


def git_in(cwd: Path):
    """git in cwd, with none of the user's hooks, signing or line endings."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c",
                               "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c", "core.hooksPath=/dev/null",
                               *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    return git


class Triggers(unittest.TestCase):
    """(a), (b) and (c) on a throwaway repository: base is the last full
    run's commit, then a commit of each kind of change."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.git = git_in(self.root)
        self.git("init", "-q", "-b", "main")
        self.base = self.commit({"src/model_list.json": json.dumps(CATALOG, indent=1), "README.md": "x\n",
                                 "src/server/server.cpp": "int x;\n"})

    def commit(self, files: dict) -> str:
        for rel, text in files.items():
            path = self.root / rel
            if text is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "change")
        return self.git("rev-parse", "HEAD")

    def catalog(self, edit) -> str:
        cat = json.loads(json.dumps(CATALOG))
        edit(cat["models"])
        return json.dumps(cat, indent=1)

    def found(self, head: str, machines=MACHINES, first: bool = True, selection=None) -> list:
        with mock.patch.object(hc, "push_selection", return_value=selection) as sel:
            out = hc.triggers(machines[0], machines, self.root, self.base, head, first=first)
        self.selection = sel
        return out

    def test_nothing_since_is_no_trigger(self):
        self.assertEqual(self.found(self.base), [])
        self.assertEqual(self.found(self.commit({"README.md": "y\n", "src/server/server.cpp": "int y;\n"})), [])
        self.selection.assert_called_once()

    def test_a_the_hip_ep_and_oga_runtime(self):
        for path in ("src/common/oga/oga_runtime_install.cpp", "src/include/oga/oga_runtime_install.hpp"):
            with self.subTest(path=path):
                self.base = self.git("rev-parse", "HEAD")
                head = self.commit({path: f"// {path}\n"})
                self.assertEqual(self.found(head), [
                    f"the hip-ep and OGA runtime changed since (1 file under src/common/oga/ or src/include/oga/: "
                    f"{path})"])
                self.selection.assert_not_called()

    def test_b_an_entry_only_this_kind_holds(self):
        def edit(models):
            models["gpt-oss-oga-hipep"]["120b"]["context"] = 8192
        self.assertEqual(self.found(self.commit({"src/model_list.json": self.catalog(edit)})), [
            "the catalog entry of gpt-oss-oga-hipep:120b (69 GB, more than the other kinds hold) was edited since"])

        def add(models):
            models["qwen4-oga-hipep"] = {"35b-a3b": {"name": "q4", "size": 42e9, "details": {"family": "qwen4"}}}
        added = self.commit({"src/model_list.json": self.catalog(add)})
        self.assertIn("qwen4-oga-hipep:35b-a3b (42 GB, more than the other kinds hold) was added since",
                      self.found(added)[0])
        self.base = added
        self.assertIn("qwen4-oga-hipep:35b-a3b (42 GB, more than the other kinds hold) was removed since",
                      self.found(self.commit({"src/model_list.json": json.dumps(CATALOG, indent=1)}))[0])

    def test_b_not_for_an_entry_the_others_hold_nor_an_npu_entry(self):
        def edit(models):
            models["gemma3-oga-hipep"]["4b"]["context"] = 8192
            models["gpt-oss"]["120b"]["context"] = 8192
        head = self.commit({"src/model_list.json": self.catalog(edit)})
        self.assertEqual(self.found(head), [])
        # With no other kind enabled, the Halo alone holds every model.
        alone = hm.load(json.dumps({"machines": [HALO_ENTRY, {**SHARED_ENTRY, "enabled": False}]}))
        self.assertEqual(self.found(head, alone), [
            "the catalog entry of gemma3-oga-hipep:4b (4 GB, no other kind is enabled) was edited since"])

    def test_c_the_push_would_run_it_on_the_pr_tier(self):
        head = self.commit({"src/server/server.cpp": "int z;\n"})
        found = self.found(head, selection=("", {"gpt-oss"}, [changes.HIPEP_SMOKE_MODEL, "gpt-oss-oga-hipep:120b"]))
        self.assertEqual(found, ["the changes since would run it on the pr tier: gpt-oss-oga-hipep:120b (69 GB) is "
                                 "larger than the other kinds hold"])
        files, head_text = self.selection.call_args.args[1:3]
        self.assertEqual((files, json.loads(head_text)), (["src/server/server.cpp"], CATALOG))

    def test_the_first_trigger_or_all_of_them(self):
        def edit(models):
            models["gpt-oss-oga-hipep"]["120b"]["context"] = 8192
        head = self.commit({"src/common/oga/oga_engine.cpp": "//\n", "src/model_list.json": self.catalog(edit)})
        self.assertEqual(len(self.found(head)), 1)
        self.assertEqual(len(self.found(head, first=False, selection=("gpt-oss-oga-hipep:120b", set(), []))), 3)

    def test_an_unknown_base_is_an_error(self):
        with self.assertRaises(ds.SwapError):
            hc.triggers(KIND, MACHINES, self.root, "f" * 40, "HEAD")
        with self.assertRaises(ds.SwapError):
            hc.triggers(KIND, MACHINES, self.root / "missing", self.base, "HEAD")

    def test_an_unreadable_catalog_is_an_error(self):
        head = self.commit({"src/model_list.json": None, "src/server/server.cpp": "int w;\n"})
        with self.assertRaises(ds.SwapError):
            self.found(head)


class PrTier(unittest.TestCase):
    """(c): hipep_machines.standby on the enabled kinds, from a push's
    selection (hipep_models, hipep_families, hipep_smoke's models)."""
    TEXT = json.dumps(CATALOG)

    def reason(self, selection, machines=MACHINES):
        return hc.pr_tier_reason(machines[0], machines, selection, self.TEXT)

    def test_reasons(self):
        smoke = changes.HIPEP_SMOKE_MODEL
        self.assertIsNone(self.reason(None))
        self.assertIsNone(self.reason(("", set(), [smoke])))
        self.assertIsNone(self.reason(("", {"gemma3"}, [smoke, "gemma3-oga-hipep:4b"])))
        self.assertIn("gpt-oss-oga-hipep:120b (69 GB) is larger than the other kinds hold",
                      self.reason(("", {"gpt-oss"}, [smoke, "gpt-oss-oga-hipep:120b"])))
        # New weights of any size go to the Halo (changed-models).
        self.assertEqual(self.reason(("gemma3-oga-hipep:4b", {"gemma3"}, [smoke])),
                         "the changes since would run it on the pr tier: it tests the change's models "
                         "(gemma3-oga-hipep:4b)")

    def test_not_because_no_other_kind_runs(self):
        alone = hm.load(json.dumps({"machines": [HALO_ENTRY, {**SHARED_ENTRY, "enabled": False}]}))
        self.assertIsNone(self.reason(("", set(), [changes.HIPEP_SMOKE_MODEL]), alone))
        self.assertEqual(hm.NO_OTHER_KIND, hm.why_standby_runs(alone[0], [], "", [], {}))

    def test_any_other_reason_is_a_trigger_whatever_its_wording(self):
        """standby()'s reasons by kind, not its lines: a reason reworded, or
        a line reworded, still triggers; only NO_OTHER_KIND does not."""
        selection = ("", {"gpt-oss"}, [changes.HIPEP_SMOKE_MODEL, "gpt-oss-oga-hipep:120b"])
        with mock.patch.object(hm, "why_standby_runs", return_value="a reason worded anew"):
            self.assertEqual(self.reason(selection), "the changes since would run it on the pr tier: a reason "
                                                     "worded anew")
        real = hm.standby

        def reworded(*args, **kw):
            kept, notes = real(*args, **kw)
            return kept, [n.replace("(standby): runs, ", "(standby) is needed: ") for n in notes]
        with mock.patch.object(hm, "standby", side_effect=reworded):
            self.assertIn("is larger than the other kinds hold", self.reason(selection))

    def test_a_kind_without_standby_runs_whenever_hipep_does(self):
        plain = hm.load(json.dumps({"machines": [{**HALO_ENTRY, "standby": False}, SHARED_ENTRY]}))
        self.assertIn("no standby", self.reason(("", set(), [changes.HIPEP_SMOKE_MODEL]), plain))
        self.assertIsNone(self.reason(None, plain))

    def test_the_repository_push_selection(self):
        """changes.decide as a push on this checkout: the gpt-oss frontend
        reaches the 69 GB model only the Halo holds; documentation runs no
        HIPEP."""
        root = hc.REPO_ROOT
        head_text = (root / changes.MODEL_LIST).read_text(encoding="utf-8")
        machines = hm.load((root / hm.CONFIG).read_text(encoding="utf-8"))
        kind = next(m for m in machines if m.get("full-every-days"))
        git = changes.Git(root, "HEAD", "HEAD")
        sel = hc.push_selection(git, ["src/common/AutoModel/modeling_gpt_oss.cpp"], head_text, root)
        self.assertIn("gpt-oss-oga-hipep:120b", sel[2])
        self.assertIn("gpt-oss-oga-hipep:120b", hc.pr_tier_reason(kind, machines, sel, head_text))
        self.assertIsNone(hc.push_selection(git, ["docs/index.md"], head_text, root))
        sel = hc.push_selection(git, ["src/server/server.cpp"], head_text, root)
        self.assertIsNotNone(sel)
        self.assertIsNone(hc.pr_tier_reason(kind, machines, sel, head_text))


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.config, self.output, self.summary = tmp / "machines.json", tmp / "output", tmp / "summary.md"
        self.config.write_text(CONFIG, encoding="utf-8")
        self.output.write_text("")

    def run_main(self, api, *extra, config=None, triggers=()) -> tuple[int, str]:
        if config is not None:
            self.config.write_text(config, encoding="utf-8")
        out = io.StringIO()
        with mock.patch.object(hc, "triggers", return_value=list(triggers)), \
                mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(self.output)}), contextlib.redirect_stdout(out):
            code = hc.main(["--run-id", str(THIS), "--config", str(self.config), "--summary", str(self.summary),
                            *extra], api=api, now=NOW)
        return code, out.getvalue()

    def outputs(self) -> dict:
        return dict(line.split("=", 1) for line in self.output.read_text().splitlines())

    def test_not_due(self):
        code, log = self.run_main(FakeApi([nightly(1, 1, sha="c" * 40)], {1: [job()]}), "--github-output")
        self.assertEqual(code, 0)
        out = self.outputs()
        self.assertEqual((out["due"], out["next"]), ("false", "2027-01-03"))
        self.assertEqual(out["note"], "stx-halo: last full run https://x/runs/1 (cccccccccc, 1.0 days ago, success); "
                                      "not due, next on 2027-01-03 or the night after a change that needs it")
        self.assertIn('Not due: "Pick HIPEP machines" leaves the kind out tonight, unless no other kind would run. '
                      f"{out['note']}", self.summary.read_text())
        self.assertIn("due=false", log)
        self.assertNotIn("::warning", log)

    def test_due(self):
        code, log = self.run_main(FakeApi([nightly(1, 1)], {1: [job()]}), "--github-output",
                                  triggers=["the hip-ep and OGA runtime changed since\n(2 files)"])
        out = self.outputs()
        self.assertEqual((code, out["due"], out["next"]), (0, "true", "2026-12-28"))
        self.assertTrue(out["note"].endswith("due: the hip-ep and OGA runtime changed since (2 files)"))
        self.assertIn("Due: the full tier runs tonight. stx-halo: last full run", self.summary.read_text())
        # Due by a trigger is no error: no warning.
        self.assertNotIn("::warning", log)

    def test_without_a_cadence_every_kind_runs(self):
        plain = json.dumps({"machines": [{k: v for k, v in HALO_ENTRY.items() if k != "full-every-days"},
                                         SHARED_ENTRY]})
        api = FakeApi([nightly(1, 1)], {1: [job()]})
        self.run_main(api, "--github-output", config=plain)
        self.assertEqual(self.outputs()["due"], "true")
        self.assertEqual(api.calls, [])
        for config in ("{", json.dumps({"machines": [{**HALO_ENTRY, "full-every-days": 7.0}]})):
            with self.subTest(config=config):
                self.output.write_text("")
                _, log = self.run_main(FakeApi([]), "--github-output", config=config)
                self.assertEqual(self.outputs()["due"], "true")
                self.assertIn("unreadable", self.outputs()["note"])
                self.assertIn("::warning title=HIPEP full-tier cadence::", log)

    def test_an_api_error_is_due(self):
        """Fails open, and says so in a warning: a step that fails open
        every night shows on the runs, not only in their summaries."""
        for fail in ("run", "runs", "jobs"):
            with self.subTest(fail=fail):
                self.output.write_text("")
                _, log = self.run_main(FakeApi([nightly(1, 1)], {1: [job()]}, fail={fail}), "--github-output")
                self.assertEqual(self.outputs()["due"], "true")
                self.assertIn(f"could not be decided (GitHub API {fail}: HTTP 502)", self.outputs()["note"])
                self.assertIn(f"::warning title=HIPEP full-tier cadence::stx-halo: the cadence could not be decided "
                              f"(GitHub API {fail}: HTTP 502): its full tier runs tonight\n", log)

    def test_a_rerun_decides_from_its_own_night(self):
        """Re-run all jobs on the nightly of 8 days ago, whose commit lacks
        a newer nightly's: not that one but the nightly before it is the
        last full run, a day older than this run, and today is no date."""
        api = FakeApi([nightly(950, 1, sha="e" * 40), nightly(800, 9, sha="b" * 40)],
                      {950: [job()], 800: [job()]}, this_days=8)
        code, _ = self.run_main(api, "--github-output")
        out = self.outputs()
        self.assertEqual((code, out["due"], out["next"]), (0, "false", "2026-12-26"))
        self.assertIn("https://x/runs/800 (bbbbbbbbbb, 1.0 days ago, success)", out["note"])
        self.assertEqual(api.read("run"), [str(THIS)])
        api = FakeApi([nightly(800, 9)], {800: [job()]}, this_days=8)
        self.output.write_text("")
        self.run_main(api, "--github-output", triggers=["the hip-ep and OGA runtime changed since"])
        self.assertEqual((self.outputs()["due"], self.outputs()["next"]), ("true", "2026-12-20"))

    def test_outputs_unwritable_still_succeeds(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GITHUB_OUTPUT", None)
            out = io.StringIO()
            with mock.patch.object(hc, "triggers", return_value=[]), contextlib.redirect_stdout(out):
                code = hc.main(["--run-id", str(THIS), "--config", str(self.config), "--github-output"],
                               api=FakeApi([nightly(1, 1)], {1: [job()]}), now=NOW)
        self.assertEqual(code, 0)
        self.assertIn("::warning::", out.getvalue())

    def test_the_real_api_asks(self):
        api = hc.Api("o/r", "t")
        with mock.patch.object(ds.Api, "_get", return_value={"workflow_runs": [], "jobs": []}) as get:
            api.schedule_runs(1)
            api.jobs_page(5, 2)
        self.assertEqual(get.call_args_list[0].args, (f"actions/workflows/{hc.WORKFLOW}/runs", {
            "event": "schedule", "branch": "main", "per_page": hc.RUNS_PER_PAGE, "page": 1}))
        self.assertEqual(get.call_args_list[1].args, ("actions/runs/5/jobs", {
            "filter": "latest", "per_page": ds.JOBS_PER_PAGE, "page": 2}))
        self.assertLessEqual(ds.JOBS_PER_PAGE, 50)
        with mock.patch.object(ds.Api, "_get", return_value=[]) as get:
            self.assertEqual(api.annotations(9), [])
        self.assertEqual(get.call_args.args[0], "check-runs/9/annotations")
        # This run's creation time: devkit_swap.Api.run, through the deadline too.
        with mock.patch.object(ds.Api, "_get", return_value={"created_at": "2026-12-28T06:31:00Z"}) as get:
            self.assertEqual(hc.run_created(api, "52241441029", NOW),
                             datetime(2026, 12, 28, 6, 31, tzinfo=timezone.utc))
        self.assertEqual(get.call_args.args[0], "actions/runs/52241441029")
        late = hc.Api("o/r", "t", deadline=0)
        for call in (lambda: late.schedule_runs(1), lambda: late.run("5")):
            with self.assertRaises(ds.SwapError):
                call()


class Release(unittest.TestCase):
    def run_release(self, api, config=CONFIG) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            path, output, summary = Path(tmp) / "m.json", Path(tmp) / "out", Path(tmp) / "summary.md"
            path.write_text(config, encoding="utf-8")
            output.write_text("")
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(output)}), contextlib.redirect_stdout(out):
                code = hc.main(["--mode", "release", "--run-id", "123", "--config", str(path), "--github-output",
                                "--summary", str(summary)], api=api, now=NOW)
            self.assertEqual(output.read_text(), "", "release mode writes no output")
            return code, out.getvalue(), summary.read_text() if summary.exists() else ""

    def test_fresh_enough_warns_of_nothing(self):
        code, log, summary = self.run_release(FakeApi([nightly(1, 1.9)], {1: [job()]}))
        self.assertEqual(code, 0)
        self.assertNotIn("::warning", log)
        self.assertIn("fresh enough", log)
        self.assertEqual(summary, "")

    def test_stale_warns(self):
        code, log, summary = self.run_release(FakeApi([nightly(1, 2.5, sha="d" * 40)], {1: [job(conclusion="failure")]}))
        self.assertEqual(code, 0)
        warning = next(line for line in log.splitlines() if line.startswith("::warning"))
        self.assertTrue(warning.startswith("::warning title=STX Halo full tier stale::Test Windows HIPEP (stx-halo) "
                                           "last ran its full tier 2.5 days ago, in nightly https://x/runs/1 "
                                           "(dddddddddd, failure)."))
        self.assertIn("This release's run tests the pr tier's HIPEP panel only (", warning)
        self.assertIn("on npu-runners)", warning)
        # The release publishes once its own tests pass: the warning holds
        # nothing back, and a dispatched run does not clear it.
        self.assertIn("not the other oga-hipep models, and this warning does not hold the release back. To test "
                      "them before the release is announced, dispatch Build and Test on main with tier full "
                      "(gh workflow run build-and-test.yml --ref main -f tier=full) and check its Test Windows HIPEP "
                      "(stx-halo): this warning reads nightlies only, so that run does not clear it.", warning)
        self.assertNotIn("release once it passes", warning)
        self.assertIn("> [!WARNING]", summary)
        # The release's own run is no Build and Test run, so FakeApi's THIS
        # nightly (no Halo job) is one it reads; the weekly run is none.
        _, log, _ = self.run_release(FakeApi([nightly(1, 1, weekly=True)], {1: [job()]}))
        self.assertIn("ran its full tier to an end in none of the last 1 nightlies", log)

    def test_another_kind_and_errors(self):
        other = json.dumps({"machines": [{**HALO_ENTRY, "id": "big-gpu"}, SHARED_ENTRY]})
        _, log, _ = self.run_release(FakeApi([nightly(1, 3)], {1: [job("Test Windows HIPEP (big-gpu)")]}), other)
        self.assertIn("::warning title=HIPEP big-gpu full tier stale::", log)
        code, log, _ = self.run_release(FakeApi([nightly(1, 3)], fail={"runs"}))
        self.assertEqual(code, 0)
        self.assertNotIn("::warning", log)
        self.assertIn("could not be found", log)


class Agreement(unittest.TestCase):
    """What this script repeats of ci_alert.py and build-and-test.yml."""

    def test_ci_alert(self):
        self.assertEqual(hc.WEEKLY_TITLE, ci_alert.WEEKLY_TITLE)
        self.assertEqual((hc.LOST.pattern, hc.LOST.flags), (ci_alert.INFRA_ANNOTATIONS.pattern,
                                                            ci_alert.INFRA_ANNOTATIONS.flags))
        self.assertEqual(hc.JOB.format(""), ci_alert.HIPEP_JOB + ")")

    def test_changes_gpu_backend_code(self):
        """(a)'s BACKEND is the oga-hipep backend's own code as changes.py's
        GPU_BACKEND_CODE has it: the same files of this checkout's tree."""
        files = subprocess.run(["git", "ls-files", "src"], cwd=hc.REPO_ROOT, capture_output=True, text=True,
                               check=True).stdout.split()
        self.assertTrue(any(f.startswith(hc.BACKEND) for f in files))
        paths = files + [p + "new.cpp" for p in hc.BACKEND] + ["src/common/ogax/a.cpp", "src/include/oga.hpp"]
        self.assertEqual([p for p in paths if p.startswith(hc.BACKEND) != bool(changes.GPU_BACKEND_CODE.match(p))],
                         [])

    def test_ci_alert_reads_back_past_a_cadence(self):
        """ci_alert.py looks for the nightly that last ran a failed job, and
        the newest that passed it, in LAST_RAN_NIGHTLIES nightlies: at least
        the longest full-every-days and 3 nights lost (cancelled, a lost
        runner), so a nightly that fails the STX Halo finds where it last
        ran. Raise LAST_RAN_NIGHTLIES with the cadence."""
        machines = hm.load((hc.REPO_ROOT / hm.CONFIG).read_text(encoding="utf-8"))
        every = [m["full-every-days"] for m in machines if m.get("full-every-days")]
        self.assertTrue(every)
        self.assertGreaterEqual(ci_alert.LAST_RAN_NIGHTLIES, max(every) + 3)

    def test_the_workflow(self):
        wf = tmq.read(tmq.WORKFLOW)
        hipep = tmq.job(wf, "test-win-hipep")
        self.assertEqual(tmq.value(hipep, "name", 4), hc.JOB.format("${{ matrix.id }}"))
        # The step that runs the suites, which a job that failed before it skips.
        test = tmq.step(hipep, hc.TEST_STEP)
        self.assertIn("        uses: ./.github/actions/npu-test\n", test)
        self.assertIsNone(tmq.value(test, "if", 8))
        crons = re.findall(r"- cron: '([^']+)'\s+# nightly", wf)
        self.assertEqual(crons, [f"{hc.NIGHTLY_AT.minute} {hc.NIGHTLY_AT.hour} * * *"])
        self.assertIn(f"github.event.schedule == '{crons[0]}'", tmq.step(tmq.job(wf, "changes"),
                                                                          "HIPEP full-tier cadence"))
        self.assertEqual(hc.WORKFLOW, tmq.WORKFLOW.name)

    def test_the_repository_config(self):
        machines = hm.load((hc.REPO_ROOT / hm.CONFIG).read_text(encoding="utf-8"))
        self.assertEqual([(m["id"], m["full-every-days"]) for m in hc.timed_kinds(machines)], [("stx-halo", 7)])
        self.assertLessEqual(max(hm.EVERY_DAYS), hc.MAX_PAGES * hc.RUNS_PER_PAGE * 6 // 7)


class Workflow(unittest.TestCase):
    """build-and-test.yml's wiring of the cadence: the step, the flag only
    on the nightly, and the switch."""

    @classmethod
    def setUpClass(cls):
        cls.wf = tmq.read(tmq.WORKFLOW)
        cls.changes = tmq.job(cls.wf, "changes")
        cls.step = tmq.step(cls.changes, "HIPEP full-tier cadence")
        cls.pick = tmq.step(cls.changes, "Pick HIPEP machines")

    def context(self, event: str, switch=None, due: str = "false") -> dict:
        ctx = tmq.context(event if event not in ("weekly", "release") else "schedule" if event == "weekly"
                          else "push-tag", variables={} if switch is None else {"CI_HALO_FULL": switch})
        if event == "weekly":
            ctx["github"]["event"] = {"schedule": "43 13 * * 0"}
        if event == "release":
            ctx["inputs"] = {"release": True}
        ctx["steps"] = {"halo-cadence": {"outputs": {"due": due, "note": "n"}}}
        return ctx

    EVENTS = ("schedule", "weekly", "release", "workflow_dispatch", "pull_request", "merge_group", "push")

    def test_when_the_step_runs(self):
        cond = tmq.value(self.step, "if", 8)
        for event in self.EVENTS:
            for switch in (None, "", "cadence", "nightly", "NIGHTLY"):
                with self.subTest(event=event, switch=switch):
                    want = event in ("schedule", "release") and switch not in ("nightly", "NIGHTLY")
                    self.assertEqual(tmq.truthy(tmq.evaluate(cond, self.context(event, switch))), want)
        mode = tmq.value(self.step, "MODE", 10)
        self.assertEqual(tmq.evaluate(mode, self.context("release")), "release")
        self.assertEqual(tmq.evaluate(mode, self.context("schedule")), "nightly")

    def test_the_step(self):
        self.assertIn("        id: halo-cadence\n", self.step)
        self.assertEqual(tmq.value(self.step, "continue-on-error", 8), "true")
        self.assertEqual(tmq.value(self.step, "timeout-minutes", 8), "3")
        self.assertLess(hc.SECONDS, 3 * 60)
        self.assertIn("          GH_TOKEN: ${{ github.token }}\n", self.step)
        run = tmq.value(self.step, "run", 8)
        self.assertNotIn("${{", run)
        self.assertTrue(run.startswith("python3 -I .github/script/ci/hipep_cadence.py "))
        flags = re.findall(r"(--[a-z-]+)", run)
        self.assertEqual(flags, ["--repository", "--run-id", "--mode", "--github-output", "--summary"])
        # Right before the HIPEP machines it steers.
        order = re.findall(r"^      - name: (.*)$", self.changes, re.M)
        self.assertEqual(order.index("Pick HIPEP machines") - order.index("HIPEP full-tier cadence"), 1)
        # Its token reads runs and jobs: the changes job, and release.yml's grant, have actions: read.
        self.assertEqual(tmq.permissions(self.changes, 4)["actions"], "read")
        release = tmq.jobs(tmq.read(tmq.REPO / ".github/workflows/release.yml"))["build-and-test"]
        self.assertEqual(tmq.permissions(release, 4)["actions"], "read")

    def test_the_flag_is_the_nightlys_alone(self):
        due = tmq.value(self.pick, "CADENCE_DUE", 10)
        for event in self.EVENTS:
            for value in ("false", "true", ""):
                with self.subTest(event=event, due=value):
                    got = tmq.text(tmq.evaluate(due, self.context(event, due=value)))
                    self.assertEqual(got, value if event == "schedule" else "")
        self.assertIn("          CADENCE_NOTE: ${{ steps.halo-cadence.outputs.note }}\n", self.pick)
        run = self.pick.split("        run: |\n", 1)[1]
        self.assertNotIn("${{", run)
        self.assertIn('if [ "${CADENCE_DUE}" = "false" ]; then cadence=(--cadence-due false --cadence-note '
                      '"${CADENCE_NOTE}"); fi', run)
        self.assertIn('"${mq[@]}" "${cadence[@]}" --github-output', run)

    def test_the_switch_is_registered(self):
        import ci_select
        switches = ci_select.Manifest.load(tmq.REPO / ci_select.MANIFEST).data["switches"]
        self.assertEqual(switches["CI_HALO_FULL"]["values"], ["cadence", "nightly"])
        self.assertEqual(switches["CI_HALO_FULL"]["legacy"], "nightly")


if __name__ == "__main__":
    unittest.main()
