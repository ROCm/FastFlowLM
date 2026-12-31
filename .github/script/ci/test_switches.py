# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The dual-path switch registry (.github/ci/manifest.yml switches:), D7 of
the CI refactor plan.

A switch is a repository variable that picks between an old and a new CI
path. Each is registered with its deadline: observed for at most two weeks
from activation (the day it merged), the old path kept at most two weeks
more as the rollback, then deleted. A switch in LONG_OBSERVE is observed for
exactly its days instead, at least four weeks, and keeps its old path the
same two weeks after: its risk shows only in the nightly and the Sunday
soak. These tests fail:
  - when a workflow or action reads a vars.X that is neither a registered
    switch nor a listed non-switch variable (variables:), so a new switch
    cannot slip in unregistered;
  - when a registered switch lacks a field, has dates out of order or
    beyond the four weeks (LONG_OBSERVE's beyond theirs), or is read by no
    workflow (stale);
  - once the commit under test is dated past a switch's delete_by: delete
    the old path and the switch, or move the date in a pull request a code
    owner approves. The commit's date, not today's: an old commit or tag
    (a hotfix release) stays buildable, and every new pull request, push
    and nightly fails, but for one that runs no CI unit test or only a
    verified swap commit's (ci_checks_scope.py: documentation alone, a
    swap's binaries), which the next other run or the nightly then fails
    for it. A week before, the run prints a ::warning::.
CI_MQ_LIVE has no dates yet (null, with a note): they wait for P6d, the
day it is set to "true". The comment above switches: in manifest.yml says
what P6d waits for, where the merge queue's exit criteria are now and when
to roll CI_MQ_LIVE back. CI_MQ_SCOPE and CI_MQ_CARRY have none either:
they change merge queue entries alone, and every merge bypasses the queue
today, so dated they would expire with no entry seen under them; their
dates come with the first merge_group run under them (their notes say
how).
"""

from __future__ import annotations

import datetime
import re
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import ci_select  # noqa: E402

FIELDS = {"values", "default", "legacy", "activated", "observe_until", "delete_by", "owner"}
# The switches whose dates wait: CI_MQ_LIVE's for P6d (the comment above
# switches: in manifest.yml says when that is), and CI_MQ_SCOPE's and
# CI_MQ_CARRY's for the first merge queue entry that runs under them (their
# notes). Adding one needs a code owner's approval of this file.
DATELESS = {"CI_MQ_LIVE", "CI_MQ_SCOPE", "CI_MQ_CARRY"}
OBSERVE_DAYS = 14
LIFETIME_DAYS = 28
# Switches observed longer, and for how many days: CI_PRESSURE_WIN_HAMMER
# leaves a pull request's and a push's Windows pressure hammer to the
# nightly and the Sunday soak, which two weeks would see only twice; the
# NPU scope's CI_WIN_HRX_GATE, CI_WIN_XRT_GATE and CI_HRX_REST leave Windows
# HRX, a pull request's Windows XRT and the non-chat suites of runs they
# cannot reach to the nightly (and the queue), whose few failures a week
# need four weeks to show; and CI_HALO_FULL the STX Halo's full tier to a
# weekly nightly, which two weeks would see twice (manifest.yml says when
# to roll each back). Each keeps LIFETIME_DAYS - OBSERVE_DAYS after its
# observation.
LONG_OBSERVE = {"CI_PRESSURE_WIN_HAMMER": 28, "CI_WIN_HRX_GATE": 28, "CI_WIN_XRT_GATE": 28, "CI_HRX_REST": 28,
                "CI_HALO_FULL": 28}
WARN_DAYS = 7
VARS = re.compile(r"\bvars\.([A-Z][A-Z0-9_]*)\b")


def workflow_files() -> list:
    gh = REPO / ".github"
    return sorted([*gh.glob("workflows/*.yml"), *gh.glob("workflows/*.yaml"),
                   *gh.glob("actions/*/action.yml"), *gh.glob("actions/*/action.yaml")])


def variables_read() -> dict:
    """vars.X -> the workflow and action files that read it."""
    out: dict = {}
    for path in workflow_files():
        for name in VARS.findall(path.read_text(encoding="utf-8")):
            out.setdefault(name, set()).add(path.relative_to(REPO).as_posix())
    return out


def date(text) -> datetime.date:
    return datetime.date.fromisoformat(text)


def commit_date(repo: Path = REPO) -> datetime.date:
    """The committer date of HEAD (a pull request's merge ref is made when
    the run starts); today when git cannot say."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%cs", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        return date(out)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return datetime.date.today()


def overdue(switches: dict, on: datetime.date) -> tuple:
    """(overdue, due within WARN_DAYS) switch names on a date."""
    late, soon = [], []
    for name, s in switches.items():
        if s.get("delete_by") is None:
            continue
        left = (date(s["delete_by"]) - on).days
        if left < 0:
            late.append(name)
        elif left <= WARN_DAYS:
            soon.append(name)
    return late, soon


class Switches(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        data = ci_select.Manifest.load(REPO / ci_select.MANIFEST).data
        cls.switches = data.get("switches") or {}
        cls.variables = data.get("variables") or {}
        cls.read = variables_read()

    def test_every_variable_is_registered(self):
        unknown = sorted(set(self.read) - set(self.switches) - set(self.variables))
        self.assertEqual(unknown, [], "register each in .github/ci/manifest.yml: under switches: with its "
                                      "dates if it picks an old or a new path, else under variables: with why")

    def test_registered_switches_are_read(self):
        stale = sorted(set(self.switches) - set(self.read))
        self.assertEqual(stale, [], "no workflow reads these: delete their entries")
        self.assertEqual(sorted(set(self.variables) - set(self.read)), [])
        self.assertEqual(set(self.switches) & set(self.variables), set())

    def test_fields(self):
        for name, s in self.switches.items():
            with self.subTest(switch=name):
                self.assertEqual(FIELDS - set(s), set(), "missing fields")
                self.assertLessEqual(set(s) - FIELDS, {"note"})
                self.assertGreaterEqual(len(s["values"]), 2)
                self.assertIn(s["default"], s["values"])
                self.assertIn(s["legacy"], s["values"])
                self.assertTrue(s["owner"])
                activated = date(s["activated"])
                if name in DATELESS:
                    self.assertIsNone(s["observe_until"])
                    self.assertIsNone(s["delete_by"])
                    self.assertTrue(s.get("note"), "say what its dates wait on")
                    continue
                observe, delete = date(s["observe_until"]), date(s["delete_by"])
                self.assertLessEqual(activated, observe)
                self.assertLessEqual(observe, delete)
                days = LONG_OBSERVE.get(name, OBSERVE_DAYS)
                if name in LONG_OBSERVE:
                    # Not shortened unnoticed: four Sunday soaks at least.
                    self.assertGreaterEqual(days, 28)
                    self.assertEqual((observe - activated).days, days)
                self.assertLessEqual((observe - activated).days, days)
                self.assertLessEqual((delete - activated).days, days + LIFETIME_DAYS - OBSERVE_DAYS)

    def test_long_observations_are_dated_switches(self):
        self.assertLessEqual(set(LONG_OBSERVE), set(self.switches))
        self.assertFalse(set(LONG_OBSERVE) & DATELESS)

    def test_only_the_listed_switches_are_dateless(self):
        dateless = {n for n, s in self.switches.items() if s.get("delete_by") is None}
        self.assertLessEqual(dateless, DATELESS)

    def test_deadlines(self):
        on = commit_date()
        late, soon = overdue(self.switches, on)
        for name in soon:
            s = self.switches[name]
            print(f"::warning file=.github/ci/manifest.yml::{name} is due for deletion on {s['delete_by']}: "
                  f"delete its old path ({s['legacy']}) and the switch before then, or move delete_by in a "
                  "reviewed pull request")
        for name in late:
            s = self.switches[name]
            with self.subTest(switch=name):
                self.fail(f"{name} was due for deletion on {s['delete_by']} (this commit is dated {on}): delete "
                          f"its old path ({s['legacy']}) and the switch, or move delete_by in a reviewed pull "
                          "request (.github/ci/manifest.yml switches:)")

    def test_overdue_by_commit_date(self):
        switches = {"A": {"delete_by": "2027-01-11"}, "B": {"delete_by": None}}
        self.assertEqual(overdue(switches, date("2027-01-03")), ([], []))
        self.assertEqual(overdue(switches, date("2027-01-04")), ([], ["A"]))
        self.assertEqual(overdue(switches, date("2027-01-11")), ([], ["A"]))
        self.assertEqual(overdue(switches, date("2027-01-12")), (["A"], []))
        self.assertIsInstance(commit_date(), datetime.date)

    def test_the_scan_finds_a_switch(self):
        self.assertEqual(VARS.findall("a: ${{ vars.FLM_CASE_TIERS == 'off' }} vars.id"), ["FLM_CASE_TIERS"])


if __name__ == "__main__":
    unittest.main()
