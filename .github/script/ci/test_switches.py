# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The dual-path switch registry (.github/ci/manifest.yml switches:), D7 of
the CI refactor plan.

A switch is a repository variable that picks between an old and a new CI
path. Each is registered with its deadline: observed for at most two weeks
from activation (the day it merged), the old path kept at most two weeks
more as the rollback, then deleted. These tests fail:
  - when a workflow or action reads a vars.X that is neither a registered
    switch nor a listed non-switch variable (variables:), so a new switch
    cannot slip in unregistered;
  - when a registered switch lacks a field, has dates out of order or
    beyond the four weeks, or is read by no workflow (stale);
  - once today is past a switch's delete_by: delete the old path and the
    switch, or move the date in a pull request a code owner approves.
CI_MQ_LIVE alone has no dates yet (null, with a note): they follow the merge
queue's P6 exit criteria.
"""

from __future__ import annotations

import datetime
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import ci_select  # noqa: E402

FIELDS = {"values", "default", "legacy", "activated", "observe_until", "delete_by", "owner"}
# The one switch whose dates wait on the merge queue's P6 exit criteria.
DATELESS = {"CI_MQ_LIVE"}
OBSERVE_DAYS = 14
LIFETIME_DAYS = 28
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
                self.assertLessEqual((observe - activated).days, OBSERVE_DAYS)
                self.assertLessEqual((delete - activated).days, LIFETIME_DAYS)

    def test_only_one_switch_is_dateless(self):
        dateless = {n for n, s in self.switches.items() if s.get("delete_by") is None}
        self.assertLessEqual(dateless, DATELESS)

    def test_deadlines(self):
        today = datetime.date.today()
        for name, s in self.switches.items():
            if s.get("delete_by") is None:
                continue
            with self.subTest(switch=name):
                self.assertLessEqual(today, date(s["delete_by"]),
                                     f"{name} was due for deletion on {s['delete_by']}: delete its old path "
                                     f"({s['legacy']}) and the switch, or move delete_by in a reviewed pull request")

    def test_the_scan_finds_a_switch(self):
        self.assertEqual(VARS.findall("a: ${{ vars.FLM_CASE_TIERS == 'off' }} vars.id"), ["FLM_CASE_TIERS"])


if __name__ == "__main__":
    unittest.main()
