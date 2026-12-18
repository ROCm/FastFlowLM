# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for package_plan.py: python3 -m unittest test_package_plan (from .github/script/ci)."""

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
import package_plan  # noqa: E402

SCRIPT = HERE / "package_plan.py"
WORKFLOW = HERE.parents[1] / "workflows" / "build-and-test.yml"
WEEKLY = package_plan.WEEKLY_CRON
NIGHTLY = "17 6 * * *"


def decide(event, **kw):
    return package_plan.decide(event, **kw)


class Decide(unittest.TestCase):
    def test_weekly_builds_every_deb(self):
        self.assertEqual(decide("schedule", schedule=WEEKLY),
                         {"weekly": "true", "deb": "all", "install-tests": "false"})
        self.assertEqual(decide("schedule", schedule=WEEKLY, install_tests_var="true"),
                         {"weekly": "true", "deb": "all", "install-tests": "true"})

    def test_nightly_builds_ubuntu_24_04_only(self):
        for var in ("", "true"):
            self.assertEqual(decide("schedule", schedule=NIGHTLY, install_tests_var=var),
                             {"weekly": "false", "deb": "first", "install-tests": "false"})

    def test_release_builds_every_deb(self):
        # release.yml calls Build and Test from a tag push or a dispatch.
        for event in ("push", "workflow_dispatch"):
            with self.subTest(event=event):
                self.assertEqual(decide(event, release=True, tier="pr", install_tests_var="true"),
                                 {"weekly": "false", "deb": "all", "install-tests": "true"})
                self.assertEqual(decide(event, release=True, tier="pr")["install-tests"], "false")

    def test_install_dispatch_is_the_weekly_run_by_hand(self):
        self.assertEqual(decide("workflow_dispatch", tier="install", install_tests_var="true"),
                         {"weekly": "false", "deb": "all", "install-tests": "true"})
        for tier in ("", "pr", "full"):
            with self.subTest(tier=tier):
                self.assertEqual(decide("workflow_dispatch", tier=tier, install_tests_var="true"),
                                 {"weekly": "false", "deb": "first", "install-tests": "false"})

    def test_push_builds_ubuntu_24_04_whatever_changed(self):
        for changed in (True, False):
            self.assertEqual(decide("push", deb_changed=changed, install_tests_var="true"),
                             {"weekly": "false", "deb": "first", "install-tests": "false"})

    def test_pull_request_builds_the_deb_only_for_deb_inputs(self):
        self.assertEqual(decide("pull_request", deb_changed=True, install_tests_var="true"),
                         {"weekly": "false", "deb": "first", "install-tests": "false"})
        self.assertEqual(decide("pull_request", deb_changed=False),
                         {"weekly": "false", "deb": "none", "install-tests": "false"})
        # A pull request asking for the install tier does not get them.
        self.assertEqual(decide("pull_request", tier="install", deb_changed=False)["deb"], "none")

    def test_merge_queue_entry_builds_the_deb_only_for_deb_inputs(self):
        # An entry diffs merge_group.base_sha to its head, the pull
        # request's own change, so it builds the .deb as the pull request did.
        self.assertEqual(decide("merge_group", deb_changed=True, install_tests_var="true"),
                         {"weekly": "false", "deb": "first", "install-tests": "false"})
        self.assertEqual(decide("merge_group", deb_changed=False),
                         {"weekly": "false", "deb": "none", "install-tests": "false"})

    def test_weekly_cron_needs_the_schedule_event(self):
        self.assertEqual(decide("push", schedule=WEEKLY)["weekly"], "false")


class Cli(unittest.TestCase):
    def run_cli(self, *args, env=None):
        res = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                             env=env, check=True)
        return dict(l.split("=", 1) for l in res.stdout.splitlines())

    def test_flags(self):
        self.assertEqual(self.run_cli("--event", "schedule", "--schedule", WEEKLY, "--install-tests-var", "TRUE"),
                         {"weekly": "true", "deb": "all", "install-tests": "true"})
        self.assertEqual(self.run_cli("--event", "pull_request", "--deb-changed", "false"),
                         {"weekly": "false", "deb": "none", "install-tests": "false"})
        # No changes.py answer: build it, as changes.py does when in doubt.
        self.assertEqual(self.run_cli("--event", "pull_request", "--deb-changed", "")["deb"], "first")
        self.assertEqual(self.run_cli("--event", "merge_group", "--deb-changed", "false")["deb"], "none")
        self.assertEqual(self.run_cli("--event", "merge_group", "--deb-changed", "")["deb"], "first")
        # Unset inputs (a push has no release or tier input) read as false.
        self.assertEqual(self.run_cli("--event", "push", "--release", "", "--tier", ""),
                         {"weekly": "false", "deb": "first", "install-tests": "false"})

    def test_github_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "out"
            self.run_cli("--event", "workflow_dispatch", "--tier", "install", "--github-output",
                         env={**os.environ, "GITHUB_OUTPUT": str(target)})
            self.assertEqual(target.read_text(encoding="utf-8").splitlines(),
                             ["weekly=false", "deb=all", "install-tests=false"])


class Workflow(unittest.TestCase):
    """build-and-test.yml schedules the weekly run with WEEKLY_CRON, beside
    the nightly, and hands the event to package_plan.py."""

    def setUp(self):
        self.text = WORKFLOW.read_text(encoding="utf-8")

    def test_crons(self):
        on = self.text.split("\njobs:", 1)[0]
        crons = re.findall(r"^\s*-\s*cron:\s*'([^']+)'", on, re.MULTILINE)
        self.assertEqual(sorted(crons), sorted([NIGHTLY, WEEKLY]))

    def test_weekly_run_name(self):
        # ci_alert.py tells the weekly run from the nightly by this title.
        import ci_alert
        self.assertIn(f"\nrun-name: ${{{{ github.event.schedule == '{WEEKLY}' && "
                      f"'{ci_alert.WEEKLY_TITLE}' || '' }}}}\n", self.text)

    def test_changes_job_runs_it(self):
        self.assertIn("python3 .github/script/ci/package_plan.py", self.text)
        self.assertIn("SCHEDULE: ${{ github.event.schedule }}", self.text)
        # The variable is read once, there: the jobs follow install-tests.
        self.assertEqual(self.text.count("vars.FLM_INSTALL_TESTS"), 1)

    def job(self, name: str) -> str:
        m = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", self.text, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(m, name)
        return m.group(1)

    def test_deb_builds_follow_deb(self):
        for name in ("build-lin-xrt-deb", "build-lin-hrx-deb"):
            body = self.job(name)
            self.assertIn("needs.changes.outputs.deb != 'none'", body)
            self.assertIn("deb-distros: ${{ needs.changes.outputs.deb }}", body)

    def test_install_tests_follow_install_tests_and_count(self):
        verdict = self.job("summary")
        for name in ("install-lin-xrt-deb", "install-lin-hrx-deb", "install-win-msi"):
            self.assertIn("needs.changes.outputs.install-tests == 'true'", self.job(name))
            self.assertIn(f"${{{{ needs.{name}.result }}}}", verdict)
        self.assertIn("needs.changes.outputs.install-tests == 'true'", self.job("npu-approve"))

    def test_msi_smoke_on_a_pull_request_and_its_merge_queue_entry_follows_msi(self):
        # test_merge_queue.py evaluates the condition for every event.
        self.assertIn("msi: ${{ steps.detect.outputs.msi }}", self.job("changes"))
        body = self.job("msi-smoke")
        self.assertIn("((github.event_name != 'pull_request' && github.event_name != 'merge_group')\n"
                      "          || needs.changes.outputs.msi != 'false')", body)
        self.assertIn("${{ needs.msi-smoke.result }}", self.job("summary"))

    def test_weekly_runs_no_dev_kit_job(self):
        for name in ("devkit-engines-main", "devkit-xclbins-main", "devkit-bench-nightly"):
            self.assertIn("needs.changes.outputs.weekly != 'true'", self.job(name))


if __name__ == "__main__":
    unittest.main()
