# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for Build and Test's npu-gate (build-and-test.yml): who is trusted to
run on the NPU runners without npu-approve. The step's own shell script is run
with the values GitHub's expressions would give it."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LIST = ["zaneni6", "michyu-amd", "tawei-amd", "alfxu-amd", "shdu-amd"]
MEMBER, OUTSIDER = "zaneni6", "someone-else"
DEPENDABOT, SWAP_APP = "dependabot[bot]", "fastflowlm-devkit-swap-github-app[bot]"
BASH = shutil.which("bash")


def workflow(name: str) -> str:
    return (REPO / ".github/workflows" / name).read_text(encoding="utf-8")


def job(text: str, name: str) -> str:
    body = text.split(f"\n  {name}:\n", 1)[1]
    end = re.search(r"\n  [\w-]+:\n", body)
    return body[:end.start()] if end else body


def step_env_and_script(text: str, name: str) -> tuple[str, str]:
    """The trust step's env block and its run script, dedented."""
    block = job(text, name).split("      - name: Check whether the run is trusted\n", 1)[1]
    env, script = block.split("        run: |\n", 1)
    lines = []
    for line in script.splitlines():
        if line.strip() and not line.startswith(" " * 10):
            break
        lines.append(line[10:])
    return env, "\n".join(lines) + "\n"


def gate(event="pull_request", mode="same-repo", author=MEMBER, author_type="User",
         actor=MEMBER, same_repo=True) -> bool:
    """trusted, as npu-gate's script decides it; the env values are what the
    step's expressions give (an unset CI_TRUST_MODE gives same-repo)."""
    _, script = step_env_and_script(workflow("build-and-test.yml"), "npu-gate")
    is_pr = event == "pull_request"
    env = dict(os.environ, MODE=mode, IS_PR=str(is_pr).lower(),
               AUTHOR=author if is_pr else "", AUTHOR_TYPE=author_type if is_pr else "",
               ACTOR=actor,
               AUTHOR_TRUSTED=str(is_pr and author in LIST).lower(),
               ACTOR_TRUSTED=str(actor in LIST).lower(),
               SAME_REPO=str(is_pr and same_repo).lower(),
               GITHUB_EVENT_NAME=event, GITHUB_REF="refs/heads/topic")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out"
        out.write_text("", encoding="utf-8")
        env["GITHUB_OUTPUT"] = str(out)
        res = subprocess.run([BASH, "-e", "-c", script], env=env, capture_output=True, text=True,
                             check=False)
        if res.returncode:
            raise AssertionError(res.stderr)
        values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
    return values["trusted"] == "true"


@unittest.skipUnless(BASH, "needs bash")
class TrustTable(unittest.TestCase):
    """The truth table: same-repo (the default) adds branches in this
    repository that no bot opened or triggered; list mode is the list alone;
    a fork is never trusted."""

    def test_same_repo_pull_request(self):
        for mode, member, outsider in (("same-repo", True, True), ("list", True, False)):
            with self.subTest(mode=mode):
                self.assertEqual(gate(mode=mode), member)
                # A colleague not on the list, or a member's branch whose
                # pull request someone else opened or reopened.
                self.assertEqual(gate(mode=mode, author=OUTSIDER, actor=OUTSIDER), outsider)
                self.assertEqual(gate(mode=mode, author=OUTSIDER, actor=MEMBER), outsider)
                # A push to a member's branch by someone not on the list.
                self.assertEqual(gate(mode=mode, author=MEMBER, actor=OUTSIDER), outsider)

    def test_bots_go_by_the_list(self):
        for mode in ("same-repo", "list"):
            with self.subTest(mode=mode):
                # Dependabot's own pull request, also when a member re-runs it.
                self.assertFalse(gate(mode=mode, author=DEPENDABOT, author_type="Bot", actor=DEPENDABOT))
                self.assertFalse(gate(mode=mode, author=DEPENDABOT, author_type="Bot", actor=MEMBER))
                # The dev-kit swap App's push to a pull request's branch.
                self.assertFalse(gate(mode=mode, author=OUTSIDER, actor=SWAP_APP))
                # A bot account GitHub types as Bot whatever its login.
                self.assertFalse(gate(mode=mode, author="helper", author_type="Bot", actor="helper"))
        # A list member's run is not touched by a bot's earlier push.
        self.assertTrue(gate(author=MEMBER, actor=MEMBER))

    def test_fork_is_never_trusted(self):
        for mode in ("same-repo", "list"):
            for author, actor in ((MEMBER, MEMBER), (OUTSIDER, OUTSIDER), (OUTSIDER, MEMBER)):
                with self.subTest(mode=mode, author=author, actor=actor):
                    self.assertFalse(gate(mode=mode, author=author, actor=actor, same_repo=False))

    def test_gated_dispatch_goes_by_the_list(self):
        # A dispatch on a branch, and release.yml's call from one (the called
        # workflow sees the caller's workflow_dispatch).
        for mode in ("same-repo", "list"):
            with self.subTest(mode=mode):
                self.assertTrue(gate(event="workflow_dispatch", mode=mode, actor=MEMBER))
                self.assertFalse(gate(event="workflow_dispatch", mode=mode, actor=OUTSIDER))
                self.assertFalse(gate(event="workflow_dispatch", mode=mode, actor=DEPENDABOT))

    def test_unknown_mode_is_list(self):
        for mode in ("", "LIST", "same_repo", "on"):
            with self.subTest(mode=mode):
                self.assertFalse(gate(mode=mode, author=OUTSIDER, actor=OUTSIDER))
                self.assertTrue(gate(mode=mode))


class Wiring(unittest.TestCase):
    """What the script's inputs come from: the switch, GitHub's event and the
    one list."""

    def test_step_env(self):
        env, _ = step_env_and_script(workflow("build-and-test.yml"), "npu-gate")
        self.assertIn("MODE: ${{ vars.CI_TRUST_MODE || 'same-repo' }}", env)
        self.assertIn("SAME_REPO: ${{ github.event.pull_request.head.repo.full_name == github.repository }}", env)
        self.assertIn("AUTHOR_TYPE: ${{ github.event.pull_request.user.type }}", env)
        self.assertIn("ACTOR: ${{ github.triggering_actor }}", env)
        self.assertIn("IS_PR: ${{ github.event_name == 'pull_request' }}", env)

    def test_one_list(self):
        build, bench = workflow("build-and-test.yml"), workflow("devkit-bench.yml")
        entry = "NPU_TRUSTED: '" + str(LIST).replace("'", '"') + "'"
        self.assertEqual(build.count("NPU_TRUSTED: '"), 1)
        self.assertIn(entry, job(build, "npu-gate"))
        self.assertIn(entry, job(bench, "npu-gate"))

    def test_pull_request_not_pull_request_target(self):
        # head.repo is only a safe test where a fork's run has no secrets and
        # a read-only token.
        on = workflow("build-and-test.yml").split("\non:\n", 1)[1].split("\n\n", 1)[0]
        self.assertRegex(on, r"(?m)^  pull_request:$")
        self.assertNotIn("pull_request_target", on)

    def test_bench_dispatch_gate_goes_by_the_list(self):
        # No pull request reaches devkit-bench.yml's own gate.
        gate_job = job(workflow("devkit-bench.yml"), "npu-gate")
        self.assertIn("if: ${{ !inputs.mode && github.ref != 'refs/heads/main' }}", gate_job)
        self.assertNotIn("SAME_REPO", gate_job)

    def test_self_hosted_jobs_take_trusted_or_approval(self):
        build = workflow("build-and-test.yml")
        either = "needs.npu-gate.outputs.trusted == 'true' || needs.npu-approve.result == 'success'"
        self.assertGreaterEqual(build.count(either), 13)
        self.assertIn("needs.npu-gate.outputs.trusted != 'true'", job(build, "npu-approve"))
        self.assertIn("TRUSTED: ${{ needs.npu-gate.outputs.trusted }}", job(build, "summary"))


if __name__ == "__main__":
    unittest.main()
