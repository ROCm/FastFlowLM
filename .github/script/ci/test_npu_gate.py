# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for Build and Test's npu-gate (build-and-test.yml): who is trusted to
run on the NPU runners without npu-approve, a merge queue entry included. The
step's own shell script is run with the values GitHub's expressions would give
it."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LIST = ["zaneni6", "michyu-amd", "tawei-amd", "alfxu-amd", "shdu-amd"]
# MEMBER is on the list; COLLEAGUE has write access but is not on it;
# OUTSIDER can only read the repository (anyone, on a public one).
MEMBER, COLLEAGUE, OUTSIDER = "zaneni6", "a-colleague", "someone-else"
PERMISSION = {MEMBER: "admin", COLLEAGUE: "write", "a-maintainer": "write", "a-triager": "read"}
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


# Stands in for gh: answers the collaborator permission API from $PERMS
# ("login=permission" lines; "none" otherwise), or fails when $GH_FAILS is
# set, and logs each login it is asked about to $GH_LOG. A pull request
# (pulls/<n>) answers $PR_HEAD_REPO, the --jq the merge queue path asks for,
# and logs "pr <n>".
FAKE_GH = r"""#!/usr/bin/env bash
[ -n "${GH_FAILS}" ] && exit 1
case "$1 $2" in
  "api repos/${GITHUB_REPOSITORY}/pulls/"*)
    echo "pr ${2##*/}" >> "${GH_LOG}"
    echo "${PR_HEAD_REPO}"
    exit 0 ;;
esac
case "$1 $2" in "api repos/${GITHUB_REPOSITORY}/collaborators/"*/permission) ;; *) exit 2 ;; esac
login=${2#repos/${GITHUB_REPOSITORY}/collaborators/}; login=${login%/permission}
echo "${login}" >> "${GH_LOG}"
p=$(printf '%s\n' "${PERMS}" | sed -n "s/^${login}=//p")
echo "${p:-none}"
"""

# Stands in for git: git diff --name-only <base> <head> -- .github prints
# $DRIFT, or fails when $GIT_FAILS is set; logs its arguments to $GIT_LOG.
FAKE_GIT = r"""#!/usr/bin/env bash
echo "$*" >> "${GIT_LOG}"
[ -n "${GIT_FAILS}" ] && exit 128
[ "$1" = diff ] || exit 2
[ -n "${DRIFT}" ] && printf '%s\n' ${DRIFT}
exit 0
"""
REPOSITORY = "ROCm/FastFlowLM"
QUEUE_REF = "refs/heads/gh-readonly-queue/main/pr-1432-d78341d3d78341d3d78341d3d78341d3d78341d3"
BASE_SHA, HEAD_SHA = "b" * 40, "c" * 40


def gate(event="pull_request", mode="same-repo", author=MEMBER, author_type="User",
         actor=MEMBER, same_repo=True, head_ref="topic", gh_fails=False,
         asked: list | None = None) -> bool:
    """trusted, as npu-gate's script decides it; the env values are what the
    step's expressions give (an unset CI_TRUST_MODE gives same-repo). The
    logins gh was asked about are appended to asked."""
    is_pr = event == "pull_request"
    res = run_gate(MODE=mode, IS_PR=str(is_pr).lower(),
                   AUTHOR=author if is_pr else "", AUTHOR_TYPE=author_type if is_pr else "",
                   HEAD_REF=head_ref if is_pr else "", ACTOR=actor,
                   AUTHOR_TRUSTED=str(is_pr and author in LIST).lower(),
                   ACTOR_TRUSTED=str(actor in LIST).lower(),
                   SAME_REPO=str(is_pr and same_repo).lower(),
                   GITHUB_EVENT_NAME=event, GITHUB_REF="refs/heads/topic",
                   GH_FAILS="1" if gh_fails else "")
    if res.code:
        raise AssertionError(res.stderr)
    if asked is not None:
        asked.extend(res.gh_log)
    return res.values["trusted"] == "true"


@dataclass
class GateRun:
    code: int
    values: dict
    stdout: str
    stderr: str
    gh_log: list
    git_log: list


def run_gate(**env_values) -> GateRun:
    """npu-gate's script, run with these environment values (as the step's
    expressions give them) and the fake gh and git."""
    _, script = step_env_and_script(workflow("build-and-test.yml"), "npu-gate")
    env = dict(os.environ, GITHUB_REPOSITORY=REPOSITORY, GH_TOKEN="token",
               PERMS="\n".join(f"{k}={v}" for k, v in PERMISSION.items()))
    env.update(env_values)
    with tempfile.TemporaryDirectory() as d:
        out, log, git_log = Path(d) / "out", Path(d) / "gh.log", Path(d) / "git.log"
        for path in (out, log, git_log):
            path.write_text("", encoding="utf-8")
        for name, text in (("gh", FAKE_GH), ("git", FAKE_GIT)):
            fake = Path(d) / name
            fake.write_bytes(text.encode())
            fake.chmod(0o755)
        env["GITHUB_OUTPUT"], env["GH_LOG"], env["GIT_LOG"] = str(out), str(log), str(git_log)
        env["PATH"] = d + os.pathsep + env["PATH"]
        res = subprocess.run([BASH, "-e", "-c", script], env=env, capture_output=True, text=True,
                             check=False)
        values = dict(line.split("=", 1) for line in out.read_text(encoding="utf-8").splitlines())
        return GateRun(res.returncode, values, res.stdout, res.stderr,
                       log.read_text(encoding="utf-8").split(),
                       git_log.read_text(encoding="utf-8").splitlines())


def queue_gate(head_repo=REPOSITORY, drift="", ref=QUEUE_REF, gh_fails=False, git_fails=False,
               actor="github-merge-queue[bot]", mode="same-repo") -> GateRun:
    """npu-gate on a merge queue entry whose pull request's head is in
    head_repo ("" for a deleted fork) and whose diff changes drift (the
    .github/ paths, space-separated)."""
    return run_gate(MODE=mode, IS_PR="false", IS_MQ="true", MQ_REF=ref, MQ_BASE=BASE_SHA,
                    MQ_HEAD=HEAD_SHA, ACTOR=actor, AUTHOR="", AUTHOR_TYPE="", HEAD_REF="",
                    AUTHOR_TRUSTED="false", ACTOR_TRUSTED="false", SAME_REPO="false",
                    GITHUB_EVENT_NAME="merge_group", GITHUB_REF=ref, PR_HEAD_REPO=head_repo,
                    DRIFT=drift, GH_FAILS="1" if gh_fails else "", GIT_FAILS="1" if git_fails else "")


@unittest.skipUnless(BASH, "needs bash")
class TrustTable(unittest.TestCase):
    """The truth table: same-repo (the default) adds branches in this
    repository whose author and triggering actor both have write access and
    that no bot opened, triggered or pushed (dependabot/*); list mode is the
    list alone; a fork is never trusted."""

    def test_same_repo_pull_request(self):
        for mode, colleague in (("same-repo", True), ("list", False)):
            with self.subTest(mode=mode):
                self.assertTrue(gate(mode=mode))
                # A colleague with write access, not on the list: their own
                # pull request, a member's re-run of it, their push to a
                # member's pull request.
                self.assertEqual(gate(mode=mode, author=COLLEAGUE, actor=COLLEAGUE), colleague)
                self.assertEqual(gate(mode=mode, author=COLLEAGUE, actor=MEMBER), colleague)
                self.assertEqual(gate(mode=mode, author=MEMBER, actor=COLLEAGUE), colleague)

    def test_author_or_actor_without_write_is_not_trusted(self):
        for mode in ("same-repo", "list"):
            with self.subTest(mode=mode):
                # Anyone who can read the repository can open a pull request
                # from any of its branches, a member's or a bot's.
                self.assertFalse(gate(mode=mode, author=OUTSIDER, actor=OUTSIDER))
                self.assertFalse(gate(mode=mode, author=OUTSIDER, actor=OUTSIDER,
                                      head_ref="dependabot/github_actions/github-actions-489c9724ac"))
                # A member re-running it, as in list mode, still asks.
                self.assertFalse(gate(mode=mode, author=OUTSIDER, actor=MEMBER))
                # Triage can reopen a pull request, but is not write.
                self.assertFalse(gate(mode=mode, author=COLLEAGUE, actor="a-triager"))
                self.assertFalse(gate(mode=mode, author="a-triager", actor="a-triager"))

    def test_failed_permission_call_is_not_trusted(self):
        self.assertFalse(gate(author=COLLEAGUE, actor=COLLEAGUE, gh_fails=True))
        # The list alone needs no call.
        self.assertTrue(gate(author=MEMBER, actor=MEMBER, gh_fails=True))

    def test_permission_asked_only_when_needed(self):
        asked: list = []
        gate(author=MEMBER, actor=MEMBER, asked=asked)
        gate(author=COLLEAGUE, actor=COLLEAGUE, same_repo=False, asked=asked)
        gate(author=DEPENDABOT, author_type="Bot", actor=DEPENDABOT, asked=asked)
        gate(mode="list", author=COLLEAGUE, actor=COLLEAGUE, asked=asked)
        gate(event="workflow_dispatch", actor=COLLEAGUE, asked=asked)
        self.assertEqual(asked, [])
        gate(author=COLLEAGUE, actor=COLLEAGUE, asked=asked)
        self.assertEqual(asked, [COLLEAGUE])
        asked.clear()
        gate(author=COLLEAGUE, actor="a-maintainer", asked=asked)
        self.assertEqual(asked, [COLLEAGUE, "a-maintainer"])

    def test_bots_go_by_the_list(self):
        for mode in ("same-repo", "list"):
            with self.subTest(mode=mode):
                # Dependabot's own pull request, also when a member re-runs it.
                self.assertFalse(gate(mode=mode, author=DEPENDABOT, author_type="Bot", actor=DEPENDABOT))
                self.assertFalse(gate(mode=mode, author=DEPENDABOT, author_type="Bot", actor=MEMBER))
                # The dev-kit swap App's push to a pull request's branch.
                self.assertFalse(gate(mode=mode, author=COLLEAGUE, actor=SWAP_APP))
                # A colleague's pull request from a branch Dependabot pushed.
                self.assertFalse(gate(mode=mode, author=COLLEAGUE, actor=COLLEAGUE,
                                      head_ref="dependabot/github_actions/rocm-security-gh-0ebe989308"))
                # A bot account GitHub types as Bot whatever its login.
                self.assertFalse(gate(mode=mode, author="helper", author_type="Bot", actor="helper"))
        # A list member's run is not touched by a bot's earlier push.
        self.assertTrue(gate(author=MEMBER, actor=MEMBER))

    def test_fork_is_never_trusted(self):
        for mode in ("same-repo", "list"):
            for author, actor in ((MEMBER, MEMBER), (COLLEAGUE, COLLEAGUE), (OUTSIDER, OUTSIDER),
                                  (OUTSIDER, MEMBER)):
                with self.subTest(mode=mode, author=author, actor=actor):
                    self.assertFalse(gate(mode=mode, author=author, actor=actor, same_repo=False))

    def test_gated_dispatch_goes_by_the_list(self):
        # A dispatch on a branch, and release.yml's call from one (the called
        # workflow sees the caller's workflow_dispatch).
        for mode in ("same-repo", "list"):
            with self.subTest(mode=mode):
                self.assertTrue(gate(event="workflow_dispatch", mode=mode, actor=MEMBER))
                self.assertFalse(gate(event="workflow_dispatch", mode=mode, actor=COLLEAGUE))
                self.assertFalse(gate(event="workflow_dispatch", mode=mode, actor=OUTSIDER))
                self.assertFalse(gate(event="workflow_dispatch", mode=mode, actor=DEPENDABOT))

    def test_unknown_mode_is_list(self):
        for mode in ("", "LIST", "same_repo", "on"):
            with self.subTest(mode=mode):
                self.assertFalse(gate(mode=mode, author=COLLEAGUE, actor=COLLEAGUE))
                self.assertTrue(gate(mode=mode))


@unittest.skipUnless(BASH, "needs bash")
class QueueTrust(unittest.TestCase):
    """A merge queue entry: trusted from a branch of this repository; from a
    fork only when its diff changes nothing under .github/; anything the
    script cannot read fails the job (closed)."""

    def test_same_repo_entry_is_trusted_without_a_diff(self):
        for mode in ("same-repo", "list"):
            with self.subTest(mode=mode):
                res = queue_gate(mode=mode, drift=".github/workflows/build-and-test.yml")
                self.assertEqual((res.code, res.values), (0, {"trusted": "true"}), res.stderr)
                self.assertEqual(res.gh_log, ["pr", "1432"])
                self.assertEqual(res.git_log, [])

    def test_fork_entry_outside_github_is_trusted(self):
        res = queue_gate(head_repo="someone/FastFlowLM")
        self.assertEqual((res.code, res.values), (0, {"trusted": "true"}), res.stderr)
        self.assertEqual(res.git_log, [f"diff --name-only --no-renames {BASE_SHA} {HEAD_SHA} -- .github"])

    def test_fork_entry_touching_github_fails_closed(self):
        for head_repo in ("someone/FastFlowLM", ""):
            with self.subTest(head_repo=head_repo):
                res = queue_gate(head_repo=head_repo,
                                 drift=".github/script/npu_test/harness.py .github/workflows/x.yml")
                self.assertNotEqual(res.code, 0)
                self.assertEqual(res.values, {})
                self.assertIn("::error::pull request #1432 is from a fork", res.stdout)
                self.assertIn("branch of this repository", res.stdout)
                self.assertIn(".github/script/npu_test/harness.py", res.stdout)

    def test_what_cannot_be_read_fails_closed(self):
        for name, kwargs in (("gh fails", {"gh_fails": True}),
                             ("git fails", {"head_repo": "someone/FastFlowLM", "git_fails": True}),
                             ("no pull request in the ref", {"ref": "refs/heads/gh-readonly-queue/main/x"}),
                             ("not a queue ref", {"ref": "refs/heads/main"})):
            with self.subTest(name):
                res = queue_gate(**kwargs)
                self.assertNotEqual(res.code, 0)
                self.assertEqual(res.values, {})
                self.assertIn("::error::", res.stdout)

    def test_other_events_never_take_the_queue_path(self):
        # An unset IS_MQ (any other event) asks for no pull request.
        asked: list = []
        self.assertTrue(gate(asked=asked))
        self.assertTrue(gate(event="workflow_dispatch", asked=asked))
        self.assertNotIn("pr", asked)


class Wiring(unittest.TestCase):
    """What the script's inputs come from: the switch, GitHub's event and the
    one list."""

    def test_queue_env_and_checkout(self):
        build = workflow("build-and-test.yml")
        env, _ = step_env_and_script(build, "npu-gate")
        for line in ("IS_MQ: ${{ github.event_name == 'merge_group' }}",
                     "MQ_REF: ${{ github.event.merge_group.head_ref }}",
                     "MQ_BASE: ${{ github.event.merge_group.base_sha }}",
                     "MQ_HEAD: ${{ github.event.merge_group.head_sha }}"):
            self.assertIn(line, env)
        gate_job = job(build, "npu-gate")
        checkout = gate_job[gate_job.index("- name: Checkout code"):gate_job.index("- name: Check whether")]
        self.assertIn("if: github.event_name == 'merge_group'", checkout)
        self.assertIn("fetch-depth: 0", checkout)
        self.assertIn("persist-credentials: false", checkout)
        self.assertIn("pull-requests: read", gate_job)
        self.assertRegex(build.split("\non:\n", 1)[1].split("\n\n", 1)[0],
                         r"(?m)^  merge_group:\n    types: \[checks_requested\]$")

    def test_step_env(self):
        env, _ = step_env_and_script(workflow("build-and-test.yml"), "npu-gate")
        self.assertIn("MODE: ${{ vars.CI_TRUST_MODE || 'same-repo' }}", env)
        self.assertIn("SAME_REPO: ${{ github.event.pull_request.head.repo.full_name == github.repository }}", env)
        self.assertIn("AUTHOR_TYPE: ${{ github.event.pull_request.user.type }}", env)
        self.assertIn("ACTOR: ${{ github.triggering_actor }}", env)
        self.assertIn("IS_PR: ${{ github.event_name == 'pull_request' }}", env)
        self.assertIn("HEAD_REF: ${{ github.event.pull_request.head.ref }}", env)
        self.assertIn("GH_TOKEN: ${{ github.token }}", env)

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
