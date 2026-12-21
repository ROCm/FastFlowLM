# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""CPU Tests (cpu-tests.yml): which changes start it and which push its jobs
skip, read from the file. Its paths filter, matched as GitHub matches one,
leaves out a change of documentation or of CI files alone and keeps every
file its jobs read; every job's condition (not-swap-push), evaluated with
test_merge_queue's evaluator of GitHub's expressions, skips the dev-kit
auto-swap's push to a pull request and nothing else; a newer push to a pull
request cancels the older run, and no other run cancels one."""

from __future__ import annotations

import re
import sys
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
                      [".github/script/ci/test_cpu_tests.py", "docs/news.md"]):
            with self.subTest(files=files):
                self.assertFalse(starts(self.patterns, files))

    def test_code_or_a_file_the_jobs_read_starts_it(self):
        for files in (["src/server/server.cpp"], ["src/model_list.json"], ["src/test/sampler/test_sampler.cpp"],
                      ["src/lib/xrt/flm_qwen3.lib"], ["src/xclbins/qwen3/attn.xclbin"], ["third_party/xgrammar"],
                      [".gitmodules"], ["hrx-integration/hrx-release.env"], ["flm-dev-kit/FLM_DLL/engines.json"],
                      ["src/test/openai_api_test/check_exact_retry_families.py"],
                      ["README.md", ".github/script/ci/changes.py", "src/include/modules/top_k.hpp"],
                      [".github/workflows/cpu-tests.yml"], [".github/script/ci/setup_windows_deps.ps1"],
                      [".github/windows-deps/manifest.json"], [".github/script/ci/oga_hipep_tests.ps1"]):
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


class SwapPush(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read()
        cls.jobs = jobs(cls.text)

    def condition(self) -> str:
        name, body = self.jobs[0]
        first = mq.value(body, "if", 4) or ""
        self.assertTrue(first.startswith("&not-swap-push "),
                        f"the first job ({name}) must write the condition out (if: &not-swap-push ...): "
                        "YAML reads no alias before its anchor")
        return first.split(" ", 1)[1]

    def test_every_job_has_the_condition(self):
        self.assertGreaterEqual(len(self.jobs), 30)
        self.condition()
        for name, body in self.jobs[1:]:
            with self.subTest(job=name):
                self.assertEqual(mq.value(body, "if", 4), "*not-swap-push",
                                 f"{name}: add if: *not-swap-push, so the dev-kit auto-swap's push skips it")

    def test_only_the_swap_push_to_a_pull_request_is_skipped(self):
        condition = self.condition()
        for event, actor, runs in (("pull_request", SWAP_APP, False),
                                   ("pull_request", "a-contributor", True),
                                   ("pull_request", "dependabot[bot]", True),
                                   # a direct merge by the App, were the queue off
                                   ("push", SWAP_APP, True),
                                   ("push", "github-merge-queue[bot]", True),
                                   ("workflow_dispatch", SWAP_APP, True)):
            ctx = {"github": {"event_name": event, "actor": actor}}
            with self.subTest(event=event, actor=actor):
                self.assertEqual(mq.truthy(mq.evaluate(condition, ctx)), runs)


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
