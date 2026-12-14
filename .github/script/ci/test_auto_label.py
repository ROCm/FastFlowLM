# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for auto_label.py:
python3 -m unittest discover -s ci -p 'test_*.py' -t ci

No network: the GitHub API and Claude are replaced with in-memory fakes."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import auto_label as al  # noqa: E402

NONE_ANSWER = {group: al.NONE for group in al.LABELS} | {"extras": []}


def answer(**picks) -> dict:
    return NONE_ANSWER | picks


class Taxonomy(unittest.TestCase):
    def test_names_unique_across_groups(self):
        names = [n for _, labels in al.LABELS.values() for n in labels] + list(al.EXTRAS)
        self.assertEqual(len(names), len(set(names)))

    def test_schema_offers_exactly_the_labels(self):
        props = al.response_schema()["properties"]
        for group, (_, labels) in al.LABELS.items():
            self.assertEqual(props[group]["enum"], [*labels, al.NONE])
        self.assertEqual(props["extras"]["items"]["enum"], list(al.EXTRAS))
        self.assertEqual(set(al.response_schema()["required"]), set(props))

    def test_prompt_lists_every_label(self):
        prompt = al.system_prompt()
        for name in al.all_labels():
            self.assertIn(f"- {name}:", prompt)

    def test_colours_are_hex(self):
        for name, (color, description, _) in al.all_labels().items():
            self.assertRegex(color, r"^[0-9a-f]{6}$", name)
            self.assertLessEqual(len(description), 100, name)  # GitHub's limit


class Decide(unittest.TestCase):
    def test_one_per_group_and_extras(self):
        got = al.decide(answer(type="bug", area="area/server", model="model/qwen",
                               extras=["memory", "performance"]), [])
        self.assertEqual(got, ["bug", "area/server", "model/qwen", "memory", "performance"])

    def test_none_adds_nothing(self):
        self.assertEqual(al.decide(NONE_ANSWER, []), [])

    def test_group_with_a_label_is_left_alone(self):
        # a person said enhancement: the model's bug must not be added next to it
        got = al.decide(answer(type="bug", area="area/cli"), ["enhancement"])
        self.assertEqual(got, ["area/cli"])

    def test_existing_extra_not_repeated(self):
        self.assertEqual(al.decide(answer(extras=["memory", "memory"]), ["memory"]), [])
        self.assertEqual(al.decide(answer(extras=["memory", "memory"]), []), ["memory"])

    def test_unknown_or_cross_group_answers_dropped(self):
        # the schema prevents these; decide checks again anyway
        got = al.decide(answer(type="wontfix", area="model/qwen", extras=["bug", "x"]), [])
        self.assertEqual(got, [])

    def test_unrelated_labels_do_not_block(self):
        got = al.decide(answer(type="bug"), ["good first issue", "dependencies"])
        self.assertEqual(got, ["bug"])

    def test_managed(self):
        self.assertTrue(al.managed(["area/npu"]))
        self.assertTrue(al.managed(["bug"]))
        self.assertFalse(al.managed(["help wanted", "duplicate"]))


class UserMessage(unittest.TestCase):
    def item(self, **kw):
        base = {"number": 1, "title": "t", "body": "b", "labels": [], "is_pr": False,
                "bot": False, "files": [], "files_total": 0}
        return base | kw

    def test_issue_has_no_paths(self):
        msg = al.user_message(self.item())
        self.assertIn("Kind: issue", msg)
        self.assertNotIn("Changed paths", msg)

    def test_pr_lists_paths_and_the_rest(self):
        msg = al.user_message(self.item(is_pr=True, files=["a.cpp", "b.cpp"], files_total=5))
        self.assertIn("Kind: pull request", msg)
        self.assertIn("a.cpp\nb.cpp\n(and 3 more)", msg)

    def test_body_truncated(self):
        msg = al.user_message(self.item(body="x" * (al.BODY_LIMIT + 10)))
        self.assertIn("[... truncated]", msg)
        self.assertLess(len(msg), al.BODY_LIMIT + 200)

    def test_empty_body(self):
        self.assertIn("(empty)", al.user_message(self.item(body=None)))


class OpenAiBackend(unittest.TestCase):
    def test_request_and_answer(self):
        sent = {}

        def fake_post(url, payload, headers, timeout, retries=4):
            sent.update(url=url, payload=payload, headers=headers)
            return {"choices": [{"finish_reason": "stop",
                                 "message": {"content": '{"type": "bug"}'}}]}
        item = {"number": 1, "title": "t", "body": "b", "is_pr": False, "files": [], "files_total": 0}
        with mock.patch.object(al, "post_json", fake_post), mock.patch.object(al, "BASE_URL", "http://h:1/v1"):
            self.assertEqual(al.call_openai(item, ""), {"type": "bug"})
        self.assertEqual(sent["url"], "http://h:1/v1/chat/completions")
        self.assertEqual(sent["payload"]["response_format"]["json_schema"]["schema"], al.response_schema())
        self.assertIs(sent["payload"]["think"], False)
        self.assertEqual(sent["headers"], {})

    def test_raw_newline_in_a_string_is_accepted(self):
        out = {"choices": [{"finish_reason": "stop",
                            "message": {"content": '{"summary": "two\nlines", "type": "bug"}'}}]}
        item = {"number": 1, "title": "t", "body": "b", "is_pr": False, "files": [], "files_total": 0}
        with mock.patch.object(al, "post_json", lambda *a, **k: out):
            self.assertEqual(al.call_openai(item, "")["type"], "bug")

    def test_truncated_answer_is_an_error(self):
        out = {"choices": [{"finish_reason": "length", "message": {"content": '{"ty'}}]}
        item = {"number": 1, "title": "t", "body": "b", "is_pr": False, "files": [], "files_total": 0}
        with mock.patch.object(al, "post_json", lambda *a, **k: out):
            with self.assertRaises(RuntimeError):
                al.call_openai(item, "")


class Quality(unittest.TestCase):
    def item(self, title="t", body="", files=(), pr=False):
        return {"number": 1, "title": title, "body": body, "is_pr": pr,
                "files": list(files), "files_total": len(files)}

    def test_clean_body(self):
        log = "```\n" + "\n".join(f"line {i}" for i in range(100)) + "\n```"
        out = al.clean_body("<!-- template hint -->\nreal text\n\n\n\n_No response_\n" + log)
        self.assertNotIn("template hint", out)
        self.assertNotIn("_No response_", out)
        self.assertIn("real text", out)
        self.assertIn("lines ...]", out)
        self.assertIn("line 0", out)
        self.assertIn("line 99", out)
        self.assertNotIn("line 50", out)
        self.assertNotIn("\n\n\n", out)

    def test_guard_drops_label_without_its_word(self):
        ans = answer(type="bug", os="os/windows", runtime="runtime/xrt", model="model/qwen")
        out = al.apply_guards(ans, self.item("serve crashes", "on a qwen model"))
        self.assertEqual((out["os"], out["runtime"], out["model"], out["type"]),
                         (al.NONE, al.NONE, "model/qwen", "bug"))

    def test_guard_keeps_label_with_its_word(self):
        ans = answer(os="os/windows", runtime="runtime/hrx")
        out = al.apply_guards(ans, self.item("HRX fails", "flm.exe on Windows 11"))
        self.assertEqual((out["os"], out["runtime"]), ("os/windows", "runtime/hrx"))

    def test_paths_decide_ci_and_docs_prs(self):
        ci = al.apply_guards(answer(area="area/server"), self.item(files=[".github/workflows/a.yml"], pr=True))
        self.assertEqual(ci["area"], "area/ci")
        docs = al.apply_guards(answer(type="enhancement"), self.item(files=["README.md", "docs/x.txt"], pr=True))
        self.assertEqual(docs["type"], "documentation")
        mixed = al.apply_guards(answer(type="bug"), self.item(files=["README.md", "src/a.cpp"], pr=True))
        self.assertEqual(mixed["type"], "bug")

    def test_majority(self):
        votes = [answer(type="bug", area="area/npu", extras=["memory"]),
                 answer(type="bug", area="area/server", extras=["memory"]),
                 answer(type="question", area="area/cli")]
        out = al.majority(votes)
        self.assertEqual((out["type"], out["area"], out["extras"]), ("bug", al.NONE, ["memory"]))

    def test_summary_comes_first_in_schema(self):
        self.assertEqual(next(iter(al.response_schema()["properties"])), "summary")


class FakeGitHub:
    def __init__(self, issues, labels):
        self.issues = issues        # number -> issues API object
        self.labels = labels        # label names in the repository
        self.posted = []            # (number, labels)
        self.created = []
        self.patched = []

    def __call__(self, path, *, method="GET", body=None, paginate=False):
        parts = path.split("?")[0].split("/")
        if parts[3:] == ["labels"]:
            if method == "POST":
                self.created.append(body["name"])
                return body
            return [{"name": n, "color": "ededed", "description": ""} for n in self.labels]
        if parts[3] == "labels" and method == "PATCH":
            self.patched.append(parts[4])
            return {}
        if parts[3] == "issues" and len(parts) == 4:
            return list(self.issues.values())
        if parts[3] == "issues" and len(parts) == 5:
            return self.issues[int(parts[4])]
        if parts[3] == "issues" and parts[5] == "labels" and method == "POST":
            self.posted.append((int(parts[4]), body["labels"]))
            return []
        if parts[3] == "pulls" and parts[5] == "files":
            return [{"filename": f"f{i}.cpp"} for i in range(3)]
        raise AssertionError(f"unexpected gh api {method} {path}")


def issue(number, *, labels=(), pr=False, bot=False):
    obj = {"number": number, "title": f"title {number}", "body": "body",
           "labels": [{"name": n} for n in labels], "user": {"type": "Bot" if bot else "User"}}
    if pr:
        obj["pull_request"] = {}
    return obj


class LabelItems(unittest.TestCase):
    def run_label(self, gh, answers, numbers, dry_run=False):
        calls = []

        def fake_claude(item, key):
            calls.append(item)
            return answers[item["number"]]
        with mock.patch.object(al, "gh_api", gh), mock.patch.object(al, "classify", fake_claude), \
                mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k"}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = al.label_items("o/r", numbers, dry_run)
        return rc, calls

    def test_applies_labels_present_in_repo(self):
        gh = FakeGitHub({1: issue(1)}, ["bug", "area/server"])
        rc, _ = self.run_label(gh, {1: answer(type="bug", area="area/server", model="model/qwen")}, [1])
        self.assertEqual(rc, 0)
        self.assertEqual(gh.posted, [(1, ["bug", "area/server"])])  # model/qwen not created yet

    def test_labels_read_again_before_posting(self):
        # labelled by a person (or another run) while Claude was answering
        gh = FakeGitHub({1: issue(1)}, ["bug", "enhancement", "area/cli"])

        def claude(item, key):
            gh.issues[1] = issue(1, labels=["enhancement"])
            return answer(type="bug", area="area/cli")
        with mock.patch.object(al, "gh_api", gh), mock.patch.object(al, "classify", claude), \
                mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k"}), \
                contextlib.redirect_stdout(io.StringIO()):
            al.label_items("o/r", [1], False)
        self.assertEqual(gh.posted, [(1, ["area/cli"])])

    def test_dry_run_posts_nothing(self):
        gh = FakeGitHub({1: issue(1)}, ["bug"])
        rc, _ = self.run_label(gh, {1: answer(type="bug")}, [1], dry_run=True)
        self.assertEqual((rc, gh.posted), (0, []))

    def test_bot_items_skipped(self):
        gh = FakeGitHub({1: issue(1, bot=True)}, ["bug"])
        rc, calls = self.run_label(gh, {}, [1])
        self.assertEqual((rc, calls, gh.posted), (0, [], []))

    def test_pr_sends_paths(self):
        gh = FakeGitHub({2: issue(2, pr=True)}, ["bug"])
        _, calls = self.run_label(gh, {2: answer(type="bug")}, [2])
        self.assertEqual(calls[0]["files"], ["f0.cpp", "f1.cpp", "f2.cpp"])
        self.assertTrue(calls[0]["is_pr"])

    def test_one_failure_does_not_stop_the_rest(self):
        gh = FakeGitHub({1: issue(1), 2: issue(2)}, ["bug"])

        def boom(item, key):
            if item["number"] == 1:
                raise RuntimeError("api down")
            return answer(type="bug")
        with mock.patch.object(al, "gh_api", gh), mock.patch.object(al, "classify", boom), \
                mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "k"}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = al.label_items("o/r", [1, 2], False)
        self.assertEqual(rc, 1)
        self.assertEqual(gh.posted, [(2, ["bug"])])

    def test_no_key(self):
        with mock.patch.dict("os.environ", {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(al.label_items("o/r", [1], False), 2)


class Backfill(unittest.TestCase):
    def test_only_unmanaged_human_items(self):
        gh = FakeGitHub({1: issue(1), 2: issue(2, labels=["bug"]), 3: issue(3, bot=True),
                         4: issue(4, labels=["duplicate"])}, ["bug"])
        seen = []
        with mock.patch.object(al, "gh_api", gh), \
                mock.patch.object(al, "label_items", lambda repo, nums, dry: seen.extend(nums) or 0), \
                contextlib.redirect_stdout(io.StringIO()):
            al.backfill("o/r", "open", True)
        self.assertEqual(seen, [1, 4])


class SyncLabels(unittest.TestCase):
    def test_creates_missing_keeps_type_labels(self):
        gh = FakeGitHub({}, ["bug", "area/server"])
        with mock.patch.object(al, "gh_api", gh), contextlib.redirect_stdout(io.StringIO()):
            al.sync_labels("o/r", False)
        self.assertNotIn("bug", gh.created)
        self.assertNotIn("bug", gh.patched)  # type labels predate the script
        self.assertIn("area%2Fserver", gh.patched)  # stale colour, slash encoded
        self.assertIn("area/npu", gh.created)
        self.assertEqual(len(gh.created), len(al.all_labels()) - 2)

    def test_dry_run_writes_nothing(self):
        gh = FakeGitHub({}, [])
        with mock.patch.object(al, "gh_api", gh), contextlib.redirect_stdout(io.StringIO()):
            al.sync_labels("o/r", True)
        self.assertEqual((gh.created, gh.patched), ([], []))


if __name__ == "__main__":
    unittest.main()
