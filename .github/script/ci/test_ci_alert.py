# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for ci_alert.py: log parsing, grouping, classification and the plan,
against a fake of its GitHub calls."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_alert as ca  # noqa: E402

TS = "2026-12-13T08:01:02.1234567Z "

NPU_LOG = "\n".join(TS + line for line in [
    "== api: 3 models",
    "  PASS api/test_sampling.seed_reproduces [gemma4-it:e2b] (2.0s)",
    "  FAIL api/test_reasoning.think_on_stream [lfm2.5-tk:1.2b] (11.9s): raw marker '</think>' leaked",
    "  FAIL api/test_reasoning.think_off_stream [lfm2.5-tk:1.2b] (11.9s): raw marker '</think>' leaked",
    "  FAIL chat/answer [gpt-oss:20b] (40.7s): HttpError: HTTP 500",
    "  FAIL api/openai_api_test [qwen3.6-oga-hipep:27b] (1800.0s): run_all.py killed: timed out",
    "  WARN chat/vision [gemma4-it:e2b] (1.0s): known failure",
    "##[error]NPU tests failed; see the summary and the npu-test-linux-xrt-portable artifact.",
    "##[error]Process completed with exit code 1.",
])

BUILD_LOG = "\n".join(TS + line for line in [
    "check_routes: FAILED",
    "##[error]MiniCPM5/moe_decoding: make bitstream failed (exit 2)",
    "##[error]Kernel builds that failed: xclbins-MiniCPM5_moe_decoding",
    "##[error]Process completed with exit code 1.",
])


class Parse(unittest.TestCase):
    def test_case_lines(self):
        fs = ca.parse_log("Test Linux XRT portable", NPU_LOG)
        self.assertEqual([(f.suite, f.case, f.model) for f in fs], [
            ("api", "test_reasoning.think_on_stream", "lfm2.5-tk:1.2b"),
            ("api", "test_reasoning.think_off_stream", "lfm2.5-tk:1.2b"),
            ("chat", "answer", "gpt-oss:20b"),
            ("api", "openai_api_test", "qwen3.6-oga-hipep:27b"),
        ])
        self.assertIn("</think>", fs[0].detail)

    def test_ansi_and_timestamps(self):
        fs = ca.parse_log("Test Linux XRT portable", TS + "\x1b[31m  FAIL chat/answer [m:1b] (1.0s): x\x1b[0m")
        self.assertEqual((fs[0].suite, fs[0].case, fs[0].model), ("chat", "answer", "m:1b"))

    def test_first_specific_error_without_cases(self):
        fs = ca.parse_log("devkit-xclbins-main / build (shard 6)", BUILD_LOG, "Build")
        self.assertEqual(len(fs), 1)
        self.assertEqual(fs[0].suite, "job")
        self.assertIn("MiniCPM#/moe_decoding", fs[0].case)

    def test_empty_log(self):
        fs = ca.parse_log("j", "", "Test")
        self.assertEqual(fs[0].case, "Test: failed")
        self.assertIn("could not be read", fs[0].detail)

    def test_case_with_spaces(self):
        fs = ca.parse_log("Test Linux XRT portable", TS + "  FAIL setup/new model [foo:1b] (0.0s): not listed")
        self.assertEqual((fs[0].suite, fs[0].case, fs[0].model), ("setup", "new model", "foo:1b"))

    def test_unittest_failures(self):
        log = "\n".join(TS + l for l in [
            "FAIL: test_ci_scripts_outside_the_closure_have_a_caller (test_changes.Cli.test_x) (path='a')",
            "Traceback (most recent call last):", "AssertionError: 'x' not found",
            "##[error]Process completed with exit code 1."])
        fs = ca.parse_log("changes", log, "Test change detection and the test plan")
        self.assertEqual(fs[0].case, "Test change detection and the test plan: unit tests")
        self.assertIn("test_ci_scripts_outside_the_closure_have_a_caller", fs[0].detail)

    def test_unit_test_fixtures_are_not_npu_cases(self):
        """The changes job's unit tests print harness lines as fixtures
        (test_known_failures does): only an NPU test job's are cases."""
        log = "\n".join(TS + l for l in [
            "  FAIL api/test_tool_calls.x [lfm2.5-tk:1.2b] (0.0s): other",
            "FAIL: test_every_case_declares_a_tier (test_api_suite.ApiCaseTags.test_every_case_declares_a_tier)",
            "##[error]Process completed with exit code 1."])
        fs = ca.parse_log("changes", log, "Test change detection and the test plan")
        self.assertEqual([(f.suite, f.case) for f in fs],
                         [("job", "Test change detection and the test plan: unit tests")])
        self.assertIn("test_every_case_declares_a_tier", fs[0].detail)
        self.assertEqual([(f.suite, f.model) for f in ca.parse_log("Test Windows XRT", log)],
                         [("api", "lfm2.5-tk:1.2b")])
        self.assertEqual([(f.suite, f.model) for f in ca.parse_log("Install test Linux XRT .deb", log)],
                         [("api", "lfm2.5-tk:1.2b")])

    def test_compiler_error(self):
        fs = ca.parse_log("Build", TS + "src/a.cpp(12): error C2065: 'x': undeclared identifier", "Build")
        self.assertTrue(fs[0].case.startswith("Build: "))
        self.assertIn("C#", fs[0].case)

    def test_no_specific_line_keeps_the_tail(self):
        fs = ca.parse_log("j", TS + "something went wrong\n" + TS + "##[error]Process completed with exit code 1.", "Run")
        self.assertEqual(fs[0].case, "Run: failed")
        self.assertIn("something went wrong", fs[0].detail)


class Signatures(unittest.TestCase):
    def test_api_module_groups_per_model(self):
        a = ca.Failure("Test Linux XRT portable", "api", "test_reasoning.think_on_stream", "lfm2.5-tk:1.2b")
        b = ca.Failure("Test Windows XRT", "api", "test_reasoning.think_off_stream", "lfm2.5-tk:1.2b")
        c = ca.Failure("Test Windows XRT", "api", "test_reasoning.think_off_stream", "qwen3:4b")
        self.assertEqual(ca.signature(a), ca.signature(b))
        self.assertNotEqual(ca.signature(a), ca.signature(c))

    def test_job_errors_group_across_shards(self):
        a = ca.Failure("devkit-xclbins-main / build (shard 6)", "job", "x")
        b = ca.Failure("devkit-xclbins-main / build (shard 2)", "job", "x")
        self.assertEqual(ca.signature(a), ca.signature(b))

    def test_normalize_drops_numbers_and_ids(self):
        self.assertEqual(ca.normalize("port 34425 failed at 0xdeadbeef in abcdef1234"),
                         ca.normalize("port 1 failed at 0x1 in 1234567abc"))

    def test_code_spans_neutralize_markup(self):
        self.assertEqual(ca.code("raw '</think>' by @someone `x`"), "`raw '</think>' by @someone 'x'`")

    def test_error_key_drops_the_model_and_the_request(self):
        a = ('HttpError: HTTP 500 from http://127.0.0.1:46753/v1/chat/completions: {"error":{"message":'
             '"Failed to load minicpm5:15b-a2.5b model: Failed to allocate hrx::ext::bo: hrx_buffer_allocate failed",'
             '"type":"server_error"}}')
        b = a.replace("46753", "1").replace("minicpm5:15b-a2.5b", "phi4-mini-it:4b")
        self.assertEqual(ca.error_key(a), ca.error_key(b))
        self.assertEqual(ca.error_key(a),
                         "Failed to load <model> model: Failed to allocate hrx::ext::bo: hrx_buffer_allocate failed")

    def test_error_key_keeps_exit_codes_and_http_status(self):
        self.assertNotEqual(ca.error_key("flm serve exited with code 0xC0000005 before it was ready"),
                            ca.error_key("flm serve exited with code 0xC0000409 before it was ready"))
        self.assertNotEqual(ca.error_key("HttpError: HTTP 404 from http://h:1/v1/models: not found"),
                            ca.error_key("HttpError: HTTP 500 from http://h:1/v1/models: not found"))
        # What differs between occurrences still goes: the port in the URL,
        # a pointer, a count.
        self.assertEqual(ca.error_key("HTTP 500 from http://h:46753/x: buffer at 0xdeadbeef, 12 bytes"),
                         ca.error_key("HTTP 500 from http://h:1/x: buffer at 0x1234, 7 bytes"))

    def test_error_key_reads_an_unterminated_message(self):
        cut = '{"error":{"message":"Failed to load a:1b model: Failed to allocate hrx::ext::bo: hrx_buffer_alloc'
        self.assertEqual(ca.error_key("HttpError: HTTP 500 from http://h:1/v1/chat/completions: " + cut),
                         "Failed to load <model> model: Failed to allocate hrx::ext::bo: hrx_buffer_alloc")

    def test_error_key_keeps_the_end_of_a_long_message(self):
        msg = "Failed to load <model> model: " + "x" * 100 + " the cause"
        self.assertTrue(ca.error_key(msg).endswith("the cause"))
        self.assertEqual(len(ca.error_key("y " * 200)), 160)

    def test_long_detail_gives_one_key(self):
        # The message is read from the whole line: a long model id and URL
        # push its closing quote past the stored detail's 300 characters.
        def line(model):
            return (f"{TS}  FAIL chat/answer [{model}] (0.5s): HttpError: HTTP 500 from "
                    f"http://127.0.0.1:46753/v1/chat/completions/{'p' * 80}: "
                    f'{{"error":{{"message":"Failed to load {model} model: Failed to allocate hrx::ext::bo: '
                    f'hrx::ext::bo: hrx_buffer_allocate failed","type":"server_error"}}}}')
        fs = ca.parse_log("Test Linux XRT portable",
                          "\n".join([line("a:1b"), line("qwen3.6-moe-very-long-model-name:35b-a3b")]))
        self.assertEqual(len(fs[1].detail), 300)
        self.assertEqual(fs[0].error, fs[1].error)
        self.assertEqual(fs[0].error, "Failed to load <model> model: Failed to allocate hrx::ext::bo: "
                                      "hrx::ext::bo: hrx_buffer_allocate failed")

    def test_generic_and_job_failures_form_no_cascade_key(self):
        self.assertEqual(ca.cascade_key(ca.Failure("j", "chat", "answer", "a:1b",
                                                   "AssertionError: Inference failed; the current "
                                                   "conversation was cleared")), "")
        self.assertEqual(ca.cascade_key(ca.Failure("j", "job", "Build: x", "", "x")), "")
        self.assertEqual(ca.cascade_key(ca.Failure("j", "chat", "answer", "a:1b", "boom")), "chat: boom")

    def test_marker_roundtrip(self):
        body = ca.issue_body("chat/answer [m]", [ca.Failure("j", "chat", "answer", "m")],
                             ca.Context({"html_url": "u", "event": "push", "head_sha": "a" * 40}))
        self.assertEqual(ca.MARKER_RE.search(body).group(1), ca.sig_id("chat/answer [m]"))


class FakeApi:
    def __init__(self, *, run, jobs, logs, notes=None, pulls=None, runs=None,
                 runs_for_sha=None, commits=None, issues=None):
        self._run, self._jobs, self._logs = run, jobs, logs
        self._notes, self._pulls = notes or {}, pulls or {}
        self._runs, self._runs_for_sha = runs or [], runs_for_sha or {}
        self._commits, self._issues = commits or {}, issues or []

    def run(self, run_id):
        return self._run

    def jobs(self, run_id):
        return self._jobs

    def check_annotations(self, job_id):
        return self._notes.get(job_id, [])

    def job_log(self, job_id):
        return self._logs.get(job_id, "")

    def commit_pulls(self, sha):
        return self._pulls.get(sha, [])

    def commit(self, sha):
        return self._commits[sha]

    def compare_commits(self, base, head):
        return [{"commit": {"message": "x (#1301)\n\nbody"}}, {"commit": {"message": "Merge pull request #1302 from a/b"}}]

    def runs(self, params, limit=100):
        return [r for r in self._runs if r.get("event") == params.get("event")]

    def runs_for_sha(self, sha):
        return self._runs_for_sha.get(sha, [])

    def open_issues(self, label):
        return self._issues

    # Pull requests by number (a merge queue entry's): open unless listed.
    merged_pulls: set = set()

    def pull(self, number):
        return {"number": number, "merged_at": "2026-12-20T10:00:00Z" if number in self.merged_pulls else None}


def run_dict(event="push", attempt=1, conclusion="failure"):
    return {"id": 9, "event": event, "run_attempt": attempt, "conclusion": conclusion,
            "status": "completed", "head_branch": "main", "head_repository": {"full_name": "o/r"},
            "html_url": "https://x/runs/9", "head_sha": "m" * 40, "created_at": "2026-12-11T17:45:00Z",
            "head_commit": {"message": "Merge pull request #1324\n\nbody"}}


JOB = {"id": 1, "name": "Test Linux XRT portable", "conclusion": "failure", "html_url": "https://x/job/1"}
LOST = [{"message": "The self-hosted runner lost communication with the server."}]

CASCADE_ERR = 'HttpError: HTTP 500: {"error":{"message":"Failed to load {m} model: hrx_buffer_allocate failed"}}'
CASCADE = "cascade: chat: Failed to load <model> model: hrx_buffer_allocate failed"


def cascade_log() -> str:
    """One model's failure, then three models failing alike after it (run 49265586574)."""
    lines = [f"{TS}  FAIL chat/vision-photo [minicpm-ocr:1.0] (63.8s): Inference failed"]
    for m in ("a:1b", "b:2b", "c:3b"):
        for case in ("answer", "non-stream"):
            lines.append(f"{TS}  FAIL chat/{case} [{m}] (0.5s): " + CASCADE_ERR.replace("{m}", m))
    return "\n".join(lines)


class PlanTests(unittest.TestCase):
    def test_only_main_push_and_schedule(self):
        for run in ({**run_dict(), "head_branch": "feat"}, {**run_dict(), "event": "pull_request"},
                    {**run_dict(), "head_repository": {"full_name": "fork/r"}}):
            plan = ca.plan_alert(FakeApi(run=run, jobs=[JOB], logs={1: NPU_LOG}), 9, "o/r")
            self.assertEqual(plan.issues, [])
            self.assertTrue(plan.notes)

    def test_infra_on_a_rerun_gets_an_issue_per_runner(self):
        job = {**JOB, "runner_name": "xsjnuckrck01"}
        plan = ca.plan_alert(FakeApi(run=run_dict(attempt=2), jobs=[job], logs={1: ""}, notes={1: LOST}), 9, "o/r")
        self.assertFalse(plan.rerun)
        self.assertEqual([s for s, _, _, _ in plan.issues], ["infra: runner xsjnuckrck01 lost contact"])
        self.assertIn("ci-failure:infra", plan.issues[0][3])

    def test_timeout_is_not_infra(self):
        notes = {1: [{"message": "The job has exceeded the maximum execution time"},
                     {"message": "The operation was canceled."}]}
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: "x"}, notes=notes), 9, "o/r")
        self.assertFalse(plan.rerun)
        self.assertTrue(plan.issues)

    def test_a_cascade_is_one_issue(self):
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: cascade_log()}), 9, "o/r")
        sigs = sorted(s for s, _, _, _ in plan.issues)
        self.assertEqual(sigs, [CASCADE, "chat/vision-photo [minicpm-ocr:1.0]"])
        body = next(b for s, _, b, _ in plan.issues if s.startswith("cascade"))
        self.assertEqual(body.count("| Test Linux XRT portable |"), 6)
        # It names what came before it, by the issue this run opens for it.
        self.assertIn("preceded by `chat/vision-photo [minicpm-ocr:1.0]` (", body)
        self.assertIn("(#31)", ca.fill_refs(body, {"chat/vision-photo [minicpm-ocr:1.0]": 31}))
        self.assertIn("(a new issue)", ca.render(plan))

    def test_an_open_cascade_gets_a_comment_and_the_pull_note(self):
        # A second run with the cascade issue open: a comment, no new issue,
        # and still a note on the merged pull request, whose change may be a
        # new cause of the same error.
        issues = [{"number": 1405, "body": ca.MARKER.format(ca.sig_id(CASCADE))},
                  {"number": 1389, "body": ca.MARKER.format(ca.sig_id("chat/vision-photo [minicpm-ocr:1.0]"))}]
        api = self.stale_api("2026-12-11T17:00:00Z", "2026-12-11T16:10:00Z", issues)
        api._logs = {1: cascade_log()}
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertEqual(plan.issues, [])
        self.assertEqual(sorted(n for n, _ in plan.comments), [1389, 1405])
        comment = dict(plan.comments)[1405]
        self.assertIn("preceded by `chat/vision-photo [minicpm-ocr:1.0]` (#1389)", comment)
        self.assertEqual(plan.pull_note[0], 1324)
        note = ca.pull_note_text(plan.pull_note, {})
        self.assertIn("#1405 (open already; a cascade", note)
        self.assertIn("#1389 (seen before)", note)

    def test_a_cascade_issue_with_the_old_key_is_found(self):
        # #1405 was opened with the key #1402 made: no suite, codes as "#".
        old = "cascade: Failed to load <model> model: hrx_buffer_allocate failed"
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: cascade_log()},
                                     issues=[{"number": 1405, "body": ca.MARKER.format(ca.sig_id(old))}]),
                             9, "o/r")
        self.assertIn(1405, [n for n, _ in plan.comments])
        self.assertEqual([s for s, _, _, _ in plan.issues], ["chat/vision-photo [minicpm-ocr:1.0]"])
        self.assertEqual(plan.aliases[CASCADE], [old])

    def test_a_cascade_counts_across_jobs(self):
        # Three models on Linux make it a cascade; two on Windows join it.
        win = {**JOB, "id": 2, "name": "Test Windows XRT"}
        lines = [f"{TS}  FAIL chat/answer [{m}] (0.5s): " + CASCADE_ERR.replace("{m}", m) for m in ("d:1b", "e:2b")]
        api = FakeApi(run=run_dict(), jobs=[JOB, win], logs={1: cascade_log(), 2: "\n".join(lines)})
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertEqual(sorted(s for s, _, _, _ in plan.issues), [CASCADE, "chat/vision-photo [minicpm-ocr:1.0]"])
        body = next(b for s, _, b, _ in plan.issues if s == CASCADE)
        self.assertEqual(body.count("| Test Windows XRT |"), 2)

    def test_a_cascade_is_per_suite(self):
        lines = [f"{TS}  FAIL {suite}/answer [{m}] (0.5s): server gone"
                 for suite in ("chat", "embed") for m in ("a:1b", "b:2b", "c:3b")]
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: "\n".join(lines)}), 9, "o/r")
        self.assertEqual(sorted(s for s, _, _, _ in plan.issues),
                         ["cascade: chat: server gone", "cascade: embed: server gone"])
        body = next(b for s, _, b, _ in plan.issues if s == "cascade: chat: server gone")
        self.assertIn("preceded by: nothing", body)

    def test_generic_errors_form_no_cascade(self):
        lines = [f"{TS}  FAIL chat/answer [{m}] (0.5s): HttpError: HTTP 500 from http://h:1/v1/chat/completions: "
                 f'{{"error":{{"message":"Inference failed; the current conversation was cleared"}}}}'
                 for m in ("a:1b", "b:2b", "c:3b")]
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: "\n".join(lines)}), 9, "o/r")
        self.assertEqual(sorted(s for s, _, _, _ in plan.issues),
                         ["chat/answer [a:1b]", "chat/answer [b:2b]", "chat/answer [c:3b]"])

    def test_generic_error_with_a_cause_forms_a_cascade(self):
        lines = [f"{TS}  FAIL chat/answer [{m}] (0.5s): HttpError: HTTP 500 from http://h:1/v1/chat/completions: "
                 f'{{"error":{{"message":"Inference failed; the current conversation was cleared '
                 f'(hrx_buffer_allocate failed)"}}}}'
                 for m in ("a:1b", "b:2b", "c:3b")]
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: "\n".join(lines)}), 9, "o/r")
        self.assertEqual([s for s, _, _, _ in plan.issues],
                         ["cascade: chat: Inference failed; the current conversation was cleared "
                          "(hrx_buffer_allocate failed)"])
        bare = "Inference failed; unload/reload is required because the model is poisoned"
        self.assertEqual(ca.cascade_key(ca.Failure("j", "chat", "answer", "a:1b", bare)), "")
        self.assertEqual(ca.cascade_key(ca.Failure("j", "chat", "answer", "a:1b", bare + " (bad fence)")),
                         f"chat: {bare} (bad fence)")

    def test_two_models_failing_alike_are_no_cascade(self):
        lines = [f"{TS}  FAIL chat/answer [{m}] (0.5s): same error" for m in ("a:1b", "b:2b")]
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: "\n".join(lines)}), 9, "o/r")
        self.assertEqual(sorted(s for s, _, _, _ in plan.issues), ["chat/answer [a:1b]", "chat/answer [b:2b]"])

    def test_new_issues_are_capped(self):
        log = "\n".join(f"{TS}  FAIL chat/answer [m{i}:1b] (1.0s): error {chr(97 + i)}" for i in range(25))
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[JOB], logs={1: log}), 9, "o/r")
        self.assertEqual(len(plan.issues), ca.MAX_NEW_ISSUES + 1)
        self.assertIn("15 more failures", plan.issues[-1][1])


    def test_infra_first_attempt_reruns(self):
        api = FakeApi(run=run_dict(), jobs=[JOB], logs={1: ""}, notes={1: LOST})
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertTrue(plan.rerun)
        self.assertEqual(plan.issues, [])

    def test_lost_runner_with_case_failures_is_not_infra(self):
        api = FakeApi(run=run_dict(), jobs=[JOB], logs={1: NPU_LOG}, notes={1: LOST})
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertFalse(plan.rerun)
        self.assertTrue(plan.issues)

    def test_success_reports_nothing(self):
        plan = ca.plan_alert(FakeApi(run=run_dict(conclusion="success"), jobs=[], logs={}), 9, "o/r")
        self.assertEqual((plan.issues, plan.comments, plan.rerun), ([], [], False))

    def stale_api(self, pr_run_created, parent_landed, issues=None):
        sha = "m" * 40
        return FakeApi(
            run=run_dict(), jobs=[JOB], logs={1: NPU_LOG},
            pulls={sha: [{"number": 1324, "title": "t", "merged_at": "x", "head": {"sha": "h" * 40},
                          "user": {"login": "a"}}]},
            runs_for_sha={"h" * 40: [{"event": "pull_request", "created_at": pr_run_created,
                                      "html_url": "https://x/runs/1"}]},
            commits={sha: {"parents": [{"sha": "p" * 40}]},
                     "p" * 40: {"sha": "p" * 40, "commit": {"committer": {"date": parent_landed}}}},
            runs=[{"event": "push", "created_at": "2026-12-11T16:00:00Z", "html_url": "g", "head_sha": "g" * 40}],
            issues=issues)

    def test_stale_base(self):
        plan = ca.plan_alert(self.stale_api("2026-12-10T21:46:00Z", "2026-12-11T16:10:00Z"), 9, "o/r")
        self.assertTrue(all("ci-failure:stale-base" in labels for _, _, _, labels in plan.issues))
        self.assertEqual(len(plan.issues), 3)  # test_reasoning, chat/answer, openai_api_test
        self.assertEqual(plan.pull_note[0], 1324)
        self.assertIn("did not include main's latest commits", ca.pull_note_text(plan.pull_note, {}))

    def test_fresh_base(self):
        plan = ca.plan_alert(self.stale_api("2026-12-11T17:00:00Z", "2026-12-11T16:10:00Z"), 9, "o/r")
        self.assertTrue(all("ci-failure:new" in labels for _, _, _, labels in plan.issues))
        self.assertNotIn("did not include", ca.pull_note_text(plan.pull_note, {}))

    def test_existing_issue_gets_a_comment(self):
        sig = "chat/answer [gpt-oss:20b]"
        issue = {"number": 77, "body": f"x {ca.MARKER.format(ca.sig_id(sig))} y"}
        plan = ca.plan_alert(self.stale_api("2026-12-11T17:00:00Z", "2026-12-11T16:10:00Z", [issue]), 9, "o/r")
        self.assertIn(77, [n for n, _ in plan.comments])
        self.assertNotIn(f"CI failure on main: {sig}", [t for _, t, _, _ in plan.issues])
        self.assertIn("#77 (seen before)", ca.pull_note_text(plan.pull_note, {}))

    def test_nightly_lists_merged_pull_requests(self):
        api = FakeApi(run=run_dict(event="schedule"), jobs=[JOB], logs={1: NPU_LOG},
                      runs=[{"event": "schedule", "created_at": "2026-12-10T06:00:00Z", "html_url": "g",
                             "head_sha": "g" * 40}])
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertIn("#1301, #1302", plan.issues[0][2])
        self.assertIsNone(plan.pull_note)

    def test_nightly_skips_the_weekly_run(self):
        # The weekly run (Sunday) ran after the culprit but no product suite:
        # Monday's nightly bisects from Sunday's nightly, not from it.
        weekly = {"event": "schedule", "display_title": ca.WEEKLY_TITLE, "status": "success",
                  "created_at": "2026-12-10T13:43:00Z", "html_url": "weekly", "head_sha": "w" * 40}
        nightly = {"event": "schedule", "display_title": "Build and Test", "status": "success",
                   "created_at": "2026-12-10T06:17:00Z", "html_url": "nightly", "head_sha": "n" * 40}
        run = {**run_dict(event="schedule"), "display_title": "Build and Test"}
        api = FakeApi(run=run, jobs=[JOB], logs={1: NPU_LOG}, runs=[weekly, nightly])
        body = ca.plan_alert(api, 9, "o/r").issues[0][2]
        self.assertIn("last green schedule run of main: nightly", body)
        self.assertIn("since the previous nightly (nightly)", body)
        self.assertNotIn("weekly", body)

    def test_weekly_run_compares_with_weekly_runs(self):
        weekly = {"event": "schedule", "display_title": ca.WEEKLY_TITLE, "status": "success",
                  "created_at": "2026-12-04T13:43:00Z", "html_url": "weekly", "head_sha": "w" * 40}
        nightly = {"event": "schedule", "display_title": "Build and Test", "status": "success",
                   "created_at": "2026-12-11T06:17:00Z", "html_url": "nightly", "head_sha": "n" * 40}
        run = {**run_dict(event="schedule"), "display_title": ca.WEEKLY_TITLE}
        api = FakeApi(run=run, jobs=[JOB], logs={1: NPU_LOG}, runs=[nightly, weekly])
        body = ca.plan_alert(api, 9, "o/r").issues[0][2]
        self.assertIn("last green schedule run of main: weekly", body)
        self.assertIn("since the previous weekly run (weekly)", body)

    def test_no_pull_note_when_every_failure_is_known(self):
        issues = [{"number": 70 + i, "body": ca.MARKER.format(ca.sig_id(sig))}
                  for i, sig in enumerate(["api/test_reasoning [lfm2.5-tk:1.2b]", "chat/answer [gpt-oss:20b]",
                                           "api/openai_api_test [qwen3.6-oga-hipep:27b]"])]
        plan = ca.plan_alert(self.stale_api("2026-12-11T17:00:00Z", "2026-12-11T16:10:00Z", issues), 9, "o/r")
        self.assertEqual(plan.issues, [])
        self.assertIsNone(plan.pull_note)

    def test_rebase_merge_walks_to_the_base(self):
        # m and m1 belong to the pull request (a rebase merge of two commits); b is main's.
        api = FakeApi(run=run_dict(), jobs=[], logs={},
                      pulls={"m" * 40: [{"number": 5, "merged_at": "x"}], "m1": [{"number": 5, "merged_at": "x"}]},
                      commits={"m" * 40: {"parents": [{"sha": "m1"}]}, "m1": {"parents": [{"sha": "b"}]},
                               "b": {"sha": "b", "commit": {"committer": {"date": "2026-12-10T00:00:00Z"}}}})
        self.assertEqual(ca.merge_base(api, {"number": 5}, "m" * 40)["sha"], "b")

    def test_issue_numbers_fill_the_pull_note(self):
        plan = ca.plan_alert(self.stale_api("2026-12-11T17:00:00Z", "2026-12-11T16:10:00Z"), 9, "o/r")
        numbers = {sig: 100 + i for i, (sig, _, _, _) in enumerate(plan.issues)}
        text = ca.pull_note_text(plan.pull_note, numbers)
        self.assertIn("#100", text)
        self.assertNotIn("a new issue", text)


BASE = "b" * 40
QUEUE_BRANCH = f"gh-readonly-queue/main/pr-1302-{BASE}"


def queue_run(conclusion="failure"):
    """A merge_group run of #1302's entry; #1301 is ahead of it (FakeApi.compare_commits)."""
    return {**run_dict(event="merge_group", conclusion=conclusion), "head_branch": QUEUE_BRANCH,
            "head_sha": "q" * 40, "html_url": "https://x/runs/9"}


def push_run(conclusion="success", attempt=1):
    return {**run_dict(conclusion=conclusion, attempt=attempt), "actor": {"login": "admin1"},
            "head_commit": {"message": "Bump version\n\nbody", "tree_id": "t" * 40,
                            "author": {"name": "Some One"}}}


class RecordingApi(FakeApi):
    """FakeApi that keeps what apply() writes."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.written = []

    def ensure_label(self, name, color, description):
        self.written.append(("label", name))

    def create_issue(self, title, body, labels):
        self.written.append(("issue", title, body, labels))
        return {"number": 500}

    def comment(self, number, body):
        self.written.append(("comment", number, body))

    def add_labels(self, number, labels):
        self.written.append(("labels", number, labels))


class MergeQueueTests(unittest.TestCase):
    def test_a_failed_entry_comments_on_its_pull_request(self):
        plan = ca.plan_alert(FakeApi(run=queue_run(), jobs=[JOB], logs={1: NPU_LOG}), 9, "o/r")
        self.assertEqual((plan.issues, plan.comments, plan.pull_note, plan.rerun), ([], [], None, False))
        number, body = plan.queue_note
        self.assertEqual(number, 1302)
        self.assertTrue(body.startswith(ca.QUEUE_MARKER))
        self.assertIn("https://x/runs/9", body)
        self.assertIn(f"main at `{BASE[:12]}`, then #1301 ahead of it, then this pull request", body)
        self.assertIn("chat/answer", body)
        self.assertIn("removes it too", body)
        self.assertIn("so the queue removed it", body)
        self.assertIn("merge_group run 9 of #1302 failed; ahead of it: #1301", ca.render(plan))

    def test_an_entry_merged_while_summary_is_not_required(self):
        api = FakeApi(run=queue_run(), jobs=[JOB], logs={1: NPU_LOG})
        api.merged_pulls = {1302}
        body = ca.plan_alert(api, 9, "o/r").queue_note[1]
        self.assertIn("so the queue merged it anyway", body)
        self.assertNotIn("removed it", body)
        self.assertIn("it is on main now", body)

    def test_failures_open_on_main_are_marked(self):
        issues = [{"number": 70 + i, "body": ca.MARKER.format(ca.sig_id(sig))}
                  for i, sig in enumerate(["api/test_reasoning [lfm2.5-tk:1.2b]", "chat/answer [gpt-oss:20b]",
                                           "api/openai_api_test [qwen3.6-oga-hipep:27b]"])]
        body = ca.plan_alert(FakeApi(run=queue_run(), jobs=[JOB], logs={1: NPU_LOG}, issues=issues),
                             9, "o/r").queue_note[1]
        self.assertIn("Every failure is open on main already (#70, #71, #72)", body)
        body = ca.plan_alert(FakeApi(run=queue_run(), jobs=[JOB], logs={1: NPU_LOG}, issues=issues[:1]),
                             9, "o/r").queue_note[1]
        self.assertIn("some failures are open on main already (#70)", body)

    def test_a_cascade_open_on_main_is_marked(self):
        issues = [{"number": 1405, "body": ca.MARKER.format(ca.sig_id(CASCADE))}]
        body = ca.plan_alert(FakeApi(run=queue_run(), jobs=[JOB], logs={1: cascade_log()}, issues=issues),
                             9, "o/r").queue_note[1]
        self.assertIn("some failures are open on main already (#1405)", body)

    def test_lost_runners_in_the_queue_are_not_re_run(self):
        job = {**JOB, "runner_name": "xsjstrnuc101"}
        plan = ca.plan_alert(FakeApi(run=queue_run(), jobs=[job], logs={1: ""}, notes={1: LOST}), 9, "o/r")
        self.assertFalse(plan.rerun)
        self.assertEqual(plan.issues, [])
        self.assertIn("Only runners were lost", plan.queue_note[1])
        self.assertIn("`xsjstrnuc101`", plan.queue_note[1])

    def test_passed_or_foreign_entries_report_nothing(self):
        for run in (queue_run("success"), queue_run("cancelled"),
                    {**queue_run(), "head_branch": "gh-readonly-queue/release/pr-1-" + BASE},
                    {**queue_run(), "head_branch": "main"},
                    {**queue_run(), "head_repository": {"full_name": "fork/r"}}):
            plan = ca.plan_alert(FakeApi(run=run, jobs=[JOB], logs={1: NPU_LOG}), 9, "o/r")
            self.assertIsNone(plan.queue_note, run)
            self.assertTrue(plan.notes)

    def test_apply_comments_on_the_removed_pull_request(self):
        api = RecordingApi(run=queue_run(), jobs=[JOB], logs={1: NPU_LOG})
        ca.apply(api, ca.plan_alert(api, 9, "o/r"), 9)
        self.assertEqual([(w[0], w[1]) for w in api.written], [("comment", 1302)])


class BypassTests(unittest.TestCase):
    QUEUED = {"event": "merge_group", "head_sha": "m" * 40, "conclusion": "success",
              "head_commit": {"tree_id": "t" * 40}}

    def test_not_live_checks_nothing(self):
        plan = ca.plan_alert(FakeApi(run=push_run(), jobs=[], logs={}), 9, "o/r")
        self.assertEqual(plan.bypass, "")
        plan = ca.plan_alert(FakeApi(run=push_run(), jobs=[], logs={}), 9, "o/r", mq_live=False)
        self.assertEqual(plan.bypass, "")

    def test_a_push_no_queue_run_tested_is_a_bypass(self):
        plan = ca.plan_alert(FakeApi(run=push_run(), jobs=[], logs={}), 9, "o/r", mq_live=True)
        self.assertIn(f"`{'m' * 12}` `Bump version`", plan.bypass)
        self.assertIn("author: `Some One`, pushed by `admin1`", plan.bypass)
        self.assertIn("would open or comment on the issue \"push to main bypassed the merge queue\"",
                      ca.render(plan))

    def test_a_bypassed_pull_request_is_named(self):
        api = FakeApi(run=push_run(), jobs=[], logs={},
                      pulls={"m" * 40: [{"number": 1400, "title": "t", "merged_at": "x"}]})
        self.assertIn("#1400 `t`, merged outside the queue", ca.plan_alert(api, 9, "o/r", mq_live=True).bypass)

    def test_queue_merges_are_no_bypass(self):
        for queued in (self.QUEUED, {**self.QUEUED, "head_sha": "z" * 40},
                       {**self.QUEUED, "conclusion": "failure", "head_commit": {}}):
            plan = ca.plan_alert(FakeApi(run=push_run(), jobs=[], logs={}, runs=[queued]), 9, "o/r", mq_live=True)
            self.assertEqual(plan.bypass, "", queued)

    def test_a_failed_queue_run_of_the_same_tree_is_no_alibi(self):
        queued = {**self.QUEUED, "head_sha": "z" * 40, "conclusion": "failure"}
        plan = ca.plan_alert(FakeApi(run=push_run(), jobs=[], logs={}, runs=[queued]), 9, "o/r", mq_live=True)
        self.assertTrue(plan.bypass)

    def test_a_failed_bypass_push_gets_both(self):
        run = push_run(conclusion="failure")
        plan = ca.plan_alert(FakeApi(run=run, jobs=[JOB], logs={1: NPU_LOG}), 9, "o/r", mq_live=True)
        self.assertTrue(plan.bypass)
        self.assertTrue(plan.issues)

    def test_only_the_first_attempt_and_only_pushes(self):
        plan = ca.plan_alert(FakeApi(run=push_run(attempt=2), jobs=[], logs={}), 9, "o/r", mq_live=True)
        self.assertEqual(plan.bypass, "")
        run = {**push_run(), "event": "schedule"}
        self.assertEqual(ca.plan_alert(FakeApi(run=run, jobs=[], logs={}), 9, "o/r", mq_live=True).bypass, "")

    def test_one_issue_then_comments(self):
        import contextlib
        import io
        api = RecordingApi(run=push_run(), jobs=[], logs={})
        with contextlib.redirect_stdout(io.StringIO()):
            ca.apply(api, ca.plan_alert(api, 9, "o/r", mq_live=True), 9)
        self.assertEqual([w[0] for w in api.written], ["label", "issue"])
        _, title, body, labels = api.written[1]
        self.assertEqual((title, labels), (ca.BYPASS_TITLE, [ca.BYPASS_LABEL[0]]))
        self.assertTrue(body.startswith(ca.BYPASS_MARKER))
        api = RecordingApi(run=push_run(), jobs=[], logs={},
                           issues=[{"number": 9001, "body": f"{ca.BYPASS_MARKER}\nx"}, {"number": 3, "body": "other"}])
        ca.apply(api, ca.plan_alert(api, 9, "o/r", mq_live=True), 9)
        self.assertEqual([(w[0], w[1]) for w in api.written], [("label", ca.BYPASS_LABEL[0]), ("comment", 9001)])


class WorkflowTests(unittest.TestCase):
    """ci-alert.yml reaches the queue paths only once the queue exists."""

    text = (Path(__file__).resolve().parents[2] / "workflows" / "ci-alert.yml").read_text(encoding="utf-8")

    def test_bypass_waits_for_ci_mq_live(self):
        self.assertIn("|| (vars.CI_MQ_LIVE == 'true'\n          && github.event.workflow_run.event == 'push'", self.text)
        self.assertIn("MQ_LIVE: ${{ vars.CI_MQ_LIVE == 'true' }}", self.text)
        self.assertIn('--mq-live "${MQ_LIVE}"', self.text)

    def test_merge_group_failures_of_main_only(self):
        self.assertIn("&& github.event.workflow_run.event == 'merge_group'\n"
                      "          && startsWith(github.event.workflow_run.head_branch, 'gh-readonly-queue/main/')",
                      self.text)


if __name__ == "__main__":
    unittest.main()
