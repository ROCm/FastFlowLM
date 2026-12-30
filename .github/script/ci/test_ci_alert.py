# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for ci_alert.py: log parsing, grouping, classification and the plan,
against a fake of its GitHub calls."""

import json
import re
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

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

    def test_a_checkout_tried_again_names_no_failure(self):
        # The first try of a checkout timed out and an identical step tried
        # again (devkit-xclbins.yml, Checkouts): what failed later names the
        # failure; a retry that timed out too names itself.
        log = TS + "##[error]The action 'Checkout code' has timed out after 5 minutes.\n" + BUILD_LOG
        fs = ca.parse_log("devkit-xclbins-main / build (shard 6)", log, "Build kernels")
        self.assertIn("MiniCPM#/moe_decoding", fs[0].case)
        self.assertEqual(ca.error_lines(log), ["MiniCPM5/moe_decoding: make bitstream failed (exit 2)",
                                               "Kernel builds that failed: xclbins-MiniCPM5_moe_decoding"])
        log = "\n".join(TS + line for line in [
            "##[error]The action 'Checkout code' has timed out after 5 minutes.",
            "##[error]The action 'Checkout code (retry)' has timed out after 15 minutes."])
        fs = ca.parse_log("devkit-xclbins-main / build (shard 6)", log, "Checkout code (retry)")
        self.assertIn("'Checkout code (retry)' has timed out", fs[0].case)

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
        fs = ca.parse_log("ci-checks", log, "Test change detection and the test plan")
        self.assertEqual(fs[0].case, "Test change detection and the test plan: unit tests")
        self.assertIn("test_ci_scripts_outside_the_closure_have_a_caller", fs[0].detail)

    def test_unit_test_fixtures_are_not_npu_cases(self):
        """The ci-checks job's unit tests print harness lines as fixtures
        (test_known_failures does): only an NPU test job's are cases."""
        log = "\n".join(TS + l for l in [
            "  FAIL api/test_tool_calls.x [lfm2.5-tk:1.2b] (0.0s): other",
            "FAIL: test_every_case_declares_a_tier (test_api_suite.ApiCaseTags.test_every_case_declares_a_tier)",
            "##[error]Process completed with exit code 1."])
        fs = ca.parse_log("ci-checks", log, "Test change detection and the test plan")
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
                 runs_for_sha=None, commits=None, issues=None, run_jobs=None):
        self._run, self._jobs, self._logs = run, jobs, logs
        # Another run's jobs (by run id), e.g. a merge_group run's summary.
        self._run_jobs = run_jobs or {}
        self._notes, self._pulls = notes or {}, pulls or {}
        self._runs, self._runs_for_sha = runs or [], runs_for_sha or {}
        self._commits, self._issues = commits or {}, issues or []

    def run(self, run_id):
        return self._run

    def jobs(self, run_id):
        return self._run_jobs.get(str(run_id), self._jobs)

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

    # main's active rules (none: no merge queue).
    rules: list = []

    def branch_rules(self, branch):
        return self.rules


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

    def test_a_red_ci_checks_on_a_push_is_one_issue(self):
        """A push whose ci-checks failed: summary's CI checks line restates it,
        so the run files ci-checks' issue alone, not a second one for summary."""
        ci_checks = {"id": 3, "name": "ci-checks", "conclusion": "failure", "html_url": "https://x/job/3"}
        summary = {"id": 2, "name": "summary", "conclusion": "failure", "html_url": "https://x/job/2"}
        logs = {3: "\n".join(TS + l for l in ["FAIL: test_x (test_changes.Cli.test_x)",
                                              "##[error]Process completed with exit code 1."]),
                2: "\n".join(TS + l for l in ["##[error]ci-checks did not pass (failure): the CI unit tests "
                                              "or the internal-reference or sampler-default scans failed; see that job",
                                              "##[error]Process completed with exit code 1."])}
        plan = ca.plan_alert(FakeApi(run=run_dict(), jobs=[ci_checks, summary], logs=logs), 9, "o/r")
        sigs = [s for s, _, _, _ in plan.issues]
        self.assertEqual(len(sigs), 1, sigs)
        self.assertIn("ci-checks", sigs[0])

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
        nightly = {"id": 8, "event": "schedule", "display_title": "Build and Test", "status": "success",
                   "created_at": "2026-12-10T06:17:00Z", "html_url": "nightly", "head_sha": "n" * 40}
        run = {**run_dict(event="schedule"), "display_title": "Build and Test"}
        # The green nightly passed the job that fails now.
        api = FakeApi(run=run, jobs=[JOB], logs={1: NPU_LOG}, runs=[weekly, nightly],
                      run_jobs={"8": [{**JOB, "conclusion": "success"}]})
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


HALO = "Test Windows HIPEP (stx-halo)"
SHARED = "Test Windows HIPEP (npu-runners)"
HALO_LOG = TS + "  FAIL chat/answer [gpt-oss-oga-hipep:120b] (40.7s): HttpError: HTTP 500"


class LastRanApi(FakeApi):
    """The nightly's earlier nightlies (newest first, ids 101, 102, ...,
    a day apart): their jobs by run id, each green (status=success) when
    every job of it passed or was skipped, the pull requests merged since
    each by its sha, and the run ids whose jobs the API does not give."""

    def __init__(self, nights: list, broken=(), **kw):
        runs = [{"id": 101 + i, "event": "schedule", "display_title": "Build and Test", "status": "completed",
                 "conclusion": "success" if all(j.get("conclusion") in ("success", "skipped") for j in jobs)
                 else "failure",
                 "created_at": (datetime(2026, 12, 10, 6, 17) - timedelta(days=i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "html_url": f"https://x/runs/{101 + i}", "head_sha": str(i + 1)[-1] * 40}
                for i, jobs in enumerate(nights)]
        super().__init__(runs=runs, run_jobs={str(101 + i): jobs for i, jobs in enumerate(nights)}, **kw)
        self.broken, self.compared, self.read = set(broken), [], []

    def runs(self, params, limit=100):
        return [r for r in super().runs(params, limit)
                if params.get("status") is None or r.get("conclusion") == params["status"]]

    def jobs(self, run_id):
        self.read.append(int(run_id))
        if int(run_id) in self.broken:
            raise ca.ds.SwapError(f"GitHub API actions/runs/{run_id}/jobs: HTTP 502")
        return super().jobs(run_id)

    def compare_commits(self, base, head):
        self.compared.append((base, head))
        return [{"commit": {"message": f"x (#{1300 + int(base[0])})"}}]


def ran(name: str, conclusion: str = "success", jid=None) -> dict:
    return {"name": name, "conclusion": conclusion, "status": "completed", **({"id": jid} if jid else {})}


class LastRanTests(unittest.TestCase):
    """A failed job the previous nightly did not run (the STX Halo's HIPEP
    job, whose full tier runs every 7 days) is bisected from the nightly
    that last ran it; one the run's last green did not pass gets its own."""

    def plan(self, nights, failed=(HALO,), event_title="Build and Test", issues=None, broken=(), log=HALO_LOG,
             notes=None):
        jobs = [{"id": i + 1, "name": n, "conclusion": "failure", "html_url": f"https://x/job/{i + 1}"}
                for i, n in enumerate(failed)]
        run = {**run_dict(event="schedule"), "display_title": event_title}
        api = LastRanApi(nights, broken=broken, run=run, jobs=jobs, logs={j["id"]: log for j in jobs},
                         issues=issues, notes=notes)
        return ca.plan_alert(api, 9, "o/r"), api

    def test_it_bisects_from_the_nightly_that_last_ran_it(self):
        plan, api = self.plan([[ran(SHARED)], [ran(SHARED)], [ran(SHARED), ran(HALO)], [ran(HALO)]])
        body = plan.issues[0][2]
        self.assertIn(f"- {ca.code(HALO)} last ran in nightly https://x/runs/103 (`3333333333`, 2026-12-08); the "
                      "nightlies in between did not run it (HIPEP cadence): bisect from that run", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: https://x/runs/103 (`333333333333`)", body)
        self.assertIn(f"- pull requests merged since the nightly that last ran {ca.code(HALO)} "
                      "(https://x/runs/103): #1303", body)
        self.assertNotIn("since the previous nightly", body)
        self.assertNotIn("last green schedule run of main", body)
        self.assertIn(("3" * 40, "m" * 40), api.compared)

    def test_failed_there_it_looks_for_its_own_last_green(self):
        """The nightly that last ran it failed it too: the run's last green
        (101) left it out, so its green is the newest nightly that passed
        it, or none of them did."""
        plan, _ = self.plan([[ran(SHARED)], [ran(HALO, "failure")]])
        body = plan.issues[0][2]
        self.assertIn("last ran in nightly https://x/runs/102 (`2222222222`, 2026-12-09); the nightlies in between "
                      "did not run it (HIPEP cadence); it failed there too, so it may be older", body)
        self.assertNotIn("bisect from that run", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: none of the 2 nightlies before this one passed it; the "
                      "last green schedule run of main (https://x/runs/101) did not run it", body)
        self.assertNotIn("last green schedule run of main:", body)
        # ci_alert_green's case: 104 passed it; 103 and 101, green, left it out.
        plan, _ = self.plan([[ran(SHARED)], [ran(SHARED), ran(HALO, "failure")], [ran(SHARED)],
                             [ran(SHARED), ran(HALO)]])
        body = plan.issues[0][2]
        self.assertIn("last ran in nightly https://x/runs/102", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: https://x/runs/104 (`444444444444`): bisect between it "
                      "and this commit", body)
        self.assertIn(f"since the nightly that last ran {ca.code(HALO)} (https://x/runs/102)", body)

    def test_the_previous_nightly_ran_it_and_the_last_green_did_not(self):
        """Run the night before (a trigger), but the run's last green is a
        nightly the cadence left it out of: its own green, the previous
        nightly's context."""
        for nights, green in (([[ran(SHARED), ran(HALO, "failure")], [ran(SHARED)], [ran(SHARED), ran(HALO)]], 103),
                              ([[ran(SHARED, "failure"), ran(HALO)], [ran(SHARED)]], 101)):
            with self.subTest(green=green):
                plan, api = self.plan(nights)
                body = plan.issues[0][2]
                self.assertIn(f"- last green run of {ca.code(HALO)}: https://x/runs/{green} ", body)
                self.assertNotIn("last green schedule run of main", body)
                self.assertIn("- pull requests merged since the previous nightly (https://x/runs/101): #1301", body)
                self.assertNotIn("last ran", body)
                self.assertEqual(api.compared, [("1" * 40, "m" * 40)])

    def test_its_last_green_may_be_the_runs_when_that_passed_it(self):
        """None of the nightlies read passed it, but the run's last green,
        older than they are, did: that one stands."""
        nights = ([[ran(SHARED, "failure")], [ran(SHARED, "failure"), ran(HALO, "failure")]]
                  + [[ran(SHARED, "failure")] for _ in range(8)] + [[ran(SHARED), ran(HALO)]])
        plan, _ = self.plan(nights)
        body = plan.issues[0][2]
        self.assertIn("last ran in nightly https://x/runs/102", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: https://x/runs/111 (`111111111111`)", body)

    def test_why_names_what_the_nightlies_in_between_did(self):
        plan, _ = self.plan([[ran(HALO, "cancelled")], [], [ran(HALO)]])
        self.assertIn("did not run it (cancelled, not listed): bisect from that run", plan.issues[0][2])
        # A skipped HIPEP job is listed by its unexpanded name, no kind's:
        # nothing left the Halo out but that.
        plan, _ = self.plan([[{"name": "Test Windows HIPEP (${{ matrix.id }})", "conclusion": "skipped"}],
                             [ran(HALO)]])
        self.assertIn("did not run it (not listed): bisect from that run", plan.issues[0][2])

    def test_a_lost_runner_is_no_run(self):
        """As hipep_cadence.py's LOST: a failure whose annotations say the
        runner was lost did not run the job to an end."""
        plan, _ = self.plan([[ran(SHARED)], [ran(SHARED), ran(HALO, "failure", jid=50)], [ran(HALO)]],
                            notes={50: LOST})
        self.assertIn("last ran in nightly https://x/runs/103 (`3333333333`, 2026-12-08); the nightlies in between "
                      "did not run it (HIPEP cadence, lost its runner): bisect from that run", plan.issues[0][2])
        plan, _ = self.plan([[ran(SHARED)], [ran(SHARED), ran(HALO, "failure", jid=50)], [ran(HALO)]])
        self.assertIn("last ran in nightly https://x/runs/102", plan.issues[0][2])

    def test_a_job_the_previous_nightly_ran_is_unchanged(self):
        """The previous nightly ran it and the run's last green passed it:
        the run's context, as before the HIPEP cadence."""
        plan, api = self.plan([[ran(HALO, "failure")], [ran(HALO)]])
        body = plan.issues[0][2]
        self.assertIn("- last green schedule run of main: https://x/runs/102 (`222222222222`)", body)
        self.assertIn("- pull requests merged since the previous nightly (https://x/runs/101): #1301", body)
        self.assertNotIn("last ran", body)
        self.assertNotIn("last green run of `", body)
        self.assertEqual(api.compared, [("1" * 40, "m" * 40)])
        self.assertEqual(sorted(set(api.read) - {9}), [101, 102])

    def test_none_of_the_last_ten(self):
        plan, api = self.plan([[ran(SHARED)] for _ in range(12)])
        body = plan.issues[0][2]
        self.assertIn(f"- {ca.code(HALO)} ran in none of the {ca.LAST_RAN_NIGHTLIES} nightlies before this one", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: none of the {ca.LAST_RAN_NIGHTLIES} nightlies before "
                      "this one passed it", body)
        self.assertIn("since the previous nightly (https://x/runs/101)", body)
        self.assertEqual(sorted(set(api.read) - {9}), list(range(101, 101 + ca.LAST_RAN_NIGHTLIES)))

    def test_unreadable_jobs_claim_nothing(self):
        for broken in ({101}, {102}):
            with self.subTest(broken=broken):
                plan, _ = self.plan([[ran(SHARED)], [ran(SHARED)], [ran(HALO)]], broken=broken)
                body = plan.issues[0][2]
                self.assertNotIn("last ran", body)
                self.assertNotIn("last green run of `", body)
                self.assertIn("since the previous nightly (https://x/runs/101)", body)

    def test_a_signature_of_two_jobs_keeps_the_runs_context(self):
        plan, _ = self.plan([[ran(SHARED)], [ran(SHARED), ran(HALO)]], failed=(HALO, SHARED))
        (sig, _, body, _), = plan.issues
        self.assertEqual(sig, "chat/answer [gpt-oss-oga-hipep:120b]")
        self.assertIn("since the previous nightly (https://x/runs/101)", body)
        self.assertIn("- last green schedule run of main: https://x/runs/101", body)
        self.assertIn(f"- {ca.code(HALO)} last ran in nightly https://x/runs/102", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: https://x/runs/102", body)
        self.assertNotIn(f"{ca.code(SHARED)} last ran", body)
        self.assertNotIn(f"last green run of {ca.code(SHARED)}", body)

    def test_an_open_issue_gets_it_in_its_comment(self):
        issue = {"number": 77, "body": ca.MARKER.format(ca.sig_id("chat/answer [gpt-oss-oga-hipep:120b]"))}
        plan, _ = self.plan([[ran(SHARED)], [ran(HALO)]], issues=[issue])
        (number, body), = plan.comments
        self.assertEqual(number, 77)
        self.assertIn("last ran in nightly https://x/runs/102", body)
        self.assertIn(f"since the nightly that last ran {ca.code(HALO)} (https://x/runs/102)", body)

    def test_the_overflow_issue_gets_it_too(self):
        """More new failures than MAX_NEW_ISSUES in the one Halo job: the
        issue for the rest names the nightly that last ran it, as the others."""
        names = [f"case{chr(97 + i)}" for i in range(ca.MAX_NEW_ISSUES + 3)]
        log = "\n".join(f"{TS}  FAIL chat/{n} [m{n}-oga-hipep:1b] (1.0s): {n.capitalize()}Error: {n} broke"
                        for n in names)
        plan, _ = self.plan([[ran(SHARED)], [ran(SHARED)], [ran(SHARED), ran(HALO)]], log=log)
        self.assertEqual(len(plan.issues), ca.MAX_NEW_ISSUES + 1)
        title, body = plan.issues[-1][1:3]
        self.assertEqual(title, "CI failure on main: 3 more failures in run 9")
        self.assertIn(f"- {ca.code(HALO)} last ran in nightly https://x/runs/103", body)
        self.assertIn(f"since the nightly that last ran {ca.code(HALO)} (https://x/runs/103)", body)
        self.assertIn(f"- last green run of {ca.code(HALO)}: https://x/runs/103", body)
        for _, _, body, _ in plan.issues[:-1]:
            self.assertIn(f"- {ca.code(HALO)} last ran in nightly https://x/runs/103", body)

    def test_not_for_the_weekly_run(self):
        weekly = [{"id": 201, "event": "schedule", "display_title": ca.WEEKLY_TITLE, "status": "completed",
                   "conclusion": "success", "created_at": "2026-12-06T13:43:00Z", "html_url": "https://x/runs/201",
                   "head_sha": "7" * 40}]
        jobs = [{"id": 1, "name": HALO, "conclusion": "failure", "html_url": "https://x/job/1"}]
        run = {**run_dict(event="schedule"), "display_title": ca.WEEKLY_TITLE}
        api = LastRanApi([], run=run, jobs=jobs, logs={1: HALO_LOG})
        api._runs = weekly
        api._run_jobs = {"201": []}
        body = ca.plan_alert(api, 9, "o/r").issues[0][2]
        self.assertIn("since the previous weekly run (https://x/runs/201)", body)
        self.assertNotIn("last ran", body)
        self.assertNotIn("ran in none", body)
        self.assertNotIn("last green run of `", body)
        self.assertNotIn(201, api.read)


MAIN = "b" * 40          # main, where the group starts
AHEAD = "a" * 40         # the queue commit of #1301, the entry ahead of #1302
ENTRY = "q" * 40         # #1302's queue commit, the run's head
PR_HEAD = "c" * 40       # #1302's head
# GitHub names an entry's ref after the commit it is built on: the queue
# commit of the entry ahead, not main.
QUEUE_BRANCH = f"gh-readonly-queue/main/pr-1302-{AHEAD}"
QUEUE_RULE = {"type": "merge_queue", "parameters": {"merge_method": "SQUASH"}}
# The run of a pull request's head: before the merge_group run (queue_run,
# created 17:45) when the head is the one the queue had, after it when a
# push moved the head since.
BEFORE, AFTER = "2026-12-11T17:00:00Z", "2026-12-11T18:30:00Z"
# Build and Test's summary job on a merge_group run, failed because another
# job failed: "Gate and verdict" says so in a line ci_alert does not drop.
SUMMARY = {"id": 2, "name": "summary", "conclusion": "failure", "html_url": "https://x/job/2"}
SUMMARY_LOG = "\n".join(TS + line for line in [
    "##[error]a package failed to build or its tests failed",
    "##[error]Process completed with exit code 1.",
])


def pr_runs(head=PR_HEAD, created=BEFORE):
    """runs_for_sha: the head's pull_request run of Build and Test."""
    return {head: [{"event": "pull_request", "head_sha": head, "created_at": created}]}


def queue_run(conclusion="failure"):
    """A merge_group run of #1302's entry, built on #1301's (QueueApi)."""
    return {**run_dict(event="merge_group", conclusion=conclusion), "head_branch": QUEUE_BRANCH,
            "head_sha": ENTRY, "html_url": "https://x/runs/9"}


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


class QueueApi(RecordingApi):
    """The queue as GitHub has it: main at MAIN, #1301's queue commit AHEAD
    on it, #1302's ENTRY on AHEAD. compare answers only main...<commit>, as
    plan_queue must ask (the ref's suffix is AHEAD, not main)."""

    def __init__(self, state=None, comments=(), ahead_merged=False, **kw):
        kw.setdefault("run", queue_run())
        kw.setdefault("jobs", [JOB])
        kw.setdefault("logs", {1: NPU_LOG})
        kw.setdefault("runs_for_sha", pr_runs())
        super().__init__(**kw)
        self.state ={"state": "OPEN", "merged": False, "isCrossRepository": False, "headRefOid": PR_HEAD,
                      "isInMergeQueue": False, "mergeQueueEntry": None, **(state or {})}
        self.comments, self.ahead_merged = list(comments), ahead_merged

    def compare(self, base, head):
        if base != "main" or head != ENTRY:
            raise AssertionError(f"compare {base}...{head}")
        entry = {"sha": ENTRY, "commit": {"message": "Fix the thing (#1302)\n\nbody"}}
        if self.ahead_merged:  # #1301 passed and main is at its commit now
            return {"merge_base_commit": {"sha": AHEAD}, "commits": [entry]}
        return {"merge_base_commit": {"sha": MAIN},
                "commits": [{"sha": AHEAD, "commit": {"message": "Other change (#1301)"}}, entry]}

    def graphql(self, query, variables):
        self.asked = variables
        if query != ca.QUEUE_STATE:
            raise AssertionError(query)
        return {"repository": {"pullRequest": self.state}}

    def issue_comments(self, number):
        return self.comments


class MergeQueueTests(unittest.TestCase):
    def test_a_failed_entry_comments_on_its_pull_request(self):
        api = QueueApi()
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertEqual(api.asked, {"owner": "o", "name": "r", "number": 1302})
        self.assertEqual((plan.issues, plan.comments, plan.pull_note, plan.rerun, plan.requeue),
                         ([], [], None, False, None))
        number, body = plan.queue_note
        self.assertEqual(number, 1302)
        self.assertTrue(body.startswith(ca.QUEUE_MARKER + "\n"))
        self.assertIn("https://x/runs/9", body)
        self.assertIn(f"main at `{MAIN[:12]}`, then #1301 ahead of it, then this pull request (`{ENTRY[:12]}`)",
                      body)
        self.assertNotIn(AHEAD[:12], body)
        self.assertIn("chat/answer", body)
        self.assertIn("removes it too", body)
        self.assertIn("so the queue removed it", body)
        self.assertNotIn("queue-retry", body)
        self.assertIn("merge_group run 9 of #1302 failed; ahead of it: #1301", ca.render(plan))

    def test_the_first_entry_has_no_one_ahead(self):
        body = ca.plan_alert(QueueApi(ahead_merged=True), 9, "o/r").queue_note[1]
        self.assertIn(f"main at `{AHEAD[:12]}`, then this pull request", body)
        self.assertNotIn("removes it too", body)

    def test_an_unreadable_group_still_comments(self):
        class Broken(QueueApi):
            def compare(self, base, head):
                raise ca.ds.SwapError("HTTP 502")
        body = ca.plan_alert(Broken(), 9, "o/r").queue_note[1]
        self.assertIn("- merge group: main, then this pull request", body)

    def test_a_rebuilt_entry_gets_no_comment(self):
        """An entry ahead failed and the queue rebuilt this one: its old run
        failing says nothing about it, and it is not removed."""
        for entry in ({"headCommit": {"oid": "d" * 40}}, {"headCommit": None}):
            api = QueueApi(state={"isInMergeQueue": True, "mergeQueueEntry": entry})
            plan = ca.plan_alert(api, 9, "o/r")
            self.assertEqual((plan.queue_note, plan.requeue), (None, None))
            self.assertIn("this run is superseded", ca.render(plan))
            ca.apply(api, plan, 9)
            self.assertEqual(api.written, [])

    def test_an_entry_being_removed_is_reported(self):
        api = QueueApi(state={"isInMergeQueue": True, "mergeQueueEntry": {"headCommit": {"oid": ENTRY}}})
        self.assertIn("so the queue removed it", ca.plan_alert(api, 9, "o/r").queue_note[1])

    def test_a_merged_pull_request_gets_no_comment(self):
        plan = ca.plan_alert(QueueApi(state={"merged": True, "state": "MERGED"}), 9, "o/r")
        self.assertIsNone(plan.queue_note)
        self.assertIn("#1302 is merged since", ca.render(plan))

    def test_an_unreadable_state_still_comments_without_retry(self):
        class Broken(QueueApi):
            def graphql(self, query, variables):
                raise ca.ds.SwapError("GitHub GraphQL: HTTP 502")
        job = {**JOB, "runner_name": "r1"}
        plan = ca.plan_alert(Broken(jobs=[job], logs={1: ""}, notes={1: LOST}), 9, "o/r")
        self.assertIn("so the queue removed it", plan.queue_note[1])
        self.assertIn("Add it to the queue again.", plan.queue_note[1])
        self.assertIsNone(plan.requeue)

    # NPU_LOG's failures: the issue each is open under on main, and its error.
    OPEN_ON_MAIN = (("api/test_reasoning [lfm2.5-tk:1.2b]", "raw marker '</think>' leaked"),
                    ("chat/answer [gpt-oss:20b]", "HttpError: HTTP 500"),
                    ("api/openai_api_test [qwen3.6-oga-hipep:27b]", "run_all.py killed: timed out"))

    def open_issues(self, errors=None):
        """Issues as issue_body() opens them: the signature's marker and the error's."""
        return [{"number": 70 + i, "body": ca.MARKER.format(ca.sig_id(sig))
                 + ca.ERROR_MARKER.format(ca.sig_id(ca.error_key((errors or {}).get(sig, err))))}
                for i, (sig, err) in enumerate(self.OPEN_ON_MAIN)]

    def test_failures_open_on_main_are_marked(self):
        issues = self.open_issues()
        plan = ca.plan_alert(QueueApi(issues=issues), 9, "o/r")
        self.assertIn("Every failure is open on main already (#70, #71, #72)", plan.queue_note[1])
        self.assertIn("CI alert adds it to the queue again (once for this head)", plan.queue_note[1])
        self.assertEqual(plan.requeue, (1302, PR_HEAD))
        plan = ca.plan_alert(QueueApi(issues=issues[:1]), 9, "o/r")
        self.assertIn("some failures are open on main already (#70)", plan.queue_note[1])
        self.assertIsNone(plan.requeue)

    def test_open_on_main_needs_the_same_error(self):
        """The case is open on main, but with another error: this pull
        request may have broken it, so it is its own failure."""
        issues = self.open_issues({"chat/answer [gpt-oss:20b]": "HttpError: HTTP 404: model not found"})
        plan = ca.plan_alert(QueueApi(issues=issues), 9, "o/r")
        self.assertIn("some failures are open on main already (#70, #72)", plan.queue_note[1])
        self.assertIn("Fix the failure", plan.queue_note[1])
        self.assertIsNone(plan.requeue)

    def test_issue_body_names_its_errors(self):
        fs = ca.parse_log("Test Linux XRT portable", NPU_LOG)
        body = ca.issue_body("chat/answer [gpt-oss:20b]", fs, ca.Context(run=run_dict()))
        self.assertEqual(ca.issue_errors({"body": body}), {ca.sig_id(f.error) for f in fs})
        self.assertEqual(ca.MARKER_RE.search(body).group(1), ca.sig_id("chat/answer [gpt-oss:20b]"))
        # An issue opened before the markers: the errors of its table's details.
        legacy = ca.MARKER.format(ca.sig_id("x")) + "\n\n" + ca.failure_table(fs)
        self.assertEqual(ca.issue_errors({"body": legacy}), {ca.sig_id(f.error) for f in fs})

    def test_a_marker_less_issue_matches_its_cut_cell(self):
        """An issue opened before ERROR_MARKERs: its table cell is the
        detail cut to 200 characters, whose key differs from the full
        detail's (#1381, #1401). The failure still counts as open on main."""
        detail = "HttpError: HTTP 500: " + "9" * 190 + " model not found"
        log = TS + f"  FAIL chat/answer [gpt-oss:20b] (40.7s): {detail}"
        fs = ca.parse_log(JOB["name"], log)
        legacy = ca.MARKER.format(ca.sig_id("chat/answer [gpt-oss:20b]")) + "\n\n" + ca.failure_table(fs)
        self.assertNotIn(ca.sig_id(fs[0].error), ca.issue_errors({"body": legacy}))
        plan = ca.plan_alert(QueueApi(logs={1: log}, issues=[{"number": 1381, "body": legacy}]), 9, "o/r")
        self.assertIn("Every failure is open on main already (#1381)", plan.queue_note[1])
        self.assertEqual(plan.requeue, (1302, PR_HEAD))
        # With markers, only the full detail's key counts.
        marked = legacy + ca.ERROR_MARKER.format(ca.sig_id(ca.error_key("HttpError: HTTP 404")))
        plan = ca.plan_alert(QueueApi(logs={1: log}, issues=[{"number": 1381, "body": marked}]), 9, "o/r")
        self.assertIn("Fix the failure", plan.queue_note[1])
        self.assertIsNone(plan.requeue)

    def test_summary_restating_a_lost_runner_still_requeues(self):
        """summary's Gate and verdict fails with every failed run; beside a
        lost runner it is not this pull request's failure."""
        job = {**JOB, "runner_name": "xsjstrnuc101"}
        plan = ca.plan_alert(QueueApi(jobs=[job, SUMMARY], logs={1: "", 2: SUMMARY_LOG}, notes={1: LOST}),
                             9, "o/r")
        body = plan.queue_note[1]
        self.assertIn("Only runners were lost", body)
        self.assertNotIn("summary", body)
        self.assertEqual(plan.requeue, (1302, PR_HEAD))

    def test_summary_restatements(self):
        """Gate and verdict's line, old and new wording, and CI checks' line
        restate other jobs' failures; any other error is summary's own."""
        def outcome(*errors):
            return ca.JobOutcome("summary", 2, "u", False, errors=list(errors))
        gate_old = "a package failed to build or its tests failed"
        gate_new = gate_old + ", or ci-checks did not pass (see the CI checks step)"
        checks = "ci-checks did not pass (failure): the CI unit tests or the internal-reference ... see that job"
        for errors in ((gate_old,), (gate_new,), (checks,), (gate_new, checks)):
            with self.subTest(errors=errors):
                self.assertTrue(ca.restates_others(outcome(*errors)))
        self.assertFalse(ca.restates_others(outcome(gate_new, "devkit-stage did not pass (failure)")))
        self.assertFalse(ca.restates_others(ca.JobOutcome("ci-checks", 3, "u", False, errors=[checks])))

    def test_drop_summary_restatements(self):
        """Every event: a red ci-checks is one alert, under ci-checks. A
        cancelled one (not among the failed jobs) keeps summary's line as its
        own failure, so the cause is still named."""
        checks_line = "ci-checks did not pass (failure): the CI unit tests ... see that job"
        summary = ca.JobOutcome("summary", 2, "u", False, errors=[checks_line])
        ci_checks = ca.JobOutcome("ci-checks", 3, "u", False, errors=["x"])
        self.assertEqual([j.name for j in ca.drop_summary_restatements([summary, ci_checks])], ["ci-checks"])
        cancelled = "ci-checks did not pass (cancelled): the CI unit tests ... see that job"
        summary = ca.JobOutcome("summary", 2, "u", False,
                                errors=["a package failed to build or its tests failed", cancelled])
        other = ca.JobOutcome("Test Linux XRT portable", 4, "u", False, errors=["y"])
        kept = ca.drop_summary_restatements([summary, other])
        self.assertEqual([j.name for j in kept], ["summary", "Test Linux XRT portable"])
        self.assertIn("ci-checks did not pass (cancelled)", kept[0].failures[0].case)
        # summary alone is the failure
        alone = ca.JobOutcome("summary", 2, "u", False, errors=[checks_line])
        self.assertEqual(ca.drop_summary_restatements([alone]), [alone])

    def test_lines_that_name_a_job_restate_only_its_failure(self):
        """summary's lines naming another job (ca.SUMMARY_NAMED) restate
        only when that job is among the failed ones: npu-gate's for a fork's
        entry, and changes' twice (Dev-kit checks, and CI checks for the
        ci-checks a queue entry skips when changes failed)."""
        lines = {"npu-gate": "npu-gate did not succeed (on a merge queue entry its log says why, e.g. a fork's "
                             "pull request)",
                 "changes": "changes did not succeed, so the dev-kit and build jobs were skipped",
                 "ci-checks-skip": "ci-checks did not run: the changes job failed on this merge queue entry, "
                                   "which ends its run there (see changes)",
                 "ci-checks": "ci-checks did not pass (failure): the CI unit tests ... see that job"}
        for key, line in lines.items():
            named = {"ci-checks-skip": "changes"}.get(key, key)
            with self.subTest(line=key):
                self.assertTrue(ca.is_restatement(line, frozenset({named, "summary"})))
                self.assertFalse(ca.is_restatement(line, frozenset({"summary", "Test Linux XRT portable"})))
        self.assertFalse(ca.is_restatement(lines["ci-checks-skip"], frozenset({"ci-checks"})))

    def fork_entry_jobs(self, fork: bool = True) -> tuple:
        """A merge_group run whose changes job failed (at the fork step for
        a fork's entry, whose npu-gate failed too): the jobs and logs as
        Build and Test's steps print them."""
        changes = {"id": 3, "name": "changes", "conclusion": "failure", "html_url": "https://x/job/3",
                   "steps": [{"name": "Refuse a fork's queue entry" if fork else "Detect changes",
                              "conclusion": "failure"}]}
        gate = {"id": 4, "name": "npu-gate", "conclusion": "failure", "html_url": "https://x/job/4",
                "steps": [{"name": "Check whether the run is trusted", "conclusion": "failure"}]}
        fork_line = ("pull request #1302 is from a fork (someone/r): the merge queue runs no fork's code on the "
                     "NPU runners, as nobody approves its last push. A maintainer takes it through a branch of "
                     "this repository (push its commits to a branch here, open a pull request from that branch "
                     "and queue that one instead)")
        logs = {3: TS + "##[error]" + (fork_line + "; do not add it to the queue again." if fork else
                                       "detect-changes failed"),
                4: TS + "##[error]" + fork_line + ".",
                2: "\n".join(TS + "##[error]" + line for line in (
                    ("npu-gate did not succeed (on a merge queue entry its log says why, e.g. a fork's pull request)"
                     if fork else "a package failed to build or its tests failed, or ci-checks did not pass (see "
                                  "the CI checks step)"),
                    "Process completed with exit code 1.",
                    "ci-checks did not run: the changes job failed on this merge queue entry, which ends its run "
                    "there (see changes: a fork's entry fails at \"Refuse a fork's queue entry\")",
                    "Process completed with exit code 1.",
                    "changes did not succeed, so the dev-kit and build jobs were skipped",
                    "Process completed with exit code 1."))}
        return ([changes, gate, SUMMARY] if fork else [changes, SUMMARY]), logs

    def test_a_fork_s_entry_is_told_to_come_through_a_branch(self):
        """#1523 and #1622 were added back after "Fix the failure and add
        the pull request to the queue again": a fork's entry can never pass."""
        jobs, logs = self.fork_entry_jobs()
        api = QueueApi(state={"isCrossRepository": True}, jobs=jobs, logs=logs)
        plan = ca.plan_alert(api, 9, "o/r")
        body = plan.queue_note[1]
        self.assertIn(ca.FORK_VERDICT, body)
        self.assertIn("take it through a branch of this repository", body.lower())
        self.assertIn("do not add this one again", body)
        for said in ("Fix the failure", "Add it to the queue again", "add it to the queue again", "| summary |"):
            self.assertNotIn(said, body)
        self.assertIn("| changes | `job/Refuse a fork's queue entry: pull request ## is from a fork", body)
        self.assertIn("| npu-gate |", body)
        self.assertIsNone(plan.requeue)
        # Whatever failed, a fork's entry gets the same word: lost runners
        # do not bring it back either.
        job = {**JOB, "runner_name": "r1"}
        plan = ca.plan_alert(QueueApi(state={"isCrossRepository": True}, jobs=[job], logs={1: ""},
                                      notes={1: LOST}), 9, "o/r")
        self.assertIn(ca.FORK_VERDICT, plan.queue_note[1])
        self.assertNotIn("Only runners were lost", plan.queue_note[1])
        self.assertIsNone(plan.requeue)
        self.assertIn("#1302 is not added to the queue again: it is a fork's", ca.render(plan))

    def test_an_entry_whose_changes_failed_names_changes_alone(self):
        """A branch of this repository: summary's lines restate changes'
        failure (and the gate's line any failure), so only changes is in
        the table, and the usual verdict stands."""
        jobs, logs = self.fork_entry_jobs(fork=False)
        body = ca.plan_alert(QueueApi(jobs=jobs, logs=logs), 9, "o/r").queue_note[1]
        self.assertIn("| changes | `job/Detect changes: detect-changes failed`", body)
        self.assertNotIn("| summary |", body)
        self.assertIn("Fix the failure", body)
        self.assertNotIn(ca.FORK_VERDICT, body)

    def test_a_lost_changes_or_npu_gate_runner_requeues(self):
        """summary's lines that name changes or npu-gate (SUMMARY_NAMED)
        restate that job's failure, so an entry of this repository whose
        changes or npu-gate job only lost its runner reads as one that
        lost runners only: it goes back into the queue once per head,
        with no summary row. (Before CI_MQ_FAST_DROP's change summary's
        own lines named it, and the entry got "Fix the failure".)"""
        changes_lines = ("a package failed to build or its tests failed, or ci-checks did not pass (see the CI "
                         "checks step)",
                         "ci-checks did not run: the changes job failed on this merge queue entry, which ends its "
                         "run there (see changes: a fork's entry fails at \"Refuse a fork's queue entry\")",
                         "changes did not succeed, so the dev-kit and build jobs were skipped")
        gate_lines = ("npu-gate did not succeed (on a merge queue entry its log says why, e.g. a fork's pull "
                      "request)",)
        for name, lines in (("changes", changes_lines), ("npu-gate", gate_lines)):
            with self.subTest(job=name):
                lost = {"id": 3, "name": name, "conclusion": "failure", "html_url": "https://x/job/3",
                        "runner_name": "GitHub Actions 7"}
                log = "\n".join(TS + f"##[error]{line}\n" + TS + "##[error]Process completed with exit code 1."
                                for line in lines)
                plan = ca.plan_alert(QueueApi(jobs=[lost, SUMMARY], logs={3: "", 2: log}, notes={3: LOST}),
                                     9, "o/r")
                body = plan.queue_note[1]
                self.assertIn("Only runners were lost", body)
                self.assertIn(f"- infra: `{name}` lost its runner", body)
                self.assertNotIn("| summary |", body)
                self.assertNotIn("Fix the failure", body)
                self.assertEqual(plan.requeue, (1302, PR_HEAD))

    def test_restatements_are_lines_summary_prints(self):
        """Each line ci_alert.py reads as summary restating another job
        (SUMMARY_RESTATEMENT, SUMMARY_NAMED) is an ::error:: line of Build
        and Test's summary job, and each job it names is a job there: one
        side reworded alone would bring summary's row back into the queue
        comments and main's alerts, as a failure of its own."""
        wf = (Path(__file__).resolve().parents[2] / "workflows" / "build-and-test.yml").read_text(encoding="utf-8")
        summary = wf.split("\n  summary:\n", 1)[1]
        jobs = set(re.findall(r"(?m)^  ([\w-]+):\n", wf.split("\njobs:\n", 1)[1]))
        for prefix in (ca.SUMMARY_RESTATEMENT, *(prefix for prefix, _ in ca.SUMMARY_NAMED)):
            with self.subTest(line=prefix):
                self.assertIn(f'echo "::error::{prefix}', summary)
        for _, name in ca.SUMMARY_NAMED:
            with self.subTest(job=name):
                self.assertIn(name, jobs)

    def test_summary_restating_known_failures_still_requeues(self):
        plan = ca.plan_alert(QueueApi(jobs=[JOB, SUMMARY], logs={1: NPU_LOG, 2: SUMMARY_LOG},
                                      issues=self.open_issues()), 9, "o/r")
        self.assertIn("Every failure is open on main already (#70, #71, #72)", plan.queue_note[1])
        self.assertNotIn("| summary |", plan.queue_note[1])
        self.assertEqual(plan.requeue, (1302, PR_HEAD))

    def test_summary_with_its_own_error_beside_a_lost_runner_is_the_failure(self):
        """summary's own errors (Dev-kit checks, after Gate and verdict's
        restatement) are not a lost runner's: no "Only runners were lost",
        no retry, and the table names summary's own error."""
        job = {**JOB, "runner_name": "xsjstrnuc101"}
        own = ("src/lib or src/xclbins changed by hand (not by a verified swap commit): see the changes job's "
               "\"Check the prebuilt binaries come from CI\" step",
               "src/ lacks binaries the dev kit assigns or builds (npu_x.xclbin) and this run staged none: "
               "add the dev-kit source that builds them, or drop their entries",
               "devkit-stage did not pass (failure): the dev-kit files were not staged, so the product builds "
               "and their NPU tests did not run")
        for error in own:
            with self.subTest(error[:30]):
                log = "\n".join(TS + line for line in [
                    "##[error]a package failed to build or its tests failed",
                    "##[error]Process completed with exit code 1.",
                    f"##[error]{error}",
                    "##[error]Process completed with exit code 1.",
                ])
                plan = ca.plan_alert(QueueApi(jobs=[job, SUMMARY], logs={1: "", 2: log}, notes={1: LOST}),
                                     9, "o/r")
                body = plan.queue_note[1]
                self.assertNotIn("Only runners were lost", body)
                self.assertIn("Fix the failure", body)
                self.assertIn("| summary |", body)
                self.assertIn(error[:40], body)
                self.assertNotIn("a package failed to build", body)
                self.assertIsNone(plan.requeue)

    def test_summary_with_only_its_own_error_keeps_its_failure(self):
        """summary failed on its own check only (no restatement) beside a
        lost runner: it is kept as parse_log read it."""
        job = {**JOB, "runner_name": "r1"}
        log = TS + "##[error]devkit-static did not pass"
        plan = ca.plan_alert(QueueApi(jobs=[job, SUMMARY], logs={1: "", 2: log}, notes={1: LOST}), 9, "o/r")
        self.assertIn("devkit-static did not pass", plan.queue_note[1])
        self.assertNotIn("Only runners were lost", plan.queue_note[1])
        self.assertIsNone(plan.requeue)

    def test_summary_alone_is_the_failure(self):
        """Only summary failed (its gate, say): that is the entry's failure."""
        plan = ca.plan_alert(QueueApi(jobs=[SUMMARY], logs={2: SUMMARY_LOG}), 9, "o/r")
        self.assertIn("Fix the failure", plan.queue_note[1])
        self.assertIn("| summary |", plan.queue_note[1])
        self.assertIsNone(plan.requeue)

    def test_a_head_moved_since_the_run_is_not_requeued(self):
        job = {**JOB, "runner_name": "r1"}
        for name, runs in (("pushed after the run", pr_runs(created=AFTER)),
                           ("pushed in the run's second", pr_runs(created=queue_run()["created_at"])),
                           ("pushed back to it after the run", {PR_HEAD: pr_runs(created=BEFORE)[PR_HEAD]
                                                                + pr_runs(created=AFTER)[PR_HEAD]}),
                           ("no pull_request run on it", {})):
            with self.subTest(name):
                plan = ca.plan_alert(QueueApi(jobs=[job], logs={1: ""}, notes={1: LOST}, runs_for_sha=runs),
                                     9, "o/r")
                self.assertIsNone(plan.requeue)
                self.assertIn("Add it to the queue again.", plan.queue_note[1])
                self.assertNotIn("queue-retry", plan.queue_note[1])
                self.assertIn("#1302 is not added to the queue again", ca.render(plan))

    def test_a_cascade_open_on_main_is_marked(self):
        issues = [{"number": 1405, "body": ca.MARKER.format(ca.sig_id(CASCADE))}]
        body = ca.plan_alert(QueueApi(logs={1: cascade_log()}, issues=issues), 9, "o/r").queue_note[1]
        self.assertIn("some failures are open on main already (#1405)", body)

    def test_lost_runners_put_it_back_in_the_queue_once(self):
        job = {**JOB, "runner_name": "xsjstrnuc101"}
        plan = ca.plan_alert(QueueApi(jobs=[job], logs={1: ""}, notes={1: LOST}), 9, "o/r")
        self.assertFalse(plan.rerun)
        self.assertEqual(plan.issues, [])
        body = plan.queue_note[1]
        self.assertIn("Only runners were lost", body)
        self.assertIn("`xsjstrnuc101`", body)
        self.assertEqual(plan.requeue, (1302, PR_HEAD))
        self.assertIn(ca.QUEUE_RETRY.format(PR_HEAD), body)
        self.assertIn(f"would add #1302 at {PR_HEAD} to the merge queue again", ca.render(plan))
        # Once per head: the marker of an earlier retry stops a second one.
        api = QueueApi(jobs=[job], logs={1: ""}, notes={1: LOST}, comments=[{"body": body}])
        plan = ca.plan_alert(api, 9, "o/r")
        self.assertIsNone(plan.requeue)
        self.assertNotIn("queue-retry", plan.queue_note[1])
        self.assertIn("Add it to the queue again.", plan.queue_note[1])
        self.assertIn("went back into the queue at", ca.render(plan))
        # A new head the queue had may be retried again.
        api = QueueApi(state={"headRefOid": "e" * 40}, jobs=[job], logs={1: ""}, notes={1: LOST},
                       comments=[{"body": body}], runs_for_sha=pr_runs("e" * 40))
        self.assertEqual(ca.plan_alert(api, 9, "o/r").requeue, (1302, "e" * 40))

    def test_forks_and_closed_pull_requests_are_not_retried(self):
        job = {**JOB, "runner_name": "r1"}
        for state, why in (({"isCrossRepository": True}, "a fork's"), ({"state": "CLOSED"}, "it is closed"),
                           ({"headRefOid": None}, "head is unknown")):
            plan = ca.plan_alert(QueueApi(state=state, jobs=[job], logs={1: ""}, notes={1: LOST}), 9, "o/r")
            self.assertIsNone(plan.requeue, state)
            self.assertIn(why, ca.render(plan))

    def test_own_failures_and_jobless_runs_are_not_retried(self):
        self.assertIsNone(ca.plan_alert(QueueApi(), 9, "o/r").requeue)
        plan = ca.plan_alert(QueueApi(jobs=[]), 9, "o/r")
        self.assertIsNone(plan.requeue)
        self.assertIn("no failed job", plan.queue_note[1])

    def test_passed_or_foreign_entries_report_nothing(self):
        for run in (queue_run("success"), queue_run("cancelled"),
                    {**queue_run(), "head_branch": "gh-readonly-queue/release/pr-1-" + AHEAD},
                    {**queue_run(), "head_branch": "main"},
                    {**queue_run(), "head_repository": {"full_name": "fork/r"}}):
            plan = ca.plan_alert(QueueApi(run=run), 9, "o/r")
            self.assertIsNone(plan.queue_note, run)
            self.assertTrue(plan.notes)

    def test_apply_comments_on_the_removed_pull_request(self):
        api = QueueApi()
        ca.apply(api, ca.plan_alert(api, 9, "o/r"), 9)
        self.assertEqual([(w[0], w[1]) for w in api.written], [("comment", 1302)])

    def test_the_retry_reaches_the_workflow_only_when_written(self):
        import contextlib
        import io
        import os
        import tempfile
        job = {**JOB, "runner_name": "r1"}
        api = QueueApi(jobs=[job], logs={1: ""}, notes={1: LOST})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.write_text("")
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": str(out), "GH_TOKEN": "t"}), \
                    mock.patch.object(ca, "Api", return_value=api), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ca.main(["--repo", "o/r", "--run", "9", "--github-output", "--dry-run"]), 0)
                self.assertEqual(out.read_text(), "")
                self.assertEqual(ca.main(["--repo", "o/r", "--run", "9", "--github-output"]), 0)
            self.assertEqual(out.read_text(), f"requeue_pr=1302\nrequeue_head={PR_HEAD}\n")
        self.assertEqual([(w[0], w[1]) for w in api.written], [("comment", 1302)])


class BypassTests(unittest.TestCase):
    # A merge_group run with the push's SHA (m...) as its head, run 31.
    QUEUED = {"id": 31, "event": "merge_group", "head_sha": "m" * 40, "conclusion": "success",
              "head_commit": {"tree_id": "t" * 40}}
    PASSED = [{"id": 5, "name": "summary", "conclusion": "success"},
              {"id": 6, "name": "Test Windows XRT", "conclusion": "success"}]
    WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"

    def api(self, **kw):
        kw.setdefault("run", push_run())
        kw.setdefault("jobs", [])
        kw.setdefault("logs", {})
        kw.setdefault("run_jobs", {"31": self.PASSED})
        api = RecordingApi(**kw)
        api.rules = [{"type": "pull_request"}, QUEUE_RULE]
        return api

    def test_no_queue_rule_checks_nothing(self):
        for rules in ([], [{"type": "pull_request"}, {"type": "deletion"}]):
            api = self.api()
            api.rules = rules
            plan = ca.plan_alert(api, 9, "o/r")
            self.assertEqual(plan.bypass, "")
            self.assertIn("main requires no merge queue: no bypass check", ca.render(plan))
            ca.apply(api, plan, 9)
            self.assertEqual(api.written, [])

    def test_a_push_no_queue_run_tested_is_a_bypass(self):
        plan = ca.plan_alert(self.api(), 9, "o/r")
        self.assertIn(f"`{'m' * 12}` `Bump version`", plan.bypass)
        self.assertIn("author: `Some One`, pushed by `admin1`", plan.bypass)
        self.assertIn("would open or comment on the issue \"push to main bypassed the merge queue\"",
                      ca.render(plan))

    def test_a_bypassed_pull_request_is_named(self):
        api = self.api(pulls={"m" * 40: [{"number": 1400, "title": "t", "merged_at": "x"}]})
        self.assertIn("#1400 `t`, merged outside the queue", ca.plan_alert(api, 9, "o/r").bypass)

    def test_queue_merges_are_no_bypass(self):
        """The one rule: a merge_group run with exactly the push's SHA whose
        summary job concluded success, whatever the whole run concluded (a
        job summary does not judge may have failed)."""
        for queued in (self.QUEUED, {**self.QUEUED, "conclusion": "failure"}):
            plan = ca.plan_alert(self.api(runs=[queued]), 9, "o/r")
            self.assertEqual(plan.bypass, "", queued)
            self.assertIn("came through the merge queue", ca.render(plan))
        # A failed run on the SHA before a passed one (a re-queue).
        plan = ca.plan_alert(self.api(runs=[{**self.QUEUED, "id": 30}, self.QUEUED],
                                      run_jobs={"30": [{"name": "summary", "conclusion": "failure"}],
                                                "31": self.PASSED}), 9, "o/r")
        self.assertEqual(plan.bypass, "")

    def test_only_a_passed_summary_on_the_exact_sha_counts(self):
        for name, runs, run_jobs in (
                ("summary failed", [self.QUEUED],
                 {"31": [{"name": "summary", "conclusion": "failure"}, self.PASSED[1]]}),
                ("summary skipped or cancelled", [self.QUEUED],
                 {"31": [{"name": "summary", "conclusion": "cancelled"}]}),
                ("no summary job", [self.QUEUED], {"31": [self.PASSED[1]]}),
                ("another SHA, the same tree", [{**self.QUEUED, "head_sha": "z" * 40}], {"31": self.PASSED})):
            with self.subTest(name):
                plan = ca.plan_alert(self.api(runs=runs, run_jobs=run_jobs), 9, "o/r")
                self.assertIn("has a summary job that concluded success", plan.bypass)

    def test_the_rule_reads_the_runs_of_the_sha(self):
        api = self.api(runs=[self.QUEUED])
        asked = []
        runs = api.runs
        api.runs = lambda params, limit=100: asked.append(params) or runs(params, limit)
        self.assertTrue(ca.queue_tested(api, "m" * 40))
        self.assertIn({"event": "merge_group", "head_sha": "m" * 40}, asked)
        self.assertFalse(ca.queue_tested(api, ""))

    def test_a_failed_bypass_push_gets_both(self):
        plan = ca.plan_alert(self.api(run=push_run(conclusion="failure"), jobs=[JOB], logs={1: NPU_LOG}), 9, "o/r")
        self.assertTrue(plan.bypass)
        self.assertTrue(plan.issues)

    def test_a_failed_check_still_reports_the_failures(self):
        """A rules or runs lookup that fails is a note: the push's own
        failure issues are still opened."""
        for attr in ("branch_rules", "runs"):
            api = self.api(run=push_run(conclusion="failure"), jobs=[JOB], logs={1: NPU_LOG})
            runs = api.runs

            def broken(*a, **kw):
                if attr == "runs" and a[0].get("event") != "merge_group":
                    return runs(*a, **kw)  # the failure report's own lookups
                raise ca.ds.SwapError("GitHub API: HTTP 502")
            setattr(api, attr, broken)
            with mock.patch.object(ca.time, "sleep"):
                plan = ca.plan_alert(api, 9, "o/r")
            self.assertEqual(plan.bypass, "", attr)
            self.assertTrue(plan.issues, attr)
            self.assertIn("the bypass check failed", ca.render(plan))

    def test_only_the_first_attempt_and_only_pushes(self):
        self.assertEqual(ca.plan_alert(self.api(run=push_run(attempt=2)), 9, "o/r").bypass, "")
        self.assertEqual(ca.plan_alert(self.api(run={**push_run(), "event": "schedule"}), 9, "o/r").bypass, "")

    def test_one_issue_then_comments(self):
        import contextlib
        import io
        api = self.api()
        with contextlib.redirect_stdout(io.StringIO()):
            ca.apply(api, ca.plan_alert(api, 9, "o/r"), 9)
        self.assertEqual([w[0] for w in api.written], ["label", "issue"])
        _, title, body, labels = api.written[1]
        self.assertEqual((title, labels), (ca.BYPASS_TITLE, [ca.BYPASS_LABEL[0]]))
        self.assertTrue(body.startswith(ca.BYPASS_MARKER))
        api = self.api(issues=[{"number": 9001, "body": f"{ca.BYPASS_MARKER}\nx"}, {"number": 3, "body": "other"}])
        ca.apply(api, ca.plan_alert(api, 9, "o/r"), 9)
        self.assertEqual([(w[0], w[1]) for w in api.written], [("label", ca.BYPASS_LABEL[0]), ("comment", 9001)])

    def test_the_issue_says_what_to_check(self):
        """The issue body carries the steps for each push itself; what they
        quote is build-and-test.yml's (the provenance step, its warning,
        summary's Carried push step, any tier they ask a dispatch for), and
        every file it names exists."""
        body = ca.bypass_issue_body("- commit: x")
        self.assertIn("\n\n- commit: x\n\n", body)
        for n, step in enumerate(ca.BYPASS_STEPS, 1):
            self.assertIn(f"\n{n}. {step}", body)
        self.assertTrue(body.endswith("\n4. Close this issue once every push in it is accounted for."))
        wf = self.WORKFLOWS.joinpath("build-and-test.yml").read_text(encoding="utf-8")
        self.assertIn("\n      - name: Merge queue provenance\n", wf)
        self.assertIn("::warning title=Merge queue bypass::merge queue bypass: ", wf)
        # Step 2's carried push: summary's notice step of that name.
        self.assertIn('summary\'s "Carried push" notice', ca.BYPASS_STEPS[1])
        summary = wf.split("\n  summary:\n", 1)[1]
        self.assertIn("\n      - name: Carried push\n", summary)
        tiers = re.search(r"(?m)^  workflow_dispatch:\n    inputs:\n      tier:\n(?:        .*\n)*?"
                          r"        options: \[(.*)\]$", wf)
        for tier in re.findall(r"-f tier=([\w-]+)", body):
            self.assertIn(tier, [t.strip() for t in tiers.group(1).split(",")])
        for path in re.findall(r"\.github/[\w./-]+", body):
            self.assertTrue(self.WORKFLOWS.parents[1].joinpath(path).is_file(), path)
        for name in re.findall(r"[\w-]+\.yml", body):
            self.assertTrue(self.WORKFLOWS.joinpath(name).is_file(), name)

    def test_the_full_tier_step_follows_the_workflow_env(self):
        """Step 2 sends the reader to a full-tier run on main exactly while
        a push with CI_MQ_LIVE "true" runs the pr tier narrowed: the
        workflow env CI_MQ_LIVE the npu-test action passes on, which does
        narrow a pull request's."""
        wf = self.WORKFLOWS.joinpath("build-and-test.yml").read_text(encoding="utf-8")
        source = re.search(r"(?m)^env:\n  CI_MQ_LIVE: \$\{\{ (.*) \}\}$", wf).group(1)

        def live(event):
            return gh_eval(source, {"vars": {"CI_MQ_LIVE": "true"}, "github": {"event_name": event}})
        self.assertIs(live("pull_request"), True)
        narrowed = live("push")
        self.assertEqual("CI_MQ_LIVE" in ca.BYPASS_STEPS[1], narrowed)
        self.assertEqual("-f tier=full" in ca.BYPASS_STEPS[1], narrowed)

    def test_the_queue_step_follows_mq_sweep(self):
        """Step 3 says what mq_sweep.py's docstring does: main moving under
        the queue (a bypass merge) has GitHub rebuild the entries in it, so
        a merge goes through the queue while it holds any."""
        import mq_sweep
        doc = " ".join(mq_sweep.__doc__.split())
        self.assertIn("When main moves under the queue (a bypass merge), or an entry ahead fails or leaves, GitHub "
                      "rebuilds the entries behind it", doc)
        step = ca.BYPASS_STEPS[2]
        self.assertTrue(step.startswith("While the merge queue holds entries, merge through it: "), step)
        self.assertIn("the queue rebuilds them all", step)
        self.assertIn(".github/script/ci/mq_sweep.py", step)


# ── GitHub expressions, enough of them for the workflows' if: conditions ─────

_TOKEN = re.compile(r"\s*(?:(?P<str>'(?:[^']|'')*')|(?P<num>\d+)|(?P<op>==|!=|&&|\|\||[!(),])"
                    r"|(?P<name>[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)*))")


def gh_eval(expr: str, ctx: dict):
    """Evaluates a GitHub Actions expression: literals, context paths,
    ==, !=, !, &&, ||, parentheses, contains, startsWith and fromJSON. As
    GitHub does: a missing property is null, strings compare without case,
    && and || give one of their operands."""
    tokens, pos = [], 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read {expr[pos:pos + 30]!r}")
        pos = m.end()
        kind = m.lastgroup
        tokens.append((kind, m.group(kind)))
    tokens.append(("end", ""))
    at = [0]

    def peek():
        return tokens[at[0]]

    def take(value=None):
        tok = tokens[at[0]]
        if value is not None and tok[1] != value:
            raise ValueError(f"expected {value!r}, got {tok[1]!r}")
        at[0] += 1
        return tok

    def loose(v):
        return v.lower() if isinstance(v, str) else v

    def truthy(v):
        return v not in (None, False, 0, "")

    def primary():
        kind, value = take()
        if kind == "str":
            return value[1:-1].replace("''", "'")
        if kind == "num":
            return int(value)
        if value == "(":
            v = disjunction()
            take(")")
            return v
        if value == "!":
            return not truthy(primary())
        if kind == "name":
            if value in ("true", "false", "null"):
                return {"true": True, "false": False, "null": None}[value]
            if peek()[1] == "(":
                take("(")
                args = [disjunction()]
                while peek()[1] == ",":
                    take(",")
                    args.append(disjunction())
                take(")")
                if value == "fromJSON":
                    return json.loads(args[0])
                if value == "contains":
                    hay, needle = args
                    if isinstance(hay, list):
                        return any(loose(x) == loose(needle) for x in hay)
                    return str(loose(needle)) in str(loose(hay))
                if value == "startsWith":
                    return str(args[0] or "").lower().startswith(str(args[1] or "").lower())
                raise ValueError(f"function {value}")
            node = ctx
            for part in value.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            return node
        raise ValueError(f"unexpected {value!r}")

    def comparison():
        left = primary()
        while peek()[1] in ("==", "!="):
            op = take()[1]
            right = primary()
            same = loose(left) == loose(right)
            left = same if op == "==" else not same
        return left

    def conjunction():
        left = comparison()
        while peek()[1] == "&&":
            take()
            right = comparison()
            left = right if truthy(left) else left
        return left

    def disjunction():
        left = conjunction()
        while peek()[1] == "||":
            take()
            right = conjunction()
            left = left if truthy(left) else right
        return left

    value = disjunction()
    take("")
    return truthy(value)


def job_if(text: str, job: str) -> str:
    """A job's if: (a folded >- block or one line) from a workflow's text."""
    block = re.search(rf"(?m)^  {re.escape(job)}:\n((?:    .*\n|\n)*)", text).group(1)
    m = re.search(r"(?m)^    if: >-\n((?:      .*\n)+)", block)
    if m:
        return " ".join(line.strip() for line in m.group(1).splitlines())
    return re.search(r"(?m)^    if: (.+)$", block).group(1)


# ci-alert.yml's alert job before the merge queue (main at e6413511).
ALERT_IF_BEFORE = (
    "github.event_name == 'workflow_dispatch'"
    " || (github.event.workflow_run.conclusion == 'failure'"
    " && github.event.workflow_run.head_branch == 'main'"
    " && github.event.workflow_run.head_repository.full_name == github.repository"
    " && contains(fromJSON('[\"push\", \"schedule\"]'), github.event.workflow_run.event)"
    " && (github.event.workflow_run.run_attempt == 1"
    " || github.event.workflow_run.triggering_actor.login != 'github-actions[bot]'))")


def alert_events():
    """Every event shape ci-alert.yml can see, with CI_MQ_LIVE unset,
    false and true."""
    for live in (None, "false", "true"):
        yield {"github": {"event_name": "workflow_dispatch", "repository": "o/r", "event": {}},
               "vars": {"CI_MQ_LIVE": live} if live else {}}
        for event in ("push", "schedule", "pull_request", "merge_group", "workflow_dispatch", "workflow_call",
                      "pull_request_review"):
            for branch in ("main", "feature", "gh-readonly-queue/main/pr-1302-" + AHEAD,
                           "gh-readonly-queue/release/pr-1-" + AHEAD):
                for conclusion in ("success", "failure", "cancelled"):
                    for attempt in (1, 2):
                        for actor in ("github-actions[bot]", "someone"):
                            for head_repo in ("o/r", "fork/r"):
                                yield {"github": {"event_name": "workflow_run", "repository": "o/r", "event": {
                                    "workflow_run": {"event": event, "head_branch": branch,
                                                     "conclusion": conclusion, "run_attempt": attempt,
                                                     "triggering_actor": {"login": actor},
                                                     "head_repository": {"full_name": head_repo}}}},
                                       "vars": {"CI_MQ_LIVE": live} if live else {}}


class WorkflowTests(unittest.TestCase):
    """ci-alert.yml's conditions, evaluated for every event shape."""

    text = (Path(__file__).resolve().parents[2] / "workflows" / "ci-alert.yml").read_text(encoding="utf-8")

    def test_the_evaluator(self):
        ctx = {"a": {"b": "Main", "n": 1}, "vars": {}}
        for expr, want in (("a.b == 'main'", True), ("a.n == 1 && a.b != 'x'", True), ("a.x == ''", False),
                           ("vars.X == 'true'", False), ("!(a.n == 1) || a.b == 'feature'", False),
                           ("contains(fromJSON('[\"main\", \"x\"]'), a.b)", True),
                           ("startsWith(a.b, 'ma') && (a.n == 2 || a.n == 1)", True)):
            self.assertEqual(gh_eval(expr, ctx), want, expr)
        with self.assertRaises(ValueError):
            gh_eval("a.b === 'x'", ctx)

    def test_before_the_queue_only_push_runs_of_main_are_added(self):
        """Every event the job ran on before still runs it, and the one
        new case with no merge_group run is a push run of main, first
        attempt: ci_alert.py only reads main's rules there, and writes
        nothing while they require no queue (BypassTests). CI_MQ_LIVE
        changes nothing."""
        new = job_if(self.text, "alert")
        for ctx in alert_events():
            run = ctx["github"]["event"].get("workflow_run") or {}
            before = gh_eval(ALERT_IF_BEFORE, ctx)
            after = gh_eval(new, ctx)
            queue = (run.get("event") == "merge_group" and run.get("conclusion") == "failure"
                     and run.get("head_branch", "").startswith("gh-readonly-queue/main/")
                     and run["head_repository"]["full_name"] == "o/r")
            push = (run.get("event") == "push" and run.get("head_branch") == "main"
                    and run["head_repository"]["full_name"] == "o/r" and run.get("run_attempt") == 1)
            self.assertEqual(after, before or queue or push, ctx)
            if before:
                self.assertTrue(after, ctx)

    def test_the_variable_is_not_read(self):
        self.assertNotIn("CI_MQ_LIVE", self.text)

    def test_requeue_runs_only_on_the_alert_output(self):
        self.assertEqual(job_if(self.text, "requeue"), "needs.alert.outputs.requeue_pr != ''")
        for out, want in (("", False), ("1302", True)):
            self.assertEqual(gh_eval(job_if(self.text, "requeue"),
                                     {"needs": {"alert": {"outputs": {"requeue_pr": out}}}}), want)
        job = self.text.split("\n  requeue:\n", 1)[1]
        self.assertIn("environment: devkit-auto-swap", job)
        self.assertIn('devkit_auto_swap.py enqueue --repo "${GITHUB_REPOSITORY}" --pr "${PR}"', job)
        self.assertIn('--head "${HEAD}"', job)
        self.assertIn("GH_TOKEN: ${{ steps.app.outputs.token }}", job)
        alert = self.text.split("\n  alert:\n", 1)[1].split("\n  requeue:\n", 1)[0]
        self.assertNotIn("secrets.", alert)
        self.assertIn("--github-output", alert)
        self.assertIn("requeue_pr: ${{ steps.alert.outputs.requeue_pr }}", alert)


if __name__ == "__main__":
    unittest.main()
