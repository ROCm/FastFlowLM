import http.client
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/test/qwen4_context"))
import qwen4_context as bench
import retrieval_diagnostics as diag
sys.path.pop(0)


class StrictEvaluation(unittest.TestCase):
    def test_strict_shape_and_values(self):
        expected = ["123456", "987654"]
        for text, kind, scores in [
            ('["123456", "987654"]', "pass", [True, True]),
            ('["123456", "111111"]', "semantic_failure", [True, False]),
            ('["000000", "111111"]', "semantic_failure", [False, False]),
            ('[123456, "987654"]', "semantic_failure", [False, True]),
            ('["123456"]', "format_failure", [False, False]),
            ('["123456", "987654", "000000"]', "format_failure", [False, False]),
            ('{"key": "123456", "key": "987654"}', "format_failure", [False, False]),
        ]:
            with self.subTest(text=text):
                result = diag.evaluate(text, expected)
                self.assertEqual(result["classification"], kind)
                self.assertEqual(result["scores"], scores)

    def test_invalid_json_is_not_repaired(self):
        for text in ('["x",]', '["x"', '```json\n["x"]\n```', 'Reasoning: first find it\n["x"]', ''):
            with self.subTest(text=text):
                result = diag.evaluate(text, ["x"])
                self.assertEqual(result["classification"], "format_failure")
                self.assertEqual(result["scores"], [False])
                self.assertEqual(set(result["json_error"]), {"message", "offset", "line", "column"})


class ResponseEvidence(unittest.TestCase):
    request_bytes = b'{"messages":[{"role":"user","content":"synthetic only"}],"seed":41}'
    event = b'data: {"id":"A","choices":[{"index":0,"delta":{"content":"[bad"},"logprobs":{"content":[{"token":"["}]}}]}\n\n'

    ending = (b'data: {"id":"A","choices":[{"index":0,"finish_reason":"length"}]}\n\n'
              b'data: {"id":"A","choices":[],"usage":{"completion_tokens":1,"prompt_tokens":2,"total_tokens":3,'
              b'"prompt_tokens_details":{"cached_tokens":0}}}\n\ndata: [DONE]\n\n')

    def test_choice_integrity_and_invalid_scalars(self):
        a = {"index": 0, "delta": {"content": '["one",'}}
        b = {"index": 1, "delta": {"content": '"two"]'}}
        for frames in ([[a,b]], [[a],[b]], [[dict(a, finish_reason="stop")],[a]],
                       [[dict(a, delta={"content": "\ud800"})]]):
            raw = b"".join(("data: " + json.dumps({"id": "A", "choices": c}) + "\n\n").encode() for c in frames) + self.ending
            with self.subTest(frames=frames), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "case"
                def send(capture):
                    capture("body", raw)
                    return bench.read_stream(raw.splitlines(True), 0)
                with self.assertRaises(bench.Problem):
                    diag.collect(path, {}, ["one","two"], send)
                self.assertEqual((path / "response.body").read_bytes(), raw)
                self.assertNotEqual(json.loads((path / "diagnostics.json").read_text())["collection"], "complete")
                self.assertIsNotNone(diag.stream_evidence(raw.splitlines(True))[-1])

    def test_data_after_stream_termination(self):
        raw = self.event + self.ending + self.event
        with self.assertRaises(bench.Problem):
            bench.read_stream(raw.splitlines(True), 0)
        self.assertIsNotNone(diag.stream_evidence(raw.splitlines(True))[-1])

    def test_invalid_usage_and_evaluator_failure_persist_verdict(self):
        self.assertNotEqual(diag.disposition({"status": "malformed_response"}, "pass"), "pass")
        for malformed in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "case"
                body = self.event + self.ending.replace(b'"total_tokens":3', b'"total_tokens":null') if malformed else self.event + self.ending
                def send(capture):
                    capture("body", body)
                    return bench.read_stream(body.splitlines(True), 0)
                with patch.object(diag, "evaluate", side_effect=RuntimeError("fixture")), self.assertRaises(bench.Problem):
                    diag.collect(path, {}, ["x"], send)
                self.assertEqual((path / "response.body").read_bytes(), body)
                self.assertNotEqual(json.loads((path / "diagnostics.json").read_text())["collection"], "complete")

    def send(self, capture, stop=None):
        capture("request", self.request_bytes)
        capture("http", {"status": 200, "content_type": "text/event-stream"})
        capture("body", self.event)
        if stop == "transport":
            try:
                raise http.client.IncompleteRead(b"partial")
            except http.client.IncompleteRead as cause:
                raise bench.Problem("malformed_response", "incomplete HTTP") from cause
        if stop == "stream":
            return bench.read_stream([self.event], 0)
        capture("body", self.ending)
        return {"finish_reason": "length", "usage": {"completion_tokens": 1}}

    def test_writes_failed_answer_before_evaluating(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "case"
            evaluate = diag.evaluate

            def check_files(text, expected):
                self.assertEqual((path / "visible.txt").read_bytes(), b"[bad")
                self.assertEqual((path / "request.json").read_bytes(), self.request_bytes)
                self.assertEqual((path / "response.body").read_bytes(), self.event + self.ending)
                return evaluate(text, expected)

            with patch.object(diag, "evaluate", side_effect=check_files) as evaluator:
                result, evidence = diag.collect(path, {"rendered_prompt_tokens": 16256}, ["x"], self.send)
            evaluator.assert_called_once()
            self.assertEqual(result["finish_reason"], "length")
            self.assertEqual(evidence["evaluation"]["classification"], "format_failure")
            self.assertEqual(evidence["generated_tokens"], 1)
            self.assertEqual(evidence["api_token_evidence"][0]["logprobs"]["content"][0]["token"], "[")
            self.assertEqual(json.loads((path / "diagnostics.json").read_text()), evidence)

    def test_incomplete_stream_and_transport_preserve_partial_response(self):
        for stop, classification in [("stream", "incomplete_response"), ("transport", "transport_failure")]:
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "case"
                with self.assertRaises(bench.Problem):
                    diag.collect(path, {}, ["x"], lambda capture: self.send(capture, stop))
                self.assertEqual((path / "response.body").read_bytes(), self.event)
                self.assertEqual((path / "visible.txt").read_text(), "[bad")
                evidence = json.loads((path / "diagnostics.json").read_text())
                self.assertEqual(evidence["collection"], classification)
                self.assertIsNone(evidence["generated_tokens"])
                self.assertEqual(evidence["evaluation"]["scores"], [False])

    def test_contamination_is_independent_of_strict_score(self):
        for value, expected in [('[]', "format_failure"), ('["bad"]', "semantic_failure"), ('["x"]', "pass")]:
            self.assertEqual(diag.evaluate(value, ["x"])["classification"], expected)
            outcome = diag.disposition({"status": "ok", "memory_contamination": ["swap in"]}, expected)
            self.assertEqual(outcome, "environmentally_contaminated")
        self.assertEqual(diag.disposition({"status": "ok"}, "semantic_failure"), "semantic_failure")
        self.assertEqual(diag.disposition({"status": "timeout"}, "transport_failure"), "transport_failure")

    def test_unsupported_or_ambiguous_framing(self):
        length = b"Content-Length: 2\r\n"
        chunked = b"Transfer-Encoding: chunked\r\n"
        for headers, body in [(b"", b"{}"), (length * 2, b"{}"), (length + chunked, b"{}"),
                              (b"Transfer-Encoding: gzip\r\n", b"{}"), (chunked, b"2\r\n{}XX0\r\n\r\n"),
                              (chunked, b"2\r\n{\r"), (chunked, b"0\r\nContent-Length: 2\r\n\r\n"),
                              (chunked, b"0\r\nX-Check: xyz\n\n")]:
            source = io.BytesIO(b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n" + body)
            with self.subTest(headers=headers, body=body), self.assertRaises(http.client.HTTPException):
                _, fields = bench.response_head(source)
                list(bench.response_blocks(source, fields))

    def test_request_captures_partial_http_reads_and_json_errors(self):
        for content_type, status, short, expected, classification in [
            ("text/event-stream", 200, 1, self.event + b"partial", "transport_failure"),
            ("application/json", 500, 0, b'{"error":{"message":"server error"}}', "server_error"),
        ]:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                head = (f"HTTP/1.1 {status} Fixture\r\nContent-Type: {content_type}\r\n"
                        f"Content-Length: {len(expected) + short}\r\n\r\n").encode()
                server = SimpleNamespace(check=lambda: None, set_stage=lambda _: None, stage="prefill", timeout=1)
                path = Path(temp) / "case"
                with patch.object(bench.socket, "create_connection") as connect:
                    connection = connect.return_value.__enter__.return_value
                    connection.makefile.return_value = io.BytesIO(head + expected)
                    with self.assertRaises(bench.Problem):
                        diag.collect(path, {}, ["x"], lambda capture: bench.completion(
                            server, 5678, {"messages": []}, 41, 128, response_capture=capture))
                    connect.return_value.__exit__.assert_called_once()
                    transmitted = connection.sendall.call_args.args[0].split(b"\r\n\r\n", 1)[1]
                self.assertEqual((path / "response.body").read_bytes(), expected)
                self.assertEqual((path / "request.json").read_bytes(), transmitted)
                self.assertEqual(json.loads(transmitted)["max_tokens"], 128)
                evidence = json.loads((path / "diagnostics.json").read_text())
                self.assertEqual(evidence["collection"], classification)

    def test_synthetic_driver_retains_and_qualifies_the_case(self):
        case = bench.Case(1024, 992, 32, "cold", "prose", 0, "plain")
        encoder = SimpleNamespace(encode=lambda _: [42] * 992)
        fact = SimpleNamespace(key="sample", value="123456", depth=50, document_percent=50, rendered_token=500)
        server = SimpleNamespace(check=lambda: None, set_stage=lambda _: None, stage="prefill", timeout=1)
        actual = '["000000"]'
        usage = {"prompt_tokens": 992, "completion_tokens": 10, "total_tokens": 1002,
                 "prompt_tokens_details": {"cached_tokens": 0}, "max_kv_token_capacity": 1024}
        events = [{"choices": [{"index": 0, "delta": {"content": actual}, "finish_reason": "stop"}]}, {"usage": usage}]
        body = b"".join(f"data: {json.dumps(dict(event, id='A'))}\n\n".encode() for event in events) + b"data: [DONE]\n\n"
        response = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                    b"3\r\n" + body[:3] + b"\r\n%x\r\n" % len(body[3:]) + body[3:] + b"\r\n0\r\n\r\n")

        def fake_measure(server, port, tag, case, args, tokenize, row):
            text, ids = bench.exact_prompt(lambda x: x, tokenize, case.input_tokens, 41, case.workload)
            row.update(rendered_prompt_tokens=len(ids), rendered_id_sha256=bench.digest(ids), payload_sha256="test")
            result = bench.completion(server, port, bench.payload(tag, text), 41, case.budget)
            row.update(bench.assess(case, result, ""))

        def fake_case(args, case):
            row = dict(case.row(), configuration_sha256="test", memory_contamination=[])
            bench.measure(server, 1234, "test", case, args, encoder.encode, row)
            return row

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)

            def fake_main(_, *, experiment):
                self.assertEqual(experiment["progression"], "synthetic-associations-v3")
                selected, = bench.plan()
                row = bench.run_case(SimpleNamespace(out=out), selected)
                self.assertEqual(row["status"], "retrieval_incorrect")
                self.assertEqual(row["retrieval_disposition"], "semantic_failure")
                self.assertEqual(row["retrieval"][0]["correct"], False)
                self.assertEqual(row["retrieval_metrics"]["semantic_score"], 0)
                self.assertEqual(row["retrieval_metrics_v2"]["semantic_score"], 0)
                evidence = out / row["retrieval_diagnostics"]
                self.assertEqual((evidence / "visible.txt").read_text(), actual)
                self.assertEqual((evidence / "response.body").read_bytes(), body)
                self.assertEqual(json.loads((evidence / "qualification.json").read_text())["status"],
                                 "retrieval_incorrect")
                return 2

            with (patch.object(bench, "main", fake_main), patch.object(bench, "plan", return_value=[case]),
                  patch.object(bench, "measure", fake_measure), patch.object(bench, "run_case", fake_case),
                  patch.object(bench.socket, "create_connection") as connect):
                connect.return_value.__enter__.return_value.makefile.return_value = io.BytesIO(response)
                self.assertEqual(diag.run_synthetic(
                    ["--target-dir", "/fake", "--workload", "prose", "--no-boundaries"],
                    lambda *args: ("synthetic", [42] * 992, [fact]), lambda _: encoder), 2)
