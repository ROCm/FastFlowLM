"""Client checks with in-memory fixtures only; no HTTP server or model."""
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPResponse, IncompleteRead
from io import BytesIO, StringIO
import json
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import test_adaptive_moe as adaptive


TAG = "test-adaptive-moe:local"
CHAT_ID = "chatcmpl-test-json"
STREAM_ID = "chatcmpl-test-sse"
DONE = b"data: [DONE]\n\n"


def reply(choice, *, chunk=False, model=TAG, response_id=None):
    return {
        "id": (STREAM_ID if chunk else CHAT_ID) if response_id is None else response_id,
        "object": "chat.completion.chunk" if chunk else "chat.completion",
        "model": model,
        "choices": [{"index": 0, **choice}],
    }


def completion(text=" 43. ", finish="stop", **identity):
    return reply({"message": {"role": "assistant", "content": text}, "finish_reason": finish},
                 **identity)


def event(payload):
    if not isinstance(payload, bytes):
        payload = json.dumps(payload).encode("utf-8")
    return b"data: " + payload + b"\n\n"


def chunk(delta, finish=None, **identity):
    return event(reply({"delta": delta, "finish_reason": finish}, chunk=True, **identity))


START = chunk({"role": "assistant", "content": "5"})
TEXT = chunk({"content": "1"})
STOP = chunk({"content": None}, "stop")


class ChatWireTests(unittest.TestCase):
    def test_complete_json_and_stream(self):
        self.assertEqual(adaptive.read_chat_json(completion(), TAG), (CHAT_ID, " 43. "))
        for wire in (START + TEXT + STOP + DONE,
                     (START + TEXT + STOP + DONE).replace(b"\n", b"\r\n")):
            with self.subTest(wire=wire):
                self.assertEqual(adaptive.read_chat_sse(BytesIO(wire), TAG), (STREAM_ID, "51"))

    def test_json_rejects_wrong_identity_empty_text_and_errors(self):
        for body, why in (
            (completion(model="other:local"), "model"),
            (completion(response_id="chatcmpl-"), "completion id"),
            (dict(completion(), object="text_completion"), "object"),
            (dict(completion(), choices=[]), "one choice"),
            (reply({"index": False}), "index"),
            (reply({"message": {"role": "user", "content": "43"}, "finish_reason": "stop"}), "assistant"),
            (reply({"message": {"role": "assistant", "content": "43", "tool_calls": [{}]},
                    "finish_reason": "stop"}), "plain text"),
            (completion("  "), "non-empty"),
            (completion(finish="length"), "truncated"),
            (completion(finish="tool_calls"), "finish_reason"),
            (dict(completion(), error={"message": "prefill failed"}), "prefill failed"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                adaptive.read_chat_json(body, TAG)

    def test_sse_rejects_incomplete_or_extra_frames(self):
        for wire, why in (
            (START + STOP, r"without \[DONE\]"),
            (START + STOP + DONE[:-2], "truncated SSE line"),
            (START + STOP + DONE[:-1], "truncated SSE event"),
            (START + DONE, "before finish_reason"),
            (START + chunk({}, "length") + DONE, "truncated"),
            (START + STOP + STOP + DONE, "after finish_reason"),
            (START + STOP + DONE + TEXT, r"after \[DONE\]"),
            (START + STOP + DONE + DONE, r"after \[DONE\]"),
            (START + event(b"{") + STOP + DONE, "Expecting"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                adaptive.read_chat_sse(BytesIO(wire), TAG)

    def test_sse_rejects_wrong_identity_nontext_and_late_error(self):
        for wire, why in (
            (START + chunk({}, "stop", model="other:local") + DONE, "model"),
            (START + chunk({}, "stop", response_id=CHAT_ID) + DONE, "completion id changed"),
            (chunk({"role": "user", "content": "51"}) + STOP + DONE, "assistant role"),
            (START + chunk({"tool_calls": [{}]}) + STOP + DONE, "plain text"),
            (START + chunk({"content": 1}) + STOP + DONE, "string SSE content"),
            (chunk({"role": "assistant", "content": "  "}) + STOP + DONE, "non-empty"),
            (START + event({"error": {"message": "decode failed"}}) + DONE, "decode failed"),
            (START + STOP + event({"error": {"message": "cleanup failed"}}) + DONE, "cleanup failed"),
        ):
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                adaptive.read_chat_sse(BytesIO(wire), TAG)

    def test_two_turns_send_the_received_history_and_grade_each_answer(self):
        request = mock.Mock(side_effect=[completion(), (STREAM_ID, "\n51")])
        adaptive.live_chat(request, TAG)
        first, followup = request.call_args_list
        self.assertEqual(first.args[0], "/v1/chat/completions")
        self.assertEqual(followup.args[0], first.args[0])
        body, next_body = first.args[1], followup.args[1]
        self.assertIs(body["stream"], False)
        self.assertIs(next_body["stream"], True)
        for payload in (body, next_body):
            self.assertEqual((payload["model"], payload["backend"]), (TAG, "adaptive-moe"))
            self.assertIs(payload["think"], False)
        self.assertEqual(followup.kwargs, {"sse": True})
        self.assertEqual(next_body["messages"][:-1],
                         body["messages"] + [{"role": "assistant", "content": " 43. "}])
        self.assertEqual(next_body["messages"][-1]["role"], "user")

    def test_echo_wrong_answers_and_reused_id_are_not_success(self):
        for first, second, why, calls in (
            (completion("What is 17 plus 26?"), (STREAM_ID, "51"), "integer 43", 1),
            (completion(), (STREAM_ID, " 43. "), "integer 51", 2),
            (completion(), (CHAT_ID, "51"), "reused completion id", 2),
        ):
            with self.subTest(why=why):
                request = mock.Mock(side_effect=[first, second])
                with self.assertRaisesRegex(ValueError, why):
                    adaptive.live_chat(request, TAG)
                self.assertEqual(request.call_count, calls)


def http_response(body, headers, status="200 OK"):
    wire = f"HTTP/1.1 {status}\r\n{headers}\r\n\r\n".encode("ascii") + body
    response = HTTPResponse(SimpleNamespace(makefile=lambda _: BytesIO(wire)))
    response.begin()
    return response


class ChatHttpTests(unittest.TestCase):
    def test_selects_status_and_content_type_before_decoding(self):
        body = b'{"error":{"message":"refused"}}'
        headers = f"Content-Type: application/json\r\nContent-Length: {len(body)}"
        path = "/v1/chat/completions"
        with http_response(body, headers, "400 Bad Request") as response:
            self.assertEqual(adaptive.read_http_reply(response, path, 400), json.loads(body))
        with http_response(body, headers, "503 Service Unavailable") as response:
            with self.assertRaisesRegex(ValueError, "HTTP 503"):
                adaptive.read_http_reply(response, path, 200, sse_model=TAG)
        with http_response(body, headers) as response:
            with self.assertRaisesRegex(ValueError, "expected an SSE response"):
                adaptive.read_http_reply(response, path, 200, sse_model=TAG)

    def test_detects_http_truncation_even_after_complete_done_frame(self):
        path = "/v1/chat/completions"
        body = START + TEXT + STOP + DONE
        chunked = b"".join(f"{len(part):x}\r\n".encode() + part + b"\r\n"
                           for part in (body[:20], body[20:]))
        headers = "Content-Type: text/event-stream\r\nTransfer-Encoding: chunked"
        with http_response(chunked + b"0\r\n\r\n", headers) as response:
            self.assertEqual(adaptive.read_http_reply(response, path, 200, sse_model=TAG),
                             (STREAM_ID, "51"))
        with http_response(chunked, headers) as response, self.assertRaises(IncompleteRead):
            adaptive.read_http_reply(response, path, 200, sse_model=TAG)
        headers = f"Content-Type: text/event-stream\r\nContent-Length: {len(body) + 1}"
        with http_response(body, headers) as response, self.assertRaises(IncompleteRead):
            adaptive.read_http_reply(response, path, 200, sse_model=TAG)


class ChatCliTests(unittest.TestCase):
    def test_two_turn_cli_round_trip_without_a_socket(self):
        def as_json(data):
            body = json.dumps(data).encode()
            return http_response(body, f"Content-Type: application/json\r\nContent-Length: {len(body)}")

        def catalog(tag):
            return as_json({"data": [{"id": tag, "backend": "adaptive-moe", "device": "gpu",
                                      "context_length": 2048, "capabilities": ["completion"],
                                      "supported_parameters": [], "architecture": {
                                          "input_modalities": ["text"], "output_modalities": ["text"]}}]})

        argv = ["check", "--endpoint", "http://unused.invalid/", "--live-chat"]
        body = START + TEXT + STOP + DONE
        for last_tag in (TAG, "other-adaptive-moe:local"):
            stream = http_response(body, f"Content-Type: text/event-stream\r\nContent-Length: {len(body)}")
            replies = [catalog(TAG), as_json(completion()), stream, catalog(last_tag)]
            with self.subTest(last_tag=last_tag), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(adaptive.urllib.request, "urlopen", side_effect=replies) as opener, \
                    redirect_stdout(StringIO()):
                if last_tag == TAG:
                    adaptive.main()
                else:
                    with self.assertRaisesRegex(ValueError, "changed the loaded model"):
                        adaptive.main()
                requests = [call.args[0] for call in opener.call_args_list]
                self.assertEqual([(r.get_method(), r.selector) for r in requests], [
                    ("GET", "/v1/models"), ("POST", "/v1/chat/completions"),
                    ("POST", "/v1/chat/completions"), ("GET", "/v1/models")])
                self.assertEqual(json.loads(requests[2].data)["messages"][1],
                                 {"role": "assistant", "content": " 43. "})

    def test_live_chat_help_and_gate_do_not_open_a_url(self):
        for argv, status, message in (
            (["--help"], 0, "--live-chat"),
            ([], 2, "--endpoint"),
            (["--live-chat"], 2, "--endpoint"),
            (["--endpoint", "http://unused.invalid", "--inventory-only", "--live-chat"],
             2, "not allowed with argument"),
        ):
            with self.subTest(argv=argv), mock.patch.object(sys, "argv", ["check", *argv]), \
                    mock.patch.object(adaptive.urllib.request, "urlopen") as opener, \
                    redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
                with self.assertRaises(SystemExit) as exit_info:
                    adaptive.main()
                opener.assert_not_called()
                self.assertEqual(exit_info.exception.code, status)
                self.assertIn(message, out.getvalue() + err.getvalue())

    def test_existing_modes_keep_inventory_and_refusal_dispatch(self):
        for flags, refusal_count in (([], 1), (["--inventory-only"], 0)):
            argv = ["check", "--endpoint", "http://unused.invalid", *flags]
            with self.subTest(flags=flags), mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(adaptive.urllib.request, "urlopen") as opener, \
                    mock.patch.object(adaptive, "inventory", return_value=TAG) as inventory, \
                    mock.patch.object(adaptive, "refusals") as refusals, \
                    mock.patch.object(adaptive, "live_chat", create=True) as live_chat, \
                    redirect_stdout(StringIO()):
                adaptive.main()
                opener.assert_not_called()
                inventory.assert_called_once()
                self.assertEqual(refusals.call_count, refusal_count)
                live_chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
