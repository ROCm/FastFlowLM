# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Exercise real tool-calling turns against an already running FLM server.

Example: python qwen4_moe_tool_agent.py --base-url http://127.0.0.1:8080 \
    --source-dir ../detail/qwen4_moe_npu --output agent-result.json
The server must report qwen4-lowmem:35b-a3b installed before chat is attempted.
Use --self-test for offline checks. --require-cache-hit checks for a reported
prefix-slot match, not whether the slot came from this conversation.
This does not start a server or assert numerical parity between engine builds.
"""

import argparse
import json
from pathlib import Path
import re
import urllib.request

MODEL = "qwen4-lowmem:35b-a3b"
INVENTORY = "/v1/models?installed=true"
CHAT = "/v1/chat/completions"
TURNS = (
    ("qwen4_moe_forward.cpp", "Q4M_GPU_MOE",
     "Use search_source to find {text} in {path}. Then use read_source to inspect around initialization. "
     "In two short sentences, explain how GPU MoE is enabled and disabled, citing lines."),
    ("qwen4_moe_gpu_moe.cpp", "Q4M_FAKE_GPU_MOE_FAIL_AT",
     "Now inspect failure injection: use search_source on {path} for {text}, then read the relevant lines. "
     "In two short sentences, explain what the failure hook does, citing lines."),
)
ALLOWED = sorted(path for path, _, _ in TURNS)
TOOLS = [
    {"type": "function", "function": {
        "name": "search_source", "description": "Find literal text in a Qwen4 source file and return line numbers.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "enum": ALLOWED},
            "text": {"type": "string"}}, "required": ["path", "text"]}}},
    {"type": "function", "function": {
        "name": "read_source", "description": "Read numbered lines from a Qwen4 source file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "enum": ALLOWED},
            "start": {"type": "integer", "minimum": 1},
            "count": {"type": "integer", "minimum": 1, "maximum": 200}},
            "required": ["path", "start", "count"]}}},
]
CITATION = re.compile(
    r"\b(?:(?P<file>[\w.-]+\.\w+)[:#]L?|lines?\s*[:#]?\s*`?\s*L?|L(?=\d))"
    r"(?P<start>[0-9]{1,9})\b(?:\s*(?:[-–—]|\bto\b)\s*L?(?P<end>[0-9]{1,9})\b)?",
    re.IGNORECASE,
)
TOOL_MARKER = re.compile(
    r"<\s*/?\s*(?:tools?|tool_calls?|tool_responses?|function|parameter)\b"
    r"|<\|(?:tool\w*|im_start|im_end)\|>|\[/?TOOL_(?:CALLS|RESULTS)\]", re.IGNORECASE,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def cites_read_lines(content, path, read_lines):
    for citation in CITATION.finditer(content):
        if citation["file"] not in (None, path):
            continue
        start = int(citation["start"])
        end = int(citation["end"] or start)
        if 0 <= end - start < len(read_lines) and all(n in read_lines for n in range(start, end + 1)):
            return True
    return False


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(url, path, timeout, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + path, data=data,
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def check_installed(fetch):
    try:
        inventory = fetch(INVENTORY)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"cannot verify installation via {INVENTORY}: {exc}; no chat request sent") from exc
    rows = inventory.get("data") if isinstance(inventory, dict) else None
    require(isinstance(rows, list) and all(isinstance(row, dict) and isinstance(row.get("id"), str)
            and row.get("installed") is True for row in rows),
            f"unsupported or invalid {INVENTORY} response; no chat request sent")
    require(any(row["id"] == MODEL for row in rows),
            f"{MODEL} is not reported installed by {INVENTORY}; no chat request sent")


def prefix_slot_hit(usage):
    cache = usage.get("flm_prefix_cache")
    if not isinstance(cache, dict) or cache.get("lookup") != "hit":
        return False
    matched = cache.get("matched_tokens")
    return type(matched) is int and matched > 0


def run_agent(sources, fetch, require_cache_hit=False, log=print):
    check_installed(fetch)
    messages = [{"role": "system", "content": "You are a coding assistant. Use the supplied tools to inspect evidence before answering. Do not invent source code. Give the final answer in at most two short sentences."}]
    records, calls_seen, tool_ids = [], [], set()
    for turn, (path, text, prompt) in enumerate(TURNS, 1):
        lines = sources[path]
        hits, read_lines = set(), set()
        read_a_hit = False
        messages.append({"role": "user", "content": prompt.format(path=path, text=text)})
        for step in range(1, 7):
            where = f"turn {turn} step {step}"
            reply = fetch(CHAT, {"model": MODEL, "messages": messages, "tools": TOOLS,
                                 "stream": False, "temperature": 0, "top_k": 1,
                                 "reasoning_effort": "none", "max_tokens": 256})
            require(reply.get("model") == MODEL, f"{where}: wrong reply model {reply.get('model')!r}")
            choice = reply["choices"][0]
            message = choice["message"]
            require(message.get("role") == "assistant", f"{where}: expected an assistant reply")
            usage = reply.get("usage", {})
            cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            finish = choice.get("finish_reason")
            records.append({"turn": turn, "step": step, "model": reply["model"], "usage": usage,
                            "finish_reason": finish, "message": message})
            messages.append(message)
            calls = message.get("tool_calls")
            require(calls is None or isinstance(calls, list), f"{where}: expected a tool_calls list")
            if not calls:
                content = message.get("content")
                require(finish == "stop", f"{where}: incomplete final answer ({finish!r})")
                require(isinstance(content, str) and content.strip(), f"{where}: missing final answer text")
                require(not TOOL_MARKER.search(content), f"{where}: final answer contains a tool marker")
                require(read_a_hit, f"{where}: no read_source in a later response covered a search hit")
                require(cites_read_lines(content, path, read_lines),
                        f"{where}: final answer does not cite lines read from {path}")
                log(f"turn {turn}: final answer ({len(content)} chars), cached={cached}")
                break
            require(finish == "tool_calls", f"{where}: expected finish_reason='tool_calls', got {finish!r}")
            prior_hits = hits.copy()  # Calls in this reply cannot have seen results from each other.
            for call in calls:
                call_id = call.get("id")
                require(isinstance(call_id, str) and call_id.strip(), f"{where}: empty or invalid tool ID")
                require(call_id not in tool_ids, f"{where}: duplicate tool ID {call_id!r}")
                tool_ids.add(call_id)
                require(call.get("type") == "function", f"{where}: expected a function tool call")
                function = call["function"]
                name = function["name"]
                raw = function.get("arguments", "{}")
                tool_args = json.loads(raw) if isinstance(raw, str) else raw
                require(isinstance(tool_args, dict), f"{where}: invalid {name} arguments: {tool_args!r}")
                require(tool_args.get("path") == path,
                        f"{where}: {name} must use {path}, got {tool_args.get('path')!r}")
                if name == "search_source":
                    require(tool_args.get("text") == text, f"{where}: search_source must search for {text!r}")
                    rows = [(i, line) for i, line in enumerate(lines, 1) if text in line][:30]
                    require(rows, f"{where}: no search_source matches for {text!r} in {path}")
                    hits.update(i for i, _ in rows)
                elif name == "read_source":
                    start, count = tool_args.get("start"), tool_args.get("count")
                    require(type(start) is int and type(count) is int and start >= 1 and 1 <= count <= 200,
                            f"{where}: invalid read_source line range")
                    rows = list(enumerate(lines[start - 1:start - 1 + count], start))
                    require(any(line.strip() for _, line in rows), f"{where}: read_source returned no nonblank lines")
                    read_lines.update(i for i, _ in rows)
                    read_a_hit |= any(i in prior_hits for i, _ in rows)
                else:
                    raise RuntimeError(f"{where}: unknown tool {name!r}")
                result = "\n".join(f"{path}:{i}: {line}" for i, line in rows)
                calls_seen.append({"turn": turn, "name": name, "arguments": tool_args,
                                   "id": call_id, "result_lines": len(rows)})
                log(f"turn {turn}: executed {name}({tool_args}) -> {len(result)} chars, cached={cached}")
                messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
        else:
            raise RuntimeError(f"turn {turn} exceeded six model steps")
    if require_cache_hit:
        require(any(prefix_slot_hit(r["usage"]) for r in records[1:]),
                "no reported FLM prefix-slot hit with positive matched_tokens after the first chat request")
    return {"calls": calls_seen, "requests": records}


def check_output(path):
    require(not (path.exists() or path.is_symlink()), f"refusing to overwrite output: {path}")


def write_output(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    except FileExistsError as exc:
        raise RuntimeError(f"refusing to overwrite output: {path}") from exc


def self_test():
    import io
    import unittest
    from unittest.mock import patch
    from urllib.error import HTTPError

    forward, gpu = ALLOWED
    installed = {"data": [{"id": MODEL, "installed": True}]}

    def tool(call_id, name, path, **arguments):
        return {"type": "function", "id": call_id, "function": {
            "name": name, "arguments": json.dumps({"path": path, **arguments})}}

    def reply(*calls, content=None, usage=None):
        message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = list(calls)
        return {"model": MODEL, "usage": usage or {}, "choices": [
            {"message": message, "finish_reason": "tool_calls" if calls else "stop"}]}

    class ContractTests(unittest.TestCase):
        def setUp(self):
            self.sources = {forward: ["// init", "if (Q4M_GPU_MOE)", "return;", "  ", "// later"],
                            gpu: ["// init", "Q4M_FAKE_GPU_MOE_FAIL_AT", "return;", "// later"]}
            self.replies = [
                reply(tool("a", "search_source", forward, text="Q4M_GPU_MOE")),
                reply(tool("b", "read_source", forward, start=2, count=2),
                      usage={"flm_prefix_cache": {"lookup": "hit", "matched_tokens": 3}}),
                reply(content="Initialization is conditional (lines 2–3)."),
                reply(tool("c", "search_source", gpu, text="Q4M_FAKE_GPU_MOE_FAIL_AT")),
                reply(tool("d", "read_source", gpu, start=4, count=1),
                      tool("e", "read_source", gpu, start=1, count=2)),
                reply(content=f"The failure is injected at `{gpu}:2`."),
            ]
            self.received = []

        def run_transcript(self, require_cache_hit=False, inventory=installed):
            self.received.clear()
            replies = iter(self.replies)

            def fetch(path, body=None):
                self.received.append((path, body and list(body["messages"])))
                if path == INVENTORY:
                    if isinstance(inventory, Exception):
                        raise inventory
                    return inventory
                self.assertEqual(path, CHAT)
                self.assertEqual(body["model"], MODEL)
                return next(replies)

            return run_agent(self.sources, fetch, require_cache_hit, log=lambda _: None)

        def test_real_rows_and_extra_read_pass(self):
            report = self.run_transcript(require_cache_hit=True)
            self.assertEqual([path for path, _ in self.received], [INVENTORY] + [CHAT] * 6)
            self.assertEqual([call["id"] for call in report["calls"]], ["a", "b", "c", "d", "e"])
            self.assertEqual(self.received[2][1][-1], {"role": "tool", "tool_call_id": "a",
                                                     "content": f"{forward}:2: if (Q4M_GPU_MOE)"})
            self.assertEqual(self.received[-1][1][-1]["content"],
                             f"{gpu}:1: // init\n{gpu}:2: Q4M_FAKE_GPU_MOE_FAIL_AT")

        def test_tool_validation(self):
            for index, bad_call, error in [
                (0, tool("a", "search_source", gpu, text="Q4M_GPU_MOE"), "must use"),
                (0, tool("a", "search_source", forward, text="GPU_MOE"), "must search for"),
                (1, tool("b", "read_source", gpu, start=2, count=2), "must use"),
                (1, tool("b", "read_source", forward, start=80, count=1), "no nonblank lines"),
                (1, tool("b", "read_source", forward, start=4, count=1), "no nonblank lines"),
                (1, tool("b", "read_source", forward, start=1, count=1), "covered a search hit"),
                (1, tool("  ", "read_source", forward, start=2, count=2), "invalid tool ID"),
                (1, tool(None, "read_source", forward, start=2, count=2), "invalid tool ID"),
                (3, tool("a", "search_source", gpu, text="Q4M_FAKE_GPU_MOE_FAIL_AT"), "duplicate tool ID"),
            ]:
                with self.subTest(call=bad_call), self.assertRaisesRegex(RuntimeError, error):
                    self.setUp()
                    self.replies[index] = reply(bad_call)
                    self.run_transcript()

        def test_search_must_return_a_hit(self):
            self.sources[forward][1] = "// marker removed"
            with self.assertRaisesRegex(RuntimeError, "no search_source matches"):
                self.run_transcript()

        def test_same_response_read_does_not_count(self):
            search, read = (r["choices"][0]["message"]["tool_calls"][0] for r in self.replies[:2])
            self.replies[:2] = [reply(search, read)]
            with self.assertRaisesRegex(RuntimeError, "later response"):
                self.run_transcript()

        def test_model_and_finish_reasons(self):
            for index, key, value, error in [(0, "finish_reason", "stop", "expected finish_reason"),
                                              (2, "finish_reason", "length", "incomplete final answer"),
                                              (5, "model", "other-model", "wrong reply model"),
                                              (4, "model", None, "wrong reply model")]:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(RuntimeError, error):
                    self.setUp()
                    target = self.replies[index] if key == "model" else self.replies[index]["choices"][0]
                    target[key] = value
                    self.run_transcript()

        def test_final_citations_and_markers(self):
            for content, error in [("I counted 2 events.", "does not cite"),
                                   ("See lines 4–5.", "does not cite"),
                                   ("See lines 2–500.", "does not cite"),
                                   (f"See {gpu}:2.", "does not cite"),
                                   ("See line 2. </tool_call>", "tool marker"),
                                   ("See line 2. <function=read_source>", "tool marker")]:
                with self.subTest(content=content), self.assertRaisesRegex(RuntimeError, error):
                    self.replies[2] = reply(content=content)
                    self.run_transcript()

        def test_cache_requires_later_flm_slot_hit(self):
            for lookup, matched in [("hit", None), ("hit", 0), ("hit", True), ("miss", 99)]:
                with self.subTest(lookup=lookup, matched=matched):
                    self.replies[0]["usage"] = {"flm_prefix_cache": {"lookup": "hit", "matched_tokens": 4}}
                    self.replies[1]["usage"] = {"prompt_tokens_details": {"cached_tokens": 10},
                                                 "flm_prefix_cache": {"lookup": lookup, "matched_tokens": matched}}
                    with self.assertRaisesRegex(RuntimeError, "no reported FLM prefix-slot hit"):
                        self.run_transcript(require_cache_hit=True)

        def test_unverified_model_never_sends_chat(self):
            for inventory in [{"data": []}, {"data": [{"id": MODEL}]},
                              {"data": [{"id": MODEL, "installed": False}]},
                              HTTPError(INVENTORY, 404, "Not Found", None, None)]:
                with self.subTest(inventory=inventory):
                    with self.assertRaisesRegex(RuntimeError, r"/v1/models\?installed=true:?.*no chat request sent"):
                        self.run_transcript(inventory=inventory)
                    self.assertEqual(self.received, [(INVENTORY, None)])

        def test_request_uses_no_automatic_proxy(self):
            with patch.object(urllib.request, "getproxies", side_effect=AssertionError("automatic proxy lookup")), \
                 patch.object(urllib.request.OpenerDirector, "open", return_value=io.BytesIO(b"{}")) as send:
                self.assertEqual(request("http://unused.invalid/", INVENTORY, 1), {})
                req = send.call_args.args[0]
                self.assertEqual((req.get_method(), req.full_url), ("GET", "http://unused.invalid" + INVENTORY))

        def test_output_checks_existing_and_racing_files(self):
            path = Path(__file__)
            with self.assertRaisesRegex(RuntimeError, "refusing to overwrite output"):
                check_output(path)
            with patch.object(Path, "open", side_effect=FileExistsError) as open_file:
                with self.assertRaisesRegex(RuntimeError, "refusing to overwrite output"):
                    write_output(path, {})
                open_file.assert_called_once_with("x", encoding="utf-8")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url")
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--output", type=Path, help="write a new JSON report (never overwrite)")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--require-cache-hit", action="store_true",
                   help="require a reported FLM prefix-slot hit after the first chat request")
    p.add_argument("--self-test", action="store_true", help="run offline contract tests and exit")
    args = p.parse_args()
    if args.self_test:
        raise SystemExit(0 if self_test() else 1)
    if not args.base_url or args.source_dir is None or args.output is None:
        p.error("live runs require --base-url, --source-dir and --output")
    try:
        check_output(args.output)
        sources = {name: (args.source_dir / name).read_text(encoding="utf-8").splitlines() for name in ALLOWED}

        def fetch(path, body=None):
            return request(args.base_url, path, args.timeout, body)

        result = run_agent(sources, fetch, args.require_cache_hit, lambda text: print(text, flush=True))
        write_output(args.output, result)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, IndexError) as exc:
        p.exit(1, f"FAIL: {exc}\n")
    print(f"PASS: {len(result['calls'])} real tool calls over {len(result['requests'])} model requests; results: {args.output}")


if __name__ == "__main__":
    main()
