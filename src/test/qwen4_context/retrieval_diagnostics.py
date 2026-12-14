"""Private diagnostics for explicitly selected synthetic retrieval requests."""

import hashlib
import http.client
import json
from dataclasses import replace
from pathlib import Path

import qwen4_context as harness
import retrieval_semantics as semantics
import retrieval_semantics_v2 as semantics_v2
from qwen4_context import Problem, sse_events


def evaluate(text, expected):
    """Score only an exact-length JSON array, without repairing the response."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        return {"classification": "format_failure", "parsed": None, "scores": [False] * len(expected),
                "shape_error": None, "json_error": {"message": error.msg, "offset": error.pos,
                "line": error.lineno, "column": error.colno}}
    valid = isinstance(parsed, list) and len(parsed) == len(expected)
    scores = [actual == want for actual, want in zip(parsed, expected)] if valid else [False] * len(expected)
    classification = ("pass" if all(scores) else "semantic_failure") if valid else "format_failure"
    return {"classification": classification, "parsed": parsed, "scores": scores, "json_error": None,
            "shape_error": None if valid else f"expected a JSON array with {len(expected)} elements"}


def stream_evidence(lines):
    chunks, token_evidence = [], []
    finish = usage = error = None
    try:
        for data in sse_events(lines):
            if data == "[DONE]":
                break
            event = json.loads(data)
            if not isinstance(event, dict):
                raise ValueError("SSE data must be a JSON object")
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content")
                if isinstance(content, str):
                    chunks.append(content)
                finish = choice.get("finish_reason") or finish
                for source in (choice, delta):
                    tokens = {key: source[key] for key in ("token_ids", "logprobs") if source.get(key) is not None}
                    if tokens:
                        token_evidence.append(tokens)
    except (ValueError, AttributeError, TypeError) as exc:
        error = str(exc)
    return "".join(chunks), token_evidence, finish, usage, error


def collection_failure(error, response_headers):
    if error is None:
        return "complete"
    if error.status == "timeout" or isinstance(error.__cause__, (OSError, http.client.HTTPException)):
        return "transport_failure"
    if (error.status == "malformed_response" and response_headers
            and response_headers["content_type"].startswith("text/event-stream")):
        return "incomplete_response"
    return error.status


def collect(directory, metadata, expected, send, *, facts=None):
    """Persist bytes before parsing, including data read before failed collection."""
    directory.mkdir(mode=0o700)
    write_json(directory / "case.json", {**metadata, "expected": expected, "expected_associations": facts})
    http = result = failure = None
    with (directory / "response.body").open("xb", buffering=0) as raw:
        def capture(event, value):
            nonlocal http
            if event == "request":
                (directory / "request.json").write_bytes(value)
            elif event == "http":
                http = value
            elif event == "body":
                raw.write(value)

        try:
            result = send(capture)
        except Problem as exc:
            failure = exc

    with (directory / "response.body").open("rb") as raw:
        visible, tokens, finish, usage, event_error = stream_evidence(raw)
    (directory / "visible.txt").write_bytes(visible.encode())
    if result is not None:
        finish, usage = result["finish_reason"], result["usage"]
    evidence = {"collection": collection_failure(failure, http), "http": http,
                "request_error": str(failure) if failure is not None else None,
                "request_error_cause": type(failure.__cause__).__name__
                if failure is not None and failure.__cause__ is not None else None,
                "sse_error": event_error,
                "visible_text_sha256": hashlib.sha256(visible.encode()).hexdigest() if visible else None,
                "finish_reason": finish, "generated_tokens": (usage or {}).get("completion_tokens"),
                "usage": usage, "api_token_evidence": tokens or None,
                "evaluation": evaluate(visible, expected)}
    if facts is not None:
        strict_score = sum(evidence["evaluation"]["scores"])
        evidence["retrieval_metrics"] = {**semantics.evaluate(visible, facts), "strict_score": strict_score}
        evidence["retrieval_metrics_v2"] = {**semantics_v2.evaluate(visible, facts), "strict_score": strict_score}
    write_json(directory / "diagnostics.json", evidence)
    if failure is not None:
        raise failure
    return result, evidence


def disposition(row, classification):
    if row.get("memory_contamination") or row["status"] in {"pressure", "insufficient_memory"}:
        return "environmentally_contaminated"
    if row["status"] == "timeout":
        return "transport_failure"
    return classification if row["status"] in {"ok", "retrieval_incorrect", "malformed_response"} else row["status"]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def run_synthetic(argv, build_prompt, tokenizer_from_file):
    """Run the existing local retrieval fixture; never retain generic benchmark prompts."""
    if "--no-boundaries" not in argv or "--warm" in argv or argv.count("--workload") != 1:
        raise ValueError("capture requires a single workload, cold only, without boundary cases")
    target = Path(argv[argv.index("--target-dir") + 1])
    encoder = tokenizer_from_file(str(target / "tokenizer.json"))
    plan, exact_prompt, measure, run_case = harness.plan, harness.exact_prompt, harness.measure, harness.run_case
    completion = harness.completion
    fixtures = {}

    def select(*args, **kwargs):
        return [replace(case, workload=f"retrieval-{41 + case.repetition}") for case in plan(*args, **kwargs)]

    def prompt(render, tokenize, tokens, _request_seed, workload):
        text, ids, facts = build_prompt(render, encoder.encode, tokens, int(workload.split("-")[-1]))
        if ids != tokenize(render(text)):
            raise Problem("count_mismatch", "retrieval positions differ from the verified tokenizer")
        fixtures[workload] = facts
        return text, ids

    def measure_retrieval(server, port, tag, case, args, tokenize, row):
        def capture_completion(server, port, prompt, seed, budget):
            facts = fixtures[case.workload]
            metadata = {k: row[k] for k in ("case_id", "context", "rendered_id_sha256", "payload_sha256",
                                           "rendered_prompt_tokens", "configuration_sha256", "requested_mode")}
            metadata.update(request_seed=seed, fixture_seed=int(case.workload.split("-")[-1]), output_budget=budget)
            path = args.out / f"{metadata['case_id']}.retrieval"
            row["retrieval_diagnostics"] = path.name
            result, evidence = collect(path, metadata, [f.value for f in facts],
                                       lambda record: completion(server, port, prompt, seed, budget,
                                                                 response_capture=record),
                                       facts=[(f.key, f.value) for f in facts])
            if evidence["visible_text_sha256"] != result["visible_text_sha256"]:
                raise Problem("capture_mismatch", "retained output does not match the harness digest")
            row["retrieval"] = [{"depth_percent": f.depth, "document_percent": f.document_percent,
                                 "rendered_token": f.rendered_token, "correct": ok}
                                for f, ok in zip(facts, evidence["evaluation"]["scores"])]
            return result

        harness.completion = capture_completion
        try:
            measure(server, port, tag, case, args, tokenize, row)
        finally:
            harness.completion = completion
        row["retrieval_measurement_status"] = row["status"]
        if row["status"] in {"ok", "spec_unconfirmed"} and not all(f["correct"] for f in row["retrieval"]):
            row.update(status="retrieval_incorrect", reason="visible output did not recover all seven facts")

    def qualify(args, case, *rest):
        row = run_case(args, case, *rest)
        if path := row.get("retrieval_diagnostics"):
            directory = args.out / path
            diagnostic = directory / "diagnostics.json"
            if diagnostic.is_file():
                evidence = json.loads(diagnostic.read_text(encoding="utf-8"))
                outcome = (evidence["evaluation"]["classification"] if evidence["collection"] == "complete"
                           else evidence["collection"])
                row["retrieval_disposition"] = disposition(row, outcome)
                row["retrieval_metrics"] = evidence["retrieval_metrics"]
                row["retrieval_research_gate"] = semantics.research_gate(row, evidence, row["retrieval_metrics"])
                row["retrieval_metrics_v2"] = evidence["retrieval_metrics_v2"]
                row["retrieval_research_gate_v2"] = semantics_v2.research_gate(row, evidence, row["retrieval_metrics_v2"])
                write_json(directory / "qualification.json", {k: row[k] for k in (
                    "case_id", "status", "reason", "memory_contamination", "retrieval_disposition",
                    "retrieval_research_gate", "retrieval_research_gate_v2")})
        return row

    harness.plan, harness.exact_prompt, harness.measure, harness.run_case = select, prompt, measure_retrieval, qualify
    try:
        return harness.main(argv)
    finally:
        harness.plan, harness.exact_prompt, harness.measure, harness.run_case = plan, exact_prompt, measure, run_case
