"""Private diagnostics for explicitly selected synthetic retrieval requests."""

import hashlib
import http.client
import inspect
import json
from dataclasses import replace
from pathlib import Path

import qwen4_context as harness
import retrieval_semantics as semantics
import retrieval_semantics_v2 as semantics_v2
import retrieval_semantics_v3 as semantics_v3
from qwen4_context import Problem, consume_stream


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
    def observe(content, choice, delta):
        chunks.append(content)
        for source in (choice, delta):
            tokens = {key: source[key] for key in ("token_ids", "logprobs") if source.get(key) is not None}
            if tokens:
                token_evidence.append(tokens)

    finish = usage = error = None
    try:
        finish, usage = consume_stream(lines, observe)
    except Problem as exc:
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
        except (UnicodeError, ValueError, OSError, http.client.HTTPException) as exc:
            failure = Problem("collection_failure", type(exc).__name__)

    with (directory / "response.body").open("rb") as raw:
        visible, tokens, finish, usage, event_error = stream_evidence(raw)
    (directory / "visible.txt").write_bytes(visible.encode())
    if event_error and failure is None:
        failure = Problem("malformed_response", event_error)
    evidence = {"collection": collection_failure(failure, http), "http": http,
                "request_error": str(failure) if failure is not None else None,
                "request_error_cause": type(failure.__cause__).__name__
                if failure is not None and failure.__cause__ is not None else None,
                "transport_status": collection_failure(failure, http), "sse_error": event_error,
                "visible_text_sha256": hashlib.sha256(visible.encode()).hexdigest() if visible else None,
                "finish_reason": finish, "generated_tokens": (usage or {}).get("completion_tokens"),
                "usage": usage, "api_token_evidence": tokens or None}
    try:
        evidence["evaluation"] = evaluate(visible, expected)
        if facts is not None:
            strict_score = sum(evidence["evaluation"]["scores"])
            evidence["retrieval_metrics"] = {**semantics.evaluate(visible, facts), "strict_score": strict_score}
            evidence["retrieval_metrics_v3"] = {**semantics_v3.evaluate(visible, facts), "strict_score": strict_score}
            evidence["retrieval_metrics_v2"] = {**semantics_v2.evaluate(visible, facts), "strict_score": strict_score}
    except Exception as exc:
        failure = failure or Problem("evaluator_failure", type(exc).__name__)
        evidence.update(collection=failure.status, evaluation_error=type(exc).__name__,
                        evaluation={"classification": "not_evaluated", "scores": [False] * len(expected)})
    write_json(directory / "diagnostics.json", evidence)
    if failure is not None:
        write_json(directory / "collection-failure.json", {"qualified": False, "reason": str(failure),
                                                            "category": evidence["collection"]})
        raise failure
    return result, evidence


def disposition(row, classification):
    if row.get("memory_contamination") or row["status"] in {"pressure", "insufficient_memory"}:
        return "environmentally_contaminated"
    if row["status"] == "timeout":
        return "transport_failure"
    return classification if row["status"] in {"ok", "retrieval_incorrect"} else row["status"]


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
        if row["status"] == "ok" and not all(f["correct"] for f in row["retrieval"]):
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
                verdict = {k: row.get(k) for k in ("case_id", "status", "reason", "memory_contamination", "retrieval_disposition")}
                verdict.update(collection=evidence["collection"], transport=evidence["transport_status"],
                               answer=evidence["evaluation"]["classification"],
                               operational_status=row.get("retrieval_measurement_status", row["status"])
                               if row["status"] in {"ok", "retrieval_incorrect"} else row["status"])
                for suffix, evaluator in (("", semantics), ("_v2", semantics_v2), ("_v3", semantics_v3)):
                    key = "retrieval_metrics" + suffix
                    if key in evidence:
                        row[key] = evidence[key]
                        gate = "retrieval_research_gate" + suffix
                        row[gate] = verdict[gate] = evaluator.research_gate(row, evidence, row[key])
                verdict["semantic_progression"] = verdict.get("retrieval_research_gate_v3", {}).get("status", "blocked")
                write_json(directory / "qualification.json", verdict)
        return row

    harness.plan, harness.exact_prompt, harness.measure, harness.run_case = select, prompt, measure_retrieval, qualify
    try:
        modules = [Path(__file__), *(Path(m.__file__) for m in (semantics, semantics_v2, semantics_v3))]
        fixture = Path(inspect.getsourcefile(build_prompt))
        experiment = {"generator": build_prompt.__qualname__, "generator_sha256": harness.file_hash(fixture),
                      "fixture_seed_rule": "41 + repetition", "evaluators": ["strict", semantics.VERSION,
                          semantics_v2.VERSION, semantics_v3.VERSION], "progression": semantics_v3.VERSION,
                      "modules_sha256": {p.name: harness.file_hash(p) for p in modules}}
        return harness.main(argv, experiment=experiment)
    finally:
        harness.plan, harness.exact_prompt, harness.measure, harness.run_case = plan, exact_prompt, measure, run_case
