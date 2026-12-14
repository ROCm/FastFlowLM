"""Bounded semantic metrics with exactly one optional root-string decode."""

from dataclasses import dataclass

import retrieval_semantics as v1


VERSION = "synthetic-associations-v2"
MAX_DOCUMENT_BYTES = 64 * 1024
MAX_DEPTH = 16


@dataclass(frozen=True)
class Parsed:
    value: object = None
    duplicate_keys: frozenset = frozenset()
    json_valid: bool | None = None
    failure: str | None = None
    error: str | None = None


def depth_exceeds(text):
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                return True
        elif char in "]}":
            if depth == 0:
                return False  # The JSON parser will reject the unmatched closer.
            depth -= 1
    return False


def bounded_load(text):
    try:
        if len(text) > MAX_DOCUMENT_BYTES or len(text.encode("utf-8")) > MAX_DOCUMENT_BYTES:
            return Parsed(failure="size_limit")
    except UnicodeEncodeError as error:
        return Parsed(failure="invalid_utf8", error=str(error))
    if depth_exceeds(text):
        return Parsed(failure="depth_limit")
    value, duplicates, error = v1.load_json(text)
    failure = "invalid_json" if error is not None else ("duplicate_json_keys" if duplicates else None)
    return Parsed(value, frozenset(duplicates), error is None, failure, error)


def normalize(text):
    """Choose the parse path from the outer root type only, without fixture data."""
    outer = bounded_load(text)
    if outer.failure or not isinstance(outer.value, str):
        return outer, outer, "identity"
    inner = bounded_load(outer.value)
    if not inner.failure and isinstance(inner.value, str):
        inner = Parsed(json_valid=True, failure="repeated_encoding")
    return outer, inner, "decode_root_string_once"


def evaluate(text, facts):
    outer, document, method = normalize(text)
    expected = v1.fixture_mapping(facts)
    value = document.value if not document.failure else None
    result = v1.score_document(value, document.duplicate_keys, document.error, expected)
    canonical = v1.canonical_schema(outer.value, len(expected))
    positional = isinstance(value, list) and all(isinstance(v, str) for v in value)
    unresolved = (document.failure or result["representation"] == "mixed_orientation"
                  or result["ambiguous_associations"] or result["unexpected_mappings"]
                  or (result["representation"] == "unsupported" and not positional))
    status = "pass" if result["semantic_pass"] else ("unresolved_representation" if unresolved else "semantic_failure")
    return {**result, "methodology_version": VERSION, "normalization": method,
            "normalization_failure": document.failure, "normalization_error": document.error,
            "evaluation_status": status, "json_valid": outer.json_valid, "json_error": outer.error,
            "schema_compliant": canonical, "output_format_failure": (
                "invalid_json" if outer.json_valid is False else
                "not_evaluated" if outer.json_valid is None else None if canonical else "schema_mismatch")}


def research_gate(row, evidence, metrics):
    result = v1.research_gate(row, evidence, metrics)
    if result["status"] == "semantic_failure":
        result["status"] = metrics["evaluation_status"]
    return result
