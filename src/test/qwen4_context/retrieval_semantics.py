"""Versioned synthetic retrieval metrics independent of the legacy strict score."""

import json


VERSION = "synthetic-associations-v1"


def load_json(text):
    duplicate_keys = set()

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                duplicate_keys.add(key)
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"invalid JSON literal: {value}")

    try:
        return json.loads(text, object_pairs_hook=object_pairs, parse_constant=reject_constant), duplicate_keys, None
    except ValueError as error:
        return None, duplicate_keys, str(error)


def mapping_pairs(value, reserved):
    """Accept only flat maps, singleton-map arrays, or one neutral wrapper."""
    wrapper = value[0] if isinstance(value, list) and len(value) == 1 else value
    if isinstance(wrapper, dict) and len(wrapper) == 1:
        key, inner = next(iter(wrapper.items()))
        if key not in reserved and isinstance(inner, (dict, list)):
            value = inner
    if isinstance(value, dict):
        pairs = list(value.items())
    elif isinstance(value, list) and all(isinstance(item, dict) and len(item) == 1 for item in value):
        pairs = [next(iter(item.items())) for item in value]
    else:
        return None
    return pairs if all(isinstance(v, str) for _, v in pairs) else None


def orient(pairs, expected):
    observed, ambiguous, unexpected, directions = {}, [], [], set()
    for left, right in pairs:
        if left in expected and right in expected:
            ambiguous.append([left, right])
        elif left in expected:
            directions.add("key_to_value")
            observed.setdefault(left, []).append(right)
        elif right in expected:
            directions.add("value_to_key")
            observed.setdefault(right, []).append(left)
        else:
            unexpected.append([left, right])
    return observed, ambiguous, unexpected, directions


def fixture_mapping(facts):
    facts = list(facts)
    expected = dict(facts)
    if not expected or len(expected) != len(facts) or not all(
        isinstance(k, str) and k and isinstance(v, str) for k, v in facts
    ):
        raise ValueError("semantic fixtures require distinct nonempty string keys and string values")
    return expected


def canonical_schema(value, count):
    return isinstance(value, list) and len(value) == count and all(isinstance(v, str) for v in value)


def evaluate(text, facts):
    """Score explicit, single-orientation associations without searching arbitrary text."""
    expected = fixture_mapping(facts)
    return score_document(*load_json(text), expected)


def score_document(value, duplicate_keys, error, expected):
    canonical = canonical_schema(value, len(expected))
    observed, ambiguous, unexpected, directions = {}, [], [], set()
    representation = "unsupported"
    if canonical:
        observed = {key: [v] for key, v in zip(expected, value)}
        representation = "ordered_values"
    elif not duplicate_keys and error is None:
        pairs = mapping_pairs(value, set(expected) | set(expected.values()))
        if pairs is not None:
            observed, ambiguous, unexpected, directions = orient(pairs, expected)
            representation = next(iter(directions), "mapping") if len(directions) <= 1 else "mixed_orientation"

    ambiguous_keys = {key for pair in ambiguous for key in pair}
    missing = [key for key in expected if key not in observed and key not in ambiguous_keys]
    incorrect = [key for key, values in observed.items() if any(v != expected[key] for v in values)]
    duplicates = [key for key, values in observed.items() if len(values) > 1]
    contradictory = [key for key in duplicates if len(set(observed[key])) > 1]
    correct = [key for key in expected if observed.get(key) == [expected[key]] and key not in ambiguous_keys]
    if representation == "mixed_orientation":
        correct = []
    return {"methodology_version": VERSION, "expected_fact_count": len(expected), "semantic_score": len(correct),
            "semantic_pass": len(correct) == len(expected) and not (ambiguous or unexpected or duplicate_keys),
            "correct_facts": correct, "missing_facts": missing, "incorrect_facts": incorrect,
            "duplicate_mappings": duplicates, "contradictory_associations": contradictory,
            "ambiguous_associations": ambiguous, "unexpected_mappings": unexpected,
            "duplicate_json_keys": sorted(duplicate_keys), "representation": representation,
            "json_valid": error is None, "json_error": error, "schema_compliant": canonical,
            "output_format_failure": "invalid_json" if error else (None if canonical else "schema_mismatch")}


def research_gate(row, evidence, metrics, *, mode_verified=None):
    """Classify one collected arm; operators separately verify reservation and device logs."""
    environmental = "unavailable"
    if row.get("memory_contamination") or row["status"] == "pressure":
        environmental = "contaminated"
    elif row.get("memory_contamination") == []:
        environmental = "clean"
    prompt_match = (row.get("context") == row.get("observed_context_capacity") is not None
                    and row.get("requested_prompt_tokens") == row.get("rendered_prompt_tokens")
                    == row.get("prompt_tokens") is not None and row.get("cached_tokens") == 0)
    if mode_verified is None:  # Historical v1/v2 gate.
        mode = row.get("requested_mode")
        mode_verified = mode == row.get("observed_mode") and (mode == "plain" or (
            mode == "spec" and ((row.get("speculation") or {}).get("acceptance_length") or 0) > 0))
    finish = evidence.get("finish_reason")
    termination = {"stop": "normal_stop", "length": "output_budget_reached"}.get(finish, "unconfirmed")
    checks = {"environment": environmental == "clean", "complete_response": evidence.get("collection") == "complete",
              "prompt_and_capacity": prompt_match, "mode_verified": mode_verified,
              "measurement": row.get("retrieval_measurement_status") == "ok"
              and row["status"] in {"ok", "retrieval_incorrect"}}
    blockers = [key for key, ok in checks.items() if not ok]
    status = "blocked" if blockers else ("pass" if metrics["semantic_pass"] else "semantic_failure")
    return {"status": status, "operational_blockers": blockers, "environmental_qualification": environmental,
            "prompt_truncation_or_mismatch": not prompt_match, "transport_status": evidence.get("collection"),
            "output_termination": termination, "schema_compliant": metrics["schema_compliant"]}
