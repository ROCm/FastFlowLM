"""Frozen answer grammar: one JSON string array in order, or one direct string map."""

from retrieval_semantics import canonical_schema, fixture_mapping, research_gate as operational_gate
from retrieval_semantics_v2 import bounded_load

VERSION = "synthetic-associations-v3"


def representation(document):
    if document.failure:
        return "ambiguous" if document.duplicate_keys else document.failure
    value = document.value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "ordered_array"
    if isinstance(value, dict) and all(isinstance(item, str) for item in value.values()):
        return "direct_map"
    return "unsupported"


def evaluate(text, facts):
    document = bounded_load(text)
    form = representation(document)
    expected = fixture_mapping(facts)
    schema = canonical_schema(document.value, len(expected)) and not document.failure
    observed = None
    status = form
    if form == "ordered_array":
        if len(document.value) == len(expected):
            observed = dict(zip(expected, document.value))
        else:
            # Without keys a short array cannot identify which fact was omitted.
            status = "missing" if len(document.value) < len(expected) else "unexpected_values"
    elif form == "direct_map":
        observed = document.value
    incorrect, missing, correct = [], [], []
    if observed is not None:
        for key, value in expected.items():
            if key not in observed:
                missing.append(key)
            elif observed[key] != value:
                incorrect.append(key)
            else:
                correct.append(key)
        status = ("unexpected_keys" if observed.keys() - expected.keys() else "incorrect" if incorrect else
                  "missing" if missing else "pass")
    return {"methodology_version": VERSION, "representation": form, "evaluation_status": status,
            "semantic_pass": status == "pass", "semantic_score": len(correct) if observed is not None else None,
            "missing_facts": missing, "incorrect_facts": incorrect, "correct_facts": correct,
            "duplicate_json_keys": sorted(document.duplicate_keys), "json_valid": document.json_valid,
            "schema_compliant": bool(schema)}


def research_gate(row, evidence, metrics):
    proof = row.get("speculation") or {}
    mode = row.get("requested_mode")
    verified = mode == row.get("observed_mode") and (mode == "plain" or
               (mode == "spec" and proof.get("verification_evidence") is True and not proof.get("failure")))
    result = operational_gate(row, evidence, metrics, mode_verified=verified)
    if result["status"] == "semantic_failure":
        result["status"] = metrics["evaluation_status"]
    return result
