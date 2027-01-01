import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/test/qwen4_context"))
import retrieval_diagnostics as diag
import retrieval_semantics as v1
import retrieval_semantics_v2 as v2
sys.path.pop(0)


class BoundedSemanticV2(unittest.TestCase):
    facts = [("oak", "red"), ("pine", "blue"), ("elm", "green")]
    values = [value for _, value in facts]

    def test_direct_and_single_encoded_forms_preserve_earlier_scores(self):
        for value in (self.values, dict(self.facts), {v: k for k, v in self.facts}):
            for encode in (False, True):
                with self.subTest(value=value, encode=encode):
                    direct = json.dumps(value)
                    text = json.dumps(direct) if encode else direct
                    strict_before = diag.evaluate(text, self.values)
                    v1_before = v1.evaluate(text, self.facts)
                    result = v2.evaluate(text, self.facts)
                    self.assertEqual(result["semantic_score"], 3)
                    self.assertEqual(result["evaluation_status"], "pass")
                    self.assertTrue(result["json_valid"])
                    self.assertEqual(result["schema_compliant"], value == self.values and not encode)
                    self.assertEqual(result["normalization"], "decode_root_string_once" if encode else "identity")
                    self.assertEqual(diag.evaluate(text, self.values), strict_before)
                    self.assertEqual(v1.evaluate(text, self.facts), v1_before)
                    if encode:
                        self.assertEqual(v1_before["semantic_score"], 0)
                        self.assertEqual(sum(strict_before["scores"]), 0)

    def test_positional_arrays_cannot_be_reordered_or_partially_aligned(self):
        for values, expected_score, expected_status in (
            (["red", "yellow", "green"], 2, "semantic_failure"),
            (["blue", "red", "green"], 1, "semantic_failure"),
            (["red", "blue"], 0, "semantic_failure"),
            (["red", "blue", "green", "yellow"], 0, "semantic_failure"),
        ):
            with self.subTest(values=values):
                result = v2.evaluate(json.dumps(json.dumps(values)), self.facts)
                self.assertEqual(result["semantic_score"], expected_score)
                self.assertEqual(result["evaluation_status"], expected_status)

    def test_double_encoding_and_nonroot_strings_are_not_unwrapped(self):
        encoded = json.dumps(self.values)
        for value, status, method in (
            (json.dumps(encoded), "unresolved_representation", "decode_root_string_once"),
            ([{"result": encoded}], "unresolved_representation", "identity"),
            ({"result": encoded}, "unresolved_representation", "identity"),
            ([encoded], "semantic_failure", "identity"),
        ):
            with self.subTest(value=value):
                result = v2.evaluate(json.dumps(value), self.facts)
                self.assertEqual(result["semantic_score"], 0)
                self.assertEqual(result["evaluation_status"], status)
                self.assertEqual(result["normalization"], method)
                self.assertTrue(result["json_valid"])
                self.assertFalse(result["schema_compliant"])

    def test_malformed_inner_trailing_text_and_not_merely_value_presence(self):
        for inner in ('["red",]', '["red","blue","green"] extra', 'red blue green',
                      '{"message":"red blue green"}', 'null', '[NaN]'):
            with self.subTest(inner=inner):
                result = v2.evaluate(json.dumps(inner), self.facts)
                self.assertTrue(result["json_valid"])
                self.assertEqual(result["semantic_score"], 0)
                self.assertEqual(result["evaluation_status"], "unresolved_representation")
        self.assertFalse(v2.evaluate('"[1]" extra', self.facts)["json_valid"])

    def test_duplicate_keys_conflicts_and_ambiguity_after_decode(self):
        for inner in ('{"oak":"red","oak":"red","pine":"blue","elm":"green"}',
                      '[{"oak":"red"},{"oak":"yellow"},{"pine":"blue"},{"elm":"green"}]',
                      '{"oak":"pine","elm":"green"}'):
            with self.subTest(inner=inner):
                result = v2.evaluate(json.dumps(inner), self.facts)
                self.assertFalse(result["semantic_pass"])
                self.assertTrue(result["duplicate_json_keys"] or result["contradictory_associations"]
                                or result["ambiguous_associations"])

    def test_size_and_depth_limits_and_string_escaping(self):
        too_deep = '[' * (v2.MAX_DEPTH + 1) + '"red"' + ']' * (v2.MAX_DEPTH + 1)
        too_large = json.dumps('é' * (v2.MAX_DOCUMENT_BYTES // 2), ensure_ascii=False)
        for text, outer_valid, failure in ((too_deep, None, 'depth_limit'),
                                          (json.dumps(too_deep), True, 'depth_limit'),
                                          (too_large, None, 'size_limit')):
            with self.subTest(outer_valid=outer_valid, failure=failure):
                result = v2.evaluate(text, self.facts)
                self.assertEqual(result["json_valid"], outer_valid)
                self.assertEqual(result["normalization_failure"], failure)
                self.assertFalse(result["semantic_pass"])
        value = '[' * (v2.MAX_DEPTH + 1) + '\\"'
        result = v2.evaluate(json.dumps(json.dumps([value])), [("oak", value)])
        self.assertTrue(result["semantic_pass"])

    def test_gate_does_not_confuse_representation_failure_with_operations(self):
        row = dict(status="retrieval_incorrect", retrieval_measurement_status="ok", context=1024,
                   observed_context_capacity=1024, requested_prompt_tokens=992, rendered_prompt_tokens=992,
                   prompt_tokens=992, cached_tokens=0, requested_mode="plain", observed_mode="plain",
                   memory_contamination=[])
        evidence = {"collection": "complete", "finish_reason": "stop"}
        result = v2.evaluate(json.dumps([{"notes": json.dumps(self.values)}]), self.facts)
        self.assertEqual(v2.research_gate(row, evidence, result)["status"], "unresolved_representation")
        self.assertEqual(v2.research_gate({**row, "memory_contamination": ["swap in"]}, evidence, result)["status"],
                         "blocked")
