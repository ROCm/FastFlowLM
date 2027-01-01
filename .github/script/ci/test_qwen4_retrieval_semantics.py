import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src/test/qwen4_context"))
import retrieval_diagnostics as diag
import retrieval_semantics as semantic
sys.path.pop(0)


class SemanticRetrieval(unittest.TestCase):
    facts = [("oak", "red"), ("pine", "blue"), ("elm", "green")]

    def test_supported_exact_representations_and_preserved_strict_score(self):
        for reply, schema, score in [
            (["red", "blue", "green"], True, 3),
            ({"pine": "blue", "oak": "red", "elm": "green"}, False, 0),
            ({"result": {"red": "oak", "blue": "pine", "green": "elm"}}, False, 0),
            ([{"answer": [{"red": "oak"}, {"blue": "pine"}, {"green": "elm"}]}], False, 0),
        ]:
            with self.subTest(reply=reply):
                text = json.dumps(reply)
                strict = diag.evaluate(text, [v for _, v in self.facts])
                result = semantic.evaluate(text, self.facts)
                self.assertEqual(sum(strict["scores"]), score)
                self.assertEqual(result["semantic_score"], 3)
                self.assertEqual(result["expected_fact_count"], 3)
                self.assertTrue(result["semantic_pass"])
                self.assertTrue(result["json_valid"])
                self.assertEqual(result["schema_compliant"], schema)

    def test_missing_incorrect_and_swapped_associations(self):
        for reply, missing, incorrect, score in [
            ({"oak": "red", "elm": "green"}, ["pine"], [], 2),
            (["red", "yellow", "green"], [], ["pine"], 2),
            ({"oak": "blue", "pine": "red", "elm": "green"}, [], ["oak", "pine"], 1),
            (["red", "blue"], ["oak", "pine", "elm"], [], 0),
        ]:
            with self.subTest(reply=reply):
                result = semantic.evaluate(json.dumps(reply), self.facts)
                self.assertEqual(result["missing_facts"], missing)
                self.assertEqual(result["incorrect_facts"], incorrect)
                self.assertEqual(result["semantic_score"], score)
                self.assertFalse(result["semantic_pass"])
        self.assertTrue(semantic.evaluate('["red", "yellow", "green"]', self.facts)["schema_compliant"])

    def test_duplicate_conflicting_and_ambiguous_mappings_cannot_pass(self):
        duplicate = semantic.evaluate('{"oak":"red","oak":"red","pine":"blue","elm":"green"}', self.facts)
        self.assertTrue(duplicate["json_valid"])
        self.assertEqual(duplicate["duplicate_json_keys"], ["oak"])
        self.assertFalse(duplicate["semantic_pass"])
        for extra, conflicting in [({"oak": "red"}, []), ({"oak": "yellow"}, ["oak"])]:
            result = semantic.evaluate(json.dumps([{k: v} for k, v in self.facts] + [extra]), self.facts)
            self.assertEqual(result["duplicate_mappings"], ["oak"])
            self.assertEqual(result["contradictory_associations"], conflicting)
            self.assertEqual(result["semantic_score"], 2)
            self.assertFalse(result["semantic_pass"])
        result = semantic.evaluate('{"oak":"red","pine":"blue","elm":"green"}',
                                   [("oak", "red"), ("pine", "blue"), ("red", "green")])
        self.assertEqual(result["ambiguous_associations"], [["oak", "red"]])
        self.assertFalse(result["semantic_pass"])

    def test_does_not_search_arbitrary_text_or_nested_objects(self):
        for text, json_valid in [
            ('oak red, pine blue, elm green', False),
            ('{"words":"oak red pine blue elm green"}', True),
            ('{"notes":{"nested":{"oak":"red","pine":"blue","elm":"green"}}}', True),
            ('["red","blue","green"', False), ('[NaN]', False), ('["red",]', False),
        ]:
            with self.subTest(text=text):
                result = semantic.evaluate(text, self.facts)
                self.assertEqual(result["json_valid"], json_valid)
                self.assertEqual(result["semantic_score"], 0)
                self.assertFalse(result["semantic_pass"])
        for text in ['{"oak":"red","blue":"pine","elm":"green"}',
                     '{"oak":"red","pine":"blue","elm":"green","other":"red"}']:
            self.assertFalse(semantic.evaluate(text, self.facts)["semantic_pass"])

    def test_collection_environment_and_spec_verification_stay_independent(self):
        metrics = semantic.evaluate('["red","blue","green"]', self.facts)
        row = dict(status="ok", retrieval_measurement_status="ok", context=1024, observed_context_capacity=1024,
                   requested_prompt_tokens=992, rendered_prompt_tokens=992, prompt_tokens=992, cached_tokens=0,
                   requested_mode="plain", observed_mode="plain", memory_contamination=[])
        for changed, evidence, status in [
            ({}, {"collection": "complete", "finish_reason": "stop"}, "pass"),
            ({"memory_contamination": ["swap in"]}, {"collection": "complete"}, "blocked"),
            ({"prompt_tokens": 991}, {"collection": "complete"}, "blocked"),
            ({}, {"collection": "transport_failure"}, "blocked"),
            ({}, {"collection": "incomplete_response"}, "blocked"),
            ({"requested_mode": "spec", "observed_mode": "spec"}, {"collection": "complete"}, "blocked"),
        ]:
            with self.subTest(changed=changed, evidence=evidence):
                self.assertEqual(semantic.research_gate({**row, **changed}, evidence, metrics)["status"], status)
        shape = semantic.evaluate('{"oak":"red","pine":"blue","elm":"green"}', self.facts)
        result = semantic.research_gate({**row, "status": "retrieval_incorrect"},
                                        {"collection": "complete", "finish_reason": "length"}, shape)
        self.assertEqual(result["status"], "pass")
        self.assertFalse(result["schema_compliant"])
        self.assertEqual(result["output_termination"], "output_budget_reached")
