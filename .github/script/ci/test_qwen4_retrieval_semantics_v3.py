"""Frozen grammar controls, including old decisions obtained from the named commits."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src/test/qwen4_context'))
import retrieval_diagnostics as diag
import retrieval_semantics_v3 as v3
sys.path.pop(0)


class FrozenContract(unittest.TestCase):
    facts = [('oak', 'red'), ('pine', 'blue')]

    def test_historical_decisions(self):
        golden = json.loads((Path(v3.__file__).parent / 'fixtures/historical-decisions.json').read_text())
        for case in golden['cases']:
            with self.subTest(text=case['text']):
                strict = diag.evaluate(case['text'], [v for _, v in golden['facts']])
                self.assertEqual([strict['classification'], strict['scores']], case['strict'])
                for key, module in [('v1', diag.semantics), ('v2', diag.semantics_v2)]:
                    m = module.evaluate(case['text'], golden['facts'])
                    self.assertEqual([m['semantic_score'], m['semantic_pass'], m['representation'], m['schema_compliant']], case[key])

    def test_predeclared_forms(self):
        for text, status in [('["red","blue"]', 'pass'), ('{"oak":"red","pine":"blue"}', 'pass'),
                             ('["blue","red"]', 'incorrect'), ('{"oak":"blue","pine":"red"}', 'incorrect'),
                             ('{"oak":"red"}', 'missing'), ('["red"]', 'missing'),
                             ('{"oak":"red","oak":"blue"}', 'ambiguous'), ('[] extra', 'invalid_json'),
                             ('{', 'invalid_json'), ('[1]', 'unsupported'),
                             (json.dumps(json.dumps('["red","blue"]')), 'unsupported'),
                             ('{"encoded":"[\\"red\\",\\"blue\\"]"}', 'unexpected_keys'),
                             ('{"oak":"red","pine":"blue","disclaimer":"false"}', 'unexpected_keys')]:
            with self.subTest(text=text):
                result = v3.evaluate(text, self.facts)
                self.assertEqual(result['evaluation_status'], status)
                self.assertEqual(result['semantic_pass'], status == 'pass')
        for label in ('answer','these associations are false','incorrect_answers','irrelevant','red','oak'):
            text = json.dumps({label: dict(self.facts)})
            for facts in [self.facts, [(label,'other')]]:
                self.assertEqual(v3.evaluate(text, facts)['representation'], 'unsupported')
        for text in ['['*17 + ']'*17, ' '*65537]:
            self.assertFalse(v3.evaluate(text,self.facts)['semantic_pass'])

    def test_zero_acceptance_verification(self):
        row = dict(status='ok', retrieval_measurement_status='ok', context=10, observed_context_capacity=10,
                   requested_prompt_tokens=8, rendered_prompt_tokens=8, prompt_tokens=8, cached_tokens=0,
                   requested_mode='spec', observed_mode='spec', memory_contamination=[],
                   speculation={'verification_evidence': True, 'acceptance_length': 0, 'failure': None})
        metrics = v3.evaluate('["red","blue"]', self.facts)
        self.assertEqual(v3.research_gate(row, {'collection':'complete','finish_reason':'length'}, metrics)['status'], 'pass')
        row['speculation']['failure'] = 'fallback'
        self.assertEqual(v3.research_gate(row, {'collection':'complete'}, metrics)['status'], 'blocked')
