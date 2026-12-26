"""Deterministic controls for the adaptive turn log. No model, server or clock."""

import io
import json
import unittest

from benchmark import reconcile, score


def turn(**changes):
    # The HTTP counters cannot distinguish this case from five cached, zero replay.
    row = dict(turn=1, status="ok", prompt=10, prefix_credited=8, replayed=3, prefill_rows=5,
               prefill_start_ns=10_000_000, prefill_ns=500_000_000, first_sample_ns=550_000_000,
               committed=5, first_commit_ns=600_000_000, output_budget=5,
               last_commit_ns=2_600_000_000, terminal_ns=2_700_000_000,
               generated=5, pad=0, eos=0, profile_prefill_ns=400_000_000,
               profile_decode_ns=1_000_000_000)
    return {**row, **changes}


def logs(rows, clients):
    log = "unrelated log line\n" + "".join("flm.adaptive_bench " + json.dumps(r) + "\n" for r in rows)
    return reconcile(io.StringIO(log), clients)


def client(number, **changes):
    return {"attempt_id": number, "stream": False, "status": "ok", **changes}


class Benchmark(unittest.TestCase):
    def test_replay_is_work_not_credit(self):
        warm = score(turn())
        self.assertEqual((warm["fresh"], warm["prefill_tps"]), (2, 4))
        live = score(turn(prefix_credited=5, replayed=0))
        cold = score(turn(prefix_credited=0, replayed=0, prefill_rows=10))
        self.assertEqual((live["prefill_tps"], cold["prefill_tps"]), (10, 20))
        self.assertIsNone(score(turn(prefix_credited=10, prefill_rows=3))["prefill_tps"])

    def test_commits_not_deliveries_or_candidates(self):
        row = score(turn(sse_chunks=1, draft=12, rejected=9))
        self.assertEqual(row["decode_tps"], 2)
        self.assertEqual(row["committed"], 5)
        self.assertEqual(row["profile_decode_ns"], 1_000_000_000)

    def test_no_fabricated_rates(self):
        for special in ("eos", "pad"):
            row = score(turn(generated=1, committed=0, first_commit_ns=None,
                             last_commit_ns=None, **{special: 1}))
            self.assertIsNone(row["decode_tps"])
        self.assertIsNone(score(turn(generated=1, committed=1, last_commit_ns=600_000_000))["decode_tps"])
        grouped = score(turn(last_commit_ns=600_000_000, prefill_ns=0))
        self.assertIsNone(grouped["decode_tps"])
        self.assertIsNone(grouped["prefill_tps"])
        json.dumps(grouped, allow_nan=False)

    def test_attempts_survive_failure_and_cancellation(self):
        rows = [turn(), turn(turn=2, status="cancelled"), turn(turn=3, status="failed", prefill_ns=None,
                prefix_credited=None, prompt=0, prefill_rows=0, replayed=0, committed=0,
                generated=0, first_commit_ns=None, last_commit_ns=None)]
        scored = logs(rows, [client(1), client(2), client(3, status="failed")])
        self.assertEqual([r["status"] for r in scored], ["ok", "cancelled", "failed"])
        for row in scored[1:]:
            self.assertIsNone(row["prefill_tps"])
            self.assertIsNone(row["decode_tps"])
        self.assertEqual(scored[1]["committed"], 5)
        self.assertIsNone(scored[2]["fresh"])

    def test_delivery_and_frontend_are_distinct(self):
        clients = [client(1, frontend=False, status="refused"),
                   client(2, stream=True, status="failed"),
                   client(3, stream=True, first_visible_ns=10, terminal_ns=11), client(4)]
        rows = logs([turn(turn=i) for i in (1, 2, 3)], clients)
        self.assertEqual([r["status"] for r in rows], ["refused", "failed", "ok", "ok"])
        self.assertIsNone(rows[0]["frontend_status"])
        self.assertEqual(rows[1]["frontend_status"], "ok")
        for row in rows[:2]:
            self.assertIsNone(row["prefill_tps"])
            self.assertIsNone(row["decode_tps"])
        self.assertEqual(rows[2]["clock_contract"], "commit-with-stream-backpressure")
        self.assertEqual(rows[3]["clock_contract"], "commit-null-sink")
        self.assertEqual(rows[2]["client"]["first_visible_ns"], 10)
        self.assertEqual(rows[2]["terminal_ns"], 2_700_000_000)

    def test_incomplete_or_ambiguous_run_yields_no_result(self):
        a, b = client(1), client(2)
        for rows, clients in (([], []), ([turn()], []), ([turn()], [a, b]),
                              ([turn(), turn()], [a, b]), ([turn(), turn(turn=2)], [a, a]),
                              ([turn(), turn(turn=2)], [b, a]), ([], [client(1, frontend=False)]),
                              ([turn()], [client(1, stream=1)]), ([turn()], [client(1, status="maybe")]),
                              ([turn()], [client(1, stream=True, first_visible_ns=2, terminal_ns=1)])):
            with self.subTest(clients=clients), self.assertRaises(ValueError):
                logs(rows, clients)

    def test_inconsistent_success_is_not_a_score(self):
        for bad in (dict(prefix_credited=11), dict(prefill_rows=2), dict(replayed=9),
                    dict(first_commit_ns=None), dict(last_commit_ns=0), dict(generated=6),
                    dict(terminal_ns=10), dict(prefill_ns=-1), dict(status="timeout"),
                    dict(first_sample_ns=501_000_000), dict(output_budget=4)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score(turn(**bad))
        with self.assertRaises(ValueError):
            reconcile(io.StringIO("flm.adaptive_bench {bad json}\n"), [client(1)])


if __name__ == "__main__":
    unittest.main()
