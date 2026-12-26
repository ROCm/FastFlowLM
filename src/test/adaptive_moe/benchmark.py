"""Score FLM_ADAPTIVE_BENCH=1 stderr from one fresh process and one serial client.

python benchmark.py --attempts client.jsonl < server.log
The opt-in test_adaptive_moe.py --live-chat --attempts writer records two
smoke turns. For other serial runs number every attempt from 1, including retries:
{"attempt_id":1,"stream":false,"status":"ok","terminal_ns":900000000}
Use ok only after a complete valid body or stream. Mark frontend:false only
for known pre-entry failures. Optional client times are relative to send, NOT
frontend entry. Do not mix streaming and null-sink clocks or use as flm bench.
"""

import argparse
import json
import sys


def score(row):
    result = dict(row, fresh=None, prefill_tps=None, decode_tps=None)
    if row["status"] in ("failed", "cancelled"):
        return result  # Partial work is evidence, not a successful sample.
    if row["status"] != "ok":
        raise ValueError("unknown adaptive turn status")

    def count(name):
        value = row[name]
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid {name}")
        return value

    prefix, replayed = count("prefix_credited"), count("replayed")
    fresh = count("prompt") - prefix
    if fresh < 0 or replayed > prefix or count("prefill_rows") != fresh + replayed:
        raise ValueError("inconsistent prefill work")
    start, elapsed = count("prefill_start_ns"), count("prefill_ns")
    sample, terminal = count("first_sample_ns"), count("terminal_ns")
    if not start + elapsed <= sample <= terminal:
        raise ValueError("prefill outside turn")
    result["fresh"] = fresh
    if fresh and elapsed:
        result["prefill_tps"] = fresh * 1e9 / elapsed

    n, generated, eos = count("committed"), count("generated"), count("eos")
    if not 0 < generated <= count("output_budget") or generated != n + count("pad") + eos or eos > 1:
        raise ValueError("inconsistent output accounting")
    if n:
        first, last = count("first_commit_ns"), count("last_commit_ns")
        if not sample <= first <= last <= terminal or (n == 1 and first != last):
            raise ValueError("invalid commit interval")
        if n > 1 and last > first:
            result["decode_tps"] = (n - 1) * 1e9 / (last - first)
    elif row["first_commit_ns"] is not None or row["last_commit_ns"] is not None:
        raise ValueError("commit timestamp without output")
    return result


def reconcile(lines, clients):
    """Validate the whole join before releasing even the first rate."""
    marker = "flm.adaptive_bench "
    turns = (json.loads(line[len(marker):]) for line in lines if line.startswith(marker))
    results = []
    ordinal = 0
    for index, client in enumerate(clients, 1):
        number, stream, status = client["attempt_id"], client["stream"], client["status"]
        entered = client.get("frontend", True)
        if type(number) is not int or number != index or type(stream) is not bool or type(entered) is not bool:
            raise ValueError(f"missing or ambiguous client attempt {index}")
        if status not in ("ok", "failed", "cancelled", "timeout", "refused") or (status == "ok" and not entered):
            raise ValueError("unknown or inconsistent client outcome")
        visible, end = client.get("first_visible_ns"), client.get("terminal_ns")
        if any(t is not None and (type(t) is not int or t < 0) for t in (visible, end)) or (
                visible is not None and (not stream or (end is not None and visible > end))):
            raise ValueError("invalid client timeline")
        row = {}
        if entered:
            ordinal += 1
            row = next(turns, None)
            if not row or type(row["turn"]) is not int or row["turn"] != ordinal:
                raise ValueError(f"missing or out-of-order frontend turn {ordinal}")
        frontend = row.get("status")
        result = score(row) if entered else dict(fresh=None)
        if status != "ok":
            result.update(status=status, prefill_tps=None, decode_tps=None)
        result.update(client=client, frontend_status=frontend,
                      clock_contract="commit-with-stream-backpressure" if stream else "commit-null-sink")
        results.append(result)
    if not results or next(turns, ...) is not ...:
        raise ValueError("empty client log or unmatched frontend turns")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", required=True, help="independent serial client JSONL")
    args = parser.parse_args()
    try:
        with open(args.attempts, encoding="utf-8") as attempts:
            rows = reconcile(sys.stdin, map(json.loads, attempts))
        print("\n".join(json.dumps(row, allow_nan=False) for row in rows))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"do not score this run: {error}")
