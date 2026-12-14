"""Deterministic seven-depth exact-length synthetic retrieval fixture."""

import bisect
import random
import sys
from dataclasses import dataclass


import qwen4_context as harness
from retrieval_diagnostics import run_synthetic


DEPTHS = (1, 10, 25, 50, 75, 90, 99)
BEGIN = "START OF ARCHIVE\n"
END = "\nEND OF ARCHIVE"


@dataclass(frozen=True)
class Fact:
    depth: int
    key: str
    value: str
    rendered_token: int
    document_percent: float


def archive_key(n):
    return "".join(chr(97 + (n // 26**i) % 26) for i in range(6))


def build_prompt(render, encode, target, seed):
    rng = random.Random(seed)
    size = target // 4 + len(DEPTHS)
    keys = [archive_key(n) for n in rng.sample(range(26**6), size)]
    values = [str(n) for n in rng.sample(range(100000, 1000000), size)]
    entries = [f"Record {k}: {v}.\n" for k, v in zip(keys, values)]
    count = len(DEPTHS)
    request = ("\nFind these record keys in the archive in the stated order: "
               + ", ".join(keys[:count])
               + ". Reply with only a JSON array containing their six-digit values as strings.")

    def candidate(n, pad=0):
        after = [max(0, min(n, (n + count) * depth // 100 - i)) for i, depth in enumerate(DEPTHS)]
        document, prior = [], 0
        for i, position in enumerate(after):
            document.extend(entries[count + prior:count + position])
            document.append(entries[i])
            prior = position
        document.extend(entries[count + prior:count + n])
        body = BEGIN + "".join(document).removesuffix("\n") + " x" * pad + "\n" + END + request
        rendered = render(body)
        return body, rendered, encode(rendered, add_special_tokens=False)

    lo, hi, best = 0, size - count, None
    while lo <= hi:
        n = (lo + hi) // 2
        body, rendered, encoding = candidate(n)
        if len(encoding.ids) <= target:
            best, lo = n, n + 1
        else:
            hi = n - 1
    if best is None:
        raise harness.Problem("count_mismatch", "retrieval records exceed the rendered prompt budget")
    for pad in range(65):
        body, rendered, encoding = candidate(best, pad)
        if len(encoding.ids) != target:
            continue
        ends = [end for _, end in encoding.offsets]
        start = bisect.bisect_right(ends, rendered.index(BEGIN) + len(BEGIN))
        stop = bisect.bisect_right(ends, rendered.index(END))
        facts = []
        for i, depth in enumerate(DEPTHS):
            token = bisect.bisect_right(ends, rendered.index(entries[i].removesuffix("\n")))
            actual = 100 * (token - start) / (stop - start)
            if abs(actual - depth) > 5:
                raise harness.Problem("count_mismatch", f"retrieval fact drifted from depth {depth}% to {actual:.2f}%")
            facts.append(Fact(depth, keys[i], values[i], token, actual))
        return body, encoding.ids, facts
    raise harness.Problem("count_mismatch", "could not produce an exact rendered retrieval prompt")


if __name__ == "__main__":
    from tokenizers import Tokenizer
    sys.exit(run_synthetic(sys.argv[1:], build_prompt, Tokenizer.from_file))
