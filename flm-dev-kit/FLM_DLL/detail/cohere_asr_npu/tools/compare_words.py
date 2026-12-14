# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Word times vs a reference's: the share of word starts and ends within 10, 20 and 50 ms.

usage: python3 compare_words.py OURS REFERENCE

OURS: a verbose_json answer of /v1/audio/transcriptions ({"words": [{"word", "start", "end"}]}, or the words of its
"segments").
REFERENCE: transformers' align_word_timestamps chunks ([{"text", "timestamp": [start, end]}], dumped as JSON), or another
verbose_json. The two word lists are matched with difflib on their words without punctuation and case (the
transcripts may differ); only words matched one to one are compared.
"""

import difflib
import json
import re
import sys


def load(path):
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, dict):   # a verbose_json (its words, or the words of its segments)
        words = d["words"] if "words" in d else [w for seg in d["segments"] for w in seg.get("words", [])]
    else:
        words = d
    out = []
    for w in words:
        text = w.get("word", w.get("text", ""))
        start, end = (w["start"], w["end"]) if "start" in w else w["timestamp"]
        out.append((text, float(start), float(end)))
    return out


def key(text):
    return re.sub(r"[^\w]", "", text.casefold())


def main():
    ours, ref = load(sys.argv[1]), load(sys.argv[2])
    sm = difflib.SequenceMatcher(None, [key(w[0]) for w in ours], [key(w[0]) for w in ref], autojunk=False)
    diffs = []
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            o, r = ours[a + k], ref[b + k]
            diffs += [abs(o[1] - r[1]), abs(o[2] - r[2])]
    worst = sorted(diffs)[-5:]
    print(f"{len(ours)} words, reference {len(ref)}, matched {len(diffs) // 2}")
    for ms in (0, 10, 20, 50, 100):
        share = sum(d <= ms / 1000 + 1e-6 for d in diffs) / max(len(diffs), 1)
        print(f"  starts and ends within {ms:3d} ms: {100 * share:5.1f}%")
    print("  largest differences (s):", " ".join(f"{d:.2f}" for d in worst))


if __name__ == "__main__":
    main()
