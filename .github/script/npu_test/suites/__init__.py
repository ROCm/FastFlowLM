"""The test suites, in the order a run executes them.

Each module defines NAME, DESCRIPTION and run(ctx); see harness.py. The fast,
broad suites come first so a broken build shows up within minutes. shutdown
comes last: an flm it cannot end would hold the device for every suite after it.
pressure is in SUITES, not ORDER: the chat part of a portable test job adds it
after the others (run.py with_pressure), and a hand run names it.
"""

from . import api, asr, chat, decision, embedding, prefix_cache, pressure, rerank, serving, shutdown, tts

ORDER = ["chat", "serving", "prefix_cache", "api", "embedding", "rerank", "tts", "decision", "asr", "shutdown"]
SUITES = {m.NAME: m for m in (chat, serving, prefix_cache, api, embedding, rerank, tts, decision, asr,
                              shutdown, pressure)}
