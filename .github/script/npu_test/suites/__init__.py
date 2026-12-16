"""The test suites, in the order a run executes them.

Each module defines NAME, DESCRIPTION and run(ctx); see harness.py. The fast,
broad suites come first so a broken build shows up within minutes. shutdown
comes last: an flm it cannot end would hold the device for every suite after it.

OPT_IN suites run only when --suites names them, never on "all", and after
every suite in ORDER: bench times each chat model with `flm bench`, and
accuracy scores each on GSM8K with its own flm serve, so no other flm serve
may hold the NPU while they run.
"""

from . import accuracy, api, asr, bench, chat, decision, embedding, prefix_cache, rerank, serving, shutdown

ORDER = ["chat", "serving", "prefix_cache", "api", "embedding", "rerank", "decision", "asr", "shutdown"]
OPT_IN = ["bench", "accuracy"]
SUITES = {m.NAME: m for m in (chat, serving, prefix_cache, api, embedding, rerank, decision, asr,
                              shutdown, bench, accuracy)}
