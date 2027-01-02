"""The model catalog, and which models each suite runs at each tier.

Tiers:
  install  a handful of requests, to show an installed .deb or MSI works
  pr       one model per engine family, plus every model of a family the
           change touches in full (--families), one model of a family it
           reaches only through code every model of it runs, its frontend or
           engine (--one-model-families), and the models its changed kernels
           run on (--kernel-models)
  full     every model in the catalog (nightly)

The chat suite covers language models family by family, so there is no
separate sweep of every model on a pull request: one model per engine family
exercises the engine, and the families a change touches in full (its catalog
entries, a changed test's suite: changes.py families) run every model. A
change that reaches a family only through code every model of it runs, its
frontend or its engine (changes.py one_model_families), runs one model of
it, PR_CHAT's pick, else its smallest: every model runs that code, and what
only another model would show (its weights, its shapes, its kernels) is the
nightly's, which tests every model. A change to kernels runs the models
--kernel-models names as they are (changes.py kernel_models for a changed
src/xclbins/ file; on a pull request that stages the dev kit,
devkit_stage.py's, those and the ones for the kernels it stages): for each
changed kernel output (a dev-kit build output, which several models' folders
can ship), the smallest model that loads it, unless a model the run tests
anyway does. Each is a model the change requires (below) and stands for its
family's one model (--one-model-families), so each changed kernel runs on a
model that loads it. The draft families (API_EVERY_TOUCHED_MODEL) still run
in full, whichever way the change reaches them: their frontend serves two
kinds of drafter, and one model would test one kind.

A pull request and its merge queue entry, which selects as the pull request
does, narrow the NPU pr tier further (changes.py families_only and panel).
One whose product files are confined to the families they name
(--families-only) tests those families and the required models alone: no
model of another family, no suite's fixed list. One that reaches beyond its
families runs a panel (--panel, PANELS) in the chat suite in place of one
model per engine family: the server panel, one small model of each output
format, or the http one, while the other suites keep their fixed lists
(asr_chat its panel one, PANEL_ASR_CHAT). A model change whose reach beyond
its families is code no family owns alone (the chat template engine, say)
runs the stand-in panel, model: the stand-in in chat, api and prefix_cache
on both OSes in place of the panel and those suites' fixed lists, beside
what the touched families and the required models run there on any pull
request (chat and api their models, prefix_cache the required ones), and no
other suite's fixed list, serving's included. The HTTP plumbing among that
code (changes.py HTTP_PANEL's four headers) keeps the http or server panel,
and the suites their fixed lists; the rest of the server code the serving
suite tests (the NPU queue, /api/cancel, /v1/models) runs the stand-in, and
no serving case. A push and the nightly keep the whole tier; the nightly's
full tier is the only run that tests every family whatever changed.

A GPU backend run (--backend) tests that backend's models instead: one per
family on the install and pr tiers (PR_GPU; some families only when the
change touches them), and every one on the full tier.

Every tier also tests the models the change requires (--required-models), in
every suite of their kind (a chat model in chat, prefix_cache and api, and
asr_chat with audio; a decision, embedding or transcription model in its own;
the install tier, which runs no api or prefix_cache, leaves those out):
for the NPU, the entries it adds or whose weights it republishes; for a GPU
backend, the entries it adds, republishes or moves onto it; an entry it
only edits counts its family as touched (--families) instead. The kernel
picks join them: on the NPU pr tier the --kernel-models models (above) bar
one of a family in --families, which runs in full; on another tier, or with
--models or --backend, every --kernel-models model the catalog lists.
A pull request's Test models line requires the models it names, and api
runs its whole contract on the first of each family the job runs and a
part of it on the later ones: their core cases, or only the response
shape for one the nightly tests in full (--api-line; API_LINE_FULL_MARK
says which models keep the contract wherever they stand).
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone

TIERS = ("install", "pr", "full")

# One model per engine family for the pr tier, the smallest that still covers
# the engine. None leaves a family out of the pr tier unless the change
# touches it: those are the large models whose load alone costs minutes, on
# engines no other model shares. A family missing from this table (one added
# to the catalog later) gets its smallest model, so it is never silently
# untested.
PR_CHAT = {
    "hunyuan": "hy-mt2-flash:1.8b",
    "hy-memory": None,        # 30B; runs when the change touches it
    "inkling-2": None,        # 15 GB package; runs when the change touches it
    # The inkling-2 engine with a draft package (needs the same 15 GB package); runs when the change touches it.
    "inkling-2-dflash2": None,
    "nanbeige": "nanbeige4.1:3b",
    "qwen3vl": "qwen3vl-it:4b",
    "qwen3vl-flash": "qwen3vl-flash:4b",
    "gemma4e": "gemma4-it:e2b",
    "gemma4-12b": "gemma4-it:12b",
    "gemma4e-flash": "gemma4e-flash:e2b",
    "gemma4e-dflash-flash": None,   # same 9 GB nemotron3.5-bolt:e4b package; runs when the change touches it
    "gemma4e-dflash": None,   # needs the 9 GB nemotron3.5-bolt:e4b package; runs when the change touches it
    "qwen3.5": "qwen3.5:0.8b",
    "minicpm-v-4.7": "minicpm-v-4.7:1b",
    "minicpm-ocr": "minicpm-ocr:1.0",
    # Large, but on their own engines and among the most used: their six chat
    # cases took 80-110 s per package in the nightly run of 2026-11-18, and
    # the runners keep the weights, so they are tested on every change.
    "qwen3.6-moe": "qwen3.6-moe:35b-a3b",
    "qwen3.8-mtp": "qwen3.8-mtp:27b",
    # The qwen3.8-mtp engine with a draft package (Qwen3_8DFlash2 derives from
    # Qwen3_8MTP), which qwen3.8-mtp:27b already covers; up to 3 min on Windows.
    "qwen3.8-dflash2": None,
    # The qwen3.5 engine with a draft package (needs qwen3.5:4b as its base);
    # runs when the change touches it.
    "qwen3.5-dflash2": None,
    "minicpm-v-4.7-moe": None,  # 22 GB, the only model of its engine; runs when the change touches it
    "minicpm-v-4.7-bf16": None,  # 3 GB unquantized package, the only model of its engine; runs when the change touches it
    "minicpm-v-4.7-q80": None,  # 3 GB Q8_0 package, the only model of its engine; runs when the change touches it
    "qwen4": None,            # 45 GB, the only model of its engine; runs when the change touches it
    # The qwen4 engine with a 425 MB draft that needs the same 45 GB package;
    # runs when the change touches it, as the qwen3.5/qwen3.8 dflash2 ones do.
    "qwen4-dflash2": None,
    "flint1.1": None,         # 24 GB, the only model of its engine; runs when the change touches it
    "muse-glimmer1.5": None,  # 21 GB dense 30B, the only model of its engine; runs when the change touches it
    # The muse-glimmer1.5 engine with a 1.9 GB draft that needs the same 21 GB
    # package; runs when the change touches it, as the other dflash2 ones do.
    "muse-glimmer1.5-dflash2": None,
    "lfm2": "lfm2:1.2b",
    "lfm3": "lfm3:1.7b",
    "lfm2.5-tk": "lfm2.5-tk:1.2b",
    "phi4": "phi4-mini-it:4b",
    "gemma3-text": "gemma3:1b",
    "gemma3": "gemma3:4b",
    "llama3": "llama3.2:1b",
    "deepseek-r1": None,      # the llama3 engine, already covered
    "deepseek-r1-0528": None, # the qwen3 engine, already covered
    "qwen3": "qwen3:0.6b",
    "qwen3-tk": None,         # the qwen3 engine, already covered
    "qwen3-it": None,         # the qwen3 engine, already covered
    "gpt-oss": None,          # 20 GB
    "qwen2": "qwen2.5-it:3b",
    "qwen2vl": "qwen2.5vl-it:3b",
}

# Transcription-only families: the server's ASR model (-a), tested through
# /v1/audio/transcriptions by the asr suite's "whisper" list.
# Whisper models: whisper-v3 (large-v3 turbo) and whisper (the original sizes,
# whisper:medium). Same set as flm::is_whisper_family in the app.
WHISPER_FAMILIES = {"whisper-v3", "whisper"}
TRANSCRIBE_FAMILIES = WHISPER_FAMILIES | {"cohere-transcribe2", "parakeet-tdt-v2", "parakeet-tdt-v3"}
# Transcription families the asr suite tests in English only: it sends their
# English clips, forces no other language and checks that 'xx' is refused.
# parakeet-tdt-v2 knows English only; parakeet-tdt-v3 knows 25 European
# languages (no ar, ja or zh), and its run is kept short.
ENGLISH_ONLY_FAMILIES = {"parakeet-tdt-v2", "parakeet-tdt-v3"}

# Reranking models: served alone and tested through /v1/rerank by the rerank suite.
RERANK_FAMILIES = {"qwen3-reranker"}

# Text-to-speech models: served alone and tested through /v1/audio/speech by the tts suite.
TTS_FAMILIES = {"qwen3-tts"}

# Embedding models: tested through /v1/embeddings by the embedding suite.
EMBEDDING_FAMILIES = {"embed-gemma", "embed-gemma2", "bert-embed"}

# Families that are not chat models; each has its own suite (r2t2: asr_chat).
NON_CHAT_FAMILIES = {"d3", "d1", "r2t2"} | EMBEDDING_FAMILIES | TRANSCRIBE_FAMILIES | RERANK_FAMILIES | TTS_FAMILIES

# Catalog labels that mark a model no chat suite tests, whatever its family
# (changes.py LABEL_SUITES routes a change by the same labels): decision
# models answer /v1/systemone only and the decision suite tests them, so a new
# family of them needs no line in NON_CHAT_FAMILIES.
DECISION_LABEL = "decision"
NON_CHAT_LABELS = {DECISION_LABEL, "embeddings", "transcription", "reranking", "tts"}


def is_chat(model: "Model") -> bool:
    """Whether the chat suites (chat, api) test this model."""
    return model.family not in NON_CHAT_FAMILIES and not NON_CHAT_LABELS & set(model.labels)


def is_decision(model: "Model") -> bool:
    """Whether the decision suite tests this model: d3, d1 and any other
    model the catalog labels a decision model."""
    return DECISION_LABEL in model.labels or model.family in {"d3", "d1"}


# Non-chat families that suites/pressure.py covers with a light 2-3 minute
# concurrent pressure loop (ASR, embedding, rerank, TTS).
PRESSURE_NONCHAT_FAMILIES = TRANSCRIBE_FAMILIES | EMBEDDING_FAMILIES | RERANK_FAMILIES | TTS_FAMILIES


def pressure_nonchat_kind(model: "Model") -> str:
    """Non-chat pressure category for model: 'asr', 'embedding', 'rerank', 'tts', or ''."""
    if model.family in TRANSCRIBE_FAMILIES:
        return "asr"
    if model.family in EMBEDDING_FAMILIES:
        return "embedding"
    if model.family in RERANK_FAMILIES:
        return "rerank"
    if model.family in TTS_FAMILIES:
        return "tts"
    return ""


def is_pressure_nonchat(model: "Model") -> bool:
    """Whether suites/pressure.py runs its light non-chat pressure loop on model."""
    return bool(pressure_nonchat_kind(model))

# Backends that run their models on the GPU rather than the NPU. Only a run
# that asks for one (--backend) tests its models.
GPU_BACKENDS = {"oga-hipep"}

# One model per family for a GPU backend run on the install and pr tiers. A
# family's models share its frontend and the backend, and the catalog gives
# them the same features (vision, reasoning, tool calling), so the rest add
# only other weights, which the full tier tests. A family missing from this
# table (one added to the catalog later) gets its smallest model, so it is
# never silently untested.
PR_GPU = {
    "qwen3.5": "qwen3.8-oga-hipep:27b",   # the newest Qwen; Qwen3.5 and 3.6 too
    "gemma4e": "gemma4-it-oga-hipep:26b-a4b",
    "qwen2": "qwen2.5-it-oga-hipep:14b",
    "gemma3": "gemma3-oga-hipep:4b",
    "gemma4-12b": "gemma4-it-oga-hipep:12b",
    "gpt-oss": "gpt-oss-oga-hipep:120b",
    "laguna": "laguna2.1-oga-hipep:33b-a3b",
    "nemotron-h": "nemotron3.5-lightning-oga-hipep:30b-a3b",
    "step3.5": "step3.5-flash-oga-hipep:196b-a11b",
}

# Families whose PR_GPU model the install and pr tiers test only when the
# change touches the family (--families), so that every pull request tests
# just the newest Qwen and Gemma: Qwen2.5 and Gemma 3, the generations before;
# gemma4-12b, a second Gemma 4 family; gpt-oss, whose one model is 69 GB; and
# laguna, nemotron-h and step3.5, on the TemplateChat frontend that only they
# use (Step's one model is 60 GB).
PR_GPU_WHEN_TOUCHED = {"qwen2", "gemma3", "gemma4-12b", "gpt-oss",
                       "laguna", "nemotron-h", "step3.5"}

# Suites with a fixed NPU model list that a GPU backend run gives its own chat
# models instead: the OpenAI contract (tools, streaming, errors, usage) holds
# for every backend the server drives, and flm must still end once it has
# loaded the backend's runtime (shutdown).
BACKEND_SUITES = {"api", "shutdown"}

# Models that reason even when asked not to. Their answer comes after the
# reasoning, so they need a larger token budget before any content appears.
ALWAYS_THINKS_FAMILIES = {"qwen3-tk", "lfm2.5-tk", "deepseek-r1", "deepseek-r1-0528",
                          "nanbeige", "gpt-oss", "inkling-2", "inkling-2-dflash2",
                          "step3.5", "flint1.1", "muse-glimmer1.5", "muse-glimmer1.5-dflash2"}

# Of those, the ones whose reasoning outgrows the API tests' default budget
# (run_all.py --reasoning-budget, 1024 tokens): Step 3.5 Flash reasons for
# about 2,900 tokens before a JSON schema answer; Muse Glimmer 1.5, which
# reasons at effort xhigh unless asked otherwise, for 400 to 800 on an image,
# about 1,100 on a video, and now and then past 1,024 on an image follow-up;
# LFM2.5-2.6B for about 1,900 before a JSON schema answer.
REASONING_BUDGETS = {"step3.5": 4096, "muse-glimmer1.5": 2048, "muse-glimmer1.5-dflash2": 2048,
                     "lfm2.5-tk": 4096}

# Per-suite model lists for the tiers that do not derive from PR_CHAT.
SUITE_MODELS = {
    "api": {
        "install": [],
        "pr": ["qwen3:0.6b", "gemma4-it:e2b"],
        "full": ["qwen3:0.6b", "qwen3:4b", "qwen3-it:4b", "gemma4-it:e2b", "qwen3.5:2b",
                 "llama3.2:3b", "gpt-oss:20b", "lfm2.5-tk:1.2b", "qwen2.5-it:3b"],
    },
    "prefix_cache": {
        "install": [],
        "pr": ["qwen3:0.6b", "gemma4-it:e2b"],
        "full": ["qwen3:0.6b", "gemma4-it:e2b", "qwen3.5:0.8b", "llama3.2:1b",
                 "lfm2:1.2b", "phi4-mini-it:4b", "gemma3:1b"],
    },
    "serving": {
        "install": [],
        "pr": ["qwen3:0.6b", "llama3.2:1b"],
        "full": ["qwen3:0.6b", "llama3.2:1b"],
    },
    # A GPU backend run only: a process that had loaded hip-ep could not end.
    "shutdown": {"install": [], "pr": [], "full": []},
    # Chat models fed audio through /v1/chat/completions. Whisper itself is
    # always tested; these are the chat models with an audio encoder.
    "asr_chat": {
        "install": [],
        # The whole pr tier (a push, a pull request or merge queue entry
        # without a panel; one with a panel runs PANEL_ASR_CHAT). 12b has its
        # own audio front end, separate from the e2b/e4b one. e4b keeps the
        # e4b-shaped kernels covered (the chat suite picks e2b);
        # nemotron3.5-bolt:e4b, the same engine, front end and shape, runs
        # nightly and when its family is touched.
        "pr": ["gemma4-it:e2b", "gemma4-it:e4b", "gemma4-it:12b"],
        "full": None,  # every catalog model with asr=true, Whisper aside
    },
    "embedding": {
        "install": ["embed-gemma:300m"],
        "pr": ["embed-gemma:300m"],
        "full": None,  # every model of EMBEDDING_FAMILIES
    },
    # An 8B package: a pull request loads it only when it touches or adds a
    # reranking family; the nightly tests them all.
    "rerank": {
        "install": [],
        "pr": [],
        "full": None,  # every model of RERANK_FAMILIES
    },
    # Two 2.7 GB packages: a pull request loads them only when it touches or
    # adds a text-to-speech family; the nightly tests them all.
    "tts": {
        "install": [],
        "pr": [],
        "full": None,  # every model of TTS_FAMILIES
    },
    "decision": {
        "install": ["d3:lite"],
        # d1 answers its own contract (/v1/systemone branches in the server,
        # the frontend and the catalog), so the smallest d1 model stands for it.
        "pr": ["d3:lite", "d1-omni:600m"],
        "full": None,  # every decision model (is_decision): d3, d1
    },
    "whisper": {
        "install": ["whisper-v3:turbo"],
        "pr": ["whisper-v3:turbo"],
        "full": None,  # every model of TRANSCRIBE_FAMILIES
    },
    # suites/pressure.py (Plan.pressure / Plan.pressure_nonchat):
    # - pr: explicit Test models / new models, else touched chat models (up to
    #   PRESSURE_MAX_MODELS), else PRESSURE_PR_FALLBACK on shared-code changes;
    #   touched/explicit non-chat models (ASR/embed/rerank/TTS) run a 2-3 min loop.
    # - full (nightly): rotates by UTC weekday (PRESSURE_NIGHTLY_ROTATION +
    #   PRESSURE_NIGHTLY_NONCHAT_ROTATION), with Sunday a 30-45 min weekly soak.
    # - pr and full: --pressure-first's chat models ahead of those (below), but
    #   after the Sunday soak's model.
    "pressure": {
        "install": [],
        "pr": [],
        "full": None,
    },
}

# The pressure suite takes at most this many chat models a job (the Test models
# line's first, or touched families' picks), and switches each one it hammers
# (Plan.hammers) to the first of PRESSURE_PARTNERS that is not the model itself:
# small models every runner keeps.
PRESSURE_MAX_MODELS = 2
PRESSURE_NONCHAT_MAX_MODELS = 2
PRESSURE_PARTNERS = ("qwen3:0.6b", "llama3.2:1b")
# Fallback chat model hammered on shared server/runtime/launchlib PRs that touch
# no specific family and name no Test models line.
PRESSURE_PR_FALLBACK = ("qwen3:0.6b",)

# Three run options shape the chat models' pressure beyond the picks above
# (run.py; build-and-test.yml decides where each is given, never by the tier,
# which a push to main and a release share with a pull request):
#   --pressure-first     chat models hammered ahead of the usual picks,
#                        within PRESSURE_MAX_MODELS, on the pr and full
#                        tiers: the nightly's Windows jobs name models whose
#                        Windows hammer a push to main skipped (below), which
#                        would otherwise get no Windows load test before the
#                        weekday rotation reaches them, if it ever does; so
#                        they can leave a weekday's rotation models out
#                        (not-hammered), but not the weekly soak's: on that
#                        day the soak model keeps its slot and runs first, at
#                        the soak's length, on a fresh server as on Linux,
#                        where no catch-up runs, and they take the slot left,
#                        at the usual length (pressure_soaks). One this run
#                        cannot hammer (no NPU chat model this backend
#                        serves, left out by --models or not pulled, the
#                        install tier) is ignored with a warning
#                        (pressure_first_ignored).
#   --pressure-hammer off
#                        no hammer: a SKIP for each chat model but the
#                        --pressure-hammer-keep ones (hammers()), whose
#                        reference, perf and reference-after still run. The
#                        chat part of the Windows XRT and HRX jobs on a pull
#                        request from a branch of this repository and on a
#                        push to main (the repository variable
#                        CI_PRESSURE_WIN_HAMMER "on" hammers there again): the
#                        Linux jobs of the same run hammer the same models.
#                        The models the change adds or republishes (changes
#                        new-models) keep the hammer on Windows XRT, and on a
#                        push on Windows HRX too. A merge queue entry hammers
#                        on Windows: the push it tested runs no NPU test job,
#                        so the nightly's catch-up never sees that push. From
#                        12-17 to 12-28 no bug was found by the Windows hammer
#                        alone, and in 12-22..12-27 it took 15% of the Windows
#                        NPU runners' time.
#   --pr-fail-fast       a pull request's run: the hammered models smallest
#                        first (pressure(): the capped list sorted by
#                        size_with_base(), so which models run is
#                        unchanged), and suites/pressure.py stops hammering
#                        after a FAIL.

# Nightly (full tier) pressure schedule by UTC weekday (0=Mon .. 6=Sun).
# Mon-Sat rotate across diverse chat architectures (dense, VLM, MoE, DFlash2)
# plus one non-chat model (ASR, embedding, rerank, TTS). Sunday runs a longer
# 30-45 min weekly soak on one representative model per OS x runtime.
PRESSURE_WEEKLY_SOAK_DAY = 6
PRESSURE_NIGHTLY_ROTATION: dict[int, tuple[str, ...]] = {
    0: ("qwen3.5:9b", "gemma4-it:e4b"),
    1: ("gemma4-it:26b-a4b", "lfm3:1.7b"),
    2: ("qwen3.5-dflash2:9b", "minicpm5:15b-a2.5b"),
    3: ("muse-glimmer1.5:30b", "nemotron3.5-bolt-dflash:e4b"),
    4: ("ornith1.5-dflash:9b", "hy-memory:30b-a3b"),
    5: ("inkling-2-dflash2:mini", "gemma4-it:12b"),
    6: ("qwen3.5-dflash2:9b",),
}
PRESSURE_NIGHTLY_NONCHAT_ROTATION: dict[int, tuple[str, ...]] = {
    0: ("whisper-v3:turbo",),
    1: ("embed-gemma:300m",),
    2: ("qwen3-reranker:8b",),
    3: ("qwen3-tts:1.7b-customvoice",),
    4: ("parakeet-tdt-v3:0.6b",),
    5: ("cohere-transcribe2:nano",),
    6: (),
}

# The api suite on the pr tier: one of its two models per OS, instead of both
# OSes repeating both (about 6 minutes per XRT job). Most api tests run with
# either model, so they still run on both OSes. Those a model gates run on one
# OS per pull request and on both nightly (the full tier keeps every model;
# its Windows XRT job runs gemma4-it:e2b's image modules in full, and its
# core and OS-sensitive cases: suites/api.py NIGHTLY_WINDOWS_FULL_API):
# Windows takes qwen3:0.6b, whose gated pr-tier cases (messages_pr_budget
# reading the server log; resident_prompt, the /health, /apply-template and
# /tokenize routes and the qwen3 alias; text_completion_uses_supplied_prefix;
# the nested thinking switch) touch OS-dependent file and HTTP handling;
# Linux takes gemma4-it:e2b, whose gated cases are image decoding
# (test_images, the image-input listing). A pull request that runs the
# stand-in panel (PANELS["model"], STAND_IN_SUITES) runs qwen3:0.6b on both
# OSes instead, so its gated cases run on both and gemma4-it:e2b's on
# neither, but for a touched gemma4e family's own models. A Plan with no
# host_os (the unit tests) or a run that names its models (--models) keeps
# the full pr list.
API_PR_BY_OS = {"linux": ["gemma4-it:e2b"], "windows": ["qwen3:0.6b"]}

# A pull request whose change reaches beyond the families it names (changes.py
# panel: shared code, the NPU runtime, the harness, every dev-kit engine): the
# chat suite runs one small model of each output format and kind instead of
# one model of every family on the pr tier, and so does its merge queue entry
# (the nightly tests every family). The chat suite sends no tools: per model
# it checks the content and reasoning split (think on and off), the thinking
# switch, streaming, two turns, usage and pictures. server: Qwen3 (<think>),
# LFM3 (the thinking switch through its template, which
# model_reads_template_think reads), Qwen3.5 (the Qwen3_5VL frontend, its
# template switch, a second vision model) and Gemma 4 (its reasoning
# channel, pictures). Tool calls are the api suite's (its pr list,
# gemma4-it:e2b on Linux, is unchanged) and the chat-tools CPU test's;
# d3:lite and embed-gemma:300m keep their suites.
# http: the HTTP plumbing, which no model's format reaches.
# model: the stand-in for a model change (changes.py model_panel: the pull
# request touches model families, a new model's as a rule, and reaches beyond
# them only through code no family owns, such as src/include/minja/minja.hpp,
# the Jinja engine every chat template goes through). qwen3:0.6b alone
# stands in for that code: a 0.6 GB model, in every other panel too, with
# reasoning and its switch, so the chat template and the reasoning split
# such a change edits meet it, and the api cases gated on it
# (API_PR_BY_OS: messages_pr_budget, resident_prompt,
# text_completion_uses_supplied_prefix) run on both OSes. It shows no
# pictures and is shown no tools (no vlm or tools in the catalog): those
# paths are the touched families' own models' to test (a vision model's
# pull request runs its models), and the nightly's. Audio is the asr
# suites', which this panel leaves out: speech code, and audio lines in the
# shared server files (asr_full), keep the server panel (changes.py
# model_panel). The HTTP plumbing (changes.py HTTP_PANEL's four
# headers) keeps its panel too (http alone, server beside other code no
# family owns), and so the suites their fixed lists, serving's among them,
# which runs none with this one; the rest of the server code the serving
# suite tests (the NPU queue, /api/cancel, /v1/models) beside a model change
# gets this panel, and the nightly tests it. The stand-in runs the chat
# suite, and api and prefix_cache on both OSes in place of their fixed lists
# (STAND_IN_SUITES); beside it the touched families and the new models run
# what they run on any pull request (chat and api their models, prefix_cache
# the new ones, as with the server panel), and no other suite runs its fixed
# list (serving, asr_chat, embedding, rerank, decision, whisper), only its
# touched families' and new models', as with families_only. So no part of a
# test job loads a model the server panel's would not (test_plan.py
# StandInPanel). What the stand-in would not show (another family's template
# or format) is the nightly's to find, whose full tier tests every family:
# the merge queue runs the same panel.
PANELS = {
    "server": ["qwen3:0.6b", "qwen3.5:0.8b", "lfm3:1.7b", "gemma4-it:e2b"],
    "http": ["qwen3:0.6b"],
    "model": ["qwen3:0.6b"],
}
# The suites besides chat in which the stand-in panel's model replaces the
# fixed pr list (API_PR_BY_OS, SUITE_MODELS), on both OSes.
STAND_IN_SUITES = ("api", "prefix_cache")

# asr_chat on a pull request that runs the server or http panel: gemma4-it:e2b,
# which covers the server's input_audio path and the gemma4e audio front end,
# instead of SUITE_MODELS' pr list. The stand-in panel (model) runs no fixed
# asr_chat list, only its touched families' and new models' (changes.py gives
# it only when the change reaches no speech code, asr_full false), as
# families_only does. ASR_CHAT_SPEECH comes back when the change reaches
# speech code (--asr-full, changes.py asr_full), and a touched gemma4e or
# gemma4-12b adds its models as on any run (_touched: every one for its
# catalog entries; for a gemma4e frontend or engine change, e2b and the e4b
# draft models). Otherwise such a pull request (shared code, the NPU runtime
# or the HRX pin, the harness, every dev-kit engine) loads gemma4-it:12b in
# no job, and gemma4-it:e4b only in the models-from-source jobs' chat suite
# (an engine built from source, no audio): a break only they would show
# (the e4b-shaped kernels; 12b's audio front end, which shares nothing with
# e2b's after decoding) fails the nightly instead, whose full tier runs
# every model with audio (the merge queue entry runs the same panel). From
# 2026-11-03 to 2026-12-17 neither failed chat-audio without e2b failing it
# in the same job.
PANEL_ASR_CHAT = ["gemma4-it:e2b"]
ASR_CHAT_SPEECH = ["gemma4-it:e4b", "gemma4-it:12b"]

# On the pr tier the api suite also tests, on both OSes, one model of each chat
# family the change touches (--families, --one-model-families): the family's
# PR_CHAT pick, else its smallest NPU model, so a change to a family's frontend
# or engine meets the OpenAI contract through that family (a change to its
# kernels, through its kernel pick: a required model, _added). A family PR_CHAT
# maps to None adds none (its engine is covered by another family's pick, or it
# is too large; gpt-oss and deepseek-r1 take the runner down in the api suite),
# so a qwen3 engine change runs api on qwen3:0.6b only. Families here add every
# model instead: each pairs its target with a draft of its own, and speculative
# decoding is where that contract broke before (#1252, #1347).
#
# They are also the draft families that stay in full when only their frontend,
# engine or kernels changed (Plan moves them to --families): one frontend
# (Gemma4e_DFlash, Gemma4e_DFlash_Flash in modeling_gemma4e_dflash.cpp) serves
# two kinds of drafter, an MTP assistant (a package with mtp_weight.q4nx,
# load_mtp_assistant) and a DFlash draft (load_draft), and each family has a
# model of each kind. One model, the smallest, would be the MTP one, and a
# break on the DFlash side would pass its own pull request. changes.py's
# TWO_DRAFTER_FAMILIES holds the same families, so its outputs say so too.
API_EVERY_TOUCHED_MODEL = {"gemma4e-dflash", "gemma4e-dflash-flash"}

# A broad change: one that touches more chat families than this through their
# api picks (_api_touched, draft families aside; the kept picks below count too), such as a shared AutoModel
# path that edits many frontends at once (#1371: 30 picks). The whole api
# contract on every pick takes three to four hours per XRT job, past the
# 120-minute job and merge queue limits. Above it, the api suite keeps the
# full pr-tier contract on the OS pick (API_PR_BY_OS; with the stand-in
# panel, its model on both OSes), the server panel (PANELS["server"]),
# every model of a draft family and the models the change
# adds; every other pick runs only the response shape module and the modules
# the change edits (api_capped, suites/api.py). The count, not changes.py,
# decides, so a pull request, its merge queue entry and the push to main
# follow the same rule. The nightly's full tier is unchanged.
API_BROAD_FAMILIES = 8
# What a capped pick still runs: the response contract every model must meet.
API_CAPPED_MODULES = ["test_response_shape"]
# The fewest touched-family picks a broad change keeps on the whole contract:
# when the kept ones (OS pick, server panel, added models) are fewer, such as a
# families_only change to frontends outside the panel, the first other picks
# in family order make up the number, so no broad change runs it on none.
API_BROAD_MIN_FULL = len(PANELS["server"])

# A pull request's Test models line (changes.py "The Test models line") names
# the models its test jobs require, which run every suite of their kind, and
# so the whole api contract, about 230 cases. Several models of one family
# repeat most of it: #1726's line (gemma4-it:e4b, gemma4-it:e2b,
# gemma4-mtp:e4b, nemotron3.5-bolt:e4b) ran 1408 s of api on Linux XRT and
# 1547 s on Windows XRT, 325 to 404 s a model. So in api, the first model of
# each family on the line that this job runs keeps the whole contract (the
# line's order is the author's: list the model the change targets first),
# and each later one runs the core cases, those sensitive to what the job
# names (--sensitive) and every case of the modules the change edits, about
# 40% of its time (line_api_caps: "core"). One the nightly's api list
# holds (SUITE_MODELS' full one), whose every case runs within a day, runs
# only API_CAPPED_MODULES and the edited modules ("shape"), as a broad
# change's capped pick does. Its other suites (chat, prefix_cache, asr,
# pressure) are any required model's, every case. A draft model keeps the
# contract, of any draft family (Model.base; API_EVERY_TOUCHED_MODEL's two
# among them): each pairs a target of its own with its drafter, and
# speculative decoding is where that contract broke before (#1252, #1347).
# So does a model the change adds, gives new weights or whose catalog entry
# it edits, and one the line marks "(full api)": #1708 listed qwen3.5:2b
# first but fixed qwen3.5:4b and 9b. changes.py's
# test_models_api (--api-line) names the line's NPU models in order, then
# the new ones, each that keeps the contract wherever it stands followed by
# this mark. Only among the models this job's api suite runs: a family's
# first model that another backend runs, that is larger than the runner
# holds or that did not pull stands for nothing here, and the next one
# keeps the contract on this job. The NPU pr tier only, with the case tiers
# on (FLM_CASE_TIERS). The repository variable CI_API_LINE_CAP "off" turns
# the cap alone off: the changes job then gives no --api-line.
API_LINE_FULL_MARK = "+api"

INSTALL_CHAT = ["qwen3:0.6b"]


@dataclass
class Model:
    id: str
    family: str = ""
    vlm: bool = False
    asr: bool = False
    think: bool = False
    labels: list = field(default_factory=list)
    size: float = 0.0
    backend: str = "flm"
    # Whether this machine has the model's files, as `flm list --json` says
    # (False also for an outdated or incompatible copy); None when it does not say.
    installed: bool | None = None
    # The model whose package this one loads on top of (a DFlash draft's
    # target); `flm pull` downloads it first.
    base: str = ""

    @property
    def single_turn(self) -> bool:
        return "single-turn" in self.labels

    @property
    def always_thinks(self) -> bool:
        return self.family in ALWAYS_THINKS_FAMILIES

    @property
    def reasoning_budget(self) -> int | None:
        return REASONING_BUDGETS.get(self.family) if self.always_thinks else None

    @property
    def translation(self) -> bool:
        # Not lfm2-trans: that is LFM2-2.6B-Transcript, a meeting summarizer.
        return "translation" in self.labels or self.id.startswith("translategemma")


def load_catalog(flm_bin: str,
                 model_extensions: list[str] | None = None) -> dict[str, Model]:
    """The catalog as `flm list --json --filter all` reports it on this machine.

    That is the only listing that carries the vlm/asr flags and families, and it
    already leaves out models this NPU cannot run.
    """
    command = [flm_bin, "list", "--json", "--filter", "all"]
    for manifest in model_extensions or []:
        command += ["--model-extension", manifest]
    proc = subprocess.run(command,
                          capture_output=True, text=True, timeout=300, check=True)
    start = proc.stdout.find("{")  # tolerate banner lines before the JSON
    if start < 0:
        raise RuntimeError("no JSON in `flm list --json` output")
    models = {}
    for entry in json.loads(proc.stdout[start:]).get("models", []):
        model_id = entry.get("model") or entry.get("name")
        if not model_id:
            continue
        details = entry.get("details") or {}
        models[model_id] = Model(
            id=model_id,
            family=details.get("family", ""),
            vlm=bool(entry.get("vlm")),
            asr=bool(entry.get("asr")),
            think=bool(details.get("think")),
            labels=list(entry.get("label") or []),
            size=float(entry.get("size") or 0),
            backend=entry.get("backend") or "flm",
            installed=entry["installed"] if isinstance(entry.get("installed"), bool) else None,
            base=entry.get("base_model") or "",
        )
    return models


class Plan:
    def __init__(self, catalog: dict[str, Model], tier: str, families: list[str],
                 only_models: list[str] | None = None, backend: str = "",
                 required: list[str] | None = None, host_os: str = "",
                 families_only: bool = False, panel: str = "",
                 one_model_families: list[str] | None = None, asr_full: bool = False,
                 kernel_models: list[str] | None = None,
                 pressure_day: int | None = None, pressure_first: list[str] | None = None,
                 pressure_hammer: bool = True, pressure_hammer_keep: list[str] | None = None,
                 pr_fail_fast: bool = False,
                 api_line: list[str] | None = None,
                 api_extra_core: list[str] | None = None):
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        if backend and backend not in GPU_BACKENDS:
            raise ValueError(f"unknown GPU backend {backend!r}")
        if pressure_day is not None and not (0 <= pressure_day <= 6):
            raise ValueError(f"pressure_day must be 0..6 (Mon..Sun), got {pressure_day!r}")
        self.catalog = catalog
        self.tier = tier
        self.pressure_day = datetime.now(timezone.utc).weekday() if pressure_day is None else pressure_day
        # The pressure options (see PRESSURE_PR_FALLBACK above): --pressure-first,
        # --pressure-hammer and --pressure-hammer-keep, --pr-fail-fast.
        self.pressure_first = list(dict.fromkeys(pressure_first or ()))
        self.pressure_hammer = pressure_hammer
        self.pressure_hammer_keep = set(pressure_hammer_keep or ())
        self.pr_fail_fast = pr_fail_fast
        # --one-model-families (changes.py one_model_families, on a pull
        # request and its merge queue entry; devkit_stage.py's when it stages
        # the dev kit): families the change reaches only through code every
        # model of them runs, their frontend or engine. The pr tier tests one
        # model of each (_pick) in every suite their models run, not every
        # model; one in --families too runs in full, and so does a draft
        # family (API_EVERY_TOUCHED_MODEL), whose one frontend serves two
        # kinds of drafter that one model cannot cover. One a kernel pick
        # stands for (below) is tested through that pick instead.
        one_model = set(one_model_families or ())
        # --kernel-models (changes.py kernel_models, on a pull request and in
        # the merge queue; devkit_stage.py's when it stages the dev kit): the
        # models the change's kernels run on, chosen output by output by
        # those two (for each changed kernel output, a changed
        # src/xclbins/<folder>/<slot> or a staged dev-kit build, the smallest
        # model that loads it, unless a model the run tests anyway does;
        # changes.py kernel_selection). Those the catalog lists count; a
        # draft family of theirs joins --families, as with
        # --one-model-families. One it does not list (a package built
        # without its backend, say) has no stand-in, as no other model was
        # chosen for its kernels: run.py check_required warns of it.
        kernel = [m for m in dict.fromkeys(kernel_models or ()) if m in catalog]
        self.unlisted_kernel_models = [m for m in dict.fromkeys(kernel_models or ()) if m not in catalog]
        drafts = (one_model | {catalog[m].family for m in kernel}) & API_EVERY_TOUCHED_MODEL
        self.families = set(families) | drafts
        self.one_model_families = one_model - self.families
        self.only_models = only_models
        self.backend = backend  # empty: the NPU backends
        # Models the change adds (changes.py new_models), or for a GPU backend
        # run the entries with new weights (hipep_models): tested on every
        # tier, even past --models, and downloaded whatever their size. The
        # kernel picks join them.
        self.required = list(required or [])
        # Those given (--required-models), without the kernel picks below.
        self.given = list(self.required)
        # The kernel picks: on the NPU pr tier the kernel models as they are,
        # bar one of a family in --families (every model of it runs) and one
        # this backend does not run; no other model of their families
        # replaces them, so each changed kernel runs on the model chosen for
        # it. Each stands for its family, which leaves one_model_families;
        # the family's other models are the nightly's. On another tier, or
        # with --models or --backend, every kernel model.
        if tier == "pr" and not backend and not only_models:
            kernel = [m for m in kernel if catalog[m].family not in self.families and self.backend_serves(m)]
            self.one_model_families -= {catalog[m].family for m in kernel}
        self.kernel_picks = kernel
        self.required += [m for m in kernel if m not in self.required]
        # "linux" or "windows" on a CI run (run.py), else empty: picks the pr
        # tier's api model (API_PR_BY_OS).
        self.host_os = host_os
        # --families-only (changes.py families_only, pull requests and their
        # merge queue entries only): the change reaches only the families it
        # touches, so the NPU pr tier tests those families and the required
        # models alone. No model of an untouched family (PR_CHAT's one per
        # family, the suites' fixed pr lists) would see anything the change
        # did. Not with --models, a GPU backend or another tier.
        self.families_only = families_only and tier == "pr" and not backend and not only_models
        # --panel (changes.py panel, pull requests and their merge queue
        # entries only): the chat suite's panel (PANELS) stands in for one
        # model of every family on the NPU pr tier. The stand-in panel (model)
        # also replaces the fixed lists of api and prefix_cache
        # (STAND_IN_SUITES), and leaves every other suite's out, as
        # --families-only does (suite).
        if panel and panel not in PANELS:
            raise ValueError(f"unknown panel {panel!r}")
        self.panel = panel if tier == "pr" and not backend and not only_models else ""
        # --asr-full (changes.py asr_full: the change reaches speech code): a
        # pull request with the server or http panel adds ASR_CHAT_SPEECH to
        # asr_chat (changes.py never gives the stand-in panel with it).
        self.asr_full = asr_full
        # Models no suite tests: ones the run could not pull (Context.pull), or
        # larger than the runner holds (--max-model-gb).
        self.unavailable: set[str] = set()
        # --api-line (changes.py test_models_api, with a pull request's Test
        # models line): its NPU models in order, then the new ones, each that
        # keeps the whole api contract wherever it stands followed by
        # API_LINE_FULL_MARK (api_line_full). line_api_caps reads them.
        line = [m for m in api_line or () if m]
        self.api_line = list(dict.fromkeys(
            m[:-len(API_LINE_FULL_MARK)] if m.endswith(API_LINE_FULL_MARK) else m for m in line))
        self.api_line_full = {m[:-len(API_LINE_FULL_MARK)] for m in line if m.endswith(API_LINE_FULL_MARK)}
        # --api-extra-core (build-and-test.yml: the nightly's Windows jobs):
        # models the api suite runs after the job's own, with their core
        # cases and those sensitive to what the job names (api_extra).
        self.api_extra_core = list(dict.fromkeys(m for m in api_extra_core or () if m))

    def _serves(self, model_id: str) -> bool:
        """Whether the backend under test runs this model, and it is not unavailable."""
        if model_id in self.unavailable:
            return False
        return self.backend_serves(model_id)

    def backend_serves(self, model_id: str) -> bool:
        """Whether the backend under test runs this catalog model."""
        backend = self.catalog[model_id].backend
        return backend == self.backend if self.backend else backend not in GPU_BACKENDS

    def _known(self, ids) -> list[str]:
        """Keeps catalog models, in order, dropping ones this machine lacks."""
        out = []
        for model_id in ids:
            if model_id in self.catalog and model_id not in out and self._serves(model_id):
                if (not self.only_models or model_id in self.only_models
                        or model_id in self.required):
                    out.append(model_id)
        return out

    def _families(self, families: set[str]) -> list[str]:
        return [m.id for m in self.catalog.values() if m.family in families]

    @property
    def touched_families(self) -> set[str]:
        """Every family the change touches: in full (--families) or through
        code every model of it runs, its frontend or engine
        (--one-model-families). A family only its kernels reach is not one:
        its kernel pick is a required model instead."""
        return self.families | self.one_model_families

    @staticmethod
    def _pick(family: str, members: list[Model]) -> str:
        """One model of a family among members: PR_CHAT's pick when it is
        one of them, else the smallest (catalog size). A family PR_CHAT maps
        to None gets its smallest: None only keeps it out of the one model of
        every family, not out of a run that touches it."""
        pick = PR_CHAT.get(family)
        return pick if pick in {m.id for m in members} else min(members, key=lambda m: (m.size, m.id)).id

    def _added(self, predicate) -> list[str]:
        """The models the change requires (those it adds, the kernel picks)
        that predicate accepts."""
        return [m for m in self.required if m in self.catalog and predicate(self.catalog[m])]

    def _touched(self, predicate) -> list[str]:
        """Models of the families the change touches, and the models it
        requires (those it adds, the kernel picks), that predicate accepts:
        every one of a --families family, one of a --one-model-families
        family (_pick among those this backend runs, so each suite that runs
        the family's models gets one)."""
        out = [m.id for m in self.catalog.values()
               if (m.family in self.families or m.id in self.required) and predicate(m)]
        for family in sorted(self.one_model_families):
            members = [m for m in self.catalog.values()
                       if m.family == family and predicate(m) and self.backend_serves(m.id)]
            if members:
                out.append(self._pick(family, members))
        return out

    def _api_touched(self) -> list[str]:
        """The pr tier's api models for the touched chat families: one per
        family (PR_CHAT's pick, else its smallest model this backend runs;
        none when PR_CHAT maps it to None), every model of an
        API_EVERY_TOUCHED_MODEL family (always in full: see there)."""
        out = []
        for family in sorted(self.touched_families):
            members = [m for m in self.catalog.values()
                       if m.family == family and is_chat(m) and self.backend_serves(m.id)]
            if not members:
                continue
            if family in API_EVERY_TOUCHED_MODEL:
                out += [m.id for m in members]
                continue
            if family in PR_CHAT and PR_CHAT[family] is None:
                # PR_CHAT leaves it out on purpose (another family's pick
                # covers its engine, or it is too large to repeat through
                # api; gpt-oss and deepseek-r1 also take the runner down there):
                # the chat suite tests it, and api only a model the change adds.
                continue
            out.append(self._pick(family, members))
        return out

    def api_capped(self) -> set[str]:
        """The api models that run only API_CAPPED_MODULES and the changed
        modules: on a broad change (more than API_BROAD_FAMILIES api picks of
        touched families, draft families aside), every pick except the OS
        pick (API_PR_BY_OS; with the stand-in panel its model, which api runs
        on both OSes instead), the server panel and the added models, and
        except the first other picks (family order) that bring the picks on
        the whole contract up to API_BROAD_MIN_FULL. Draft families' models
        are never picks here. Empty off the NPU pr tier and for a run that
        names its models."""
        if self.tier != "pr" or self.backend or self.only_models:
            return set()
        picks = [m for m in self._api_touched()
                 if self.catalog[m].family not in API_EVERY_TOUCHED_MODEL]
        if len(picks) <= API_BROAD_FAMILIES:
            return set()
        fixed = PANELS["model"] if self.panel == "model" else API_PR_BY_OS.get(self.host_os, [])
        keep = set(fixed) | set(PANELS["server"]) | set(self.required)
        full = [m for m in picks if m in keep]
        full += [m for m in picks if m not in keep][:max(0, API_BROAD_MIN_FULL - len(full))]
        return {m for m in picks if m not in full}

    def line_api_caps(self) -> dict[str, str]:
        """The api models a Test models line caps (--api-line, see
        API_LINE_FULL_MARK): model -> "core" (its core cases, the job's
        sensitive ones and the changed modules) or "shape" (one of the
        nightly's api list: API_CAPPED_MODULES and the changed modules). Of
        the line's models this job's api suite runs, in the line's order,
        the second and later of each family, draft models aside, bar those
        marked. Read when each model's turn comes, so a model that did not
        pull leaves its family's contract to the next. Empty off the NPU pr
        tier and without a line."""
        if not self.api_line or self.tier != "pr" or self.backend:
            return {}
        runs = set(self._suite("api"))
        first: set[str] = set()
        caps: dict[str, str] = {}
        for model in self.api_line:
            if model not in runs:
                continue
            # A draft model (base: the package it loads on top of) pairs a
            # target of its own with its drafter, whatever its family.
            info = self.catalog[model]
            family = info.family
            if not family or family in API_EVERY_TOUCHED_MODEL or info.base:
                continue
            if family not in first:
                first.add(family)
            elif model not in self.api_line_full:
                caps[model] = "shape" if model in SUITE_MODELS["api"]["full"] else "core"
        return caps

    def api_extra(self) -> list[str]:
        """The --api-extra-core models the api suite runs after the job's own
        list (suites/api.py: their core cases and the job's sensitive ones),
        in their order: chat models of the catalog this backend serves, an
        NPU run only, that the list does not hold (one it holds keeps its
        own selection), whatever --models names."""
        return self._api_extra(self._suite("api"))

    def _api_extra(self, listed: list[str]) -> list[str]:
        if self.backend:
            return []
        return [m for m in self.api_extra_core
                if m in self.catalog and m not in listed and self._serves(m) and is_chat(self.catalog[m])]

    def api_extra_ignored(self) -> list[tuple[str, str]]:
        """(model, why) for each --api-extra-core model api_extra leaves
        out, in their order: the run.py log header names them, so a model
        the nightly net meant to run that runs nowhere shows."""
        listed = self._suite("api")
        out = []
        for model_id in self.api_extra_core:
            if self.backend:
                why = f"the {self.backend} backend takes none"
            elif model_id not in self.catalog:
                why = "`flm list --json --filter all` does not list it on this machine"
            elif not is_chat(self.catalog[model_id]):
                why = "it is not a chat model"
            elif not self.backend_serves(model_id):
                why = "another backend runs it"
            elif model_id in self.unavailable:
                why = "it is not available here"
            elif model_id in listed:
                why = "the job's api list holds it, with its own cases"
            else:
                continue
            out.append((model_id, why))
        return out

    def chat(self) -> list[str]:
        # --models names exactly what to test, whatever the tier would pick.
        if self.only_models:
            return [m for m in dict.fromkeys(self.only_models + self.required)
                    if m in self.catalog and self._serves(m)
                    and is_chat(self.catalog[m])]
        if self.backend:
            models = [m for m in self.catalog.values()
                      if m.backend == self.backend and is_chat(m)]
            if self.tier == "full":
                return self._known(m.id for m in models)
            picked = []
            for family in sorted({m.family for m in models}):
                if family in PR_GPU_WHEN_TOUCHED and family not in self.touched_families:
                    continue
                members = [m for m in models if m.family == family]
                smallest = min(members, key=lambda m: (m.size, m.id))
                # The table's model, unless it left the family or the catalog.
                pick = PR_GPU.get(family)
                picked.append(pick if pick in {m.id for m in members} else smallest.id)
            return self._known(picked + self.required)
        if self.tier == "install":
            return self._known(INSTALL_CHAT + self._added(is_chat))
        chat_models = [m for m in self.catalog.values() if is_chat(m)]
        if self.tier == "full":
            return self._known(m.id for m in chat_models)
        # One model per family, unless the change reaches only its own, or a
        # panel stands in for them: one model per format (server, http), or
        # for a model change's shared code the stand-in alone (model).
        picked = list(PANELS[self.panel]) if self.panel and not self.families_only else []
        every = () if self.families_only or self.panel else sorted({m.family for m in chat_models})
        for family in every:
            if family in PR_CHAT:
                if PR_CHAT[family]:
                    picked.append(PR_CHAT[family])
            else:
                members = sorted((m for m in chat_models if m.family == family),
                                 key=lambda m: (m.size, m.id))
                picked.append(members[0].id)
        picked += self._touched(is_chat)
        return self._known(picked)

    def _pressure_touched(self, predicate) -> list[str]:
        """Representative models for touched code (kernel picks first, then one
        per touched family via _pick)."""
        out = [m for m in self.kernel_picks if m in self.catalog and predicate(self.catalog[m])]
        for family in sorted(self.touched_families):
            members = [m for m in self.catalog.values()
                       if m.family == family and predicate(m) and self.backend_serves(m.id)]
            if members:
                out.append(self._pick(family, members))
        return out

    def _pressure_nonchat_all(self) -> list[str]:
        if self.backend or self.tier == "install":
            return []
        explicit = [m for m in self.given if m in self.catalog and is_pressure_nonchat(self.catalog[m])]
        if self.only_models:
            explicit += [m for m in self.only_models if m in self.catalog and is_pressure_nonchat(self.catalog[m])]
        if self.tier == "full":
            listed = list(PRESSURE_NIGHTLY_NONCHAT_ROTATION.get(self.pressure_day, ()))
            return self._known(explicit + listed)
        if explicit:
            return self._known(explicit)
        if self.only_models:
            return []
        return self._known(self._pressure_touched(is_pressure_nonchat))

    def pressure_nonchat(self) -> list[str]:
        """Non-chat models (ASR, embedding, rerank, TTS) for the light pressure loop."""
        return self._pressure_nonchat_all()[:PRESSURE_NONCHAT_MAX_MODELS]

    def pressure_nonchat_left_out(self) -> list[str]:
        """Non-chat models pressure_nonchat() leaves out for its cap."""
        return self._pressure_nonchat_all()[PRESSURE_NONCHAT_MAX_MODELS:]

    def pressure_is_weekly_soak(self) -> bool:
        """Whether this run uses the Sunday weekly longer soak (30-45 min)."""
        return not self.backend and self.tier == "full" and self.pressure_day == PRESSURE_WEEKLY_SOAK_DAY

    def pressure_soaks(self, model_id: str) -> bool:
        """Whether the pressure suite hammers model_id for the weekly soak's
        length: on the soak day, its model alone (PRESSURE_NIGHTLY_ROTATION's
        Sunday). Any other model a Sunday run hammers (a --pressure-first
        one, one the run requires) gets the usual length."""
        return (self.pressure_is_weekly_soak()
                and model_id in PRESSURE_NIGHTLY_ROTATION.get(PRESSURE_WEEKLY_SOAK_DAY, ()))

    def _pressure_all(self) -> list[str]:
        if self.backend or self.tier == "install":
            return []
        # --pressure-first ahead of the usual picks: the nightly's Windows
        # catch-up (see PRESSURE_PR_FALLBACK above). On the weekly soak day
        # after them instead: the soak model keeps its slot, so both OSes
        # soak the same model, and runs first, on a fresh server, as on
        # Linux, where no catch-up runs.
        if self.pressure_is_weekly_soak():
            return self._known(self._pressure_picks() + self._pressure_first())
        return self._known(self._pressure_first() + self._pressure_picks())

    def _pressure_first(self) -> list[str]:
        """The --pressure-first models the suite can hammer: NPU chat models
        of the catalog this backend serves, in their order."""
        return [m for m in self.pressure_first
                if m in self.catalog and is_chat(self.catalog[m]) and self.backend_serves(m)]

    def pressure_first_ignored(self) -> list[tuple[str, str]]:
        """(model, why) for each --pressure-first model this run cannot
        hammer, whatever the cap: _pressure_first() leaves it out, or
        _known() does (--models, a model not pulled), or the run hammers
        no chat model; suites/pressure.py warns of each. One the cap leaves
        out is pressure_left_out()'s."""
        out = []
        for model_id in self.pressure_first:
            if model_id not in self.catalog:
                out.append((model_id, "`flm list --json --filter all` does not list it on this machine"))
            elif not is_chat(self.catalog[model_id]):
                out.append((model_id, "it is not a chat model"))
            elif not self.backend_serves(model_id):
                out.append((model_id, "another backend runs it"))
            elif self.backend or self.tier == "install":
                out.append((model_id, f"{f'a --backend {self.backend} run' if self.backend else 'the install tier'} "
                                      f"hammers no chat model"))
            elif model_id in self.unavailable:
                out.append((model_id, "this run could not pull it, or it is larger than the runner holds"))
            elif not self._known([model_id]):
                out.append((model_id, "--models leaves it out"))
        return out

    def _pressure_picks(self) -> list[str]:
        """The chat models a run hammers without --pressure-first, in order."""
        explicit = [m for m in self.given if m in self.catalog and is_chat(self.catalog[m])]
        if self.only_models:
            explicit += [m for m in self.only_models if m in self.catalog and is_chat(self.catalog[m])]
        if self.tier == "full":
            listed = list(PRESSURE_NIGHTLY_ROTATION.get(self.pressure_day, ()))
            return self._known(explicit + listed)
        if explicit:
            return self._known(explicit)
        if self.only_models:
            return []
        # Fall back to representative touched chat models (kernel picks first,
        # then one per touched family) so PRs without a Test models line still
        # get pressure coverage.
        touched = self._known(self._pressure_touched(is_chat))
        if touched:
            return touched
        # Shared server/runtime/launchlib changes with no touched family and no
        # non-chat pressure target hammer one small fallback model (never with
        # families_only or the model stand-in panel, preserving StandInPanel).
        if not self.families_only and self.panel != "model" and not self.pressure_nonchat():
            return self._known(PRESSURE_PR_FALLBACK)
        return []

    def pressure(self) -> list[str]:
        """The chat models the pressure suite hammers (up to PRESSURE_MAX_MODELS).

        With --pr-fail-fast (a pull request's run) the same models,
        smallest first by size_with_base() (ties keep their order): a
        failure of the smaller one shows sooner, and suites/pressure.py then
        stops hammering. Only the capped list is sorted, so which models
        run, and pressure_left_out(), are the same either way (the Test
        models line's first ones); sorted before the cap, a smaller model
        listed later would push the one the change is about out."""
        models = self._pressure_all()[:PRESSURE_MAX_MODELS]
        if self.pr_fail_fast:
            models = sorted(models, key=self.size_with_base)
        return models

    def pressure_left_out(self) -> list[str]:
        """The chat models pressure() leaves out for its cap."""
        return self._pressure_all()[PRESSURE_MAX_MODELS:]

    def size_with_base(self, model_id: str) -> float:
        """A model's catalog size plus its base's: a draft (DFlash or MTP)
        loads its target too, so qwen4-dflash2:35b-a3b is 0.43 GB of draft
        on a 45 GB target. The same sum as missing()'s download cost when
        neither is installed, but whatever is installed (and not the
        catalog's footprint field, which load_catalog does not read)."""
        model = self.catalog.get(model_id)
        if model is None:
            return 0.0
        base = self.catalog.get(model.base) if model.base else None
        return model.size + (base.size if base is not None else 0.0)

    def hammers(self, model_id: str) -> bool:
        """Whether the pressure suite hammers this chat model in this run:
        always, but with --pressure-hammer off only a --pressure-hammer-keep
        model (see PRESSURE_PR_FALLBACK above)."""
        return self.pressure_hammer or model_id in self.pressure_hammer_keep

    def pressure_partner(self, model_id: str) -> str:
        """The model the pressure suite switches model_id to and back, "" for none."""
        return next((m for m in PRESSURE_PARTNERS
                     if m != model_id and m in self.catalog and self._serves(m)), "")

    def suite(self, name: str) -> list[str]:
        """Models for a suite with a fixed list in SUITE_MODELS; for api,
        then the --api-extra-core models (api_extra)."""
        if name == "pressure":
            return list(dict.fromkeys(self.pressure() + self.pressure_nonchat()))
        models = self._suite(name)
        return models + self._api_extra(models) if name == "api" else models

    def _suite(self, name: str) -> list[str]:
        if self.backend and name in BACKEND_SUITES:
            return self.chat()
        table = SUITE_MODELS[name]
        listed = table[self.tier]
        if (name == "api" and self.tier == "pr" and self.host_os in API_PR_BY_OS
                and not self.only_models):
            listed = API_PR_BY_OS[self.host_os]
        if self.families_only:
            listed = []
        elif self.panel == "model":
            # The stand-in for a model change's shared code: api and
            # prefix_cache run it on both OSes in place of their fixed lists;
            # every other fixed list is left out, as families_only leaves it.
            listed = PANELS["model"] if name in STAND_IN_SUITES else []
        elif name == "asr_chat" and self.panel:
            listed = PANEL_ASR_CHAT + (ASR_CHAT_SPEECH if self.asr_full else [])
        if listed is None:  # full tier: derive from the catalog
            listed = {
                "asr_chat": [m.id for m in self.catalog.values()
                             if m.asr and m.family not in TRANSCRIBE_FAMILIES],
                "embedding": self._families(EMBEDDING_FAMILIES),
                "rerank": [m.id for m in self.catalog.values() if m.family in RERANK_FAMILIES],
                "tts": [m.id for m in self.catalog.values() if m.family in TTS_FAMILIES],
                "decision": [m.id for m in self.catalog.values() if is_decision(m)],
                "whisper": [m.id for m in self.catalog.values() if m.family in TRANSCRIBE_FAMILIES],
            }[name]
        extra = []
        if self.tier == "install":
            extra = {
                "asr_chat": self._added(lambda m: m.asr and m.family not in TRANSCRIBE_FAMILIES),
                "decision": self._added(is_decision),
                "embedding": self._added(lambda m: m.family in EMBEDDING_FAMILIES),
                "rerank": self._added(lambda m: m.family in RERANK_FAMILIES),
                "tts": self._added(lambda m: m.family in TTS_FAMILIES),
                "whisper": self._added(lambda m: m.family in TRANSCRIBE_FAMILIES),
            }.get(name, [])
        elif self.tier == "pr":
            extra = {
                # A chat model the change adds, or a kernel pick, gets the api
                # and prefix_cache suites as well as chat, on both OSes, like a
                # touched family.
                "api": self._api_touched() + self._added(is_chat),
                # families_only: no fixed model stands in for the touched
                # families, so they get prefix_cache on their api picks. With
                # a panel, the stand-in included, only the added models join
                # the list (the stand-in's model in place of the fixed one):
                # the touched families' picks (every model of a draft family)
                # would lengthen rest, the critical path of a pull request
                # that runs a panel (run.py CHAT_PANEL_EXTRA).
                "prefix_cache": (self._api_touched() if self.families_only else []) + self._added(is_chat),
                "asr_chat": self._touched(lambda m: m.asr and m.family not in TRANSCRIBE_FAMILIES),
                "decision": self._touched(is_decision),
                "embedding": self._touched(lambda m: m.family in EMBEDDING_FAMILIES),
                "rerank": self._touched(lambda m: m.family in RERANK_FAMILIES),
                "tts": self._touched(lambda m: m.family in TTS_FAMILIES),
                "whisper": self._touched(lambda m: m.family in TRANSCRIBE_FAMILIES),
            }.get(name, [])
        else:
            # The full tier derives the other lists from the catalog, which
            # holds the added models already.
            extra = {
                "api": self._added(is_chat),
                "prefix_cache": self._added(is_chat),
            }.get(name, [])
        return self._known(list(listed) + extra)

    def planned(self, suites) -> list[str]:
        """Every model the named suites will load, in order, without repeats."""
        ids: list[str] = []
        for name in suites:
            if name == "chat":
                ids += self.chat()
            elif name == "asr":
                ids += self.suite("whisper") + self.suite("asr_chat")
            elif name == "pressure":
                models = self.pressure()
                # A partner only for a model the run hammers: no other case
                # switches models.
                ids += models + [p for p in map(self.pressure_partner, filter(self.hammers, models)) if p]
                ids += self.pressure_nonchat()
            elif name in SUITE_MODELS:
                ids += self.suite(name)
        return list(dict.fromkeys(ids))

    def missing(self, suites, everything: bool = False) -> list[str]:
        """The planned models this machine lacks (every planned one if
        everything), cheapest download first.

        Cheapest first, so a download budget that runs out leaves the fewest
        models untested. A model's download includes its base when that is
        missing too: a 270 MB DFlash draft can bring a 9 GB target with it.
        """
        planned = self.planned(suites)
        lacking = [m for m in planned
                   if everything or self.catalog[m].installed is not True]

        def cost(model_id: str) -> float:
            model = self.catalog[model_id]
            base = self.catalog.get(model.base)
            extra = base.size if base is not None and base.installed is not True else 0.0
            return model.size + extra

        return sorted(lacking, key=lambda m: (cost(m), planned.index(m)))

    def model(self, model_id: str) -> Model:
        return self.catalog.get(model_id) or Model(id=model_id)
