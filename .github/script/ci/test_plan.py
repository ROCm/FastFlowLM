"""Tests for npu_test/plan.py's tables: python3 .github/script/ci/test_plan.py

Here rather than beside npu_test so the changes job runs them with the
change-detection tests: both tables must follow src/model_list.json."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import changes  # noqa: E402
from npu_test.plan import (API_BROAD_FAMILIES, API_BROAD_MIN_FULL, API_EVERY_TOUCHED_MODEL,  # noqa: E402
                            API_LINE_FULL_MARK, API_PR_BY_OS,  # noqa: E402
                            ENGLISH_ONLY_FAMILIES,  # noqa: E402
                            NON_CHAT_FAMILIES,  # noqa: E402
                            PANELS, PR_CHAT, TRANSCRIBE_FAMILIES, WHISPER_FAMILIES, Model, Plan)
from npu_test.plan import (ASR_CHAT_SPEECH, PANEL_ASR_CHAT,  # noqa: E402
                            PRESSURE_MAX_MODELS, PRESSURE_NIGHTLY_NONCHAT_ROTATION,
                            PRESSURE_NIGHTLY_ROTATION, PRESSURE_NONCHAT_MAX_MODELS,
                            PRESSURE_PARTNERS, PRESSURE_PR_FALLBACK,
                            PRESSURE_WEEKLY_SOAK_DAY, SUITE_MODELS,
                            is_chat, is_pressure_nonchat, pressure_nonchat_kind)
from npu_test.suites import serving  # noqa: E402


def real_catalog() -> dict[str, dict]:
    return changes.load_catalog((changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8"))


# PR_CHAT entries that landed before their family's catalog entry, back when
# every family needed one (a model's pull request cannot carry the line:
# npu_test/ is in devkit_swap.py's SWAP_CI_PATHS). A new family needs no line
# now; drop a family here once its entry is in src/model_list.json.
PR_CHAT_AHEAD_OF_CATALOG = {"minicpm-v-4.7-bf16", "minicpm-v-4.7-q80", "qwen3.5-dflash2", "flint1.1",
                            "muse-glimmer1.5", "muse-glimmer1.5-dflash2"}


class Tables(unittest.TestCase):
    def test_pr_chat_names_only_catalog_chat_families(self):
        """A new family needs no PR_CHAT line, so its pull request need not
        edit npu_test/ (SWAP_CI_PATHS) and can carry its swap: missing, it
        gets its smallest model on every pull request (plan.py). If that
        model is too large to load on every pull request, set the family to
        None afterwards, in a CI-only pull request (no swap). A line must
        still name an NPU chat family of the catalog."""
        cat = real_catalog()
        npu = {changes.family_of(e) for mid, e in cat.items() if not changes.runs_on_gpu(mid, e)}
        self.assertEqual(set(PR_CHAT) - npu - PR_CHAT_AHEAD_OF_CATALOG, set())
        self.assertEqual(set(PR_CHAT) & NON_CHAT_FAMILIES, set())

    def test_whisper_models_are_not_expected_in_v1_models(self):
        """The serving suite leaves them out of /v1/models by catalog name."""
        for model_id, entry in real_catalog().items():
            if changes.family_of(entry) in WHISPER_FAMILIES:
                with self.subTest(model=model_id):
                    self.assertIn(model_id.split(":")[0], serving.NOT_LISTED)

    def test_pr_chat_models_are_npu_models_of_their_family(self):
        cat = real_catalog()
        for family, model in PR_CHAT.items():
            if model is None:
                continue
            with self.subTest(family=family):
                self.assertIn(model, cat)
                self.assertEqual(changes.family_of(cat[model]), family)
                self.assertFalse(changes.runs_on_gpu(model, cat[model]))

    def test_the_asr_chat_lists_are_npu_chat_models_with_audio(self):
        """Plan._known drops an id the catalog lacks without a word, so a
        renamed model would quietly end what these lists cover. The speech
        models are the gemma4e and gemma4-12b ones a panel leaves out, and
        with the panel's they make up the whole pr tier's list."""
        cat = real_catalog()
        for name, models in (("pr", SUITE_MODELS["asr_chat"]["pr"]), ("panel", PANEL_ASR_CHAT),
                             ("speech", ASR_CHAT_SPEECH)):
            for model in models:
                with self.subTest(list=name, model=model):
                    self.assertIn(model, cat)
                    self.assertTrue(cat[model].get("asr"))
                    self.assertFalse(changes.runs_on_gpu(model, cat[model]))
                    self.assertNotIn(changes.family_of(cat[model]), NON_CHAT_FAMILIES)
        for model in ASR_CHAT_SPEECH:
            with self.subTest(speech=model):
                self.assertIn(changes.family_of(cat[model]), {"gemma4e", "gemma4-12b"})
        self.assertEqual(PANEL_ASR_CHAT + ASR_CHAT_SPEECH, SUITE_MODELS["asr_chat"]["pr"])

    def test_the_whole_pr_tier_loads_gemma4_12b(self):
        """A pull request that runs a panel, and its merge queue entry, load
        gemma4-it:12b in no suite (PANEL_ASR_CHAT), so the whole pr tier (a
        change with no panel, a push to main the queue did not test) must load
        it: its audio path in asr_chat above all, which no other suite runs.
        The nightly's full tier loads it whatever changed."""
        models = runner_catalog(real_catalog())
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(models, "pr", [], host_os=host)
                self.assertIn("gemma4-it:12b", p.suite("asr_chat"))
                self.assertIn("gemma4-it:12b", p.planned(["chat", "asr"]))
                panel = Plan(models, "pr", [], host_os=host, panel="server")
                self.assertNotIn("gemma4-it:12b", panel.planned(["chat", "asr"]))

    def test_pressure_rotation_and_fallback_are_in_the_catalog(self):
        """Every nightly pressure rotation model and PR fallback model must be
        an NPU catalog entry of the right kind, covering UTC weekdays 0..6."""
        cat = real_catalog()
        models = runner_catalog(cat)
        self.assertEqual(set(PRESSURE_NIGHTLY_ROTATION), set(range(7)))
        self.assertEqual(set(PRESSURE_NIGHTLY_NONCHAT_ROTATION), set(range(7)))
        for day in range(7):
            chat_ids = PRESSURE_NIGHTLY_ROTATION[day]
            nonchat_ids = PRESSURE_NIGHTLY_NONCHAT_ROTATION[day]
            if day == PRESSURE_WEEKLY_SOAK_DAY:
                self.assertEqual(len(chat_ids), 1)
                self.assertEqual(nonchat_ids, ())
            else:
                self.assertEqual(len(chat_ids), 2)
                self.assertEqual(len(nonchat_ids), 1)
            for mid in chat_ids:
                with self.subTest(day=day, chat=mid):
                    self.assertIn(mid, cat)
                    self.assertFalse(changes.runs_on_gpu(mid, cat[mid]))
                    self.assertTrue(is_chat(models[mid]))
            for mid in nonchat_ids:
                with self.subTest(day=day, nonchat=mid):
                    self.assertIn(mid, cat)
                    self.assertFalse(changes.runs_on_gpu(mid, cat[mid]))
                    self.assertTrue(is_pressure_nonchat(models[mid]))
        for mid in PRESSURE_PR_FALLBACK:
            with self.subTest(fallback=mid):
                self.assertIn(mid, cat)
                self.assertFalse(changes.runs_on_gpu(mid, cat[mid]))
                self.assertTrue(is_chat(models[mid]))


def plan(tier="pr", families=(), **kw) -> Plan:
    cat = {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="big:120b", family="big", size=120e9),
        Model(id="big:8b", family="big", size=8e9),
        Model(id="d3:lite", family="d3", size=0.8e9),
        Model(id="d3:huge", family="d3", size=60e9),
        Model(id="nemotron3.5-bolt-dflash:e4b", family="gemma4e-dflash", size=9e9),
        Model(id="nemotron3.5-bolt-dflash-flash:e4b", family="gemma4e-dflash-flash", size=9e9),
        Model(id="new-oga-hipep:70b", family="qwen3", size=70e9, backend="oga-hipep"),
        Model(id="qwen3.5-oga-hipep:9b", family="qwen3.5", size=7.5e9, backend="oga-hipep"),
    )}
    return Plan(cat, tier, list(families), **kw)


class Required(unittest.TestCase):
    def test_transcription_models_join_the_whisper_list_not_chat(self):
        """A transcription-only model (TRANSCRIBE_FAMILIES) is the server's
        -a model: the asr suite's whisper list, never chat or asr_chat."""
        cat = {m.id: m for m in (
            Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
            Model(id="whisper-v3:turbo", family="whisper-v3", size=0.6e9, asr=True),
            Model(id="cohere-transcribe2:nano", family="cohere-transcribe2", size=0.9e9, asr=True),
            Model(id="parakeet-tdt-v2:0.6b", family="parakeet-tdt-v2", size=0.6e9, asr=True),
            Model(id="parakeet-tdt-v3:0.6b", family="parakeet-tdt-v3", size=0.6e9, asr=True),
            Model(id="gemma4-it:e2b", family="gemma4e", size=3e9, asr=True),
        )}
        for family, tag in (("cohere-transcribe2", "cohere-transcribe2:nano"),
                            ("parakeet-tdt-v2", "parakeet-tdt-v2:0.6b"),
                            ("parakeet-tdt-v3", "parakeet-tdt-v3:0.6b")):
            for tier in ("pr", "full"):
                with self.subTest(family=family, tier=tier):
                    p = Plan(cat, tier, [family])
                    self.assertIn(tag, p.suite("whisper"))
                    self.assertNotIn(tag, p.suite("asr_chat"))
                    self.assertNotIn(tag, p.chat())
            self.assertNotIn(tag, Plan(cat, "pr", []).suite("whisper"))

    def test_tts_models_join_the_tts_suite_not_chat(self):
        """A text-to-speech model is served alone and tested by the tts suite:
        never by chat, on a pull request only when its family is touched or
        it is added, and always on the full tier."""
        cat = {m.id: m for m in (
            Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
            Model(id="qwen3-tts:1.7b-customvoice", family="qwen3-tts", size=2.7e9, labels=["tts"]),
            Model(id="qwen3-tts:1.7b-base", family="qwen3-tts", size=2.7e9, labels=["tts"]),
        )}
        both = ["qwen3-tts:1.7b-customvoice", "qwen3-tts:1.7b-base"]
        for tier in ("install", "pr", "full"):
            with self.subTest(tier=tier):
                chat = Plan(cat, tier, ["qwen3-tts"]).chat()
                self.assertFalse(set(both) & set(chat))
        self.assertEqual(Plan(cat, "pr", []).suite("tts"), [])
        self.assertEqual(sorted(Plan(cat, "pr", ["qwen3-tts"]).suite("tts")), sorted(both))
        self.assertEqual(sorted(Plan(cat, "full", []).suite("tts")), sorted(both))

    def test_reranking_models_join_the_rerank_suite_not_chat(self):
        """A reranking model is served alone and tested by the rerank suite:
        never by chat, on a pull request only when its family is touched or
        it is added, and always on the full tier. No such model, no run."""
        cat = {m.id: m for m in (
            Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
            Model(id="qwen3-reranker:8b", family="qwen3-reranker", size=8e9),
        )}
        for tier in ("install", "pr", "full"):
            with self.subTest(tier=tier):
                self.assertNotIn("qwen3-reranker:8b", Plan(cat, tier, ["qwen3-reranker"]).chat())
        self.assertEqual(Plan(cat, "pr", []).suite("rerank"), [])
        self.assertEqual(Plan(cat, "install", []).suite("rerank"), [])
        self.assertEqual(Plan(cat, "pr", ["qwen3-reranker"]).suite("rerank"), ["qwen3-reranker:8b"])
        self.assertEqual(Plan(cat, "pr", [], required=["qwen3-reranker:8b"]).suite("rerank"), ["qwen3-reranker:8b"])
        self.assertEqual(Plan(cat, "install", [], required=["qwen3-reranker:8b"]).suite("rerank"),
                         ["qwen3-reranker:8b"])
        self.assertEqual(Plan(cat, "full", []).suite("rerank"), ["qwen3-reranker:8b"])
        for tier in ("install", "pr", "full"):
            with self.subTest(tier=tier):
                self.assertEqual(plan(tier, families=["qwen3-reranker"]).suite("rerank"), [])

    def test_dflash_tags_join_the_api_suite_when_touched(self):
        bolt = plan(families=["gemma4e-dflash"])
        self.assertIn("nemotron3.5-bolt-dflash:e4b", bolt.suite("api"))

        flash = plan(families=["gemma4e-dflash-flash"])
        self.assertIn("nemotron3.5-bolt-dflash-flash:e4b", flash.suite("api"))

        untouched = plan()
        self.assertNotIn("nemotron3.5-bolt-dflash:e4b", untouched.suite("api"))
        self.assertNotIn("nemotron3.5-bolt-dflash-flash:e4b", untouched.suite("api"))

    def test_a_touched_chat_family_joins_the_api_suite_with_one_model(self):
        """changes.py runs api for every chat family a change touches; the pr
        tier then adds one model of each (PR_CHAT's pick, else its smallest
        NPU model) on both OSes, every model of a draft family, and nothing
        for an untouched or non-chat family."""
        self.assertEqual(plan().suite("api"), ["qwen3:0.6b"])
        for host in ("", "linux", "windows"):
            with self.subTest(host=host):
                api = plan(families=["big"], host_os=host).suite("api")
                self.assertIn("big:8b", api)
                self.assertNotIn("big:120b", api)
        # PR_CHAT's pick, and never the family's GPU entry.
        self.assertEqual(plan(families=["qwen3"], host_os="linux").suite("api"), ["qwen3:0.6b"])
        self.assertNotIn("new-oga-hipep:70b", plan(families=["qwen3"]).suite("api"))
        # A decision family is no chat family.
        self.assertEqual(plan(families=["d3"]).suite("api"), ["qwen3:0.6b"])
        # The full tier keeps its own list.
        self.assertNotIn("big:8b", plan("full", families=["big"]).suite("api"))
        # A family PR_CHAT leaves out (None) adds none: another family's pick
        # covers its engine, or it is too large, or it takes the runner down in
        # api (gpt-oss, deepseek-r1). A qwen3 engine change runs qwen3:0.6b.
        cat = {m.id: m for m in (
            Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
            Model(id="qwen3-it:4b", family="qwen3-it", size=4e9),
            Model(id="qwen3-tk:4b", family="qwen3-tk", size=4e9),
            Model(id="deepseek-r1-0528:8b", family="deepseek-r1-0528", size=5e9),
            Model(id="deepseek-r1:8b", family="deepseek-r1", size=5e9),
            Model(id="llama3.2:1b", family="llama3", size=1e9),
            Model(id="gpt-oss:20b", family="gpt-oss", size=20e9),
            Model(id="qwen4:80b", family="qwen4", size=45e9),
        )}
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                qwen3 = ["qwen3", "qwen3-it", "qwen3-tk", "deepseek-r1-0528"]
                self.assertEqual(Plan(cat, "pr", qwen3, host_os=host).suite("api"), ["qwen3:0.6b"])
                api = Plan(cat, "pr", ["gpt-oss", "deepseek-r1", "llama3", "qwen4"], host_os=host).suite("api")
                self.assertIn("llama3.2:1b", api)
                for m in ("gpt-oss:20b", "deepseek-r1:8b", "qwen4:80b"):
                    self.assertNotIn(m, api)
        # A model the change adds still runs api, whatever PR_CHAT says.
        self.assertIn("gpt-oss:20b", Plan(cat, "pr", ["gpt-oss"], required=["gpt-oss:20b"]).suite("api"))

    def test_a_broad_change_caps_the_api_picks(self):
        """Past API_BROAD_FAMILIES touched-family picks (draft families
        aside), only the OS pick, the server panel, the draft families'
        models and the added models keep the full api contract; the other
        picks are capped (api_capped). A narrow change, another tier, a GPU
        backend and a run that names its models cap nothing here (a Test
        models line caps a family's later models instead: LineApiCaps)."""
        n = API_BROAD_FAMILIES + 1
        models = [Model(id=f"fam{i}:1b", family=f"fam{i}", size=1e9) for i in range(n)]
        models += [Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
                   Model(id="gemma4-it:e2b", family="gemma4e", size=3e9),
                   Model(id="qwen3.5:0.8b", family="qwen3.5", size=0.8e9),
                   Model(id="nemotron3.5-bolt-dflash:e4b", family="gemma4e-dflash", size=9e9),
                   Model(id="new:2b", family="newfam", size=2e9)]
        cat = {m.id: m for m in models}
        broad = [f"fam{i}" for i in range(n)] + ["qwen3", "qwen3.5", "gemma4e-dflash"]
        p = Plan(cat, "pr", broad, host_os="windows", required=["new:2b"])
        capped = p.api_capped()
        # qwen3 and qwen3.5 are kept (server panel); the first other picks in
        # family order make the whole-contract picks up to API_BROAD_MIN_FULL.
        topped = [f"fam{i}:1b" for i in range(API_BROAD_MIN_FULL - 2)]
        self.assertEqual(capped, {f"fam{i}:1b" for i in range(n)} - set(topped))
        # Every pick still runs the api suite, capped or not.
        api = p.suite("api")
        for m in ["qwen3:0.6b", "qwen3.5:0.8b", "nemotron3.5-bolt-dflash:e4b", "new:2b"] + sorted(capped):
            self.assertIn(m, api)
        # The same picks through --one-model-families (a pull request's frontend-only
        # change); on Linux too qwen3:0.6b keeps the full contract (the server panel).
        self.assertEqual(Plan(cat, "pr", [], host_os="linux", one_model_families=broad).api_capped(),
                         {f"fam{i}:1b" for i in range(n)} - set(topped))
        # A families_only change to frontends outside the panel still keeps
        # API_BROAD_MIN_FULL picks on the whole contract, not none.
        only = Plan(cat, "pr", [], host_os="windows", families_only=True,
                    one_model_families=[f"fam{i}" for i in range(n)])
        self.assertEqual(len(only.api_capped()), n - API_BROAD_MIN_FULL)
        self.assertEqual(set(only.suite("api")) - only.api_capped(),
                         {f"fam{i}:1b" for i in range(API_BROAD_MIN_FULL)})
        # At the threshold, or off the NPU pr tier, nothing is capped.
        narrow = [f"fam{i}" for i in range(API_BROAD_FAMILIES)]
        self.assertEqual(Plan(cat, "pr", narrow, host_os="windows").api_capped(), set())
        self.assertEqual(Plan(cat, "full", broad, host_os="windows").api_capped(), set())
        self.assertEqual(Plan(cat, "pr", broad, host_os="windows", only_models=["fam0:1b"]).api_capped(), set())
        # Draft families do not count toward the threshold.
        self.assertEqual(Plan(cat, "pr", narrow + ["gemma4e-dflash"], host_os="windows").api_capped(), set())

    def test_the_pr_tier_api_suite_runs_one_model_per_os(self):
        """Each OS runs the api suite with one of the two models; the full
        tier, a run that names no OS and one that names its models keep both."""
        cat = {m.id: m for m in (
            Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
            Model(id="gemma4-it:e2b", family="gemma4e", size=3e9),
            Model(id="nemotron3.5-bolt-dflash:e4b", family="gemma4e-dflash", size=9e9),
        )}
        self.assertEqual(Plan(cat, "pr", [], host_os="linux").suite("api"), ["gemma4-it:e2b"])
        self.assertEqual(Plan(cat, "pr", [], host_os="windows").suite("api"), ["qwen3:0.6b"])
        # A run that names its models keeps the full pr list to pick from.
        self.assertEqual(Plan(cat, "pr", [], host_os="linux", only_models=["qwen3:0.6b"]).suite("api"),
                         ["qwen3:0.6b"])
        self.assertEqual(Plan(cat, "pr", []).suite("api"), ["qwen3:0.6b", "gemma4-it:e2b"])
        self.assertEqual(Plan(cat, "full", [], host_os="linux").suite("api"),
                         ["qwen3:0.6b", "gemma4-it:e2b"])
        # A touched dflash family still joins on both OSes.
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                self.assertIn("nemotron3.5-bolt-dflash:e4b",
                              Plan(cat, "pr", ["gemma4e-dflash"], host_os=host).suite("api"))

    def test_a_new_model_runs_even_when_its_family_is_not_touched(self):
        p = plan(required=["big:120b", "d3:huge"])
        # "big" is in no PR_CHAT entry, so it gets its smallest model too.
        self.assertEqual(p.chat(), ["big:8b", "qwen3:0.6b", "big:120b"])
        self.assertEqual(plan().chat(), ["big:8b", "qwen3:0.6b"])
        self.assertEqual(p.suite("decision"), ["d3:lite", "d3:huge"])
        self.assertEqual(p.missing(["chat", "decision"])[-1], "big:120b")

    def test_a_family_missing_from_pr_chat_is_never_untested(self):
        """What lets a new family land without a PR_CHAT line: its smallest
        model runs on every pull request, even one whose change information
        names no family (every engine restaged, or the changed files unknown),
        so a swap of its engine is always tested."""
        self.assertIn("big:8b", plan().chat())
        self.assertIn("big:8b", plan(families=[], required=[]).chat())
        # Its own pull request runs every model it adds besides.
        p = plan(families=["big"], required=["big:120b", "big:8b"])
        self.assertEqual(sorted(p.chat()), ["big:120b", "big:8b", "qwen3:0.6b"])

    def test_every_tier_tests_a_new_model(self):
        for tier in ("install", "pr", "full"):
            with self.subTest(tier=tier):
                p = plan(tier, required=["big:120b", "d3:huge"])
                self.assertIn("big:120b", p.planned(["chat"]))
                self.assertIn("d3:huge", p.planned(["decision"]))
        self.assertEqual(plan("install").planned(["chat", "decision"]), ["qwen3:0.6b", "d3:lite"])

    def test_a_new_chat_model_runs_every_chat_suite(self):
        """A chat model the change adds runs chat, prefix_cache and api (on
        both OSes, on the pr and full tiers); a decision model only its own
        suite."""
        for tier in ("pr", "full"):
            for host in ("", "linux", "windows"):
                with self.subTest(tier=tier, host=host):
                    p = plan(tier, required=["big:120b", "d3:huge"], host_os=host)
                    for suite in ("api", "prefix_cache"):
                        self.assertIn("big:120b", p.suite(suite))
                        self.assertNotIn("d3:huge", p.suite(suite))
                    self.assertIn("big:120b", p.planned(["chat", "prefix_cache", "api"]))
        self.assertEqual(plan().suite("prefix_cache"), ["qwen3:0.6b"])
        # The install tier runs neither.
        p = plan("install", required=["big:120b"])
        self.assertEqual((p.suite("api"), p.suite("prefix_cache")), ([], []))
        # A GPU model it adds is the GPU run's.
        self.assertNotIn("new-oga-hipep:70b", plan(required=["new-oga-hipep:70b"]).suite("prefix_cache"))

    def test_a_new_model_runs_past_models(self):
        p = plan(only_models=["qwen3:0.6b"], required=["big:120b"])
        self.assertEqual(p.chat(), ["qwen3:0.6b", "big:120b"])

    def test_a_new_gpu_model_runs_beside_the_default_one(self):
        p = plan(only_models=["qwen3.5-oga-hipep:9b"], backend="oga-hipep",
                 required=["new-oga-hipep:70b"])
        self.assertEqual(p.chat(), ["qwen3.5-oga-hipep:9b", "new-oga-hipep:70b"])
        self.assertEqual(p.suite("api"), p.chat())
        # The NPU run leaves the GPU model to its own job.
        npu = plan(required=["new-oga-hipep:70b"])
        self.assertNotIn("new-oga-hipep:70b", npu.chat())
        self.assertFalse(npu.backend_serves("new-oga-hipep:70b"))

    def test_a_required_gpu_model_runs_beside_each_familys_pick(self):
        """A GPU backend run without --models tests PR_GPU's pick of each
        family (gemma3's only when touched), and the models the change adds or
        edits, on every tier."""
        cat = {m.id: m for m in (
            Model(id="qwen3.8-oga-hipep:27b", family="qwen3.5", size=17e9, backend="oga-hipep"),
            Model(id="qwen3.5-oga-hipep:9b", family="qwen3.5", size=7.5e9, backend="oga-hipep"),
            Model(id="gemma3-oga-hipep:4b", family="gemma3", size=4e9, backend="oga-hipep"),
            Model(id="gemma3-oga-hipep:27b", family="gemma3", size=20e9, backend="oga-hipep"),
            Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        )}

        def chat(tier, families=(), required=()):
            return Plan(cat, tier, list(families), backend="oga-hipep", required=list(required)).chat()

        self.assertEqual(chat("pr"), ["qwen3.8-oga-hipep:27b"])
        self.assertEqual(chat("pr", ["gemma3"]), ["gemma3-oga-hipep:4b", "qwen3.8-oga-hipep:27b"])
        for tier in ("install", "pr"):
            with self.subTest(tier=tier):
                self.assertEqual(chat(tier, required=["gemma3-oga-hipep:27b", "qwen3:0.6b"]),
                                 ["qwen3.8-oga-hipep:27b", "gemma3-oga-hipep:27b"])
        self.assertEqual(len(chat("full")), 4)
        # A PR_GPU model gone from the catalog: the family's smallest stands in.
        del cat["qwen3.8-oga-hipep:27b"]
        self.assertEqual(chat("pr"), ["qwen3.5-oga-hipep:9b"])


def decision_plan(tier="pr", families=(), **kw) -> Plan:
    cat = {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="d3:lite", family="d3", size=0.8e9, labels=["decision"]),
        Model(id="d3:turbo", family="d3", size=16e9, labels=["decision"]),
        Model(id="d1-omni:600m", family="d1", size=0.9e9, labels=["decision"]),
        Model(id="d1:2b", family="d1", size=2.4e9, labels=["decision"]),
        # A decision family no table here names: its label routes it.
        Model(id="d9:1b", family="d9", size=1e9, labels=["decision"]),
    )}
    return Plan(cat, tier, list(families), **kw)


def fo_catalog() -> dict:
    return {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="gemma4-it:e2b", family="gemma4e", size=5e9),
        Model(id="lfm3:1.7b", family="lfm3", size=1.7e9),
        Model(id="lfm3:8b", family="lfm3", size=8e9),
        Model(id="d3:lite", family="d3", size=0.8e9),
        Model(id="d1-omni:600m", family="d1", size=0.6e9),
        Model(id="d1:2b", family="d1", size=2e9),
        Model(id="embed-gemma:300m", family="embed-gemma", size=0.3e9),
    )}


def line_catalog() -> dict:
    return {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="gemma4-it:e2b", family="gemma4e", size=2e9, asr=True),
        Model(id="gemma4-it:e4b", family="gemma4e", size=4e9, asr=True),
        Model(id="nemotron3.5-bolt:e4b", family="gemma4e", size=4e9, asr=True),
        Model(id="gemma4-mtp:e4b", family="gemma4e-dflash", size=0.16e9, base="gemma4-it:e4b"),
        Model(id="nemotron3.5-bolt-dflash:e4b", family="gemma4e-dflash", size=0.27e9, base="gemma4-it:e4b"),
        Model(id="gemma4-it-oga-hipep:26b-a4b", family="gemma4e", size=17e9, backend="oga-hipep"),
        Model(id="qwen3.5:2b", family="qwen3.5", size=2e9),
        Model(id="qwen3.5:4b", family="qwen3.5", size=4e9),
        Model(id="qwen3.5:9b", family="qwen3.5", size=9e9),
        # A draft family of one kind of drafter, each drafting for its own target.
        Model(id="qwen3.5-dflash2:4b", family="qwen3.5-dflash2", size=0.6e9, base="qwen3.5:4b"),
        Model(id="qwen3.5-dflash2:9b", family="qwen3.5-dflash2", size=1.1e9, base="qwen3.5:9b"),
        Model(id="d3:edge", family="d3", size=0.6e9, labels=["decision"]),
        Model(id="d3:lite", family="d3", size=0.8e9, labels=["decision"]),
        Model(id="nofamily:1b", size=1e9),
        Model(id="nofamily:2b", size=2e9),
    )}


def line_plan(line: list, tier: str = "pr", cat: dict | None = None, **kw) -> Plan:
    """The plan of a test job with a Test models line: its models as
    --models and --required-models (models_npu), and as --api-line
    (test_models_api: line, with its +api marks)."""
    models = [m.removesuffix(API_LINE_FULL_MARK) for m in line]
    kw.setdefault("host_os", "linux")
    return Plan(cat or line_catalog(), tier, [], only_models=models, required=models, api_line=list(line), **kw)


class LineApiCaps(unittest.TestCase):
    """A Test models line's later models of a family run the api core cases
    (or, of the nightly's api list, the response shape module): the first
    the job runs of each family keeps the whole contract, and so do every
    draft model, a marked one and a new or edited one (changes.py marks
    those). Every other suite tests them all, every case (required)."""

    def test_pr_1726(self):
        # gemma4-it:e2b is on the nightly's api list: the response shape;
        # nemotron3.5-bolt:e4b the core cases; gemma4-mtp:e4b a draft family's.
        line = ["gemma4-it:e4b", "gemma4-it:e2b", "gemma4-mtp:e4b", "nemotron3.5-bolt:e4b"]
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = line_plan(line, host_os=host)
                self.assertEqual(p.line_api_caps(), {"gemma4-it:e2b": "shape", "nemotron3.5-bolt:e4b": "core"})
                # They still run api, and every other suite of their kind as required models.
                self.assertEqual(set(p.suite("api")), set(line))
                self.assertEqual(set(p.suite("prefix_cache")), set(line))
                self.assertEqual(p.chat(), line)
                self.assertEqual(p.required, line)
                self.assertEqual(p.pressure(), line[:PRESSURE_MAX_MODELS])
        # Listed first, e2b keeps the contract (#1727's line).
        self.assertEqual(line_plan(["gemma4-it:e2b", "gemma4-it:e4b"]).line_api_caps(), {"gemma4-it:e4b": "core"})

    def test_pr_1708_and_the_full_api_mark(self):
        line = ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"]
        self.assertEqual(line_plan(line).line_api_caps(), {"qwen3.5:4b": "core", "qwen3.5:9b": "core"})
        # The fixed models marked (full api): none capped; one marked, the other capped.
        marked = ["qwen3.5:2b", "qwen3.5:4b" + API_LINE_FULL_MARK, "qwen3.5:9b" + API_LINE_FULL_MARK]
        self.assertEqual(line_plan(marked).line_api_caps(), {})
        p = line_plan(["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b" + API_LINE_FULL_MARK])
        self.assertEqual(p.line_api_caps(), {"qwen3.5:4b": "core"})
        self.assertEqual((p.api_line, p.api_line_full), (line, {"qwen3.5:9b"}))
        # A marked model stands for its family when first, as any first one.
        self.assertEqual(line_plan(["qwen3.5:4b" + API_LINE_FULL_MARK, "qwen3.5:9b"]).line_api_caps(),
                         {"qwen3.5:9b": "core"})
        # qwen3.5:2b is on the nightly's api list: listed later, the response shape.
        self.assertEqual(line_plan(["qwen3.5:9b", "qwen3.5:2b"]).line_api_caps(), {"qwen3.5:2b": "shape"})

    def test_families_apart_and_what_is_not_capped(self):
        # Each family's first keeps the contract; a decision model is no
        # chat model and stands for nothing; a model with no family is its own.
        line = ["qwen3.5:9b", "d3:edge", "gemma4-it:e4b", "qwen3.5:2b", "d3:lite", "gemma4-it:e2b",
                "nofamily:1b", "nofamily:2b", "qwen3:0.6b"]
        self.assertEqual(line_plan(line).line_api_caps(), {"qwen3.5:2b": "shape", "gemma4-it:e2b": "shape"})
        # Both drafters of a draft family keep it: one of two kinds of
        # drafter (API_EVERY_TOUCHED_MODEL), or of one kind, each drafting
        # for its own target (a base), after their targets or before them.
        self.assertEqual(line_plan(["gemma4-mtp:e4b", "nemotron3.5-bolt-dflash:e4b"]).line_api_caps(), {})
        self.assertEqual(line_plan(["qwen3.5-dflash2:4b", "qwen3.5-dflash2:9b"]).line_api_caps(), {})
        self.assertEqual(line_plan(["qwen3.5:4b", "qwen3.5-dflash2:4b", "qwen3.5-dflash2:9b", "qwen3.5:9b"])
                         .line_api_caps(), {"qwen3.5:9b": "core"})
        # One model a family: nothing to cap.
        self.assertEqual(line_plan(["qwen3.5:9b", "gemma4-it:e2b", "qwen3:0.6b"]).line_api_caps(), {})

    def test_a_first_model_this_job_cannot_run_hands_on_the_contract(self):
        line = ["qwen3.5:9b", "qwen3.5:4b", "qwen3.5:2b"]
        p = line_plan(line)
        self.assertEqual(p.line_api_caps(), {"qwen3.5:4b": "core", "qwen3.5:2b": "shape"})
        # Not pulled, or larger than the runner holds (--max-model-gb): the
        # next model keeps the contract, when the suite asks.
        p.unavailable.add("qwen3.5:9b")
        self.assertEqual(p.line_api_caps(), {"qwen3.5:2b": "shape"})
        # Another backend's first model (Test Windows HIPEP's), or one this
        # package does not list, stands for nothing on an NPU job.
        for first in ("gemma4-it-oga-hipep:26b-a4b", "gemma4-it:gone"):
            with self.subTest(first=first):
                self.assertEqual(line_plan([first, "gemma4-it:e4b", "nemotron3.5-bolt:e4b"]).line_api_caps(),
                                 {"nemotron3.5-bolt:e4b": "core"})
        # Nor does a model the api suite does not run (one the line's
        # --models leave out, which changes.py never does).
        p = Plan(line_catalog(), "pr", [], only_models=["qwen3.5:4b"], required=["qwen3.5:4b"],
                 api_line=["qwen3.5:9b", "qwen3.5:4b"], host_os="linux")
        self.assertEqual(p.line_api_caps(), {})

    def test_only_on_the_npu_pr_tier_with_a_line(self):
        line = ["qwen3.5:2b", "qwen3.5:4b"]
        for tier in ("install", "full"):
            with self.subTest(tier=tier):
                self.assertEqual(line_plan(line, tier).line_api_caps(), {})
        self.assertEqual(line_plan(line, backend="oga-hipep").line_api_caps(), {})
        # --models alone (a dispatch) is no line.
        self.assertEqual(Plan(line_catalog(), "pr", [], only_models=line, required=line).line_api_caps(), {})
        self.assertEqual(Plan(line_catalog(), "pr", []).line_api_caps(), {})

    def test_the_real_catalog(self):
        """#1726's, #1727's and #1708's lines on an aie2p runner's catalog."""
        models = runner_catalog(real_catalog())
        for line, caps in (
                (["gemma4-it:e4b", "gemma4-it:e2b", "gemma4-mtp:e4b", "nemotron3.5-bolt:e4b"],
                 {"gemma4-it:e2b": "shape", "nemotron3.5-bolt:e4b": "core"}),
                (["gemma4-it:e2b", "gemma4-it:e4b"], {"gemma4-it:e4b": "core"}),
                (["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"], {"qwen3.5:4b": "core", "qwen3.5:9b": "core"}),
                (["qwen3.5:2b", "qwen3.5:4b+api", "qwen3.5:9b+api"], {}),
                # The DFlash 2 drafts: two of each family, each for its own target.
                (["qwen3.5-dflash2:4b", "qwen3.5-dflash2:9b", "qwen4-dflash2:35b-a3b",
                  "qwen4-lowmem-dflash2:35b-a3b"], {})):
            for host in ("linux", "windows"):
                with self.subTest(line=line, host=host):
                    self.assertEqual(line_plan(line, cat=models, host_os=host).line_api_caps(), caps)

    def test_the_nightly_api_list_is_in_the_catalog(self):
        cat = real_catalog()
        for model in SUITE_MODELS["api"]["full"]:
            with self.subTest(model=model):
                self.assertIn(model, cat)


class ApiExtraCore(unittest.TestCase):
    """--api-extra-core: chat models the api suite runs after its own list
    (suites/api.py: their core and sensitive cases), those this backend
    serves only."""

    def test_after_the_list_and_only_what_the_backend_serves(self):
        extra = ["qwen3.5:9b", "gemma4-it:e2b", "d3:edge", "gemma4-it-oga-hipep:26b-a4b", "gone:1b",
                 "qwen3.5:4b", "qwen3.5:9b"]
        for tier, host, own in (("full", "windows", None), ("pr", "windows", ["qwen3:0.6b"]),
                                ("pr", "linux", ["gemma4-it:e2b"])):
            with self.subTest(tier=tier, host=host):
                p = Plan(line_catalog(), tier, [], host_os=host, api_extra_core=extra)
                usual = Plan(line_catalog(), tier, [], host_os=host).suite("api")
                if own is not None:
                    self.assertEqual(usual, own)
                # Not a model the list holds (it keeps its own selection), a
                # decision model, another backend's or one the catalog lacks.
                want = [m for m in ("qwen3.5:9b", "gemma4-it:e2b", "qwen3.5:4b") if m not in usual]
                self.assertEqual(p.api_extra(), want)
                self.assertEqual(p.suite("api"), usual + want)
                # Planned, so pulled before the suites.
                self.assertLessEqual(set(want), set(p.planned(["api"])))
                # No other suite's list changes.
                plain = Plan(line_catalog(), tier, [], host_os=host)
                self.assertEqual((p.chat(), p.suite("prefix_cache")), (plain.chat(), plain.suite("prefix_cache")))
        p = Plan(line_catalog(), "full", [], api_extra_core=["qwen3.5:9b", "qwen3.5:4b"])
        p.unavailable.add("qwen3.5:9b")
        self.assertEqual(p.api_extra(), ["qwen3.5:4b"])
        # Beside named models too; a GPU backend run takes none.
        p = Plan(line_catalog(), "full", [], only_models=["qwen3:0.6b"], api_extra_core=["qwen3.5:4b"])
        self.assertEqual(p.suite("api"), ["qwen3:0.6b", "qwen3.5:4b"])
        hipep = Plan(line_catalog(), "full", [], backend="oga-hipep",
                     api_extra_core=["gemma4-it-oga-hipep:26b-a4b", "qwen3.5:4b"])
        self.assertEqual((hipep.api_extra(), hipep.suite("api")), ([], ["gemma4-it-oga-hipep:26b-a4b"]))
        self.assertEqual(Plan(line_catalog(), "full", []).api_extra(), [])

    def test_what_it_leaves_out_says_why(self):
        """api_extra_ignored: each model api_extra leaves out, with why, for
        the log header (a model the nightly net meant to run that runs
        nowhere shows there)."""
        extra = ["qwen3.5:9b", "d3:edge", "gemma4-it-oga-hipep:26b-a4b", "gone:1b", "qwen3:0.6b", "qwen3.5:4b"]
        p = Plan(line_catalog(), "pr", [], host_os="windows", api_extra_core=extra)
        p.unavailable.add("qwen3.5:4b")
        self.assertEqual(p.api_extra(), ["qwen3.5:9b"])
        self.assertEqual(p.api_extra_ignored(), [
            ("d3:edge", "it is not a chat model"),
            ("gemma4-it-oga-hipep:26b-a4b", "another backend runs it"),
            ("gone:1b", "`flm list --json --filter all` does not list it on this machine"),
            ("qwen3:0.6b", "the job's api list holds it, with its own cases"),
            ("qwen3.5:4b", "it is not available here")])
        # Each model is kept or ignored, never both.
        self.assertEqual(set(p.api_extra()) | {m for m, _ in p.api_extra_ignored()}, set(extra))
        self.assertFalse(set(p.api_extra()) & {m for m, _ in p.api_extra_ignored()})
        hipep = Plan(line_catalog(), "full", [], backend="oga-hipep", api_extra_core=["qwen3.5:4b"])
        self.assertEqual(hipep.api_extra_ignored(), [("qwen3.5:4b", "the oga-hipep backend takes none")])
        self.assertEqual(Plan(line_catalog(), "full", []).api_extra_ignored(), [])


class RunTakesTheApiInputs(unittest.TestCase):
    """run.py --api-line and --api-extra-core reach the plan, and the log
    header names what the api suite cuts; the npu-test action passes both
    on both systems."""

    def run_main(self, *argv: str) -> tuple:
        import subprocess
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest import mock
        from npu_test import run
        plans = []
        suite = SimpleNamespace(NAME="api", DESCRIPTION="records the plan", run=lambda ctx: plans.append(ctx.plan))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(os.environ, {"FLM_CASE_TIERS": "on"}), \
                mock.patch.object(run, "load_catalog", return_value=line_catalog()), \
                mock.patch.object(run.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, "FLM v0.0.0", "")), \
                mock.patch.object(run.Context, "pull", lambda self, models, timeout, budget, required=False: None), \
                mock.patch.dict(run.SUITES, {"api": suite}), redirect_stdout(StringIO()) as out:
            run.main(["--label", "x", "--suites", "api", "--output-dir", tmp, *argv])
        return plans[0], out.getvalue()

    def test_the_line(self):
        from npu_test import run
        self.assertEqual((run.parse_args(["--label", "x"]).api_line, run.parse_args(["--label", "x"]).api_extra_core),
                         ("", ""))
        models = "gemma4-it:e4b,gemma4-it:e2b,gemma4-mtp:e4b,nemotron3.5-bolt:e4b"
        p, out = self.run_main("--models", models, "--required-models", models, "--api-line",
                               "gemma4-it:e4b, gemma4-it:e2b,gemma4-mtp:e4b+api,nemotron3.5-bolt:e4b")
        self.assertEqual(p.line_api_caps(), {"gemma4-it:e2b": "shape", "nemotron3.5-bolt:e4b": "core"})
        self.assertIn(", api capped by the Test models line on the later models of a family (as planned; the api "
                      "suite names each when it runs): gemma4-it:e2b (response shape), nemotron3.5-bolt:e4b (core "
                      "cases),", out)
        # The rollback switch (FLM_CASE_TIERS off) runs every case: no cap to name.
        _, out = self.run_main("--models", models, "--required-models", models, "--case-tiers", "off",
                               "--api-line", "gemma4-it:e4b,gemma4-it:e2b")
        self.assertNotIn("api capped by the Test models line", out)

    def test_the_extra_core_models(self):
        from npu_test import run
        p, out = self.run_main("--tier", "full", "--sensitive", "os", "--api-extra-core", "qwen3.5:4b, d3:edge")
        self.assertEqual(p.api_extra(), ["qwen3.5:4b"])
        self.assertIn(", api core cases also on: qwen3.5:4b (--api-extra-core)", out)
        # What it leaves out, and why; all of it on a job with no api.
        self.assertIn(", --api-extra-core ignored: d3:edge (it is not a chat model)", out)
        self.assertEqual(run.extra_ignored_text(p, ["chat", "pressure"]),
                         ", --api-extra-core ignored: this job runs no api")
        self.assertEqual(run.extra_ignored_text(Plan(line_catalog(), "full", []), ["chat"]), "")
        _, out = self.run_main("--tier", "full", "--api-extra-core", "qwen3.5:4b")
        self.assertNotIn("--api-extra-core ignored", out)

    def test_the_action_passes_them_on_both_systems(self):
        action = (changes.REPO_ROOT / ".github/actions/npu-test/action.yml").read_text(encoding="utf-8")
        for name, env, option in (("api-line", "API_LINE", "--api-line"),
                                  ("api-extra-core", "API_EXTRA_CORE", "--api-extra-core")):
            with self.subTest(name=name):
                self.assertIn(f"\n  {name}:\n", action)
                self.assertEqual(action.count(f"{env}: ${{{{ inputs.{name} }}}}"), 2)
                self.assertIn(f'[ -n "${{{env}}}" ] && args+=({option} "${{{env}}}")', action)
                self.assertIn(f'if ($env:{env}) {{ $cmdArgs += "{option}=$env:{env}" }}', action)


class Parts(unittest.TestCase):
    """run.py --part: each portable test job runs chat in one job, the rest
    in another; with a panel and api, chat also takes the per-model suites."""

    def test_part_suites(self):
        from npu_test.run import part_suites
        names = ["chat", "serving", "api", "decision", "asr"]
        self.assertEqual(part_suites(names, "chat"), ["chat"])
        self.assertEqual(part_suites(names, "rest"), ["serving", "api", "decision", "asr"])
        self.assertEqual(part_suites(names, ""), names)
        self.assertEqual(part_suites(["api"], "chat"), [])

    def test_a_panel_beside_api_moves_the_per_model_suites_to_chat(self):
        """A pull request's panel makes the chat suite short while api keeps
        rest long: asr, embedding, rerank and decision go to chat then."""
        from npu_test.run import CHAT_PANEL_EXTRA, part_suites
        from npu_test.suites import ORDER
        names = list(ORDER)
        chat, rest = part_suites(names, "chat", "server"), part_suites(names, "rest", "server")
        self.assertEqual(chat, [n for n in ORDER if n in {"chat", *CHAT_PANEL_EXTRA}])
        # tts stays in rest: build-and-test.yml PART_RUNS lists the chat part's extra suites too.
        self.assertEqual(set(rest), {"serving", "prefix_cache", "api", "tts", "shutdown"})
        self.assertEqual(sorted(chat + rest), sorted(names))
        # No panel (the whole tier: a change with no panel, a push to main the
        # queue did not test, the nightly): chat alone.
        self.assertEqual(part_suites(names, "chat", ""), ["chat"])
        # No api (the HRX jobs, or a change that runs none): chat alone too.
        hrx = ["chat", "prefix_cache", "embedding", "rerank", "decision", "asr"]
        self.assertEqual(part_suites(hrx, "chat", "server"), ["chat"])
        self.assertEqual(part_suites(hrx, "rest", "server"), hrx[1:])
        self.assertEqual(part_suites(["api", "asr"], "chat", "http"), ["asr"])

    def test_the_split_follows_the_panel_only_where_plan_honours_it(self):
        from types import SimpleNamespace
        from npu_test.run import parts_panel
        def args(**kw):
            return SimpleNamespace(**{"panel": "server", "tier": "pr", "backend": "", "models": "", **kw})
        self.assertEqual(parts_panel(args()), "server")
        for kw in ({"tier": "full"}, {"tier": "install"}, {"backend": "oga-hipep"}, {"models": "qwen3:0.6b"},
                   {"panel": ""}):
            with self.subTest(**kw):
                self.assertEqual(parts_panel(args(**kw)), "")

    def test_a_new_model_no_part_tests_still_warns(self):
        from types import SimpleNamespace
        from npu_test.harness import SKIP, WARN
        from npu_test.run import check_required
        # big:8b is a chat model; no chat suite or embedding tests d3:huge, a decision model.
        p = plan(required=["big:8b", "d3:huge"])

        def check(part, names, selected=None):
            results = []
            check_required(SimpleNamespace(record=results.append), p, names, set(), part, selected)
            return {r.model: (r.status, r.detail) for r in results}
        selected = ["chat", "embedding"]
        # The chat part tests big:8b; the rest part says so instead of warning.
        self.assertEqual(check("rest", ["embedding"], selected)["big:8b"],
                         (SKIP, "this job runs the rest part of the suites; the other part tests it"))
        self.assertNotIn("big:8b", check("chat", ["chat"], selected))
        # A model neither part tests warns, in each part.
        for part, names in (("rest", ["embedding"]), ("chat", ["chat"])):
            with self.subTest(part=part):
                self.assertEqual(check(part, names, selected)["d3:huge"],
                                 (WARN, "no suite of either part (chat, embedding) tests it"))
        # Without a part, as before.
        self.assertEqual(check("", ["embedding"]),
                         {"big:8b": (WARN, "no suite this job runs (embedding) tests it"),
                          "d3:huge": (WARN, "no suite this job runs (embedding) tests it")})


class Panels(unittest.TestCase):
    """--panel: the chat suite's panel stands in for one model of every family."""

    def catalog(self) -> dict:
        cat = fo_catalog()
        cat["llama3.2:1b"] = Model(id="llama3.2:1b", family="llama3", size=1e9)
        cat["qwen3.5:0.8b"] = Model(id="qwen3.5:0.8b", family="qwen3.5", size=0.8e9)
        return cat

    def test_server_panel(self):
        p = Plan(self.catalog(), "pr", [], panel="server")
        self.assertEqual(p.chat(), ["qwen3:0.6b", "qwen3.5:0.8b", "lfm3:1.7b", "gemma4-it:e2b"])
        # Without it, one model of every family (llama3 among them).
        self.assertIn("llama3.2:1b", Plan(self.catalog(), "pr", []).chat())

    def test_http_panel_and_touched_families(self):
        self.assertEqual(Plan(self.catalog(), "pr", [], panel="http").chat(), ["qwen3:0.6b"])
        self.assertEqual(sorted(Plan(self.catalog(), "pr", ["lfm3"], panel="http").chat()),
                         ["lfm3:1.7b", "lfm3:8b", "qwen3:0.6b"])

    def test_other_suites_keep_their_pr_lists(self):
        p = Plan(self.catalog(), "pr", [], host_os="linux", panel="server")
        self.assertEqual(p.suite("api"), ["gemma4-it:e2b"])
        self.assertEqual(p.suite("decision"), Plan(self.catalog(), "pr", []).suite("decision"))

    def test_only_on_the_npu_pr_tier(self):
        cat = self.catalog()
        self.assertEqual(Plan(cat, "full", [], panel="server").chat(), Plan(cat, "full", []).chat())
        self.assertEqual(Plan(cat, "pr", [], panel="server", only_models=["llama3.2:1b"]).chat(), ["llama3.2:1b"])
        with self.assertRaises(ValueError):
            Plan(cat, "pr", [], panel="nope")

    def test_the_panels_are_in_the_catalog(self):
        """Every panel model is a chat model of the real catalog, so a panel never silently runs nothing."""
        cat = json.loads((Path(__file__).resolve().parents[3] / "src" / "model_list.json").read_text(encoding="utf-8"))
        ids = {f"{name}:{tag}" for name, tags in cat["models"].items() for tag in tags}
        for name, models in PANELS.items():
            for model in models:
                with self.subTest(panel=name, model=model):
                    self.assertIn(model, ids)


class AsrChatPanel(unittest.TestCase):
    """asr_chat on a pull request that runs a panel, and on its merge queue
    entry: gemma4-it:e2b alone (PANEL_ASR_CHAT); e4b and 12b come back with
    speech code (--asr-full, ASR_CHAT_SPEECH) or their family, and the whole
    tier (a change with no panel, a push to main the queue did not test) and
    the nightly keep them."""

    WHOLE = ["gemma4-it:e2b", "gemma4-it:e4b", "gemma4-it:12b"]

    def plan(self, tier="pr", families=(), **kw) -> Plan:
        cat = gemma_catalog()
        cat["gemma4-it:12b"] = Model(id="gemma4-it:12b", family="gemma4-12b", size=12e9, asr=True)
        return Plan(cat, tier, list(families), **kw)

    def test_a_panel_sends_audio_to_e2b_alone(self):
        for panel in ("server", "http"):
            with self.subTest(panel=panel):
                self.assertEqual(self.plan(panel=panel).suite("asr_chat"), ["gemma4-it:e2b"])
        self.assertEqual(self.plan().suite("asr_chat"), self.WHOLE)
        self.assertEqual(SUITE_MODELS["asr_chat"]["pr"], self.WHOLE)

    def test_speech_code_brings_e4b_and_12b_back(self):
        p = self.plan(panel="server", asr_full=True)
        self.assertEqual(p.suite("asr_chat"), self.WHOLE)
        # In the plan's models, so the run pulls them before any suite.
        self.assertLessEqual(set(self.WHOLE), set(p.planned(["asr"])))
        self.assertNotIn("gemma4-it:12b", self.plan(panel="server").planned(["asr"]))
        # Without a panel the whole tier has them anyway.
        self.assertEqual(self.plan(asr_full=True).suite("asr_chat"), self.WHOLE)

    def test_a_touched_family_brings_its_models_back(self):
        self.assertEqual(self.plan(families=["gemma4-12b"], panel="server").suite("asr_chat"),
                         ["gemma4-it:e2b", "gemma4-it:12b"])
        self.assertEqual(sorted(self.plan(families=["gemma4e"], panel="server").suite("asr_chat")),
                         ["gemma4-it:e2b", "gemma4-it:e4b", "nemotron3.5-bolt:e4b"])
        # A gemma4e frontend change alone: its pick, e2b, and the draft models
        # of the e4b targets (a draft family stays in full), not the targets.
        p = self.plan(panel="server", one_model_families=["gemma4e", "gemma4e-dflash"])
        self.assertEqual(sorted(p.suite("asr_chat")),
                         ["gemma4-it:e2b", "gemma4-mtp:e4b", "nemotron3.5-bolt-dflash:e4b"])

    def test_families_only_other_tiers_and_named_models_are_unchanged(self):
        touched = self.plan(families=["gemma4e"], families_only=True).suite("asr_chat")
        self.assertNotIn("gemma4-it:12b", touched)
        self.assertEqual(self.plan(families=["gemma4e"], panel="server", families_only=True, asr_full=True)
                         .suite("asr_chat"), touched)
        for tier in ("install", "full"):
            with self.subTest(tier=tier):
                self.assertEqual(self.plan(tier, panel="server").suite("asr_chat"),
                                 self.plan(tier).suite("asr_chat"))
        self.assertIn("gemma4-it:12b", self.plan("full").suite("asr_chat"))
        # --models names exactly what to test, panel or speech code.
        for models in (["gemma4-it:e2b"], ["gemma4-it:12b"]):
            with self.subTest(models=models):
                self.assertEqual(self.plan(panel="server", asr_full=True, only_models=models).suite("asr_chat"),
                                 models)

    def test_run_hands_asr_full_to_the_plan(self):
        """run.py passes --asr-full to the plan (not ctx.asr_full, which every
        full tier run sets)."""
        import subprocess
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest import mock
        from npu_test import run
        cat = {m: Model(id=m, family="gemma4e", asr=True, installed=True) for m in self.WHOLE}
        for argv, expected in (([], False), (["--asr-full"], True)):
            plans = []
            suite = SimpleNamespace(NAME="asr", DESCRIPTION="records the plan", run=lambda ctx: plans.append(ctx.plan))
            with self.subTest(argv=argv), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(run, "load_catalog", return_value=cat), \
                    mock.patch.object(run.subprocess, "run",
                                      return_value=subprocess.CompletedProcess([], 0, "FLM v0.0.0", "")), \
                    mock.patch.dict(run.SUITES, {"asr": suite}), redirect_stdout(StringIO()):
                run.main(["--label", "x", "--suites", "asr", "--panel", "server", "--output-dir", tmp, *argv])
                self.assertEqual([p.asr_full for p in plans], [expected])
                self.assertEqual(plans[0].suite("asr_chat"), self.WHOLE if expected else ["gemma4-it:e2b"])


class StandInPanel(unittest.TestCase):
    """--panel model (changes.py model_panel): a model change whose reach
    beyond its families is code no family owns alone runs the stand-in
    (PANELS["model"]) for that code in chat, api and prefix_cache on both
    OSes, beside what the touched families and the required models run
    there on any pull request (chat and api their models, prefix_cache the
    required ones); no other suite runs its fixed list, only its touched
    families' and required models', as with --families-only. No part of a
    test job loads a model the server panel's would not."""

    STAND_IN = "qwen3:0.6b"
    # Linux's API_PR_BY_OS pick, which the stand-in replaces there.
    LINUX_API = "gemma4-it:e2b"
    FLINT = "flint1.1:40b-a2.5b"
    FIXED = ("serving", "asr_chat", "embedding", "rerank", "decision", "whisper")

    def catalog(self) -> dict:
        cat = gemma_catalog()
        cat.update({m.id: m for m in (
            Model(id="gemma4-it:12b", family="gemma4-12b", size=12e9, asr=True),
            Model(id="llama3.2:1b", family="llama3", size=1e9),
            Model(id="qwen3.5:0.8b", family="qwen3.5", size=0.8e9),
            Model(id="d3:lite", family="d3", size=0.8e9, labels=["decision"]),
            Model(id="embed-gemma:300m", family="embed-gemma", size=0.3e9),
            Model(id="whisper-v3:turbo", family="whisper-v3", size=0.8e9, asr=True),
            # A new family PR_CHAT leaves out (None), as #1529 adds it.
            Model(id=self.FLINT, family="flint1.1", size=24e9),
        )})
        return cat

    def plan(self, families=(), host="linux", **kw) -> Plan:
        return Plan(self.catalog(), "pr", list(families), host_os=host, **kw)

    def test_the_stand_in(self):
        self.assertEqual(PANELS["model"], [self.STAND_IN])
        # A 0.6 GB NPU model that reasons with a switch, in every other
        # panel and the Windows api pick, so the stand-in panel loads no
        # model they would not. Pictures, tools and audio are the touched
        # families' own models' (audio the asr suites', which the stand-in
        # panel leaves out: changes.py keeps the server panel for speech
        # code).
        entry = real_catalog()[self.STAND_IN]
        self.assertEqual((changes.family_of(entry), entry["details"].get("think_toggleable")), ("qwen3", True))
        self.assertLessEqual(entry["size"], 0.6e9)
        self.assertFalse(changes.runs_on_gpu(self.STAND_IN, entry))
        self.assertIn(self.STAND_IN, PANELS["server"])
        self.assertEqual(PANELS["http"], [self.STAND_IN])
        self.assertEqual(API_PR_BY_OS["windows"], [self.STAND_IN])
        self.assertEqual(API_PR_BY_OS["linux"], [self.LINUX_API])

    def test_a_new_model_beside_shared_code(self):
        # #1529: Flint 1.1 and minja.hpp. The new model and the stand-in, on both OSes.
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = self.plan(["flint1.1"], host, required=[self.FLINT], panel="model")
                self.assertEqual(p.chat(), [self.STAND_IN, self.FLINT])
                self.assertEqual(p.suite("api"), [self.STAND_IN, self.FLINT])
                self.assertEqual(p.suite("prefix_cache"), [self.STAND_IN, self.FLINT])
                for name in self.FIXED:
                    self.assertEqual(p.suite(name), [], name)
                self.assertEqual(p.planned(["chat", "serving", "prefix_cache", "api", "embedding", "rerank",
                                            "decision", "asr"]), [self.STAND_IN, self.FLINT])
                # The server panel and the fixed lists, as before.
                server = self.plan(["flint1.1"], host, required=[self.FLINT], panel="server")
                self.assertEqual(server.chat(), PANELS["server"] + [self.FLINT])
                self.assertIn("d3:lite", server.suite("decision"))

    def test_per_suite_lists_beside_touched_families(self):
        # An engine (every model), a frontend (one model), a decision family.
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = self.plan(["lfm3", "d1"], host, panel="model", one_model_families=["gemma4e"])
                self.assertEqual(p.chat(), [self.STAND_IN, "lfm3:1.7b", "lfm3:8b", "gemma4-it:e2b"])
                self.assertEqual(p.suite("api"), [self.STAND_IN, "gemma4-it:e2b", "lfm3:1.7b"])
                # The stand-in alone, as the server panel runs its fixed list
                # alone beside no touched pick: no model is added.
                self.assertEqual(p.suite("prefix_cache"), [self.STAND_IN])
                self.assertEqual(sorted(p.suite("decision")), ["d1-omni:600m", "d1:2b"])
                # The touched gemma4e's one model with audio, not the fixed list or PANEL_ASR_CHAT's own.
                self.assertEqual(p.suite("asr_chat"), ["gemma4-it:e2b"])
                for name in ("serving", "embedding", "rerank", "whisper"):
                    self.assertEqual(p.suite(name), [], name)

    CASES = ((["lfm3"], [], []), (["gpt-oss"], [], []), ([], ["gemma4e", "lfm3"], []),
             (["flint1.1"], [], [FLINT]), (["d1", "embed-gemma", "whisper-v3"], [], ["d3:lite"]),
             (["gemma4e-dflash"], ["gemma4e"], []), (["gemma4e", "gemma4-12b"], [], []),
             ([], [], ["qwen3:0.6b"]), (["lfm3"], [], [FLINT]))

    def test_families_only_beside_the_stand_in(self):
        """Every suite runs what --families-only runs, plus the stand-in in
        chat and api, but prefix_cache: there --families-only runs the
        touched families' api picks, as no fixed model stands in for them,
        and the stand-in panel, as any panel, its model and the required
        chat models alone."""
        from npu_test.plan import STAND_IN_SUITES, is_chat
        self.assertEqual(STAND_IN_SUITES, ("api", "prefix_cache"))
        for families, one_model, required in self.CASES:
            for host in ("linux", "windows", ""):
                with self.subTest(families=families, one_model=one_model, required=required, host=host):
                    kw = {"one_model_families": one_model, "required": required}
                    stand_in = self.plan(families, host, panel="model", **kw)
                    only = self.plan(families, host, families_only=True, **kw)
                    self.assertEqual(set(stand_in.chat()), set(only.chat()) | {self.STAND_IN})
                    added = {m for m in required if is_chat(stand_in.catalog[m])}
                    self.assertEqual(set(stand_in.suite("prefix_cache")), {self.STAND_IN} | added)
                    for name in SUITE_MODELS:
                        if name != "prefix_cache":
                            extra = {self.STAND_IN} if name in STAND_IN_SUITES else set()
                            self.assertEqual(set(stand_in.suite(name)), set(only.suite(name)) | extra, name)

    def test_no_part_loads_a_model_the_server_panel_would_not(self):
        """The stand-in panel never makes a test job heavier than the server
        panel would: each suite runs a subset of the server panel's models
        (api the stand-in in place of the Linux OS pick, gemma4-it:e2b), so
        each part (run.py part_suites) of an XRT job (every suite) and of an
        HRX one (no api or serving) loads a subset of them. A draft family's
        change, whose api picks are every model of the family, keeps
        prefix_cache on the stand-in (#1314's shape: rest is a panel pull
        request's critical path)."""
        from npu_test.run import part_suites
        from npu_test.suites import ORDER
        hrx = [n for n in ORDER if n not in ("api", "serving")]
        for families, one_model, required in self.CASES:
            for host in ("linux", "windows"):
                kw = {"one_model_families": one_model, "required": required}
                stand_in = self.plan(families, host, panel="model", **kw)
                server = self.plan(families, host, panel="server", **kw)
                for name in ("chat", *SUITE_MODELS):
                    with self.subTest(families=families, one_model=one_model, required=required, host=host,
                                      suite=name):
                        ours, theirs = ((p.chat() if name == "chat" else p.suite(name)) for p in (stand_in, server))
                        swapped = {self.STAND_IN} if name == "api" else set()
                        self.assertLessEqual(set(ours) - swapped, set(theirs))
                for job, names in (("xrt", list(ORDER)), ("hrx", hrx)):
                    for part in ("chat", "rest"):
                        with self.subTest(families=families, one_model=one_model, required=required, host=host,
                                          job=job, part=part):
                            suites = part_suites(names, part, "model")
                            self.assertEqual(suites, part_suites(names, part, "server"))
                            self.assertLessEqual(set(stand_in.planned(suites)), set(server.planned(suites)))
        p = self.plan(["gemma4e-dflash"], "windows", panel="model", one_model_families=["gemma4e"])
        self.assertEqual(p.suite("prefix_cache"), [self.STAND_IN])
        self.assertEqual(set(p.suite("api")), {self.STAND_IN, "gemma4-it:e2b", "gemma4-mtp:e4b",
                                               "nemotron3.5-bolt-dflash:e4b"})

    def test_families_only_is_unaffected(self):
        # changes.py never gives both; families_only wins, as it does over the server panel.
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                only = self.plan(["lfm3"], host, families_only=True)
                both = self.plan(["lfm3"], host, families_only=True, panel="model")
                self.assertEqual(both.chat(), only.chat())
                for name in SUITE_MODELS:
                    self.assertEqual(both.suite(name), only.suite(name), name)
                self.assertEqual(only.suite("api"), ["lfm3:1.7b"])

    def test_only_on_the_npu_pr_tier(self):
        cat = self.catalog()
        for tier in ("install", "full"):
            with self.subTest(tier=tier):
                p, plain = Plan(cat, tier, ["lfm3"], panel="model"), Plan(cat, tier, ["lfm3"])
                self.assertEqual((p.panel, p.chat()), ("", plain.chat()))
                for name in SUITE_MODELS:
                    self.assertEqual(p.suite(name), plain.suite(name), name)
        named = Plan(cat, "pr", ["lfm3"], host_os="linux", panel="model", only_models=["llama3.2:1b"])
        self.assertEqual((named.panel, named.chat(), named.suite("api")), ("", ["llama3.2:1b"], []))

    def test_speech_code_is_never_the_stand_ins(self):
        # changes.py gives the stand-in only with asr_full false; a hand run
        # that passes both still leaves the fixed asr lists out.
        p = self.plan(panel="model", asr_full=True)
        self.assertEqual((p.suite("asr_chat"), p.suite("whisper")), ([], []))

    def test_a_broad_change_keeps_the_stand_in_on_the_whole_contract(self):
        n = API_BROAD_FAMILIES + 1
        models = [Model(id=f"fam{i}:1b", family=f"fam{i}", size=1e9) for i in range(n)]
        models += [Model(id=self.LINUX_API, family="gemma4e", size=2e9),
                   Model(id=self.STAND_IN, family="qwen3", size=0.6e9)]
        cat = {m.id: m for m in models}
        broad = [f"fam{i}" for i in range(n)] + ["qwen3"]
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(cat, "pr", broad, host_os=host, panel="model")
                capped = p.api_capped()
                self.assertNotIn(self.STAND_IN, capped)
                self.assertEqual(len(capped), n + 1 - API_BROAD_MIN_FULL)
                self.assertEqual(p.suite("api")[0], self.STAND_IN)
                self.assertNotIn(self.LINUX_API, p.suite("api"))

    def test_every_panel_splits_the_parts_as_the_server_panel(self):
        """run.py's part split goes by whether a panel runs, not which: with
        the stand-in (and the http panel) the chat part takes the per-model
        suites beside api as with the server panel (Parts), wherever Plan
        honours the panel (parts_panel)."""
        from types import SimpleNamespace
        from npu_test.run import part_suites, parts_panel
        from npu_test.suites import ORDER
        self.assertEqual(set(PANELS), {"server", "http", "model"})
        hrx = [n for n in ORDER if n not in ("api", "serving")]
        for panel in PANELS:
            for names in (list(ORDER), hrx, ["api", "asr"], ["chat", "decision"]):
                for part in ("chat", "rest"):
                    with self.subTest(panel=panel, names=names, part=part):
                        self.assertEqual(part_suites(names, part, panel), part_suites(names, part, "server"))
        args = {"panel": "model", "tier": "pr", "backend": "", "models": ""}
        self.assertEqual(parts_panel(SimpleNamespace(**args)), "model")
        self.assertEqual(parts_panel(SimpleNamespace(**{**args, "tier": "full"})), "")

    def test_the_part_split(self):
        """run.py's parts with the stand-in: chat runs it and the new model in
        chat (and the per-model suites, empty here); rest runs them in api
        and prefix_cache."""
        from npu_test.run import part_suites
        from npu_test.suites import ORDER
        for host in ("linux", "windows"):
            p = self.plan(["flint1.1"], host, required=[self.FLINT], panel="model")
            for part in ("chat", "rest"):
                with self.subTest(host=host, part=part):
                    names = part_suites(list(ORDER), part, "model")
                    self.assertEqual(p.planned(names), [self.STAND_IN, self.FLINT])
                    with_models = [n for n in names if p.planned([n])]
                    self.assertEqual(with_models, ["chat"] if part == "chat" else ["prefix_cache", "api"])

    def test_run_takes_the_panel(self):
        """run.py --panel model reaches the plan; another value is refused."""
        import subprocess
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest import mock
        from npu_test import run
        cat = {m.id: m for m in self.catalog().values()}
        plans = []
        suite = SimpleNamespace(NAME="chat", DESCRIPTION="records the plan", run=lambda ctx: plans.append(ctx.plan))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run, "load_catalog", return_value=cat), \
                mock.patch.object(run.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, "FLM v0.0.0", "")), \
                mock.patch.object(run.Context, "pull", lambda self, *a, **k: None), \
                mock.patch.dict(run.SUITES, {"chat": suite}), redirect_stdout(StringIO()) as out:
            run.main(["--label", "x", "--suites", "chat", "--panel", "model", "--families", "flint1.1",
                      "--required-models", self.FLINT, "--output-dir", tmp])
        self.assertEqual([(p.panel, p.chat()) for p in plans], [("model", [self.STAND_IN, self.FLINT])])
        self.assertIn(", model panel", out.getvalue())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            run.parse_args(["--label", "x", "--panel", "nope"])

    def test_changes_py_names_the_stand_in(self):
        """changes.py, which imports no npu_test module, names the stand-in in
        its reasons: the model PANELS["model"] holds."""
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(changes.main(["--files", "src/lib/xrt/lfm3_npu.dll", "src/include/minja/minja.hpp",
                                           "--event", "pull_request"]), 0)
        self.assertIn("\npanel=model\n", out.getvalue())
        self.assertIn(f"one stand-in model, {PANELS['model'][0]}, tests that code", out.getvalue())


class FamiliesOnly(unittest.TestCase):
    """--families-only: the pr tier tests the touched families and the
    required models alone."""

    def test_chat_only_touched(self):
        cat = fo_catalog()
        self.assertEqual(sorted(Plan(cat, "pr", ["lfm3"], families_only=True).chat()), ["lfm3:1.7b", "lfm3:8b"])
        # Without it, one model of every family besides.
        self.assertIn("qwen3:0.6b", Plan(cat, "pr", ["lfm3"]).chat())

    def test_fixed_suite_lists_dropped(self):
        cat = fo_catalog()
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(cat, "pr", ["lfm3"], host_os=host, families_only=True)
                self.assertEqual(p.suite("api"), ["lfm3:1.7b"])
                self.assertEqual(p.suite("prefix_cache"), ["lfm3:1.7b"])
                self.assertEqual(p.suite("decision"), [])
                self.assertEqual(p.suite("embedding"), [])
                self.assertEqual(p.suite("serving"), [])

    def test_decision_family(self):
        p = Plan(fo_catalog(), "pr", ["d1"], host_os="linux", families_only=True)
        self.assertEqual(sorted(p.suite("decision")), ["d1-omni:600m", "d1:2b"])
        self.assertEqual((p.chat(), p.suite("api"), p.suite("prefix_cache")), ([], [], []))

    def test_required_models_still_run(self):
        p = Plan(fo_catalog(), "pr", [], host_os="linux", required=["qwen3:0.6b"], families_only=True)
        self.assertEqual((p.chat(), p.suite("api"), p.suite("prefix_cache")),
                         (["qwen3:0.6b"], ["qwen3:0.6b"], ["qwen3:0.6b"]))

    def test_only_on_the_npu_pr_tier(self):
        cat = fo_catalog()
        for kw in ({"tier": "full"}, {"tier": "install"}, {"tier": "pr", "only_models": ["qwen3:0.6b"]}):
            tier = kw.pop("tier")
            with self.subTest(tier=tier, **kw):
                self.assertFalse(Plan(cat, tier, ["lfm3"], families_only=True, **kw).families_only)
        self.assertEqual(Plan(cat, "full", ["lfm3"], families_only=True).chat(),
                         Plan(cat, "full", ["lfm3"]).chat())


def gemma_catalog() -> dict:
    return {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="gemma4-it:e2b", family="gemma4e", size=2e9, asr=True),
        Model(id="gemma4-it:e4b", family="gemma4e", size=4e9, asr=True),
        Model(id="nemotron3.5-bolt:e4b", family="gemma4e", size=4e9, asr=True),
        Model(id="gemma4-it-oga-hipep:26b-a4b", family="gemma4e", size=16e9, backend="oga-hipep"),
        Model(id="gemma4-mtp:e4b", family="gemma4e-dflash", size=0.16e9, asr=True, base="gemma4-it:e4b"),
        Model(id="nemotron3.5-bolt-dflash:e4b", family="gemma4e-dflash", size=0.27e9, asr=True,
              base="nemotron3.5-bolt:e4b"),
        Model(id="lfm3:1.7b", family="lfm3", size=1.7e9),
        Model(id="lfm3:8b", family="lfm3", size=8e9),
        Model(id="d1-omni:600m", family="d1", size=0.9e9, labels=["decision"]),
        Model(id="d1:2b", family="d1", size=2.4e9, labels=["decision"]),
        Model(id="gpt-oss:20b", family="gpt-oss", size=20e9),
        Model(id="gpt-oss:120b", family="gpt-oss", size=65e9),
    )}


class OneModelFamilies(unittest.TestCase):
    """--one-model-families: a family the change touches through its frontend
    alone gets one model (PR_CHAT's pick, else its smallest) in each suite its
    models run; a --families family still gets every model, and wins, and so
    does a draft family (API_EVERY_TOUCHED_MODEL)."""

    # gemma4e-dflash's two kinds of drafter: an MTP assistant and a DFlash draft.
    BOTH_DRAFTERS = {"gemma4-mtp:e4b", "nemotron3.5-bolt-dflash:e4b"}

    def test_chat_tests_one_model_of_each(self):
        cat = gemma_catalog()
        p = Plan(cat, "pr", [], one_model_families=["gemma4e", "gpt-oss", "lfm3"], families_only=True)
        # PR_CHAT's pick (gemma4e), else the smallest NPU model: a family PR_CHAT
        # maps to None (gpt-oss) still gets one, never the GPU entry.
        self.assertEqual(sorted(p.chat()), ["gemma4-it:e2b", "gpt-oss:20b", "lfm3:1.7b"])
        self.assertEqual(p.touched_families, {"gemma4e", "gpt-oss", "lfm3"})
        # Touched in full: every NPU model of each.
        p = Plan(cat, "pr", ["gemma4e", "gpt-oss", "lfm3"], families_only=True)
        self.assertEqual(sorted(p.chat()), ["gemma4-it:e2b", "gemma4-it:e4b", "gpt-oss:120b", "gpt-oss:20b",
                                            "lfm3:1.7b", "lfm3:8b", "nemotron3.5-bolt:e4b"])

    def test_families_win(self):
        p = Plan(gemma_catalog(), "pr", ["lfm3"], one_model_families=["lfm3", "gemma4e"], families_only=True)
        self.assertEqual(p.one_model_families, {"gemma4e"})
        self.assertEqual(sorted(p.chat()), ["gemma4-it:e2b", "lfm3:1.7b", "lfm3:8b"])

    def test_beside_the_whole_tier(self):
        # Not families_only: the pr tier's one model of every family stays, and a
        # one-model family adds its own pick where the tier has none for it.
        cat = gemma_catalog()
        chat = Plan(cat, "pr", [], one_model_families=["gemma4e", "gpt-oss"]).chat()
        self.assertIn("gpt-oss:20b", chat)
        for model in ("gemma4-it:e4b", "nemotron3.5-bolt:e4b", "gpt-oss:120b"):
            self.assertNotIn(model, chat)
        self.assertIn("gpt-oss:120b", Plan(cat, "pr", ["gpt-oss"]).chat())

    def test_every_suite_gets_one(self):
        cat = gemma_catalog()
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(cat, "pr", [], host_os=host, families_only=True,
                         one_model_families=["gemma4e", "lfm3", "d1"])
                # api and prefix_cache: one model of each chat family.
                self.assertEqual(sorted(p.suite("api")), ["gemma4-it:e2b", "lfm3:1.7b"])
                self.assertEqual(sorted(p.suite("prefix_cache")), ["gemma4-it:e2b", "lfm3:1.7b"])
                # asr_chat: one model with audio of each family that has one; decision: the family's smallest.
                self.assertEqual(p.suite("asr_chat"), ["gemma4-it:e2b"])
                self.assertEqual(p.suite("decision"), ["d1-omni:600m"])

    def test_draft_families_stay_in_full(self):
        # One frontend serves both kinds of drafter, and the smallest model would be the MTP one:
        # a draft family named one-model runs every model, both an MTP and a DFlash one, in each suite.
        cat = gemma_catalog()
        for host in ("linux", "windows"):
            for families_only in (True, False):
                with self.subTest(host=host, families_only=families_only):
                    p = Plan(cat, "pr", [], host_os=host, families_only=families_only,
                             one_model_families=["gemma4e", "gemma4e-dflash"])
                    self.assertEqual((p.families, p.one_model_families), ({"gemma4e-dflash"}, {"gemma4e"}))
                    suites = {"chat": p.chat(), "api": p.suite("api"), "asr_chat": p.suite("asr_chat")}
                    if families_only:
                        suites["prefix_cache"] = p.suite("prefix_cache")
                    for suite, models in suites.items():
                        self.assertLessEqual(self.BOTH_DRAFTERS, set(models), suite)
                    full = Plan(cat, "pr", ["gemma4e-dflash"], host_os=host, families_only=families_only,
                                one_model_families=["gemma4e"])
                    self.assertEqual((p.chat(), p.suite("api")), (full.chat(), full.suite("api")))

    def test_a_gpu_run_counts_them_as_touched(self):
        cat = {m.id: m for m in (
            Model(id="qwen3.8-oga-hipep:27b", family="qwen3.5", size=17e9, backend="oga-hipep"),
            Model(id="gemma3-oga-hipep:4b", family="gemma3", size=4e9, backend="oga-hipep"),
            Model(id="gemma3-oga-hipep:27b", family="gemma3", size=20e9, backend="oga-hipep"),
        )}
        self.assertEqual(Plan(cat, "pr", [], backend="oga-hipep", one_model_families=["gemma3"]).chat(),
                         ["gemma3-oga-hipep:4b", "qwen3.8-oga-hipep:27b"])

    def test_other_tiers_unchanged(self):
        cat = gemma_catalog()
        for tier in ("install", "full"):
            with self.subTest(tier=tier):
                self.assertEqual(Plan(cat, tier, [], one_model_families=["lfm3"]).chat(),
                                 Plan(cat, tier, []).chat())


# The drafter a draft package's files make: modeling_gemma4e_dflash.cpp loads
# an MTP assistant from a package with mtp_weight.q4nx (is_mtp_assistant_package)
# and a DFlash draft otherwise.
DRAFTER_FILES = {"mtp_weight.q4nx": "mtp", "dflash_weight.q4nx": "dflash", "dspark_weight.q4nx": "dspark"}


def drafter(entry: dict) -> str | None:
    files = {f for f in entry.get("files") or [] if isinstance(f, str)}
    return next((kind for name, kind in DRAFTER_FILES.items() if name in files), None)


def runner_catalog(cat: dict[str, dict]) -> dict[str, Model]:
    """The catalog as an aie2p runner's `flm list --json` lists it: the fields
    plan.load_catalog reads, entries only another NPU runs left out."""
    out = {}
    for mid, e in cat.items():
        platforms = e.get("supported_platforms")
        if platforms and not changes.RUNNER_PLATFORMS & set(platforms):
            continue
        out[mid] = Model(id=mid, family=changes.family_of(e), asr=bool(e.get("asr")),
                         labels=list(e.get("label") or []), size=float(e.get("size") or 0),
                         backend=changes.GPU_BACKEND if changes.runs_on_gpu(mid, e) else "flm",
                         base=e.get("base_model") or "")
    return out


class DraftFamilies(unittest.TestCase):
    """The real catalog through changes.py and the plan: a change to a draft
    family's frontend alone loads both kinds of drafter on the pull request."""

    def test_a_frontend_only_gemma4e_change_loads_an_mtp_and_a_dflash_model(self):
        text = (changes.REPO_ROOT / changes.MODEL_LIST).read_text(encoding="utf-8")
        cat = changes.load_catalog(text)
        models = runner_catalog(cat)
        for files in (["src/common/AutoModel/modeling_gemma4e.cpp"],
                      ["src/common/AutoModel/modeling_gemma4e_dflash.cpp"],
                      # Beside shared code: the whole pr tier, not families_only.
                      ["src/include/AutoModel/modeling_gemma4e.hpp", "src/common/AutoModel/automodel.cpp"]):
            d = changes.decide(files, None, text)
            d.pull_request = True
            out = d.outputs()
            for host in ("linux", "windows"):
                p = Plan(models, "pr", [f for f in out["families"].split(",") if f], host_os=host,
                         families_only=out["families_only"] == "true",
                         one_model_families=[f for f in out["one_model_families"].split(",") if f])
                suites = {"chat": p.chat(), "api": p.suite("api"), "asr_chat": p.suite("asr_chat")}
                if p.families_only:
                    suites["prefix_cache"] = p.suite("prefix_cache")
                for suite, ids in suites.items():
                    for family in sorted(API_EVERY_TOUCHED_MODEL):
                        with self.subTest(files=files, host=host, suite=suite, family=family):
                            kinds = {drafter(cat[m]) for m in ids if changes.family_of(cat[m]) == family}
                            self.assertEqual(kinds, {"mtp", "dflash"})

    def test_every_family_with_two_kinds_of_drafter_stays_in_full(self):
        """One model of a family whose draft packages come in two kinds would
        test one drafter: such a family must be a draft family, in plan.py
        (API_EVERY_TOUCHED_MODEL) and changes.py (TWO_DRAFTER_FAMILIES) alike."""
        kinds: dict = {}
        for mid, e in real_catalog().items():
            if drafter(e) and not changes.runs_on_gpu(mid, e):
                kinds.setdefault(changes.family_of(e), set()).add(drafter(e))
        mixed = {family for family, found in kinds.items() if len(found) > 1}
        self.assertLessEqual(mixed, API_EVERY_TOUCHED_MODEL)
        self.assertEqual(set(changes.TWO_DRAFTER_FAMILIES), API_EVERY_TOUCHED_MODEL)


def kernel_catalog() -> dict:
    return {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="qwen3.5:0.8b", family="qwen3.5", size=0.8e9),
        Model(id="qwen3.5:2b", family="qwen3.5", size=2e9),
        Model(id="qwen3.5:4b", family="qwen3.5", size=4e9),
        Model(id="qwen3.5:9b", family="qwen3.5", size=9e9),
        # Smaller than qwen3.5:9b: a GPU entry must never be the NPU pick.
        Model(id="qwen3.5-oga-hipep:9b", family="qwen3.5", size=7.5e9, backend="oga-hipep"),
        # A family PR_CHAT does not name.
        Model(id="kfam:8b", family="kfam", size=8e9),
        Model(id="kfam:2b", family="kfam", size=2e9),
        Model(id="d3:edge", family="d3", size=0.6e9, labels=["decision"]),
        Model(id="d3:turbo", family="d3", size=16e9, labels=["decision"]),
        Model(id="gemma4-it:e2b", family="gemma4e", size=3e9, asr=True),
        Model(id="gemma4-it:e4b", family="gemma4e", size=4e9, asr=True),
        Model(id="gemma4-mtp:e4b", family="gemma4e-dflash", size=0.16e9, asr=True, base="gemma4-it:e4b"),
        Model(id="nemotron3.5-bolt-dflash:e4b", family="gemma4e-dflash", size=0.27e9, asr=True,
              base="gemma4-it:e4b"),
    )}


class KernelModels(unittest.TestCase):
    """--kernel-models (changes.py kernel_models, devkit_stage.py's): the
    models a change's kernels run on, which those two pick output by output
    (for each changed kernel output, the smallest model that loads it). On
    the NPU pr tier each is required as it is, and stands for its family,
    which leaves one_model_families; the family's other models are not
    tested. A family in --families, a draft family among them, runs every
    model and gets no pick. Another tier, --models and --backend require
    every one."""

    QWEN35 = ["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"]

    def test_the_kernel_models_as_they_are(self):
        """No pick per family: two models of one family stay two (each
        loads an output the other does not, its size's lm_head say), and a
        large model is not swapped for a smaller one of its family, which
        would not load its kernels."""
        cat = kernel_catalog()
        for kernel in (self.QWEN35, ["qwen3.5:9b"], ["qwen3.5:9b", "qwen3.5:4b"], ["kfam:8b", "kfam:2b"],
                       # In the order given (the emitters sort them).
                       ["qwen3.5:9b", "kfam:8b", "d3:turbo", "qwen3.5:2b"]):
            with self.subTest(kernel=kernel):
                p = Plan(cat, "pr", [], kernel_models=kernel)
                self.assertEqual((p.kernel_picks, p.required), (kernel, kernel))

    def test_the_pick_runs_every_suite_of_its_kind(self):
        """As a model the change adds: chat, api and prefix_cache on both OSes
        for a chat model, the decision suite for a decision model; no other
        model of the family."""
        cat = kernel_catalog()
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(cat, "pr", [], host_os=host, families_only=True,
                         kernel_models=["qwen3.5:2b", "d3:edge"])
                self.assertEqual(p.kernel_picks, ["qwen3.5:2b", "d3:edge"])
                self.assertEqual((p.chat(), p.suite("api"), p.suite("prefix_cache")),
                                 (["qwen3.5:2b"], ["qwen3.5:2b"], ["qwen3.5:2b"]))
                self.assertEqual(p.suite("decision"), ["d3:edge"])
                self.assertEqual(p.planned(["chat", "prefix_cache", "api", "decision", "asr"]),
                                 ["qwen3.5:2b", "d3:edge"])
                # Beside the whole tier, the 9b folder alone runs 9b besides PR_CHAT's one model.
                p = Plan(cat, "pr", [], host_os=host, kernel_models=["qwen3.5:9b"])
                self.assertIn("qwen3.5:9b", p.suite("api"))
                self.assertEqual([m for m in p.chat() if cat[m].family == "qwen3.5"],
                                 ["qwen3.5:0.8b", "qwen3.5:9b"])

    def test_the_family_leaves_one_model_families(self):
        cat = kernel_catalog()
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(cat, "pr", [], host_os=host, families_only=True,
                         one_model_families=["qwen3.5", "kfam"], kernel_models=["qwen3.5:9b"])
                self.assertEqual((p.one_model_families, p.touched_families), ({"kfam"}, {"kfam"}))
                # The kernel pick stands for qwen3.5: not PR_CHAT's qwen3.5:0.8b as well.
                for models in (p.chat(), p.suite("api"), p.suite("prefix_cache")):
                    self.assertEqual(sorted(models), ["kfam:2b", "qwen3.5:9b"])

    def test_a_family_in_families_gets_no_pick(self):
        cat = kernel_catalog()
        every = ["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"]
        p = Plan(cat, "pr", ["qwen3.5"], families_only=True, one_model_families=["qwen3.5"],
                 kernel_models=["qwen3.5:9b"], required=["qwen3.5:2b"])
        self.assertEqual((p.kernel_picks, p.required, p.one_model_families), ([], ["qwen3.5:2b"], set()))
        self.assertEqual(sorted(p.chat()), every)
        # A draft family runs both kinds of drafter, as for its frontend: never one pick.
        p = Plan(cat, "pr", [], families_only=True, kernel_models=["gemma4-mtp:e4b", "qwen3.5:9b"])
        self.assertEqual((p.families, p.kernel_picks), ({"gemma4e-dflash"}, ["qwen3.5:9b"]))
        self.assertEqual(sorted(p.chat()), ["gemma4-mtp:e4b", "nemotron3.5-bolt-dflash:e4b", "qwen3.5:9b"])

    def test_models_the_catalog_lacks_or_another_backend_runs_are_left_out(self):
        """A model the package does not list has no stand-in (no other
        model was chosen for its kernels): run.py check_required warns of
        it, in each part, and the job goes on."""
        from types import SimpleNamespace
        from npu_test.harness import WARN
        from npu_test.run import check_required
        cat = kernel_catalog()
        p = Plan(cat, "pr", [], kernel_models=["gone:1b", "qwen3.5-oga-hipep:9b"])
        self.assertEqual((p.kernel_picks, p.required, p.unlisted_kernel_models), ([], [], ["gone:1b"]))
        p = Plan(cat, "pr", [], kernel_models=["gone:1b", "qwen3.5-oga-hipep:9b", "qwen3.5:9b", "gone:1b"])
        self.assertEqual((p.kernel_picks, p.required, p.unlisted_kernel_models),
                         (["qwen3.5:9b"], ["qwen3.5:9b"], ["gone:1b"]))
        for part, selected in (("", None), ("chat", ["chat", "decision"]), ("rest", ["chat", "decision"])):
            with self.subTest(part=part):
                results = []
                names = ["decision"] if part == "rest" else ["chat"]
                check_required(SimpleNamespace(record=results.append), p, names, set(), part, selected)
                self.assertEqual([(r.case, r.status, r.model) for r in results if r.model == "gone:1b"],
                                 [("kernel model", WARN, "gone:1b")])
                self.assertIn("does not list it on this machine, so this job does not test them on it",
                              next(r.detail for r in results if r.model == "gone:1b"))
        self.assertEqual(Plan(cat, "pr", [], kernel_models=["qwen3.5:9b"]).unlisted_kernel_models, [])

    def test_a_required_model_is_not_repeated(self):
        p = Plan(kernel_catalog(), "pr", [], required=["qwen3.5:0.8b", "new:1b"], kernel_models=self.QWEN35)
        self.assertEqual((p.kernel_picks, p.required), (self.QWEN35, ["qwen3.5:0.8b", "new:1b"] + self.QWEN35[1:]))

    def test_other_tiers_models_and_backend_require_every_one(self):
        cat = kernel_catalog()
        kernel = ["qwen3.5:9b", "gone:1b", "qwen3.5:0.8b", "d3:turbo", "qwen3.5:9b"]
        every = ["qwen3.5:9b", "qwen3.5:0.8b", "d3:turbo"]
        for tier, kw in (("install", {}), ("full", {}), ("pr", {"only_models": ["qwen3:0.6b"]}),
                         ("pr", {"backend": "oga-hipep"})):
            with self.subTest(tier=tier, **kw):
                p = Plan(cat, tier, [], one_model_families=["qwen3.5"], kernel_models=kernel,
                         required=["new:1b"], **kw)
                self.assertEqual((p.kernel_picks, p.required), (every, ["new:1b"] + every))
                self.assertEqual(p.one_model_families, {"qwen3.5"})
        # --models: the named models, and every kernel model besides.
        p = Plan(cat, "pr", [], only_models=["qwen3:0.6b"], kernel_models=kernel)
        self.assertEqual(p.chat(), ["qwen3:0.6b", "qwen3.5:9b", "qwen3.5:0.8b"])
        self.assertEqual(p.suite("decision"), ["d3:turbo"])
        # The install tier: its one chat model, and every kernel model.
        self.assertEqual(Plan(cat, "install", [], kernel_models=kernel).chat(),
                         ["qwen3:0.6b", "qwen3.5:9b", "qwen3.5:0.8b"])

    # PR 1551 (qwen3.5-dflash2:9b), Build and Test run 50328288730: its dev-kit
    # engine (qwen3_5vl_npu, which d3 uses too) reached d3 and qwen3.5, and
    # devkit-xclbins rebuilt kernels for nine models, whose 19 build outputs
    # devkit_stage.py runs on these three (test_devkit_stage.py
    # Selection.test_pr_1551): the 0.8B and 2B lm_heads on their Qwen3.5
    # sizes, not on the MiniCPM models that ship them too; the Qwen3.8 verify
    # kernels on qwen3.8-mtp:27b; the rest on the new draft packages the run
    # tests in full (qwen3.5-dflash2:4b and :9b load the 4B's and 9B's).
    PR1551_KERNELS = ["qwen3.5:0.8b", "qwen3.5:2b", "qwen3.8-mtp:27b"]

    def test_pr_1551(self):
        """Its catalog change runs qwen3.5-dflash2 in full and requires the
        new model; the engine runs d3 and qwen3.5 through one model each, and
        the staged kernels three models (qwen3.5's stands for it). So d3
        runs d3:edge, its smallest, and no job loads minicpm-v-4.7-moe:35b-a3b
        (22 GB) or qwen3.6-moe:35b-a3b (35 GB), which one model per family of
        the nine models given kernels did."""
        models = runner_catalog(real_catalog())
        # The entry the pull request adds (its family is touched in full: a catalog change).
        models.setdefault("qwen3.5-dflash2:9b", Model(id="qwen3.5-dflash2:9b", family="qwen3.5-dflash2",
                                                      size=1.1e9, base="qwen3.5:9b"))
        from npu_test.run import part_suites
        from npu_test.suites import ORDER
        picks = self.PR1551_KERNELS
        stand_in, dflash2 = PANELS["model"], ["qwen3.5-dflash2:4b", "qwen3.5-dflash2:9b"]
        hrx = [n for n in ORDER if n not in ("api", "serving")]
        for host in ("linux", "windows"):
            with self.subTest(host=host):
                p = Plan(models, "pr", ["qwen3.5-dflash2"], host_os=host, one_model_families=["d3", "qwen3.5"],
                         required=["qwen3.5-dflash2:9b"], kernel_models=self.PR1551_KERNELS, panel="model")
                self.assertEqual(p.kernel_picks, picks)
                self.assertEqual(p.required, ["qwen3.5-dflash2:9b"] + picks)
                self.assertEqual((p.families, p.one_model_families), ({"qwen3.5-dflash2"}, {"d3"}))
                self.assertEqual(set(p.chat()), set(stand_in + dflash2 + picks))
                for name in ("api", "prefix_cache"):
                    self.assertEqual(set(p.suite(name)), set(stand_in + ["qwen3.5-dflash2:9b"] + picks), name)
                self.assertEqual(p.suite("decision"), ["d3:edge"])
                for name in ("serving", "asr_chat", "embedding", "rerank", "whisper"):
                    self.assertEqual(p.suite(name), [], name)
                for job, names in (("xrt", list(ORDER)), ("hrx", hrx)):
                    planned = set()
                    for part in ("chat", "rest"):
                        planned |= set(p.planned(part_suites(names, part, p.panel)))
                    self.assertEqual(planned, set(stand_in + dflash2 + picks + ["d3:edge"]), job)
                    for model in ("qwen3.5:4b", "qwen3.5:9b", "d3:lite", "d3:turbo", "d3:ultra", "minicpm-ocr:1.0",
                                  "minicpm-v-4.7:1b", "minicpm-v-4.7-moe:35b-a3b", "qwen3.6-moe:35b-a3b"):
                        self.assertNotIn(model, planned, job)

    def test_run_takes_them(self):
        """run.py --kernel-models reaches the plan, its line names the picks,
        and the picks are pulled first, as required models, with no budget."""
        import subprocess
        import tempfile
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest import mock
        from npu_test import run
        self.assertEqual(run.parse_args(["--label", "x"]).kernel_models, "")
        plans, pulls = [], []
        suite = SimpleNamespace(NAME="chat", DESCRIPTION="records the plan", run=lambda ctx: plans.append(ctx.plan))
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run, "load_catalog", return_value=kernel_catalog()), \
                mock.patch.object(run.subprocess, "run",
                                  return_value=subprocess.CompletedProcess([], 0, "FLM v0.0.0", "")), \
                mock.patch.object(run.Context, "pull",
                                  lambda self, models, timeout, budget, required=False:
                                  pulls.append((list(models), required))), \
                mock.patch.dict(run.SUITES, {"chat": suite}), redirect_stdout(StringIO()) as out:
            run.main(["--label", "x", "--suites", "chat", "--families-only", "--one-model-families", "qwen3.5",
                      "--kernel-models", "qwen3.5:9b , qwen3.5:0.8b,gone:1b", "--output-dir", tmp])
        self.assertEqual([(p.kernel_picks, p.one_model_families, p.chat()) for p in plans],
                         [(["qwen3.5:9b", "qwen3.5:0.8b"], set(), ["qwen3.5:0.8b", "qwen3.5:9b"])])
        self.assertIn(", kernel picks: qwen3.5:9b, qwen3.5:0.8b (of 3 kernel models)", out.getvalue())
        self.assertEqual(pulls, [(["qwen3.5:0.8b", "qwen3.5:9b"], True)])

    def test_the_action_passes_them_on_both_systems(self):
        action = (changes.REPO_ROOT / ".github/actions/npu-test/action.yml").read_text(encoding="utf-8")
        self.assertIn("\n  kernel-models:\n", action)
        self.assertEqual(action.count("KERNEL_MODELS: ${{ inputs.kernel-models }}"), 2)
        self.assertIn('[ -n "${KERNEL_MODELS}" ] && args+=(--kernel-models "${KERNEL_MODELS}")', action)
        self.assertIn('if ($env:KERNEL_MODELS) { $cmdArgs += "--kernel-models=$env:KERNEL_MODELS" }', action)


class Decision(unittest.TestCase):
    def test_d1_and_labelled_models_are_decision_models_not_chat(self):
        for tier in ("install", "pr", "full"):
            with self.subTest(tier=tier):
                p = decision_plan(tier, ["d1", "d9"], required=["d1:2b", "d9:1b"])
                self.assertNotIn("d1:2b", p.chat())
                self.assertNotIn("d9:1b", p.chat())
                self.assertIn("d1:2b", p.suite("decision"))
                self.assertIn("d9:1b", p.suite("decision"))
                self.assertNotIn("d1:2b", p.suite("api"))

    def test_touching_d1_tests_every_d1_model(self):
        # Untouched, the pr tier tests one d3 and one d1 model: the server's
        # /v1/systemone handler and the frontend branch on the contract.
        self.assertEqual(decision_plan().suite("decision"), ["d3:lite", "d1-omni:600m"])
        self.assertEqual(decision_plan("install").suite("decision"), ["d3:lite"])
        self.assertEqual(decision_plan(families=["d1"]).suite("decision"),
                         ["d3:lite", "d1-omni:600m", "d1:2b"])

    def test_full_tests_every_decision_model(self):
        self.assertEqual(sorted(decision_plan("full").suite("decision")),
                         ["d1-omni:600m", "d1:2b", "d3:lite", "d3:turbo", "d9:1b"])

    def test_the_catalog_labels_its_decision_models(self):
        """The labels plan.py and changes.py route by are on every entry of
        the known non-chat families, and route each to its suite."""
        expected = {"d3": "decision", "d1": "decision", "embed-gemma": "embedding",
                    "whisper-v3": "asr", "whisper": "asr", "r2t2": "asr", "cohere-transcribe2": "asr"}
        for model_id, entry in real_catalog().items():
            family = changes.family_of(entry)
            if family in expected:
                with self.subTest(model=model_id):
                    self.assertEqual(changes.entry_suite(entry), expected[family])


def whisper_plan(tier="pr", families=(), **kw) -> Plan:
    cat = {m.id: m for m in (
        Model(id="qwen3:0.6b", family="qwen3", size=0.6e9),
        Model(id="whisper-v3:turbo", family="whisper-v3", asr=True, size=1e9),
        Model(id="whisper:medium", family="whisper", asr=True, size=0.8e9),
        Model(id="gemma4-it:e2b", family="gemma4e", vlm=True, asr=True, size=3e9),
        Model(id="r2t2:1.7b", family="r2t2", asr=True, size=2e9),
    )}
    return Plan(cat, tier, list(families), **kw)


class Whisper(unittest.TestCase):
    def test_every_whisper_family_is_not_chat(self):
        self.assertEqual(WHISPER_FAMILIES, {"whisper-v3", "whisper"})
        self.assertLessEqual(WHISPER_FAMILIES, TRANSCRIBE_FAMILIES)
        self.assertLessEqual(TRANSCRIBE_FAMILIES, NON_CHAT_FAMILIES)
        self.assertLessEqual(ENGLISH_ONLY_FAMILIES, TRANSCRIBE_FAMILIES)

    def test_a_new_whisper_model_goes_to_the_whisper_suite_only(self):
        for tier in ("install", "pr", "full"):
            with self.subTest(tier=tier):
                p = whisper_plan(tier, ["whisper"], required=["whisper:medium"])
                self.assertIn("whisper:medium", p.suite("whisper"))
                self.assertNotIn("whisper:medium", p.chat())
                self.assertNotIn("whisper:medium", p.suite("asr_chat"))
                self.assertIn("whisper:medium", p.planned(["asr"]))

    def test_turbo_alone_when_the_change_is_elsewhere(self):
        for tier in ("install", "pr"):
            with self.subTest(tier=tier):
                p = whisper_plan(tier)
                self.assertEqual(p.suite("whisper"), ["whisper-v3:turbo"])
                self.assertNotIn("whisper:medium", p.chat())
        self.assertEqual(sorted(whisper_plan().chat()), ["gemma4-it:e2b", "qwen3:0.6b"])

    def test_touching_the_whisper_family_adds_its_models(self):
        p = whisper_plan(families=["whisper"])
        self.assertEqual(sorted(p.suite("whisper")), ["whisper-v3:turbo", "whisper:medium"])

    def test_full_tests_every_whisper_model_and_no_whisper_through_chat(self):
        p = whisper_plan("full")
        self.assertEqual(sorted(p.suite("whisper")), ["whisper-v3:turbo", "whisper:medium"])
        self.assertEqual(sorted(p.suite("asr_chat")), ["gemma4-it:e2b", "r2t2:1.7b"])
        self.assertEqual(sorted(p.chat()), ["gemma4-it:e2b", "qwen3:0.6b"])

    def test_models_option_never_chats_with_whisper(self):
        p = whisper_plan(only_models=["whisper:medium", "qwen3:0.6b"])
        self.assertEqual(p.chat(), ["qwen3:0.6b"])


class Pressure(unittest.TestCase):
    """suites/pressure.py: PR auto-pick (required -> touched -> shared fallback),
    nightly UTC weekday rotation + Sunday weekly soak, and non-chat pressure."""

    def setUp(self):
        self.cat = runner_catalog(real_catalog())

    def test_a_pull_request_hammers_its_required_chat_models(self):
        p = Plan(self.cat, "pr", ["gemma4"], required=["gemma4-it:e2b"], only_models=["gemma4-it:e2b"])
        self.assertEqual(p.pressure(), ["gemma4-it:e2b"])
        self.assertEqual(p.pressure_partner("gemma4-it:e2b"), "qwen3:0.6b")
        self.assertEqual(p.planned(["pressure"]), ["gemma4-it:e2b", "qwen3:0.6b"])

    def test_missing_test_models_auto_picks_touched_chat_models(self):
        for kw in ({}, {"panel": "server"}, {"families_only": True}):
            with self.subTest(**kw):
                p = Plan(self.cat, "pr", ["qwen3"], **kw)
                self.assertEqual(p.pressure(), ["qwen3:0.6b"])
        # Kernel picks come ahead of touched families; capped at PRESSURE_MAX_MODELS.
        p = Plan(self.cat, "pr", ["qwen3", "llama3.2", "gemma4e"], kernel_models=["qwen3.5:4b"])
        self.assertEqual(p.pressure()[0], "qwen3.5:4b")
        self.assertEqual(len(p.pressure()), PRESSURE_MAX_MODELS)
        self.assertTrue(p.pressure_left_out())
        # Install tier and GPU backend never hammer anything.
        self.assertEqual(Plan(self.cat, "install", ["qwen3"], required=["gemma4-it:e2b"]).pressure(), [])
        self.assertEqual(Plan(self.cat, "pr", ["qwen3"], backend="oga-hipep").pressure(), [])

    def test_shared_change_without_touched_family_falls_back_to_small_chat_model(self):
        for kw in ({}, {"panel": "server"}):
            with self.subTest(**kw):
                self.assertEqual(Plan(self.cat, "pr", [], **kw).pressure(), list(PRESSURE_PR_FALLBACK))
        # Stand-in model panel and families_only do not add the fallback (StandInPanel invariants).
        for kw in ({"families_only": True}, {"panel": "model"}):
            with self.subTest(**kw):
                self.assertEqual(Plan(self.cat, "pr", [], **kw).pressure(), [])

    def test_nonchat_models_route_to_pressure_nonchat(self):
        embed = next(m.id for m in self.cat.values() if pressure_nonchat_kind(m) == "embedding")
        whisper = next(m.id for m in self.cat.values() if pressure_nonchat_kind(m) == "asr")
        rerank = next(m.id for m in self.cat.values() if pressure_nonchat_kind(m) == "rerank")
        tts = next(m.id for m in self.cat.values() if pressure_nonchat_kind(m) == "tts")
        # Explicit non-chat model with no touched chat family runs non-chat pressure only (no chat fallback).
        p = Plan(self.cat, "pr", [], required=[embed])
        self.assertEqual(p.pressure(), [])
        self.assertEqual(p.pressure_nonchat(), [embed])
        self.assertEqual(p.suite("pressure"), [embed])
        self.assertEqual(p.planned(["pressure"]), [embed])
        # Explicit non-chat + touched chat family runs both.
        p_both = Plan(self.cat, "pr", ["qwen3"], required=[embed])
        self.assertEqual(p_both.pressure(), ["qwen3:0.6b"])
        self.assertEqual(p_both.pressure_nonchat(), [embed])
        self.assertEqual(p_both.suite("pressure"), ["qwen3:0.6b", embed])
        # Non-chat only --models suppresses chat fallback even when families are touched.
        p_only = Plan(self.cat, "pr", ["qwen3"], required=[whisper], only_models=[whisper])
        self.assertEqual(p_only.pressure(), [])
        self.assertEqual(p_only.pressure_nonchat(), [whisper])
        # Cap at PRESSURE_NONCHAT_MAX_MODELS with overflow in pressure_nonchat_left_out().
        three = [embed, whisper, rerank]
        p_cap = Plan(self.cat, "pr", [], required=three)
        self.assertEqual(PRESSURE_NONCHAT_MAX_MODELS, 2)
        self.assertEqual(p_cap.pressure_nonchat(), three[:2])
        self.assertEqual(p_cap.pressure_nonchat_left_out(), three[2:])
        # Touched TTS family auto-picks TTS for non-chat pressure.
        p_tts = Plan(self.cat, "pr", [self.cat[tts].family])
        self.assertEqual(p_tts.pressure(), [])
        self.assertTrue(p_tts.pressure_nonchat())
        self.assertEqual(pressure_nonchat_kind(self.cat[p_tts.pressure_nonchat()[0]]), "tts")
        # Install tier and GPU backend skip non-chat pressure too.
        self.assertEqual(Plan(self.cat, "install", [], required=[embed]).pressure_nonchat(), [])
        self.assertEqual(Plan(self.cat, "pr", [], required=[embed], backend="oga-hipep").pressure_nonchat(), [])

    def test_at_most_two_a_job_the_rest_warn(self):
        three = ["gemma4-it:e2b", "qwen3.5:4b", "llama3.2:1b"]
        p = Plan(self.cat, "pr", [], required=three, only_models=three)
        self.assertEqual(PRESSURE_MAX_MODELS, 2)
        self.assertEqual(p.pressure(), three[:2])
        self.assertEqual(p.pressure_left_out(), three[2:])
        self.assertEqual(p.suite("pressure"), three[:2])

    def test_the_nightly_rotates_by_weekday_and_soaks_on_sunday(self):
        for day in range(7):
            with self.subTest(day=day):
                p = Plan(self.cat, "full", [], pressure_day=day)
                self.assertEqual(p.pressure(), list(PRESSURE_NIGHTLY_ROTATION[day]))
                self.assertEqual(p.pressure_left_out(), [])
                self.assertEqual(p.pressure_nonchat(), list(PRESSURE_NIGHTLY_NONCHAT_ROTATION[day]))
                self.assertEqual(p.pressure_nonchat_left_out(), [])
                self.assertEqual(p.pressure_is_weekly_soak(), day == PRESSURE_WEEKLY_SOAK_DAY)
                self.assertEqual([p.pressure_partner(m) for m in p.pressure()],
                                 ["qwen3:0.6b"] * len(p.pressure()))
        with self.assertRaises(ValueError):
            Plan(self.cat, "full", [], pressure_day=7)
        with self.assertRaises(ValueError):
            Plan(self.cat, "full", [], pressure_day=-1)

    def test_the_partner_is_another_model(self):
        p = Plan(self.cat, "full", [], pressure_day=0)
        self.assertEqual(p.pressure_partner("qwen3:0.6b"), "llama3.2:1b")
        p.unavailable = {"qwen3:0.6b", "llama3.2:1b"}
        self.assertEqual(p.pressure_partner("gemma4-it:e2b"), "")

    def test_partners_are_in_the_catalog(self):
        for model_id in PRESSURE_PARTNERS:
            self.assertIn(model_id, self.cat)
            self.assertTrue(is_chat(self.cat[model_id]))

    def test_only_the_chat_part_or_nonchat_only_rest_runs_it(self):
        from npu_test.run import with_pressure
        self.assertEqual(with_pressure(["chat", "asr"], "chat"), ["chat", "asr", "pressure"])
        self.assertEqual(with_pressure(["asr"], "chat"), ["asr", "pressure"])
        self.assertEqual(with_pressure(["serving", "api"], "rest"), ["serving", "api"])
        # When chat part exists, rest does not duplicate pressure even if rest has non-chat suites.
        self.assertEqual(with_pressure(["serving", "asr"], "rest", ["chat", "serving", "asr"], ""),
                         ["serving", "asr"])
        # When only non-chat suites are selected (so chat part is empty), rest runs pressure.
        self.assertEqual(with_pressure(["asr"], "rest", ["asr"], ""), ["asr", "pressure"])
        self.assertEqual(with_pressure(["tts"], "rest", ["tts"], ""), ["tts", "pressure"])
        self.assertEqual(with_pressure(["embedding", "rerank"], "rest", ["embedding", "rerank"], ""),
                         ["embedding", "rerank", "pressure"])
        # With a panel + api, CHAT_PANEL_EXTRA puts asr in chat, so rest does not run pressure.
        self.assertEqual(with_pressure(["api"], "rest", ["api", "asr"], "server"), ["api"])
        self.assertEqual(with_pressure(["chat"], ""), ["chat"])
        self.assertEqual(with_pressure([], "chat"), [])
        self.assertEqual(with_pressure(["chat", "pressure"], "chat"), ["chat", "pressure"])


class PressureOptions(unittest.TestCase):
    """The pressure plan's run options (plan.py, below PRESSURE_PR_FALLBACK):
    --pressure-first, --pressure-hammer off with --pressure-hammer-keep, and
    --pr-fail-fast's order, on the real catalog."""

    # #1726's Test models line: two models hammered, two left out.
    LINE_1726 = ["gemma4-it:e4b", "gemma4-it:e2b", "gemma4-mtp:e4b", "nemotron3.5-bolt:e4b"]

    def setUp(self):
        self.cat = runner_catalog(real_catalog())

    def listed(self, models, **kw) -> Plan:
        """A pull request's plan with a Test models line (required and --models)."""
        return Plan(self.cat, "pr", [], required=list(models), only_models=list(models), **kw)

    def test_pressure_first_goes_ahead_within_the_cap(self):
        monday = list(PRESSURE_NIGHTLY_ROTATION[0])
        p = Plan(self.cat, "full", [], pressure_day=0, pressure_first=["qwen3:0.6b"])
        self.assertEqual(p.pressure(), ["qwen3:0.6b", monday[0]])
        self.assertEqual(p.pressure_left_out(), monday[1:])
        self.assertEqual(p.pressure_first_ignored(), [])
        self.assertIn("qwen3:0.6b", p.planned(["pressure"]))
        # Two take the cap: the rotation's models are left out (not-hammered),
        # on any day but the soak's (test_the_weekly_soak_keeps_its_slot_and_length).
        p = Plan(self.cat, "full", [], pressure_day=0, pressure_first=["qwen3:0.6b", "lfm2:1.2b"])
        self.assertEqual(p.pressure(), ["qwen3:0.6b", "lfm2:1.2b"])
        self.assertEqual(p.pressure_left_out(), monday)
        # A rotation model named first is hammered once, first.
        p = Plan(self.cat, "full", [], pressure_day=0, pressure_first=[monday[1]])
        self.assertEqual(p.pressure(), [monday[1], monday[0]])
        self.assertEqual(p.pressure_left_out(), [])
        # On the pr tier too, ahead of the touched families' picks.
        self.assertEqual(Plan(self.cat, "pr", ["qwen3"], pressure_first=["lfm2:1.2b"]).pressure(),
                         ["lfm2:1.2b", "qwen3:0.6b"])
        # Without it, the plan is as before.
        self.assertEqual(Plan(self.cat, "full", [], pressure_day=0, pressure_first=[]).pressure(), monday)
        # No pressure on the install tier or for a GPU backend, named first or not.
        self.assertEqual(Plan(self.cat, "install", [], pressure_first=["qwen3:0.6b"]).pressure(), [])
        self.assertEqual(Plan(self.cat, "pr", [], backend="oga-hipep", pressure_first=["qwen3:0.6b"]).pressure(), [])

    def test_pressure_first_ignores_what_is_no_npu_chat_model_here(self):
        embed = next(m.id for m in self.cat.values() if pressure_nonchat_kind(m) == "embedding")
        gpu = next(m.id for m in self.cat.values() if m.backend == "oga-hipep" and is_chat(m))
        p = Plan(self.cat, "full", [], pressure_day=0,
                 pressure_first=["gone:1b", embed, gpu, "qwen3:0.6b", "qwen3:0.6b"])
        self.assertEqual(p.pressure(), ["qwen3:0.6b", PRESSURE_NIGHTLY_ROTATION[0][0]])
        ignored = dict(p.pressure_first_ignored())
        self.assertEqual(list(ignored), ["gone:1b", embed, gpu])
        self.assertIn("does not list it", ignored["gone:1b"])
        self.assertEqual(ignored[embed], "it is not a chat model")
        self.assertEqual(ignored[gpu], "another backend runs it")
        # Nor does it reach the non-chat pressure.
        self.assertEqual(p.pressure_nonchat(), list(PRESSURE_NIGHTLY_NONCHAT_ROTATION[0]))
        self.assertNotIn(embed, p.pressure_nonchat())
        # One the run cannot hammer for another reason is a warning too, not
        # left out unsaid: --models leaves it out, it was not pulled, or the
        # run hammers no chat model at all.
        p = self.listed(["gemma4-it:e2b"], pressure_first=["qwen3:0.6b", "lfm2:1.2b"])
        p.unavailable.add("lfm2:1.2b")
        self.assertEqual(p.pressure(), ["gemma4-it:e2b"])
        self.assertEqual(p.pressure_first_ignored(),
                         [("qwen3:0.6b", "--models leaves it out"),
                          ("lfm2:1.2b", "this run could not pull it, or it is larger than the runner holds")])
        self.assertEqual(Plan(self.cat, "install", [], pressure_first=["qwen3:0.6b"]).pressure_first_ignored(),
                         [("qwen3:0.6b", "the install tier hammers no chat model")])
        self.assertEqual(Plan(self.cat, "pr", [], backend="oga-hipep", pressure_first=[gpu]).pressure_first_ignored(),
                         [(gpu, "a --backend oga-hipep run hammers no chat model")])
        # One the cap leaves out is pressure_left_out()'s, not ignored.
        p = Plan(self.cat, "full", [], pressure_day=0, pressure_first=["qwen3:0.6b", "lfm2:1.2b", "llama3.2:1b"])
        self.assertEqual(p.pressure_left_out(), ["llama3.2:1b", *PRESSURE_NIGHTLY_ROTATION[0]])
        self.assertEqual(p.pressure_first_ignored(), [])

    def test_the_weekly_soak_keeps_its_slot_and_length(self):
        """On the soak day --pressure-first goes after the soak's model, so
        both OSes soak the same model first on a fresh server, and only the
        soak's model gets its length; the others the usual one."""
        (soak,) = PRESSURE_NIGHTLY_ROTATION[PRESSURE_WEEKLY_SOAK_DAY]
        sunday = dict(pressure_day=PRESSURE_WEEKLY_SOAK_DAY)
        self.assertEqual(Plan(self.cat, "full", [], **sunday).pressure(), [soak])
        p = Plan(self.cat, "full", [], pressure_first=["qwen4-dflash2:35b-a3b"], **sunday)
        self.assertEqual(p.pressure(), [soak, "qwen4-dflash2:35b-a3b"])
        self.assertEqual(p.pressure_left_out(), [])
        self.assertEqual([p.pressure_soaks(m) for m in p.pressure()], [True, False])
        # Two named: the second is left out (not-hammered), not the soak.
        p = Plan(self.cat, "full", [], pressure_first=["qwen4-dflash2:35b-a3b", "qwen4-lowmem:35b-a3b"], **sunday)
        self.assertEqual(p.pressure(), [soak, "qwen4-dflash2:35b-a3b"])
        self.assertEqual(p.pressure_left_out(), ["qwen4-lowmem:35b-a3b"])
        # The soak's model named too: once, first, still the soak.
        p = Plan(self.cat, "full", [], pressure_first=["qwen4-dflash2:35b-a3b", soak], **sunday)
        self.assertEqual(p.pressure(), [soak, "qwen4-dflash2:35b-a3b"])
        self.assertEqual([p.pressure_soaks(m) for m in p.pressure()], [True, False])
        # No soak on another day, on the pr tier or for a GPU backend.
        for plan in (Plan(self.cat, "full", [], pressure_day=day) for day in range(7) if day != PRESSURE_WEEKLY_SOAK_DAY):
            self.assertFalse(any(plan.pressure_soaks(m) for m in plan.pressure()))
        self.assertFalse(Plan(self.cat, "pr", [], required=[soak], **sunday).pressure_soaks(soak))
        self.assertFalse(Plan(self.cat, "full", [], backend="oga-hipep", **sunday).pressure_soaks(soak))

    def test_fail_fast_sorts_the_capped_list_and_keeps_who_is_hammered(self):
        plain, fast = self.listed(self.LINE_1726), self.listed(self.LINE_1726, pr_fail_fast=True)
        self.assertEqual(plain.pressure(), ["gemma4-it:e4b", "gemma4-it:e2b"])
        self.assertEqual(fast.pressure(), ["gemma4-it:e2b", "gemma4-it:e4b"])
        # Sorted after the cap: the same models, and the same ones left out.
        self.assertEqual(fast.pressure_left_out(), plain.pressure_left_out())
        self.assertEqual(fast.pressure_left_out(), ["gemma4-mtp:e4b", "nemotron3.5-bolt:e4b"])
        self.assertEqual(set(fast.planned(["pressure"])), set(plain.planned(["pressure"])))
        # Sorted before it, the drafter, smaller than both, would be hammered
        # and the line's first model left out.
        self.assertLess(self.cat["gemma4-mtp:e4b"].size, self.cat["gemma4-it:e2b"].size)
        # Kernel picks and touched families: the same set, smallest first.
        kw = dict(kernel_models=["qwen3.5:4b"])
        plain = Plan(self.cat, "pr", ["qwen3", "llama3.2", "gemma4e"], **kw)
        fast = Plan(self.cat, "pr", ["qwen3", "llama3.2", "gemma4e"], pr_fail_fast=True, **kw)
        self.assertEqual(plain.pressure()[0], "qwen3.5:4b")
        self.assertEqual(set(fast.pressure()), set(plain.pressure()))
        self.assertEqual(fast.pressure(), sorted(plain.pressure(), key=fast.size_with_base))
        self.assertEqual(fast.pressure_left_out(), plain.pressure_left_out())

    def test_fail_fast_orders_a_draft_by_its_target_too(self):
        """qwen4-dflash2's 0.43 GB draft loads the 45 GB qwen4 target: it goes
        after qwen4-lowmem (38 GB), which raw catalog size would reverse."""
        line = ["qwen4-dflash2:35b-a3b", "qwen4-lowmem:35b-a3b"]
        draft, lowmem = (self.cat[m] for m in line)
        self.assertLess(draft.size, lowmem.size)
        p = self.listed(line, pr_fail_fast=True)
        self.assertEqual(p.size_with_base("qwen4-dflash2:35b-a3b"), draft.size + self.cat[draft.base].size)
        self.assertEqual(p.size_with_base("qwen4-lowmem:35b-a3b"), lowmem.size)
        self.assertEqual(p.size_with_base("gone:1b"), 0.0)
        self.assertEqual(p.pressure(), ["qwen4-lowmem:35b-a3b", "qwen4-dflash2:35b-a3b"])
        self.assertEqual(self.listed(line).pressure(), line)
        # Whether the target is installed does not matter (missing() counts
        # the base only when it is not).
        self.cat[draft.base].installed = True
        self.assertEqual(self.listed(line, pr_fail_fast=True).pressure(), line[::-1])
        # A tie keeps the line's order.
        twins = ["nemotron3.5-bolt-dflash-flash:e4b", "nemotron3.5-bolt-dflash:e4b"]
        self.assertEqual(p.size_with_base(twins[0]), p.size_with_base(twins[1]))
        for line in (twins, twins[::-1]):
            with self.subTest(line=line):
                self.assertEqual(self.listed(line, pr_fail_fast=True).pressure(), line)

    def test_the_nightly_and_a_push_keep_the_plans_order(self):
        """Only --pr-fail-fast reorders: the nightly's rotation and a push's
        picks (the pr tier too) come as they always did."""
        for day in range(7):
            with self.subTest(day=day):
                self.assertEqual(Plan(self.cat, "full", [], pressure_day=day).pressure(),
                                 list(PRESSURE_NIGHTLY_ROTATION[day]))
        self.assertEqual(self.listed(self.LINE_1726).pressure(), self.LINE_1726[:PRESSURE_MAX_MODELS])

    def test_the_hammer_off_but_for_the_kept_models(self):
        line = ["gemma4-it:e2b", "qwen3.5:4b"]
        on = self.listed(line)
        self.assertTrue(all(on.hammers(m) for m in line))
        off = self.listed(line, pressure_hammer=False, pressure_hammer_keep=["qwen3.5:4b"])
        self.assertEqual([off.hammers(m) for m in line], [False, True])
        # The same models run reference, perf and reference-after either way.
        self.assertEqual(off.pressure(), on.pressure())
        # A partner only for a hammered model: no other case switches models.
        self.assertEqual(on.planned(["pressure"]), line + ["qwen3:0.6b"])
        self.assertEqual(off.planned(["pressure"]), line + ["qwen3:0.6b"])
        none = self.listed(line, pressure_hammer=False)
        self.assertEqual(none.planned(["pressure"]), line)
        self.assertFalse(any(none.hammers(m) for m in line))


if __name__ == "__main__":
    unittest.main()
