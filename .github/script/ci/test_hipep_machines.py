"""Tests for hipep_machines.py. Run: python3 .github/script/ci/test_hipep_machines.py"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hipep_machines  # noqa: E402

SCRIPT = HERE / "hipep_machines.py"


def config(*machines: dict) -> str:
    return json.dumps({"machines": list(machines)})


def machine(mid: str, *labels: str, **fields) -> dict:
    return {"id": mid, "runs-on": ["self-hosted", "windows", "x64", "oga-hipep", *labels], **fields}


NPU_RUNNERS = {"id": "npu-runners", "runs-on": ["self-hosted", "windows", "x64", "npu", "sweep", "oga-hipep"],
               "max-model-gb": 32, "max-tier": "pr", "changed-models": False}


class Load(unittest.TestCase):
    def test_repository_config(self):
        """The committed config loads, and enables at least one kind."""
        text = (hipep_machines.REPO_ROOT / hipep_machines.CONFIG).read_text(encoding="utf-8")
        machines = hipep_machines.load(text)
        self.assertTrue(any(m["enabled"] for m in machines))

    def test_defaults(self):
        (m,) = hipep_machines.load(config(machine("stx-halo", "stx-halo")))
        self.assertEqual((m["enabled"], m["max-model-gb"], m["max-tier"], m["changed-models"],
                          m["standby"], m["full-every-days"]), (True, 0, "full", True, False, None))

    def test_full_every_days(self):
        """A whole number of days from 1 to 28 on a kind with a full tier;
        anything else, a typo among it, fails the config, whose check fails
        the run, rather than turning the cadence off or into something else."""
        for days in (1, 7, 28):
            with self.subTest(days=days):
                (m,) = hipep_machines.load(config(machine("stx-halo", "stx-halo", **{"full-every-days": days})))
                self.assertEqual(m["full-every-days"], days)
        for days in (0, 29, -7, 7.0, 6.5, "7", True, False, None, [7]):
            with self.subTest(days=days):
                with self.assertRaisesRegex(ValueError, "^stx-halo: full-every-days must be a whole number"):
                    hipep_machines.load(config(machine("stx-halo", "stx-halo", **{"full-every-days": days})))
        with self.assertRaisesRegex(ValueError, "^npu-runners: full-every-days needs max-tier full"):
            hipep_machines.load(config({**NPU_RUNNERS, "full-every-days": 7}))
        # The committed config: the STX Halo's full tier weekly, the shared runners' panel nightly.
        text = (hipep_machines.REPO_ROOT / hipep_machines.CONFIG).read_text(encoding="utf-8")
        self.assertEqual({m["id"]: m["full-every-days"] for m in hipep_machines.load(text)},
                         {"stx-halo": 7, "npu-runners": None})

    def test_shares_the_npu_runners(self):
        (m,) = hipep_machines.load(config(NPU_RUNNERS))
        self.assertEqual((m["runs-on"][3:], m["max-model-gb"], m["max-tier"], m["changed-models"]),
                         (["npu", "sweep", "oga-hipep"], 32, "pr", False))

    def test_rejects(self):
        bad = {
            "no self-hosted": {"id": "stx", "runs-on": ["windows", "oga-hipep"]},
            "labels not a list": {"id": "stx", "runs-on": "self-hosted"},
            "upper-case id": machine("STX", "stx"),
            "string limit": machine("stx", "stx", **{"max-model-gb": "16"}),
            "negative limit": machine("stx", "stx", **{"max-model-gb": -1}),
            "enabled as a string": machine("stx", "stx", enabled="false"),
            "unknown max-tier": machine("stx", "stx", **{"max-tier": "nightly"}),
            "changed-models as a string": machine("stx", "stx", **{"changed-models": "false"}),
            "standby as a string": machine("stx", "stx", standby="true"),
        }
        for why, entry in bad.items():
            with self.subTest(why):
                with self.assertRaises(ValueError):
                    hipep_machines.load(config(entry))
        with self.assertRaises(ValueError):
            hipep_machines.load(config(machine("stx", "stx"), machine("stx", "stx")))


class Pick(unittest.TestCase):
    MACHINES = hipep_machines.load(config(
        machine("stx-halo", "stx-halo"),
        machine("stx", "stx", enabled=False, **{"max-model-gb": 16}),
        NPU_RUNNERS))

    def ids(self, only: str) -> tuple[list[str], list[str]]:
        chosen, unknown = hipep_machines.pick(self.MACHINES, only)
        return [m["id"] for m in chosen], unknown

    def tiers(self, tier: str) -> list[tuple[str, str]]:
        chosen, _ = hipep_machines.pick(self.MACHINES, "")
        return [(m["id"], m["tier"]) for m in json.loads(hipep_machines.matrix(chosen, tier))]

    def test_enabled_by_default(self):
        self.assertEqual(self.ids(""), (["stx-halo", "npu-runners"], []))
        self.assertEqual(self.ids(" , "), (["stx-halo", "npu-runners"], []))

    def test_only(self):
        self.assertEqual(self.ids("stx"), (["stx"], []))
        self.assertEqual(self.ids("npu-runners, stx-halo"), (["stx-halo", "npu-runners"], []))
        self.assertEqual(self.ids("none"), ([], []))
        self.assertEqual(self.ids("stx,strix"), (["stx"], ["strix"]))

    def test_matrix(self):
        chosen, _ = hipep_machines.pick(self.MACHINES, "npu-runners")
        self.assertEqual(json.loads(hipep_machines.matrix(chosen, "pr")),
                         [{"id": "npu-runners",
                           "runs-on": ["self-hosted", "windows", "x64", "npu", "sweep", "oga-hipep"],
                           "max-model-gb": 32, "tier": "pr", "changed-models": "", "minutes": 120}])
        self.assertEqual(hipep_machines.matrix([], "full"), "[]")

    def test_changed_models(self):
        """Only the kinds that test the change's models get them."""
        chosen, _ = hipep_machines.pick(self.MACHINES, "")
        rows = json.loads(hipep_machines.matrix(chosen, "pr", "gemma3-oga-hipep:4b,gpt-oss-oga-hipep:120b"))
        self.assertEqual([(m["id"], m["changed-models"]) for m in rows],
                         [("stx-halo", "gemma3-oga-hipep:4b,gpt-oss-oga-hipep:120b"), ("npu-runners", "")])

    def test_changed_models_go_to_every_kind_when_no_taker_runs(self):
        """A change's models are required: with only kinds that leave them to
        others running, those kinds test them (one larger than max-model-gb
        is a skip there)."""
        chosen, _ = hipep_machines.pick(self.MACHINES, "npu-runners")
        rows = json.loads(hipep_machines.matrix(chosen, "pr", "gemma3-oga-hipep:4b"))
        self.assertEqual([(m["id"], m["changed-models"]) for m in rows],
                         [("npu-runners", "gemma3-oga-hipep:4b")])

    def test_max_tier(self):
        self.assertEqual(self.tiers("full"), [("stx-halo", "full"), ("npu-runners", "pr")])
        self.assertEqual(self.tiers("pr"), [("stx-halo", "pr"), ("npu-runners", "pr")])
        self.assertEqual(self.tiers("install"), [("stx-halo", "install"), ("npu-runners", "install")])


# A catalog of oga-hipep models, as src/model_list.json has them (size in bytes).
CATALOG = json.dumps({"models": {
    "qwen3.8-oga-hipep": {"27b": {"name": "q38", "size": 16.9e9, "details": {"family": "qwen3.5"}}},
    "qwen3.5-oga-hipep": {"122b-a10b": {"name": "q35", "size": 71.8e9, "details": {"family": "qwen3.5"}}},
    "gemma4-it-oga-hipep": {"26b-a4b": {"name": "g4", "size": 16.6e9, "details": {"family": "gemma4e"}}},
    "gemma3-oga-hipep": {"4b": {"name": "g3", "size": 4.4e9, "details": {"family": "gemma3"}}},
    "gpt-oss-oga-hipep": {"120b": {"name": "go", "size": 69.3e9, "details": {"family": "gpt-oss"}}},
    "lfm2": {"1b": {"name": "lfm2", "size": 1e9, "details": {"family": "lfm2"}}},
}})


class Standby(unittest.TestCase):
    MACHINES = hipep_machines.load(config(machine("stx-halo", "stx-halo", standby=True), NPU_RUNNERS))

    def ids(self, tier="pr", changed="", families=(), models=(), only="", catalog=CATALOG):
        chosen, _ = hipep_machines.pick(self.MACHINES, only)
        kept, notes = hipep_machines.standby(chosen, tier, changed, set(families), list(models), catalog)
        return [m["id"] for m in kept]

    def test_the_shared_runners_test_a_plain_pull_request(self):
        self.assertEqual(self.ids(), ["npu-runners"])
        # A family whose model they hold.
        self.assertEqual(self.ids(families=["gemma3", "qwen3.5", "lfm2"]), ["npu-runners"])

    def test_the_full_tier_runs_every_kind(self):
        self.assertEqual(self.ids("full"), ["stx-halo", "npu-runners"])

    def test_new_weights_need_the_standby_kind(self):
        self.assertEqual(self.ids(changed="gemma3-oga-hipep:4b"), ["stx-halo", "npu-runners"])
        rows = json.loads(hipep_machines.matrix(
            [m for m in self.MACHINES], "pr", "gemma3-oga-hipep:4b"))
        self.assertEqual([(m["id"], m["changed-models"]) for m in rows],
                         [("stx-halo", "gemma3-oga-hipep:4b"), ("npu-runners", "")])

    def test_a_model_larger_than_the_others_hold_needs_it(self):
        self.assertEqual(self.ids(families=["gpt-oss"]), ["stx-halo", "npu-runners"])
        self.assertEqual(self.ids(models=["qwen3.5-oga-hipep:122b-a10b"]), ["stx-halo", "npu-runners"])
        # A dispatch naming only small models leaves it out, whatever the families.
        self.assertEqual(self.ids(families=["gpt-oss"], models=["gemma3-oga-hipep:4b"]), ["npu-runners"])

    def test_the_merge_queue_runs_it_only_for_new_weights_or_alone(self):
        """--merge-queue: a model larger than the others hold is no reason
        (the pull request's run tested it there), and the note names it; new
        weights, or no other kind running, still are; an enabled:false kind
        stays out (the flag does not go through --only)."""
        def run(**kw):
            chosen, _ = hipep_machines.pick(self.MACHINES, kw.get("only", ""))
            return hipep_machines.standby(chosen, "pr", kw.get("changed", ""), set(kw.get("families", ())),
                                          list(kw.get("models", ())), CATALOG, merge_queue=True)
        kept, notes = run(families=["gpt-oss"])
        self.assertEqual([m["id"] for m in kept], ["npu-runners"])
        self.assertTrue(any("not in the merge queue" in n and "gpt-oss" in n for n in notes), notes)
        kept, _ = run(changed="gemma3-oga-hipep:4b")
        self.assertEqual([m["id"] for m in kept], ["stx-halo", "npu-runners"])
        kept, _ = run(only="stx-halo")
        self.assertEqual([m["id"] for m in kept], ["stx-halo"])
        # The full tier is unchanged.
        chosen, _ = hipep_machines.pick(self.MACHINES, "")
        kept, _ = hipep_machines.standby(chosen, "full", "", {"gpt-oss"}, [], CATALOG, merge_queue=True)
        self.assertEqual([m["id"] for m in kept], ["stx-halo", "npu-runners"])
        # A disabled kind stays out of the merge queue too.
        machines = hipep_machines.load(config(machine("stx-halo", "stx-halo", standby=True),
                                              {**NPU_RUNNERS, "enabled": False}))
        chosen, _ = hipep_machines.pick(machines, "")
        kept, _ = hipep_machines.standby(chosen, "pr", "", {"gpt-oss"}, [], CATALOG, merge_queue=True)
        self.assertEqual([m["id"] for m in kept], ["stx-halo"])

    def test_a_queue_tested_push_runs_only_what_the_queue_left_out(self):
        """--queue-tested: the kinds a push runs that its merge_group run
        (--merge-queue, same change) did not; that run tested the rest on
        this exact tree, or main's copy judged there that the change needs
        no NPU test (the push cannot tell the two apart, and need not: it
        runs the same kinds either way). The lines name what the queue
        chooses, which is true of both."""
        def left(**kw):
            chosen, _ = hipep_machines.pick(self.MACHINES, kw.get("only", ""))
            kept, note = hipep_machines.left_out_by_the_queue(
                chosen, kw.get("tier", "pr"), kw.get("changed", ""), set(kw.get("families", ())),
                list(kw.get("models", ())), CATALOG)
            return [m["id"] for m in kept], note
        # A model too large for the shared runners: the queue left the Halo out.
        ids, note = left(families=["gpt-oss"])
        self.assertEqual(ids, ["stx-halo"])
        self.assertIn("stx-halo only, which the merge queue leaves out (it chooses npu-runners)", note)
        self.assertEqual(left(models=["qwen3.5-oga-hipep:122b-a10b"])[0], ["stx-halo"])
        # Everything else the queue ran: nothing left.
        for kw in ({}, {"families": ["gemma3", "qwen3.5"]}, {"changed": "gemma3-oga-hipep:4b"},
                   {"tier": "full", "families": ["gpt-oss"]}, {"only": "stx-halo", "families": ["gpt-oss"]}):
            with self.subTest(**kw):
                ids, note = left(**kw)
                self.assertEqual(ids, [])
                self.assertIn("no kind", note)

    def test_it_runs_when_no_other_kind_does(self):
        self.assertEqual(self.ids(only="stx-halo"), ["stx-halo"])

    def test_reasons_by_kind(self):
        """reasons gets each standby kind's why_standby_runs answer, as the
        lines say it: hipep_cadence.py reads it, not their wording."""
        cases = (("", (), "", None),
                 ("gemma3-oga-hipep:4b", (), "", "it tests the change's models (gemma3-oga-hipep:4b)"),
                 ("", ("gpt-oss",), "", "gpt-oss-oga-hipep:120b (69 GB) is larger than the other kinds hold"),
                 ("", (), "stx-halo", hipep_machines.NO_OTHER_KIND))
        for changed, families, only, why in cases:
            with self.subTest(why=why):
                reasons: dict = {}
                chosen, _ = hipep_machines.pick(self.MACHINES, only)
                _, notes = hipep_machines.standby(chosen, "pr", changed, set(families), [], CATALOG, reasons=reasons)
                self.assertEqual(reasons, {"stx-halo": why})
                self.assertEqual(notes, [f"stx-halo (standby): runs, {why}" if why
                                         else "stx-halo (standby): not needed"])

    def test_an_unreadable_catalog_keeps_it(self):
        self.assertEqual(self.ids(catalog=None), ["stx-halo", "npu-runners"])

    def test_a_family_missing_from_pr_gpu_gets_its_smallest_model(self):
        cat = json.loads(CATALOG)
        cat["models"]["new-oga-hipep"] = {"200b": {"name": "n", "size": 200e9, "details": {"family": "newfam"}}}
        self.assertEqual(self.ids(catalog=json.dumps(cat)), ["stx-halo", "npu-runners"])

    def test_a_pr_gpu_model_gone_from_the_catalog_falls_back_to_the_smallest(self):
        cat = json.loads(CATALOG)
        del cat["models"]["qwen3.8-oga-hipep"]  # PR_GPU's qwen3.5 pick; the 122B is left
        self.assertEqual(self.ids(catalog=json.dumps(cat)), ["stx-halo", "npu-runners"])

    def test_the_repository_catalog_and_config(self):
        """With the committed files a plain pull request runs on the shared
        runners alone, and one touching gpt-oss on the STX Halo too."""
        machines = hipep_machines.load(
            (hipep_machines.REPO_ROOT / hipep_machines.CONFIG).read_text(encoding="utf-8"))
        text = (hipep_machines.REPO_ROOT / hipep_machines.MODEL_LIST).read_text(encoding="utf-8")
        chosen, _ = hipep_machines.pick(machines, "")

        def ids(**kw):
            kept, _ = hipep_machines.standby(chosen, kw.get("tier", "pr"), kw.get("changed", ""),
                                             set(kw.get("families", ())), [], text)
            return [m["id"] for m in kept]

        self.assertEqual(ids(), ["npu-runners"])
        self.assertEqual(ids(families=["qwen2", "gemma3", "gemma4-12b", "laguna", "nemotron-h"]),
                         ["npu-runners"])
        self.assertEqual(ids(families=["gpt-oss"]), ["stx-halo", "npu-runners"])
        self.assertEqual(ids(families=["step3.5"]), ["stx-halo", "npu-runners"])
        self.assertEqual(ids(tier="full"), ["stx-halo", "npu-runners"])


class Cadence(unittest.TestCase):
    """--cadence-due false, which the nightly passes when its HIPEP
    full-tier cadence step finds the full tier not due: the kinds with
    full-every-days sit the full tier out, unless no other kind would run."""
    MACHINES = hipep_machines.load(config(machine("stx-halo", "stx-halo", standby=True, **{"full-every-days": 7}),
                                          NPU_RUNNERS))

    def skip(self, tier="full", only="", note="last full run x; not due, next on 2027-01-03"):
        chosen, _ = hipep_machines.pick(self.MACHINES, only)
        kept, _ = hipep_machines.standby(chosen, tier, "", set(), [], CATALOG)
        kept, notes = hipep_machines.cadence_skip(kept, tier, note)
        return [m["id"] for m in kept], notes

    def test_the_nightly_leaves_the_kind_out(self):
        self.assertEqual(self.skip(), (["npu-runners"], [
            "stx-halo (full tier every 7 days): not tonight; last full run x; not due, next on 2027-01-03"]))
        # One line, whatever the note held.
        self.assertEqual(self.skip(note="a\nb")[1], ["stx-halo (full tier every 7 days): not tonight; a b"])

    def test_never_without_a_kind(self):
        # FLM_HIPEP_MACHINES naming the Halo alone (no shared oga-hipep runner up).
        ids, notes = self.skip(only="stx-halo")
        self.assertEqual(ids, ["stx-halo"])
        self.assertIn("runs tonight though not due", notes[0])
        machines = hipep_machines.load(config(machine("stx-halo", "stx-halo", **{"full-every-days": 7}),
                                              {**NPU_RUNNERS, "enabled": False}))
        kept, notes = hipep_machines.cadence_skip(hipep_machines.pick(machines, "")[0], "full")
        self.assertEqual([m["id"] for m in kept], ["stx-halo"])
        self.assertEqual(hipep_machines.cadence_skip([], "full"), ([], []))

    def test_only_on_the_full_tier(self):
        # Below it the standby rule alone decides (the Halo for gpt-oss).
        chosen, _ = hipep_machines.pick(self.MACHINES, "")
        kept, _ = hipep_machines.standby(chosen, "pr", "", {"gpt-oss"}, [], CATALOG)
        self.assertEqual(hipep_machines.cadence_skip(kept, "pr"), (kept, []))
        self.assertEqual([m["id"] for m in kept], ["stx-halo", "npu-runners"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.catalog = Path(tmp.name) / "model_list.json"
        self.catalog.write_text(CATALOG, encoding="utf-8")

    def run_cli(self, *args: str) -> tuple[list, str]:
        text = config(machine("stx-halo", "stx-halo", standby=True, **{"full-every-days": 7}), NPU_RUNNERS)
        code, out, lines = run_cli("--catalog", str(self.catalog), *args, text=text)
        self.assertEqual(code, 0, out)
        return [(m["id"], m["tier"]) for m in json.loads(lines[0].split("=", 1)[1])], out

    def test_cli(self):
        both = [("stx-halo", "full"), ("npu-runners", "pr")]
        rows, out = self.run_cli("--tier", "full", "--cadence-due", "false", "--cadence-note", "last full run x")
        self.assertEqual(rows, [("npu-runners", "pr")])
        self.assertIn("stx-halo (full tier every 7 days): not tonight; last full run x", out)
        # Due, or no answer (the step failed or was skipped): every kind, as a dispatch of the full tier gets.
        for flag in (("--cadence-due", "true"), ("--cadence-due", ""), ()):
            with self.subTest(flag=flag):
                self.assertEqual(self.run_cli("--tier", "full", *flag)[0], both)
        rows, out = self.run_cli("--tier", "full", "--only", "stx-halo", "--cadence-due", "false")
        self.assertEqual(rows, [("stx-halo", "full")])
        self.assertIn("runs tonight though not due", out)

    def test_no_effect_on_the_queue_queue_tested_pushes_or_the_pr_tier(self):
        for flag in ("--merge-queue", "--queue-tested"):
            with self.subTest(flag=flag):
                with_flag, _ = self.run_cli("--tier", "full", flag, "--cadence-due", "false", "--families", "gpt-oss")
                without, _ = self.run_cli("--tier", "full", flag, "--families", "gpt-oss")
                self.assertEqual(with_flag, without)
        rows, _ = self.run_cli("--tier", "pr", "--families", "gpt-oss", "--cadence-due", "false")
        self.assertEqual(rows, [("stx-halo", "pr"), ("npu-runners", "pr")])


class Minutes(unittest.TestCase):
    """A job's timeout: 600 with the change's models, 360 on the full tier, 120
    below it, two hours more when it tests a model with a long API run, and
    three more on the full tier, which benches its models after the suites."""
    MACHINES = hipep_machines.load(config(machine("stx-halo", "stx-halo"), NPU_RUNNERS))
    CATALOG = json.loads(CATALOG)
    CATALOG["models"]["step3.5-flash-oga-hipep"] = {
        "196b-a11b": {"name": "s35", "size": 64e9, "details": {"family": "step3.5"}}}
    SIZES = hipep_machines.gpu_sizes(json.dumps(CATALOG))
    STEP = "step3.5-flash-oga-hipep:196b-a11b"

    def minutes(self, tier="pr", changed="", families=(), models=(), sizes=SIZES):
        rows = json.loads(hipep_machines.matrix(self.MACHINES, tier, changed, sizes,
                                                frozenset(families), tuple(models)))
        return [(m["id"], m["minutes"]) for m in rows]

    def test_without_a_long_run(self):
        self.assertEqual(self.minutes(), [("stx-halo", 120), ("npu-runners", 120)])
        # 360, 120 for step3.5's API run and 180 for the bench; the shared
        # runners stay on the pr tier (max-tier), which benches nothing.
        self.assertEqual(self.minutes("full"), [("stx-halo", 660), ("npu-runners", 120)])
        self.assertEqual(self.minutes(changed="gemma3-oga-hipep:4b"), [("stx-halo", 600), ("npu-runners", 120)])
        self.assertEqual(self.minutes("full", changed="gemma3-oga-hipep:4b"),
                         [("stx-halo", 900), ("npu-runners", 120)])
        self.assertEqual(self.minutes(sizes=None), [("stx-halo", 120), ("npu-runners", 120)])

    def test_a_touched_family_with_a_long_run(self):
        # The shared runners skip the 64 GB model, so their job keeps its time.
        self.assertEqual(self.minutes(families=["step3.5"]), [("stx-halo", 240), ("npu-runners", 120)])
        self.assertEqual(self.minutes(families=["laguna"]), [("stx-halo", 120), ("npu-runners", 120)])

    def test_new_weights_with_a_long_run(self):
        self.assertEqual(self.minutes(changed=self.STEP), [("stx-halo", 720), ("npu-runners", 120)])

    def test_a_dispatch_naming_the_model(self):
        self.assertEqual(self.minutes(models=[self.STEP]), [("stx-halo", 240), ("npu-runners", 120)])
        self.assertEqual(self.minutes("full", models=["gemma3-oga-hipep:4b"]),
                         [("stx-halo", 540), ("npu-runners", 120)])

    def test_the_repository_catalog(self):
        text = (hipep_machines.REPO_ROOT / hipep_machines.MODEL_LIST).read_text(encoding="utf-8")
        sizes = hipep_machines.gpu_sizes(text)
        self.assertEqual(self.minutes(sizes=sizes), [("stx-halo", 120), ("npu-runners", 120)])
        self.assertEqual(self.minutes(families=["laguna", "nemotron-h", "step3.5"], sizes=sizes),
                         [("stx-halo", 240), ("npu-runners", 120)])
        self.assertEqual(self.minutes("full", sizes=sizes), [("stx-halo", 660), ("npu-runners", 120)])


def run_cli(*args: str, text: str) -> tuple[int, str, list[str]]:
    """The script on a config of text: its exit code, output and $GITHUB_OUTPUT lines."""
    with tempfile.TemporaryDirectory() as tmp:
        path, target = Path(tmp) / "machines.json", Path(tmp) / "out"
        path.write_text(text, encoding="utf-8")
        res = subprocess.run([sys.executable, str(SCRIPT), "--config", str(path), "--github-output", *args],
                             capture_output=True, text=True,
                             env={**os.environ, "GITHUB_OUTPUT": str(target)})
        lines = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
    return res.returncode, res.stdout, lines


class Cli(unittest.TestCase):
    def run_cli(self, *args: str, text: str) -> tuple[int, str, list[str]]:
        return run_cli(*args, text=text)

    def test_github_output(self):
        code, _, lines = self.run_cli("--tier", "full", "--only", "", "--changed-models", "gemma3-oga-hipep:4b",
                                      text=config(machine("stx-halo", "stx-halo"), NPU_RUNNERS))
        self.assertEqual(code, 0)
        self.assertEqual(len(lines), 1)
        key, value = lines[0].split("=", 1)
        self.assertEqual((key, [(m["id"], m["tier"], m["changed-models"]) for m in json.loads(value)]),
                         ("machines", [("stx-halo", "full", "gemma3-oga-hipep:4b"), ("npu-runners", "pr", "")]))

    def test_changed_models_without_a_taker_warn(self):
        code, out, lines = self.run_cli("--only", "npu-runners", "--changed-models", "gemma3-oga-hipep:4b",
                                        text=config(machine("stx-halo", "stx-halo"), NPU_RUNNERS))
        self.assertEqual(code, 0)
        self.assertEqual([m["changed-models"] for m in json.loads(lines[0].split("=", 1)[1])],
                         ["gemma3-oga-hipep:4b"])
        self.assertIn("::warning::", out)
        code, out, lines = self.run_cli("--only", "none", "--changed-models", "gemma3-oga-hipep:4b",
                                        text=config(machine("stx-halo", "stx-halo")))
        self.assertEqual((code, lines), (0, ["machines=[]"]))
        self.assertIn("::warning::", out)

    def test_standby_prints_why(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = Path(tmp) / "model_list.json"
            cat.write_text(CATALOG, encoding="utf-8")
            text = config(machine("stx-halo", "stx-halo", standby=True), NPU_RUNNERS)
            code, out, lines = self.run_cli("--catalog", str(cat), text=text)
            self.assertEqual([m["id"] for m in json.loads(lines[0].split("=", 1)[1])], ["npu-runners"])
            self.assertIn("stx-halo (standby): not needed", out)
            code, out, lines = self.run_cli("--catalog", str(cat), "--families", "gpt-oss", text=text)
            self.assertEqual([m["id"] for m in json.loads(lines[0].split("=", 1)[1])],
                             ["stx-halo", "npu-runners"])
            self.assertIn("gpt-oss-oga-hipep:120b (69 GB) is larger", out)

    def test_queue_tested(self):
        with tempfile.TemporaryDirectory() as tmp:
            cat = Path(tmp) / "model_list.json"
            cat.write_text(CATALOG, encoding="utf-8")
            text = config(machine("stx-halo", "stx-halo", standby=True), NPU_RUNNERS)
            code, out, lines = self.run_cli("--catalog", str(cat), "--families", "gpt-oss", "--queue-tested",
                                            text=text)
            self.assertEqual(code, 0)
            self.assertEqual([m["id"] for m in json.loads(lines[0].split("=", 1)[1])], ["stx-halo"])
            # New weights: the queue ran the Halo for them; the push runs nothing and warns of nothing.
            code, out, lines = self.run_cli("--catalog", str(cat), "--changed-models", "gemma3-oga-hipep:4b",
                                            "--queue-tested", text=text)
            self.assertEqual((code, lines), (0, ["machines=[]"]))
            self.assertNotIn("::warning::", out)
            self.assertIn("queue-tested push: no kind", out)
            code, out, _ = self.run_cli("--merge-queue", "--queue-tested", text=text)
            self.assertEqual(code, 2)

    def test_none_writes_an_empty_matrix(self):
        code, _, lines = self.run_cli("--only", "none", text=config(machine("stx-halo", "stx-halo")))
        self.assertEqual((code, lines), (0, ["machines=[]"]))

    def test_unknown_name_warns(self):
        code, out, lines = self.run_cli("--only", "strix", text=config(machine("stx-halo", "stx-halo")))
        self.assertEqual((code, lines), (0, ["machines=[]"]))
        self.assertIn("::warning::", out)

    def test_bad_config_fails(self):
        code, out, lines = self.run_cli(text=config(machine("stx", "stx", **{"max-tier": "nightly"})))
        self.assertEqual((code, lines), (2, []))
        self.assertIn("::error", out)


if __name__ == "__main__":
    unittest.main()
