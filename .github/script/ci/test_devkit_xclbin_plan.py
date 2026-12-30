# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for devkit_xclbin_plan.py: python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import changes  # noqa: E402
import devkit_xclbin_plan as xp  # noqa: E402

X = xp.XCLBIN
UNITS = {
    "Dequant": [],
    "MM/host": ["GENERIC", "VISION"],
    "Fam/decoding": ["A", "B", "C"],
    "Fam/prefill": [],
    "Other/deep/unit": [],
}
ASSIGNMENT = {
    "m:1b": {"folder": "M-1B", "kernels": {"dequant.xclbin": "xclbins-Dequant",
                                            "mm.xclbin": "xclbins-MM_host_GENERIC",
                                            "layer.xclbin": "xclbins-Fam_decoding_A"}},
    "m:3b": {"folder": "M-3B", "kernels": {"layer.xclbin": "xclbins-Fam_decoding_B",
                                            "attn.xclbin": "xclbins-Fam_prefill"}},
}
CANARY = [("Dequant", None), ("MM/host", "GENERIC")]


def plan(mode="changed", files=None, **kw):
    kw.setdefault("canary", CANARY)
    kw.setdefault("base_units", UNITS)
    kw.setdefault("base_assignment", ASSIGNMENT)
    return xp.make_plan(mode, UNITS, ASSIGNMENT, files=files, **kw)


def builds(result):
    return [(b["unit"], b["model_type"]) for b in result["units"]]


class Modes(unittest.TestCase):
    def test_all_builds_every_model_type(self):
        r = plan("all")
        self.assertEqual(len(r["units"]), 1 + 2 + 3 + 1 + 1)
        self.assertIn({"unit": "MM/host", "model_type": "VISION", "artifact_name": "xclbins-MM_host_VISION"},
                      r["units"])
        self.assertIn({"unit": "Dequant", "model_type": None, "artifact_name": "xclbins-Dequant"}, r["units"])
        self.assertEqual(r["touched_models"], ["m:1b", "m:3b"])

    def test_assigned_builds_only_assigned_artifacts(self):
        self.assertEqual(builds(plan("assigned")), [
            ("Dequant", None), ("Fam/decoding", "A"), ("Fam/decoding", "B"),
            ("Fam/prefill", None), ("MM/host", "GENERIC")])

    def test_unknown_files_plan_all(self):
        r = plan("changed", None)
        self.assertEqual(r["mode"], "all")
        self.assertEqual(len(r["units"]), 8)
        # Sharded as mode all, not packed into the changed mode's few shards.
        r = plan("changed", None, max_shards=2, target_seconds=300, fallback_shards=16)
        self.assertEqual(len(r["shards"]), 8)
        self.assertEqual(r["bench_models"], r["touched_models"])


class Changed(unittest.TestCase):
    def test_file_in_unit_builds_its_assigned_model_types(self):
        r = plan(files=[f"{X}/Fam/decoding/kernel/layer.cc"])
        self.assertEqual(builds(r), [("Fam/decoding", "A"), ("Fam/decoding", "B")])
        self.assertEqual(r["touched_models"], ["m:1b", "m:3b"])

    def test_unit_with_no_assigned_model_type_builds_all(self):
        r = plan(files=[f"{X}/Other/deep/unit/Makefile", f"{X}/Dequant/iron/x.py"])
        self.assertEqual(builds(r), [("Dequant", None), ("Other/deep/unit", None)])
        self.assertEqual(r["touched_models"], ["m:1b"])

    def test_shared_dir_selects_every_unit_below(self):
        # Fam/makefiles has no unit: everything under Fam/.
        r = plan(files=[f"{X}/Fam/makefiles/common.mk"])
        self.assertEqual(builds(r), [("Fam/decoding", "A"), ("Fam/decoding", "B"), ("Fam/prefill", None)])
        # Other/deep/common/: nothing below it or Other/deep but the unit.
        self.assertEqual(builds(plan(files=[f"{X}/Other/deep/common/h.hpp"])), [("Other/deep/unit", None)])
        # A shared file at the root: every unit (MM/host only for GENERIC,
        # the one MODEL_TYPE of it the assignment uses).
        self.assertEqual(len(plan(files=[f"{X}/some_shared.py"])["units"]), 6)

    def test_files_no_bitstream_reads_select_nothing(self):
        for path in (f"{X}/README.md", f"{X}/Fam/decoding/README.md", f"{X}/kernel_assignment.md",
                     f"{X}/.gitignore", f"{X}/Fam/decoding/.gitignore",
                     f"{X}/host_common/buffer.hpp", f"{X}/setup.sh", f"{X}/dimhelper.py",
                     "src/server/server.cpp", "flm-dev-kit/FLM_DLL/detail/q4nx/q4nx.cpp"):
            with self.subTest(path=path):
                self.assertEqual(plan(files=[path])["units"], [])

    def test_toolchain_and_ci_build_the_canary(self):
        for path in (f"{X}/toolchain.lock", f"{X}/toolchain.image", "docker/aie-build.Dockerfile",
                     ".github/workflows/devkit-xclbins.yml", ".github/actions/devkit-build-xclbins/action.yml",
                     ".github/script/ci/devkit_xclbin_plan.py", ".github/workflows/build-and-test.yml"):
            with self.subTest(path=path):
                r = plan(files=[path])
                self.assertEqual(builds(r), [("Dequant", None), ("MM/host", "GENERIC")])
                # The canary serves m:1b, but nothing of it changed.
                self.assertEqual((r["touched_models"], r["bench_models"]), (["m:1b"], []))

    def test_ci_no_build_uses_adds_no_canary(self):
        # changes.py OUTSIDE_BUILD_AND_TEST: no dev-kit area there, no canary here.
        for path in (".github/script/ci/merge_reports.py", ".github/script/ci/test_changes.py",
                     ".github/script/ci/check_internal_refs.py"):
            with self.subTest(path=path):
                self.assertEqual(builds(plan(files=[path])), [])
                self.assertEqual(builds(plan(files=[path, f"{X}/Fam/prefill/kernel/k.cc"])), [("Fam/prefill", None)])

    def test_assignment_change_builds_exactly_the_changed_models_artifacts(self):
        base = json.loads(json.dumps(ASSIGNMENT))
        base["m:3b"]["kernels"]["layer.xclbin"] = "xclbins-Fam_decoding_C"
        r = plan(files=[f"{X}/kernel_assignment.json"], base_assignment=base)
        self.assertEqual(builds(r), [("Fam/decoding", "B"), ("Fam/prefill", None)])
        self.assertEqual(r["touched_models"], ["m:3b"])
        self.assertEqual(r["bench_models"], ["m:3b"])
        # A model new at head (no file at the base: every model is new).
        r = plan(files=[f"{X}/kernel_assignment.json"], base_assignment={})
        self.assertEqual(len(r["units"]), 5)
        # A changed key order is no change.
        same = {m: dict(reversed(list(e.items()))) for m, e in ASSIGNMENT.items()}
        self.assertEqual(plan(files=[f"{X}/kernel_assignment.json"], base_assignment=same)["units"], [])

    def test_rtp_lock_change_builds_the_changed_stanzas_artifacts(self):
        lock = f"{X}/rtp_addresses.lock.txt"
        self.assertEqual(lock, xp.RTP_LOCK)
        base = "[xclbins-Fam_decoding_A/rtp_addresses.txt]\nR 1\n\n[xclbins-Fam_decoding_B/rtp_addresses.txt]\nR 2\n"
        head = base.replace("R 2", "R 3") + "\n[xclbins-Fam_prefill/rtp_addresses.txt]\nR 4\n"
        r = plan(files=[lock], base_lock=base, head_lock=head)
        # B changed, Fam/prefill added; A unchanged. Not a source change.
        self.assertEqual(builds(r), [("Fam/decoding", "B"), ("Fam/prefill", None)])
        self.assertEqual(r["bench_models"], [])
        # No lock at the base: every stanza; a removed stanza still rebuilds.
        self.assertEqual(len(plan(files=[lock], base_lock=None, head_lock=head)["units"]), 3)
        self.assertEqual(builds(plan(files=[lock], base_lock=base, head_lock=base.split("\n\n")[0])),
                         [("Fam/decoding", "B")])
        self.assertEqual(plan(files=[lock], base_lock=base, head_lock=base)["units"], [])

    def test_build_units_change_builds_changed_units(self):
        base = dict(UNITS, **{"Fam/decoding": ["A", "B"]})
        del base["Fam/prefill"]
        r = plan(files=[f"{X}/build_units.json"], base_units=base)
        # Fam/decoding: its new C; Fam/prefill: new, its one build.
        self.assertEqual(builds(r), [("Fam/decoding", "C"), ("Fam/prefill", None)])
        self.assertEqual(r["bench_models"], ["m:3b"])

    def test_build_units_new_model_type_is_built(self):
        # Fam/decoding gains C, which no model uses yet: C is the build the
        # change exists for, not the assigned A and B.
        base = dict(UNITS, **{"Fam/decoding": ["A", "B"]})
        r = plan(files=[f"{X}/build_units.json"], base_units=base)
        self.assertEqual(builds(r), [("Fam/decoding", "C")])
        # A removed MODEL_TYPE adds none: the unit's assigned ones.
        base = dict(UNITS, **{"Fam/decoding": ["A", "B", "C", "D"]})
        r = plan(files=[f"{X}/build_units.json"], base_units=base)
        self.assertEqual(builds(r), [("Fam/decoding", "A"), ("Fam/decoding", "B")])

    def test_removed_unit_selects_nothing(self):
        base = dict(UNITS, **{"Fam/gone": [], "conv1d": []})
        for path in (f"{X}/Fam/gone/Makefile", f"{X}/Fam/gone/kernel/x.cc", f"{X}/conv1d/Makefile"):
            with self.subTest(path=path):
                self.assertEqual(plan(files=[path], base_units=base)["units"], [])
        # Without the base, the old fallback: every unit under Fam/.
        self.assertEqual(len(plan(files=[f"{X}/Fam/gone/Makefile"], base_units={})["units"]), 3)
        self.assertEqual(xp.unit_for(f"{X}/Fam/gone/x/y.cc", UNITS, {"Fam/gone"}), [])

    def test_host_programs_and_viewers_build_nothing(self):
        # make bitstream reads neither (changes.xclbin_no_bitstream).
        for path in (f"{X}/Dequant/host/host.cpp", f"{X}/Dequant/host/sub/x.hpp", f"{X}/Fam/decoding/visualize.py"):
            with self.subTest(path=path):
                self.assertEqual(builds(plan(files=[path])), [])
        # A unit named host is no host program: its kernel source rebuilds it.
        self.assertEqual(builds(plan(files=[f"{X}/MM/host/kernel/mm.cc"])), [("MM/host", "GENERIC")])
        # Not a C/C++ source: host.mk -includes host/*.d.
        self.assertEqual(builds(plan(files=[f"{X}/Dequant/host/host.d"])), [("Dequant", None)])

    def test_bench_models_are_source_and_assignment_changes(self):
        # A source change: every user of the rebuilt build.
        r = plan(files=[f"{X}/MM/host/kernel/mm.cc"])
        self.assertEqual(r["bench_models"], ["m:1b"])
        # A new model reusing built kernels: only that model, though its
        # artifacts serve others too.
        head = dict(ASSIGNMENT, **{"m:new": {"folder": "NEW", "kernels": {"mm.xclbin": "xclbins-MM_host_GENERIC"}}})
        r = xp.make_plan("changed", UNITS, head, files=[f"{X}/kernel_assignment.json"],
                         base_units=UNITS, base_assignment=ASSIGNMENT, canary=CANARY)
        self.assertEqual(builds(r), [("MM/host", "GENERIC")])
        self.assertEqual((r["touched_models"], r["bench_models"]), (["m:1b", "m:new"], ["m:new"]))

    def test_shipped_kernel_builds_its_assigned_artifact(self):
        # Every model using the folder; models sharing it put the same
        # artifact in a shared slot (devkit_check enforces it).
        assignment = dict(ASSIGNMENT, **{"f:1b": {"folder": "M-1B", "kernels": {
            "layer.xclbin": "xclbins-Fam_decoding_A", "extra.xclbin": "xclbins-Fam_decoding_C"}}})
        r = xp.make_plan("changed", UNITS, assignment, files=["src/xclbins/M-1B/layer.xclbin"],
                         canary=CANARY, base_units=UNITS, base_assignment=assignment)
        self.assertEqual(builds(r), [("Fam/decoding", "A")])
        self.assertEqual(r["touched_models"], ["f:1b", "m:1b"])
        self.assertEqual(r["bench_models"], [])  # no source changed
        r = xp.make_plan("changed", UNITS, assignment, files=["src/xclbins/M-1B/extra.xclbin"],
                         canary=CANARY, base_units=UNITS, base_assignment=assignment)
        self.assertEqual(builds(r), [("Fam/decoding", "C")])
        # A slot or folder no model assigns, and files that are no kernel: nothing.
        for path in ("src/xclbins/M-1B/conv.xclbin", "src/xclbins/Nope/layer.xclbin",
                     "src/xclbins/M-1B/notes.txt", "src/xclbins/layer.xclbin"):
            with self.subTest(path=path):
                self.assertEqual(builds(plan(files=[path])), [])
        self.assertTrue(any("no " in x and "assigns: nothing to build" in x
                            for x in plan(files=["src/xclbins/M-1B/conv.xclbin"])["reasons"]))
        # Beside a source change: both, and only the source's users bench.
        r = plan(files=["src/xclbins/M-3B/attn.xclbin", f"{X}/Dequant/kernel/k.cc"])
        self.assertEqual(builds(r), [("Dequant", None), ("Fam/prefill", None)])
        self.assertEqual(r["bench_models"], ["m:1b"])

    def test_unit_for_walks_up_to_the_nearest_unit(self):
        self.assertEqual(xp.unit_for(f"{X}/MM/host/kernel/a/b.cc", UNITS), ["MM/host"])
        self.assertEqual(xp.unit_for(f"{X}/MM/host/Makefile", UNITS), ["MM/host"])
        self.assertEqual(xp.unit_for(f"{X}/MM/kernel/mm.cc", UNITS), ["MM/host"])


def build(unit, model_type=None):
    return {"unit": unit, "model_type": model_type, "artifact_name": xp.artifact_name(unit, model_type)}


def timings(default=10, shared=None, **seconds):
    """A devkit_xclbin_seconds.json: seconds by artifact name less its xclbins- prefix."""
    return {"default": default, "shared": shared or {}, "builds": {f"xclbins-{a}": s for a, s in seconds.items()}}


class Sharding(unittest.TestCase):
    def items(self, n):
        return [build(f"u{i:03}") for i in range(n)]

    def test_shard_count(self):
        def count(n, most, target=0, seconds=None):
            return len(xp.shard(self.items(n), most, seconds or timings(), target))
        # No target: as many shards as the most allowed, and as there are builds.
        self.assertEqual(count(0, 4), 0)
        self.assertEqual(count(1, 4), 1)
        self.assertEqual(count(3, 4), 3)
        self.assertEqual(count(10, 4), 4)
        self.assertEqual(count(329, 16), 16)
        # One per target seconds of estimate (10 s a build here), at most the most allowed.
        self.assertEqual(count(10, 16, 300), 1)
        self.assertEqual(count(31, 16, 300), 2)
        self.assertEqual(count(100, 16, 300), 4)
        self.assertEqual(count(1000, 16, 300), 16)
        # Never more shards than builds: one longer than the target is still one.
        self.assertEqual(count(1, 16, 300, timings(u000=3000)), 1)
        self.assertEqual(count(2, 16, 300, timings(u000=3000)), 2)

    def test_the_slow_builds_spread(self):
        # A unit's MODEL_TYPEs sit together in the plan's order: equal counts
        # put all three slow ones in one shard (480 s beside 60 s).
        builds = [build("MM/host", mt) for mt in "ABC"] + self.items(9)
        seconds = timings(MM_host_A=150, MM_host_B=150, MM_host_C=150)
        shards = xp.shard(builds, 2, seconds)
        self.assertEqual(xp.shard_seconds(shards, seconds), [300, 240])
        self.assertEqual([[b["artifact_name"] for b in s] for s in shards],
                         [["xclbins-MM_host_A", "xclbins-MM_host_C"],
                          ["xclbins-MM_host_B"] + [f"xclbins-u{i:03}" for i in range(9)]])

    def test_a_shared_compile_is_one_item(self):
        # The builds of a family listed under shared reuse the kernel objects
        # the first of them in a shard compiles: one item, weighing the
        # compile once and their own seconds (a build not listed, the default).
        family = [build("Fam/a", mt) for mt in ("X", "Y", "Z")] + [build("Fam/b")]
        seconds = timings(shared={"Fam": 100}, Fam_a_X=4, Fam_b=80)
        builds = family + self.items(4)
        self.assertIn((204.0, family), xp.shard_items(builds, seconds))
        shards = xp.shard(builds, 4, seconds)
        self.assertEqual(shards, [family, [builds[4], builds[7]], [builds[5]], [builds[6]]])
        self.assertEqual(xp.shard_seconds(shards, seconds), [204, 20, 10, 10])
        # Its builds alone in a shard of their own count the compile once too.
        self.assertEqual(xp.shard_seconds([family[1:3]], seconds), [120])
        # Another family, or a unit only named like it, is not in it.
        self.assertEqual(len(xp.shard_items([build("Famous/a"), build("Other/Fam")], seconds)), 2)

    def test_the_plan_is_the_same_every_time(self):
        # Equal estimates go by artifact name, onto the lowest shard number;
        # each shard keeps the order the builds came in.
        builds = self.items(7)
        shards = xp.shard(builds, 3, timings())
        self.assertEqual([[b["unit"] for b in s] for s in shards],
                         [["u000", "u003", "u006"], ["u001", "u004"], ["u002", "u005"]])
        self.assertEqual(xp.shard(builds[::-1], 3, timings()), [s[::-1] for s in shards])

    def test_shards_cover_every_build_once_in_order(self):
        builds = self.items(37)
        seconds = timings(**{f"u{i:03}": (i * 7) % 50 for i in range(37)})
        shards = xp.shard(builds, 5, seconds)
        self.assertEqual(len(shards), 5)
        self.assertEqual(sorted((b for s in shards for b in s), key=lambda b: b["unit"]), builds)
        for s in shards:
            self.assertEqual(s, sorted(s, key=lambda b: b["unit"]))
        # Builds of no seconds leave no shard empty: no job without builds.
        shards = xp.shard(builds, 5, timings(default=0))
        self.assertEqual(shards, [builds])

    def test_a_bad_table_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seconds.json"
            for text in ("{", "[]", '{"default": 25, "shared": {}}', '{"default": "25", "shared": {}, "builds": {}}',
                         '{"default": 25, "shared": {"Fam": -1}, "builds": {}}',
                         '{"default": 25, "shared": {}, "builds": {"xclbins-u": true}}',
                         '{"default": 25, "shared": [], "builds": {}}'):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "seconds.json"):
                        xp.load_seconds(path)
            path.write_text('{"_doc": "x", "default": 2.5, "shared": {}, "builds": {"xclbins-u": 0}}',
                            encoding="utf-8")
            self.assertEqual(xp.load_seconds(path)["default"], 2.5)


class RealSeconds(unittest.TestCase):
    """devkit_xclbin_seconds.json, as the plan reads it."""

    def test_the_table(self):
        seconds = xp.load_seconds()
        self.assertTrue(seconds["builds"])
        self.assertTrue(all(name.startswith("xclbins-") for name in seconds["builds"]), "keys are artifact names")
        units = xp.load_units(xp.read(xp.REPO_ROOT, xp.BUILD_UNITS))
        for family in seconds["shared"]:
            with self.subTest(family=family):
                self.assertTrue(any(u.split("/", 1)[0] == family for u in units),
                                f"no unit of build_units.json is under {family}/: fix the name, or drop it")

    def test_shared_lists_the_families_that_share_a_compile(self):
        # A unit whose Makefile sets HOME_DIR to its directory's parent and
        # puts KERNEL_O_DIR in ${HOME_DIR}/build/ (itself or in a makefile it
        # includes) compiles its kernel objects in its family's build/, which
        # devkit-build-xclbins' rm -rf build in the unit leaves, so the next
        # build of the family in the shard reuses them (VisionAttention's
        # units). Those families and no other are under shared: one listed
        # that shares no compile would only force its builds into one shard
        # (an edit of shared alone is timings to changes.timing_table_edit,
        # so no dev-kit job of its pull request would show it), and one left
        # out would pay its compile in every shard its builds land in, which
        # no estimate counts.
        root = xp.REPO_ROOT / xp.XCLBIN
        home = re.compile(r"^HOME_DIR\s*:?=.*\)/\.\.\s*$", re.M)
        objects = re.compile(r"^KERNEL_O_DIR\s*:?=\s*\$[{(]HOME_DIR[})]/build/", re.M)
        sharing = set()
        for unit in xp.load_units(xp.read(xp.REPO_ROOT, xp.BUILD_UNITS)):
            makefile = root / unit / "Makefile"
            text = makefile.read_text(encoding="utf-8") if makefile.is_file() else ""
            if not home.search(text):
                continue
            included = [root / unit / re.sub(r"\$[{(]HOME_DIR[})]", "..", name)
                        for line in re.findall(r"^-?include\s+(.+)$", text, re.M) for name in line.split()]
            texts = [text] + [p.read_text(encoding="utf-8") for p in included if p.is_file()]
            if any(objects.search(t) for t in texts):
                with self.subTest(unit=unit):
                    # shard_items makes one item of a unit's first directory.
                    self.assertEqual(unit.count("/"), 1, "it shares the compile of a directory below its family")
                sharing.add(unit.split("/", 1)[0])
        self.assertEqual(sorted(xp.load_seconds()["shared"]), sorted(sharing),
                         "devkit_xclbin_seconds.json's shared lists the families whose units compile their kernel "
                         "objects in the family's own build/, with the seconds of that compile")

    def test_every_build_packs_evenly(self):
        # The nightly's plan (mode all): 16 shards within a tenth of their
        # mean, unless one item alone is longer.
        units = xp.load_units(xp.read(xp.REPO_ROOT, xp.BUILD_UNITS))
        assignment = xp.load_assignment(xp.read(xp.REPO_ROOT, xp.ASSIGNMENT))
        r = xp.make_plan("all", units, assignment, max_shards=16)
        self.assertEqual(len(r["shards"]), 16)
        self.assertEqual(sum(len(s) for s in r["shards"]), len(r["units"]))
        longest_item = max(w for w, _ in xp.shard_items(r["units"], xp.load_seconds()))
        self.assertLessEqual(max(r["shard_seconds"]),
                             max(1.1 * sum(r["shard_seconds"]) / 16, round(longest_item)))


class Canary(unittest.TestCase):
    def test_canary_from_pins(self):
        pins = "# comment\nabc 1 Dequant - build/xclbins/dequant.xclbin\nabd 2 MM/host GENERIC build/x.xclbin\n" \
               "abe 3 Gone - build/x.xclbin\n"
        self.assertEqual(xp.load_canary(pins, UNITS), [("Dequant", None), ("MM/host", "GENERIC")])
        self.assertEqual(xp.load_canary("", {"Dequant": []}), [])

    def test_real_pins_name_real_builds(self):
        units = xp.load_units(xp.read(xp.REPO_ROOT, xp.BUILD_UNITS))
        canary = xp.load_canary(xp.read(xp.REPO_ROOT, xp.PINS), units)
        self.assertTrue(canary)
        for unit, mt in canary:
            self.assertIn(unit, units)
            self.assertTrue(mt is None or mt in units[unit])


class CheckoutRetry(unittest.TestCase):
    """The checkouts on the way to devkit-stage give up after 5 minutes, the
    git they started is stopped, and an identical step tries once more
    (devkit-xclbins.yml, Checkouts)."""

    JOBS = {".github/workflows/devkit-xclbins.yml": ("plan", "build", "assemble"),
            ".github/workflows/build-and-test.yml": ("devkit-stage",)}
    # Every git process: what a checkout cut off at its limit left running.
    STOP = ("      - name: Stop the first checkout's git\n"
            "        if: steps.checkout.outcome == 'failure'\n"
            "        run: pkill -KILL -x 'git|git-remote-http' || true\n")

    @staticmethod
    def steps(text: str, job: str) -> list[str]:
        """The job's steps, each its lines without comments or blank lines."""
        lines = [line for line, j in zip(text.splitlines(), changes.workflow_job_of_lines(text))
                 if j == job and line.strip() and not line.strip().startswith("#")]
        out: list[list[str]] = []
        for line in lines[next(i for i, line in enumerate(lines) if line == "    steps:") + 1:]:
            if line.startswith("      - "):
                out.append([])
            out[-1].append(line)
        return ["\n".join(step) + "\n" for step in out]

    def test_each_checkout_is_tried_twice(self):
        for workflow, jobs in self.JOBS.items():
            text = (xp.REPO_ROOT / workflow).read_text(encoding="utf-8")
            for job in jobs:
                with self.subTest(workflow=workflow, job=job):
                    steps = self.steps(text, job)
                    checkouts = [i for i, step in enumerate(steps) if "uses: actions/checkout@" in step]
                    self.assertEqual(len(checkouts), 2, steps)
                    first, retry = (steps[i] for i in checkouts)
                    # Between the two, the step that stops the first try's git.
                    self.assertEqual(checkouts[1], checkouts[0] + 2)
                    self.assertEqual(steps[checkouts[0] + 1], self.STOP)
                    self.assertTrue(first.startswith("      - name: Checkout code\n        id: checkout\n"
                                                     "        continue-on-error: true\n        timeout-minutes: 5\n"),
                                    first)
                    self.assertTrue(retry.startswith("      - name: Checkout code (retry)\n"
                                                     "        if: steps.checkout.outcome == 'failure'\n"
                                                     "        timeout-minutes: 15\n"), retry)
                    # The same action and the same with: options, persist-credentials: false among them.
                    self.assertEqual(first[first.index("        uses: "):], retry[retry.index("        uses: "):])
                    self.assertIn("          persist-credentials: false\n", first)
                    # The job's time limit allows for both tries.
                    job_lines = [line for line, j in zip(text.splitlines(), changes.workflow_job_of_lines(text))
                                 if j == job]
                    limit = next(line for line in job_lines if line.startswith("    timeout-minutes: "))
                    self.assertGreater(int(limit.split(":")[1]), 5 + 15)
                    # A hosted runner, which runs this job alone: every git
                    # process on it is the job's own.
                    self.assertIn("    runs-on: ubuntu-latest", job_lines,
                                  "the stop step kills every git process on the runner: hosted runners only")


class Cli(unittest.TestCase):
    """End to end in a scratch repository: base...head, GITHUB_OUTPUT."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "ci@example.com")
        self.git("config", "user.name", "ci")
        self.write(xp.BUILD_UNITS, json.dumps({"units": {u: {"model_types": m} for u, m in UNITS.items()}}))
        self.write(xp.ASSIGNMENT, json.dumps({"models": ASSIGNMENT}))
        for unit in UNITS:
            self.write(f"{X}/{unit}/Makefile", "bitstream:\n")
        self.commit("base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], check=True,
                              capture_output=True, text=True).stdout

    def write(self, path, text):
        p = self.repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)

    def run_cli(self, *args, env=None):
        res = subprocess.run([sys.executable, str(HERE / "devkit_xclbin_plan.py"), "--repo", str(self.repo), *args],
                             capture_output=True, text=True, env=env)
        self.assertEqual(res.returncode, 0, res.stderr)
        return json.loads(res.stdout)

    def test_diff_from_merge_base(self):
        self.git("checkout", "-q", "-b", "pr")
        self.write(f"{X}/Fam/prefill/kernel.cc", "x")
        changed = json.loads(json.dumps(ASSIGNMENT))
        changed["m:1b"]["kernels"]["mm.xclbin"] = "xclbins-MM_host_VISION"
        self.write(xp.ASSIGNMENT, json.dumps({"models": changed}))
        self.commit("pr")
        head = self.git("rev-parse", "HEAD").strip()
        # main moves on after the branch point: not the pull request's change.
        self.git("checkout", "-q", "main")
        self.write(f"{X}/Dequant/kernel.cc", "y")
        self.commit("main")
        main = self.git("rev-parse", "HEAD").strip()
        r = self.run_cli("--mode", "changed", "--base", main, "--head", head)
        self.assertEqual(r["mode"], "changed")
        self.assertEqual(builds(r), [("Dequant", None), ("Fam/decoding", "A"), ("Fam/prefill", None),
                                     ("MM/host", "VISION")])
        self.assertEqual(r["touched_models"], ["m:1b", "m:3b"])

    def test_target_seconds(self):
        # The scratch repository's builds are not in devkit_xclbin_seconds.json: the default each.
        default = xp.load_seconds()["default"]
        files = [f"{X}/Fam/decoding/kernel.cc", f"{X}/Dequant/kernel.cc"]
        for target, count in (("0", 3), ("1000000", 1)):
            with self.subTest(target=target):
                r = self.run_cli("--mode", "changed", "--files", *files, "--shards", "4", "--target-seconds", target)
                self.assertEqual(len(r["units"]), 3)
                self.assertEqual(len(r["shards"]), count)
                self.assertAlmostEqual(sum(r["shard_seconds"]), 3 * default, delta=count)

    def test_unknown_base_and_github_output(self):
        out = self.repo / "gh_output"
        env = dict(os.environ, GITHUB_OUTPUT=str(out))
        r = self.run_cli("--mode", "changed", "--base", "0" * 40, "--shards", "2", "--target-seconds", "1",
                         "--fallback-shards", "3", "--github-output", env=env)
        self.assertEqual((r["mode"], len(r["units"]), len(r["shards"])), ("all", 8, 3))
        lines = dict(l.split("=", 1) for l in out.read_text().splitlines())
        self.assertEqual(json.loads(lines["matrix"]), {"shard": [0, 1, 2]})
        self.assertEqual((lines["count"], lines["empty"], lines["mode"]), ("8", "false", "all"))
        self.assertEqual(json.loads(lines["plan"]), r)
        self.assertEqual(json.loads(lines["touched-models"]), ["m:1b", "m:3b"])
        self.assertEqual(json.loads(lines["bench-models"]), ["m:1b", "m:3b"])
        # Nothing to build: an empty matrix the caller skips.
        out.unlink()
        self.run_cli("--mode", "changed", "--files", "README.md", "--github-output", env=env)
        lines = dict(l.split("=", 1) for l in out.read_text().splitlines())
        self.assertEqual((lines["empty"], lines["matrix"]), ("true", '{"shard":[]}'))


if __name__ == "__main__":
    unittest.main()
