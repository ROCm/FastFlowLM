# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for devkit_xclbin_report.py: python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import devkit_xclbin_report as xr  # noqa: E402

STACK_LOG = """\
2026-12-18T22:46:30.1Z ../../mlir/dequant_mm.mlir:160:17: error: stack_size = 2048 is insufficient: this core needs 2240 bytes; increase stack_size to 2240
2026-12-18T22:46:30.2Z ../../mlir/dequant_mm.mlir:170:17: error: stack_size = 2048 is insufficient: this core needs 2304 bytes; increase stack_size to 2304
"""
IMPORT_LOG = """\
Traceback (most recent call last):
  File "/src/flm-dev-kit/FLM_Xclbin/Bonsai/decoding/iron/utils.py", line 15, in <module>
ModuleNotFoundError: No module named 'aie.helpers.dialects.ext'
make: *** [makefiles/bitstream.mk:27: build/BONSAI_8B/mlir/layer.mlir] Error 1
"""
ADF_LOG = """\
/opt/mlir-aie/include/aie_api/adf/stream.hpp:12:10: fatal error: 'adf.h' file not found
"""

# A stand-in for verify_rtp.py: prints what the real one prints for each outcome.
# With --mlir, the built file itself holds the mode, so each design can answer
# differently. Every call's arguments are logged for the tests to read back.
FAKE_VERIFY = '''import sys
with open(sys.argv[0] + ".calls", "a") as log:
    log.write(" ".join(sys.argv[1:]) + "\\n")
if "--mlir" in sys.argv:
    mode = open(sys.argv[sys.argv.index("--mlir") + 1]).read().strip()
else:
    mode = open(sys.argv[0] + ".mode").read().strip()
if mode == "missing":
    print("error: no input_with_addresses.mlir", file=sys.stderr); sys.exit(2)
if mode == "disagree":
    print("warning: engine_rtp_map.json is older than the engine source", file=sys.stderr)
    print("error: two built files under this directory disagree about buffer 'w_0'", file=sys.stderr)
    print("       Point --build-dir at one MODEL_TYPE subdirectory, or use --mlir.", file=sys.stderr)
    sys.exit(2)
if mode == "badmap":
    print("error: engine map engine_rtp_map.json is not valid JSON", file=sys.stderr); sys.exit(2)
if mode == "no-rtps-in-design":
    print("NO-RTPS-IN-DESIGN: U (xclbins-U): checked 0 RTP buffer(s) in 0 families, for 1 model(s): m."); sys.exit(0)
if mode == "verified":
    print("VERIFIED: U (xclbins-U): checked 3 RTP buffer(s) in 1 family, for 1 model(s): m."); sys.exit(0)
if mode == "mismatch":
    print("MISMATCH: U (xclbins-U): checked 3 RTP buffer(s) in 1 family, for 1 model(s): m. "
          "1 RTP(s) are at the wrong address or missing.", file=sys.stderr)
    print("    - rtp_act: engine writes 5440, built at 5504", file=sys.stderr)
    print("    The engine writes these addresses.", file=sys.stderr); sys.exit(1)
print("UNKNOWN: U (xclbins-U): checked 0 RTP buffer(s).", file=sys.stderr)
print("    - K_div_k: this artifact's map entry says nothing about it.", file=sys.stderr); sys.exit(3)
'''


def status(artifact, built=True, rtp="VERIFIED", stack=None, error=None, ported=True, model_type=None):
    return {"artifact": artifact, "unit": artifact.replace("xclbins-", ""), "model_type": model_type,
            "ported": ported, "built": built, "stack": stack, "error": error, "rtp": rtp,
            "rtp_problems": ["rtp_act: engine writes 5440, built at 5504"] if rtp == "MISMATCH" else []}


class Logs(unittest.TestCase):
    def test_stack_takes_the_largest_need(self):
        self.assertEqual(xr.read_stack(STACK_LOG), {"declared": 2048, "needed": 2304})
        self.assertIsNone(xr.read_stack(IMPORT_LOG))

    def test_first_error(self):
        self.assertEqual(xr.first_error(IMPORT_LOG),
                         "ModuleNotFoundError: No module named 'aie.helpers.dialects.ext'")
        self.assertEqual(xr.first_error(ADF_LOG), "fatal error: 'adf.h' file not found")
        # A stack line is the stack group's, not an "other" error.
        self.assertIsNone(xr.first_error(STACK_LOG))
        self.assertIsNone(xr.first_error("all good\nmake: Nothing to be done\n"))


class VerifyRtp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fake = Path(self.tmp.name) / "verify_rtp.py"
        self.fake.write_text(FAKE_VERIFY, encoding="utf-8")
        patcher = mock.patch.object(xr, "VERIFY_RTP", self.fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def verdict(self, mode):
        Path(str(self.fake) + ".mode").write_text(mode, encoding="utf-8")
        return xr.check_rtp("U", "", self.tmp.name)

    def test_outcomes(self):
        self.assertEqual(self.verdict("verified"), ("VERIFIED", []))
        self.assertEqual(self.verdict("mismatch"), ("MISMATCH", ["rtp_act: engine writes 5440, built at 5504"]))
        self.assertEqual(self.verdict("unknown"),
                         ("UNKNOWN", ["K_div_k: this artifact's map entry says nothing about it."]))
        self.assertEqual(self.verdict("missing"), ("NO-ADDRESSES", []))
        # Addresses exist but the tool cannot run: say why, never "no addresses".
        self.assertEqual(self.verdict("badmap"),
                         ("TOOL-ERROR", ["engine map engine_rtp_map.json is not valid JSON"]))

    def design(self, folder, mode):
        """One design's built file under the build dir, holding the fake's mode."""
        path = Path(self.tmp.name) / folder / "input_with_addresses.mlir"
        path.parent.mkdir(parents=True)
        path.write_text(mode, encoding="utf-8")

    def variants_passed(self):
        calls = Path(str(self.fake) + ".calls").read_text(encoding="utf-8").splitlines()
        return sorted(call.split("--variant ")[1].split()[0] for call in calls if "--variant" in call)

    def test_several_designs_are_checked_one_by_one(self):
        self.design("VISION_MM_A/bitstream/from_iron", "verified")
        self.design("VISION_MM_B/bitstream/from_iron", "verified")
        self.assertEqual(self.verdict("disagree"), ("VERIFIED", []))
        self.assertEqual(self.variants_passed(), ["VISION_MM_A", "VISION_MM_B"])

    def test_the_worst_design_decides(self):
        # The apps of a .switches file: one has no RTP, one moved, one is fine.
        self.design("work/mm", "verified")
        self.design("work/lm", "no-rtps-in-design")
        self.design("work/attn", "mismatch")
        self.assertEqual(self.verdict("disagree"),
                         ("MISMATCH", ["attn: rtp_act: engine writes 5440, built at 5504"]))
        self.assertEqual(self.variants_passed(), ["attn", "lm", "mm"])

    def test_an_unchecked_design_is_not_a_pass(self):
        self.design("work/mm", "verified")
        self.design("work/gdn", "unknown")
        self.assertEqual(self.verdict("disagree"),
                         ("UNKNOWN", ["gdn: K_div_k: this artifact's map entry says nothing about it."]))

    def test_designs_with_nothing_to_check_pass(self):
        self.design("work/lm", "no-rtps-in-design")
        self.design("work/mm", "verified")
        self.assertEqual(self.verdict("disagree"), ("VERIFIED", []))

    def test_status_command(self):
        Path(str(self.fake) + ".mode").write_text("missing", encoding="utf-8")
        log = Path(self.tmp.name) / "build.log"
        log.write_text(STACK_LOG, encoding="utf-8")
        out = Path(self.tmp.name) / "a" / "status.json"
        args = ["status", "--unit", "dq", "--model-type", "SHARE", "--artifact", "xclbins-dq_SHARE",
                "--ported", "0", "--rc", "2", "--log", str(log), "--build-dir", self.tmp.name, "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(xr.main(args), 0)
        written = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(written["stack"], {"declared": 2048, "needed": 2304})
        self.assertEqual((written["built"], written["ported"], written["rtp"]), (False, False, "NO-ADDRESSES"))
        self.assertEqual(xr.group_of(written), "stack")


class RealVerifyRtp(unittest.TestCase):
    """The real verify_rtp.py and map, on a hand-made .switches build of cohere_asr/encoder_switches.

    The lock file names that unit's RTPs per app ("dec.rtp"). Each app must be checked against its own
    rows only: the others are not "gone" from it, and its own still fail when they move.
    """

    def build(self, folder, dec_rtp_address):
        # w_0 sits at a different address in each app, which is what makes --build-dir give up.
        line = 'aie.buffer(%%tile_0_2) {address = %d : i32, sym_name = "%s"} : memref<4xi32>\n'
        apps = {"dec": [("rtp_2_0", dec_rtp_address), ("rtp_dec_rows_2_4", 21504), ("w_0", 0)],
                "align": [("w_0", 4096)]}
        for app, buffers in apps.items():
            path = Path(folder) / "work" / app / "input_with_addresses.mlir"
            path.parent.mkdir(parents=True)
            path.write_text("".join(line % (address, name) for name, address in buffers), encoding="utf-8")

    def test_each_app_against_its_own_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(folder, 64000)
            self.assertEqual(xr.check_rtp("cohere_asr/encoder_switches", "", folder), ("VERIFIED", []))

    def test_a_moved_rtp_in_its_own_app_still_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            self.build(folder, 63936)
            outcome, problems = xr.check_rtp("cohere_asr/encoder_switches", "", folder)
            self.assertEqual(outcome, "MISMATCH")
            self.assertTrue(problems and all(line.startswith("dec: rtp_2_0 is at 63936") for line in problems))


class DesignName(unittest.TestCase):
    def test_design_folders(self):
        build = Path("/b/build")
        for relative, design in (("VISION_MM_A/bitstream/from_iron", "VISION_MM_A"),
                                 ("work/mm", "mm"),
                                 ("g1/bitstream/from_iron/dec_loop", "dec_loop")):
            mlir = build / relative / "input_with_addresses.mlir"
            self.assertEqual(xr.design_name(mlir, build), design)


class Groups(unittest.TestCase):
    def test_group_of(self):
        self.assertEqual(xr.group_of(status("a")), "rtp_ok")
        self.assertEqual(xr.group_of(status("a", rtp="NO-ENGINE")), "rtp_ok")
        self.assertEqual(xr.group_of(status("a", rtp="NO-RTPS-EXPECTED")), "rtp_ok")
        self.assertEqual(xr.group_of(status("a", rtp="NO-RTPS-IN-DESIGN")), "rtp_ok")
        self.assertEqual(xr.group_of(status("a", rtp="MISMATCH")), "rtp_moved")
        self.assertEqual(xr.group_of(status("a", rtp="UNKNOWN")), "rtp_unknown")
        self.assertEqual(xr.group_of(status("a", rtp="NO-ADDRESSES")), "rtp_unknown")
        self.assertEqual(xr.group_of(status("a", built=False, stack={"declared": 1, "needed": 2})), "stack")
        self.assertEqual(xr.group_of(status("a", built=False, error="TypeError: x")), "other")

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [status("xclbins-ok"), status("xclbins-moved", rtp="MISMATCH"),
                    status("xclbins-big", built=False, ported=False, model_type="SHARE",
                           stack={"declared": 2048, "needed": 2304}),
                    status("xclbins-old", built=False, ported=False, error="TypeError: dma_start()")]
            for row in rows:
                path = root / "shard" / row["artifact"] / "status.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(row), encoding="utf-8")
            (root / "broken").mkdir()
            (root / "broken" / "status.json").write_text("{", encoding="utf-8")
            statuses = xr.load_statuses(root)
            self.assertEqual(len(statuses), 4)
            text = xr.summary_markdown(statuses)
            self.assertIn("(4 builds)", text)
            self.assertIn("| Fails: stack overflow, the kernel needs reworking | 1 | 1 |", text)
            self.assertIn("declares 2048 B, needs 2304 B", text)
            self.assertIn("rtp_act: engine writes 5440, built at 5504", text)
            self.assertIn("`TypeError: dma_start()`", text)
            report = xr.summary_json(statuses)
            self.assertEqual({k: len(v) for k, v in report.items()},
                             {"rtp_ok": 1, "rtp_moved": 1, "rtp_unknown": 0, "stack": 1,
                              "blocked": 0, "other": 1})


class BlockedGroup(unittest.TestCase):
    """A failed build upstream_blocked.json names is sorted apart from the rest."""
    BLOCKED = {"xclbins-Waiting": "check_engine: needs make engine and an NPU run"}

    def failed(self, artifact):
        return {"artifact": artifact, "unit": "U", "model_type": None, "ported": False,
                "built": False, "stack": None, "error": "error: cmp failed", "rtp": None,
                "rtp_problems": []}

    def test_a_blocked_failure_leaves_the_other_group(self):
        self.assertEqual(xr.group_of(self.failed("xclbins-Waiting"), self.BLOCKED), "blocked")
        self.assertEqual(xr.group_of(self.failed("xclbins-Other"), self.BLOCKED), "other")
        self.assertEqual(xr.group_of(self.failed("xclbins-Waiting"), {}), "other")

    def test_a_stack_overflow_still_wins(self):
        status = self.failed("xclbins-Waiting") | {"stack": {"declared": 2048, "needed": 2304}}
        self.assertEqual(xr.group_of(status, self.BLOCKED), "stack")

    def test_a_blocked_build_that_builds_is_reported_normally(self):
        status = self.failed("xclbins-Waiting") | {"built": True, "rtp": "VERIFIED"}
        self.assertEqual(xr.group_of(status, self.BLOCKED), "rtp_ok")

    def test_the_reason_is_the_detail_column(self):
        self.assertEqual(xr.detail("blocked", self.failed("xclbins-Waiting"), self.BLOCKED),
                         self.BLOCKED["xclbins-Waiting"])

    def test_the_repo_file_loads(self):
        self.assertIsInstance(xr.load_blocked(), dict)


if __name__ == "__main__":
    unittest.main()
