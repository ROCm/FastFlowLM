# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for sign_files.py: python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import io
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sign_files as sf  # noqa: E402


def pe(signed: bool, pe32_plus: bool = True) -> bytes:
    """A minimal PE header whose certificate table is empty or not."""
    data = bytearray(1024)
    data[0:2] = b"MZ"
    data[0x3C:0x40] = (0x80).to_bytes(4, "little")
    data[0x80:0x84] = b"PE\0\0"
    optional = 0x80 + 24
    data[optional:optional + 2] = (0x20B if pe32_plus else 0x10B).to_bytes(2, "little")
    count_at, dirs_at = (optional + 108, optional + 112) if pe32_plus else (optional + 92, optional + 96)
    data[count_at:count_at + 4] = (16).to_bytes(4, "little")
    if signed:
        entry = dirs_at + 4 * 8
        data[entry:entry + 4] = (0x400).to_bytes(4, "little")
        data[entry + 4:entry + 8] = (0x1000).to_bytes(4, "little")
    return bytes(data)


def msi(signed: bool, pad: int = 64) -> bytes:
    body = b"\0" * pad + "SummaryInformation".encode("utf-16-le")
    if signed:
        body += sf.MSI_SIGNATURE_STREAM
    return sf.OLE_MAGIC + body


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def assertFails(self, fn, *args, contains: str):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            fn(*args)
        self.assertIn(contains, err.getvalue())


class SignatureCheckTest(Case):
    def test_pe(self):
        for plus in (True, False):
            with self.subTest(pe32_plus=plus):
                self.assertTrue(sf.pe_is_signed(self.write("s.dll", pe(True, plus))))
                self.assertFalse(sf.pe_is_signed(self.write("u.dll", pe(False, plus))))

    def test_not_a_pe(self):
        with self.assertRaises(ValueError):
            sf.pe_is_signed(self.write("x.dll", b"not a dll" * 10))

    def test_msi(self):
        self.assertTrue(sf.msi_is_signed(self.write("s.msi", msi(True))))
        self.assertFalse(sf.msi_is_signed(self.write("u.msi", msi(False))))
        with self.assertRaises(ValueError):
            sf.msi_is_signed(self.write("x.msi", b"PK\3\4"))

    def test_msi_stream_name_across_read_chunks(self):
        # Puts the stream name across the 1 MiB read boundary.
        path = self.write("s.msi", msi(True, pad=(1 << 20) - 8 - 36 - 10))
        self.assertTrue(sf.msi_is_signed(path))


class CollectTest(Case):
    def test_dlls_and_exes_in_subdirectories(self):
        self.write("dist/a.dll", b"")
        self.write("dist/sub/B.DLL", b"")
        self.write("dist/flm.exe", b"")
        self.write("dist/model_list.json", b"")
        found = sf.collect("dll", self.root / "dist")
        self.assertEqual(sorted(p.name for p in found), ["B.DLL", "a.dll", "flm.exe"])

    def test_same_name_twice_fails(self):
        self.write("dist/a.dll", b"")
        self.write("dist/sub/A.dll", b"")
        self.assertFails(sf.collect, "dll", self.root / "dist", contains="two files named")

    def test_nothing_to_sign_fails(self):
        self.write("dist/model_list.json", b"")
        self.assertFails(sf.collect, "dll", self.root / "dist", contains="no .dll or .exe files")

    def test_msi_must_be_an_msi_file(self):
        self.assertEqual(sf.collect("msi", self.write("flm-setup.msi", b"")), [self.root / "flm-setup.msi"])
        self.assertFails(sf.collect, "msi", self.write("flm.zip", b""), contains="not an .msi")


class TakeSignedTest(Case):
    def test_overwrites_only_when_all_are_signed(self):
        a = self.write("dist/a.dll", pe(False))
        b = self.write("dist/b.dll", pe(False))
        self.write("out/a.dll", pe(True))
        self.write("out/b.dll", pe(False) + b"changed")
        self.assertFails(sf.take_signed, [a, b], self.root / "out", "dll", contains="b.dll came back without")
        self.assertFalse(sf.pe_is_signed(a))

        self.write("out/b.dll", pe(True))
        sf.take_signed([a, b], self.root / "out", "dll")
        self.assertTrue(sf.pe_is_signed(a) and sf.pe_is_signed(b))

    def test_unchanged_unsigned_dll_is_skipped(self):
        ours = self.write("dist/ours.dll", pe(False))
        third = self.write("dist/zlib1.dll", pe(False))
        self.write("out/ours.dll", pe(True))
        self.write("out/zlib1.dll", pe(False))
        sf.take_signed([ours, third], self.root / "out", "dll")
        self.assertTrue(sf.pe_is_signed(ours))
        self.assertFalse(sf.pe_is_signed(third))

    def test_unchanged_unsigned_amd_dll_fails(self):
        # Only the listed third-party DLLs may be skipped: an AMD-built one the
        # service skipped must not ship unsigned with just a warning.
        ours = self.write("dist/ours.dll", pe(False))
        engine = self.write("dist/llama_npu.dll", pe(False))
        self.write("out/ours.dll", pe(True))
        self.write("out/llama_npu.dll", pe(False))
        self.assertFails(sf.take_signed, [ours, engine], self.root / "out", "dll",
                         contains="llama_npu.dll came back unsigned and unchanged")
        self.assertFalse(sf.pe_is_signed(ours))

    def test_third_party_name_is_case_insensitive(self):
        ours = self.write("dist/flm.exe", pe(False))
        third = self.write("dist/LibCurl.DLL", pe(False))
        self.write("out/flm.exe", pe(True))
        self.write("out/LibCurl.DLL", pe(False))
        sf.take_signed([ours, third], self.root / "out", "dll")
        self.assertTrue(sf.pe_is_signed(ours))

    def test_changed_unsigned_third_party_dll_fails(self):
        ours = self.write("dist/flm.exe", pe(False))
        third = self.write("dist/zlib1.dll", pe(False))
        self.write("out/flm.exe", pe(True))
        self.write("out/zlib1.dll", pe(False) + b"changed")
        self.assertFails(sf.take_signed, [ours, third], self.root / "out", "dll",
                         contains="zlib1.dll came back changed")

    def test_signed_third_party_dll_is_taken(self):
        third = self.write("dist/zlib1.dll", pe(False))
        self.write("out/zlib1.dll", pe(True))
        sf.take_signed([third], self.root / "out", "dll")
        self.assertTrue(sf.pe_is_signed(third))

    def test_nothing_signed_fails(self):
        a = self.write("dist/zlib1.dll", pe(False))
        self.write("out/zlib1.dll", pe(False))
        self.assertFails(sf.take_signed, [a], self.root / "out", "dll", contains="signed none")

    def test_unsigned_msi_fails_even_if_unchanged(self):
        m = self.write("dist/flm-setup.msi", msi(False))
        self.write("out/flm-setup.msi", msi(False))
        self.assertFails(sf.take_signed, [m], self.root / "out", "msi", contains="came back without")

    def test_missing_result_fails(self):
        a = self.write("dist/a.dll", pe(False))
        (self.root / "out").mkdir()
        self.assertFails(sf.take_signed, [a], self.root / "out", "dll", contains="did not return a.dll")


class MaskHostTest(unittest.TestCase):
    def masked(self, url: str, actions: str = "true") -> str:
        out = io.StringIO()
        with mock.patch.dict("os.environ", {"GITHUB_ACTIONS": actions}), redirect_stdout(out):
            sf.mask_host(url)
        return out.getvalue()

    def test_masks_host_and_port(self):
        lines = sorted(self.masked("https://sign.example.com:8443/api/v3").splitlines())
        self.assertEqual(lines, ["::add-mask::sign.example.com", "::add-mask::sign.example.com:8443"])

    def test_masks_host_once(self):
        self.assertEqual(self.masked("https://sign.example.com/api/v3"), "::add-mask::sign.example.com\n")

    def test_outside_actions_prints_nothing(self):
        self.assertEqual(self.masked("https://sign.example.com/api/v3", actions=""), "")


class MainTest(Case):
    """main() against a stand-in for the signing server that signs the staged folder."""

    def run_main(self, conclusion: str):
        dispatched = []

        def fake_call(api, method, path, body=None):
            if method == "POST":
                folder = Path(body["inputs"]["input_to_ci"])
                dispatched.append(folder)
                out = Path(f"{folder}-signed")
                out.mkdir()
                for f in folder.iterdir():
                    (out / f.name).write_bytes(pe(True))
                return {}
            folder = str(dispatched[-1])
            return {"workflow_runs": [
                {"id": 1, "display_title": "Signing /elsewhere", "status": "completed"},
                {"id": 2, "display_title": f"Signing {folder}", "status": "completed",
                 "conclusion": conclusion, "html_url": "https://h/o/r/actions/runs/2"},
            ]}

        self.write("dist/a.dll", pe(False))
        self.write("dist/flm.exe", pe(False))
        staging = self.root / "staging"
        argv = ["--kind", "dll", "--path", str(self.root / "dist"), "--api-url", "https://h/api/v3",
                "--repository", "o/r", "--workflow", "signing_ci.yml", "--ref", "main",
                "--staging-root", str(staging)]
        out = io.StringIO()
        with mock.patch.dict("os.environ", {"SIGNING_TOKEN": "t", "GITHUB_ACTIONS": "true"}), \
                mock.patch.object(sf.Api, "call", fake_call), \
                redirect_stderr(io.StringIO()), redirect_stdout(out):
            try:
                result = sf.main(argv)
            except SystemExit as e:
                result = e.code
        return result, staging, out.getvalue()

    def test_signs_in_place_and_cleans_up(self):
        result, staging, out = self.run_main("success")
        self.assertEqual(result, 0)
        # The host is masked first, and the run is named by number, not URL.
        self.assertTrue(out.startswith("::add-mask::h\n"), out)
        self.assertNotIn("https://", out)
        self.assertIn("signing run 2 succeeded", out)
        self.assertTrue(sf.pe_is_signed(self.root / "dist/a.dll"))
        self.assertTrue(sf.pe_is_signed(self.root / "dist/flm.exe"))
        self.assertEqual(list(staging.iterdir()), [])

    def test_failed_run_leaves_input_unsigned(self):
        result, staging, _ = self.run_main("failure")
        self.assertEqual(result, 1)
        self.assertFalse(sf.pe_is_signed(self.root / "dist/a.dll"))
        self.assertEqual(list(staging.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
