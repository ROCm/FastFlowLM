# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Tests for check_text_only.sh: python3 -m unittest discover -s ci -p 'test_*.py' -t ci"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_text_only.sh"
TOOLS = ("bash", "grep", "find", "nm", "readelf")


@unittest.skipUnless(all(shutil.which(tool) for tool in TOOLS), "needs bash and binutils")
class CheckTextOnlyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.prefix = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def put(self, relative: str, data: bytes = b"") -> Path:
        path = self.prefix / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(0o755)
        return path

    def run_check(self) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(SCRIPT), str(self.prefix)],
                              capture_output=True, text=True, check=False)

    def test_clean_tree_passes(self):
        self.put("bin/flm", b"\x00text and image chat\x00")
        self.put("share/flm/xclbins/Gemma3-4B-NPU2/attn.xclbin")
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK:", result.stdout)

    def test_codec_string_fails(self):
        self.put("bin/flm", b"\x00\x01Xiph.Org libVorbis I 20200704\x00")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("audio strings", result.stdout)
        self.assertIn("Xiph.Org libVorbis", result.stdout)

    def test_ffmpeg_loader_string_fails(self):
        self.put("flm-real", b"\x00FLM_FFMPEG_DIR\x00avformat_open_input\x00")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("FLM_FFMPEG_DIR", result.stdout)

    def test_speech_engine_library_fails(self):
        self.put("bin/flm")
        self.put("lib/libwhisper_npu.so")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("lib/libwhisper_npu.so", result.stdout)

    def test_speech_kernels_fail(self):
        self.put("bin/flm")
        self.put("share/flm/xclbins/Whisper-Medium-NPU2/encoder.xclbin")
        self.put("share/flm/xclbins/Confucius4-R2T2-NPU2/decoder.xclbin")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Whisper-Medium-NPU2", result.stdout)
        self.assertIn("Confucius4-R2T2-NPU2", result.stdout)

    def test_cohere_transcribe_parts_fail(self):
        self.put("bin/flm")
        self.put("lib/libcohere_asr_npu.so")
        self.put("share/flm/xclbins/Cohere-Transcribe-2.0-Nano-NPU2/cohere_enc.xclbin")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("lib/libcohere_asr_npu.so", result.stdout)
        self.assertIn("Cohere-Transcribe-2.0-Nano-NPU2", result.stdout)

    def test_cohere_windows_import_name_fails(self):
        self.put("bin/flm.exe", b"MZ\x00\x00cohere_asr_npu.dll\x00KERNEL32.dll\x00")
        self.put("bin/cohere_asr_npu.dll")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("audio strings", result.stdout)
        self.assertIn("bin/cohere_asr_npu.dll", result.stdout)

    def test_windows_import_name_fails(self):
        self.put("bin/flm.exe", b"MZ\x00\x00whisper_npu.dll\x00KERNEL32.dll\x00")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("symbols: not checked", result.stdout)
        self.assertIn("whisper_npu.dll", result.stdout)

    def test_clean_windows_binary_passes(self):
        self.put("bin/flm.exe", b"MZ\x00\x00KERNEL32.dll\x00xrt_coreutil.dll\x00")
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_no_binary_is_usage_error(self):
        self.put("lib/libgemma_npu.so")
        self.assertEqual(self.run_check().returncode, 2)

    def test_missing_prefix_is_usage_error(self):
        result = subprocess.run(["bash", str(SCRIPT), str(self.prefix / "missing")],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
