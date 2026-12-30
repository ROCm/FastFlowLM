# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Check the embedded Qwen4 GPU kernels against their HIP sources without hipcc."""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[3] / "flm-dev-kit/FLM_DLL/detail/qwen4_moe_npu"


class CompiledKernelTest(unittest.TestCase):
    def test_attention_header_matches_source(self):
        self._assert_header_matches_source("qwen4_moe_gpu_attention", "gpu/build_kernel.py")

    def test_moe_header_matches_source(self):
        self._assert_header_matches_source("qwen4_moe_gpu_moe", "gpu/build_moe_kernel.py")

    def test_hybrid_integration_contracts(self):
        script = ENGINE.parents[1] / "tests/qwen4_moe_hybrid_integration.py"
        result = subprocess.run([sys.executable, "-B", str(script), "--self-test"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_tool_agent_contracts(self):
        script = ENGINE.parents[1] / "tests/qwen4_moe_tool_agent.py"
        result = subprocess.run([sys.executable, "-B", str(script), "--self-test"],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _assert_header_matches_source(self, name: str, generator: str):
        source = ENGINE / "gpu" / f"{name}.hip"
        header = ENGINE / f"{name}_code.hpp"
        recorded = re.search(r"^// Source SHA-256: ([0-9a-f]{64})$", header.read_text(encoding="utf-8"), re.MULTILINE)
        self.assertIsNotNone(recorded, f"{header.name} has no valid source SHA-256: run {generator}")
        # Match the generators even when Git checks out the source with CRLF.
        actual = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(recorded[1], actual,
                         f"{header.name} records a different SHA-256 for {source.name}: run {generator}")


if __name__ == "__main__":
    unittest.main()
