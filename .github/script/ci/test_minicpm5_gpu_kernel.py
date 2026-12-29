# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""The compiled GPU kernel of MiniCPM5 belongs to the .hip file beside it: python3 -m unittest discover -s ci -p 'test_*.py' -t ci

No CI machine has a hipcc, so the header that build_kernel.py writes records the hash of its source.
"""

from __future__ import annotations

import hashlib
import re
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[3] / "flm-dev-kit/FLM_DLL/detail/minicpm5_moe_npu"
SOURCE = ENGINE / "gpu/minicpm5_moe_gpu_attention.hip"
HEADER = ENGINE / "minicpm5_moe_gpu_attention_code.hpp"


class CompiledKernelTest(unittest.TestCase):
    def test_header_is_built_from_the_source(self):
        recorded = re.search(r"^// Source SHA-256: ([0-9a-f]{64})$", HEADER.read_text(encoding="utf-8"), re.MULTILINE)
        self.assertIsNotNone(recorded, f"{HEADER.name} records no source hash: run gpu/build_kernel.py")
        # as build_kernel.py hashes it: a checkout on Windows may have CRLF
        actual = hashlib.sha256(SOURCE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(recorded[1], actual,
                         f"{SOURCE.name} changed after {HEADER.name} was built: run gpu/build_kernel.py")


if __name__ == "__main__":
    unittest.main()
