# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Checks of .github/CODEOWNERS: every line names a path and its owners, and
.github/ (the CI) is covered."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import changes  # noqa: E402

CODEOWNERS = REPO / ".github/CODEOWNERS"
OWNER = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:/[\w.-]+)?$")


def rules() -> list[tuple[str, list[str]]]:
    out = []
    for line in CODEOWNERS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            pattern, *owners = line.split()
            out.append((pattern, owners))
    return out


class CodeOwners(unittest.TestCase):

    def test_lines(self):
        self.assertTrue(rules())
        for pattern, owners in rules():
            with self.subTest(pattern=pattern):
                self.assertTrue(pattern.startswith("/"), "anchor the path at the repository root")
                self.assertTrue(owners, "a line with no owner removes the owners of that path")
                for owner in owners:
                    self.assertRegex(owner, OWNER)

    def test_ci_is_covered(self):
        patterns = [p for p, _ in rules()]
        self.assertIn("/.github/", patterns)
        self.assertIn("/.github/ci/", patterns)
        # The last matching line wins, so a narrower line keeps every owner.
        owners = dict(rules())
        self.assertEqual(set(owners["/.github/ci/"]), set(owners["/.github/"]))

    def test_non_code(self):
        # A change to the owners alone builds and tests nothing.
        self.assertTrue(changes.is_non_code(".github/CODEOWNERS"))


if __name__ == "__main__":
    unittest.main()
