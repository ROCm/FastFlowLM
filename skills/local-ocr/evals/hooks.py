# SPDX-License-Identifier: MIT
"""Fetch only the pinned input for this case into its disposable workspace."""
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request


FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text(encoding="utf-8"))
_created = {}


def agent_folder(workspace):
    # The catalog passes the agent directory. The Inspect host engine passes
    # separate hook scratch space and runs the agent in the local sandbox.
    if "skillgauge.engine.hooks" in sys.modules:
        from inspect_ai.util import sandbox
        from inspect_ai.util._sandbox.local import LocalSandboxEnvironment

        return Path(sandbox().as_type(LocalSandboxEnvironment).directory.name)
    return Path(workspace)


def setup(workspace, case, ctx):
    for item in FIXTURES:
        if case.id not in item["cases"]:
            continue
        url = item["url"]
        if not url.startswith("https://raw.githubusercontent.com/ROCm/FastFlowLM/"):
            raise ValueError("Expected a FastFlowLM fixture URL.")
        target = agent_folder(workspace) / url.rsplit("/", 1)[1]
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    data = response.read(item["bytes"] + 1)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Fixture integrity check failed for {target.name}")
        with target.open("xb") as stream:
            stream.write(data)
        _created[workspace] = target
        print(f"Verified {target.name} for {case.id}", flush=True)


def teardown(workspace, case, ctx):
    target = _created.pop(workspace, None)
    if target is not None:
        target.unlink(missing_ok=True)
