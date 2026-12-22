# SPDX-License-Identifier: MIT
"""Prepare missing FLM assets and evaluate all local skills."""
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

from inspect_ai.hooks import Hooks, hooks
from inspect_ai.util import store
from skillgauge import agent, credentials
from skillgauge.cli import main
from skillgauge.engine import models, tools

ROOT = Path(__file__).resolve().parents[3]
SKILLS = sorted(p.parent for p in (ROOT / "skills").glob("*/SKILL.md"))
sys.path.insert(0, str(SKILLS[0] / "scripts"))
from flm import CATALOG, ensure_model, ensure_runtime, operation_lock, require_platform


@hooks(name="flm_windows_workspace", description="List Windows case files with PowerShell")
class WindowsWorkspace(Hooks):
    async def on_sample_scoring(self, data):
        if os.name != "nt" or mode != "behavioral":
            return
        # Select SkillGauge's native Windows shell before its Bash auto-detection.
        store().set(tools.SHELL_KEY, tools.WINDOWS_SHELL)
        cwd = await tools.run("(Get-Location).Path")
        paths = await tools.list_paths()
        print(f"[PowerShell] {data.sample_id} cwd={cwd.stdout.strip()!r} files={paths!r}", flush=True)
        if "result/meeting.json" in paths:
            metadata = await tools.run(
                "$m = Get-Content result/meeting.json -Raw -Encoding UTF8 | ConvertFrom-Json; "
                "$m.stages[0].reported_language; $m.language; $m.stages.model -join ', '"
            )
            print(f"Meeting (reported, selected, models): {metadata.stdout.splitlines()!r}", flush=True)


def gateway():
    key = os.environ.pop("ANTHROPIC_API_KEY", "").strip()
    url = os.environ.pop("ANTHROPIC_BASE_URL", "").strip().rstrip("/")
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    os.environ.pop("ANTHROPIC_CUSTOM_HEADERS", None)
    if not key or any(c.isspace() for c in key):
        sys.exit("Check SKILLGAUGE_ANTHROPIC_API_KEY.")
    base = urlsplit(url)
    if (base.scheme != "https" or not base.hostname or base.username is not None
            or base.query or base.fragment or base.path.endswith(("/v1", "/messages"))):
        sys.exit("Set SKILLGAUGE_ANTHROPIC_BASE_URL to the HTTPS gateway root without /v1/messages.")
    return credentials.resolve({
        "API_KEY": key, "API_BASE_URL": url,
        "API_CUSTOM_HEADERS": "Ocp-Apim-Subscription-Key: $API_KEY",
    })


def preflight(model, auth):
    os.environ.update(auth)
    try:
        for name, probe, target in (
            ("SkillGauge judge", models.check_reachable, models.resolve(model)),
            ("Claude Code", agent.check_api_reachable, model),
        ):
            ok, detail = probe(target)
            if not ok:
                status = re.search(r"\b[45]\d{2}\b", detail)
                reason = f" (HTTP {status[0]})" if status else ""
                sys.exit(f"{name} preflight failed{reason}. Check gateway access, credentials and model {model}.")
            print(f"{name} preflight passed.", flush=True)
    finally:
        # Keep gateway credentials out of FLM setup and server processes.
        for name in auth:
            os.environ.pop(name, None)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "behavioral"
    auth = gateway()
    model = os.environ.get("ANTHROPIC_DEFAULT_OPUS_MODEL", "").strip()
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model) or "opus" not in model.lower() or model.lower() == "opus":
        sys.exit("Set SKILLGAUGE_ANTHROPIC_MODEL to an explicit Opus deployment name.")
    if mode == "behavioral":
        preflight(model, auth)
        logs = ROOT / ".skillgauge/flm"
        logs.mkdir(parents=True, exist_ok=True)
        require_platform()
        with operation_lock():
            runtime = ensure_runtime()
            for tag in CATALOG:
                info = ensure_model(runtime["exe"], logs, tag)
                print(f"FLM {runtime['version']} on XDNA2, {tag} from {info['source']}", flush=True)
        options = ["--skip-preflight", "--timeout", "4800"]
    elif mode == "routing":
        options = ["--routing-room", "all", "--jobs", "2", "--timeout", "1800"]
    else:
        sys.exit("Choose behavioral or routing.")
    os.environ.update(auth)
    sys.exit(main([
        mode, "--skills-dir", "skills/*", "--min-positive", "3", "--min-negative", "2",
        "--harness", "claude-code", "--engine", "host", "--model", model,
        "--output", f"{mode}-report.json", *options,
    ]))
