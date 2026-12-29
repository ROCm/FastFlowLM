# SPDX-License-Identifier: MIT
"""Prefer the dedicated Strix Halo unless a repository job is using it."""
import json
import os
from urllib.request import Request, urlopen

HALO = "xconucstrhalo86"
POOLS = {
    "halo": ["oga-hipep", "stx-halo"],
    "npu-sweep": ["npu", "sweep"],
    "oga-hipep": ["oga-hipep"],
}


def pages(path, key):
    base = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions"
    headers = {"Authorization": f"Bearer {os.environ['GH_TOKEN']}"}
    separator = "&" if "?" in path else "?"
    page = 1
    while True:
        request = Request(f"{base}/{path}{separator}per_page=100&page={page}", headers=headers)
        with urlopen(request, timeout=15) as response:
            yield from json.load(response)[key]
            if 'rel="next"' not in response.headers.get("Link", ""):
                break
        page += 1


def active_run_ids():
    # A queued matrix can already have jobs running on individual machines.
    seen = {os.environ["GITHUB_RUN_ID"]}
    for status in ("queued", "in_progress"):
        try:
            for run in pages(f"runs?status={status}", "workflow_runs"):
                run_id = str(run["id"])
                if run_id not in seen:
                    seen.add(run_id)
                    yield run_id
        except (OSError, ValueError, KeyError) as exc:
            print(f"::warning::Could not list {status} runs ({type(exc).__name__}).")


def select_pool():
    requested = os.environ.get("RUNNER_POOL") or "auto"
    if requested != "auto":
        return requested
    for run_id in active_run_ids():
        try:
            for job in pages(f"runs/{run_id}/jobs", "jobs"):
                if job["status"] == "in_progress" and job.get("runner_name") == HALO:
                    print(f"{HALO} is busy with job {job['id']}. Using the shared NPU pool.")
                    return "npu-sweep"
        except (OSError, ValueError, KeyError) as exc:
            print(f"::warning::Could not inspect run {run_id} ({type(exc).__name__}).")
    return "halo"


if __name__ == "__main__":
    pool = select_pool()
    labels = json.dumps(["self-hosted", "Windows", "X64", *POOLS[pool]])
    print(f"Selected {pool} using {labels}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"labels={labels}", file=output)
