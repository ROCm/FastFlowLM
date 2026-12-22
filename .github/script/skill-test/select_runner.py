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


def select_pool():
    requested = os.environ.get("RUNNER_POOL") or "auto"
    if requested != "auto":
        return requested
    try:
        for run in pages("runs?status=in_progress", "workflow_runs"):
            if str(run["id"]) == os.environ["GITHUB_RUN_ID"]:
                continue
            for job in pages(f"runs/{run['id']}/jobs", "jobs"):
                if job["status"] == "in_progress" and job.get("runner_name") == HALO:
                    print(f"{HALO} is busy with job {job['id']}. Using the shared NPU pool.")
                    return "npu-sweep"
    except (OSError, ValueError, KeyError) as exc:
        print(f"::warning::Runner activity lookup failed ({type(exc).__name__}). Keeping {HALO} as preferred.")
    return "halo"


if __name__ == "__main__":
    pool = select_pool()
    labels = json.dumps(["self-hosted", "Windows", "X64", *POOLS[pool]])
    print(f"Selected {pool} using {labels}")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print(f"labels={labels}", file=output)
