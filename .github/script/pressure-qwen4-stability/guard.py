"""Runner guard: one pressure job per runner kind. Standard library only, Windows and Linux.

usage: guard.py --job-name NAME --prefix PREFIX --kinds kind=regex[,kind=regex...]
A job on a runner of no wanted kind holds 180 s (so the matrix spreads over the pool), then skips. A job on a wanted
kind waits 20 s, reads this run's jobs and runs only if it is the earliest-started job whose name starts with PREFIX
on a runner of that kind. Writes run=1 or run=0 to GITHUB_OUTPUT.
"""
import argparse, json, os, re, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--job-name", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--kinds", required=True)
args = ap.parse_args()
kinds = dict(k.split("=", 1) for k in args.kinds.split(","))
runner = os.environ["RUNNER_NAME"]


def kind_of(name):
    return next((k for k, rx in kinds.items() if re.match(rx, name or "")), None)


def out(run):
    print(f"{runner} ({kind_of(runner)}) {args.job_name}: run={run}", flush=True)
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"run={run}\n")


mine = kind_of(runner)
if mine is None:
    print(f"{runner} is no wanted kind: hold 180 s, then skip", flush=True)
    time.sleep(180)
    out(0)
    raise SystemExit(0)
time.sleep(20)
url = (f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
       f"/attempts/{os.environ['GITHUB_RUN_ATTEMPT']}/jobs?per_page=100")
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                                           "Accept": "application/vnd.github+json"})
jobs = json.load(urllib.request.urlopen(req, timeout=60))["jobs"]
same = sorted((j for j in jobs if j["name"].startswith(args.prefix) and j.get("started_at")
               and kind_of(j.get("runner_name")) == mine), key=lambda j: (j["started_at"], j["id"]))
out(1 if same and same[0]["name"] == args.job_name and same[0]["status"] == "in_progress" else 0)
