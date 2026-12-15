#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
"""Decides which .debs a Build and Test run builds and whether it runs the
install tests.

    package_plan.py --event <github.event_name> [--schedule <github.event.schedule>]
                 [--release true] [--tier <inputs.tier>] [--deb-changed true]
                 [--install-tests-var <vars.FLM_INSTALL_TESTS>] [--github-output]

The installers ship to users but change rarely, so their full checks run
once a week and before a release, not on every pull request:

  weekly         true on the weekly run, the schedule entry whose cron is
                 WEEKLY_CRON (build-and-test.yml lists both crons; the other
                 is the nightly). It is a packaging run: it builds every
                 distribution's .debs and the MSI and runs the install
                 tests and the MSI smoke test, and no product suite, HIPEP
                 or dev-kit job (build-and-test.yml's changes job turns its
                 suites off)
  deb            the .debs lin-build.yml builds: "all" (every distribution
                 it ships for) on the weekly run, a release (release.yml
                 calls Build and Test with release: true and publishes every
                 distribution's) and a dispatch with tier install (the
                 weekly run by hand, on any branch); "first" (Ubuntu 24.04,
                 the one the NPU runners run) on pushes, the nightly and
                 other dispatches, whatever changed; on a pull request
                 and a merge queue entry (merge_group) "first" when a .deb
                 input changed (changes.py deb), else "none"
  install-tests  true when the install tests (install-lin-xrt-deb,
                 install-lin-hrx-deb, install-win-msi) run: on the runs that
                 build every .deb, when the repository variable
                 FLM_INSTALL_TESTS is "true"

Standard library only; its tests are test_package_plan.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

# The weekly run's cron in build-and-test.yml (on.schedule). GitHub reports
# the entry that started a scheduled run as github.event.schedule, written
# exactly as in the workflow; test_package_plan.py checks the two agree.
WEEKLY_CRON = "43 13 * * 0"


def decide(event: str, schedule: str = "", release: bool = False, tier: str = "",
           deb_changed: bool = True, install_tests_var: str = "") -> dict[str, str]:
    weekly = event == "schedule" and schedule == WEEKLY_CRON
    every = weekly or release or (event == "workflow_dispatch" and tier == "install")
    if every:
        deb = "all"
    elif event in ("pull_request", "merge_group"):
        deb = "first" if deb_changed else "none"
    else:
        deb = "first"
    install = every and install_tests_var == "true"
    return {"weekly": str(weekly).lower(), "deb": deb, "install-tests": str(install).lower()}


def flag(value: str) -> bool:
    return value.strip().lower() == "true"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--event", required=True, help="github.event_name")
    parser.add_argument("--schedule", default="", help="github.event.schedule (the cron of a scheduled run)")
    parser.add_argument("--release", default="", help='"true" when release.yml called the run')
    parser.add_argument("--tier", default="", help="The tier input of a dispatch or call")
    parser.add_argument("--deb-changed", default="true", help="changes.py deb (empty: true)")
    parser.add_argument("--install-tests-var", default="", help="vars.FLM_INSTALL_TESTS")
    parser.add_argument("--github-output", action="store_true",
                        help="Also append the outputs to $GITHUB_OUTPUT.")
    args = parser.parse_args(argv)

    # An empty deb-changed (no changes.py answer) builds the .deb, as
    # changes.py does when in doubt.
    out = decide(args.event, args.schedule, flag(args.release), args.tier,
                 args.deb_changed.strip().lower() != "false", args.install_tests_var.strip().lower())
    for key, value in out.items():
        print(f"{key}={value}")
    if args.github_output:
        target = os.environ.get("GITHUB_OUTPUT")
        if not target:
            print("--github-output given but $GITHUB_OUTPUT is not set", file=sys.stderr)
            return 2
        with open(target, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={v}\n" for k, v in out.items())
    return 0


if __name__ == "__main__":
    sys.exit(main())
