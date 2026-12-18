#!/usr/bin/env python3
"""Run every OpenAI API test module against one running server.

Usage::

    python3 run_all.py <model> [--always-thinks] [--endpoint URL] [--timeout T] [-k NAME] [-v]
                       [--tier core,variant] [--sensitive os] [--modules test_errors,...]
                       [--all-tiers test_errors,...] [--skip-once test_errors.unknown_model,...]
    python3 run_all.py --list [--tier ...] [--sensitive ...] [--modules ...] [--all-tiers ...]
                       [--skip-once ...]

Exits 0 when nothing failed (skips are fine), 1 otherwise.
"""

from __future__ import annotations

import sys

import flm_api
import test_connections
import test_continue_final_message
import test_device_load
import test_errors
import test_http_safety
import test_log_privacy
import test_images
import test_logprobs
import test_message_roles
import test_models
import test_auto_model
import test_aux_endpoints
import test_reasoning
import test_request_id
import test_response_format
import test_response_shape
import test_responses
import test_messages
import test_sampling
import test_tool_calls

MODULES = [test_response_shape, test_reasoning, test_tool_calls, test_response_format, test_logprobs, test_sampling,
           test_continue_final_message, test_errors, test_images, test_connections, test_http_safety,
           test_log_privacy, test_models, test_auto_model, test_aux_endpoints, test_message_roles, test_device_load, test_responses, test_request_id, test_messages]


def selection(module, args) -> dict:
    """What runs in module: --tier and --sensitive's picks, or every case of
    a CI tier in a module --all-tiers names, whatever they say; either way
    less the cases of scope once --skip-once names."""
    if module.__name__ in args.all_tiers:
        return dict(only=args.only, tiers=list(flm_api.CI_TIERS), sensitive=None, skip_once=args.skip_once)
    return dict(only=args.only, tiers=args.tiers, sensitive=args.sensitive, skip_once=args.skip_once)


def main() -> None:
    args = flm_api.parse_args(__doc__.splitlines()[0], modules=tuple(m.__name__ for m in MODULES))
    modules = [m for m in MODULES if not args.modules or m.__name__ in args.modules]
    if args.list:
        print(f"{sum(flm_api.list_cases(m.CASES, **selection(m, args)) for m in modules)} cases")
        sys.exit(0)
    if args.tiers is not None or args.sensitive is not None or args.modules or args.all_tiers or args.skip_once:
        # Before the first module line, where the npu_test api suite reads
        # nothing into a case.
        picked = 0
        for m in modules:
            select = selection(m, args)
            picked += sum(flm_api.selected(f, select["tiers"], select["sensitive"], select["skip_once"])
                          for f in m.CASES)
        print(f"Selected {picked} of {sum(len(m.CASES) for m in MODULES)} cases: "
              f"tiers {','.join(args.tiers or []) or '-'}, sensitive {','.join(args.sensitive or []) or '-'}, "
              f"every CI tier in {','.join(args.all_tiers) or '-'}, {len(modules)} of {len(MODULES)} modules"
              + (f", {len(args.skip_once)} of scope once ran with another model" if args.skip_once else ""))
    api = flm_api.make_api(args)
    total = flm_api.Tally()
    for module in modules:
        print(f"\n== {module.__name__}")
        total.add(flm_api.run_cases(module.CASES, api, verbose=args.verbose, **selection(module, args)))
    sys.exit(flm_api.summarize(total))


if __name__ == "__main__":
    main()
