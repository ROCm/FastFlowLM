#!/usr/bin/env python3
"""Run every OpenAI API test module against one running server.

Usage::

    python3 run_all.py <model> [--always-thinks] [--endpoint URL] [--timeout T] [-k NAME] [-v]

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


def main() -> None:
    args = flm_api.parse_args(__doc__.splitlines()[0])
    api = flm_api.make_api(args)
    total = flm_api.Tally()
    for module in MODULES:
        print(f"\n== {module.__name__}")
        total.add(flm_api.run_cases(module.CASES, api, only=args.only, verbose=args.verbose))
    sys.exit(flm_api.summarize(total))


if __name__ == "__main__":
    main()
