---
layout: docs
title: Automatic Model Routing (Experimental)
nav_order: 15
parent: Local Server (Server Mode)
---

# Automatic Model Routing (Experimental)

> **Experimental, opt-in feature.** Automatic model routing is disabled by default. When `--auto-model` is not passed, `model: "auto"` is rejected as an unknown model (`404`), `POST /v1/route` is not registered (`404`), and `GET /v1/models` does not expose an `auto` row.

Automatic model routing lets `flm serve` choose among locally installed chat models per request when a client sends `model: "auto"` to `POST /v1/chat/completions`, or inspect what the router would choose without generating or loading models via `POST /v1/route`.

## Enabling Automatic Routing

Start `flm serve` with `--auto-model`. For best results on dual-accelerator hosts, combine it with `--max-loaded-models 2` (so an NPU model and a GPU model can stay warm together) and `--decision d3:mini` (optional System One classifier for semantic difficulty and background-task routing):

```shell
flm serve qwen3.5:4b --max-loaded-models 2 --decision d3:mini --auto-model
```

To restrict routing to an explicit subset of chat models, add `--auto-models` with a comma-separated list of catalog tags:

```shell
flm serve qwen3.5:4b --max-loaded-models 2 --decision d3:mini \
  --auto-model --auto-models "qwen3.5:4b,qwen3.5-oga-hipep:9b,gemma3-oga-hipep:4b"
```

### Rules for `--auto-model` and `--auto-models`

- `--auto-model` is serve-only (`flm serve`).
- `--auto-models` requires `--auto-model`. Passing `--auto-models` alone exits with an error.
- Every tag in `--auto-models` must be a supported chat-completion model in the catalog (unknown tags, empty items, `"auto"`, and non-chat models such as embeddings, ASR, or `d3` fail startup).
- Routing only considers models that are already **locally installed** (`Ready`). Neither `POST /v1/route` nor `model: "auto"` on `/v1/chat/completions` ever downloads models from the network.
- If `--decision` is not passed, routing runs in **rules-only** mode (modality, tool support, context fit, busy-device bypass, and warm-model retention).

## How Routing Works

1. **Candidate pool & capability filtering.** The router starts from locally installed chat-completion models (filtered by `--auto-models` if provided) and rejects candidates that cannot satisfy the request's required features:
   - Images (`vision`) or audio (`audio`) input parts
   - Tool definitions (`tools`)
   - Prompt token count vs. effective context length (using the resident tokenizer when available, with a conservative heuristic fallback)
   - Request reasoning / backend constraints (`backend` request field -> `--backend` -> `FLM_BACKEND` -> catalog default)
   - A single eligible model must satisfy every required feature of the request. If none does, the server returns HTTP `404` without loading or pulling any model.

2. **Busy-device bypass (dual-device).** When `--max-loaded-models 2` is active and eligible models exist on both NPU and GPU, if one device is busy and the other is idle, the router routes immediately to the idle device's best eligible candidate without blocking on `d3` or waiting for the busy device.

- **Optional `d3` classification (when idle).** When a decision model is loaded (`--decision`), more than one eligible candidate remains, and `d3` can change the winner, the router attempts a non-blocking immediate turn on the accelerator coordinator (only when completely idle with no queued requests). If the accelerator is busy, the router skips `d3` and falls back to rules. When acquired, `d3` executes on the turn worker pool so general HTTP workers remain free for `/health` and `/api/cancel`. Because `d3` inference is synchronous and non-interruptible on the NPU, the 2 s decision budget is a **soft** budget checked after `system_one` returns: a late or unparseable reply is discarded in favor of rules-only routing rather than detaching or releasing the hardware lease early. The decision turn is always released before chat admission begins.

- **Prompt length & cold-load boundaries.** `signals.estimated_prompt_tokens` is always reported with `prompt_tokens_exact: false` because candidate chat templates are not rendered prior to model selection. Auto-routed requests never download models (`allow_pull = false`) and recheck local `Ready` status before device preparation or eviction; on a cold NPU model switch where an existing resident must be unloaded before opening the new NPU package, a concurrent external deletion of the new package after the readiness check cannot restore the already-unloaded resident.

4. **Deterministic tiering & tie-breaking.**
   - **Hard** tasks prefer the largest eligible model (preferring warm models on ties).
   - **Background** tasks (e.g., summarization, tagging, formatting) prefer a compact NPU model, or retain the sole warm eligible model if only one model is currently resident and the device is not busy.
   - **Easy / moderate** tasks and rules-only fallbacks prefer the smallest eligible warm model, preferring NPU over GPU when balanced.

## Discovery (`GET /v1/models`)

When `--auto-model` is enabled:

- `GET /v1/models` appends a virtual `"id": "auto"` entry at the end of `data` with `"installed": false`, no `backend` or `device` field, and aggregate capabilities computed from the current locally installed eligible pool:
  - `tools`, `vision`, `audio`: union across the pool (if any installed candidate supports it)
  - `thinking`: intersection across the pool (only true when every installed candidate supports thinking)
  - `context_length`: maximum effective context length across the pool (omitted when the pool is empty)
- `GET /v1/models/auto` returns the same virtual model object.
- `GET /v1/models?installed=true`, `GET /api/tags`, `GET /api/ps`, and `GET /v1/systemone/models` do **not** include `"auto"`.

## Preview Endpoint (`POST /v1/route`)

`POST /v1/route` accepts the same JSON body shape as `POST /v1/chat/completions` and returns the routing decision without generating tokens, mutating the prefix cache, loading/evicting chat models, or changing the default resident model.

```shell
curl.exe -s http://127.0.0.1:52625/v1/route \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Prove that there are infinitely many primes.\"}]}"
```

Example response fields:

- `model`: canonical tag of the selected model
- `rule`: routing rule name (`hard-largest`, `background-npu`, `background-gpu-busy-npu`, `background-smallest`, `busy-npu-gpu-bypass`, `busy-gpu-npu-bypass`, `warm-default`, `warm-resident`, `default-npu`, `default-smallest`, `single-candidate`, `rules-only`, or `explicit`)
- `reasons`: list of human-readable routing reasons (including `selected_by:<sub_rule>` and any `d3_skipped:<reason>`)
- `signals`: extracted request signals (`has_image`, `has_audio`, `has_tools`, `stream`, `has_system`, `estimated_prompt_tokens`, `prompt_tokens_exact`, `decision_fallback_reason`)
- `decision`: `d3` output (`model`, `difficulty`, `difficulty_confidence`, `background`, `background_score`, `elapsed_ms`) or `null` when skipped/unavailable
- `candidates`: evaluated candidate list with `id`, `device`, `backend`, `parameter_size`, `context_length`, `warm`, `eligible`, and optional `rejected_reason`
- `device_state`: snapshot of `npu_busy`, `gpu_busy`, `exclusive_busy`, `warm_npu`, `warm_gpu`, `default_model`, `decision_model`

Passing a concrete model tag (instead of `"auto"` or omitted `model`) validates that tag and its local readiness without running semantic routing or `d3` (`rule: "explicit"`).

## Chat Completions Response Contract (`model: "auto"`)

When a `POST /v1/chat/completions` request with `model: "auto"` succeeds (`HTTP 200`):

- The JSON `model` field (and every model-bearing SSE chunk, including a final usage-only chunk with `choices: []`) reports the **actual executing canonical model tag** (e.g. `"qwen3.5:4b"` or `"qwen3.5-oga-hipep:9b"`), never `"auto"`.
- The HTTP response includes a request-local `x-flm-route` header naming the rule that selected the model (e.g. `x-flm-route: hard-largest`, `x-flm-route: warm-default`, or `x-flm-route: rules-only`). For allowed CORS origins, `Access-Control-Expose-Headers` includes `x-flm-route` on routed `HTTP 200` responses.
- Named-model requests, omitted-model requests, error responses, and CORS preflight replies do not emit `x-flm-route`.

## Measured Routing Overhead

Measured on Windows (AMD Ryzen AI NPU + iGPU OGA HIP EP, `--max-loaded-models 2`, warm pair `qwen3.5:4b` on NPU and `qwen3.5-oga-hipep:9b` on GPU, `d3:mini` sidecar, 3 interleaved paired streaming repetitions with `max_tokens=16`, `temperature=0`, thinking disabled):

| Scenario | Explicit TTFT (median) | `model: "auto"` TTFT (median) | Added TTFT (median) | `POST /v1/route` wall time (median) |
|---|---|---|---|---|
| Easy prompt -> NPU (`qwen3.5:4b`, `warm-default`, `d3:mini`) | 578.2 ms | 1264.3 ms | +684.3 ms | 701.0 ms |
| Hard prompt -> GPU (`qwen3.5-oga-hipep:9b`, `hard-largest`, `d3:mini`) | 163.5 ms | 873.3 ms | +689.0 ms | 717.7 ms |
| Rules-only (no `--decision` sidecar, 5 reps) | — | — | — | 1.5 ms |

Across the 40-item dry-run benchmark (`score_routes.py`), `d3:mini`-assisted `POST /v1/route` wall time was 735 ms median (843 ms max, 38/40 exact matches, 40/40 `d3`-assisted). When the NPU or GPU is already busy, `d3` is skipped immediately and routing runs on the rules-only path (~1.5 ms).
