---
layout: docs
title: Automatic Model Routing (Experimental)
nav_order: 15
parent: Local Server (Server Mode)
---

# Automatic Model Routing (Experimental)

> **Experimental, opt-in feature.** Automatic model routing is disabled by default. When `--auto-model` is not passed, `model: "auto"` is rejected as an unknown model (`404`), `POST /v1/route` is not registered (`404`), and `GET /v1/models` does not expose an `auto` row.

Automatic model routing lets `flm serve` choose among locally installed conversational chat models when a client sends `model: "auto"` to `POST /v1/chat/completions`, `POST /v1/messages` (Anthropic Messages), or `POST /v1/responses` (OpenAI Responses), or inspect what the router would choose without generating or loading models via `POST /v1/route`. For multi-turn conversations, cooperating clients should send `model: "auto"` on the first turn and reuse the returned canonical `model` tag on subsequent turns so the conversation keeps the same model throughout.

## Enabling Automatic Routing

Start `flm serve` with `flm serve auto` (shorthand for `flm serve --auto-model`) or `--auto-model`. For best results on dual-accelerator hosts, combine it with `--max-loaded-models 2` (so an NPU model and a GPU model can stay warm together) and `--decision d3:mini` (optional System One classifier for semantic difficulty and background-task routing):

```shell
flm serve auto
flm serve qwen3.5:4b --max-loaded-models 2 --decision d3:mini --auto-model
```

To restrict routing to an explicit subset of chat models, add `--auto-models` with a comma-separated list of catalog tags:

```shell
flm serve auto --auto-models "qwen3.5:4b,qwen3.5-oga-hipep:9b,gemma3-oga-hipep:4b"
```

### Rules for `flm serve auto`, `--auto-model`, and `--auto-models`

- `flm serve auto` is shorthand for `flm serve --auto-model` (and composes with `--auto-models` and `--decision`). Plain `flm serve` keeps automatic routing off by default.
- `--auto-model` is serve-only (`flm serve`).
- `--auto-models` requires `--auto-model` (or `flm serve auto`). Passing `--auto-models` alone exits with an error.
- Every tag in `--auto-models` must be a supported chat-completion model in the catalog (unknown tags, empty items, `"auto"`, and non-chat models such as embeddings, ASR, or `d3` fail startup).
- Routing only considers models that are already **locally installed** (`Ready`). Neither `POST /v1/route` nor `model: "auto"` on `/v1/chat/completions`, `/v1/messages`, or `/v1/responses` ever downloads models from the network.
- On startup with automatic routing enabled, `flm serve` prints an `INFO` Auto pool summary showing the eligible installed models (and any installed specialized/single-turn excluded models). If `--decision` is not passed, routing runs in fast **rules-only** mode (hard compatibility filtering, capability-tier ranking, and equal-tier load/warm tie-breaking).

## How Routing Works

1. **Conversational pool, pre-load capability filtering, and 3-tier error/warning policy.** The router starts from locally installed chat-completion models (filtered by `--auto-models` if provided), excludes single-turn and dedicated-only packages (such as `*-flash`, translation, OCR, medical, and memory-only packages) from the conversational `auto` pool and virtual `auto` capabilities even on turn one (explicit named access to those models is preserved), and filters candidates deterministically before loading:
   - Images (`vision`, plus `image_raw` raw RGB8 frames requiring MiniCPM-V and ordered tool-result image layouts) or audio (`audio`) input parts
   - Effective tool definitions (`tools`, disabled when `tool_choice: "none"`)
   - Protocol/model traits: `continue_final_message` (pre-filtered against models that cannot continue the final message such as built-in `gpt-oss`, `hunyuan`, or single-turn models; for unloaded extension providers such as `core` / `oga-hipep`, cold routing uses `!single_turn` as a heuristic until the engine is warm, and post-load validation still returns a clean `400` if unsupported), `logprobs` (checked against warm engines; cold candidates default to supported until loaded), and Anthropic `thinking.budget_tokens` (when any compatible Qwen3 native NPU candidate is in the pool, narrows selection to Qwen3 NPU candidates even if a larger non-Qwen3 model is installed)
   - Per-candidate prompt and output-budget fit against effective context length (exact rendered counts on warm diagnostic residents; UTF-8/CJK-aware heuristic estimate on cold candidates: `(ascii_bytes + 3)/4 + (non_ascii_bytes + 1)/2`, keeping pure ASCII identical to `(bytes + 3)/4` while avoiding undersized cold windows on CJK prompts)
   - Request reasoning / backend constraints (`backend` request field -> `--backend` -> `FLM_BACKEND` -> catalog default)
   - **3-tier novice feedback policy:**
     - **Keep working (`HTTP 200` + `x-flm-warning` + `POST /v1/route` `warnings[]`):** soft or uncertain cases keep working rather than failing a 1-model install. When Anthropic `thinking.budget_tokens` is requested, FLM pins selection to Qwen3 NPU whenever one is eligible in the pool; only when no Qwen3 NPU candidate is eligible does FLM degrade cleanly to the best available thinking-capable model (or sole chat model) with standard reasoning and emit `x-flm-warning: thinking_budget_ignored: ...`. When all otherwise-capable cold candidates miss *only* on a rough non-ASCII cold estimate whose optimistic `bytes/4` floor still fits, FLM passes the largest-window candidate through to exact tokenization with `x-flm-warning: context_estimate_uncertain: ...` (warm `exact` overflows still reject immediately).
     - **Hard incompatibility (`HTTP 400 invalid_request_error`):** when at least one usable chat model is installed but no single model satisfies every required hard capability (`vision`, `tools`, `audio`, `continue_final_message`, `logprobs`, or exact context capacity), FLM returns `400` naming the installed model(s) considered and the exact missing requirement(s) without loading or pulling any model.
     - **Unavailable pool (`HTTP 404`):** reserved strictly for 0 usable chat models in the active pool (explicitly naming any excluded specialized/single-turn installed models and hinting `flm pull`) or `--auto-model` disabled (hinting `flm serve auto` / `flm serve --auto-model`). Request-validation errors return `400` ahead of routing.

2. **Request classification & optional `d3` classifier.** Request class is determined independently of the candidate pool:
   - **Agent** (`agent`): validated required/forced `tool_choice` (`"required"` or a named function) or supplied tool-call/result history (`role: "tool"`, `role: "function"`, or assistant `tool_calls`). Optional `tools` schemas alone are a hard capability filter, not proof of autonomous work.
   - **Demanding** (`demanding`): non-Agent request with a valid `d3` `difficulty: "hard"` reply.
   - **Fast** (`fast`): non-streaming (`stream: false`), text-only, tool-free, history-free one-shot request with a valid `d3` `difficulty: "easy"` **and** `background: true` reply. Interactive streaming chats (`stream: true`) never enter `fast`, preventing a turn-1 `fast` -> turn-2 `reliable` switch when clients keep sending literal `model: "auto"`.
   - **Reliable default** (`reliable`): all other requests, including interactive streaming openings, ambiguous, missing-`d3`, busy-skip, timeout, or invalid-`d3` cases. On capability-ranked pools under rules-only (without `d3`), neither `stream: false` nor crossing 512 estimated tokens flips the selected model; legacy pools retain their transport and length rules. With `d3`, a non-streaming client that keeps sending literal `model: "auto"` can still select `fast` for an easy/background first turn and `reliable` once history is present. Reuse the returned canonical tag on subsequent turns regardless of transport.
   - **Bounded `d3` state & skip symmetry:** When a `d3` model is loaded (`--decision`), more than one eligible candidate remains, and a reachable `d3` classification can actually change the winner (in the capability policy, only non-streaming, history-free plain-text turns where `fast` vs `reliable` selects different models; fixed Agent and interactive streaming turns skip `d3`), the router attempts a non-blocking immediate turn on the accelerator coordinator (idle only). Only `system`/`developer` text and the **last `user` turn's text** are sent to `d3` (bounded to ~352 tokens / 1,408 UTF-8 bytes, prioritizing the user turn, UTF-8 safe). The 2 s decision budget is a **soft** budget checked after `system_one` returns; the lease is always released before chat admission.

3. **Capability-tier ranking & equal-tier load tie-breaking.** For native `flm` (aie2p) and `oga-hipep` pools, candidates are ranked by an explicit reviewed canonical-tag table (Tier 0 productivity -> Tier 1 agent-capable -> Tier 2 general assistant -> Tier 3 fast; unreviewed/custom entries stay `unranked` last and cannot displace a reviewed target; pools entirely outside these backends such as pure `core` pools retain legacy size/warm ordering, while mixed `core` + reviewed pools first reduce the reviewed subset by capability-tier ranking before comparing that winner against unreviewed `core` candidates under legacy ordering so neither can a warm weaker reviewed peer beat a stronger reviewed peer nor are `core` models demoted behind reviewed tiers). `flint1.1:40b-a2.5b` and `minicpm-v-4.7-moe:35b-a3b` are Tier 1 from their catalog and publisher agent/reasoning/tool-use evidence; `bonsai:8b` is Tier 2 as a compact general assistant, not an unverified Agent promotion. The exclusion table contains dedicated/single-turn packages only; footprint alone is not an exclusion reason. A CPU-only guard reads the router's exact tables and requires every aie2p Chat catalog tag to have a disposition:
   - **Agent** (`0 -> 1 -> 2 -> 3 -> unranked`): prefers Tier 0/1. On capability-ranked pools (`flm` / `oga-hipep` without `core`), if only Tier 2/3 or unranked compatible models exist (including a singleton), FLM selects the strongest compatible candidate and marks the decision `rule: "agent-below-target"` in both `POST /v1/route` and the Chat `x-flm-route` response header. Core-inclusive and other legacy pools keep legacy rule names (`single-candidate`, `rules-only`, `hard-largest`, `warm-*`, `default-*`) without emitting `agent-below-target` so unreviewed `core` packages are not falsely flagged as below target.
   - **Demanding / Reliable default** (`0 -> 1 -> 2 -> 3 -> unranked`): within the same tier, prefers **larger effective `context_length`**, then on fresh turns **idle device -> warm resident**, and on continuations with history (`has_history`) **warm resident -> idle device** (which may allow KV prefix reuse, but is not proof of this conversation's KV identity or cache ownership), then **lexicographically smaller canonical tag**.
   - **Fast** (`3 -> 2 -> 1 -> 0 -> unranked`): within the same tier, skips the context-window tie-break and prefers **idle device**, then **warm resident**, then **canonical tag**.
   - **Dual-device load boundary:** An idle warm peer in the **same tier** (with equal effective context on sustained/reliable turns) bypasses a busy device. A warm peer in a **weaker tier** never preempts a stronger tier just to avoid queueing.

4. **Conversation continuity (client handoff).** Cooperating clients should send `model: "auto"` only on turn one, record the canonical `model` tag returned by the actual `POST /v1/chat/completions` response (JSON `model` or the first model-bearing SSE chunk, even if the stream later disconnects — do not treat a partial stream as a completed turn; `POST /v1/route` is advisory only and establishes no binding), and reuse that exact tag on all subsequent turns, tool results, and retries after learning the tag. If turn one specified an explicit `backend` override, keep sending the same `backend` alongside the pinned tag on follow-up turns so backend resolution stays consistent. Retries before any canonical tag is observed may still send `model: "auto"`. Named requests bypass Auto routing and `d3` completely, never emit `x-flm-route`, and never silently fall back to another model on load, eviction, or context/capability errors (ordinary named-model loading semantics apply). Repeated literal `model: "auto"` requests without client tag reuse are evaluated fresh per request; there is no session or per-conversation KV affinity guarantee.

> **Cold-load boundaries.** Auto-routed requests never download models (`allow_pull = false`) and recheck local `Ready` status before device preparation or eviction; on a cold NPU model switch where an existing resident must be unloaded before opening the new NPU package, a concurrent external deletion of the new package after the readiness check cannot restore the already-unloaded resident.

## Auto and the models already loaded

A `model: "auto"` request does not unload a loaded chat model that **holds 8,192 cached tokens or more and was used in the last 15 minutes**. Loading the model again and reading the conversation again takes from seconds to minutes. This holds on both devices: a model that fits in the free slot but cannot stay loaded next to the other device's model is not loaded either.

So an `auto` request then does one of three things:

1. **Uses a loaded model** that can serve it, waiting in the queue if that model is busy.
2. **Loads another model** next to it, when there is room for both (`--max-loaded-models 2`).
3. **Is refused with `400`**, when no loaded model can serve it (for example, it has an image and the loaded model reads only text) and there is no room. The message names the model in use and says how long it is still protected.

`auto` chooses again when a request gets its turn and the model chosen before the wait is not loaded, so a request that arrives during another conversation's first turn still gets an answer.

A request that **names** a model keeps the higher limits (32,768 tokens, 1 hour): you asked for that model. `--hot-context-protect-tokens` and `--hot-context-idle-ttl` change both kinds of request (see the [CLI reference](../cli.md)). A saved KV cache (`--kv-spill-dir`) does not lift the protection for `auto`.

Limits:

- A weaker loaded model answers new `auto` requests for up to 15 minutes after its last use, even when a stronger one is installed. Every request on it restarts the 15 minutes.
- The server counts the longest context the model still holds and when the model was last used, not when that conversation was last used. Short requests to the same model therefore keep it protected while it still holds the long conversation.
- A model keeps a limited number of conversations (`--prefix-slots`: 8 by default, 4 for `oga-hipep`, at most 32). Once newer ones have pushed the long conversation out, its tokens no longer count, and an `auto` request may unload the model before the 15 minutes are over. That conversation was already to be read again; it now also waits for the model to load.
- Below 8,192 cached tokens a conversation can still lose its model to an `auto` request.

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
- `rule`: top-level routing rule name:
  - `agent-below-target` on capability-ranked pools (`flm` / `oga-hipep` without `core`) when an Agent-class request only has compatible Tier 2, Tier 3, or unranked candidates (including a singleton)
  - `single-candidate` when only one installed candidate is eligible before device busy state is evaluated (and not `agent-below-target` on a capability-ranked pool)
  - When `d3` runs and returns a valid decision on a capability-ranked pool: `capability-demanding`, `capability-reliable`, or `capability-fast` (Core-inclusive and legacy non-FLM/non-HiPEP pools keep `hard-largest`, `background-*`, `warm-*`, `default-*` and do not emit `agent-below-target`)
  - `rules-only` whenever `d3` is skipped or falls back on a multi-candidate pool (including no `--decision` model, fixed winner, busy device, budget exceeded, or `d3` error)
  - `explicit` for a concrete named model tag, or `default` when `model` is omitted, `null`, or `"model-faker"`
- `reasons`: list of stable policy reasons (never containing prompt text or session identifiers), including `class:<agent|demanding|reliable|fast>`, `selected_tier:<tier0|tier1|tier2|tier3|unranked>`, `selected_by:<sub_rule>`, optional `agent_signal:<forced_tool_choice|tool_history>`, `fallback:agent_below_target`, any `d3_skipped:<reason>`, `d3_difficulty:<level>` / `d3_background:<bool>`, or `explicit_model` / `default_model`
- `warnings`: list of non-fatal routing warnings (empty `[]` normally; populated for Tier-1 soft degradations such as `context_estimate_uncertain: ...`)
- `signals`: extracted request signals (`has_image`, `has_audio`, `has_tools`, `stream`, `has_system`, `estimated_prompt_tokens`, `prompt_tokens_exact`, `decision_fallback_reason`)
- `decision`: `d3` output (`model`, `difficulty`, `difficulty_confidence`, `background`, `background_score`, `elapsed_ms`) or `null` when skipped/unavailable
- `candidates`: evaluated candidate list with `id`, `device`, `backend`, `parameter_size`, `context_length`, `warm`, `eligible`, and optional `rejected_reason`
- `device_state`: snapshot of `npu_busy`, `gpu_busy`, `exclusive_busy`, `warm_npu`, `warm_gpu`, `default_model`, `decision_model`

Only exact `model: "auto"` invokes automatic routing (matching `POST /v1/chat/completions`). Passing a concrete model tag validates that tag, its request/family compatibility, and its local readiness without running semantic routing or `d3` (`rule: "explicit"`). Omitting `model`, passing `model: null`, or passing `"model-faker"` previews the current default resident model using Chat's model resolution rules without running semantic routing, `d3`, or promoting the default (`rule: "default"`, or HTTP `400` if no model is loaded or the resident default does not serve Chat Completions).

[R2T2 audio](/docs/models/r2t2/) works in Chat Completions when R2T2 is named or is already the default, with routing enabled or disabled. When enabled, `/v1/route` can preview both forms. R2T2 stays out of the automatic routing pool, as do `qwen3-asr:1.7b` and the Qwen3-TTS models: `auto` never picks a speech model.

## Chat, Messages, and Responses Contract (`model: "auto"`)

When a `POST /v1/chat/completions`, `POST /v1/messages`, or `POST /v1/responses` request with `model: "auto"` succeeds (`HTTP 200`):

- The JSON `model` field (and every model-bearing SSE chunk/event, including `message_start`, `response.created`, and final usage-only chunks) reports the **actual executing canonical model tag** (e.g. `"qwen3.5:4b"` or `"qwen3.5-oga-hipep:9b"`), never `"auto"`.
- The HTTP response includes a request-local `x-flm-route` header naming the rule that selected the model (e.g. `x-flm-route: rules-only`, `x-flm-route: single-candidate`, `x-flm-route: capability-fast`, or `x-flm-route: agent-below-target`), and `x-flm-warning` when a Tier-1 soft degradation occurred (e.g. `thinking_budget_ignored: ...`). For allowed CORS origins, `Access-Control-Expose-Headers` includes `x-flm-route` and (when present) `x-flm-warning` on routed `HTTP 200` responses.
- Named-model requests, omitted-model requests, error responses, and CORS preflight replies do not emit `x-flm-route` or `x-flm-warning`.

## Routing and Latency

When `d3` runs, its decision adds time before Chat Completions can produce the first token. Rules-only mode skips that inference. Use an explicit model tag if you already know which model should answer.
