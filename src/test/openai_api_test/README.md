# OpenAI API tests

Live tests for `/v1/chat/completions`: output parsing (reasoning, content, tool calls), streaming, and constrained decoding (`tool_choice`, `parallel_tool_calls`, `response_format`). They drive a FastFlowLM server that is already running and need only the Python 3 standard library.

User docs for what's tested here:

- `docs/docs/instructions/server/reasoning_and_tools.md`
- `docs/docs/instructions/server/structured_output.md`
- `docs/docs/instructions/server/chat_output_internals.md` (how it's built)

## Running

```bash
flm serve qwen3:4b                     # in another terminal
python3 run_all.py qwen3:4b            # everything
python3 test_tool_calls.py qwen3:4b    # one module
python3 sdk_responses_smoke.py qwen3:4b  # optional: openai-python, a tool-capable local model
python3 run_all.py qwen3:4b -k schema  # only cases whose name contains "schema"
```

| Option | Meaning |
|---|---|
| `--endpoint URL` | Server base URL, default `http://127.0.0.1:52625` |
| `--timeout T` | Per-request timeout in seconds, default 300 |
| `--always-thinks` | The model reasons even with `think: false` (`qwen3-tk`, `lfm2.5-tk`, `deepseek-r1`, `deepseek-r1-0528`, `nanbeige4.1`, `gpt-oss`, `step3.5`). Don't require reasoning to disappear, and give every answer room for the reasoning before it. |
| `--reasoning-budget N` | With `--always-thinks`, tokens added to each request that expects an answer (`max_tokens` ≥ 32), default 1024; npu_test passes 4096 for `step3.5` and 2048 for `muse-glimmer1.5` (`REASONING_BUDGETS` in `.github/script/npu_test/plan.py`) |
| `-k NAME` | Run only cases whose name contains `NAME`; repeat it to run those matching any of several |
| `--tier T[,T]` | Run only cases of these tiers (`core`, `variant`, `full`, `manual`; see [Adding a case](#adding-a-case)) |
| `--sensitive S[,S]` | Also run the cases sensitive to `os` or `runtime`, whatever their tier (but `manual`) |
| `--modules M[,M]` | `run_all.py` only: run only these modules |
| `--all-tiers M[,M]` | `run_all.py` only: in these modules, run every case but the `manual` ones, whatever `--tier` and `--sensitive` pick (CI passes the modules a pull request changes) |
| `--skip-once C[,C]` | Leave out these cases (`module.function`) if their scope is `once`, whatever else picks them (CI passes the ones that ran with another model of the job) |
| `--list` | Print the cases the other options pick, with their tags; run none |
| `-v` | Print tracebacks for failures |

Each case prints `PASS`, `FAIL` or `SKIP`. The exit code is non-zero if anything failed. A full run takes about a minute on `qwen3:0.6b`.

## What's covered

| Module | Checks |
|---|---|
| `test_response_shape.py` | Message and chunk shape, one delta kind per chunk, `finish_reason`, `usage` only with `stream_options.include_usage`, stream folds to the non-stream message; on an oga-hipep model whose family is listed for it, an exact retry reuses the whole prompt. `check_exact_retry_families.py` (no server) holds those family lists to the catalog |
| `test_reasoning.py` | `think: true` → `reasoning_content`, `think: false` / `reasoning_effort: "none"` → none, reasoning streamed before content, switch is per request; Qwen3.5 GPU uses supplied reasoning in the current tool loop only, and changing it prevents a full cache hit |
| `test_tool_calls.py` | `auto` / `required` / forced function / `none`, `parallel_tool_calls: false`, ids, arguments are JSON matching the tool schema (typed: integer, number, boolean, enum, arrays, an unanchored string `pattern`, a `\S` pattern with `maxLength`, short or long, nested), `strict: false`, streamed call deltas, a tool round trip, offered definitions reach the prompt (`prompt_tokens` grow with a description, not under `none`; a changed definition does not reuse the whole earlier prompt) |
| `test_response_format.py` | `json_object`, `json_schema` (flat, enum, Pydantic `$defs`/`$ref`, `const`/`anyOf`/bounds/`pattern`, unanchored `pattern`), streamed, with and without thinking, schema vs. `auto` tools, `text` |
| `test_logprobs.py` | `logprobs` / `top_logprobs` shape in both modes, greedy token heads its `top_logprobs`, entries spell the content and nothing else (no reasoning, no tool call markup), stream and non-stream report the same tokens, `max_tokens` N writes at most N tokens and `completion_tokens` counts each, malformed values get 400 |
| `test_sampling.py` | The same `seed` samples the same text (with an unseeded request in between, streamed or not), `repeat_last_n: 0` turns penalties off, `-1` covers the whole reply, malformed values get 400 |
| `test_continue_final_message.py` | `continue_final_message` continues a trailing assistant message instead of answering it: content is only the new text, whitespace as written (a model that reasons first may read the prefix as reasoning, and close it), `logprobs` cover exactly the continued tokens (the first entry scores the next token), stream matches non-stream, a cache-resumed continuation matches a cold one, a normal turn can follow, malformed combinations get 400 |
| `test_errors.py` | Every malformed `tool_choice` / `response_format` gets HTTP 400, and an unknown model HTTP 404 (chat and `/v1/completions`), with an OpenAI error body, streaming too, and the server keeps serving. A prompt longer than the context gets an error status that names the problem, and a failed prefill (injected, see below) HTTP 500 or, on a started stream, an error event and `[DONE]`, on both endpoints |
| `test_images.py` | User images (WebP data URLs, media types in any case, bare base64) and [tool-result images](#tool-result-images) reach supported models. Invalid images, unsupported roles and unmatched tool results get HTTP 400 before generation, identifying the offending field. |
| `test_connections.py` | Connections give their slot back however they end: clients hanging up mid-stream, before the first chunk or on a non-streaming request, finished requests, idle and malformed connections. Fully read replies reuse one connection up to `--max-requests-per-connection`; close requests, HTTP/1.0 and errors end it. Needs the default `--socket 10`; set `FLM_TEST_MAX_REQUESTS` (also read by `test_request_id.py`) when the cap is not 100 |
| `test_http_safety.py` | No model needed. `{}` or a missing/mistyped field on `/api/show`, `/api/generate`, `/api/chat`, `/api/embeddings`, `/v1/embeddings` gets HTTP 400 naming it (JSON or `text/plain` body) and the server keeps serving; non-string `request_id`s do not take I/O threads down; `/api/cancel` refuses a numeric `request_id` with 400; `?query` and a trailing `/` still route; a 404 is JSON. CORS follows the server's flags: `--cors 0` writes no `Access-Control-*` anywhere, the default echoes local origins and passes an SDK preflight, a foreign `Origin` (or, on a loopback bind, a foreign `Host`) gets 403, `--cors-origins "*"` serves every origin with `*`. The CORS cases skip outside the mode the server runs in: run the file once per mode to cover all three, with `FLM_TEST_CORS=off|local|any` (and `FLM_TEST_HOST_CHECK=1` for a loopback bind) naming the mode so a server in the wrong one fails instead of skipping |
| `test_log_privacy.py` | The server log carries no user text (chat messages and parts, system, `response_format`, `metadata`, the URL query, `/v1/completions` prompt, `/api/generate` prompt and system, embeddings input) and no `Model RAW Output:` dump by default, and both with `FLM_LOG_CONTENT=1`. Reads the server's log: set `FLM_TEST_SERVER_LOG=<file>` and `FLM_TEST_LOG_CONTENT=0\|1` (how the server was started); skips without them |
| `test_message_roles.py` | A `developer` instruction gives the same `prompt_tokens` as the same `system` instruction (alone, and `developer` + `system` as one message); a `system` or `developer` message after the first turn answers 200 and reaches the prompt, on templates that render it in place (Qwen3) and that reject it (Qwen3.5: sent as a `<system-reminder>` user turn); a conversation that adds one on a later turn reuses the whole earlier prompt (`cached_tokens`; skips on a model that reports none) |
| `test_messages.py` | Anthropic Messages, named field errors, preflight and unsupported budgets. To run the slow numeric-boundary comparison, serve `qwen3:4b` on the `flm` NPU backend, set `FLM_TEST_MESSAGES_BUDGET=1`, and run `python test_messages.py qwen3:4b -k manual_budget --timeout 600`. Set `FLM_TEST_MESSAGES_SERVER_LOG` to the serving process's log to assert its exact decoded token counts as well as the JSON/SSE and final-answer checks. |
| `test_rerank.py` | Not in `run_all.py`: run it against `flm serve qwen3-reranker:8b` (it skips on any model not listed with `rerank`). `POST /v1/rerank`: reply shape (`object`, `model`, `results` sorted by `relevance_score` with each `index` once, `usage`), `top_n`, `return_documents`, documents as `{"text": ...}`, the aliases `/rerank`, `/v1/reranking` and `/api/rerank`, a custom `instruction` reaching the prompt, the same score bit for bit whatever the other documents and their order, a relevant document above unrelated ones, HTTP 400 for malformed requests and non-reranking models, and HTTP 400 for chat and text completions on the reranking model |
| `test_models.py` | `GET /v1/models` says what each model can do: every entry keeps `id` / `object` / `created` / `owned_by` and adds `capabilities` (`completion` first, then `tools`, `vision`, `audio`, `thinking`, `embedding`; `rerank` alone for a reranking model), `context_length`, `architecture.input_modalities` / `output_modalities` and `supported_parameters`, with the right types and no disagreement between them; a vision model lists `image`, a text model does not; with `FLM_TEST_CTX_LEN=<n>` the context is the server's `--ctx-len`. The listing cases need no model. Two cases check the served model against its entry (a model listed with `tools` answers a forced tool call, and one listed without them either refuses it with 400 or the case skips, naming it; a model listed with `image` accepts an image) and need the engine: `FLM_TEST_NO_ENGINE=1` skips them on the HTTP harness |

Some cases skip by design:

- **Tool cases** skip on models whose chat format has no tool call syntax (the server answers `has no tool call syntax`), and on models that are not shown tools: too small, or a package whose catalog entry does not mark it (`does not support tool calling`).
- **`definitions_reach_the_prompt`** skips on a model whose prompt is the same with and without tools (the models that are not shown tools). On the packages listed in `SHOWN_DEFINITIONS` in `test_tool_calls.py`, which were checked to render them, that is a failure instead.
- **Thinking-on cases** skip on models that never reason.
- **Multi-turn cases** skip on single-turn (flash) models.
- **Image cases that need the model to see the image** skip on models that cannot say what colour a red PNG is (text models).
- **`continue_final_message` cases** skip on models that cannot continue a message (single-turn models, `gpt-oss`); the server answers `continue_final_message is not supported`.
- **Stream/non-stream parity** compares greedy outputs. Greedy decoding on the NPU isn't always bit-reproducible between identical requests (mostly over long outputs), so the check retries and only fails if the non-streaming output reproduced itself while the stream never matched it. Otherwise it skips.
- **`prefill_fault`** skips unless the server was started with `FLM_TEST_PREFILL_FAULT=throw` (or `false`). That test hook makes the prefill of any prompt containing the text `FLM_TEST_PREFILL_FAULT` throw (or be refused), as a failing engine would; other prompts are served normally, so the whole run can use that server. The NPU `api` suite starts its server that way. `test_connections.py`'s **`ollama_failures_end_the_connection`** uses the same hook and skips without it; only `false` reaches the Ollama replies that report a failure with HTTP 200.
- **Seed and penalty-window comparisons** in `test_sampling.py` retry the same way, and skip when two identical greedy requests report different logprobs, since then no output of the model's is repeatable.

## Notes

- Requests pin `think`, `top_k: 1`, `temperature: 0` and `repeat_last_n: 64` explicitly, so a case does not depend on the model's defaults.
- The tests check guarantees, not model quality. Under `auto` a model may or may not call a tool, and the tests only check that what it returns is well formed. Under `required`, a forced function, or `response_format`, the grammar makes the shape a guarantee, so any violation is a server bug.
- Shared helpers live in `flm_api.py`: the HTTP/SSE client, `fold_stream()` (merges tool call deltas by `index`, as clients should), the contract checks, and a small JSON Schema validator. Tools and schemas are in `fixtures.py`.

## Tool-result images

The regular PR API suite covers `gemma4-it:e2b` (text before images). Run `test_images.py`
manually on `qwen3vl-it:4b` as well: the default API matrix does not cover its ordered layout.
The Qwen OGA/HIP packages listed in the server API documentation also require manual model runs:
the regular PR matrix does not load their GPU weights. Run `test_images.py <tag> -k tool_image`
for each installed package, especially `tool_image_binding_and_replay` (same-name calls,
reversed arrivals, swapped pixels), plus the Responses and Anthropic image cases.
`tool_image_binding_and_replay` compares same-name calls with reversed arrivals and swapped pixels;
`tool_image_generated_call` replies to an ID actually generated by the model.

For routing checks, start `flm serve --auto-model --auto-models <allowlist>` with both packages installed.
Run `python3 test_auto_model.py auto -k tool_image_history_routing` with `FLM_TEST_TOOL_IMAGE_POOL=both`
for `qwen3vl-it:4b,gemma4-it:e2b`, then with `FLM_TEST_TOOL_IMAGE_POOL=e2b` for `gemma4-it:e2b` alone.
The CPU `chat_tools` suite can additionally compare generation and replay byte-for-byte with the
installed package: set `FLM_TEST_GEMMA4_E2B_TEMPLATE` to its `chat_template.jinja`.

## Adding a case

```python
@case(tier="full")
def my_case(api: Api) -> None:
    """One line saying what is guaranteed."""
    choice = api.ok(api.body(user("..."), tools=WEATHER_TOOLS, tool_choice="required"))
    flm_api.check_message_contract(choice)
    ...
```

Functions marked `@case` are collected in definition order. Raise `AssertionError` (or use `expect()`) to fail, and `Skip` when the case doesn't apply to the model.

Every case names the tier CI runs it on; the CI unit tests (`.github/script/ci/test_api_suite.py`) fail on a case without one:

| `tier` | Runs on |
|---|---|
| `core` | Every package a pull request tests. For cases that guard a past regression. |
| `variant` | One package per pull request and merge queue entry once the merge queue is live, the nightly testing the others; until then, every package. |
| `full` | The nightly only. Start a new case here unless it must run on pull requests; a case that guards a fix does (see below). The nightly runs the `variant` and `full` cases on every model in its Linux XRT job, and on `qwen3:0.6b` and `gpt-oss:20b` in its Windows XRT job (plus `gemma4-it:e2b`'s `test_images` and `test_models`); there the other models run their `core` cases and those sensitive to `os`. |
| `manual` | No CI job. For a case that needs what no CI job provides (a server flag, an environment variable describing the server); its docstring has a line `Manual: needs ...` saying what. CI reports these cases as left out rather than running them to a skip. A case that needs only a particular model is not manual: it skips on the others, and runs on the pull request that adds that model, which runs every case. Such a case, for example `invalid_template_kwargs_still_precede_media` on `qwen3.5:4b`, stays `full`, but it runs only when a job's plan includes that model (for example a pull request that adds or republishes it), not on every nightly. A pull request's Test models line that lists that model after another of its family does not run such a case on it (a later model runs its `core` cases at most), unless the line marks it `(full api)` or the pull request adds the model or edits its catalog entry (the [NPU test README](../../../.github/script/npu_test/README.md), the Test models line). |

Other tags:

- `scope="once"` marks a case that does not depend on the model: a request the server refuses before any model sees it, a route, a header, the catalog listing, device telemetry. CI runs it with the first model of each job that runs it, and passes the job's later models `--skip-once` for it; a model the pull request adds runs it anyway, and so does every model in a module the pull request changes. A case that reaches the model's own code (its cancel checks, its continue path, the grammar its tokenizer compiles, its route's logging) keeps the default `scope="model"`, as every case of `test_connections.py` that sends a chat request does.
- `sensitive=("os",)` marks a case whose code differs between Windows and Linux (socket close and reset, files, encoding, process exit). A Windows XRT job runs these cases whatever their tier. `sensitive=("runtime",)` is the XRT vs HRX equivalent, run on Linux HRX.
- A case that uses sockets, `http.client`, files, processes, signals or non-ASCII text, directly or through a helper (one in its module, or one it imports from another `test_*.py` module, such as `test_http_safety.call`), must be `sensitive` or say why not in `os_reviewed="..."`. Every case in `test_connections.py` must too. `.github/script/ci/test_sensitive_tags.py` checks this, for these cases and the npu_test suites'.
- `guards="#123"` names the change or issue whose regression the case would catch.

A case that guards a fix, such as a fix's own regression test, starts at `core` (or `variant`) with `guards=`, so every later pull request runs it, not only the nightly. Whatever its tier, a new or changed case runs on the pull request that adds it: CI runs every case but the `manual` ones of each `test_*.py` module the pull request changes (`changes.py` `api_modules`, `run_all.py --all-tiers`), and of each module that imports a helper from one (`from test_x import f`), since its cases run that helper. A job reports the cases it leaves out, the `manual` ones included, in its summary and `results.json`.

To pick cases by tag, pass `--tier core,variant` (tiers), `--sensitive os` (added to the tiers; alone, only those cases), or, with `run_all.py`, `--modules test_errors,test_images`. `--list` prints the cases picked with their tags and runs nothing; it needs no model or server.
