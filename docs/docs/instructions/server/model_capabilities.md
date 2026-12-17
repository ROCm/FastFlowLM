---
layout: docs
title: Model Capabilities & Bring-Your-Own-Key Clients
nav_order: 14
parent: Local Server (Server Mode)
---

# 🧩 Model Capabilities & Bring-Your-Own-Key Clients

A client that lets you add your own endpoint (VS Code's custom endpoint, the pi agent, Cline and others) asks, per model: does it call tools, does it take images, can it think, and how long is its context. `GET /v1/models` answers these for every model, so you can copy the values instead of guessing them.

> 📘 **Related pages:** [OpenAI API + Examples](https://fastflowlm.com/docs/instructions/server/openapi/) · [Tool Calling](https://fastflowlm.com/docs/instructions/server/tool_calling/) · [Reasoning, Tool Calls & Streaming](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/) · [Request Parameters & Long Prompts](https://fastflowlm.com/docs/instructions/server/request_parameters/)

---

## What the listing returns

```powershell
Invoke-RestMethod http://127.0.0.1:52625/v1/models | ConvertTo-Json -Depth 5
```

```bash
curl http://127.0.0.1:52625/v1/models
```

> In PowerShell, `curl` is an alias for `Invoke-WebRequest`; use `Invoke-RestMethod` as above, or `curl.exe`.

The default list includes catalog entries even if their weights are not installed.
Each entry's `installed` flag says whether the package is locally ready, not whether
it is loaded or will fit on a device. Use `GET /v1/models?installed=true` to filter
the list, or `GET /v1/models/{id}` for one catalog entry. Neither request loads a model.

Each entry keeps the OpenAI fields (`id`, `object`, `created`, `owned_by`) and the two fields that say where the model runs (`backend`, `device`), and adds:

```json
{
  "id": "qwen3.5:4b",
  "object": "model",
  "created": 1795270650,
  "owned_by": "FastFlowLM",
  "installed": true,
  "backend": "flm",
  "device": "npu",
  "capabilities": ["completion", "tools", "vision", "thinking"],
  "context_length": 32768,
  "architecture": {
    "input_modalities": ["text", "image"],
    "output_modalities": ["text"]
  },
  "supported_parameters": ["tools", "tool_choice", "reasoning"]
}
```

| Field | Meaning |
|---|---|
| `installed` | The package and any required base are present and compatible on this machine. This does not mean the model is in memory. |
| `capabilities` | What the model is for. `completion` comes first for every chat model. The other words: `tools` (the model is shown the tools a request offers), `vision` (takes images), `audio` (takes audio), `thinking` (can reason before it answers), `embedding`. |
| `context_length` | The context, in tokens, that the server asks for when it loads this model: the value of `--ctx-len` when the server was started with it, otherwise the model's default. A single-turn model (a dedicated translation model, for example) always keeps its own. Present for chat models. |
| `architecture.input_modalities` | `text`, plus `image` and `audio` when the model takes them. A transcription-only model lists `audio` alone and has no `completion`. |
| `architecture.output_modalities` | `text` for a chat model, `embeddings` for an embedding model. |
| `supported_parameters` | `tools` and `tool_choice` for models with `tools`; `reasoning` for models with `thinking`. Chat Completions accepts `reasoning.effort` and `reasoning.enabled` as well as the native `reasoning_effort` and `think` fields. Chat Completions accepts `reasoning.max_tokens` as an enable hint only. It does not enforce a reasoning-token budget or hide reasoning output. Some models cannot turn reasoning off. See [Reasoning, Tool Calls & Streaming](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/). |
| `flm_lora` | Present on LoRA-capable models (currently `gemma4-it:e4b` and `gemma4e-flash:e4b`). Reports `supported` and `resident_supported`, and when the model is loaded also includes `active_adapter`, `default_adapter`, and `resident_adapters` (`id`, `rank`, `alpha`, `use_rslora`, `components`, `device_mb`). |

The capability words are the ones Ollama uses; `context_length`, `architecture` and `supported_parameters` are the names OpenRouter uses for an OpenAI-style model list. All of them are read from one record per model, so they never disagree with each other.

FLM reports no output limit, because it enforces none. A request without `max_tokens` gets 4,096 tokens.

---

## Check readiness and inspect a prompt

`GET /health` returns `200` whenever the server is ready to accept requests, even while
it is generating: `{"status":"ok","model":"<tag>"}` when a chat model is loaded, or
`{"status":"ok","model":null}` when no chat model is loaded (for example, a plain
`flm serve` that loads on demand, or an embedding-only / ASR-only server). It returns
`503` while a model load is in progress.

On the built-in Qwen3 frontend (for example, `qwen3:4b`), send these POST requests to
the same server **without** a `/v1` prefix:

| Path | Example request | Response |
|---|---|---|
| `/apply-template` | `{"messages":[{"role":"user","content":"Hello"}],"think":false}` | `{"prompt":"..."}`: the text formatted for the model, before tokenization or any cache trimming. Accepts text messages, `tools`, `tool_choice`, `think`, `reasoning_effort`, and `continue_final_message`. |
| `/tokenize` | `{"content":"Hello","with_pieces":true}` | `{"tokens":[...]}`: IDs by default, or `{id,piece}` records. A piece split inside a UTF-8 character is a byte array. |
| `/detokenize` | `{"tokens":[9707]}` | `{"content":"..."}` decoded from the whole sequence. IDs depend on the tokenizer. |

Use the `prompt` string as `/tokenize`'s `content` to inspect the logical input IDs.
This is not a count of tokens the accelerator must recompute. All three routes can take
an explicit `model`. They inspect the resident model only: no resident chat model returns
503 (without `model`), an unknown ID returns 404, a known nonresident ID returns 409, and
a frontend without diagnostics returns 501. Media and unsupported template options return
400. The tokenizer uses `add_special=false` and `parse_special=true`; other settings are
rejected. Each encode or decode accepts at most 65,536 token IDs. These requests neither
generate a reply nor change conversation state.

---

## Copy the values into a client

| You need | Read it from |
|---|---|
| Does the model call tools? | `tools` is in `capabilities` |
| Does the model take images? | `image` is in `architecture.input_modalities` |
| Can the model think? | `thinking` is in `capabilities` |
| Context length | `context_length` |

### VS Code: custom OpenAI-compatible endpoint

| VS Code property | Value |
|---|---|
| `toolCalling` | `true` when `capabilities` has `tools` |
| `vision` | `true` when `input_modalities` has `image` |
| `thinking` | `true` when `capabilities` has `thinking` |
| `maxInputTokens` | `context_length` minus the room you leave for the answer |
| `maxOutputTokens` | The largest answer you want, for example `4096`. Keep `maxInputTokens` + `maxOutputTokens` at or below `context_length`. |

VS Code does not show a model in its model picker for agent use unless `toolCalling` is `true`, so pick a model that lists `tools`.

### pi: `models.json`

| pi property | Value |
|---|---|
| `input` | `["text", "image"]` when `input_modalities` has `image`, otherwise `["text"]` |
| `contextWindow` | `context_length` |
| `maxTokens` | The largest answer you want, for example `4096` |

---

## Notes

- Do not use a model that does not list `tools` for an agent: FLM lists `tools` only for models whose prompt shows them the tools a request offers.
- `context_length` changes with `--ctx-len`. If you restart the server with another value, read the listing again.
- A `--ctx-len` above what a model's engine can hold is not honored: the model is loaded with less, or is refused. Keep `--ctx-len` at or below the model's default unless you know the model takes more.
- `context_length` is the value the server asks for, not a measured limit. Some engines cap their context lower themselves (for example `qwen3.8-mtp` and the oga-hipep models), so for those the listing can report more than the model actually holds. For such a model, set `--ctx-len` to the model's own limit if you rely on the number.
- The listing describes the models this build and this machine can run. A model that needs a backend your build does not have is not listed.
- `thinking` says that the model reasons before it answers, not that you can switch the reasoning off. Some models always think (`deepseek-r1:8b`, for example) and ignore `think`.
- The built-in embedding model (`embed-gemma:300m`) and the Whisper models (`whisper-v3:turbo`, `whisper:medium`) are not in this listing; you call them through `/v1/embeddings` and `/v1/audio/transcriptions`. An embedding model that an extension adds is listed.
