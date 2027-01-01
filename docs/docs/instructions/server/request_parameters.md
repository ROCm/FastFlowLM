---
layout: docs
title: Request Parameters & Long Prompts
nav_order: 13
parent: Local Server (Server Mode)
---

# 🎛️ Request Parameters & Long Prompts

This page says what FLM does with the fields of a `/v1/chat/completions` or `/v1/completions` request: which sampling fields it applies and how, what happens to `seed` and to fields it doesn't know, and how it reads a prompt that is longer than one prefill chunk.

> 📘 **Related pages:** [OpenAI API + Examples](https://fastflowlm.com/docs/instructions/server/openapi/) · [Reasoning, Tool Calls & Streaming](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/) (`reasoning_content`, `think`) · [Structured Output & tool_choice](https://fastflowlm.com/docs/instructions/server/structured_output/) · [Prefix Cache](https://fastflowlm.com/docs/instructions/server/prefix_cache/)

---

# 📑 Table of Contents

- [Sampling Fields](#️-sampling-fields)
- [Presence, Frequency and Repetition Penalties](#-presence-frequency-and-repetition-penalties)
- [The Penalty Window](#-the-penalty-window)
- [`seed` and Repeatable Output](#-seed-and-repeatable-output)
- [Reasoning in `reasoning_content`](#-reasoning-in-reasoning_content)
- [Pre-rendered text prompts](#pre-rendered-text-prompts)
- [Completion response shape](#completion-response-shape)
- [Continuing an Assistant Message (`continue_final_message`)](#-continuing-an-assistant-message-continue_final_message)
- [Batched Conversations (`batch_messages`)](#-batched-conversations-batch_messages)
- [Fields FLM Doesn't Know](#-fields-flm-doesnt-know)
- [Long Prompts: Prefill Chunking](#-long-prompts-prefill-chunking)

---

## 🎚️ Sampling Fields

| Field | Values FLM accepts | What it does |
|---|---|---|
| `temperature` | 0 – 2 | Sharpens (below 1) or flattens (above 1) the distribution. `0` always picks the most likely token. |
| `min_p` | 0 – 1 | FLM extension. Discards tokens below this fraction of the highest token probability. |
| `top_p` | 0 – 1 | At `0`, keeps only the most likely token. Otherwise keeps the smallest set of most likely tokens whose probabilities add up to `top_p`. |
| `top_k` | integer ≥ −1 (32-bit) | FLM extension. Samples among the `top_k` most likely tokens. `1` is greedy decoding. `0` or `-1` turns top-k off (every token stays a candidate), as in vLLM; a value above the vocabulary size means the same. |
| `presence_penalty` | −2 to 2 | See [Penalties](#-presence-frequency-and-repetition-penalties). |
| `frequency_penalty` | −2 to 2 | See [Penalties](#-presence-frequency-and-repetition-penalties). |
| `repetition_penalty` | > 0 | FLM extension. See [Penalties](#-presence-frequency-and-repetition-penalties). |
| `repeat_last_n` | integer ≥ −1 | FLM extension. How many generated tokens the penalties look at. See [The Penalty Window](#-the-penalty-window). |
| `seed` | any integer | Makes sampling repeatable. See [`seed`](#-seed-and-repeatable-output). |
| `min_tokens` | 32-bit integer ≥ 0 | vLLM-style extension. End-of-sequence tokens are not sampled until at least `min_tokens` tokens have been generated; the reply can run one or two tokens over (more with speculative decoding). `max_tokens` still ends the reply. |
| `ignore_eos` | `true` / `false` | vLLM-style extension. End-of-sequence tokens are never sampled, so the reply runs to `max_tokens` (or the context limit). Meant for fixed-length benchmarking. |

> `min_tokens` and `ignore_eos` mask the end-of-sequence ids before sampling, so they work on every sampling path. `qwen3.8-mtp`, `qwen3.8-dflash2`, `inkling-2-dflash2` and `qwen3.5-dflash2` keep speculating for a sampled request (on `inkling-2-dflash2` and `qwen3.5-dflash2` also for a greedy request with penalties, `tool_choice` or `response_format`), with the mask applied at every position. Any other greedy request (`temperature` 0 or `top_k` 1) on them decodes one token at a time while either is in force, because its drafts are checked against the model's top token inside the engine; expect a much lower speed there. With `ignore_eos`, `tool_choice` and `response_format` constrain the reply only until the grammar would end it; after that the rest of the reply is unconstrained, so tool calls and JSON output are not guaranteed to be valid.

Each token is chosen in this order: penalties → the `tool_choice` / `response_format` grammar, if any → `top_k` → `top_p` and the model's min-p cut-off → `temperature` → sample.

The OpenAI Python SDK sends `top_k`, `repetition_penalty` and `repeat_last_n` through `extra_body`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="flm")

response = client.chat.completions.create(
    model="qwen3.5:4b",
    messages=[{"role": "user", "content": "List ten animals, no repeats."}],
    temperature=0.7,
    top_p=0.8,
    presence_penalty=1.5,
    extra_body={"top_k": 20, "repetition_penalty": 1.0},
)
print(response.choices[0].message.content)
```

> ℹ️ **Every request starts from the model's defaults.** A sampling field applies only to the request that sends it. A request that leaves a field out gets the model's default, not what an earlier request set. `think`, `reasoning_effort` (GPT-OSS's, Hy-Memory's and Inkling-2's levels too), `conversational_mode` and `image-max-tokens` [work the same way](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/#-turning-thinking-on-and-off).

Both endpoints return one choice. Omit `n` or send the integer `1`; any other value gets HTTP 400. Use `max_tokens` or `max_completion_tokens` for the output budget. Send a positive 32-bit JSON integer (for example, `4`, not `4.0` or `"4"`) for either field. If both are set, `max_tokens` takes precedence. Omit both for no limit other than the context window. Zero does not mean unlimited generation or prefill without output.

An invalid sampling value gets HTTP 400 with a JSON error before generation starts, even with `stream: true`. For example, `{"top_p": 1.1}` sets `error.type` to `invalid_request_error` and `error.param` to `top_p`; the server does not silently fall back to a default. Optional fields sent as `null` count as omitted. Negative presence and frequency penalties encourage repetition.

### Model defaults

A request that sends no sampling fields uses the model's own defaults, which differ by model. The presence penalty is the one that surprises people most:

| Models | `presence_penalty` at load |
|---|---|
| `qwen3.5:*`, `qwen3.5-dflash2:*`, `qwen3.5-core:*`, `qwen3.5-oga-hipep:*`, `qwen3.6-oga-hipep:*`, `qwen3.6-moe:35b-a3b`, `qwen3.6-moe-core:35b-a3b`, `qwen3.8-mtp:27b`, `qwen3.8-core:27b`, `qwen3.8-dflash2:27b`, `qwen3.8-oga-hipep:27b`, `qwen3.8-flash-next-oga-hipep:125b-a6b`, `qwen4-oga-hipep:35b-a3b`, `ornith1.5:9b`, `ornith1.5-dflash:9b` | 1.5 |
| every other model | 0 |

Sending `presence_penalty=0` turns the default off for that request.

---

## 🔂 Presence, Frequency and Repetition Penalties

These penalties can discourage or encourage repetition. They change the logit of each token found in the [penalty window](#-the-penalty-window), where `count` is how many times that token appears in the window:

| Field | Change to the token's logit | Off when |
|---|---|---|
| `repetition_penalty` | divided by the penalty if the logit is positive, multiplied by it if negative | `1` |
| `frequency_penalty` | minus `frequency_penalty × count` | `0` |
| `presence_penalty` | minus `presence_penalty`, once, whatever the count | `0` |

`repetition_penalty` is applied first, then the other two are subtracted.

- **`presence_penalty`** steers the model toward tokens it hasn't used recently. Use it against a model that keeps coming back to the same words or ideas.
- **`frequency_penalty`** grows with each repeat, so it acts on loops: the same phrase over and over.
- **`repetition_penalty`** below 1 *rewards* repeats, and the server warns that it can make the model loop.

Penalties also act on reasoning tokens. They are paused inside a tool call and inside a `response_format` body, where the grammar dictates the text and repeated keys, indentation or names are expected. The paused tokens still enter the [penalty window](#-the-penalty-window), so text after a call is penalised as before. A call the model only quotes in its reasoning is penalised like the rest of the reasoning.

The [log probabilities](https://fastflowlm.com/docs/instructions/server/openapi/#-example-token-log-probabilities) a response reports are taken **before** any penalty is applied.

> **`qwen3.8-mtp:27b` and `qwen3.8-dflash2:27b`:** a sampled request (`temperature` above 0 and `top_k` not 1) samples every position, drafted or not, with the penalties, `temperature`, `top_k` and `top_p`, and every token enters the penalty window. A greedy request compares drafted tokens with the model's own most likely token: tokens from a speculative batch (drafted, or the model's own correction) skip the penalties and don't enter the penalty window.

> **`inkling-2-dflash2:mini`, `qwen3.5-dflash2:4b`, `qwen3.5-dflash2:9b` and `ornith1.5-dflash:9b`:** when a request sets any penalty, `tool_choice`/`response_format` grammar or sampling (`temperature` above 0 and `top_k` not 1), every position, drafted or not, is chosen with all of them exactly as in plain decoding, and every token enters the penalty window. A greedy request with none of these compares drafted tokens with the model's most likely token.

---

## 🪟 The Penalty Window

Penalties only look at the **last 64 tokens the model generated**, unless you set `repeat_last_n`:

- **The prompt doesn't count.** That includes the system prompt, the user's messages and earlier assistant turns you send back in `messages`. A word that appears only in the prompt is not penalised. Every request starts with an empty window, including one that continues a conversation the server still holds in its KV cache.
- **The window slides.** Once a token falls more than `repeat_last_n` generated tokens back, `presence_penalty` and `frequency_penalty` stop applying to it. With the default of 64, the penalties in a long reply keep the model from repeating itself within a stretch of about 64 tokens, not across the whole reply.

### Changing the window size

`repeat_last_n` is an FLM extension, sent at the top level of the request (`extra_body` in the OpenAI SDK). It works on `/v1/chat/completions` and `/v1/completions`:

| `repeat_last_n` | Penalties look at |
|---|---|
| `64` (default) | the last 64 generated tokens |
| any positive integer `N` | the last `N` generated tokens |
| `-1` | every token generated so far in the reply |
| `0` | nothing: all three penalties are off, whatever their values |

```python
response = client.chat.completions.create(
    model="qwen3.5:4b",
    messages=[{"role": "user", "content": "Write a 500-word story without repeating an adjective."}],
    presence_penalty=1.0,
    extra_body={"repeat_last_n": -1},   # penalise repeats across the whole reply
)
```

Like the other sampling fields, the window size applies to its own request; a request without it uses 64. Ollama-style `options.repeat_last_n` is not read by the `/v1` endpoints: send `repeat_last_n` at the top level.

---

## 🎲 `seed` and Repeatable Output

Send an integer `seed` and FLM samples from it: the same request with the same `seed` gives the same text, on `/v1/chat/completions` and `/v1/completions`, streamed or not. Any 64-bit integer works, negative ones included.

```python
response = client.chat.completions.create(
    model="llama3.2:1b",
    messages=[{"role": "user", "content": "Invent a name for a pet dragon."}],
    temperature=0.8,
    top_p=0.9,
    presence_penalty=0,
    frequency_penalty=0,
    seed=42,
)
```

What `seed` does:

- **It applies to its own request only.** The sampler's random generator restarts from the seed when the request starts. A request without `seed` gets a generator seeded from the clock.
- **The [penalty window](#-the-penalty-window) starts empty**, as it does for every request, so the same seeded request samples the same way whatever ran before it.
- **The other sampling fields come from the request or the model's defaults**, never from an earlier request, so two calls with the same fields and `seed` give the same text.
- **Speculative models speculate on a fixed schedule.** On the DFlash and MTP tags (`nemotron3.5-bolt-dflash*`, `gemma4-mtp:e4b`, `gemma4e-mtp-flash:e4b`), a seeded request always speculates. The adaptive guard, which would otherwise pause speculation when it isn't paying off based on live timings, is off for it, so the same request takes the same steps every time. On text the draft predicts poorly, a seeded request can decode a little slower than an unseeded one.

There is no `system_fingerprint` to compare: non-streaming responses have none, and each stream gets a random one.

Greedy decoding (`temperature=0` or `top_k=1`) doesn't use the random generator, so it is repeatable without a seed. Two caveats hold for seeded and greedy output alike:

- **Penalties still apply.** They change *which* token is picked, but in the same way every time, as long as each request sends the same values.
- **A cached prompt can change the wording.** A prompt resumed from the [prefix cache](https://fastflowlm.com/docs/instructions/server/prefix_cache/#️-limits-to-know-about) or the prompt cache is not bit-for-bit identical to the same prompt read from scratch, so the same request can differ between a cold run and a cached one.

If the same request doesn't repeat, send it twice with `logprobs: true`. If the `logprob` values differ, the model read the prompt differently (usually because one run was cached), not because of the seed.

---

## 🧠 Reasoning in `reasoning_content`

On `/v1/chat/completions`, a reasoning model's thinking is returned in `reasoning_content`, never in `content`:

- non-streaming: `choices[0].message.reasoning_content`
- streaming: `choices[0].delta.reasoning_content`, in deltas before the answer's `content` deltas

The tags (`<think>…</think>`, Gemma4's thought channel, gpt-oss's `analysis` channel) are removed. The field is left out when the model didn't reason. The OpenAI SDK doesn't declare it, so read it with `getattr(msg, "reasoning_content", None)`.

Reasoning tokens count toward `max_tokens` and `completion_tokens`, and they enter the [penalty window](#-the-penalty-window) like any other generated token. `/v1/completions` returns the raw text, tags included.

Turning thinking on and off, streaming examples and the full message format: [Reasoning, Tool Calls & Streaming](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/).

## Pre-rendered text prompts

`POST /v1/completions` tokenizes the supplied text on both GPU and NPU, then generates a continuation. The caller supplies any model-specific formatting and generation markers. If the tokenizer requires a beginning-of-sequence token, FLM adds it only when the prefix lacks it. This route accepts text prefixes and rejects media placeholders.

For a user message that FLM should format, send `{"messages": [{"role": "user", "content": "..."}]}` to `/v1/chat/completions`. Read `choices[0].message` in a non-streamed response or `choices[0].delta` in a stream.

## Completion response shape

- Chat Completions use `chatcmpl-` IDs. Text Completions use `cmpl-` IDs. Each response gets its own ID, and all chunks in a stream share that ID.
- For Chat Completions, only the first chunk carries `delta.role: "assistant"`. If generation produces no delta, the server sends an empty assistant opener before the finish chunk.
- For Text Completions, the finish choice has `text: ""`, `index: 0`, and `logprobs: null`.
- A cancelled generation that sends a finish reason uses `stop`. A generation failure sends a JSON error before streaming starts, or an SSE error followed by `[DONE]` if a chunk has already been sent.
- Chat Completions `usage` does not include `completion_tokens_details`. FLM reports total completion tokens but does not count reasoning tokens separately.

---

## ⏩ Continuing an Assistant Message (`continue_final_message`)

> Available from FLM v1.0.11, on `/v1/chat/completions`.

By default, a request whose last message is from the assistant gets a **new** reply: the chat template closes that message and opens a fresh assistant turn. Set `continue_final_message: true` and the model **continues** the last message instead, from exactly where its text ends. The field is vLLM's, and Hugging Face's `apply_chat_template` has the same flag.

```python
response = client.chat.completions.create(
    model="llama3.2:1b",
    messages=[
        {"role": "user", "content": "Is Paris the capital of France? Answer yes or no."},
        {"role": "assistant", "content": "The answer is:"},
    ],
    max_tokens=1,
    logprobs=True,
    top_logprobs=5,
    extra_body={"continue_final_message": True},
)
first = response.choices[0].logprobs.content[0]
print(repr(first.token), first.logprob)   # ' Yes' -0.098 on llama3.2:1b
```

Use it to score what the model would say at an exact point, through the model's own chat template: classification, multiple-choice evaluation, or checking how confident the model is in an answer. With `logprobs`, the first entry is the model's distribution for the token right after your text (see [the example](https://fastflowlm.com/docs/instructions/server/openapi/#-example-score-the-next-token-after-a-partial-answer)).

What you get back:

- **`content` is only the continuation.** Your text isn't repeated, so `prefix + content` is the whole message. Its whitespace is kept as the model wrote it (`' Yes'`, not `'Yes'`), even when the continuation is only whitespace. In a stream, trailing whitespace arrives once the text after it, or the end of the reply, does.
- **`logprobs` cover only the continued tokens.** Your text is part of the prompt, so it has no entries.
- **`usage.prompt_tokens` includes your text**, and `completion_tokens` counts the continuation.
- **The prompt is cut the way Hugging Face cuts it.** FLM renders the chat with no generation prompt, finds the last occurrence of the final message's text, and stops right after it. One exception: a few templates write a finished message differently from how they open a reply (Qwen3.5 leaves out the empty `<think></think>` block, Gemma4 12B with thinking off its empty thought channel, LFM2.5-Thinking its opening `<think>`). Cut that way, the prompt looks like a finished turn and the model ends it, so for those templates FLM puts your text after the reply's opening instead. Templates that trim message content also drop trailing whitespace from your text, so `"The answer is: "` is read as `"The answer is:"`. A template that keeps the space keeps it, unless your text also starts with whitespace (Hugging Face drops the trailing space then too), and the model then sees a separate space token, which changes what it predicts next.
- **Models that reason first may read your text as reasoning.** `deepseek-r1`, `deepseek-r1-0528`, `qwen3-tk`, `lfm2.5-tk`, `nanbeige4.1`, and any model with `think` on, start every reply by reasoning. They can treat the message you continue as the start of that reasoning: they go on, close it with `</think>`, then answer. FLM then returns the continuation in `reasoning_content` and the answer after it in `content`, as vLLM's reasoning parsers do. A stream from such a model sends nothing until it either writes that tag or ends. To score the next token, use a model with `think` off: a reasoning model's first token is reasoning, not the answer.

Rejected with HTTP 400 (`invalid_request_error`), for streaming requests too:

| Request | Why |
|---|---|
| `continue_final_message` that isn't a boolean | |
| The last message isn't from the assistant | There is nothing to continue. |
| `add_generation_prompt: true` together with it | They ask for opposite things; vLLM refuses this too. Sending `add_generation_prompt: false` is fine. |
| The last message has `tool_calls`, images or audio, or no text | Only text can be continued. |
| `response_format` (JSON), or `tool_choice` `"required"` / a named function | The grammar for these starts at the beginning of a reply. `tool_choice` `"auto"` and `"none"` work. |
| The chat template rewrites the last message, for example by moving a closed `<think>…</think>` block out of it | Its text no longer appears as you sent it, so there is no place to continue from. An unclosed `<think>` is kept, and the model goes on reasoning. |
| The model can't continue a message: single-turn (flash) models and `gpt-oss` | The message is `continue_final_message is not supported by <model>`. |

`continue_final_message: false` or `null` keeps the default behaviour. FLM does not read `add_generation_prompt` otherwise.

---

## 📦 Batched Conversations (`batch_messages`)

> Available from FLM v1.0.16, on `/v1/chat/completions`, for `minicpm-v-4.7-oga-hipep:1b` (on the GPU) only.

`batch_messages` is an FLM extension: an array of `messages` arrays, sent instead of `messages`. Each array is a conversation of its own, and one `chat.completion` answers them all: `choices[i]` answers `batch_messages[i]`. It is made for many pictures at once, such as describing every shot of a video.

```json
{
  "model": "minicpm-v-4.7-oga-hipep:1b",
  "max_tokens": 256,
  "batch_messages": [
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
                                  {"type": "text", "text": "Describe this shot in one sentence."}]}],
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
                                  {"type": "text", "text": "Describe this shot in one sentence."}]}]
  ]
}
```

- **Each conversation stands alone.** It sees neither the others nor the conversation the server holds, and the batch leaves that conversation as it was. Nothing is reused from a cache: `cached_tokens` is 0.
- **The other fields apply to every conversation:** `max_tokens`, the sampling fields, `think` and `reasoning_effort`. Each conversation has its own penalty window. Without `max_tokens` (or `max_completion_tokens`), each reply runs until the model stops or the context is full.
- **Conversations whose prompts have the same number of tokens run together**, up to 8 at a time (fewer at a long `--ctx-len`: their KV caches must fit in `--prefix-cache-mb`). The others run in batches of their own, one after another. The same question about pictures of one size gives prompts of one length.
- **The reply:** each choice has its own `finish_reason`, its own `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`, the batch's `prefill_duration_ttft` and the conversation's `decoding_duration`, in seconds) and `reasoning_content` when the model reasoned. The top-level `usage` adds up the tokens and gives `batch_duration`.
- **Not streamed, and no tools or constraints:** a request that also sends `messages`, `stream`, `tools`, `tool_choice`, `response_format`, `logprobs`, `continue_final_message`, `ignore_eos` or `min_tokens` gets HTTP 400 naming the field (`false`, `0` and an empty array count as not sent). Images in tool results and video are refused too. [Raw RGB frames](https://fastflowlm.com/docs/instructions/server/raw_rgb_images/) work; `--max-raw-frames` and `--max-raw-mb` count the frames of all conversations together.
- **Other models**, the NPU ones included, answer HTTP 400 (`'batch_messages' is not supported by <model> on backend '<backend>'`) before anything is loaded. `minicpm-v-4.7-q80:1b` batches separate requests on the NPU instead (see [MiniCPM](https://fastflowlm.com/docs/models/minicpm/)).

---

## 📨 Fields FLM Doesn't Know

**FLM ignores fields it doesn't read. It doesn't reject them.** OpenAI SDKs, LangChain and agent frameworks send fields that FLM has no use for, and they still work against FLM. The downside is that a misspelt field (`temprature`) is dropped without any error or log line, so check your spelling if a setting seems to have no effect.

| Kind of field | What FLM does |
|---|---|
| A field FLM doesn't know | Ignored. |
| A field sent as `null` | Treated as not sent. Some clients send `null` for every option they leave unset. |
| `stop`, `logit_bias`, `user` | Ignored, as above. `stop` sequences are not applied. |
| An `options` object (Ollama style) on a `/v1` endpoint | Ignored. Put sampling fields at the top level of the request. |
| A sampling field outside its range or of the wrong JSON type, such as `"temperature": "0.7"` | HTTP 400 naming the field in `error.param`. On Chat Completions, `top_logprobs` must be an integer from 0 through 20 and requires `logprobs: true`. |
| A malformed `messages`, `reasoning_effort`, `tool_choice`, `parallel_tool_calls`, `response_format`, `logprobs`, `top_logprobs`, `seed`, `repeat_last_n` or `continue_final_message` | Rejected with HTTP 400 and `"type": "invalid_request_error"` before anything is generated, for streaming requests too. |

FLM's own extensions to the OpenAI request, all top-level fields (`extra_body` in the OpenAI SDK):

| Field | See |
|---|---|
| `think`, `reasoning_effort` | [Turning Thinking On and Off](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/#-turning-thinking-on-and-off) |
| `top_k`, `repetition_penalty` | [Sampling Fields](#️-sampling-fields) |
| `repeat_last_n` | [The Penalty Window](#-the-penalty-window) |
| `backend` | [Choose an Execution Backend](https://fastflowlm.com/docs/instructions/cli/#-choose-an-execution-backend) |
| `continue_final_message` (vLLM's name) | [Continuing an Assistant Message](#-continuing-an-assistant-message-continue_final_message) |
| `batch_messages` | [Batched Conversations](#-batched-conversations-batch_messages) |
| `request_id` | [Cancel a running request](https://fastflowlm.com/docs/instructions/server/openapi/#cancel-a-running-request) |

---

## 📏 Long Prompts: Prefill Chunking

Before generating, FLM reads the prompt into the model's KV cache. This is the **prefill**, and it is done in chunks of at most `max_prefill_len` tokens:

| Models | `max_prefill_len` |
|---|---|
| Flash models (`gemma4e-flash:*`, `gemma4e-mtp-flash:e4b`, `nemotron3.5-bolt-dflash-flash:e4b`, `qwen3vl-flash:4b`) | 1024 |
| `hy-mt2-flash:1.8b`, `hy-mt3-flash:1.8b`, every other chat model | 4096 |

**`max_prefill_len` is not a limit on the prompt.** A longer prompt just takes more chunks. A 32,000-token prompt on a model with 4096-token chunks is read in eight passes, seven of 4096 tokens and one of 3,328, and the server log shows each one:

```text
[FLM]  Prefill chunk 1/8 with 4096 tokens
[FLM]  Prefill chunk 2/8 with 4096 tokens
...
[FLM]  Prefill chunk 8/8 with 3328 tokens
```

### What limits the prompt: the context length

The prompt has to fit in the **context length**, with room left over to generate:

- A prompt of as many tokens as the context length, or more, is **rejected whole** with HTTP 400 (`"type": "invalid_request_error"`), before the model reads any of it. FLM never truncates a prompt.
- A prompt that fits starts generating, and generation stops when the context is full, with `finish_reason: "length"`. A `max_tokens` larger than the room left is cut to fit (HTTP 200), on every backend.

So for a 32k-token prompt, start the server with a context comfortably above 32k. The model must support that length (see its [model card](https://fastflowlm.com/docs/models/)):

```shell
flm serve llama3.2:1b --ctx-len 65536
```

`usage.prompt_tokens` in each response tells you how long a prompt really was, and `usage.kv_token_occupancy_rate_percentage` how full the context is.

### Things worth knowing

- **Only the new part is read.** When the start of the prompt is already in the KV cache (the prompt cache, or the [prefix cache](https://fastflowlm.com/docs/instructions/server/prefix_cache/) on the models it covers), only the rest is chunked and read. `usage.prompt_tokens_details.cached_tokens` says how much was reused.
- **Cancelling stops between chunks.** If the client disconnects during a long prefill, FLM stops before the next chunk instead of reading the whole prompt.
- **MiniCPM-V has a limit on that chunk.** All the pictures of a request must fit its first chunk, and the engine cannot prefill more than about 17,300 tokens there. A request whose pictures need more gets a `400` that names the token count ([raw frames](https://fastflowlm.com/docs/instructions/server/raw_rgb_images/) are the usual case: about 73 tokens each).
- **Images and audio can make the first chunk larger.** On some multimodal models the media encoders run with the first chunk, so that chunk is widened to hold every image and audio token. That chunk size, rounded up to a power of two, is then used for the rest of that prompt.
- **On the `core` backend chunks are page-aligned.** They end on multiples of `max_prefill_len` counted from the start of the conversation, not from the start of the new part ([details](https://fastflowlm.com/docs/models/qwen/#-qwen3-06b--17b--4b--8b-on-the-core-backend-developer-preview)).

### Changing the chunk size

```shell
flm serve llama3.2:1b --prefill-chunk-len 8192
```

`--prefill-chunk-len` replaces `max_prefill_len` for every model the server loads. Values below 512 are raised to 512, and the value is rounded up to a power of two (`5000` → `8192`). It changes how a prompt is split into passes. It doesn't change how long a prompt can be: that is `--ctx-len`.
