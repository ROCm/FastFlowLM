---
layout: docs
title: Reasoning, Tool Calls & Streaming
nav_order: 9
parent: Local Server (Server Mode)
---

# 🧠 Reasoning, Tool Calls & Streaming Output

Every model writes its answer in its own markup. Qwen3 wraps its thinking in `<think>…</think>` and tool calls in `<tool_call>…</tool_call>`. Gemma4 thinks in a `<|channel>thought` channel and writes calls as `call:f{…}`. gpt-oss uses Harmony channels. LFM2 writes Python calls.

FLM's `/v1/chat/completions` endpoint removes that markup for you. Whatever the model, you get the same OpenAI-shaped message:

| Field | What it holds |
|---|---|
| `reasoning_content` | The model's thinking, without the tags. Left out when the model didn't reason. See [sending a tool result](#sending-a-tool-result) for when to return it. |
| `content` | The answer the user should see. `null` when the turn is only tool calls. |
| `tool_calls` | The function calls the model asked for. Each one has `arguments` as a **JSON string**, whatever syntax the model used. |

This page covers how that output looks with and without streaming, how to turn thinking on and off, and how to read it from the OpenAI Python SDK.

> 📘 To *force* a tool call, ban one, or make the model answer in JSON that matches a schema, see [Structured Output & tool_choice](https://fastflowlm.com/docs/instructions/server/structured_output/).

---

# 📑 Table of Contents

- [Anthropic Messages clients](#anthropic-messages-clients)
- [Supported Model Formats](#-supported-model-formats)
- [Non-Streaming Responses](#-non-streaming-responses)
- [Streaming Responses](#-streaming-responses)
- [Turning Thinking On and Off](#-turning-thinking-on-and-off)
- [Use Case: Show the Model's Thinking Live](#-use-case-show-the-models-thinking-live)
- [Use Case: A Streaming Tool-Calling Agent Loop](#-use-case-a-streaming-tool-calling-agent-loop)
- [Use Case: Parallel Tool Calls](#-use-case-parallel-tool-calls)
- [Rules Worth Knowing](#-rules-worth-knowing)
- [Troubleshooting](#-troubleshooting)

---

## Anthropic Messages clients

Point the Anthropic SDK's **base URL** at `http://127.0.0.1:52625` (or the port used by `flm serve`), without `/v1`. The SDK appends `/v1/messages`. Use an installed FLM model tag; the server does not translate Claude model names. If the SDK requires an API key, use a placeholder for local serving.

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://127.0.0.1:52625", api_key="local")
with client.messages.stream(
    model="qwen3:4b",
    max_tokens=2048,
    thinking={"type": "enabled", "budget_tokens": 1024},
    messages=[{"role": "user", "content": "What is 17 times 23?"}],
) as stream:
    message = stream.get_final_message()
```

| Request field | Local behavior |
|---|---|
| `model`, `messages`, `max_tokens` | Required. `max_tokens` caps the whole output, including thinking. Top-level `system` takes a string or text blocks. Use `user` and `assistant` roles. End with a user turn: final assistant prefill is not supported. |
| Text and images | A vision model accepts inline base64 image blocks before the text of a user turn. Image-after-text ordering cannot be represented and returns 400. Remote URL sources, documents and unknown blocks return a field-specific 400. |
| `tools`, `tool_choice` | Client-executed tools with `input_schema`; `auto`, `any`, `tool` by name, `none`, and `disable_parallel_tool_use`. Return results (text, or inline images on the supported packages below) with the original `tool_use_id`; unknown, duplicated or missing IDs are refused. `eager_input_streaming` is accepted as a hint. FLM streams text and thinking as they arrive. It buffers each tool input until the block closes, then sends its JSON fragments; on a length stop it withholds the last open tool, even if the parser could turn the unfinished input into valid JSON. Server tools and `is_error:true` results are not supported. |
| `thinking` | `enabled` requires an integer `budget_tokens` of at least 1024 and less than `max_tokens`. On Qwen3 with the `flm` NPU backend, when a thinking block reaches its budget, FLM feeds its closing token back to the model and continues decoding the answer within the **original** total limit. A natural close may occur sooner. Leave enough total tokens for the visible answer. If a tool grammar is already invalid or rejects the forced close, the turn fails at the budget boundary instead of continuing unconstrained. Unsupported backends and invalid budgets return 400 before streaming. `adaptive` (Anthropic's current mode) takes no budget; `budget_tokens` is valid only with `enabled` and is rejected with `adaptive`. `disabled` requests the model's no-thinking mode (`none`) and rejects a conflicting non-`none` `output_config.effort`. Omitting `thinking` keeps the model default and sets no manual budget. |
| `output_config` | Accepts `{"effort": "<level>"}` and `null`. The level is validated with Inkling-2's rules: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a decimal string from `0` to `0.99`; an invalid value returns 400 naming `output_config.effort`. It maps to the chat request's `reasoning_effort`. An explicit effort overrides the `medium` implied by `thinking.type` `enabled`; `disabled` agrees only with `none` and rejects other levels. With `adaptive` or no `thinking` field, `effort` sets the level directly, while omitting it leaves the model default. Unknown keys in `output_config` return 400. |
| Thinking output | Without `display`, FLM returns the model's local reasoning text. `display:"omitted"` returns an empty thinking block; `"summarized"` is also returned empty (for `enabled` and `adaptive`) because there is no local summarizer, and FLM does not send raw reasoning as a summary. Local signatures are empty; nonempty foreign signatures and redacted blocks cannot be replayed. |
| `stream`, `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`, `seed` | Forwarded to the shared chat turn. `temperature` and `top_p` take numbers from 0 to 1; `top_k` takes a non-negative integer; `frequency_penalty` and `presence_penalty` take numbers from -2 to 2; `seed` takes an integer. `null` counts as unset, and ill-typed or out-of-range values return 400 naming the field. Streams have named events and end with `message_stop`, not `[DONE]`. A failure after streaming begins is an `error` event. |
| `cache_control`, `metadata`, `service_tier` | Accepted but ignored. FLM manages its local cache: `input_tokens` excludes `cache_read_input_tokens`, and cache creation is reported as zero. |
| `stop_sequences` | Nonempty custom sequences are refused; FLM cannot report which matched. |

`anthropic-version`, `anthropic-beta`, `x-api-key` and `Authorization` are optional for local serving. Sending a beta header does not enable hosted features. `/v1/messages/count_tokens` is not part of this route.

### Effort and thinking mapping

| `thinking` | `output_config.effort` | Resulting chat `reasoning_effort` |
|---|---|---|
| omitted | omitted or `null` | Model default (unset) |
| omitted | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or numeric string `0`..`0.99` | The given level, passed through unchanged |
| `{"type": "enabled", "budget_tokens": N}` | omitted or `null` | `medium` with manual thinking budget `N` |
| `{"type": "enabled", "budget_tokens": N}` | any valid level | The given level with manual thinking budget `N` (overrides `medium`) |
| `{"type": "adaptive"}` | omitted or `null` | Model default (unset), no manual budget |
| `{"type": "adaptive"}` | any valid level | The given level, no manual budget |
| `{"type": "disabled"}` | omitted, `null`, or `"none"` | `none` |
| `{"type": "disabled"}` | any level other than `"none"` | HTTP 400 naming `output_config.effort` |

Numeric effort levels are passed as decimal strings such as `"0.5"` (as on the OpenAI endpoint for Inkling-2); the template prints the value it receives. `budget_tokens` with `adaptive`, invalid budget values, and invalid effort values are rejected before generation starts.

---

## 🗂️ Supported Model Formats

FLM detects the format once, when the model loads, from its chat template and tokenizer. The server log names the format it detected:

```text
[FLM]  Chat format: hermes_json with reasoning
```

| Format (log name) | Model families | Reasoning | Tool call syntax the model writes |
|---|---|---|---|
| `hermes_json` | Qwen3, Qwen2.5, Nanbeige | `<think>…</think>` | `<tool_call>{"name": …, "arguments": {…}}</tool_call>` |
| `qwen_xml` | Qwen3.5 and later, LFM3 | `<think>…</think>` | `<tool_call><function=f><parameter=k>v</parameter></function></tool_call>` |
| `lfm2_pythonic` | LFM2, LFM2.5 | `<think>…</think>` (thinking variants) | `<|tool_call_start|>[f(a=1, b="x")]<|tool_call_end|>` |
| `gemma4` | Gemma4 | `<|channel>thought … <channel|>` | `<|tool_call>call:f{a:<|"|>x<|"|>}<tool_call|>` |
| `harmony` | gpt-oss | `analysis` channel | `commentary to=functions.f` channel |
| `inkling` | Inkling-2 | `<|content_thinking|>` message | `<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{…}}` message |
| `muse` | Muse Glimmer 1.5 | `<|start|>assistant to=self<|message|>…<|eom|>` message | `<|start|>assistant to=f<|message|><atem:function_calls><atem:invoke name="f"><atem:parameter name="k">v</atem:parameter></atem:invoke></atem:function_calls>` message |
| `glm_xml` | Laguna, Flint | `<think>…</think>` | `<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` |
| `content_only` | everything else | `<think>…</think>` if the model uses it (e.g. DeepSeek-R1) | none: the model has no tool call syntax |

Your code doesn't depend on any of this. The table explains why a model can or can't call tools, and what its raw output looks like if you ever read the server log.

> 💡 Check the [model card](https://fastflowlm.com/docs/models/) for which models are labelled `tool-calling` and `reasoning`.

---

## 📦 Non-Streaming Responses

A request with tools:

```python
from openai import OpenAI
import json

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="flm")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]

resp = client.chat.completions.create(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
    tools=tools,
)

choice = resp.choices[0]
msg = choice.message
print("finish_reason:", choice.finish_reason)                  # "tool_calls"
print("reasoning:", getattr(msg, "reasoning_content", None))   # the <think> text, tags removed
print("content:", msg.content)                                 # None: the turn is only a call
for call in msg.tool_calls or []:
    print(call.id, call.function.name, json.loads(call.function.arguments))
```

The raw JSON body looks like this:

```json
{
  "object": "chat.completion",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "reasoning_content": "The user wants the weather in Paris, I should call get_weather…",
      "content": null,
      "tool_calls": [{
        "index": 0,
        "id": "call_QbsRMJjkvHumJZVPdR0Gkqsm",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
      }]
    },
    "finish_reason": "tool_calls"
  }],
  "usage": {"prompt_tokens": 180, "completion_tokens": 64, "total_tokens": 244, "...": "..."}
}
```

How to read it:

- **`reasoning_content`** is a FLM extension that other OpenAI-compatible servers also use. The OpenAI SDK keeps unknown fields, so read it with `getattr(msg, "reasoning_content", None)` or `msg.model_extra`.
- **`content` is `null`** when the model only called tools, as with OpenAI. When the model writes text *and* calls tools, both are set.
- **`arguments` is always a JSON string**, even when the model wrote XML (Qwen3.5), Python (`f(a=1)`, LFM2) or Gemma4's relaxed syntax. FLM converts it. When the model's syntax doesn't say whether a value is a string or a number (Qwen XML), FLM uses the type declared in your tool's `parameters`.
- **`id`** is generated by FLM as `call_` plus 24 random characters. Send it back as `tool_call_id` in the `tool` message.
- **`finish_reason`** is:
  - `"tool_calls"` when the model stopped normally after calling at least one tool,
  - `"stop"` when it stopped normally without calls,
  - `"length"` when it hit `max_tokens` or the context limit. A truncated generation is never reported as `"tool_calls"`, even if a call was started. Treat the call's arguments as incomplete.

---

## 🌊 Streaming Responses

With `stream=True` the same message arrives in small deltas. FLM runs the **same parser** for both modes. When the stream ends, the deltas add up to exactly the message a non-streaming request would have returned.

The first chunk's `delta` carries `"role": "assistant"`. Later chunks omit `role`.
A delta can carry one of these payloads:

| Delta | Meaning |
|---|---|
| `{"reasoning_content": "…"}` | More thinking text. Append it. |
| `{"content": "…"}` | More answer text. Append it. |
| `{"tool_calls": [{"index": 0, "id": "call_…", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}` | **A new call starts.** Only the first delta of a call has `id`, `type` and `name`. |
| `{"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\": \"Par"}}]}` | More argument text for call `index`. Append it to that call's `arguments`. |

Then a final chunk with `"delta": {"content": null}` and the `finish_reason`, then `data: [DONE]`.

This abridged stream shows two `get_weather` calls:

```text
data: {"choices":[{"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_803aPw…","type":"function","function":{"name":"get_weather","arguments":""}}]}, …}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\""}}]}, …}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"city"}}]}, …}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\": \"Paris\"}"}}]}, …}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_gDVP0q…","type":"function","function":{"name":"get_weather","arguments":""}}]}, …}]}
data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{\"city\": \"Tokyo\"}"}}]}, …}]}
data: {"choices":[{"delta":{"content":null},"finish_reason":"tool_calls"}], …}
data: [DONE]
```

### ✅ Accumulating a stream correctly

Merge tool call deltas **by `index`**. Don't append every delta as a new call. Later deltas have no `id` and no `name`.

```python
def collect_stream(stream):
    """Fold a chat.completion.chunk stream into one assistant message."""
    reasoning, content = [], []
    calls = {}          # index -> {"id", "type", "function": {"name", "arguments"}}
    finish_reason = None
    usage = None

    for chunk in stream:
        if chunk.usage:                 # only with stream_options={"include_usage": True}
            usage = chunk.usage
        if not chunk.choices:           # the usage chunk has no choices
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        if choice.finish_reason:
            finish_reason = choice.finish_reason

        text = getattr(delta, "reasoning_content", None)
        if text:
            reasoning.append(text)
        if delta.content:
            content.append(delta.content)
        for tc in delta.tool_calls or []:
            call = calls.setdefault(tc.index, {
                "id": None, "type": "function",
                "function": {"name": "", "arguments": ""},
            })
            if tc.id:
                call["id"] = tc.id
            if tc.function and tc.function.name:
                call["function"]["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                call["function"]["arguments"] += tc.function.arguments

    message = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
    return message, "".join(reasoning), finish_reason, usage
```

### Sending a tool result

You can append the returned assistant `message` to `messages`, followed by the tool result. On `qwen3.5-oga-hipep:9b` (GPU), a string `reasoning_content` on that tool-call message is part of the prompt while the model is answering the **same user question**. No extra option is needed. Once there is a new user question the old note drops out. `think` controls the reply being generated, not the history you send.

```python
# After collect_stream(), append the assistant message once, then one result per call.
messages.append(message)
for call in message["tool_calls"]:
    messages.append({"role": "tool", "tool_call_id": call["id"], "content": results[call["id"]]})
reply = client.chat.completions.create(model="qwen3.5-oga-hipep:9b", messages=messages)
```

**Compatibility:** earlier releases stripped the field even during a tool call. Clients that echo whole messages may now use more prompt tokens and reach the context limit sooner. Omit `reasoning_content` if you do not want to include it. Other packages retain their existing behavior.

### 📊 Usage in streams

As with OpenAI, a stream reports token usage only when you ask for it:

```python
stream = client.chat.completions.create(..., stream=True,
                                        stream_options={"include_usage": True})
```

Every chunk then has `"usage": null`, and one extra chunk before `[DONE]` has `"choices": []` and the full usage, including FLM's timing fields (`prefill_speed_tps`, `decoding_speed_tps`, …). Check `chunk.choices` before you index it.

---

## 🔀 Turning Thinking On and Off

Reasoning models can be switched per request. These are FLM extensions, so the OpenAI SDK sends them through `extra_body`:

```python
# Turn thinking off: answers come faster, reasoning_content is absent
client.chat.completions.create(model="qwen3:4b", messages=msgs, extra_body={"think": False})

# Turn it back on
client.chat.completions.create(model="qwen3:4b", messages=msgs, extra_body={"think": True})

# The OpenAI-style knob works too: accepts all seven OpenAI levels
client.chat.completions.create(model="gpt-oss:20b", messages=msgs, reasoning_effort="low")
```

On `/v1/chat/completions`, you can also send an OpenRouter-style `{"reasoning":{"effort":"high"}}`. It means the same as `{"reasoning_effort":"high"}` for this model. `{"reasoning":{"enabled":true}}` requests `medium`; `false` requests `none`. If you also specify an effort, `enabled` checks whether that level is on or off; it does not replace it. Two explicit efforts must match exactly. With an active `reasoning` object, `think` and `chat_template_kwargs.enable_thinking` must agree with the requested level.

Omit `reasoning` or send `null` or `{}` to keep the existing controls and defaults. The nested `effort` accepts only the seven standard labels below.

- `reasoning.max_tokens` accepts a positive integer as a hint to enable reasoning, not as a token limit. It requests `medium` only when you do not set another reasoning control. It does not override `reasoning.enabled`, `think`, or `chat_template_kwargs.enable_thinking`. Do not combine it with `reasoning.effort` or `reasoning_effort`. FLM does not enforce the reasoning budget or change the top-level `max_tokens`.
- `reasoning.exclude: false` leaves reasoning visible in `reasoning_content`. FLM rejects `reasoning.exclude: true` because it does not hide reasoning output.
- FLM ignores other members, such as `reasoning.summary`.

For the options above, `null` means unset. Invalid types, unsupported values, and conflicting controls return HTTP 400 with the field in `error.param` before streaming starts.

On `/v1/chat/completions`, `reasoning_effort` accepts the seven OpenAI levels (`null` or absent leaves the model's default); Hy-Memory also takes its own `no_think` and Inkling-2 a numeric level. Any other string or non-string value is rejected with HTTP 400 (`"param": "reasoning_effort"`) before the engine is touched (streaming requests too):

| `reasoning_effort` | On/off thinking models (Qwen3, Qwen3.5, Gemma4, MiniCPM, LFM3, …) | `gpt-oss` | `hy-memory` | `inkling-2`, `inkling-2-dflash2` |
|---|---|---|---|---|
| `none` | thinking off | `low` (it cannot turn reasoning off, so it reasons as little as it can) | `no_think` | `none` |
| `minimal` | thinking on (`low`) | `low` | `low` | `minimal` |
| `low` | thinking on (`low`) | `low` | `low` | `low` |
| `medium` | thinking on (`medium`) | `medium` | `high` | `medium` |
| `high` | thinking on (`high`) | `high` | `high` | `high` |
| `xhigh` | thinking on (`high`) | `high` | `high` | `xhigh` |
| `max` | thinking on (`high`) | `high` | `high` | `max` |
| `no_think` | **HTTP 400** | **HTTP 400** | `no_think` | **HTTP 400** |
| anything else | **HTTP 400** | **HTTP 400** | **HTTP 400** | numeric string in `[0, 0.99]`, else **HTTP 400** |

For the Qwen3, Qwen3.5, Qwen4, MiniCPM5 and LFM3 models, FLM also reads the switch from the shape Qwen's model card uses, so a client written for another Qwen server works unchanged:

```python
client.chat.completions.create(model="qwen3.5:9b", messages=msgs,
                               extra_body={"chat_template_kwargs": {"enable_thinking": False}})
```

`chat_template_kwargs.enable_thinking` means the same as `think`. It is the only key read, except that Qwen4 also reads its template's `chat_template_kwargs.reasoning_effort` (see the [Qwen page](https://fastflowlm.com/docs/models/qwen/)); other keys in `chat_template_kwargs` are ignored. A `null` container or value counts as not sent. A value that is not `true` or `false`, a `chat_template_kwargs` that is not an object, or a request whose `think` or `reasoning_effort` says the opposite is rejected with HTTP 400 before any output. Other models ignore the field.

> ℹ️ **The setting applies to its own request.** A request that doesn't mention `think` or `reasoning_effort` gets the model's default, not what an earlier request set. This holds for the `reasoning_effort` levels of GPT-OSS, Hy-Memory and Inkling-2 too.

What changes when thinking is off:

- `reasoning_content` is left out of the response.
- With [constrained decoding](https://fastflowlm.com/docs/instructions/server/structured_output/) active (`tool_choice`, `response_format`), the grammar leaves no room for a reasoning block either, so the model can't slip into one.
- Models that can't switch thinking off (for example `qwen3-tk`, `lfm2.5-tk`, `deepseek-r1`) keep reasoning. Their thinking still arrives in `reasoning_content`, never in `content`.

---

## 💭 Use Case: Show the Model's Thinking Live

A chat UI usually shows the thinking dimmed or folded away, and the answer normally:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="flm")

DIM, RESET = "\033[2m", "\033[0m"
in_thinking = False

stream = client.chat.completions.create(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "A bat and a ball cost $1.10 in total. "
                                          "The bat costs $1.00 more than the ball. "
                                          "How much is the ball?"}],
    stream=True,
    extra_body={"think": True},
)
for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta
    thinking = getattr(delta, "reasoning_content", None)
    if thinking:
        if not in_thinking:
            print(f"{DIM}🤔 ", end="")
            in_thinking = True
        print(thinking, end="", flush=True)
    if delta.content:
        if in_thinking:
            print(f"{RESET}\n\n", end="")
            in_thinking = False
        print(delta.content, end="", flush=True)
print(RESET)
```

You never see `<think>` or `</think>` in either field, even half-written. FLM holds back a few characters whenever the text might be the start of a tag, until it can tell.

---

## 🔁 Use Case: A Streaming Tool-Calling Agent Loop

This loop keeps calling the model until it answers without asking for a tool. It uses `collect_stream()` from [above](#-accumulating-a-stream-correctly).

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="flm")
MODEL = "qwen3:4b"

tools = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "convert_currency",
        "description": "Convert an amount between two currencies",
        "parameters": {"type": "object",
                       "properties": {"amount": {"type": "number"},
                                      "from": {"type": "string"},
                                      "to": {"type": "string"}},
                       "required": ["amount", "from", "to"]}}},
]

def get_weather(city):
    return {"city": city, "temperature_c": 18, "sky": "cloudy"}

def convert_currency(amount, **kw):
    return {"amount": round(amount * 1.08, 2), "currency": kw["to"]}

IMPLEMENTATIONS = {"get_weather": get_weather, "convert_currency": convert_currency}

messages = [{"role": "user",
             "content": "I'm flying to Paris with 200 USD. What's the weather there, "
                        "and how many euros is that?"}]

for step in range(5):                       # never loop forever
    stream = client.chat.completions.create(
        model=MODEL, messages=messages, tools=tools, stream=True,
        extra_body={"think": False},
    )
    message, _reasoning, finish_reason, _ = collect_stream(stream)
    messages.append(message)

    if finish_reason != "tool_calls":
        print(message["content"])
        break

    for call in message["tool_calls"]:
        fn = IMPLEMENTATIONS[call["function"]["name"]]
        args = json.loads(call["function"]["arguments"])
        result = fn(**args)
        print(f"🔧 {call['function']['name']}({args}) -> {result}")
        messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(result),
        })
```

Things this loop relies on:

1. **`finish_reason == "tool_calls"`** is the signal to run tools. It's only set when the model stopped normally, so a `"length"` cut-off falls through instead of running a half-written call.
2. **The assistant message goes back with its `tool_calls`**, and each result goes back as a `tool` message with the matching `tool_call_id`. FLM rebuilds the model's native markup from these for the next prompt.
3. **`json.loads(arguments)` is safe** once the stream has ended. While streaming, `arguments` is a growing prefix of the final JSON. Don't parse it before the call is complete.

---

## 🧵 Use Case: Parallel Tool Calls

Ask for two things and a capable model calls the same tool twice. Each call has its own `index` and `id`:

```python
resp = client.chat.completions.create(
    model="qwen3:4b",
    messages=[{"role": "user", "content": "Weather in Paris and in Tokyo?"}],
    tools=tools,
)
for call in resp.choices[0].message.tool_calls or []:
    print(call.index, call.id, call.function.arguments)
# 0 call_Gce8tV… {"city": "Paris"}
# 1 call_sCOOJo… {"city": "Tokyo"}
```

Answer **every** call with its own `tool` message before the next request. To get at most one call per turn, send `parallel_tool_calls=False` (see [Structured Output & tool_choice](https://fastflowlm.com/docs/instructions/server/structured_output/#-parallel_tool_calls)).

---

## 📏 Rules Worth Knowing

- **Tools are only parsed when the request has `tools`.** Without them, any tool markup the model writes stays in `content` as plain text.
- **`tool_choice: "none"` hides the tools from the model** entirely. They're not put in the prompt, so the model answers in prose.
- **Text and calls can interleave.** A model may write a sentence, call a tool, then write more. Both parts are returned: the text pieces are joined in `content` and the calls are in `tool_calls`. When separate text pieces are joined, they're separated by a blank line (`\n\n`).
- **Whitespace at the edges is trimmed.** `content` and `reasoning_content` never start or end with blank lines. While streaming, trailing whitespace is held back until more text follows it.
- **Text after the model hands over to a tool is dropped.** Gemma4 marks the end of its turn with `<|tool_response>`, and gpt-oss with `<|call|>`. Generation stops there.
- **Only `/v1/chat/completions` does this parsing.** `/v1/completions` returns the raw text.

---

## 🩺 Troubleshooting

| Symptom | Likely cause |
|---|---|
| Tool markup like `<tool_call>` shows up in `content` | The request had no `tools`, or the model's format is `content_only` (check the `Chat format:` log line). |
| My client creates one tool call per streamed chunk | Merge deltas by `index`, as in [`collect_stream()`](#-accumulating-a-stream-correctly). |
| `json.loads(arguments)` fails | You parsed while still streaming, or `finish_reason` is `"length"`: raise `max_tokens`. |
| `reasoning_content` is empty but I asked for thinking | The model defaults to thinking off (for example Qwen3 / Qwen3.5 on the NPU or Hy-Memory), or the model doesn't reason. Pass `think: true` or a `reasoning_effort` above `"none"` on the request. |
| Long pause before the first content token | The model is thinking. Stream it and read `reasoning_content`, or turn thinking off. |
| `usage` is missing in streams | Pass `stream_options={"include_usage": True}`. |

For image-returning tools, use Chat typed `image_url`, Responses `function_call_output.output[].input_image`, or Anthropic `tool_result.content[].image` with a base64 source. Preserve the call ID (`tool_use_id` on Anthropic). See [supported packages and layouts](../openapi/#returning-an-image-from-a-tool).
