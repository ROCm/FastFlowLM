---
layout: docs
title: Stateless Responses
parent: Local Server (Server Mode)
---

# Stateless Responses

`POST /v1/responses` generates a turn with the same local model as Chat
Completions. The client owns the history and executes any functions. FLM does
not store a response for later retrieval, even when the request says `store: true`.

| Field | What FLM does |
|---|---|
| `model`, `input` | Supply a local chat model and either a string or a nonempty array of ordered messages, reasoning items, function calls and results. Qwen3.5 vision models accept inline `input_image` parts in user messages and `function_call_output.output` arrays on OGA/HIP or NPU. Audio, file and item-ID references are not supported. |
| `instructions` | Prepend a system message for this request. Resend it on the next turn if it should still apply. |
| `tools` | Accept only flat `{"type":"function","name":...}` declarations. Any other type, even in a mixed list, rejects the whole request with HTTP 400 and `error.param` such as `tools[1].type`. A client function may have any supported function name, including `web_search`. |
| `tool_choice`, `parallel_tool_calls` | Use the same constraints as [Chat Completions](../structured_output/). A named choice has the form `{"type":"function","name":"read"}`. |
| `max_output_tokens`, `temperature`, `top_p` | Pass the output budget and sampling settings to the chat engine. |
| `reasoning.effort` | Pass the effort to the model. Support and accepted levels depend on the [model](../reasoning_and_tools/). The client can resend reasoning items as part of `input`; the chat core removes past reasoning before rendering the next prompt. Encrypted reasoning is rejected. |
| `text.format` | `text`, `json_object`, or `json_schema`. For `json_schema`, put `name` and `schema` directly in `format`. Model and schema limits match Chat Completions. |
| `stream` | `false` returns one `response` object. `true` returns named SSE events, not `chat.completion.chunk` objects. |
| `store` | Accept either boolean; always report `store: false`. There is no GET or DELETE by response ID. |
| `previous_response_id`, `conversation`, `background` | HTTP 400 naming the field when it asks for stored state: a non-null ID or conversation, or `background: true`. `null` and `background: false` are accepted. |
| `truncation`, `top_logprobs`, `max_tool_calls`, `prompt` | HTTP 400 naming the field, unless it has its default value: `truncation: "disabled"`, `top_logprobs: 0`, or `null`. |

A `null` value means the field was not sent, for every optional field.
Any other request field is accepted and ignored, including those clients send
by default: `include`, `metadata`, `user`, `safety_identifier`,
`prompt_cache_key`, `prompt_cache_retention`, `service_tier` and
`stream_options`. Inside the objects above, `reasoning.summary` and
`text.verbosity` are ignored too; reasoning text is returned as summary text
whenever the model produces it.

The `output` array can contain assistant text (`message`), model reasoning
(`reasoning` summary text), and `function_call` items. The stream identifies
each item by `output_index` and item ID. Check the terminal status before
using the output: `completed`, `incomplete` with `reason: "max_output_tokens"`,
or `failed` with an error. A partial function call stays in the terminal snapshot
with `status: "incomplete"`; it does not receive a callable `done` event.
Errors before streaming use an HTTP error response.
Usage counts include reasoning in output tokens; a separate reasoning-token
count is not measured and is reported as zero.

## Continue after a function call

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:52625/v1", api_key="local")
history = [{"role": "user", "content": "Read the counter and tell me its value."}]
tools = [{"type": "function", "name": "read_counter",
          "parameters": {"type": "object", "properties": {}, "required": []}}]
first = client.responses.create(model="qwen3:4b", input=history, tools=tools,
                                tool_choice={"type": "function", "name": "read_counter"})
assert first.status == "completed"
history.extend(item.model_dump(exclude_none=True) for item in first.output)
for call in first.output:
    if call.type == "function_call" and call.name == "read_counter":
        history.append({"type": "function_call_output", "call_id": call.call_id,
                        "output": "42"})  # The client reads its own counter here.
answer = client.responses.create(model="qwen3:4b", input=history)
print(answer.output_text)
```

On Qwen3.5 vision models, a function may return an inline image. Keep the matching `call_id` in the history and put the image in the output array:

```json
{"model":"qwen3.5-oga-hipep:9b","input":[{"role":"user","content":"What color is the image?"},{"type":"function_call","call_id":"call_image_1","name":"read_image","arguments":"{}"},{"type":"function_call_output","call_id":"call_image_1","output":[{"type":"input_image","image_url":"data:image/png;base64,..."}]}]}
```

The same model accepts `input_image` in a user message's content array. Images must be inline PNG, JPEG, WebP or GIF data URLs or bare base64; animated GIFs use only the first frame. Remote URLs are rejected. Invalid output images return HTTP 400 with `error.param` pointing to the original `input[n].output[m].image_url` field. Tool images on model implementations without verified tool image support are rejected. FLM does not yet preserve arbitrary interleaved image/text order within one message; Qwen3.5 renders the images before text.

Set a Responses client's base URL to the server's `/v1`. For Pi, select the
`openai-responses` provider API. For Codex, use a Responses provider and turn
off web search and multi-agent namespaces if the client version offers them
(`web_search="disabled"` and `features.multi_agent=false`). The request itself
must declare only functions; asking the model not to search does not remove a
tool declaration. FLM does not run hosted tools, remote MCP services, or background jobs.
