---
layout: docs
title: Sweep Next-Edit
nav_order: 25
parent: Models
---

## 🧩 Model Card: [Sweep Next-Edit 1.5B](https://huggingface.co/sweepai/sweep-next-edit-1.5B)

- **Tag:** `sweep-next-edit:1.5b` (a smaller [0.5B](#-model-card-sweep-next-edit-05b) is `sweep-next-edit:0.5b`)
- **Type:** Code completion (predicts the next edit of the file you are working on)
- **Think:** No
- **Tool Calling Support:** No
- **Speculative decoding:** Yes, for greedy requests (FLM v1.0.18 or later); the reply is the same as without it, see [below](#speculative-decoding)
- **Prefix cache (server mode):** Yes, on `POST /v1/chat/completions` (the prompt as the only user message): a new request that shares the start of an earlier prompt (the same context files and diffs) only computes the new part. `POST /v1/completions` does not use it, and a request there empties it
- **Base Model:** [sweepai/sweep-next-edit-1.5B](https://huggingface.co/sweepai/sweep-next-edit-1.5B) (Apache-2.0), fine-tuned from Qwen2.5-Coder
- **Quantization:** Q8_0 (the original release's Q8_0 weights)
- **Package:** [FastFlowLM/Sweep-Next-Edit-1.5B-NPU2](https://huggingface.co/FastFlowLM/Sweep-Next-Edit-1.5B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Sweep-Next-Edit-1.5B-NPU2))
- **Max Context Length:** 8k tokens (prompt and reply together)
- **Default Context Length:** 8k tokens
- **Requires:** FLM v1.0.17 or later, XDNA2 NPU

The model is not a chat model. It reads one prompt in its own format (some context files, your recent edits as
diffs, and the file as it was and as it is now) and writes the file as it expects it to look after your next edit.
Each request stands alone (single turn). Replies are greedy (`top_k` 1, temperature 0) unless the request sets both
another `top_k` and a temperature above 0, and stop at `<|file_sep|>` or `<|endoftext|>`.

### Prompt format

Every block starts with `<|file_sep|>` and its name, on its own line. The prompt ends with the name of the
`updated/` block that the model is to write:

```text
<|file_sep|>utils.py
...a context file...
<|file_sep|>greet.py.diff
original:
...code before a recent edit...
updated:
...the same code after it...
<|file_sep|>original/greet.py
...the file before the current edit started...
<|file_sep|>current/greet.py
...the file now...
<|file_sep|>updated/greet.py
```

`run_model.py` in the [original model's repository](https://huggingface.co/sweepai/sweep-next-edit-1.5B) builds
this prompt. Send it as it is: FLM adds nothing around it.

### Server Mode

```shell
flm serve sweep-next-edit:1.5b
```

Send the prompt to `POST /v1/completions`, or as the only user message to `POST /v1/chat/completions`:

```bash
curl http://localhost:52625/v1/completions -H "Content-Type: application/json" -d '{
  "model": "sweep-next-edit:1.5b",
  "prompt": "<|file_sep|>utils.py\ndef get_time_of_day():\n    from datetime import datetime\n    hour = datetime.now().hour\n    if hour < 12:\n        return \"morning\"\n    elif hour < 18:\n        return \"afternoon\"\n    else:\n        return \"evening\"\n\n<|file_sep|>greet.py.diff\noriginal:\ndef greet():\n    print(\"Hello!\")\nupdated:\ndef greet(name):\n    print(f\"Hello, {name}!\")\n<|file_sep|>original/greet.py\ndef greet(name):\n    print(f\"Hello, {name}!\")\n\ngreet(\"Alice\")\n<|file_sep|>current/greet.py\nfrom utils import get_time_of_day\n\ndef greet(name):\n    print(f\"Hello, {name}!\")\n\ngreet(\"Alice\")\n<|file_sep|>updated/greet.py",
  "max_tokens": 512
}'
```

> In PowerShell, call `curl.exe` explicitly (`curl` is an alias for `Invoke-WebRequest`).

The reply is the updated file:

```python
from utils import get_time_of_day

def greet(name):
    time_of_day = get_time_of_day()
    print(f"Hello, {name}! Good {time_of_day}.")

greet("Alice")
```

An editor plugin compares this text with the current file and shows the difference as the suggested edit.

### Speculative decoding

A next-edit reply repeats most of the current file. From FLM v1.0.18, greedy requests use this: FLM guesses up to 8
next tokens from the text that followed the same few tokens earlier in the prompt, and checks all of them in one NPU
pass. It keeps the guesses that greedy decoding would have produced and decodes on from the first one it would not,
so the reply is the same, token for token, only faster (about 3x on typical next-edit prompts, see the
[benchmarks](/docs/benchmarks/sweep-next-edit_results/)). Where the guesses are poor (new code), FLM decodes one token
at a time as before.

- It applies to greedy requests only (`top_k` 1, the default; a temperature alone keeps a request greedy). Requests
  with another `top_k`, a repetition, frequency or presence penalty, logprobs or a response format decode one token
  at a time, and so does every request on an HRX build or with `--preemption`.
- The check pass keeps a second copy of the layer weights in memory (1.5B about +1.5 GB, 0.5B about +0.6 GB).
- `FLM_DISABLE_SPECULATION=1` in the environment turns it off.

## 🧩 Model Card: [Sweep Next-Edit 0.5B](https://huggingface.co/sweepai/sweep-next-edit-0.5B)

- **Tag:** `sweep-next-edit:0.5b`
- **Type:** Code completion (predicts the next edit of the file you are working on)
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, as for the 1.5B
- **Speculative decoding:** Yes, as for the 1.5B
- **Base Model:** [sweepai/sweep-next-edit-0.5B](https://huggingface.co/sweepai/sweep-next-edit-0.5B) (Apache-2.0), fine-tuned from Qwen2.5-Coder
- **Quantization:** Q8_0 (the original release's Q8_0 weights)
- **Package:** [FastFlowLM/Sweep-Next-Edit-0.5B-NPU2](https://huggingface.co/FastFlowLM/Sweep-Next-Edit-0.5B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Sweep-Next-Edit-0.5B-NPU2)), 956 MB download (1.5B: 1.66 GB)
- **Memory footprint:** about 2.6 GiB (1.5B: about 5.5 GiB); 0.6 GiB (1.5B: 1.5 GiB) of it is the speculative check pass
- **Max Context Length:** 8k tokens (prompt and reply together)
- **Default Context Length:** 8k tokens
- **Requires:** FLM v1.0.17 or later, XDNA2 NPU

The prompt format, the server use and the reply are the same as for the 1.5B: send the same prompt with
`"model": "sweep-next-edit:0.5b"`, or start the server with `flm serve sweep-next-edit:0.5b`. The 0.5B decodes about
twice as fast as the 1.5B (see the [benchmarks](/docs/benchmarks/sweep-next-edit_results/)). Its suggestions are
those of a smaller model: on the example above it returns the current file unchanged (the original weights do the
same).

What differs from the 1.5B inside FLM:

- The 0.5B (hidden size 896, 14 query heads, head size 64) runs on the 1.5B's NPU kernel code, which needs other
  shapes. The package zero-pads it to those shapes (hidden size 1024, 16 query heads, the extra heads empty), which
  leaves the results unchanged. The package (956 MB) is larger than the original GGUF (531 MB) because of this padding and because it
  keeps the token embedding in bf16 next to the Q8_0 output layer.
- Its attention scores (Q.K) are computed exactly: bf16 inputs with fp32 scores, in decoding and in a prefill
  attention kernel of its own (head size 64), because the model's first layer has a few very large query and key
  values that a shared-exponent format would round away.
- It uses the full Qwen2.5 vocabulary (151,936 tokens; the 1.5B has a reduced 43,839-token vocabulary).

---
