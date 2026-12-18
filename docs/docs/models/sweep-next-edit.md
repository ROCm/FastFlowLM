---
layout: docs
title: Sweep Next-Edit
nav_order: 25
parent: Models
---

## 🧩 Model Card: [Sweep Next-Edit 1.5B](https://huggingface.co/sweepai/sweep-next-edit-1.5B)

- **Type:** Code completion (predicts the next edit of the file you are working on)
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes; a new request that shares the start of an earlier prompt (the same context files and diffs) only computes the new part
- **Base Model:** [sweepai/sweep-next-edit-1.5B](https://huggingface.co/sweepai/sweep-next-edit-1.5B) (Apache-2.0), fine-tuned from Qwen2.5-Coder
- **Quantization:** Q8_0 (the original release's Q8_0 weights)
- **Package:** [FastFlowLM/Sweep-Next-Edit-1.5B-NPU2](https://huggingface.co/FastFlowLM/Sweep-Next-Edit-1.5B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Sweep-Next-Edit-1.5B-NPU2))
- **Max Context Length:** 8k tokens (prompt and reply together)
- **Default Context Length:** 8k tokens
- **Requires:** FLM v1.0.17 or later, XDNA2 NPU

The model is not a chat model. It reads one prompt in its own format (some context files, your recent edits as
diffs, and the file as it was and as it is now) and writes the file as it expects it to look after your next edit.
Each request stands alone (single turn). Replies are greedy (temperature 0) unless the request sets another
temperature, and stop at `<|file_sep|>` or `<|endoftext|>`.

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

---
