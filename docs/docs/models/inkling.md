---
layout: docs
title: Inkling
nav_order: 21
parent: Models
---

## 🧩 Model Card: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

- **Type:** Image-Text-to-Text (Vision, MoE: 26.4B parameters, 3.4B active; 12 middle layers run three times, about 5.4B of compute per token)
- **Minimum FLM version:** v1.0.14 (first release that supports this model)
- **Think:** Always (the model reasons before every answer; `reasoning_effort` sets how much, see below)
- **Tool Calling Support:** Yes
- **Base Model:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **FLM package:** [FastFlowLM/Inkling-2-Mini-NPU2](https://huggingface.co/FastFlowLM/Inkling-2-Mini-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Inkling-2-Mini-NPU2))
- **Quantization:** Q4_K (importance matrix from [unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)), Q8_0 output head, BF16 vision tower
- **Max Context Length:** 1M tokens (tested up to 64k)
- **Default Context Length:** 64k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run inkling-2:mini
```

> 📝 NOTE
>
> - **Memory:** the package is 17.3 GB and the model needs about 20 GB of memory in FLM (more at long context). Use a system with **64 GB of RAM or more**: the NPU can only use about half of the system memory, so 32 GB machines cannot load it.
> - **Requires FastFlowLM v1.0.14 or later.**
> - Audio input of the base model is not supported; text and images are.
> - `INKLING2_KV_FMT` (experimental; set it before `flm run` or `flm serve`) changes how host memory holds the cache of the global-attention layers: in 4,096-token pages that grow with the conversation, as BF16 (`bf16_paged`), 8 bits (`int8`, about half the memory of BF16) or 8-bit keys and 4-bit values (`q84`). The prompt's global attention then runs on the CPU instead of the NPU, and `int8` and `q84` can change the output slightly. Unset, the cache stays BF16 and is sized for the whole context.

### 🧠 Thinking

Inkling-2 always thinks first: the reasoning goes to `reasoning_content` in server mode, the answer to `content`. Leave room for both in `max_tokens`.

In server mode, `reasoning_effort` sets how long it thinks: `none`, `minimal`, `low`, `medium`, `high` (default), `xhigh`, `max`, or a number from 0 to 0.99. Turning thinking off (`think: false`, `reasoning_effort: "none"`, or `/think` in the CLI) selects effort `none`, which still thinks, briefly.

```json
{"model": "inkling-2:mini", "reasoning_effort": "low", "messages": [{"role": "user", "content": "Hi"}]}
```

### 🖼️ Images

Images are not resized: every 40 × 40 pixel cell is one image token, up to 4,096 tokens (2560 × 2560 pixels) per image; larger images are scaled down to fit. A 640 × 480 photo is 192 tokens and is encoded in about 0.3 s.

Server mode, OpenAI-compatible:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:52625/v1", api_key="flm")
img = base64.b64encode(open("photo.jpg", "rb").read()).decode()
r = client.chat.completions.create(
    model="inkling-2:mini",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Describe this image in one sentence."},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}],
    max_tokens=512)
print(r.choices[0].message.content)
```

---

## 🧩 Model Card: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with the [DFlash 2 draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`inkling-2:mini`](#-model-card-inkling-2-mini), decoded with Inco AI's DFlash 2 draft. The draft reads features of four layer visits of the main model, writes a block of 7 tokens in one pass and picks one coherent path through its top 16 candidates per position; the NPU checks all 7 in one pass with a dedicated 8-row kernel set (part of the expert matrix work runs on the CPU at the same time)
- **Speed:** 2.5x the decode speed of `inkling-2:mini` on code, 2.0x to 2.7x on math, 2.2x while reasoning, 1.2x to 1.6x on chat, tool calls and JSON, 1.1x to 1.2x after a 4k to 8k-token document; a mixed set of 71 requests took 32% less time ([benchmarks](https://fastflowlm.com/docs/benchmarks/inkling_results/#-dflash-2-draft-decode-speed))
- **Think / Tool Calling / Vision / Context:** as `inkling-2:mini` (always thinks, 64k default context)
- **Packages:** two downloads. The main weights are the `inkling-2:mini` package (`Inkling-2-Mini-NPU2`, 17.3 GB); the draft is [`Inkling-2-Mini-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Inkling-2-Mini-DFlash2-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Inkling-2-Mini-DFlash2-NPU2), 452 MB). `flm pull inkling-2-dflash2:mini` downloads whichever is missing
- **Draft:** 5 sliding-window layers (window 2048), Q4_K (norms, the dynamic convolutions and the candidate tables stay BF16); its output projection uses the 65,536 most frequent rows of the main model's output head, while the main model checks every token over the full vocabulary
- **License:** the draft and the main model are both [Apache-2.0](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
- **Minimum FLM version:** v1.0.15 (first release that supports this tag)

▶️ Run with FastFlowLM in PowerShell:

```shell
flm run inkling-2-dflash2:mini
```

▶️ Serve with FastFlowLM in PowerShell:

```shell
flm serve inkling-2-dflash2:mini
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run inkling-2-dflash2:mini
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function after a short reasoning, decoding at about 25 to 30 tokens/s on a Ryzen AI MAX in the Performance power mode (`inkling-2:mini`: about 12).

📝 **Note:**

- **Requires FastFlowLM v1.0.15 or later.** Memory: about 1.5 GB more than `inkling-2:mini` (the draft, its caches and the 8-row kernels); a system with 64 GB of RAM or more, as for `inkling-2:mini`.
- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own. Speculation runs in the reasoning as well as in the answer and stays on for every request: on text the draft cannot predict, the gain approaches zero.
- Sampling, penalties, `tool_choice` and `response_format` work as on `inkling-2:mini`: every checked position is chosen by the same sampler, penalties and grammar as plain decoding, and a drafted token is kept only when that choice equals it. A greedy request with none of these compares drafted tokens with the model's top token.
- Greedy output can differ from `inkling-2:mini` at near-ties: the NPU checks 8 positions in one pass, which rounds a little differently from decoding one token at a time, so where the two most likely tokens are within a few bf16 rounding steps of each other the texts can take different, equally likely, paths (most often inside the reasoning).
- `FLM_DFLASH=0` in the environment does not load the draft, and `FLM_DISABLE_SPECULATION=1` loads it but decodes one token at a time; either way the tag answers exactly like `inkling-2:mini`.
- Part of each check runs on the CPU, so heavy foreign CPU load while decoding slows it; the server prints a warning when the check is much slower than expected. The speeds above are in the NPU's Performance power mode (`xrt-smi configure --pmode performance`, needs root on Linux); FLM does not change the power mode.
- By default, speculative decoding needs the XRT runtime: under HRX the tag decodes one token at a time, like `inkling-2:mini`, and says so in a warning. `INKLING2_DFLASH_HOST_VERIFY=1` (experimental, not benchmarked) loads the draft under HRX too: the draft runs on the NPU and each block of 8 tokens is checked on the CPU.
- The draft sees the last 2048 tokens of the conversation, so the gain shrinks after a long document.
- `flm remove inkling-2-dflash2:mini` removes only the draft package; `inkling-2:mini` stays installed.
