---
layout: docs
title: Ornith
nav_order: 26
parent: Models
---

## 🧩 Model Card: [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B)

- **Type:** Image-Text-to-Text (9B dense, built for coding agents; the Qwen3.5-9B architecture, trained further by Ornith AI)
- **Minimum FLM version:** v1.0.17 (first release that supports this model)
- **Think:** Toggleable (on by default)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) (MIT)
- **FLM package:** [FastFlowLM/Ornith-1.5-9B-NPU2](https://huggingface.co/FastFlowLM/Ornith-1.5-9B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Ornith-1.5-9B-NPU2))
- **Quantization:** Q4_K (importance matrix from [bartowski](https://huggingface.co/bartowski)), Q8_0 output head (re-packed to Q4_K when loaded on the NPU), BF16 embeddings
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run ornith1.5:9b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve ornith1.5:9b
```

Images are resized like Qwen3.5's: `-r` / `--img-pre-resize` sets the image height (default 2 = 720 px; see [Qwen3.5-9B](https://fastflowlm.com/docs/models/qwen/)).

> 📝 NOTE
>
> - **Requires FastFlowLM v1.0.17 or later.**
> - It runs on the Qwen3.5-9B NPU kernels, so speed matches `qwen3.5:9b` ([benchmarks](https://fastflowlm.com/docs/benchmarks/ornith1.5_results/)).
> - Sampling defaults are those of `qwen3.5:9b`, whose loader it shares: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5. The model card recommends temperature 1.0, top-p 0.95, top-k 20 and presence penalty 1.5 for general tasks, and temperature 0.6 with presence penalty 0 for precise coding; send these in the request to use them.
> - Video understanding is not supported yet.

### 🧠 Thinking

Ornith-1.5 reasons by default: the reasoning goes to `reasoning_content` in server mode, the answer to `content`. Turn it off per request with `"think": false` (or `chat_template_kwargs.enable_thinking: false`), or type `/think` in `flm run` to switch it on or off. Its chat template keeps the reasoning of earlier assistant turns in the prompt, so send it back as `reasoning_content` in multi-turn conversations.

### 🛠️ Tool calls

Tool calls use the Qwen3.5 XML format; FLM returns them as OpenAI `tool_calls` with JSON `arguments` ([reasoning and tools](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/)).

---

## 🧩 Model Card: [Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) with the [DFlash draft](https://huggingface.co/ornith-ai/Ornith-1.5-9B-DFlash)

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`ornith1.5:9b`](#-model-card-ornith-15-9b), decoded with Ornith AI's DFlash draft. The draft reads features of eight layers of the main model and writes a block of 7 tokens in one pass; the NPU checks all 7 (and the last token) in one 8-row pass
- **Speed:** 1.8x the decode speed of `ornith1.5:9b` over 72 mixed prompts (19.3 against 10.6 tokens per second), from 3.4x on tool calls to 1.1x on Chinese / Japanese / Korean text ([benchmarks](https://fastflowlm.com/docs/benchmarks/ornith1.5_results/))
- **Think / Tool Calling / Vision / Prefix cache:** as `ornith1.5:9b`
- **Packages:** two downloads. The main weights are the `ornith1.5:9b` package (`Ornith-1.5-9B-NPU2`); the draft is [`Ornith-1.5-9B-DFlash-NPU2`](https://huggingface.co/FastFlowLM/Ornith-1.5-9B-DFlash-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Ornith-1.5-9B-DFlash-NPU2), 713 MiB). `flm pull ornith1.5-dflash:9b` downloads whichever is missing
- **Draft:** 6 layers, Q4_K, a 64k-token output vocabulary (the main model still checks every token over the full vocabulary)
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **License:** the draft is [MIT](https://huggingface.co/ornith-ai/Ornith-1.5-9B-DFlash), as the main model
- **FastFlowLM:** 1.0.17 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run ornith1.5-dflash:9b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve ornith1.5-dflash:9b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run ornith1.5-dflash:9b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function with a docstring, decoding about 2.5x faster than with `ornith1.5:9b` (most of the draft is accepted on code).

📝 **Note:**

- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own (1 to 8 tokens per step). Sampling, penalties and `tool_choice` / `response_format` grammars apply to every checked position exactly as in plain decoding, so the reply follows the request as without speculation. The model's default sampler (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5) accepts a few fewer drafts than greedy requests: 18.4 tokens/s over the benchmark set (1.73×) against 19.3 (1.82×).
- Greedy output can differ from `ornith1.5:9b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time. Teacher-forced on the FLM accuracy set, against the BF16 model the tag scores mean KL 0.052 and top-1 94.4% (`ornith1.5:9b`: 0.054, 94.3%); against `ornith1.5:9b` itself mean KL 0.003, top-1 99.3%.
- Speculation is only worth it when the draft is right often enough. After 8 steps of a reply with fewer than about 1.5 tokens per step (a higher bar at long context), the engine decodes the rest of that reply one token at a time. Creative writing and CJK text end up at about 1.2x and 1.1x of `ornith1.5:9b`.
- Long context gains less. A step checks its 8 positions against the whole context, so the bar rises with the context, and past about 16k tokens of context the tag decodes one token at a time, at the speed of `ornith1.5:9b`. The draft also sees only the last 2048 tokens of the conversation in each of its layers (the upstream draft: 4096, and one layer sees everything), which lowers its acceptance on long documents (1.25x on 2-6k-token documents).
- After a saved prompt is reused (server mode prefix cache), the draft starts without the reused part and fills up again from the tokens that follow, so the first steps accept less.
- `FLM_DISABLE_SPECULATION=1` in the environment loads the draft but decodes one token at a time: the tag then answers exactly like `ornith1.5:9b`.
- Part of each step runs on the CPU, so heavy foreign CPU load slows decoding. Speculative decoding needs the XRT runtime; under HRX the tag decodes one token at a time.
- `flm remove ornith1.5-dflash:9b` removes only the draft package; `ornith1.5:9b` stays installed.

---

ℹ️ Released under the [MIT License](https://huggingface.co/ornith-ai/Ornith-1.5-9B), as the base model.
