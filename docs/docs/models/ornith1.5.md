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
> - Sampling defaults follow the model card: temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5. For precise coding the card suggests temperature 0.6 and presence penalty 0.
> - Video understanding is not supported yet.

### 🧠 Thinking

Ornith-1.5 reasons by default: the reasoning goes to `reasoning_content` in server mode, the answer to `content`. Turn it off per request with `"think": false` (or `chat_template_kwargs.enable_thinking: false`), or type `/think` in `flm run` to switch it on or off. Its chat template keeps the reasoning of earlier assistant turns in the prompt, so send it back as `reasoning_content` in multi-turn conversations.

### 🛠️ Tool calls

Tool calls use the Qwen3.5 XML format; FLM returns them as OpenAI `tool_calls` with JSON `arguments` ([reasoning and tools](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/)).

---

ℹ️ Released under the [MIT License](https://huggingface.co/ornith-ai/Ornith-1.5-9B), as the base model.
