---
layout: docs
title: Flint
nav_order: 25
parent: Models
---

## 🧩 Model Card: [Flint 1.1](https://huggingface.co/RecursiveSI/flint-v1.1)

- **Type:** Text-to-Text (MoE: 39.8B parameters, about 2.5B active per token; built for coding agents)
- **Minimum FLM version:** v1.0.17 (first release that supports this model)
- **Think:** The model decides per turn (it writes `<think>…</think>` when it reasons); there is no thinking switch
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [RecursiveSI/flint-v1.1](https://huggingface.co/RecursiveSI/flint-v1.1) (Apache-2.0)
- **FLM package:** [FastFlowLM/Flint-v1.1-NPU2](https://huggingface.co/FastFlowLM/Flint-v1.1-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Flint-v1.1-NPU2))
- **Quantization:** Q4_K (importance matrix from [unsloth](https://huggingface.co/unsloth)), Q8_0 output head, BF16 embeddings
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run flint1.1:40b-a2.5b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve flint1.1:40b-a2.5b
```

> 📝 NOTE
>
> - **Memory:** the package is 23.6 GB and the model needs about 28 GB of memory in FLM at the default 32k context (more at long context: the 14 full-attention layers keep 28 KB per token, 7.3 GB at 256k). Use a system with **64 GB of RAM or more**: the NPU can only use about half of the system memory, so 32 GB machines cannot load it.
> - **Requires FastFlowLM v1.0.17 or later.**
> - Sampling defaults follow the model card: temperature 1.0, top-p 0.95, top-k 20.

### 🧠 Thinking

Flint reasons when the turn calls for it: the reasoning goes to `reasoning_content` in server mode, the answer to `content`. Its chat template has no thinking switch, so `think`, `reasoning_effort` and `chat_template_kwargs.enable_thinking` do not change what it does. Leave room for the reasoning in `max_tokens`.

### 🛠️ Tool calls

Flint writes GLM-style calls (`<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`); FLM returns them as OpenAI `tool_calls` with JSON `arguments`, also when the turn makes several calls. A turn that calls a tool ends there; send the results back as `tool` messages ([reasoning and tools](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/)).

---

ℹ️ Released under the [Apache License 2.0](https://huggingface.co/RecursiveSI/flint-v1.1/blob/main/LICENSE), as the base model.
