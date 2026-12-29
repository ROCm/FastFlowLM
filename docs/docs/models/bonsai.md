---
layout: docs
title: Bonsai
nav_order: 25
parent: Models
---

## 🧩 Model Card: [prism-ml/Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf)

- **Type:** Text-to-Text
- **What it is:** PrismML's Bonsai-8B, the Qwen3-8B architecture with every weight in 1 bit (embeddings, attention, MLP and output head); unlike `qwen3:8b` (Q4_1), it does not think
- **Think:** No (the chat template always turns thinking off)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** No
- **Base Model:** [prism-ml/Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf) (Q1_0 GGUF, converted as is; unpacked weights: [prism-ml/Bonsai-8B-unpacked](https://huggingface.co/prism-ml/Bonsai-8B-unpacked)) (Apache-2.0)
- **Quantization:** Q1_0 (1 sign bit per weight and one FP16 scale per 128 weights, 1.125 bits per weight), the same weights as the upstream GGUF
- **Package:** [FastFlowLM/Bonsai-8B-NPU2](https://huggingface.co/FastFlowLM/Bonsai-8B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Bonsai-8B-NPU2)), 1.17 GB
- **Max Context Length:** 64k tokens
- **Default Context Length:** 16k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Requires:** FLM v1.0.17 or later, XDNA2 NPU

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run bonsai:8b
```

Server mode, OpenAI-compatible:

```powershell
flm serve bonsai:8b
```

> 📝 NOTE
>
> - **Memory:** the model needs about 6 GB of memory in FLM at the default context length.
> - Default sampling (from the upstream generation config): temperature 0.5, top-k 20, top-p 0.85.
> - **Long prompts:** prompts up to 16k tokens (the default context) run fully on the NPU. Past 16k tokens, the attention for the extra tokens runs on the CPU in this release, so a ~20k-token prompt takes several minutes before the first token.

---

## 🧩 Model Card: [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)

- **Type:** Text-to-Text
- **What it is:** PrismML's Ternary Bonsai 2.5 27B (`bonsai2.5:27b`), a 27B hybrid DeltaNet + GQA model (64 layers, Qwen3.5-27B architecture) with native 2-bit ternary weights (`PQ2_0`) and Walsh-Hadamard rotations
- **Think:** Toggleable (`--think` / `enable_thinking`, default off; supports reasoning effort `low`, `medium`, `high`/`xhigh`)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes
- **Base Model:** [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (`Ternary-Bonsai-2.5-27B-PQ2_0.gguf`, Apache-2.0)
- **Quantization:** PQ2_0 (native 2-bit ternary weights with Walsh-Hadamard rotations, lossless conversion from the upstream GGUF)
- **Package:** [FastFlowLM/Bonsai-2.5-27B-NPU2](https://huggingface.co/FastFlowLM/Bonsai-2.5-27B-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Bonsai-2.5-27B-NPU2)), 6.78 GB
- **Max Context Length:** 64k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Requires:** FLM v1.0.18 or later, XDNA2 NPU

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run bonsai2.5:27b
```

Server mode, OpenAI-compatible:

```powershell
flm serve bonsai2.5:27b
```

> 📝 NOTE
>
> - **Memory:** the full 27B dense model needs about 9.4 GB of memory in FLM at the default 32k context length.
> - Default sampling: temperature 0.7, top-k 20, top-p 0.8.

---
