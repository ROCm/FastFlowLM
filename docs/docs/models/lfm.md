---
layout: docs
title: LFM
nav_order: 9
parent: Models
---

## 🧩 Model Card: [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B)
- **Quantization:** Q4_0
- **Max Context Length:** 32k tokens 
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run lfm2:1.2b
```

---

## 🧩 Model Card: [LiquidAI/LFM2-2.6B](https://huggingface.co/LiquidAI/LFM2-2.6B)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LiquidAI/LFM2-2.6B](https://huggingface.co/LiquidAI/LFM2-2.6B)
- **Quantization:** Q4_0
- **Max Context Length:** 32k tokens 
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run lfm2:2.6b
```

---

## 🧩 Model Card: [LiquidAI/LFM2-2.6B-Transcript](https://huggingface.co/LiquidAI/LFM2-2.6B-Transcript)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LiquidAI/LFM2-2.6B-Transcript](https://huggingface.co/LiquidAI/LFM2-2.6B-Transcript)
- **Quantization:** Q4_0
- **Max Context Length:** 32k tokens 
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run lfm2-trans:2.6b
```

⚠️ This model is intended for single-turn conversations with a specific format, described [here](https://huggingface.co/LiquidAI/LFM2-2.6B-Transcript).

---

## 🧩 Model Card: [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
- **Quantization:** Q4_0
- **Max Context Length:** 32k tokens 
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run lfm2.5-it:1.2b
```

---

## 🧩 Model Card: [LiquidAI/LFM2.5-1.2B-Thinking](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking)

- **Type:** Text-to-Text
- **Think:** Yes
- **Tool Calling Support:** No
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LiquidAI/LFM2.5-1.2B-Thinking](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking)
- **Quantization:** Q4_0
- **Max Context Length:** 32k tokens 
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run lfm2.5-tk:1.2b
```

---

---

## 🧩 Model Card: [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)

- **Type:** Text-to-Text
- **Think:** Yes (on by default, toggleable)
- **Tool Calling Support:** Yes
- **Base Model:** [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)
- **Quantization:** Q4_0 (the vendor's quantization-aware-distilled build)
- **Max Context Length:** 32k tokens 
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **FastFlowLM:** 1.0.11 or later

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run lfm3:1.7b
```

With the DSpark draft package and kernels installed, select the speculative variant.

```powershell
flm run lfm3-dspark:1.7b
```

The DSpark tag shares the base model's weights and tokenizer (~2.0 GiB total
footprint with the draft weights). It uses eight-row verification within the
first 16,384 tokens and single-token decoding beyond that window. Host tap
buffers add 16 KiB per token (up to 256 MiB at the 16,384-token window), and
prefix-cache snapshots grow from ~22 KiB to ~38 KiB per row so fewer turns fit
in the same cache budget. Short replies with a long uncached draft prefix and
requests for token logprobs also use single-token decoding. Set
`FLM_DISABLE_SPECULATION=1` to compare with single-token decoding on the same tag.

ℹ️ Released under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) (commercial use is limited by company revenue: check it before deploying).

---

## 🧪 Model Card: [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) on the core backend (developer preview)

- **Tag:** `lfm2.5-core:2.6b` — on an AIE4 (`dev04`) NPU, through ryzenai-corelib's `lfm2` model
- **Type:** Text-to-Text
- **Think:** Yes (always on: the chat template opens every reply with `<think>`)
- **Tool Calling Support:** No
- **Prefix cache (server mode):** No
- **Base Model:** [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B)
- **Quantization:** AMD `Q4_G32` GGUF ([amd/LFM2.5-2.6B-Q4_G32-GGUF](https://huggingface.co/amd/LFM2.5-2.6B-Q4_G32-GGUF), a private repository: `flm pull` needs a Hugging Face token that can read it)
- **Max Context Length:** 128k tokens (131072)
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **Sampling defaults:** LiquidAI's for this model: `temperature` 0.1, `top_k` 50, `repetition_penalty` 1.1, no `top_p` or `min_p` cut; a request's own fields override them
- **Availability:** developer build against corelib 0.232.0 — see [Phi-4 on the core backend](phi.md)

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run lfm2.5-core:2.6b
```

ℹ️ Released under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/main/LICENSE) (commercial use is limited by company revenue: check it before deploying).
