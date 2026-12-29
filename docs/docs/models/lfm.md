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

## 🧩 Model Card: [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B)

- **Type:** Text-to-Text
- **Think:** Yes (always on: the chat template opens every reply with `<think>`)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B)
- **Quantization:** Q4_0, with a Q4_1 output layer; FLM converts both to Q4_K when it loads the model, and decode and prefill share that one copy
- **Max Context Length:** 32k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Sampling defaults:** `temperature` 0.1, `top_k` 50, `repetition_penalty` 1.1, no `top_p` or `min_p` cut; a request's own fields override them
- **NPU:** AIE2P (XDNA2)
- **FastFlowLM:** 1.0.18 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run lfm2.5-tk:2.6b
```

💡 Quick test: ask `What is 17 * 23?`. The reply shows the model's thinking first and ends with 391.

ℹ️ Released under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/main/LICENSE) (commercial use is limited by company revenue: check it before deploying).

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

ℹ️ Released under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) (commercial use is limited by company revenue: check it before deploying).

---

## 🧩 Model Card: [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) with a DSpark draft

- **Type:** Text-to-Text, with speculative decoding
- **What it is:** the same model as [`lfm3:1.7b`](#-model-card-liquidailfm3-17b), decoded with the [rasyosef/LFM3-1.7B-DSpark](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark) draft. The draft (4 layers, reading features of the main model's layers 3, 11, 19 and 23) proposes up to 7 tokens per step; the NPU checks them in one 8-row pass, and every token kept is the main model's choice
- **Speed:** 2.0x the decode speed of `lfm3:1.7b` on average over five thinking-mode prompts (84.6 against 42.3 tokens per second), from 1.2x to 2.8x per prompt (math and step-by-step answers gain most, open chat least; [benchmarks](https://fastflowlm.com/docs/benchmarks/lfm3_results/))
- **Think / Tool Calling / Prefix cache:** as `lfm3:1.7b`
- **Packages:** two downloads. The main weights are the `lfm3:1.7b` package (`LFM3-1.7B-NPU2`); the draft is [`LFM3-1.7B-DSpark-NPU2`](https://huggingface.co/FastFlowLM/LFM3-1.7B-DSpark-NPU2) (230 MiB). `flm pull lfm3-dspark:1.7b` downloads whichever is missing
- **Draft:** Q4_K, run on the NPU; about 2.0 GiB in total with the main model
- **Max Context Length:** 32k tokens, as `lfm3:1.7b`
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** 1.0.16 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run lfm3-dspark:1.7b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve lfm3-dspark:1.7b
```

📝 **Note:**

- Speculation runs within the first 16,384 tokens of the conversation; beyond that the model decodes one token at a time.
- When the draft is accepted too rarely to pay for a step, the model decodes one token at a time, based on measured step times. Short replies with a long uncached draft prefix and requests for token logprobs also decode one token at a time.
- Greedy output can differ from `lfm3:1.7b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time.
- Host tap buffers add 16 KiB per token (up to 256 MiB at the 16,384-token window), and prefix-cache snapshots grow from about 22 KiB to about 38 KiB per row, so fewer turns fit in the same cache budget.
- `FLM_DISABLE_SPECULATION=1` in the environment decodes without the draft: the tag then behaves like `lfm3:1.7b`.

ℹ️ The draft is released under Apache-2.0; the main model under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE).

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
- **Availability:** developer build against corelib 0.340.0 — see [Phi-4 on the core backend](phi.md)

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run lfm2.5-core:2.6b
```

ℹ️ Released under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-2.6B/blob/main/LICENSE) (commercial use is limited by company revenue: check it before deploying).
