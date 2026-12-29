---
layout: docs
title: Gemma
nav_order: 4
parent: Models
---

## 🧩 Model Card: [gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** No  
- **Prefix cache (server mode):** Yes; Gemma 3 puts the system prompt in the first user turn, so each conversation reuses its own earlier turns (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it)
- **Quantization:** Q4_1
- **Max Context Length:** 32k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma3:1b
```

---

## 🧩 Model Card: [gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)

- **Type:** Image-Text-to-Text
- **Think:** No
- **Tool Calling Support:** No  
- **Prefix cache (server mode):** Yes; Gemma 3 puts the system prompt in the first user turn, so each conversation reuses its own earlier turns (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it)
- **Quantization:** Q4_1
- **Max Context Length:** 128k tokens  
- **Default Context Length:** 64k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma3:4b
```

📝 **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

---

## 🧩 Model Card: [gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)

- **Type:** Any-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes for text prompts; a prompt with a picture or audio keeps the older single-checkpoint reuse (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- **Quantization:** Q4_1
- **Max Context Length:** 128k tokens  
- **Host memory:** the token embeddings and the per-layer embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being copied into RAM. This saves about 2.9 GiB of RAM (private memory right after loading: about 3.2 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes a little longer to start (about 0.2 s for 4k tokens on an NVMe drive). On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model.
- **Prefill speed:** starting in FastFlowLM v1.0.18, text prefill runs the 15 non-skip layers on a single-context block-float Q4_1 + 4-KV-shim attention engine (`gemma4e_prefill.switches`, `mm_acc16_q41.xclbin`) and the 20 KV-shared layers as a single decode step on the last token. On Strix Point (Ryzen AI 9 HX 370), 2k-token prefill is **4.6x faster** than v1.0.17 (`9,499 tok/s` in `flm bench`, `11,676 tok/s` / `175 ms` TTFT on exact 2,048-token `/api/chat`). Nothing changes in the model files or quantization.
- **Decode speed:** starting in FastFlowLM v1.0.18, the KV cache of the global attention layers is kept in 8-bit block floating point (about half the memory of bf16), so decoding slows down less as the context grows: 23.7 tok/s at 16k and 21.8 tok/s at 32k in `flm bench`, against 15.4 and 11.2 with the bf16 cache (see the [Gemma 4 benchmarks](https://fastflowlm.com/docs/benchmarks/gemma4_results/)). The model files are unchanged.
- **Default Context Length:** 64k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma4-it:e2b
```

🖼️ **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

🗣️ **Note:** In CLI mode, attach an audio with:

```shell
/input "file/to/audio.mp3" summarize this audio.
```

📝 **Note:** 

- In server mode, Gemma 4 supports multimodal input with text, images, and audio. See the [OpenAI API multimodal example](https://fastflowlm.com/docs/instructions/server/openapi/#%EF%B8%8F-example-multi-modal-input). 

- Change the visual token budget for images with the `image-max-tokens` parameter for different tasks. For more details, see the [Open WebUI custom parameters example](https://fastflowlm.com/docs/instructions/server/webui/#%EF%B8%8F-example-add-flm-custom-parameters).

---

## 🧩 Model Card: [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)

- **Type:** Any-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes for text prompts; a prompt with a picture or audio keeps the older single-checkpoint reuse (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
- **Quantization:** Q4_1
- **Max Context Length:** 128k tokens  
- **Host memory:** the token embeddings and the per-layer embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being copied into RAM. This saves about 3.7 GiB of RAM (private memory right after loading: about 3.9 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes a little longer to start (about 0.2 s for 4k tokens on an NVMe drive). On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model.
- **Prefill speed:** the 18 layers that only reuse other layers' KV caches run as a single decode step on the last token. Starting in FastFlowLM v1.0.18, text prefill runs the other 24 layers on a single-context block-float Q4_1 + 32-core attention engine (`gemma4e_prefill.switches`, `mm_acc16s.xclbin`; before, their projections ran on `dequant_mm_bfp.xclbin`). On Strix Halo (Ryzen AI MAX+ PRO 395), 2k-token prefill is **3.2x faster** than v1.0.17 (`3,922 tok/s` in `flm bench`, `4,794 tok/s` / `427 ms` TTFT on exact 2,048-token `/api/chat`). Nothing changes in the model files or the quantization.
- **Decode speed:** starting in FastFlowLM v1.0.18, the KV cache of the global attention layers is kept in 8-bit block floating point (about half the memory of bf16; about 0.95 GB less at a 64k context), so decoding slows down less as the context grows: with a 64k context on a Ryzen AI MAX+ 395, 1.5x faster at 32k and 1.8x faster at 64k. The model files are unchanged.
- **Default Context Length:** 64k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Faster decoding:** [`gemma4-mtp:e4b`](../gemma4-mtp/) (and single-turn [`gemma4e-mtp-flash:e4b`](../gemma4-mtp/#-model-card-gemma-4-e4b-it--mtp-flash)) adds Google's 4-layer MTP speculative-decoding assistant (~159 MB) on top of these weights for prompts within 1,024 tokens (FLM v1.0.16 or later)

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma4-it:e4b
```

🖼️ **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

🗣️ **Note:** In CLI mode, attach an audio with:

```shell
/input "file/to/audio.mp3" summarize this audio.
```

📝 **Note:** 

- In server mode, Gemma 4 supports multimodal input with text, images, and audio. See the [OpenAI API multimodal example](https://fastflowlm.com/docs/instructions/server/openapi/#%EF%B8%8F-example-multi-modal-input). 

- Change the visual token budget for images with the `image-max-tokens` parameter for different tasks. For more details, see the [Open WebUI custom parameters example](https://fastflowlm.com/docs/instructions/server/webui/#%EF%B8%8F-example-add-flm-custom-parameters).

---

## 🧩 Model Card: [gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized)

- **Type:** Any-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes for text prompts; a prompt with a picture or audio keeps the older single-checkpoint reuse (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized)
- **Quantization:** Q4_0
- **Max Context Length:** 128k tokens  
- **Host memory:** the token embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being copied into a 1.9 GiB table in RAM. This saves about 1.9 GiB of RAM (private memory right after loading: about 2.2 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes a little longer to start (about 0.2 s for 4k tokens on an NVMe drive). On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model.
- **Default Context Length:** 64k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma4-it:12b
```

🖼️ **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

🗣️ **Note:** In CLI mode, attach an audio with:

```shell
/input "file/to/audio.mp3" summarize this audio.
```

📝 **Note:** 

- In server mode, Gemma 4 supports multimodal input with text, images, and audio. See the [OpenAI API multimodal example](https://fastflowlm.com/docs/instructions/server/openapi/#%EF%B8%8F-example-multi-modal-input). 

- Change the visual token budget for images with the `image-max-tokens` parameter for different tasks. For more details, see the [Open WebUI custom parameters example](https://fastflowlm.com/docs/instructions/server/webui/#%EF%B8%8F-example-add-flm-custom-parameters).

---

## 🧩 Model Card: [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)

- **Type:** Image-Text-to-Text (Vision, MoE: 25.2B parameters, 3.8B active; 128 experts, 8 per token, beside a dense MLP)
- **Minimum FLM version:** v1.0.17 (first release that supports this model)
- **Think:** Toggleable
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes for text prompts (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- **FLM package:** [FastFlowLM/Gemma4-26B-A4B-IT-NPU2](https://huggingface.co/FastFlowLM/Gemma4-26B-A4B-IT-NPU2) ([ModelScope](https://modelscope.cn/models/amd/Gemma4-26B-A4B-IT-NPU2))
- **Quantization:** Q4_K (importance matrix from [unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)), Q8_0 output head, BF16 vision tower
- **Max Context Length:** 32k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run gemma4-it:26b-a4b
```

🖼️ **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

📝 **Note:**

- **Memory:** ~18.2 GB download (16.9 GB text weights, 1.3 GB vision); about 20 GB resident at a 32K context, up to about 23 GB when `flm serve` keeps its prefix cache. A system with 64 GB of RAM or more is recommended; 32 GB systems are untested.
- **Requires FastFlowLM v1.0.17 or later.**
- This model takes text and images; unlike the E2B / E4B / 12B models it has no audio input.
- In server mode, see the [OpenAI API multimodal example](https://fastflowlm.com/docs/instructions/server/openapi/#%EF%B8%8F-example-multi-modal-input).
- Change the visual token budget for images with the `image-max-tokens` parameter for different tasks. For more details, see the [Open WebUI custom parameters example](https://fastflowlm.com/docs/instructions/server/webui/#%EF%B8%8F-example-add-flm-custom-parameters).

---

## 🧩 Model Card: [gemma-4-E2B-it — Flash](https://huggingface.co/google/gemma-4-E2B-it)

- **Type:** Any-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** No  
- **Base Model:** [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
- **Quantization:** Q4_1
- **Max Context Length:** 1k tokens  
- **Host memory:** the token embeddings and the per-layer embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being copied into RAM. This saves about 2.9 GiB of RAM (private memory right after loading: about 3.2 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes a little longer to start (about 0.2 s for 4k tokens on an NVMe drive). On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model.
- **Default Context Length:** 1k tokens (fixed, see note below)

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma4e-flash:e2b
```

🖼️ **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

🗣️ **Note:** In CLI mode, attach an audio with:

```shell
/input "file/to/audio.mp3" summarize this audio.
```

⚡ **Note — what "Flash" changes:**

- Same checkpoint as `gemma4-it:e2b`, served by a different engine. Prefill runs on a single fused NPU overlay instead of swapping overlays layer by layer, which cuts time-to-first-token on short prompts.
- **Prefill speed: ~390 tokens/s** at a 128-token prompt — the short-prompt case Flash is tuned for.
- **Decode speed is unchanged.** Flash only changes how prefill runs, so generation tokens/s matches `gemma4-it:e2b` — see the [Gemma 4 benchmarks](https://fastflowlm.com/docs/benchmarks/gemma4_results/).
- **Single-turn.** Every request starts from a clean KV state — earlier turns are not carried over. A system prompt is the one exception: it is pinned on first use and reused on later requests, so it is not re-prefilled on every call.
- **Context length is fixed at 1k tokens.** Context-length overrides are ignored for this model.
- **Tool calling is not supported.** Any tools passed with the request are dropped.
- The visual token budget defaults to **70**.
- Audio is truncated to the **first 30 seconds** of the clip so it fits the short context.
- **Example usage:** [Flash models in server mode](https://fastflowlm.com/docs/instructions/server/openapi/#-example-flash-models-single-turn-pinned-system-prompt)

---

## 🧩 Model Card: [gemma-4-E4B-it — Flash](https://huggingface.co/google/gemma-4-E4B-it)

- **Type:** Any-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** No  
- **Base Model:** [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
- **Quantization:** Q4_1
- **Max Context Length:** 1k tokens  
- **Host memory:** the token embeddings and the per-layer embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being copied into RAM. This saves about 3.7 GiB of RAM (private memory right after loading: about 3.9 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes a little longer to start (about 0.2 s for 4k tokens on an NVMe drive). On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model.
- **Default Context Length:** 1k tokens (fixed, see note below)

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run gemma4e-flash:e4b
```

🖼️ **Note:** In CLI mode, attach an image with:

```shell
/input "file/to/image.jpg" describe this image.
```

🗣️ **Note:** In CLI mode, attach an audio with:

```shell
/input "file/to/audio.mp3" summarize this audio.
```

⚡ **Note — what "Flash" changes:**

- Same checkpoint as `gemma4-it:e4b`, served by a different engine. Prefill runs on a single fused NPU overlay instead of swapping overlays layer by layer, which cuts time-to-first-token on short prompts.
- **Prefill speed: ~256 tokens/s** at a 128-token prompt — the short-prompt case Flash is tuned for.
- **Decode speed is unchanged.** Flash only changes how prefill runs, so generation tokens/s matches `gemma4-it:e4b` — see the [Gemma 4 benchmarks](https://fastflowlm.com/docs/benchmarks/gemma4_results/).
- **Single-turn.** Every request starts from a clean KV state — earlier turns are not carried over. A system prompt is the one exception: it is pinned on first use and reused on later requests, so it is not re-prefilled on every call.
- **Context length is fixed at 1k tokens.** Context-length overrides are ignored for this model.
- **Tool calling is not supported.** Any tools passed with the request are dropped.
- The visual token budget defaults to **70**.
- Audio is truncated to the **first 30 seconds** of the clip so it fits the short context.
- **Example usage:** [Flash models in server mode](https://fastflowlm.com/docs/instructions/server/openapi/#-example-flash-models-single-turn-pinned-system-prompt)