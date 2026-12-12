---
layout: docs
title: MiniCPM
nav_order: 15
parent: Models
---

## 🧩 Model Card: [MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B)

- **Type:** Image-Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, prompts with pictures included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [openbmb/MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B)
- **Quantization:** Q4_K
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run minicpm-v-4.7:1b
```

📝 **Note**

- Images are processed the same way as in the original MiniCPM-V: the model sees a downscaled view of the whole image, and large images are also split into up to 9 tiles. Because of this, the `--img-pre-resize` (`-r`) option has no effect on this model.
- Image TTFT stops growing at about 1080p: from there up, every image is split into the maximum 9 tiles, so a 4K image costs about the same as a 1080p one. Each tile is about 448 × 448 pixels, so very fine detail in large images is downscaled.
- Video and audio input are not supported. Decoded video frames can be sent as raw RGB8 images, without JPEG or PNG encoding: see [Raw RGB Images](https://fastflowlm.com/docs/instructions/server/raw_rgb_images/). Each frame is an independent picture, and about 235 frames of 398 × 224 fit one request.
- Sampling defaults follow the model card's instruct-mode settings: temperature 0.7, top_p 0.95, top_k 100, min_p 0, repetition_penalty 1.03, no presence penalty. Values sent in a request override them.

---

## 🧩 Model Card: [MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B), Q8_0 with batched serving

- **Type:** Image-Text-to-Text
- **What it is:** the same model as [`minicpm-v-4.7:1b`](#-model-card-minicpm-v-47-1b) with higher-precision weights, and a server that decodes up to 8 requests together. Made for apps that send many pictures at once, such as describing every shot of a video
- **Think:** Toggleable
- **Tool Calling Support:** Yes (requests with tools are served one at a time, see the notes)
- **Prefix cache (server mode):** only with batching turned off (`FLM_MINICPM_V_BATCH=1`); batched requests are read in full every time
- **Base Model:** [openbmb/MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B)
- **Quantization:** Q8_0 (language model), BF16 (vision tower)
- **Package:** [`MiniCPM-V-4.7-1B-Q80-NPU2`](https://huggingface.co/FastFlowLM/MiniCPM-V-4.7-1B-Q80-NPU2)
- **Accuracy:** the same as the original model on MMBench-CN and OCRBench ([benchmarks](https://fastflowlm.com/docs/benchmarks/minicpm-v-4.7_results/))
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** v1.0.16 or later

▶️ Serve with FastFlowLM in PowerShell (batching is on by default):

```powershell
flm serve minicpm-v-4.7-q80:1b
```

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run minicpm-v-4.7-q80:1b
```

📝 **Note**

- **Batching:** `flm serve` decodes up to 8 requests at the same time. A request starts as soon as it arrives; it never waits for others to fill a batch, so one request alone runs about as fast as with batching off.
- Set `FLM_MINICPM_V_BATCH` before `flm serve` to change the batch size: `$env:FLM_MINICPM_V_BATCH = "4"`. `1` turns batching off: one request at a time, with the prefix cache.
- Requests that use `tools`, `tool_choice`, `response_format`, `logprobs`, `n`, `min_tokens` or `continue_final_message`, or whose last message is not from the user, are served one at a time between batches.
- The server accepts 2 × batch + 2 + `--q-len` connections, 28 by default, and 10 with batching off ([`--socket`](https://fastflowlm.com/docs/instructions/server/)). More clients need `--socket`, and every waiting request holds its prompt and pictures in memory.
- Pictures are handled as on `minicpm-v-4.7:1b`: a downscaled view of the whole image plus up to 9 tiles, so `--img-pre-resize` (`-r`) has no effect. Decoded video frames can be sent as [raw RGB8 images](https://fastflowlm.com/docs/instructions/server/raw_rgb_images/).
- Sampling defaults are the same as `minicpm-v-4.7:1b`.

---

## 🧩 Model Card: [MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B), BF16

- **Type:** Image-Text-to-Text
- **What it is:** the same model as [`minicpm-v-4.7:1b`](#-model-card-minicpm-v-47-1b) with unquantized BF16 weights, for answers closest to the original model. One request at a time
- **Think:** Toggleable
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, prompts with pictures included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [openbmb/MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B)
- **Quantization:** none (BF16)
- **Package:** [`MiniCPM-V-4.7-1B-BF16-NPU2`](https://huggingface.co/FastFlowLM/MiniCPM-V-4.7-1B-BF16-NPU2)
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** v1.0.15 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run minicpm-v-4.7-bf16:1b
```

📝 **Note**

- Pictures, raw RGB8 frames and sampling defaults work as on `minicpm-v-4.7:1b`.
- For many requests at once, `minicpm-v-4.7-q80:1b` is faster and as accurate ([benchmarks](https://fastflowlm.com/docs/benchmarks/minicpm-v-4.7_results/)).

---

## 🧩 Model Card: [MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0)

- **Type:** Image-Text-to-Text, made for reading documents: text, tables, formulas, charts and seals, in Chinese and English
- **Think:** No
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, prompts with pictures included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [openbmb/MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) (1.3B parameters, Apache-2.0)
- **Quantization:** Q4_K
- **Package:** [`MiniCPM-OCR-1.0-NPU2`](https://huggingface.co/FastFlowLM/MiniCPM-OCR-1.0-NPU2)
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** v1.0.13 or later ([benchmarks](https://fastflowlm.com/docs/benchmarks/minicpm-ocr_results/))

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run minicpm-ocr:1.0
```

📝 **Note**

- Send a picture of a page, or of one region of it, with an instruction such as “Extract all the text in this image.”
- Sampling defaults: temperature 0.7, top_p 0.8, top_k 20, no repetition penalty. Values sent in a request override them; for exact transcription send `"temperature": 0`.
- Raw RGB8 images (`image_raw`) are not supported; send JPEG or PNG.

---

## 🧩 Model Card: [MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B)

- **Type:** Image-Text-to-Text (Mixture of Experts: 35B parameters, about 3B active per token)
- **Think:** Toggleable (off by default, as the model card recommends)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, prompts with pictures included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [openbmb/MiniCPM-V-4.7-35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B)
- **Quantization:** Q4_K
- **Memory:** about 22 GB
- **Max Context Length:** 256k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run minicpm-v-4.7-moe:35b-a3b
```

📝 **Note**

- Pictures work as on MiniCPM-V-4.7-1B: a downscaled view of the whole image plus up to 9 tiles, so the `--img-pre-resize` (`-r`) option has no effect on this model.
- The text side is the same engine as `qwen3.6-moe:35b-a3b` (same layer layout, same NPU kernels); only the vision side differs.
- Thinking is off unless you turn it on (`think: true` in a request, or the interactive toggle). The model card recommends instruct mode.
- Video and audio input are not supported. Speculative decoding (DSpark) is not used.

---

## 🧩 Model Card: [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)

- **Type:** Text-to-Text (Mixture of Experts: 15B parameters, about 2.5B active per token)
- **Think:** Toggleable (on by default, as in the model's chat template)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0)
- **Quantization:** Q4_K (Q8_0 LM head), with the importance matrix from [bartowski/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF)
- **Memory:** about 16 GB at the default 128k context, up to about 21.5 GB while it holds a full 128k prompt
- **Max Context Length:** 128k tokens
- **Default Context Length:** 128k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Minimum FLM version:** v1.0.15 (first release that supports this model)

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run minicpm5:15b-a2.5b
```

📝 **Note**

- **Requires FastFlowLM v1.0.15 or later.**
- Thinking is on unless you turn it off: `think: false` in a request, `"chat_template_kwargs": {"enable_thinking": false}` (OpenAI API), or the interactive toggle.
- Sampling follows the model card's thinking-mode settings: temperature 1.0, top_p 0.95, min_p 0 (top_k 50).
- Tool calls use the model's own XML format (`<function name="..."><param name="...">...</param></function>`); the server returns them as OpenAI `tool_calls`.
- Text only. Speculative decoding is not used.
- On 24 GB RAM systems, launch with `-c 8192` or `-c 32768` instead of the default 128k context: with `-c 8192` on a Ryzen AI 7 350 (Krackan Point, Linux), peak RSS is ~10.4 GiB (~9.2 GiB NPU-pinned + ~1.2 GiB host) and decode runs at 21.5–27.2 tokens/s at 1k–8k.
- Speeds: see [MiniCPM5 benchmarks](https://fastflowlm.com/docs/benchmarks/minicpm5_results/).

---
