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
- Speeds: see [MiniCPM5 benchmarks](https://fastflowlm.com/docs/benchmarks/minicpm5_results/).

---
