---
layout: docs
title: Qwen
nav_order: 3
parent: Models
---

## 🧩 Model Card: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

- **Type:** Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** No  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- **Quantization:** Q4_1
- **Max Context Length:** 32k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3:0.6b
```

📝 **Note:**

- **CLI**: Type `/think` to toggle on/off interactively.  
- **Server Mode**: Set the `"think"` flag in the request payload.

---

## 🧩 Model Card: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)

- **Type:** Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** No  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
- **Quantization:** Q4_1
- **Max Context Length:** 32k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3:1.7b
```

📝 **Note:**

- **CLI**: Type `/think` to toggle on/off interactively.  
- **Server Mode**: Set the `"think"` flag in the request payload.

---

## 🧩 Model Card: [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

- **Type:** Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- **Quantization:** Q4_1
- **Max Context Length:** 32k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3:4b
```

📝 **Note:**

- **CLI**: Type `/think` to toggle on/off interactively.  
- **Server Mode**: Set the `"think"` flag in the request payload.

---

## 🧩 Model Card: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)

- **Type:** Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- **Quantization:** Q4_1
- **Max Context Length:** 32k tokens  
- **Default Context Length:** 16k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3:8b
```

📝 **Note:**

- **CLI**: Type `/think` to toggle on/off interactively.  
- **Server Mode**: Set the `"think"` flag in the request payload.

---

## 🧪 Qwen3 0.6B / 1.7B / 4B / 8B on the core backend (developer preview)

- **Tags:** `qwen3-core:0.6b`, `qwen3-core:1.7b`, `qwen3-core:4b`, `qwen3-core:8b` — their own tags, beside the NPU2 `qwen3:*` entries. `supported_platforms` is `dev04`, and the `-core` suffix is what asks for corelib's kernels.
- **Backend:** `core` — one engine for all four sizes. The GGUF's own metadata selects the size and is cross-checked against it.
- **Source format:** GGUF, read directly by corelib. With a Hugging Face token that can read AMD's private repositories (`HF_TOKEN`, or `hf auth login`), `flm pull` fetches AMD's 4-bit file, which packs exactly as it is; without one, a tag below on an AMD file cannot be pulled, as corelib's own runner has no public fallback either. Only Qwen3-0.6B and Llama, which AMD ships no 4-bit file of, pull a public `Q8_0`, requantized to 4-bit groups on every load, which is lossy; corelib refuses `Q8_0` for Qwen3.5, Qwen3.6, Gemma 4 and Phi-4-mini.
- **Context:** each tag's limit is the most corelib runs that model at; the default is lower where corelib or our own runs found answers going wrong past it. Over-capacity requests are rejected with HTTP 400 before any work reaches the device.
- **Availability:** developer build against corelib 0.340.0 — see [Phi-4 on the core backend](phi.md).

The same corelib path runs every `-core` tag:

| Tag | File | Context limit | Default context |
|---|---|---|---|
| `qwen3-core:0.6b` | unsloth `Q8_0`, refit to group 64 (lm_head 32) | 32768 | 32768 |
| `qwen3-core:1.7b` / `4b` / `8b` | AMD `Q4_G128` | 32768 | 32768 |
| `qwen3.5-core:4b` / `9b` | AMD `Q4_G128` | 262144 | 32768 |
| `qwen3.6-moe-core:35b-a3b` | AMD `Q4_G32` | 262144 | 262144 |
| `qwen3.8-core:27b` | AMD `Q4_G128`, on the NPU | 262144 | 32768 |
| `qwen4-core:35b-a3b` | AMD `Q4_0` GGUF (from its ONNX export; FP8 n-gram table), text only | 262144 | 32768 |
| `gemma4-it-core:e2b` / `e4b` | AMD `Q4_G32` | 131072 | 65536 |
| `phi4-mini-it-core:4b` | AMD `Q4_G128` | 131072 | 131072 |
| `llama3.2-core:1b` / `3b`, `llama3.1-core:8b` | `Q8_0`, refit to group 64 | 131072 | 131072 |
| `lfm2.5-core:2.6b` | AMD `Q4_G32` | 131072 | 32768 |

Every model's attention is paged: corelib keeps the KV cache in 4096-token pages and grows it a page at a time, so a large context costs memory only as a conversation fills it. Raise the context with `--ctx-len` (`-c`), up to the limit.

FastFlowLM sends a long prompt in chunks of `max_prefill_len` (4096) tokens that end on multiples of 4096 counted from the start of the conversation, not from the start of the turn, so every chunk after a turn's first starts on a page boundary, where corelib runs a whole page as one pass. Llama, Qwen3, Phi-4-mini and Gemma 4 run a later turn together with the earlier tokens of the page it starts in. Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 and LFM2.5 carry recurrent state and continue from where they are; going back to the last checkpoint restores a snapshot, which copies the filled KV pages into host memory, and going back anywhere else replays the conversation.

Known limits, each corelib's (its `docs/known-problems.md` names them):

- **Qwen3.8 on long prompts.** A long prompt can come back as `!` repeated, run to run and from corelib's own runner too: on an AIE4 test machine a passkey was answered at 6k and 14k tokens and garbled at 10k and 28k. Prefill passes shorter than a page past position 0 run their attention on the CPU (`PAGED_PREFILL_SHORT_CHUNK`).
- **Qwen3.5 and Qwen3.8 decode** drift from the reference the more pages it reads (`PAGED_DECODE_PAGE_DRIFT`).
- **Gemma 4 past position 65535** (`PAGED_ATTENTION_POSITION_WRAP`).
- **Llama on a very long, repetitive prompt.** A passkey in about 96k tokens of one repeated sentence came back as `!` repeated, from corelib's own runner too; Phi-4-mini answered the same prompt.
- **A 4096-token prefill pass can fail to complete** (`PAGED_PREFILL_PREEMPTION_TIMEOUT`), more often while another process uses the NPU. corelib fails only that call, so FastFlowLM resets the session and runs the conversation again from the start, once; a second failure needs an unload and reload.
Every core model runs as corelib's own model, which packs its weights on every load: there is no packed-weight cache beside the GGUF. A `<gguf name>.core-weights.bin` / `.json` pair left there by an earlier build is no longer read and can be deleted.

```powershell
flm pull qwen3-core:4b
flm run  qwen3-core:4b
```

---

## 🧩 Model Card: [Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507)

- **Type:** Text-to-Text
- **Think:** Yes
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-4B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507)
- **Quantization:** Q4_1
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3-tk:4b
```

---

## 🧩 Model Card: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- **Quantization:** Q4_1
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3-it:4b
```

---

## 🧩 Model Card: [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

- **Type:** Image-Text-to-Text
- **Think:** No
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, prompts with pictures included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- **Quantization:** Q4_1
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3vl-it:4b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3vl-it:4b -r 1
```

```shell
flm serve qwen3vl-it:4b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.

---

## 🧩 Model Card: [Qwen3-VL-4B-Instruct — Flash](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

- **Type:** Image-Text-to-Text
- **Think:** No
- **Tool Calling Support:** No  
- **Base Model:** [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)
- **Quantization:** Q4_1
- **Max Context Length:** 1k tokens  
- **Default Context Length:** 1k tokens (fixed, see note below)

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3vl-flash:4b
```

⚡ **Note — what "Flash" changes:**

- Same checkpoint as `qwen3vl-it:4b`, served by a different engine. Prefill runs on a single fused NPU overlay instead of swapping between the matmul and attention overlays every layer, which cuts time-to-first-token on short prompts.
- **Prefill speed: ~350 tokens/s** at a 128-token prompt — the short-prompt case Flash is tuned for.
- **Decode speed is unchanged.** Flash only changes how prefill runs, so generation tokens/s matches `qwen3vl-it:4b` — see the [Qwen3 benchmarks](https://fastflowlm.com/docs/benchmarks/qwen3_results/).
- **Single-turn.** Every request starts from a clean KV state — earlier turns are not carried over. A system prompt is the one exception: it is pinned on first use and reused on later requests, so it is not re-prefilled on every call.
- **Context length is fixed at 1k tokens.** Context-length overrides are ignored for this model.
- **Tool calling is not supported.** Any tools passed with the request are dropped.
- **Images are always downscaled to a 256 px longer side** to fit the short context. The `--img-pre-resize` / `-r` option is ignored. Images already smaller than 256 px keep their original resolution.
- **Example usage:** [Flash models in server mode](https://fastflowlm.com/docs/instructions/server/openapi/#-example-flash-models-single-turn-pinned-system-prompt)

---

## 🧩 Model Card: [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

- **Type:** Text-to-Text
- **Think:** No
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- **Quantization:** Q4_1
- **Max Context Length:** 32k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen2.5-it:3b
```

---

## 🧩 Model Card: [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

- **Type:** Image-Text-to-Text
- **Think:** No
- **Tool Calling Support:** No  
- **Prefix cache (server mode):** Yes, prompts with pictures included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- **Quantization:** Q4_1
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen2.5vl-it:3b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen2.5vl-it:3b -r 1
```

```shell
flm serve qwen2.5vl-it:3b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.

---

## 🧩 Model Card: [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)

- **Type:** Image-Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** No  
- **Base Model:** [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- **Quantization:** Q4_K
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3.5:0.8b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3.5:0.8b -r 1
```

```shell
flm serve qwen3.5:0.8b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Optimal sampling parameters for generation vary depending on the task. Check the [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B#using-qwen35-via-the-chat-completions-api) for details.
- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.
- In server mode this model reuses the prompts it has already read (system prompt, tools, earlier turns), so agents such as Hermes wait for new text only. See [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/).
- Host memory: the token embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being unpacked into a 485 MiB table. This saves about 0.5 GiB of RAM (private memory at 4k context: about 0.8 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes about a second longer to start. On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model. This applies to the Qwen3.5 0.8B, 2B and 4B only; the 9B and the other model families still keep their embedding tables in RAM.

---

## 🧩 Model Card: [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)

- **Type:** Image-Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Base Model:** [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- **Quantization:** Q4_K
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3.5:2b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3.5:2b -r 1
```

```shell
flm serve qwen3.5:2b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Optimal sampling parameters for generation vary depending on the task. Check the [Qwen3.5-2B model card](https://huggingface.co/Qwen/Qwen3.5-2B#using-qwen35-via-the-chat-completions-api) for details.
- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.
- In server mode this model reuses the prompts it has already read (system prompt, tools, earlier turns), so agents such as Hermes wait for new text only. See [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/).
- Host memory: the token embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being unpacked into a 970 MiB table. This saves about 1 GiB of RAM (private memory at 4k context: about 1.2 GiB before, 0.3 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes about a second longer to start. On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model. This applies to the Qwen3.5 0.8B, 2B and 4B only; the 9B and the other model families still keep their embedding tables in RAM.

---
## 🧩 Model Card: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)

- **Type:** Image-Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Base Model:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- **Quantization:** Q4_K
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3.5:4b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3.5:4b -r 1
```

```shell
flm serve qwen3.5:4b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Optimal sampling parameters for generation vary depending on the task. Check the [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B#using-qwen35-via-the-chat-completions-api) for details.
- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.
- In server mode this model reuses the prompts it has already read (system prompt, tools, earlier turns), so agents such as Hermes wait for new text only. See [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/).
- Host memory: the token embeddings are read straight from `model.q4nx` through a read-only memory map, one row per token, instead of being unpacked into a 1.2 GiB table. This saves about 1.2 GiB of RAM (private memory at 4k context: about 1.8 GiB before, 0.6 GiB now) with the same speed and the same output. Only the rows of tokens that were actually seen stay in memory, and the OS can drop them under memory pressure; if it does, a prompt full of new tokens takes about a second longer to start. On Windows, the loaded model's `model.q4nx` cannot be replaced or deleted, so stop the server before `flm remove` or `flm pull` of this model. This applies to the Qwen3.5 0.8B, 2B and 4B only; the 9B and the other model families still keep their embedding tables in RAM.

---

## 🧩 Model Card: [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) with the [DFlash 2 draft](https://huggingface.co/vllm/Qwen3.5-4B-DFlash2)

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`qwen3.5:4b`](#-model-card-qwen35-4b), decoded with the vLLM project's DFlash 2 draft. The draft reads features of five layers of the main model, writes a block of 7 tokens in one pass and picks one coherent path through its top candidates; the NPU checks all 7 (and the last token) in one 8-row pass
- **Speed:** 1.37x the decode speed of `qwen3.5:4b` over 104 mixed prompts (27.6 against 20.1 tokens per second), from 2.5x on math to 1.0x on creative writing and CJK text (code and structured answers gain most; [benchmarks](https://fastflowlm.com/docs/benchmarks/qwen3.5_results/))
- **Think / Tool Calling / Vision / Prefix cache:** as `qwen3.5:4b`
- **Packages:** two downloads. The main weights are the `qwen3.5:4b` package (`Qwen3.5-4B-NPU2`); the draft is [`Qwen3.5-4B-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Qwen3.5-4B-DFlash2-NPU2) (561 MiB). `flm pull qwen3.5-dflash2:4b` downloads whichever is missing
- **Draft:** 5 layers, Q4_K, a 64k-token output vocabulary (the main model still checks every token over the full vocabulary)
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **License:** the draft is [Apache-2.0](https://huggingface.co/vllm/Qwen3.5-4B-DFlash2); the main model's license applies to the main weights
- **FastFlowLM:** 1.0.15 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run qwen3.5-dflash2:4b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve qwen3.5-dflash2:4b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run qwen3.5-dflash2:4b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function with a docstring, decoding about 1.6x faster than with `qwen3.5:4b` (most of the draft is accepted on code).

📝 **Note:**

- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own (1 to 8 tokens per step). Every checked position is chosen with the request's sampling parameters, penalties and `tool_choice` / `response_format` grammar exactly as in plain decoding, and a draft is kept only when that choice equals it, so the reply follows the request as without speculation. A greedy request without penalties and without a grammar compares the drafts with the model's top token instead (this model's default `presence_penalty` is 1.5, so most requests take the first path; send `presence_penalty: 0` for that one).
- Greedy output can differ from `qwen3.5:4b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time. Over 104 prompts the mean top-100 KL divergence of the checked rows is 0.0016. The reply's first token is computed differently too: the last 4 tokens of the generation prompt are prefilled together (so the draft sees them) instead of decoded one at a time. Over 30 short prompts its mean top-20 KL divergence against `qwen3.5:4b` is 0.013, while both are about 0.065 from the BF16 model, so this changes which of two close tokens wins, not the quality.
- Speculation is only worth it when the draft is right often enough. After 8 steps of a reply with fewer than 2 tokens per step, the engine decodes the rest of that reply one token at a time; creative writing and CJK text end up at about 0.97x to 0.98x of `qwen3.5:4b`.
- Long context gains less. A step checks its 8 positions against the whole context, which costs more per token of context than decoding one token (about 0.16 s per step at 8k tokens of context, against 0.06 s per token), so the bar rises with the context: about 2.1 tokens per step at 2k, 2.7 at 8k and 3.2 at 16k. Between 8k and 16k tokens of context, expect about 0.93x to 1.2x of `qwen3.5:4b`, depending on how predictable the reply is. Past about 16k tokens of context the tag decodes one token at a time, at the speed of `qwen3.5:4b`.
- The draft sees the last 2048 tokens of the conversation. After a saved prompt is reused (server mode prefix cache) it starts without the reused part and fills up again from the tokens that follow, so the first steps accept less.
- `FLM_DISABLE_SPECULATION=1` in the environment loads the draft but decodes one token at a time: the tag then answers exactly like `qwen3.5:4b`.
- Part of each step (the delta-net state update of the accepted tokens, the draft's small element-wise parts) runs on the CPU, so heavy foreign CPU load slows decoding. Speculative decoding needs the XRT runtime; under HRX the tag decodes one token at a time.
- Image input and the image-resize options work as on `qwen3.5:4b` (`-r`).
- `flm remove qwen3.5-dflash2:4b` removes only the draft package; `qwen3.5:4b` stays installed.

---

## 🧩 Model Card: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)

- **Type:** Image-Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Base Model:** [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)
- **Quantization:** Q4_K
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3.5:9b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3.5:9b -r 1
```

```shell
flm serve qwen3.5:9b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px 
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Optimal sampling parameters for generation vary depending on the task. Check the [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B#using-qwen35-via-the-chat-completions-api) for details.
- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.
- In server mode this model reuses the prompts it has already read (system prompt, tools, earlier turns), so agents such as Hermes wait for new text only. See [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/).

---

## 🧩 Model Card: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) with the [DFlash 2 draft](https://huggingface.co/SpaceB-Lab/Qwen3.5-9B-DFlash2)

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`qwen3.5:9b`](#-model-card-qwen35-9b), decoded with SpaceB Lab's DFlash 2 draft. The draft reads features of eight layers of the main model, writes a block of 7 tokens in one pass and picks one coherent path through its top candidates; the NPU checks all 7 (and the last token) in one 8-row pass
- **Speed:** 2.0x the decode speed of `qwen3.5:9b` over 104 mixed prompts (21.4 against 10.6 tokens per second), from 3.3x on math to 1.1x on Chinese / Japanese / Korean text ([benchmarks](https://fastflowlm.com/docs/benchmarks/qwen3.5_results/))
- **Think / Tool Calling / Vision / Prefix cache:** as `qwen3.5:9b`
- **Packages:** two downloads. The main weights are the `qwen3.5:9b` package (`Qwen3.5-9B-NPU2`); the draft is [`Qwen3.5-9B-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Qwen3.5-9B-DFlash2-NPU2) (1054 MiB). `flm pull qwen3.5-dflash2:9b` downloads whichever is missing
- **Draft:** 6 layers, Q4_K, a 64k-token output vocabulary (the main model still checks every token over the full vocabulary)
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **License:** the draft is [Apache-2.0](https://huggingface.co/SpaceB-Lab/Qwen3.5-9B-DFlash2); the main model's license applies to the main weights
- **FastFlowLM:** 1.0.17 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run qwen3.5-dflash2:9b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve qwen3.5-dflash2:9b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run qwen3.5-dflash2:9b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function with a docstring, decoding about 2.4x faster than with `qwen3.5:9b` (most of the draft is accepted on code).

📝 **Note:**

- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own (1 to 8 tokens per step). Sampling, penalties and `tool_choice` / `response_format` grammars apply to every checked position exactly as in plain decoding (see [`qwen3.5-dflash2:4b`](#-model-card-qwen35-4b-with-the-dflash-2-draft)), so the reply follows the request as without speculation.
- Greedy output can differ from `qwen3.5:9b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time. Over 55 prompts (text, code, tool calls, long documents, images, multi-turn chat) the mean top-20 KL divergence from `qwen3.5:9b` is 0.0007 (same top-1 token 99.5% of the time); against the BF16 model it scores 0.027 (same top-1 token 95.6% of the time), `qwen3.5:9b` 0.024 (96.1%).
- Speculation is only worth it when the draft is right often enough. After 8 steps of a reply with fewer than about 1.5 tokens per step (a higher bar at long context), the engine decodes the rest of that reply one token at a time; creative writing and CJK text end up at about 1.5x and 1.1x of `qwen3.5:9b`.
- Long context gains less. A step checks its 8 positions against the whole context, which costs more per token of context than decoding one token (about 0.21 s per step at 8k tokens of context, against 0.10 s per token), so the bar rises with the context: about 1.6 tokens per step at 2k, 2.0 at 8k and 2.5 at 16k. On predictable replies expect about 1.9x of `qwen3.5:9b` at 2k tokens of context, 1.6x to 1.8x at 4k and 1.2x at 8k. Past about 16k tokens of context the tag decodes one token at a time, at the speed of `qwen3.5:9b`.
- The draft sees the last 2048 tokens of the conversation. After a saved prompt is reused (server mode prefix cache) it starts without the reused part and fills up again from the tokens that follow, so the first steps accept less.
- `FLM_DISABLE_SPECULATION=1` in the environment loads the draft but decodes one token at a time: the tag then answers exactly like `qwen3.5:9b`.
- Part of each step runs on the CPU, so heavy foreign CPU load slows decoding. Speculative decoding needs the XRT runtime; under HRX the tag decodes one token at a time.
- `flm remove qwen3.5-dflash2:9b` removes only the draft package; `qwen3.5:9b` stays installed.

---

## 🧩 Model Card: [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)

- **Type:** Image-Text-to-Text
- **Think:** Toggleable
- **Tool Calling Support:** Yes  
- **Base Model:** [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- **Quantization:** Q4_K
- **Max Context Length:** 256k tokens  
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3.6-moe:35b-a3b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3.6-moe:35b-a3b -r 1
```

```shell
flm run qwen3.6-moe:35b-a3b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px 
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- Optimal sampling parameters for generation vary depending on the task. Check the [Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#using-qwen36-via-the-chat-completions-api) for details.
- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.
- In server mode this model reuses the prompts it has already read (system prompt, tools, earlier turns), so agents such as Hermes wait for new text only. See [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/).

---

## 🧩 Model Card: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)

- **Type:** Image-Text-to-Text
- **Think:** Yes
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Partly: the shared start of text conversations (the system prompt, and the history before the last user turn) is saved; a conversation that keeps going uses the older single-checkpoint reuse (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Speculative Decoding:** Yes — built-in MTP draft head (see note below)
- **Base Model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)
- **Quantization:** Q4_K
- **Max Context Length:** 16k tokens (exactly 16,377; a larger `--ctx-len`, `16384` included, is refused). A 16k context uses about 0.5 GB more memory than 8k  
- **Default Context Length:** 4k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**


▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen3.8-mtp:27b
```

▶️ Serve with FastFlowLM in PowerShell:  

```powershell
flm serve qwen3.8-mtp:27b
```

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen3.8-mtp:27b -r 1
```

```shell
flm serve qwen3.8-mtp:27b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px 
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

⚡ **Note — MTP speculative decoding:**

Qwen3.8 ships with a **multi-token prediction (MTP) head** — a small draft model trained alongside the main network. FastFlowLM runs it on the NPU:

1. The MTP head **drafts** several candidate tokens in one shot.
2. The full model **verifies** them in a single pass.
3. Each position is sampled from the full model with the request's sampling parameters. Drafts are kept while they match the sampled token; the first one that doesn't is replaced by the sampled token, and drafting restarts from there.

What that means in practice:

- **Faster decoding, same output distribution.** This is standard speculative sampling: a draft is kept with the probability the full model gives it, and a rejected one is replaced by a token drawn from the rest of the distribution. Every token you receive is distributed as plain decoding would draw it (up to the bf16 rounding of the batched verify pass), with `temperature`, `top_k`, `top_p`, the penalties, `seed` and `tool_choice` / `response_format` applied. A `temperature: 0` (or `top_k: 1`) request is checked against the base model's top token instead, and tokens from a speculative batch skip the presence, frequency and repetition penalties (this model's default `presence_penalty` is 1.5); send `presence_penalty: 0` for output identical to plain greedy decoding.
- **Sampling lowers the acceptance rate.** A greedy request keeps a draft whenever it is the top token; a sampled one keeps it as often as the model would have picked it. Higher temperatures accept fewer drafts and run closer to ordinary decode speed.
- **Gains are prompt-dependent.** Predictable, low-entropy stretches — code, structured output, long reasoning chains — see the highest draft acceptance. Highly creative or surprising text accepts fewer drafts and converges toward ordinary decode speed.
- **No flag to set.** Speculation turns on by itself. A greedy request decodes one token at a time while `ignore_eos` or `min_tokens` keeps the end-of-sequence token out; a sampled request keeps speculating.

📝 **Note:**

- Optimal sampling parameters for generation vary depending on the task. Check the [Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B#api-usage) for details.
- Image understanding adapts to image size. Image TTFT can range from under 1 second to ~200 seconds depending on resolution. Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.

---

## 🧩 Model Card: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with the [DFlash 2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`qwen3.8-mtp:27b`](#-model-card-qwen38-27b), decoded with z-lab's DFlash 2 draft instead of the built-in MTP head. The draft reads features of five layers of the main model, writes a block of 7 tokens in one pass and picks one coherent path through its top candidates; the NPU checks all 7 in one pass, with the same kernels as `qwen3.8-mtp:27b`
- **Speed:** 1.16x the decode speed of `qwen3.8-mtp:27b` on average over ten mixed prompts, from 0.9x to 1.5x per prompt (code and structured answers gain most, short or unpredictable answers least; [benchmarks](https://fastflowlm.com/docs/benchmarks/qwen3.8_results/))
- **Think / Tool Calling / Vision / Prefix cache:** as `qwen3.8-mtp:27b`
- **Packages:** two downloads. The main weights are the `qwen3.8-mtp:27b` package (`Qwen3.8-27B-NPU2`, about 16.8 GiB); the draft is [`Qwen3.8-27B-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Qwen3.8-27B-DFlash2-NPU2) (1.3 GiB). `flm pull qwen3.8-dflash2:27b` downloads whichever is missing
- **Draft:** 5 layers, 2B parameters, Q4_K (the feature projection and the candidate tables stay BF16 where they are read row by row)
- **Max Context Length:** 16k tokens (exactly 16,377, as `qwen3.8-mtp:27b`)
- **Default Context Length:** 4k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **License:** the draft is [Apache-2.0](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2); the main model's license applies to the main weights
- **FastFlowLM:** 1.0.12 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run qwen3.8-dflash2:27b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve qwen3.8-dflash2:27b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run qwen3.8-dflash2:27b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function with a docstring, decoding noticeably faster than with `qwen3.8-mtp:27b` (most of the draft is accepted on code).

📝 **Note:**

- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own. As with `qwen3.8-mtp:27b`, drafted tokens are compared with the token the model samples at that position, so the reply follows the request's sampling parameters; a greedy request compares them with the model's top token.
- Greedy output can differ from `qwen3.8-mtp:27b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time, and the two drafts propose different blocks.
- The draft sees the last 2048 tokens of the conversation. After a saved prompt is reused (server mode prefix cache) it starts without the reused part and fills up again from the tokens that follow, so the first steps accept less.
- `FLM_DFLASH=0` in the environment loads the MTP head instead: the tag then behaves like `qwen3.8-mtp:27b`.
- Image input, the 16k context and the image-resize options work as on `qwen3.8-mtp:27b` (`-r`).
- `flm remove qwen3.8-dflash2:27b` removes only the draft package; `qwen3.8-mtp:27b` stays installed.

---

## 🧩 Model Card: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

- **Type:** Image-Text-to-Text
- **Think:** Reasoning effort `off` / `low` / `high` (default) / `xhigh`
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused, images included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quantization:** Q4_K routed experts, Q8_0 for every other matrix (attention, Gated DeltaNet, hyper-connections, shared expert, lm_head)
- **Max Context Length:** 1M tokens ([benchmarked](https://fastflowlm.com/docs/benchmarks/qwen4_results/) up to 1M on a 128 GB machine)  
- **Default Context Length:** 128k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Package:** [`Qwen4-35B-A3B-NPU2`](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-NPU2), 45 GB on disk, of which 22.2 GB is loaded; the 21.8 GB n-gram embedding table is read from disk, a few rows per token
- **FastFlowLM:** 1.0.15 or later

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen4:35b-a3b
```

▶️ Serve with FastFlowLM in PowerShell:  

```powershell
flm serve qwen4:35b-a3b
```

▶️ Reasoning effort

The model thinks at effort `high` unless told otherwise. In the CLI:

```shell
flm run qwen4:35b-a3b
/set r-eff low
```

`/set r-eff` takes `none` (no thinking), `low`, `medium` (= `high`), `high` and `xhigh`; `/think` switches thinking off and back on. In server mode, send `"reasoning_effort"` (`none`, `low`, `medium`, `high` or `xhigh`) or the template's own `"chat_template_kwargs": {"reasoning_effort": "off"}` (`off`, `low`, `high`, `xhigh`) with the request.

▶️ Image Resize Options

You can control image resizing when running or serving the model using the `--img-pre-resize` flag or simply `-r`:

```shell
flm run qwen4:35b-a3b -r 1
```

```shell
flm serve qwen4:35b-a3b -r 1
```

The `-r` option determines the image's height:

- 0: original size 
- 1: height = 480 px 
- 2: height = 720 px (default)
- 3: height = 1080 px 
- 4: height = 1440 px 
- 5: height = 2160 px 
- 6: height = 2880 px 
- 7: height = 3240 px 
- 8: height = 4320 px 
                 
> Don't worry—if your image is already smaller than the setup, it keeps its original resolution! ✨

📝 **Note**

- The sampling defaults follow the [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)'s thinking-mode setting: `temperature` 1.0, `top_p` 0.95, `top_k` 20. A request's own values replace them.
- Prefill and the whole decode step's matrix work (experts, dense projections and lm_head) run on the NPU. The model needs about 25 GB of memory; a 64 GB or larger system is recommended.
- The multi-token prediction head of the base model is not part of the package.
- Image understanding adapts to image size: time to first token is about 1.8 s at 720p and 19 s at 2160p on a Ryzen AI MAX+ 395 (Windows) with v1.0.17 ([benchmarks](https://fastflowlm.com/docs/benchmarks/qwen4_results/)). Use lower-resolution images (720p or below) unless high resolution is required (e.g. OCR on small text).
- Video understanding is not supported yet.

---

## 🧩 Model Card: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with a DFlash 2 draft

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`qwen4:35b-a3b`](#-model-card-qwen4-35b-a3b), decoded with a DFlash 2 draft. The draft reads features of the main model's layers, writes a block of 7 tokens in one pass and picks one coherent path through its top candidates; the NPU checks all 7 (and the last token) in one 8-row pass
- **Speed:** 2.7x the decode speed of `qwen4:35b-a3b` on average over five thinking-mode prompts (40.0 against 14.8 tokens per second), from 1.6x to 3.7x per prompt (math and step-by-step answers gain most, open chat least; [benchmarks](https://fastflowlm.com/docs/benchmarks/qwen4_results/))
- **Think / Tool Calling / Vision / Prefix cache:** as `qwen4:35b-a3b`
- **Packages:** two downloads. The main weights are the `qwen4:35b-a3b` package (`Qwen4-35B-A3B-NPU2`); the draft is [`Qwen4-35B-A3B-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-DFlash2-NPU2) (405 MiB). `flm pull qwen4-dflash2:35b-a3b` downloads whichever is missing
- **Draft:** about 0.5B parameters, Q4_K, run on the CPU; it adds about 0.5 GB of memory
- **Max Context Length:** 1M tokens, as `qwen4:35b-a3b`
- **Default Context Length:** 128k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** 1.0.16 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run qwen4-dflash2:35b-a3b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve qwen4-dflash2:35b-a3b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run qwen4-dflash2:35b-a3b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function, decoding about twice as fast as with `qwen4:35b-a3b`.

📝 **Note:**

- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own. Drafted tokens are compared with the token the model samples at that position, so the reply follows the request's sampling parameters; a greedy request compares them with the model's top token.
- Greedy output can differ from `qwen4:35b-a3b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time.
- An adaptive guard keeps unpredictable answers (open prose, image descriptions) at about the speed of `qwen4:35b-a3b`: when the draft is accepted too rarely to pay for a step, the model decodes one token at a time and probes the draft again now and then. `FLM_DFLASH_GUARD=0` in the environment switches the guard off.
- The draft sees the last 2048 tokens of the conversation. The server mode prefix cache saves and restores the draft's state with the prompt.
- `FLM_DISABLE_SPECULATION=1` in the environment decodes without the draft: the tag then behaves like `qwen4:35b-a3b`.
- Image input, the context length and the image-resize options work as on `qwen4:35b-a3b` (`-r`).
- `flm remove qwen4-dflash2:35b-a3b` removes only the draft package; `qwen4:35b-a3b` stays installed. `qwen4-lowmem-dflash2:35b-a3b` uses the same draft package, so it loses its draft too.

---

## 🧩 Model Card: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), low-memory package

- **Type:** Image-Text-to-Text
- **Think:** Reasoning effort `off` / `low` / `high` (default) / `xhigh`
- **Tool Calling Support:** Yes  
- **Prefix cache (server mode):** Yes, saved prompts are reused, images included (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Quantization:** routed experts taken unchanged from the GSQ-RCO IQ3_XXS GGUF of [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (a per-tensor mix of IQ1_M to IQ3_S, 3.25 bits per weight on average), run on the CPU; every other tensor as in `qwen4:35b-a3b`
- **Max Context Length:** 1M tokens (tested up to 32k)  
- **Default Context Length:** 128k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))  
- **[Set Context Length at Launch](https://fastflowlm.com/docs/instructions/cli/#-set-context-length-at-launch)**
- **Package:** [`Qwen4-35B-A3B-lowmem-NPU2`](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-lowmem-NPU2), 38.4 GB on disk, of which 4.0 GB is pinned for the NPU; the 15.7 GB of experts and the 21.8 GB n-gram embedding table are read from disk through the file cache
- **FastFlowLM:** 1.0.16 or later
- **CPU:** AVX-512 VNNI (every Ryzen AI 300 series and Ryzen AI MAX processor)

▶️ Run with FastFlowLM in PowerShell:  

```powershell
flm run qwen4-lowmem:35b-a3b
```

▶️ Serve with FastFlowLM in PowerShell:  

```powershell
flm serve qwen4-lowmem:35b-a3b
```

Reasoning effort and the image-resize options (`-r`) work as on `qwen4:35b-a3b`.

▶️ Which one to pick

| | `qwen4:35b-a3b` | `qwen4-lowmem:35b-a3b` |
| :--- | ---: | ---: |
| Memory the NPU pins | 22.2 GB | 4.0 GB |
| Routed experts | Q4_K on the NPU | 2–3-bit (IQ) on the CPU, paged from disk |
| Download | 45.0 GB | 38.4 GB |
| Prefill, 2K prompt (tokens/s) | 1362 | 414 |
| Decode (tokens/s) | 14.8 | 15.1 |

Ryzen AI MAX+ PRO 395, Linux, `flm bench`: the `qwen4:35b-a3b` prefill with FLM v1.0.18, the rest with v1.0.17. Pick `qwen4:35b-a3b` if it fits: it is faster on long prompts and closer to the BF16 model. Pick the low-memory package when the 22 GB that the full package pins is more than your machine can spare.

📝 **Note**

- The routed experts run on the CPU (all cores) from memory-mapped files; everything else runs on the NPU. Heavy work in other programs slows decoding down.
- After a 2K-token prompt the process holds about 8.3 GB that the OS cannot drop, plus the experts it has touched as file cache. It keeps its speed with 16 GB available to it and still runs, more slowly, with 10–12 GB (the OS re-reads expert pages from disk).
- The first answer after a cold start decodes more slowly (about 11 tokens/s) while the experts are read from disk.
- On a 24 GB RAM laptop (Ryzen AI 7 350, Krackan Point, Linux), launch with `-c 8192`: the process pins 3.8 GiB for the NPU plus ~1.1 GiB of host memory and peaks at ~16.8 GiB RSS during 8k prefill (mostly reclaimable file cache, leaving >13 GiB available). Decode reaches 13.5–14.2 tokens/s at 1k–8k (~8% below Strix Halo on v1.0.16), but prefill is ~2.4x slower (~148–160 vs ~352–373 tokens/s; an 8k prompt takes ~53 s) because the CPU experts saturate dual-channel memory bandwidth. Competing load on all 8 CPU cores cuts decode to ~6–8 tokens/s. See [Qwen4 benchmarks](https://fastflowlm.com/docs/benchmarks/qwen4_results/).
- Sampling defaults, image input and the multi-token prediction head (not included) are as on `qwen4:35b-a3b`.

---

## 🧩 Model Card: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), low-memory package with a DFlash 2 draft

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same low-memory model as [`qwen4-lowmem:35b-a3b`](#-model-card-qwen4-35b-a3b-low-memory-package) (4.0 GB pinned for the NPU, 2–3-bit routed experts on the CPU), decoded with the [DFlash 2 draft](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-DFlash2-NPU2). The draft writes a block of 7 tokens in one pass; the NPU checks all 8 positions' dense projections, shared expert and LM head in one 8-row pass while the CPU evaluates only the unique routed experts hit across the 8 positions
- **Speed:** 2.3x the decode speed of `qwen4-lowmem:35b-a3b` on average over a 6-prompt non-thinking mix (28.9 against 12.6 tokens/s on a Ryzen AI 9 HX 370, Linux, v1.0.18) and 1.9x with thinking on (25.2 against 13.0 tokens/s), from 1.0x on open prose (protected by the adaptive guard) to 3.2x on code and JSON ([benchmarks](https://fastflowlm.com/docs/benchmarks/qwen4_results/))
- **Think / Tool Calling / Vision / Prefix cache:** as `qwen4-lowmem:35b-a3b`
- **Packages:** two downloads. The main weights are the `qwen4-lowmem:35b-a3b` package (`Qwen4-35B-A3B-lowmem-NPU2`); the draft is the same [`Qwen4-35B-A3B-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Qwen4-35B-A3B-DFlash2-NPU2) (405 MiB) used by `qwen4-dflash2:35b-a3b`. `flm pull qwen4-lowmem-dflash2:35b-a3b` downloads whichever is missing
- **Draft:** about 0.5B parameters, Q4_K, run on the CPU; it adds about 0.6 GB of memory (same 4.0 GB pinned for the NPU)
- **Max Context Length:** 1M tokens, as `qwen4-lowmem:35b-a3b`
- **Default Context Length:** 128k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** 1.0.18 or later
- **CPU:** AVX-512 VNNI (every Ryzen AI 300 series and Ryzen AI MAX processor)

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run qwen4-lowmem-dflash2:35b-a3b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve qwen4-lowmem-dflash2:35b-a3b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run qwen4-lowmem-dflash2:35b-a3b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function, decoding about twice as fast as with `qwen4-lowmem:35b-a3b`.

📝 **Note:**

- Speculative verification, the adaptive guard (`FLM_DFLASH_GUARD=0`), prefix cache draft-state save/restore, `FLM_DISABLE_SPECULATION=1`, reasoning effort and image-resize options (`-r`) work as on `qwen4-dflash2:35b-a3b`.
- Because both the routed experts and the 0.5B draft run on the CPU, competing CPU load slows decoding down, as on `qwen4-lowmem:35b-a3b`. On a 24 GB RAM laptop, launch with `-c 8192`.
- `flm remove qwen4-lowmem-dflash2:35b-a3b` removes only the draft package; `qwen4-lowmem:35b-a3b` stays installed. `qwen4-dflash2:35b-a3b` uses the same draft package, so it loses its draft too.
