---
layout: docs
title: Gemma 4 MTP
nav_order: 5
parent: Models
---

## 🧩 Model Card: [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) with the [MTP assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant)

- **Type:** Any-to-Text, with speculative decoding
- **What it is:** the same model as [`gemma4-it:e4b`](../gemma/#-model-card-gemma-4-e4b-it), decoded faster across the full context length: Google's 4-layer BF16 MTP assistant proposes `K` draft tokens (default `K=3`) and the NPU checks them together in one fused pass
- **Speed:** ~1.6x to 2.2x the decode speed of `gemma4-it:e4b` on math, code, tool calls, and long-context QA/code completion (~25 tok/s on GSM8K and ~24 tok/s on Python code vs ~14.3 tok/s plain; ~21–23 tok/s vs ~12–13 tok/s plain on LongBench QA/code at 4.5k–14.5k context); lower (~1.16x–1.36x) in free-form multi-turn chat and long-document summarization
- **Think / Tool Calling / Vision / Audio:** as `gemma4-it:e4b`
- **Prefix cache (server mode):** Yes for text prompts; a prompt with a picture or audio keeps the older single-checkpoint reuse (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Packages:** two downloads. The main weights are the `gemma4-it:e4b` package (`Gemma4-E4B-IT-NPU2`, ~8.7 GiB); the draft is [`Gemma4-E4B-MTP-NPU2`](https://huggingface.co/FastFlowLM/Gemma4-E4B-MTP-NPU2) (~159 MB, `config.json` + `mtp_weight.q4nx`). `flm pull gemma4-mtp:e4b` downloads whichever is missing
- **Draft:** 4-layer BF16 shared-KV assistant (~80M parameters, two-stage sparse centroid vocabulary head)
- **Drafting window:** **full model context** (up to the configured `--ctx-len` / 128k). Up to 1,024 tokens, all four assistant attention layers run on the NPU; beyond 1,024 tokens, sliding layers 0–2 remain on the NPU (512-token window) while full-attention layer 3 seamlessly switches to zero-copy AVX-512 host attention over the target's KV cache
- **Max Context Length:** 128k tokens
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **Host memory:** same mmap embedding layout as `gemma4-it:e4b` (saves ~3.7 GiB RAM). On Windows, stop the server before `flm remove` or `flm pull` of this model
- **License:** Apache-2.0
- **FastFlowLM:** 1.0.16 or later (drafting beyond 1,024 tokens requires 1.0.17 or later)

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run gemma4-mtp:e4b
```

Server mode:

```shell
flm serve gemma4-mtp:e4b
```

🧪 **Smoke test** (one clear answer, long enough for many speculative steps):

```shell
flm run gemma4-mtp:e4b
>>> List the integers from 1 to 40 separated by commas, then write the word done.
```

Expected: `1, 2, 3, ..., 40` followed by `done`, at roughly 2x the speed of `gemma4-it:e4b` (~31 tok/s vs ~14.5 tok/s on Strix Point).

📊 **Measured** (AMD Ryzen AI 9 HX 370, Linux XRT, `--pmode performance`, greedy, `think=false`, `FLM_MTP_K=3`):

| Workload | Context | Plain (`FLM_DFLASH=0`) | MTP (`gemma4-mtp:e4b`) | Speedup |
|---|---:|---:|---:|---:|
| GSM8K 32-question suite (28/32 accuracy matched) | 1k | 14.29 tok/s | **26.54 tok/s** (AL 3.33) | **1.86x** |
| GSM8K 5-question check at default 32k context | 32k | 14.27 tok/s | **25.00 tok/s** (AL 3.16) | **1.75x** |
| Python code (`merge_sort`, 256 tokens) | 32k | 14.38 tok/s | **24.10 tok/s** | **1.68x** |
| Tool call (`get_weather`) | 32k | ~14.4 tok/s | **31.48 tok/s** | **2.18x** |
| Multi-turn chat: Turn 1 (prompt 41, +260 tok) | 32k | ~14.4 tok/s | **19.13 tok/s** | **1.33x** |
| Multi-turn chat: Turn 2 (prompt 335, +320 tok) | 32k | ~14.3 tok/s | **16.56 tok/s** | **1.16x** |
| [LongBench](https://huggingface.co/datasets/zai-org/LongBench) `qasper` (12 q, avg 4.5k prompt, QA F1 46.7 → 47.1) | 32k | 12.98 tok/s | **23.32 tok/s** | **1.80x** |
| [LongBench](https://huggingface.co/datasets/zai-org/LongBench) `lcc` (12 q, avg 7.5k prompt, Edit-Sim 59.9 → 60.2) | 32k | 11.71 tok/s | **20.92 tok/s** | **1.79x** |
| [LongBench](https://huggingface.co/datasets/zai-org/LongBench) `gov_report` (10 q, avg 8.9k prompt, 512 out, ROUGE-L 20.5 → 19.9) | 32k | 11.11 tok/s | **15.06 tok/s** | **1.36x** |
| [LongBench](https://huggingface.co/datasets/zai-org/LongBench) `hotpotqa` (12 q, avg 14.5k prompt, QA F1 34.2 → 34.2) | 32k | 11.57 tok/s | **20.63 tok/s** | **1.78x** |

📝 **Note:**

- **Long-context attention:** For prefixes up to 1,024 tokens, all four assistant attention layers run on the NPU (`mtp_attention.xclbin`). Beyond 1,024 tokens, sliding layers 0–2 remain on the NPU (512-token window) while full-attention layer 3 seamlessly switches to zero-copy AVX-512 host attention over the target's incrementally synced KV cache, keeping speculative speedup active up to the configured context length.
- **XRT and HRX parity:** Speculation works on both NPU runtimes (XRT and HRX) with matching output and speedup (e.g., ~31.6 tok/s on the smoke test on Linux HRX, with matching long-context speedups across both backends).
- **`FLM_MTP_K`:** overrides the draft length `K` in `1..7` (default `3`, emitting 1 to `K+1` tokens per verified step).
- **`FLM_DFLASH=0`:** turns MTP speculation off; the tag then decodes one token at a time identically to `gemma4-it:e4b`.
- Sampling, penalties, tool calls, and JSON structured output all run through the unified verification loop, so verified tokens follow the main model's distribution and active grammar. Speculation automatically pauses if acceptance drops below break-even and re-probes after 48 plain tokens.
- Greedy output can differ slightly from `gemma4-it:e4b` at BF16 near-ties because 8-row fused verification rounds differently from single-token decoding.
- `flm remove gemma4-mtp:e4b` removes **only the draft package** (~159 MB); `gemma4-it:e4b` stays installed.

---

## 🧩 Model Card: [gemma-4-E4B-it — MTP Flash](https://huggingface.co/google/gemma-4-E4B-it)

- **Type:** Any-to-Text (image, audio), single-turn, with speculative decoding
- **What it is:** [`gemma4-mtp:e4b`](#-model-card-gemma-4-e4b-it-with-the-mtp-assistant) built for the [Flash](https://fastflowlm.com/docs/models/flash/) serving style: the fast short-prompt prefill of `gemma4e-flash:e4b` paired with MTP speculative decoding. Every request starts from a clean KV state; a fixed system prompt is pinned and reused ([how flash models work in server mode](https://fastflowlm.com/docs/instructions/server/openapi/#-example-flash-models-single-turn-pinned-system-prompt))
- **Time to first token:** the same as `gemma4e-flash:e4b`, ~0.32 s for a short prompt (vs ~0.50 s on `gemma4-mtp:e4b`)
- **Decode speed:** ~24 to 25 tok/s on code and GSM8K math (vs ~14.4 tok/s plain)
- **Think / Vision / Audio:** as `gemma4e-flash:e4b`. Tool calling is not supported (any `tools` field is dropped). Images default to the smallest visual token budget (**70**) and audio is truncated to the **first 30 seconds**
- **Packages:** the same two downloads as `gemma4-mtp:e4b` (`Gemma4-E4B-IT-NPU2` and `Gemma4-E4B-MTP-NPU2`). Nothing new to download if you already have `gemma4-mtp:e4b`
- **Max / Default Context Length:** 1k tokens (fixed, matching `gemma4e-flash:e4b`)
- **License:** Apache-2.0
- **FastFlowLM:** 1.0.16 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run gemma4e-mtp-flash:e4b
```

Server mode:

```shell
flm serve gemma4e-mtp-flash:e4b
```

📝 **Note:**

- Because Flash context is fixed at 1,024 tokens, all four assistant attention layers stay on the NPU for the full lifetime of every request.
- `FLM_MTP_K`, `FLM_DFLASH=0`, sampling, and adaptive fallback behave the same as on [`gemma4-mtp:e4b`](#-model-card-gemma-4-e4b-it-with-the-mtp-assistant).
- `flm remove gemma4e-mtp-flash:e4b` removes **only the draft package** (`Gemma4-E4B-MTP-NPU2`, shared with `gemma4-mtp:e4b`); `gemma4-it:e4b` stays installed.
