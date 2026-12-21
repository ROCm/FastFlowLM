---
layout: docs
title: Muse Glimmer
nav_order: 25
parent: Models
---

## 🧩 Model Card: [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)

- **Type:** Image-Text-to-Text (Vision, dense 30B: 52 layers, three sliding-window layers per full-attention layer; images and video)
- **Think:** Always (the model reasons before every answer; `reasoning_effort` sets how much, see below)
- **Tool Calling Support:** Yes
- **Prefix cache (server mode):** Yes, saved prompts are reused (see [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/))
- **Base Model:** [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
- **Quantization:** Q4_K (Meta's quantization-aware-trained weights, used as released), BF16 vision tower
- **Max Context Length:** 1M tokens (tested up to 32k)
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **FastFlowLM:** 1.0.17 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run muse-glimmer1.5:30b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve muse-glimmer1.5:30b
```

> 📝 NOTE
>
> - **Memory:** the package is 22 GB and the model needs about 30 GB of memory in FLM with images or video (22 GB for text only) (more at long context). Use a system with **64 GB of RAM or more**: the NPU can only use about half of the system memory, so 32 GB machines cannot load it.
> - **Requires FastFlowLM v1.0.17 or later.**

### 🧠 Thinking

Muse Glimmer 1.5 always thinks first: the reasoning goes to `reasoning_content` in server mode, the answer to `content`. Leave room for both in `max_tokens`.

In server mode, `reasoning_effort` sets the model's reasoning strength: `low`, `medium`, `high` or `xhigh` (default). `none` and `minimal` mean `low`, `max` means `xhigh`. Turning thinking off (`think: false`, or `/think` in the CLI) selects `low`, which still thinks, briefly.

```json
{"model": "muse-glimmer1.5:30b", "reasoning_effort": "low", "messages": [{"role": "user", "content": "Hi"}]}
```

- **Long documents:** at `xhigh` the model often starts its reasoning by quoting the document back, which can take thousands of tokens before the answer. For questions about long texts, ask for `low` or `medium`.
- **History:** as for every model in FastFlowLM, the reasoning of earlier assistant turns is not sent back to the model (see [Reasoning and Tools](https://fastflowlm.com/docs/instructions/server/reasoning_and_tools/)).

### 🖼️ Images

Each image is resized, keeping its aspect ratio, to a grid of 28 × 28 pixel cells; every cell is one image token, up to 1,024 tokens per image (about 896 × 896 pixels; `FLM_MUSE_IMAGE_MAX_TOKENS` raises it up to 4,096). A 640 × 480 photo is 391 tokens; a 1,024-token image is encoded in about 1.6 s.

🖼️ In CLI mode, attach an image with:

```shell
/input "path/to/image.png" What is in this picture?
```

Server mode, OpenAI-compatible:

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:52625/v1", api_key="flm")
img = base64.b64encode(open("photo.jpg", "rb").read()).decode()
r = client.chat.completions.create(
    model="muse-glimmer1.5:30b",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Describe this image in one sentence."},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img}}]}],
    max_tokens=2048)
print(r.choices[0].message.content)
```

### 🎞️ Video

Server mode reads a video given as a `video_url` content part: `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}` (also `video/webm`, `video/quicktime`, `video/x-matroska` and `image/gif`, at most 32 MB), or `{"type": "video_url", "video_url": {"frames": ["data:image/png;base64,...", ...]}}` (PNG, JPEG or WebP frames of one size). Paths and web addresses are refused.

- The clip is sampled at 2 frames per second, spread over the whole clip, at most 32 frames (`FLM_MUSE_VIDEO_MAX_FRAMES` raises it, up to 600). Frames go in pairs; each pair is one grid of 56 × 56 pixel cells, at most 256 tokens, with its time stamp.
- A 10-second 640 × 480 clip is 20 frames, 10 pairs of 108 tokens.
- **Encoded videos need the FFmpeg shared libraries** (`libavformat`, `libavcodec`, `libavutil`, `libswscale`, FFmpeg 6, 7 or 8; FastFlowLM does not ship them and loads them the first time a video arrives). Without them a request with an encoded video is refused with `422`; images and frame lists keep working. Ubuntu / Debian: `sudo apt install libavformat60 libavcodec60 libavutil58 libswscale7`; Fedora: `sudo dnf install ffmpeg-free-libs`; Windows: put an LGPL shared build of FFmpeg (`avformat-*.dll`, `avcodec-*.dll`, `avutil-*.dll`, `swscale-*.dll`) next to `flm.exe`, or point `FLM_FFMPEG_DIR` at its folder.
- The model reasons longer about images and videos (often 400 to 1,100 tokens at the default `xhigh`): leave room in `max_tokens`, or ask for a lower `reasoning_effort`.

ℹ️ Released under the [Apache License 2.0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/LICENSE), together with Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/USAGE_POLICY.md) (a list of prohibited uses).

---

## 🧩 Model Card: [Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) with the [DFlash 2 draft](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)

- **Type:** Image-Text-to-Text, with speculative decoding
- **What it is:** the same model as [`muse-glimmer1.5:30b`](#-model-card-meta-modelsmuse-glimmer-15-30b-gguf), decoded with Meta's DFlash 2 draft (`Muse-Glimmer-1.5-30B-assistant`). The draft reads features of five layers of the main model, writes a block of 7 tokens in one pass and picks one coherent path through its top candidates; the NPU checks all 7 (and the last token) in one 8-row pass
- **Speed:** 2.5x the decode speed of `muse-glimmer1.5:30b` over 104 mixed prompts (8.7 against 3.5 tokens per second; math and tool calls about 4x) ([benchmarks](https://fastflowlm.com/docs/benchmarks/muse-glimmer1.5_results/))
- **Think / Tool Calling / Vision / Video / Prefix cache:** as `muse-glimmer1.5:30b`
- **Packages:** two downloads. The main weights are the `muse-glimmer1.5:30b` package (`Muse-Glimmer-1.5-30B-NPU2`); the draft is [`Muse-Glimmer-1.5-30B-DFlash2-NPU2`](https://huggingface.co/FastFlowLM/Muse-Glimmer-1.5-30B-DFlash2-NPU2) (1822 MiB). `flm pull muse-glimmer1.5-dflash2:30b` downloads whichever is missing
- **Draft:** 5 layers, Meta's quantization-aware-trained Q4_K weights (from the [GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)), a 65,536-token output vocabulary (the tokens that make up almost all replies) (the main model still checks every token over the full vocabulary)
- **Default Context Length:** 32k tokens ([change default](https://fastflowlm.com/docs/instructions/cli/#-change-default-context-length-max))
- **License:** the draft is [Apache-2.0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/blob/main/LICENSE) with Meta's [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/blob/main/USAGE_POLICY.md), as the main model
- **FastFlowLM:** 1.0.17 or later

▶️ Run with FastFlowLM in PowerShell:

```powershell
flm run muse-glimmer1.5-dflash2:30b
```

▶️ Serve with FastFlowLM in PowerShell:

```powershell
flm serve muse-glimmer1.5-dflash2:30b
```

🧪 **Smoke test** (a predictable answer, long enough for many speculative steps):

```shell
flm run muse-glimmer1.5-dflash2:30b
>>> Write a Python function that checks whether a number is prime.
```

Expected: a correct function with a docstring, decoding about 2.8x faster than with `muse-glimmer1.5:30b`.

📝 **Note:**

- **Memory:** about 2 GB more than `muse-glimmer1.5:30b` (the draft's weights and its 2048-token window); a system with 64 GB of RAM or more.
- Every step drafts 7 tokens and checks them together; the model keeps the longest prefix it agrees with plus one token of its own (1 to 8 tokens per step). Sampling, penalties and `tool_choice` / `response_format` grammars apply to every checked position exactly as in plain decoding, so the reply follows the request as without speculation.
- Greedy output can differ from `muse-glimmer1.5:30b` at near-ties: the NPU checks 8 positions in one pass, which rounds differently from decoding one token at a time. Accuracy is the same: against the BF16 model, mean KL divergence 0.0244 and the same top token at 95.0% of the positions (`muse-glimmer1.5:30b`: 0.0238 and 95.1%) ([benchmarks](https://fastflowlm.com/docs/benchmarks/muse-glimmer1.5_results/)).
- Speculation is only worth it when the draft is right often enough: after 8 steps of a reply with too few tokens per step, the engine decodes the rest of that reply one token at a time.
- The draft sees the last 2048 tokens of the conversation. After a saved prompt is reused (server mode prefix cache) it starts without the reused part and fills up again from the tokens that follow, so the first steps accept less.
- Long context gains less: with 25k tokens of context the tag decodes about 1.5x to 2.1x as fast as `muse-glimmer1.5:30b`.
- `FLM_DISABLE_SPECULATION=1` in the environment loads the draft but decodes one token at a time: the tag then answers exactly like `muse-glimmer1.5:30b`.
- Part of each step runs on the CPU, so heavy foreign CPU load slows decoding. Speculative decoding needs the XRT runtime; under HRX the tag decodes one token at a time.
- `flm remove muse-glimmer1.5-dflash2:30b` removes only the draft package; `muse-glimmer1.5:30b` stays installed.

---
