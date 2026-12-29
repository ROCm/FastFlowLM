---
layout: docs
title: Local LLM Server Basics
nav_order: 0
parent: Local Server (Server Mode)
---

# 🧠 Understanding Local LLM Servers

This page explains the key concepts behind **Local LLM Servers**, including FastFlowLM (FLM) Server and others.  

## Keeping two chat models loaded

`flm serve <npu_model> <gpu_model>` (in either order) loads both models before it
answers the first request, and exits with the reason if they cannot stay loaded
together:

```shell
flm serve qwen3.5:4b qwen3.5-oga-hipep:9b
curl http://127.0.0.1:52625/api/ps   # both models, with details.device "npu" and "gpu"
```

With `flm serve --max-loaded-models 2` and at most one model tag, requests load
the models instead.

Explicitly name the NPU or GPU chat model in each request. A request that omits
`model` goes to the most recently used resident model; at first that is the
first model on the command line. Once both models are warm, two requests that
explicitly name models on different devices can generate at the same time,
streamed or not. Each can be a `POST /v1/chat/completions`, `/v1/messages` or
`/v1/responses` request, so these two run together:

```shell
curl http://127.0.0.1:52625/v1/messages -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5:4b", "max_tokens": 200, "messages": [{"role": "user", "content": "Hello"}]}'
curl http://127.0.0.1:52625/v1/responses -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5-oga-hipep:9b", "input": "Hello"}'
```

Requests on the same device queue in order. A model switch, an omitted model, or
another inference endpoint waits for exclusive access. The default
`--max-loaded-models 1` keeps turns serial.
`GET /api/ps` shows what is currently loaded;
`GET /v1/models` is the catalog, not the resident set.
On the legacy `GET /api/npu/status`, `active_requests` counts turns that hold
either device, including a reservation during a queued handoff. A single GPU
turn counts as one; two independent warm turns count as two.

The reference pair is `qwen3.5:4b` (NPU) and `qwen3.5-oga-hipep:9b` (GPU),
using their default cache and prefill settings and at most the package's
default context length. The pair and the headroom rule below apply on Windows
and on Linux. The peaks were measured on Windows, and the Linux path was
checked on one host, a Ryzen AI MAX+ 395 with the GPU model in VRAM.
`gemma3:4b` (NPU) and `gemma3-oga-hipep:4b` (GPU) are the other measured pair,
with the same default settings (measured on Windows only; not checked on Linux);
their incoming estimates are 13 and 14 GiB instead of the 10 and 16 GiB below. An
uncalibrated package, a larger context, explicit
cache/prefill overrides, an unknown memory reading or insufficient shared host
memory makes the server switch one model at a time instead; `flm serve` with two
models does not start in those cases. A new model on the
same device replaces its predecessor, unless that one holds a long, recent
conversation (see [Long conversations stay loaded](#long-conversations-stay-loaded)).
Eviction releases only the engine and its in-memory conversation state (with
`--kv-spill-dir`, its saved prompts are written to disk first): a later request
cold-loads an installed, compatible package without downloading it. There is no
idle timeout.

The Windows check uses the smaller of available physical memory and available
commit. On a 64 GB Ryzen AI Max+ 395, the standalone default-context loads
reduced available memory by about 5.6 GiB (NPU) and 9.3 GiB (GPU). The 10 and
16 GiB incoming estimates include room for future conversation slots; the check
also leaves 4 GiB for the resident's slots and 2 GiB for the host. These are
estimates, not allocator guarantees. On Linux the check uses `MemAvailable`
from `/proc/meminfo`; swap is not counted. The 10 and 16 GiB estimates were
measured on Windows and are used unchanged on Linux. The Linux reading does not
include GPU VRAM, which is where most of an APU's GPU model sits, and it does
not see a container or cgroup memory limit: a pair admitted against the host's
free memory can still be killed by the OOM killer inside a container with a
`--memory` limit. With `vm.overcommit_memory=2`, `CommitLimit - Committed_AS`
can be lower than `MemAvailable`, so a load the check admits can still fail.
That setting is uncommon on desktops. Without a supported host-memory reading,
the server logs the fallback and switches one model at a time. If that cold
load fails after memory was freed, the evicted model remains installed, not
resident. An unrelated failure during an admitted two-model load
does not cause the server to discard the peer or retry.

## Long conversations stay loaded

Every `flm serve`, with one chat model or two, keeps a loaded chat model that
holds a long, recent conversation: 32,768 cached tokens or more, and a request in
the last hour. A request that would unload it for another model gets HTTP 400,
which names the model and how long it stays protected.
`--hot-context-protect-tokens` and `--hot-context-idle-ttl` change the two
limits; `0` turns the protection off. `model: "auto"` requests use 8,192 tokens
and 15 minutes unless you set them (see
[Auto and the models already loaded](auto_model_routing.md#auto-and-the-models-already-loaded)).

With `--kv-spill-dir`, a request that names another model can still switch: the
server first writes the model's saved prompts to that folder, when they fit in
`--kv-spill-max-gb`. GPU models cannot save their cache, and an `auto` request
never unloads a protected model. The protection also ends early when newer
conversations push the long one out of the model's prefix slots
(`--prefix-slots`).

---

## 🔌 What is a Local Server?

The word “server” can be confusing. It can mean:

- **Server hardware**: a physical machine in a data center.
- **Server software**: a program that waits for requests (from another program) and responds to them.

A **local server** is simply **server software** that runs **on your own device** (like a laptop, desktop, or smartphone). It does **not** run in the cloud or on remote machines.

In short:

> **Local server = a background program on your device that handles requests.**

---

## 🧠 What is a Local LLM Server?

A **Local LLM Server** runs a **large language model (LLM)** entirely on your device.

It loads the model into memory and exposes it to apps through an API (usually the OpenAI-style API).

### 🔧 Real Examples of Local LLM Servers:

- **Ollama**
- **llama-cpp-server**

### ✅ Why Use a Local LLM Server?

Instead of directly adding the model to your app via C++ or Python, it’s often better to use a local server. Why?

| Benefit | Why It Matters |
|--------|----------------|
| **Easy integration** | No need to worry about device-specific code (CPU, GPU, NPU). Just send simple API calls. |
| **Saves memory** | The server loads the model **once** and shares it across apps. No need for every app to load its own copy. |
| **Cleaner architecture** | Keeps model logic (streaming, tool use, error handling) separate from your app logic. |
| **Cloud-to-local transition** | You can prototype your app using OpenAI cloud models, then later switch to a local model — without changing your code much. |

> In short: **Local LLM servers let your apps talk to big models running directly on your machine — cleanly and efficiently.**

---

## 🌐 What is the OpenAI API Standard?

Every LLM server — whether local or cloud — needs a way to receive prompts and return completions. That’s where **APIs** come in.

### ✅ The OpenAI API is the most common standard.

Why?

1. **Widely supported** by many local LLM servers.
2. **Used by many apps** (so it’s easy to plug in).
3. **Works for both local and cloud models**.

> Even though OpenAI runs their own cloud-based LLMs, their **API design is public** and **free to adopt**.

That means local servers like Ollama and FastFlowLM — and your own custom servers — can all **pretend to be OpenAI** to your app.

### 🔁 Why does this matter?

It makes switching between cloud and local effortless:

- You can build your app using OpenAI’s cloud models.
- Later, switch to a local LLM (for privacy, cost, or speed).
- Your app won’t need to change — it keeps using the same API.

---