---
layout: docs
title: Prefix Cache (Prompt Reuse)
nav_order: 12
parent: Local Server (Server Mode)
---

# 🗃️ Prefix Cache (Prompt Reuse)

Agents and chat apps send the same long system prompt and tool list with every request. Without a cache, FLM reads that whole prompt again each time, and on a 14k-token prompt that is 10 to 60 seconds before the first word appears.

The **prefix cache** lets `flm serve` remember what it already read. When a new request starts with text FLM has seen before, FLM picks up from where it left off and only reads what is new.

| Model | Same system prompt + tools, new user message (14k-token prompt) | |
|---|---|---|
| `qwen3.5:2b` | 12.1 s | **1.6 s** |
| `qwen3.5:4b` | 26.4 s | **2.0 s** |
| `qwen3.5:9b` | 37.7 s | **3.0 s** |
| `qwen3.6-moe:35b-a3b` | 63.0 s | **3.5 s** |

(Time to first token, measured on an NPU2 Linux machine: the first number is a cold prompt, the second is the same prompt with the shared part cached.)

The other supported models gain the same way. Measured on shorter prompts (about 1 to 2 k tokens), a cold prompt against the same prompt with its shared start cached:

| Model | Prompt | Cold | Cached |
|---|---|---|---|
| `gemma4-it:12b` | 2.2 k tokens | 9.3 s | **1.7 s** |
| `gpt-oss:20b` | 2.1 k tokens | 7.7 s | **1.5 s** |
| `gemma3:4b` | 2.2 k tokens | 3.3 s | **1.0 s** |
| `lfm2.5-tk:1.2b` | 2.0 k tokens | 1.4 s | **0.5 s** |
| `minicpm-v-4.7:1b` | 1.6 k tokens, with a picture | 1.3 s | **0.2 s** |
| `qwen3.8-mtp:27b` | 1.3 k tokens (shared system prompt only) | 16.5 s | **3.6 s** |

---

## ✅ Where it applies

| | Prefix cache |
|---|---|
| Models | **Qwen:** `qwen3.5:0.8b` / `2b` / `4b` / `9b`, `qwen3.5-dflash2:4b` / `9b`, `qwen3.6-moe:35b-a3b`, `qwen4:35b-a3b`, `qwen4-lowmem:35b-a3b`, `qwen4-dflash2:35b-a3b`, `qwen4-lowmem-dflash2:35b-a3b`, `qwen3:0.6b` / `1.7b` / `4b` / `8b`, `qwen3-it:4b`, `qwen3-tk:4b`, `qwen2.5-it:3b`, `qwen3vl-it:4b`, `qwen2.5vl-it:3b`, `qwen3.8-mtp:27b` and `qwen3.8-dflash2:27b` (the shared start only, see below)<br>**Ornith:** `ornith1.5:9b`, `ornith1.5-dflash:9b`<br>**Llama and DeepSeek:** `llama3.2:1b` / `3b`, `llama3.1:8b`, `deepseek-r1:8b`, `deepseek-r1-0528:8b`<br>**Phi and Nanbeige:** `phi4-mini-it:4b`, `nanbeige4.1:3b`<br>**EXAONE:** `exaone3.5:2.4b`, `exaone3.5-q80:2.4b`<br>**LFM:** `lfm2:1.2b`, `lfm2:2.6b`, `lfm2-trans:2.6b`, `lfm2.5-it:1.2b`, `lfm2.5-tk:1.2b` / `2.6b`, `lfm3:1.7b`, `lfm3-dspark:1.7b`<br>**gpt-oss:** `gpt-oss:20b`, `gpt-oss-sg:20b`<br>**Gemma:** `gemma3:1b`, `gemma3:4b`, `medgemma:4b`, `medgemma1.5:4b`, `translategemma:4b`, `gemma4-it:e2b` / `e4b` / `12b` / `26b-a4b`, `gemma4-mtp:e4b`, `nemotron3.5-bolt:e4b`, `nemotron3.5-bolt-dflash:e4b`<br>**MiniCPM:** `minicpm-v-4.7:1b`, `minicpm-v-4.7-bf16:1b`, `minicpm-v-4.7-q80:1b` (with batching off), `minicpm-v-4.7-moe:35b-a3b`, `minicpm-ocr:1.0`, `minicpm5:15b-a2.5b`<br>**Inkling, Muse Glimmer and Flint:** `inkling-2:mini`, `inkling-2-dflash2:mini`, `muse-glimmer1.5:30b`, `muse-glimmer1.5-dflash2:30b`, `flint1.1:40b-a2.5b`<br>**Hy-Memory and Sweep Next-Edit:** `hy-memory:30b-a3b`, `sweep-next-edit:0.5b` / `1.5b`<br>**Bonsai:** `bonsai2.5:27b` |
| Endpoint | `POST /v1/chat/completions` of `flm serve` (what Hermes, Open WebUI and most agents use), streaming or not |
| Not covered | `flm run` (CLI mode) and the Ollama endpoints `/api/chat` and `/api/generate`, which keep the older single-checkpoint reuse, and `POST /v1/completions`. A request on `/v1/completions` or on an Ollama endpoint also empties the prefix cache, so a client that mixes these with `/v1/chat/completions` loses its cached prompts. |

Not covered: the single-turn models (`hy-mt2-flash`, `hy-mt3-flash`, `qwen3vl-flash`, `gemma4e-flash`, `gemma4e-mtp-flash`, `nemotron3.5-bolt-dflash-flash`: they take one request and pin their system prompt, so there is nothing to reuse), the developer-preview `*-core` backends, and the speech, embedding and robotics models. They are unchanged.

It is on by default. Nothing to configure for a single chat or agent.

---

## ⚙️ Options

```shell
flm serve qwen3.5:4b --prefix-cache-mb 8192 --prefix-slots 16
```

| Option | Default | What it does |
|---|---|---|
| `--prefix-cache-mb N` | `4096` | The most host (CPU) memory, in MiB, that saved prompts may use. It is a limit, not a reservation: memory is taken only when a prompt is saved, and given back when it is dropped. |
| `--prefix-slots N` | `8` (at most `32`) | How many saved prompts to keep. `0` turns the prefix cache off. |
| `--prefix-min-gain N` | `128` | After a request, its prompt is saved only if it is at least `N` tokens longer than a saved prompt that already covers it; otherwise the next request resumes from the older one and re-reads the difference. `0` saves every prompt. See [Tuning `--prefix-min-gain`](#tuning---prefix-min-gain). |
| `--prefix-min-boundary N` | `512` | The system prompt and tools get a saved copy of their own, which every request that starts with them resumes from, only when they are at least `N` tokens long. `0`: any length. See [Single requests that share a long text](#single-requests-that-share-a-long-text). |
| `--kv-spill-dir PATH` | off | When the server unloads a model to load another one, write its saved prompts to this folder, and read them back when the model is loaded again. See [Switching models](#switching-models---kv-spill-dir). |
| `--kv-spill-max-gb N` | `8` | The most disk space, in GB, that the files in `--kv-spill-dir` may take. |
| `FLM_DISABLE_PREFIX_SLOTS=1` | off | Environment variable that also turns it off (useful to compare against a cold run). |

When the first prompt is saved, the server logs what a prompt costs and the limits in force:

```text
[FLM]  Prefix cache: up to 8 snapshots in 4096 MiB (a saved row costs 32 KiB, a snapshot's state 49 MiB)
```

### Single requests that share a long text

A saved prompt is reused only when the new prompt starts with **all** of it. A conversation gets that for free: each turn starts with the turn before. Independent requests do not: a pipeline that sends one system message and one user message per request (classification, extraction, RAG with a fixed document) never sends a prompt that starts with an earlier whole prompt, so the only part it can reuse is the **shared start** FLM saves at the end of the system prompt and tools.

So **put the text your requests share into the system message**, and the part that changes into the user message. With a 420-token system prompt and a 600-token block at the start of every user message (the same for every request), each request read all ~1050 tokens again; with that block moved into the system message, every request resumes at the end of it and reads only its own 60 to 340 tokens.

The shared start is saved only when it is at least `--prefix-min-boundary` tokens long (default `512`): below that, reading it again is cheap. When single requests share much more than their system prompt, the server says so once, and `usage.flm_prefix_cache.hint` says it in every such response:

```text
[FLM]  Prefix cache: the prompt shares 1020 tokens with a saved one, but only its system prompt and tools (420 tokens) can be saved as a shared start, and only when at least 512 tokens long (--prefix-min-boundary). Put the text requests share in the system message, or lower --prefix-min-boundary (logged once)
```

When the system prompt itself is what your requests share and it is shorter than 512 tokens, `--prefix-min-boundary 256` (or `0`) saves it too. Each saved shared start costs a slot and its memory like any saved prompt; it is dropped last, after every saved reply. The same minimum applies to the history before the last user turn (see How it works below).

### Tuning `--prefix-min-gain`

Every saved prompt costs a copy of the model's state out of the NPU and host memory, and when memory or slots run out it pushes an older prompt out. When a conversation grows by only a few tokens per turn, saving every turn would fill the cache with near-copies of each other. `--prefix-min-gain N` skips a save unless the new prompt adds at least `N` tokens over a saved prompt that already covers it. The server logs it when it skips:

```text
[FLM]  Prefix cache: not saved, only 70 tokens past slot 3 (needs 128, --prefix-min-gain)
```

The price of a skip is that the next request resumes from the older saved prompt and has to read the difference again, which is always **less than `N` tokens** (about a second at most for `N = 512` on a 2B model reading about 700 tokens/s).

| `N` | Effect | Use it when |
|---|---|---|
| `0` | Every prompt is saved: least to re-read per turn, most copying and evictions (83 saves in the test below, as fast as `64`) | A few conversations, plenty of memory and slots |
| `64` | As fast as `0` with a few fewer saves | Same as `0` |
| **`128` (default)** | About 20% fewer saves than `64` for about 0.5% more turn time | Most setups |
| `256` | About 30% fewer saves, about 2% more turn time | Many agents or large prompts, memory or `--prefix-slots` is tight |
| `512` and above | About 45% fewer saves but 7% or more turn time | Rarely worth it: only when copying the state is slower than re-reading `N` tokens (very large models, very slow memory) |

Measured with 6 interleaved agents (own 2.5k-token system prompt, 10 turns each, tool results of 30 to 1500 tokens, plus title-style side calls) on `qwen3.5:2b`, 16 slots, two runs averaged. Turn time is relative to `N = 64`:

| `N` | Saves | Evictions | Cache hit | Turn time |
|---|---|---|---|---|
| 0 (one run) | 83 | 67 | 86.0% | 1.00 |
| 64 | 78 | 62 | 84.3% | 1.00 |
| 128 | 64 | 48 | 83.5% | 1.006 |
| 256 | 56 | 40 | 82.6% | 1.02 |
| 512 | 44 | 28 | 79.8% | 1.07 |
| 1024 | 37 | 21 | 75.3% | 1.15 |

With fewer slots than conversations (8 slots for 6 agents here) the cache thrashes and `N` made no difference to the time. A synthetic workload on one model: measure your own agents (`usage.prompt_tokens_details.cached_tokens` and the time to first token, see below) before moving far from the default.

### How much memory does it need?

A saved prompt costs a fixed amount per model plus an amount per token:

| Model | Per saved token | Fixed per saved prompt | One 15k-token conversation |
|---|---|---|---|
| `qwen3.5:0.8b` / `2b` | 12 KiB | 18 MiB | about 195 MiB |
| `qwen3.5:4b` / `9b`, `qwen3.5-dflash2:4b` / `9b` | 32 KiB | 49 MiB | about 511 MiB |
| `qwen3.6-moe:35b-a3b` | 20 KiB | 61 MiB | about 350 MiB |

The other models:

| Model | Per saved token | Fixed per saved prompt | One 4 k-token prompt |
|---|---|---|---|
| `llama3.2:1b` | 32 KiB | none | about 128 MiB |
| `llama3.2:3b` | 112 KiB | none | about 448 MiB |
| `llama3.1:8b`, `deepseek-r1:8b` | 128 KiB | none | about 512 MiB |
| `deepseek-r1-0528:8b`, `qwen3:4b` / `8b`, `qwen3-it:4b`, `qwen3-tk:4b`, `qwen3vl-it:4b` | 144 KiB | none | about 576 MiB |
| `qwen3:0.6b` / `1.7b` | 112 KiB | none | about 448 MiB |
| `qwen2.5-it:3b`, `qwen2.5vl-it:3b` | 36 KiB | none | about 144 MiB |
| `phi4-mini-it:4b` | 128 KiB | none | about 512 MiB |
| `nanbeige4.1:3b` | 64 KiB | none | about 256 MiB |
| `exaone3.5:2.4b`, `exaone3.5-q80:2.4b` | 75 KiB | none | about 300 MiB |
| `lfm2:1.2b`, `lfm2.5-it:1.2b`, `lfm2.5-tk:1.2b` | 12 KiB | under 1 MiB | about 48 MiB |
| `lfm2:2.6b`, `lfm2-trans:2.6b`, `lfm2.5-tk:2.6b` | 16 KiB | under 1 MiB | about 64 MiB |
| `gpt-oss:20b`, `gpt-oss-sg:20b` | 24 KiB | 3 MiB | about 99 MiB |
| `gemma3:1b` | 4 KiB | 11 MiB | about 27 MiB |
| `gemma3:4b`, `medgemma:4b`, `medgemma1.5:4b`, `translategemma:4b` | 20 KiB | 116 MiB | about 196 MiB |
| `gemma4-it:e2b` | 6 KiB | 6 MiB | about 30 MiB |
| `gemma4-it:e4b`, `nemotron3.5-bolt:e4b` | 16 KiB | 20 MiB | about 84 MiB |
| `gemma4-it:12b` | 16 KiB | 320 MiB | about 384 MiB |
| `minicpm-v-4.7:1b` | 12 KiB | 18 MiB | about 66 MiB |
| `qwen3.8-mtp:27b`, `qwen3.8-dflash2:27b` | 84 KiB | 151 MiB | about 487 MiB |

(Measured from the server log for the models we ran; the 3B and 8B Llama and the 0.6B to 8B Qwen3 sizes follow from the model shape.) `qwen3.8-mtp:27b` keeps fewer and smaller defaults, 4 saved prompts in 1536 MiB, because each saved prompt is large; `--prefix-slots` and `--prefix-cache-mb` still override them.

Conversations that share a system prompt share its saved copy, so one agent with several sub-agents costs much less than the same number of unrelated conversations.

Measured with four unrelated 15k-token conversations taking turns and default options, the whole server process (model included) peaked at about 9 GB on `qwen3.5:4b` and about 12 GB on `qwen3.5:9b`.

**Rules of thumb**

- One agent, or a few agents sharing a system prompt: the defaults are enough.
- Several *unrelated* long conversations (different system prompts): each needs up to two saved prompts (its system + tools, and its latest turn). With the default 8 slots about four conversations stay cached; raise `--prefix-slots` (and `--prefix-cache-mb`) for more.
- If one prompt is bigger than `--prefix-cache-mb`, it is not saved and the server says so:

  ```text
  [WARNING]  Prefix cache: a 140000-token prompt needs 4424 MiB, more than --prefix-cache-mb (4096 MiB); it is not saved. Raise --prefix-cache-mb to reuse prompts this long.
  ```

When a limit is reached, FLM drops the least useful saved prompt first: older replies of a conversation that has a newer one, then the least recently used reply, and only then a shared start that nothing depends on (a system-prompt copy, or a history shared by prompts which differ in their last message, see How it works below). A history is kept over every reply, so a workload with many different histories (edited messages, agents which branch) leaves fewer slots for replies; raise `--prefix-slots` (and `--prefix-cache-mb`) for it.

### Switching models (`--kv-spill-dir`)

The saved prompts live in the memory of the loaded model. When a request names another model, the server unloads the current one (with the default `--max-loaded-models 1`) and its saved prompts are lost, so an agent that switches between two models reads its whole system prompt again after every switch. With `--kv-spill-dir` the server writes them to a folder when it unloads the model, and reads them back when the model is loaded again. The folder is created if it does not exist.

Linux:

```shell
flm serve qwen3:0.6b --kv-spill-dir /var/tmp/flm-kv --kv-spill-max-gb 16
```

Windows:

```powershell
flm serve qwen3:0.6b --kv-spill-dir C:\flm-kv --kv-spill-max-gb 16
```

The log calls the saved prompts *prompt snapshots*:

```text
[FLM]  KV spill: an unloaded model's prompt snapshots wait in /var/tmp/flm-kv (up to 16 GB)
[FLM]  KV spill: wrote 2 prompt snapshots of qwen3:0.6b (998 MiB) in 409 ms
[FLM]  KV spill: read back 2 prompt snapshots of qwen3:0.6b (998 MiB) in 689 ms
```

In a test with a 9,400-token system prompt and tools, switching between `qwen3:0.6b` and `qwen3.5:0.8b` on every request, the first token of each request after a switch came in 3.9 s instead of 10.2 s (`qwen3:0.6b`) and 2.3 s instead of 6.7 s (`qwen3.5:0.8b`), with the same replies.

To check that it works, switch to another model and back, then send the next message of the same chat. The log shows `KV spill: read back ...` when the model loads, and the response's `usage.prompt_tokens_details.cached_tokens` is close to the length of the previous prompt instead of 0 (see [How to see that it works](#-how-to-see-that-it-works)).

- **What is kept.** Every saved prompt of the unloaded model up to `--kv-spill-max-gb`: the shared starts (system prompt + tools) first, then the conversations, most recently used first; the ones that do not fit are left out and the log says how many. When the files of several models go over the budget, the oldest files are deleted first.
- **Same model and settings only.** A file is read back only by the same model, from the same model files, with the same `--ctx-len` and the same FLM version. Otherwise it is ignored (the log says why) and the model starts with an empty cache, as without the option. A damaged snapshot is skipped and the others are still read back.
- **Read once.** A file is deleted when it is read back; the next unload writes a new one.
- **Kept only while the server runs.** The files go in a folder of their own (`flm-<process id>` inside `--kv-spill-dir`), which the server deletes when it stops. A folder left by a server that crashed is deleted by the next server started with the same `--kv-spill-dir`. Only the `.kvspill` files are deleted; anything else in the folder is left alone.
- **Disk.** Writing and reading the files takes time in proportion to their size, so a fast local SSD is best. The files hold the model's state for your prompts, from which their text can partly be recovered: use a folder that only your user can read.
- **Which models.** Every model listed in [Where it applies](#-where-it-applies), and any mix of them (each model has its own file). Models outside that list, and the `-oga-hipep` models (GPU), have no prefix cache, so there is nothing to write. A model whose engine cannot write its state (an older engine library) logs a warning when it is unloaded and starts with an empty cache when it comes back.
- **Several models loaded.** A model is written to the folder only when the server unloads it. With `--max-loaded-models 2`, a model that stays loaded keeps its saved prompts in memory and nothing is written for it.
- **Long conversations.** Without this option, a model that holds a long, recent conversation (by default 32,768 cached tokens or more, and a request in the last hour) is not unloaded for a request that names another model: that request gets HTTP 400. With it, the server writes the saved prompts first and then switches, when they fit in `--kv-spill-max-gb`. A `model: "auto"` request has its own limits (by default 8,192 cached tokens and 15 minutes; see [Auto and the models already loaded](auto_model_routing.md#auto-and-the-models-already-loaded)) and never unloads a model they protect, with or without this option. See [Long conversations stay loaded](basics.md#long-conversations-stay-loaded).

---

## 🔍 How to see that it works

The response reports how much of the prompt came from the cache:

```json
"usage": {
  "prompt_tokens": 14046,
  "prompt_tokens_details": { "cached_tokens": 14012 }
}
```

The server log shows each decision:

```text
[FLM]  No saved prefix matches: no snapshots saved yet; prefilling 1074 tokens        <- first request: nothing to reuse
[FLM]  Prefix cache: saved slot 10 (boundary, 992 tokens, from row 0, 80 MiB)         <- the shared start: system prompt + tools
[FLM]  Prefix cache: resuming at 992 of 1074 tokens, from slot 10 (boundary, 8 saved) <- the next request reuses it
[FLM]  Prefix cache: dropping slot 134, the least recently used end snapshot (1097 tokens)
```

Each `/v1/chat/completions` response also carries what the cache did for it in `usage.flm_prefix_cache` (an FLM extension that OpenAI clients ignore): `lookup` (`hit` or `miss`), the `slot` and `slot_type` it resumed from (`boundary` is a shared start, `end` a whole earlier prompt) and `matched_tokens`, or the `miss_reason`; the snapshots it `saved` and `dropped`, how full the cache is, and a `hint` when the cache could serve requests like it better. Models that save the shared start only (`qwen3.8-mtp:27b`, `qwen3.8-dflash2:27b`) add `"end_snapshots": false`.

---

## 🧠 How it works

1. While FLM reads a prompt it saves a **snapshot** of the model's state at the end of the system prompt and tools (when they are at least `--prefix-min-boundary`, 512 tokens long), and another one at the end of the prompt. When the prompt before shared everything up to the last user turn (a user message, or tool results) and went on with another one, it also saves one at the start of that turn. This snapshot serves prompts which share everything but their last message, like the same few-shot examples or the same document followed by different questions. A chat, whose every turn only continues the turn before, does not save it, since saving it needs a prefill pass of its own. It is saved only when it is at least `--prefix-min-boundary` (512) tokens into the prompt and adds at least `--prefix-min-gain` tokens to the system prompt snapshot and to what the prompt resumed from. FLM compares a prompt only with the prompt just before it, so two prompts with the same history have to come one after the other: with a request in between (a title call, another conversation), or with two sets of examples used in turn, it is not saved.
2. For a new request, FLM looks for the **longest saved snapshot whose text is exactly the beginning of the new prompt**. It restores that snapshot and reads only the rest.
3. Snapshots are matched on the exact tokens, so two different conversations that start with the same system prompt reuse the same snapshot of it. Images are matched by their content: the same picture is reused, a different picture is read again (the text before it is still reused).
4. A short request with its own system prompt (for example the title call some agents send after each turn) does not erase the snapshots of the main conversation.

Real **Hermes** runs (official Docker image), average time to first token per request, stock FLM v1.0.10 against this cache:

| Model | Multi-agent (3 parallel sub-agents) | Chat, 4 turns |
|---|---|---|
| `qwen3.5:2b` | 8.4 s → **4.6 s** | 5.4 s → **3.2 s** |
| `qwen3.5:4b` | 17.8 s → **7.1 s** | 12.1 s → **6.9 s** |
| `qwen3.5:9b` | 27.4 s → **12.8 s** | 17.4 s → **9.8 s** |
| `qwen3.6-moe:35b-a3b` | 48.4 s → **24.7 s** | 30.7 s → **18.6 s** |

In the multi-agent runs the first sub-agent reads the shared system prompt and its siblings reuse it, and the parent agent resumes its own earlier prompt after the sub-agents finish (Qwen3.6: 9.5 s instead of 61 s).

---

## ⚠️ Limits to know about

- **The match is exact and from the start.** Anything that changes the early part of the prompt (a timestamp in the system prompt, tools listed in a different order, an edited system message) breaks the match at that point and everything after it is read again. Keep the system prompt and tool list **identical and in the same order** between requests, and put anything that changes (dates, per-request data) at the end.
- **A repeated identical request** does not resume at its full length: FLM must read at least one token to produce an answer, so a retry resumes at the end of the system prompt + tools.
- **Short side calls are not saved.** A reply is only saved if it adds at least `--prefix-min-gain` (128) tokens over a snapshot that already covers it, so short side requests cannot push out a long conversation. In exchange, the next turn of a very short chat may read up to 128 more tokens.
- **Text shared inside the user message is not reused across single requests.** Only the system prompt and tools are saved as a shared start; see [Single requests that share a long text](#single-requests-that-share-a-long-text).
- **Qwen3.6 after a tool loop.** Qwen3.6's chat template rewrites the earlier assistant messages (their reasoning blocks) as soon as a newer user message arrives. After a tool-using turn, a new user message can therefore only reuse the system prompt and the first user message, not the whole history. No prompt cache can do better with this template; without the prefix cache nothing is reused.
- **Answers are not bit-for-bit identical to a cold run.** Resuming from a snapshot gives the same quality, but with greedy decoding some answers differ in wording (for example the order of a list) from what the same prompt gives when read from scratch: about 1 in 5 on Qwen3.5 and about 1 in 3 on Qwen3.6 in our replay tests. The cache that came before it behaves the same way.
- **Hermes sub-agents.** Sub-agents reuse the parent's system-prompt snapshot only when every task's `context` field is empty. A per-task context is placed in the sub-agent's system prompt, which makes each sub-agent a different prompt that is read from scratch. Larger models (4B and up) leave it empty in practice; `qwen3.5:2b` sometimes fills it in.
- **Qwen3.8-27B keeps the shared start only.** A saved prompt of this model is large (about 150 MiB plus 84 KiB per token), so it saves the shared start of a conversation (system prompt + tools, and the history before the last user turn) and nothing after it, for text prompts. A conversation that keeps going is still continued from the end of its last turn with the older single-checkpoint reuse, as before; the saved system prompt is used when another conversation ran in between, so several agents that share one system prompt do not read it again each time.
- **Gemma 3 has no shared system-prompt snapshot.** Its chat template puts the system prompt inside the first user turn, so two conversations that differ in their first message have no text in common to save as a shared start. Each conversation still reuses its own earlier turns.
- **Models with a sliding window or a convolution state** (Gemma 3 and 4, gpt-oss, the LFM2 family) save a state that cannot be rewound, so a saved prompt is resumed only when the new prompt starts with all of it, and a prompt that shares just the first part of a saved one resumes at the saved system-prompt start instead.
- **Pictures and audio.** The Qwen-VL models, Qwen3.5, Qwen3.6, Qwen4, Ornith, Gemma 3, Inkling-2, Muse Glimmer (not with a video), MiniCPM-V and MiniCPM-OCR reuse prompts that contain pictures. The Gemma 4 models (and the `nemotron3.5-bolt` model built on them) reuse text prompts through the prefix cache; a prompt with a picture or audio keeps the older single-checkpoint reuse. `qwen3.8-mtp:27b` and `qwen3.8-dflash2:27b` are text only.
- **Platforms.** Tested on Linux with the XRT backend. The Windows and HRX builds contain the same code but have not been run.

---

## 🛠️ Troubleshooting

| You see | Likely cause | What to do |
|---|---|---|
| `cached_tokens` is always `0` | The start of the prompt changes between requests, or the request went to an Ollama endpoint / `flm run` | Compare two requests' system prompt and tools; use `/v1/chat/completions` |
| Every request logs `No saved prefix matches` after a few conversations | More conversations than `--prefix-slots` or `--prefix-cache-mb` allow | Raise `--prefix-slots` (up to 32) and `--prefix-cache-mb` |
| After switching back to a model, its first request reads the whole prompt again | The saved prompts are dropped when a model is unloaded | Start the server with `--kv-spill-dir` (see [Switching models](#switching-models---kv-spill-dir)), or keep both models loaded with `--max-loaded-models 2` if one is on the GPU |
| Single requests log `no snapshot is a prefix of the prompt (longest common prefix N tokens)`, or resume at the system prompt while sharing much more | The shared text is in the user message, or the system prompt is shorter than `--prefix-min-boundary` (512 tokens) | Move the shared text into the system message; or lower `--prefix-min-boundary`. See [Single requests that share a long text](#single-requests-that-share-a-long-text) |
| `[WARNING] Prefix cache: a N-token prompt needs ...` | One prompt alone is bigger than `--prefix-cache-mb` | Raise `--prefix-cache-mb` |
| Want to compare against no cache | | `flm serve <model> --prefix-slots 0` |
