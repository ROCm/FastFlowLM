---
layout: docs
title: Local Server (Server Mode)
parent: Instructions
nav_order: 7
has_children: true
---

# Local Server (Server Mode)

## Activate "Server Mode" 

Open PowerShell and enter:

```powershell
flm serve llama3.2:1b
```

You can choose to change the server port (default is 52625) by going to **System Properties** → **Environment Variables**, then modifying the value of `FLM_SERVE_PORT`.

> ⚠️ **Be cautious**: If you update this value, be sure to change any higher-level port settings in your application as well to ensure everything works correctly.

## NPU Model Loading Behavior

FLM can keep one NPU model loaded per type at a time:

- `asr`
- `llm`
- `embedding`
- `decision` (`--decision d3:lite`, the System One API; see [Decision model](#decision-model-system-one) below)
- `tts` (`--tts qwen3-tts:1.7b-customvoice`, text to speech over `POST /v1/audio/speech`; see [Qwen3-TTS](https://fastflowlm.com/docs/models/qwen3-tts/))

Different model types can run together (for example, one LLM and one embedding model). To keep an NPU and a GPU chat model loaded together, name both: `flm serve <npu_model> <gpu_model>` (see [Keeping two chat models loaded](basics.md#keeping-two-chat-models-loaded)). A request for another LLM can unload the loaded one, but not while that one holds a long, recent conversation (see [Long conversations stay loaded](basics.md#long-conversations-stay-loaded)).

### Load several model types in one server process (default port)

```shell
flm serve lfm2:1.2b -e embed-gemma:300m
flm serve lfm2:1.2b -a whisper-v3:turbo
```

Each loaded model holds NPU hardware contexts, and the NPU allows 16 per device across all processes. On Linux XRT builds, when an LLM together with Whisper and the embedding model needs more than 16 contexts within the same server process, an idle sidecar (`embed-gemma` or Whisper) lends its hardware contexts automatically while keeping its weights in memory and reclaims them on its next request (other sidecar engines are unloaded and reloaded on demand; each hand-over logs a harmless `amdxdna` `Alloc hw resource failed` line in the kernel log). Lending is per-process, so contexts held by another FLM process are not borrowed. Elsewhere (such as Windows XRT), load at most one of Whisper / the embedding model next to a large LLM, or run separate server processes only when their combined contexts still fit within 16. Leaving out `-e` keeps the embedding model off the NPU: without `-e` (or an embedding model as the model to serve), `/v1/embeddings` gets HTTP 400 and loads nothing.

`-a` / `-e` take a model tag (for example `-a whisper:medium`); `-a 1` / `-e 1` still select the default ASR (`whisper-v3:turbo`) / embedding (`embed-gemma:300m`) model. `-e` turns embeddings on and loads that model at startup; a `/v1/embeddings` request that names another embedding model loads it in its place (and downloads it first if it is missing).

### Run model types in separate server processes (different ports)

```shell
flm serve -e embed-gemma:300m --port 52625
flm serve -a whisper-v3:turbo --port 52627
flm serve lfm2:1.2b --port 52628
```




## Decision Model (System One)

A decision model answers typed questions about a state (choices, yes / no, scores) with a probability for every
option, over `POST /v1/systemone`; requests may carry images (base64 data URLs). The d1 models add estimate, date,
text and box answers, and `d1-omni:2b` also reads audio clips and spoken questions; the small `d1-omni:600m` answers
yes / no, choice and score questions about text, pictures or one audio clip, and the larger `d1:3b` the same
question types about text and pictures. It is served next to a chat model or on its own:

```shell
flm serve --decision d3:lite                 # decision model only
flm serve qwen3.5:4b --decision d3:lite      # next to a chat model
flm serve --decision d1:2b                   # d1: text and pictures
flm serve --decision d1-omni:2b              # d1: text, pictures and audio
flm serve --decision d1-omni:600m            # d1, small: text, pictures or one audio clip
flm serve --decision d1:3b                   # d1, largest: text and pictures (yes / no, choice, score)
```

`GET /v1/systemone/models` lists the loaded decision model with its input limit and modalities. Requests share the
NPU with the chat model and run one at a time, so a decision waits for a chat completion that is already running; a
second `flm serve` for the decision model does not avoid this (the two processes contend for the NPU). The decision
model takes one NPU hardware context, two once a prompt of 1,536 tokens or more arrives, and two more on the first
request with images; mind this when the chat model and others already use most of the device's 16. Request format, a smoke test and latency:
[Decision 3.0 (d3)](https://fastflowlm.com/docs/models/d3/) and [Decision d1](https://fastflowlm.com/docs/models/d1/).

## Automatic Model Routing (Experimental)

Start `flm serve auto`, or add `--auto-model` to `flm serve` (optionally with `--auto-models "<tag1>,<tag2>"`), to enable capability-based `model: "auto"` selection on `POST /v1/chat/completions`, `POST /v1/messages` and `POST /v1/responses`, a virtual `auto` row in `GET /v1/models`, and the read-only `POST /v1/route` preview endpoint. Cooperating clients should send `model: "auto"` on turn one and reuse the returned canonical `model` tag on follow-up turns; combining `--auto-model` with `--max-loaded-models 2` and `--decision d3:mini` adds equal-tier dual-device load tie-breaking and optional fast-path classification. See [Automatic Model Routing](auto_model_routing.md).

## Set Context Length at Launch

The default context length for each model can be found [here](https://fastflowlm.com/docs/models/). 

To change it at launch, in PowerShell, run:

```powershell
flm serve llama3.2:1b --ctx-len 8192
```

> - Internally, FLM enforces a minimum context length of 512. If you specify a smaller value, it will automatically be adjusted up to 512.  
> - If you enter a context length that is not a power of 2, FLM automatically rounds it up to the nearest power of 2. For example: input `8000` → adjusted to `8192`.  
> - A context length above the model's maximum is refused: a request for that model gets HTTP 400 that gives the maximum, and the loaded model stays loaded.  

## Show Server Port 

Show current FLM port (default) in PowerShell:  
  
  ```powershell
  flm port
  ```

## Set Server Port at Launch

Set a custom port at launch:

  ```shell
  flm serve llama3.2:1b --port 8000
  flm serve llama3.2:1b -p 8000
  ```

> ⚠️ `--port` (`-p`) only affects the **current run**; it won’t change the default port.


## Read GPU and NPU load

`GET /v1/flm/devices` is an FLM-specific, read-only snapshot. For example:

```powershell
Invoke-RestMethod http://localhost:52625/v1/flm/devices | ConvertTo-Json -Depth 5
```

```bash
curl http://localhost:52625/v1/flm/devices
```

> In PowerShell, `curl` is an alias for `Invoke-WebRequest`, which does not take curl's `-H`, `-d` or `-F` options. Use `Invoke-RestMethod`, or call `curl.exe` explicitly (`curl.exe http://localhost:52625/v1/flm/devices`).

`devices` contains a `gpu` and an `npu` entry. Each has `device`, `name` (the adapter's driver description as
Windows reports it), `utilization_percent`
(the busiest physical engine across **all** processes), `own_utilization_percent` (the busiest engine
for this FLM process), and `memory_shared_bytes` and `memory_dedicated_bytes` in use across the adapter.
For example, GPU utilization of 70% with own utilization of 0% means another application is using the GPU.
The busiest engines can differ: subtracting the two percentages does not measure other applications' load.
`system_memory_available_bytes` is available physical RAM, not free VRAM or a guarantee that a model fits.

The first query starts sampling in the background. Poll every 1–5 seconds for live updates; sampling
pauses after six seconds without a query. After a long idle period, query again a second or two later.
`sampled_at` is the UTC hardware sample time. A query returns immediately;
unavailable or expired (>3 s) readings are `null`. Rates need two samples; memory may already be available
while rates are `null`. Hardware readings require Windows and a supported driver. If the target adapter
cannot be identified unambiguously, FLM leaves its counters `null` and the server log says why, once. If an engine row is invalid, the
whole-device maximum is unknown; a valid maximum for this process can still be reported independently.

`server.accelerator_busy` and `server.queued_requests` describe this server **at query time**, including on
other operating systems. The waiting count excludes the active request. FLM has one shared admission queue;
polling does not take a place in it.

> 🔒 Like every FLM route, this endpoint has no authentication: anyone who can reach the server can see whether
> it is busy, how many requests are waiting, and the adapter names and load. The Origin and Host checks below
> apply. Keep the server on `127.0.0.1` (the default) or restrict access at your proxy if that matters to you.

## Set Request Queue in Server Mode

Since v0.9.10, FLM adds a request queue in server mode to prevent overload under high traffic.  
This keeps processing stable and orderly when multiple requests arrive.

- **Default:** 10  
- **Change with:** `--q-len` (or `-q`)  

To change it at launch, in PowerShell, run:
  
```powershell
flm serve llama3.2:1b --q-len 20
```

## Customizable Socket Connections in Server Mode

Set the maximum number of concurrent socket connections to control network resource usage.  
👉 *Recommended:* set sockets **equal to or greater than** the queue length.  

- **Default:** 10 (serving `minicpm-v-4.7-q80`, whose requests run in batches: 2 x batch + 2 + `--q-len`, 28 by default)  
- **Change with:** `--socket` (or `-s`)  

To change it at launch, in PowerShell, run:

```powershell
flm serve llama3.2:1b --socket 20
```

## Connection Timeouts and Lifecycle

`flm serve` bounds each network phase with three serve-only options (positive whole seconds): `--idle-timeout` (default `5` s), `--read-timeout` (default `30` s), and `--write-timeout` (default `30` s).

- **`--idle-timeout`** is a **header deadline**: the full request headers must arrive within it, counted from TCP accept and, on a reused connection, from the end of the previous reply. Partial header bytes do not extend it, and handling a request does not count against it.
- **`--read-timeout`** bounds stalls while reading a request body (reset as bytes arrive).
- **`--write-timeout`** bounds each response or streaming chunk write. If a client stops reading a stream (slow consumer or paused UI) for 30 s, FLM cancels the active generation and closes the connection so the accelerator and connection slot are released.
- **Connection reuse:** an HTTP/1.1 connection carries further requests after a successful reply, a CORS `OPTIONS` preflight reply, or a stream that ended normally; requests on one connection are answered in order. FLM sends `Connection: close` and closes the socket on a client `Connection: close`, on HTTP/1.0, on error replies (status 400 and above), and on the last request allowed by `--max-requests-per-connection` (default `100`; `1` closes after every reply). A stream that is cancelled or fails after its headers were sent still ends with its final event, then the connection closes. An idle connection holds its `--socket` slot until its header deadline expires.

See [Connection Timeouts (Server Mode)](https://fastflowlm.com/docs/instructions/cli/#-connection-timeouts-server-mode) for the CLI flags and defaults.

### Cross-Origin Resource Sharing (CORS)

Browser pages can call the FLM server only from allowed origins. Without any option these are:

- pages served from this machine: `http(s)://localhost`, `127.0.0.1` or `[::1]`, on any port
- desktop-app and extension pages: `app://`, `tauri://`, `vscode-webview://`, `vscode-file://`, `file://`, `chrome-extension://`, `moz-extension://`, `safari-web-extension://`

A request from any other origin gets `403`. Clients that send no `Origin` header (curl, the OpenAI SDKs, a web UI's backend such as Open WebUI's) are not affected.

- Allow more origins, e.g. a web UI on another machine

```shell
flm serve --cors-origins "http://nas:3000,https://webui.example.com"
```
- Allow every origin

```shell
flm serve --cors-origins "*"
```
- Disable CORS headers: no `Access-Control-*` header is sent, so pages on another origin cannot read the replies. The origin check above still applies.

```shell
flm serve --cors 0
```

> ⚠️ **Default:** CORS headers are **enabled** (`--cors 1`) for the allowed origins.  
> 🔒 **Host check:** when the server listens on a loopback address (the default, `127.0.0.1`), it also refuses a request whose `Host` header names another machine, which blocks DNS rebinding. Local names, the unspecified address (`0.0.0.0`, `[::]`), private-network addresses, `*.local`, `*.internal` (such as `host.docker.internal`) and this machine's name are accepted. Behind a tunnel or reverse proxy that keeps its own host name, add its origin, e.g. `--cors-origins "https://abc.example.app"`. `"*"` turns this check off too.  
> 📄 **Local files:** a page opened from a file in a browser sends `Origin: null`, which is refused; allow it with `--cors-origins "null"`.  
> 🔒 **Security tip:** keep the allowed origins short, and restrict access at your proxy if your server is exposed beyond localhost (127.0.0.1).


## Suppress Logs for Higher-Level Applications

When FLM is run as a subprocess inside another application, use quiet mode to reduce FLM log output:

```shell
flm serve --quiet
```

This keeps the parent application's logs cleaner and easier to read.

## What the Server Log Shows

By default the log keeps no text a user sent or a model wrote. Each request is logged with its route (without the URL query), its time and one line that sums up its JSON body: the top-level parameters only. The model tag, numbers and flags are shown; a text is its length, a list its item count, an object its key count. Nothing inside `messages`, `tools` or a schema is shown. The reply text is not dumped either.

```
[LOG]  Body (412 bytes; FLM_LOG_CONTENT=1 shows the text): {"max_tokens":64,"messages":"<3 items>","model":"llama3.2:1b","stream":true}
```

For troubleshooting, turn content back on before starting FLM (the switches are read when the server starts):

| Environment variable | Logs |
|---|---|
| `FLM_LOG_CONTENT=1` | request bodies with their text (message text cut to its first and last 10 characters, other long strings such as images to their ends), the `Model RAW Output:` dump of each reply, ASR transcripts |
| `FLM_LOG_RAW_OUTPUT=1` | only the `Model RAW Output:` dump and ASR transcripts, for every model (scripts that parse each turn on that marker set this) |

```powershell
$env:FLM_LOG_CONTENT = "1"; flm serve llama3.2:1b
```

> 🔒 Leave these off on a shared machine or a server others use: the log then holds their prompts and answers. The same switches apply to `flm run`.