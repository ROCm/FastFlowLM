---
layout: docs
title: System Command and CLI Mode
nav_order: 1
parent: Instructions
---

# ⚡ CLI Mode

FLM CLI mode offers a familiar terminal-based interactive experience, fully offline and accelerated exclusively on AMD NPUs. Here are detailed descriptions of commands and setup for CLI mode usage. It includes:

- **[🔧 Pre-Run PowerShell Commands (System)](#-pre-run-powershell-commands)**
- **[💻 Commands Inside CLI Mode](#-commands-inside-cli-mode)**
- **[🗂️ Others](#️-others)**

---

## 🔧 Pre-Run PowerShell Commands (System)

### 🖥️ System Compatibility Check

Verify that your hardware meets the necessary requirements to run FastFlowLM:

```shell
flm validate
```

Output the validation results as a JSON object:

```shell
flm validate --json
```

---

### 🆘 Show Help

```shell
flm help
```

---

### 🚀 Run a Model

Run a model interactively from the terminal:

```shell
flm run llama3.2:1b
```

> `flm` is short for FastFlowLM. If the model isn't available locally, it will be downloaded automatically. This launches FastFlowLM in CLI mode.

> **Linux note:** `flm validate` checks the kernel DRM device, while `flm run` opens the NPU through XRT. If validation succeeds but `flm run` fails with `No such device with index '0'`, confirm XRT can see the NPU:
> ```shell
> xrt-smi examine
> ```
> On Arch Linux, install `xrt-plugin-amdxdna` in addition to `xrt` and the `amdxdna` driver. See the [Linux install guide](/docs/install_lin/) for the full driver and firmware checklist.

---

### ⬇️ Pull a Model (Download Only)

Download a model from HuggingFace without launching it:

```shell
flm pull llama3.2:3b
```

To see what a pull would fetch without downloading anything or changing the model store:

```bash
flm pull qwen3.8-dflash2:27b --dry-run
```

The preview makes no network requests: it reads the model catalog and the local model store. A build with the ryzenai-corelib backend still asks the NPU driver which NPU generation this machine has, because that decides which catalog entries apply, as for a real pull; without an NPU it previews the AIE2P entries.

The preview lists files to download or reuse under each tag, starting with the required base model. The total is the full manifest size of files to download, in bytes and GiB. A `.part` file may let a real pull resume and transfer less. The estimate excludes retries, protocol overhead, and peak disk usage.

Add `--force` to count the requested tag again without forcing its base. The preview checks pinned or outdated files locally, which can take time for large weights. A package installed for a newer FastFlowLM is listed as kept, since a pull leaves it unchanged. The preview exits without a total if records are missing or source selection requires an online check (including a forced pull that must reselect its preferred source).

This code forces a re-download of the model, overwriting the current version.

```shell
flm pull llama3.2:3b --force
```

> ⚠️ Use `--force` **only if the model file is corrupted** (e.g., incomplete download). Proceed with caution.

> 🔒 Downloads verify the server's TLS certificate. On Windows the system certificate store is used, so behind a corporate proxy that
> inspects HTTPS, install the proxy's root certificate in Windows and downloads work as usual. If that is not possible,
> `FLM_INSECURE_DOWNLOAD=1` turns verification off (insecure: anyone on the network path can see and alter the traffic;
> model files are still checked against their SHA-256 hashes). A Hugging Face token is never sent without verification,
> and `flm list --check-updates` / `flm pull --update` always verify when they read a repo's file list and hashes.

> 📦 Some tags are built on another one: `nemotron3.5-bolt-dflash:e4b` adds a small draft package to the `nemotron3.5-bolt:e4b` weights.
> `flm pull` downloads the base package first (from the same source, `--modelscope` included), `flm list` marks such a tag
> "(requires ...)", and it is ready only when both packages are.

#### ⬆️ Update an `-oga-hipep` Model

Each `-oga-hipep` model is a Hugging Face repo that can get newer files between FastFlowLM releases. A plain `flm pull`
installs the revision this FastFlowLM was released with, and `flm run` / `flm serve` never change an installed model.
To move an installed model to the newest files of its repo:

```shell
flm pull qwen3.5-oga-hipep:9b --update
```

- Only the files that differ are downloaded (`--force` downloads all of them). A file of the repo that FastFlowLM
  does not install is fetched only when it is new in the repo. It needs free disk space for the files it downloads.
- The files are verified in a `.flm-update` folder inside the model folder and replace the installed ones once all of
  them are there, so an interrupted download leaves the model as it was and the same command resumes it. If a file
  then cannot be replaced (a running `flm` has the model open), the files already replaced are put back: the model is
  the revision it was, not a mix of two. The downloaded files stay in `.flm-update` for the next run; deleting that
  folder gives the update up. Only when the error says that files could not be put back does `.flm-update` also
  hold installed files: then keep it, stop the running `flm` and run the command again.
- Newer files are used only if this FastFlowLM can run them: when the repo has a `runtime_compatibility.json`, its
  hip-ep `min_version` must not be above the hip-ep version this FastFlowLM runs. Otherwise the model counts as up to date.
  That version is the one of the hip-ep FastFlowLM installs by itself (`hipep` in `flm list --check-updates --json`),
  also when a package you unzipped yourself, or the one `HIPEP_PKG_ROOT` names, is the one in use.
- The installed revision is recorded in `.flm-model-revision.json` in the model folder; later pulls and checks verify
  the files against it, and `flm pull <model_tag> --force` downloads that revision again. A FastFlowLM release that
  names another revision of the repo is followed by the next `flm pull`. To go back to the revision this FastFlowLM
  was released with, run `flm remove <model_tag>` and then `flm pull <model_tag>`.
- The file list and hashes of a revision are read from Hugging Face with TLS verification on, also under
  `FLM_INSECURE_DOWNLOAD=1`: where the certificate cannot be verified the model is "not checked" and is not updated.
- Stop any `flm run` / `flm serve` that uses the model first. `flm list --check-updates` shows whether there is an update.

#### 📁 Default Model Storage Location

| Platform | Default Path |
|----------|-------------|
| Windows  | `C:\Users\<USER>\.flm\models` |
| Linux    | `~/.config/flm/models` |

#### 🔧 Changing the Model Storage Path

You can override the default location by setting the `FLM_MODEL_PATH` environment variable.

**Windows** — Update the existing system environment variable:
1. Open **Start** and search for **"Edit the system environment variables"**.
2. Click **Environment Variables…**.
3. Under **System variables**, find `FLM_MODEL_PATH`, select it, and click **Edit…**.
4. Update the value to your desired path (e.g., `D:\models\flm`).
5. Click **OK** and restart any open terminals for the change to take effect.

**Linux** — Set temporarily for the current shell session:
```shell
export FLM_MODEL_PATH="/your/custom/path"
```

To make the change permanent, add the line above to your `~/.bashrc`, then reload it:
```shell
echo 'export FLM_MODEL_PATH="/your/custom/path"' >> ~/.bashrc
source ~/.bashrc
```

---

### 📦 List Supported and Downloaded Models

Display all available models and locally downloaded models:

```shell
flm list
```

Output as JSON:

```shell
flm list --json
```


Filters flag:

```shell
# Show everything
flm list --filter all

# Only models already installed
flm list --filter installed

# Only models not yet installed
flm list --filter not-installed
```

Quiet mode:

```shell
# Default view (pretty, with icons)
flm list

# Quiet view (no emoji / minimal)
flm list --quiet

# Show everything
flm list --filter all --quiet

# Only models already installed
flm list --filter installed --quiet

# Only models not yet installed
flm list --filter not-installed --quiet
```

Check installed `-oga-hipep` models for newer files on Hugging Face (asks Hugging Face, downloads nothing):

```shell
# Every installed -oga-hipep model
flm list --check-updates

# One model
flm list --check-updates qwen3.5-oga-hipep:9b
```

| Icon | Meaning |
|------|---------|
| ✅ | Up to date: the repo has nothing newer, or its newer files need a newer hip-ep than this FastFlowLM runs (the line says so) |
| ⬆️ | Update available: run `flm pull <model_tag> --update` |
| ❔ | Not checked: Hugging Face could not be reached, or the repo needs a token |

With `--json` each model has an `update` object (`status`: `up_to_date`, `update_available` or `unknown`, plus the
installed and remote revisions and the changed, added and removed files).

---

### ❌ Remove a Downloaded Model

Delete a model from local storage:

```shell
flm remove llama3.2:3b
```

For a tag built on another one (for example `nemotron3.5-bolt-dflash:e4b`), `flm remove` deletes only its own package; the base model stays.
Removing a base model that other installed tags need prints a warning naming them.

### ✅ Check a Downloaded Model

Verify the file hashes for a downloaded model:

```shell
flm check llama3.2:3b
```

---

### 🚀 Start Server Mode (Local)

Launch FastFlowLM as a local REST API server (also supports the OpenAI API):

```shell
flm serve llama3.2:1b
```

---

### 🧠 Keep Two Chat Models Loaded (one on the NPU, one on the GPU)

Name two chat models, one that runs on the NPU and one that runs on the GPU, in either order:

```shell
flm serve qwen3.5:4b qwen3.5-oga-hipep:9b
```

The server checks that the two can stay loaded together, downloads what is not installed yet, loads both, and only then answers requests. If they cannot stay loaded together (both on one device, a pair, `--ctx-len` or `--prefix-*` setting that was not measured, or not enough free memory), `flm serve` exits with the reason instead of serving one of them. A request that names no model goes to the model used last, which at first is the first one. `GET /api/ps` lists both models with their `device`. The first start of a GPU model may also install the hip-ep runtime (see [oga-hipep](#oga-hipep-oga-models-on-the-gpu)).

Requests that name the two models then run at the same time, over `/v1/chat/completions`, `/v1/messages` and `/v1/responses` in any combination. For example, one app can use the NPU model through the Anthropic API while another uses the GPU model through the OpenAI API.

To start with one model, or none, and let requests load the other, use `--max-loaded-models 2` instead. By default (`--max-loaded-models 1`), the server keeps one chat model loaded at a time (only `1` and `2` are accepted):

```shell
flm serve qwen3.5:4b --max-loaded-models 2
```

Then send requests naming the NPU or GPU model (for example `qwen3.5:4b` and `qwen3.5-oga-hipep:9b`). A request that omits `model` routes to the most recently used resident model. See [server residency](server/basics.md#keeping-two-chat-models-loaded) for memory limits and fallback rules.

---

### 🧭 Automatic Model Routing (`flm serve auto`, `--auto-model`, `--auto-models`) (Experimental)

Opt into capability-based automatic model routing on `POST /v1/chat/completions`, `POST /v1/messages`, and `POST /v1/responses` (`model: "auto"`), and enable the side-effect-free `POST /v1/route` preview endpoint:

```shell
flm serve auto
flm serve qwen3.5:4b --max-loaded-models 2 --decision d3:mini --auto-model
flm serve auto --auto-models "qwen3.5:4b,qwen3.5-oga-hipep:9b"
```

`flm serve auto` is shorthand for `flm serve --auto-model`. Both flags are serve-only, and `--auto-models` requires `--auto-model` (or `flm serve auto`). Cooperating multi-turn clients should reuse the canonical `model` tag returned on turn one. See [Automatic Model Routing](server/auto_model_routing.md) for capability tiers, 3-tier warning/error behavior, `d3` classification, equal-tier load tie-breaking, and response headers.

---

### 🔌 Show Server Port 

Show current FLM port (default) in PowerShell:  
  
```powershell
flm port
```

---

### ⚡ NPU Power Mode

By default, **FLM runs in `performance` NPU power mode**. You can switch to other NPU power modes (`powersaver`, `balanced`, or `turbo`) using the `--pmode` flag:

For **CLI mode**:
```shell
flm run gemma3:4b --pmode balanced
```

For **Server mode**:
```shell
flm serve gemma3:4b --pmode balanced
```

---

### 📏 Set Context Length at Launch

The default context length for each model can be found [here](https://fastflowlm.com/docs/models/).   

Set the context length with `--ctx-len` (or `-c`).  

In PowerShell, run:

For **CLI mode**:
```powershell
flm run llama3.2:1b --ctx-len 8192
```

For **Server mode**:
```powershell
flm serve llama3.2:1b --ctx-len 8192
```

> - Internally, FLM enforces a minimum context length of 512. If you specify a smaller value, it will automatically be adjusted up to 512.  
> - If you enter a context length that is not a power of 2, FLM automatically rounds it up to the nearest power of 2. For example: input `8000` → adjusted to `8192`.
> - `qwen3.8-mtp:27b` and `qwen3.8-dflash2:27b` take any context length up to 16,377 tokens. A larger value is lowered to 16,377, with a warning.

---

### 🔀 Choose an Execution Backend

**A backend names where the kernels come from.** There are three:

| id | kernels | ships on |
|---|---|---|
| `flm` | FastFlowLM's own NPU kernels | Strix / Krackan Point |
| `core` | AMD's ryzenai-corelib | the next NPU generation |
| `oga-hipep` | onnxruntime-genai with a hip-ep runtime installed on demand | a compatible AMD GPU on Windows or Linux |

You normally never set this. The model tag already names the flow — a family ending in `-core` wants corelib's kernels, one ending in `-oga-hipep` wants the GPU through hip-ep, everything else FastFlowLM's — and `flm list` filters by the available backends and the NPU generation. OGA checks the GPU and runtime when the model loads. `flm run` separately prints the silicon as `NPU platform: dev04`. A model family has at most one engine per backend, so there is nothing to choose between.

The flag exists for overriding what the tag says, and for the targets that will join this list later:

```shell
flm run   phi4-mini-it:4b     --backend flm
flm serve phi4-mini-it-core:4b --backend core
```

**Precedence**, highest first:

| # | Source | |
|---|---|---|
| 1 | `--backend <id>` | the flag above, or a `"backend"` field on a `/v1/chat/completions` or `/v1/completions` request |
| 2 | `FLM_BACKEND=<id>` | environment variable, for a whole shell session |
| 3 | the model's catalog entry | `core` for a tag whose family ends in `-core`, `oga-hipep` for one ending in `-oga-hipep`, `flm` otherwise |

A per-request `"backend"` overrides `--backend` for that request, and reloads the model if it differs from the one already loaded — exactly as asking for a different model does.

A model that comes from a `--model-extension` catalog always runs on the backend its entry names. `--backend`, `FLM_BACKEND` and the request field can only repeat that backend, not switch it.

Asking for a backend this build does not ship fails at load with a message listing what is actually available. There is no silent fallback to another engine or to the CPU. Note that a release is built for one NPU generation: on hardware it was not built for, `run`, `serve` and `bench` refuse up front, and `flm validate` still reports what it found.

> A build carries the engines for one generation only, so there is no flag that moves it to the other catalog entry — that is a different build of FLM.

`adaptive-moe` is an id that no released build can run; see [the experimental source build](#experimental-adaptive-moe-on-a-radeon-890m-source-build-only). `serve`, `run` and `bench` with `--backend adaptive-moe` or `FLM_BACKEND=adaptive-moe`, and no `--model-dir` folder holding `adaptive_moe.json`, stop at startup with `adaptive-moe requires --model-dir with adaptive_moe.json`. On an ordinary server, asking for `"backend": "adaptive-moe"` with a known chat model on `/v1/chat/completions`, `/v1/completions`, `/api/chat` or `/api/generate` returns HTTP 400 `adaptive-moe requires a dedicated local server`. An unknown model returns 404 instead. On the last three routes, a request that names no model while none is loaded returns 400 `No model is loaded`. Drop the flag or the field and unset `FLM_BACKEND`.

#### core: an 8-bit KV cache

A core model keeps its KV cache in BF16 unless you ask for corelib's 8-bit layout, about 60 % of the bytes, which leaves room for a longer context:

```shell
flm serve qwen3.6-moe-core:35b-a3b --kv-cache-bits 8
```

`--kv-cache-bits` takes 8 or 16 and wins over `FLM_KV_CACHE_BITS`; with neither the cache is BF16. It applies to every core model the process loads. corelib expects to lose a little accuracy against BF16; in its own measurements Qwen3.6 at 2048 tokens agrees on 96.9 % of greedy tokens with BF16, against 97.9 % for DD's BF16 attention, and Phi-4-mini loses the most, 93.8 % against 99.0 % at 8192. Qwen3.6 decodes level or faster from about 2048 tokens; for head-64 and head-128 models (Qwen3, Llama, Phi-4-mini) a short prompt prefills slower, every 8-bit pass running on NPU direct.

An 8-bit cache needs NPU direct (see the core model card): `flm` refuses it at load when corelib runs without NPU direct, rather than run the attention off the NPU, and says so when corelib keeps no 8-bit cache for a model. `Backend detail:` ends in `8-bit KV cache)` when it is on.

#### oga-hipep: OGA models on the GPU

Models whose family ends in `-oga-hipep` run on the GPU through a hip-ep package. FLM reuses an existing package when it finds one, and on a standard XRT build (Windows or Linux) it can install the pinned runtime into the current user's profile the first time `run` or `serve` needs it.

```shell
flm pull qwen3.5-oga-hipep:9b
flm run  qwen3.5-oga-hipep:9b
```

- **Build it in.** The standard Windows release ZIP and MSI, and the Linux XRT `.deb` packages, include this backend. Source builds must configure FLM with `-DFLM_ENABLE_OGA_HIPEP=ON` on an XRT build (`FLM_USE_HRX=OFF`), on Windows or Linux. It is unsupported on HRX builds. Without it, `flm list` does not offer these models.
- **Runtime discovery and install.** `flm run` and `flm serve` start an OGA-HIPEP model by looking for a usable package under the default locations, newest version first. On Windows those are `%LOCALAPPDATA%\hip-ep\<version>` and `%ProgramFiles%\hip-ep\<version>`; on Linux it is `$XDG_DATA_HOME/hip-ep/<version>` (default `~/.local/share/hip-ep/<version>`). FLM prefers hip-ep 0.5.4 or later and requires onnxruntime-genai 0.19 or later. When no preferred package qualifies and `HIPEP_PKG_ROOT` is unset, FLM downloads the pinned zip from the `hip-ep` release, verifies its built-in SHA-256, and installs it: on Windows `amdgpu-0.5.5.zip` from the v0.5.5 release (about 148 MiB, 352 MiB unpacked) under `%LOCALAPPDATA%\hip-ep\flm-0.5.5`; on Linux `hipep_0.5.6_linux.zip` from the v0.5.6 release (about 973 MiB, 2.1 GiB unpacked) under `$XDG_DATA_HOME/hip-ep/flm-0.5.6`. The `hipgpu.dll` of v0.5.5 states version 0.5.4.0, as that of v0.5.4 does, so FLM cannot tell the two apart: a machine that already has hip-ep 0.5.4 keeps using it and downloads nothing. On Windows FLM passes over a package whose `hipgpu.dll` states 0.5.6.0 (hip-ep v0.5.6) while another package qualifies, since v0.5.6 crashes on prompts with two images and changes greedy output: a machine that has only 0.5.6 downloads 0.5.5 next to it, and a model whose minimum is 0.5.6 still uses it. A Linux package states no version at all, so FLM uses a package it finds in the default location as it is; to move a Linux `flm-0.5.5` that FLM installed to `flm-0.5.6`, run `flm uninstall hipep`, and the next `run` or `serve` of an oga-hipep model installs 0.5.6. v0.5.5 adds the MatMul and GEMM changes that the MiniCPM-V batch path uses; to move a 0.5.4 that FLM installed to 0.5.5, run `flm uninstall hipep`, and the next `run` or `serve` of an oga-hipep model installs 0.5.5. If the download fails on Windows, models compatible with hip-ep 0.5.3 can use an installed 0.5.3 package. A model package can declare a minimum in `runtime_compatibility.json` under `runtimes.hip-ep.min_version`. FLM applies it to automatically selected packages and to `HIPEP_PKG_ROOT`. A fallback must meet the model's minimum. Qwen4 requires `0.5.4` or later. If the current FLM process loaded 0.5.3, restart it to use 0.5.4. FLM registers the selected provider library (`hipgpu.dll` on Windows, `libamdgpu-ep.so` on Linux) with onnxruntime-genai as the `AMDGPUExecutionProvider`, once per process. `flm pull`, `flm list`, help output, and non-OGA models do not trigger this install path.
- **Profile paths.** Non-ASCII profile paths work when Windows provides a usable short-path alias, which both the shared downloader and the provider registration need. If short names are disabled, FLM reports the limitation; use `HIPEP_PKG_ROOT` with a package extracted under an ASCII path.
- **Manual and offline use.** You can still unzip a package yourself. On Windows, put it in a folder under `%LOCALAPPDATA%\hip-ep` or `%ProgramFiles%\hip-ep`; the folder must hold `onnxruntime-genai.dll` (0.19 or later), `onnxruntime.dll` and `hipgpu.dll`, at its root or in a `bin` directory. On Linux, put it under `$XDG_DATA_HOME/hip-ep` (default `~/.local/share/hip-ep`); the folder must hold `libonnxruntime-genai.so` (0.19 or later), `libonnxruntime.so.1` and `libamdgpu-ep.so`, in a `lib` or `bin` directory. `amdgpu-0.5.5.zip` already holds them in an `amdgpu-b162142` folder, so extract it to `%LOCALAPPDATA%\hip-ep` itself: Windows' Extract All suggests a destination named after the zip, which nests that folder one level too deep. The version may sit anywhere in the folder name, such as `amdgpu-0.5.5` or `hip-ep-0.5.5`; a folder without one, such as `amdgpu`, is tried after the versioned ones. Or set `HIPEP_PKG_ROOT` to the package root. When `HIPEP_PKG_ROOT` is set it is the only location used, and a package it points to that is rejected is an error, not a fallback to the default locations or to an automatic download.
- **Uninstall.** `flm uninstall hipep` removes what the automatic install added. On Windows that is `%LOCALAPPDATA%\hip-ep\flm-<version>` and the installer's files, including the cached zip, under `%LOCALAPPDATA%\hip-ep-install`. On Linux that is `$XDG_DATA_HOME/hip-ep/flm-<version>` and the installer's files under `$XDG_DATA_HOME/hip-ep-install` (the Linux installer deletes the zip once the package is installed). A package you unzipped yourself, any package under `%ProgramFiles%` on Windows, the package `HIPEP_PKG_ROOT` names, and every model stay; `flm remove <model_tag>` removes a model. While a running `flm` has the runtime loaded for an oga-hipep model, the command removes nothing and says so: stop that process first. The next `run` or `serve` of an oga-hipep model installs hip-ep again when it finds no other package.
- **Linux models.** On Linux, the GPU models tested with hip-ep v0.5.6 (on Strix Halo, gfx1151) are: `minicpm-v-4.7-oga-hipep:1b`, `gemma3-oga-hipep:4b`, `gemma4-it-oga-hipep:12b` and `:26b-a4b`, `qwen3.5-oga-hipep:9b` and `:35b-a3b`, `qwen2.5-it-oga-hipep:14b`, `qwen2.5-coder-it-oga-hipep:14b`, `qwen3.6-oga-hipep:27b` and `:35b-a3b`, `qwen3.8-oga-hipep:27b`, `nemotron3.5-lightning-oga-hipep:30b-a3b`, `qwen4-oga-hipep:35b-a3b` and `step3.5-flash-oga-hipep:196b-a11b`. The automatic install needs glibc 2.43 (Ubuntu 26.04 or later); on an older system, set `HIPEP_PKG_ROOT` to a package built for that host. The Radeon 890M (gfx1150) has not been tested on hardware.
- **Models.** `qwen3.5-oga-hipep` (`9b`, `35b-a3b`, `122b-a10b`), `qwen3.6-oga-hipep` (`27b`, `35b-a3b`), `qwen3.8-oga-hipep:27b`, `qwen3.8-flash-next-oga-hipep:125b-a6b`, `gemma3-oga-hipep:4b`, `gemma4-it-oga-hipep` (`12b`, `26b-a4b`) and `minicpm-v-4.7-oga-hipep:1b` take images as well as text. `gemma3-oga-hipep:4b` sizes its images with the package's own processor: each image becomes 896x896 and 256 image tokens, whatever `--img-pre-resize` says. `qwen2.5-it-oga-hipep:14b`, `qwen2.5-coder-it-oga-hipep:14b`, `gpt-oss-oga-hipep:120b`, `laguna2.1-oga-hipep` (`33b-a3b`, `118b-a8b`), `nemotron3.5-lightning-oga-hipep:30b-a3b` and `step3.5-flash-oga-hipep:196b-a11b` take text only, so a request with an image gets HTTP 400. `step3.5-flash-oga-hipep:196b-a11b` always reasons before it answers; its chat template has no switch to turn that off. `qwen2.5-coder-it-oga-hipep:14b` is not shown a request's tools, so a forced tool call (`tool_choice` `required` or a named function) gets HTTP 400; `auto` and `none` work. The `gemma4-it-oga-hipep:12b` package ships an audio model, but FLM does not run it: audio sent to Gemma 4 gets HTTP 400. The packages are 3 to 124 GB each.
- **Images.** Each image is resized on its own, as on the NPU: to at most the height `--img-pre-resize` sets (720 by default), within the package's pixel limit (`gemma3-oga-hipep:4b` and Gemma 4 are the exceptions: the package's own processor sizes their images; Gemma 3 makes every image 896x896 and 256 tokens, Gemma 4 at most 280 tokens). Another image in the prompt does not make it smaller, so an image keeps its size and its tokens for the rest of the conversation: a 1280x720 screenshot is 882 tokens. The time of the images adds up. On a Radeon 8060S with `qwen3.5-oga-hipep:9b`, the first token of a prompt with 1280x720 screenshots comes after about 5 s for 3 of them, 8 s for 4, 10 s for 6 and 14 s for 8, and a conversation pays that again each time it gets a new image (see "Conversation state"). One large image costs more than the same pixels in several small ones: a 2880x2880 image at `--img-pre-resize 0` (original size) takes about 40 s, and a 4096x4096 image, or a 23300x720 panorama at the default setting, about 2 minutes. Images count toward the context length as text does, so the default 32768 tokens hold at most 37 such screenshots, and a prompt past the context length gets HTTP 400.
- **No NPU required for OGA models.** Use a build with `oga-hipep` enabled and a compatible AMD GPU (Windows or Linux). On Linux the hip-ep package does not ship a ROCm runtime: install the distribution's HIP and hipBLASLt (Ubuntu 26.04: `libamdhip64-7` and `libhipblaslt1`) so `libhipblaslt.so.1` is on the dynamic linker path. The XRT `.deb` recommends these two packages, so apt installs them with FLM where the distribution has them. The libraries of the hip-ep Linux package need glibc 2.43 and the libstdc++ of GCC 15 or newer, which Ubuntu 26.04 has. On older releases, such as Ubuntu 24.04 and 25.10 or Debian 13, `flm list` shows the oga-hipep models, but the first request to one is refused before anything is downloaded: the error names the host glibc and the glibc the package needs. Set `HIPEP_PKG_ROOT` to a hip-ep package built for that host to use these models there. `flm list` shows the GPU packages without loading hip-ep. Starting an OGA model alone does not open the NPU or set its power mode. NPU sidecars still require an NPU. The server runs one generation request at a time. `/api/ps` identifies the loaded OGA chat model with `details.backend: "oga-hipep"` and `details.device: "gpu"`. `/v1/models` describes catalog defaults, not the running engine. It includes `backend` when the catalog identifies one, and `device` when its class is known. An embedding extension without a declared backend keeps its `owned_by` field but has neither label. Requesting an unavailable NPU model leaves the loaded GPU model and its conversation cache in place.
- **Conversation state.** FLM keeps up to four conversations on the GPU, one OGA generator each, so that two chats, or an agent and its sub-agent, that take turns do not replay each other's history. A request goes to the generator holding the longest part of its prompt; with none, a new generator replays the whole prompt, in place of the least recently used one once all are in use. Exact token prefixes continue a generator, so a request does not run its tokens twice. For Qwen3.5, Qwen3.6, Qwen3.8 and gpt-oss, FLM also keeps a checkpoint at the end of each prompt, as on the NPU: a follow-up turn whose prompt starts with the previous prompt rewinds the generator to that checkpoint and runs only the rest, even when the chat template leaves the reasoning of earlier replies out, and the same prompt sent again (a retry, "regenerate") runs no prompt token at all. Step 3.5 Flash keeps its checkpoint at the reply header instead: its template opens `<think>` there, and a later turn renders that reply without it, so a follow-up rewinds to the header and a retry runs only that `<think>` opening. onnxruntime-genai 0.19 cannot rewind the Gemma 4 packages, so with thinking on a Gemma 4 follow-up replays the conversation; FLM warns at the first refused rewind and does not try again. Any other history, an edited earlier message, and every new or changed image replay the whole conversation (OGA takes images only when it starts a generator), as does every Gemma 4 request that carries an image, changed or not; `usage.prompt_tokens_details.cached_tokens` counts the tokens that were not run again.
- **How many conversations.** `--prefix-slots N` sets how many generators to keep (default `4`, at most `32`; `0` keeps one, as before). Each holds the KV cache of the full context length: for `qwen3.5-oga-hipep:9b`, about 1.1 GiB at the default 32768 tokens and 4.1 GiB at 131072. The generators beyond the first must fit in `--prefix-cache-mb` (default `4096` MiB), so at a long `--ctx-len` FLM keeps fewer; the load log says how many (`OGA generators: up to N conversation(s) kept`). A new generator is made for each prompt that no kept one holds, and it stays until a later one replaces it, so after a few chats, edited messages or Gemma 4 thinking turns all of them hold their memory. On a machine with 32 GB or less, `--prefix-slots 2` or `--prefix-cache-mb 2048` leaves more for other programs.

#### Experimental: adaptive MoE on a Radeon 890M (source build only)

A build configured with `-DFLM_ENABLE_ADAPTIVE_MOE=ON` can serve one Qwen4-35B-A3B UD-IQ2_M package on the GPU. It keeps part of the experts in GPU memory and reads the others from the SSD. It is experimental: no release contains it, and its answers have not been checked on the current version.

```powershell
flm serve --model-dir D:\models\qwen4-adaptive --family qwen4
```

- **What you need:** Windows, a Radeon 890M or 880M (`gfx1150`), and the AMD HIP SDK 7.2 or newer, found through `HIP_PATH`. Put `hipep_backend.dll` and `custom_kernels_gfx1150.dll` in an `adaptive-moe` folder next to `flm.exe`, or name their folder in `FLM_ADAPTIVE_EP_DIR`. Compiled kernels are kept in `%LOCALAPPDATA%\FastFlowLM\adaptive-moe`, so the first start takes longer.
- **What it serves:** text on `/v1/chat/completions` only, one request at a time, 2048 tokens for prompt and reply together. Thinking, tools, images, stop strings and constrained output return HTTP 400. Fields that FLM does not know are ignored, and their names are printed.
- **Memory:** before loading, FLM checks for 5 GiB of free GPU memory and 2 GiB of free RAM. Free GPU memory is what other programs have left of the memory set aside for the GPU, plus the shared memory that RAM can still provide. If there is less, FLM prints both numbers and exits 1; close other programs and start again. A number that cannot be read is printed as `unknown`, and FLM continues. After the start there is no further check: when other programs then take the memory, the PC can slow down, or a reply can fail.
- **Damaged files:** FLM checks file sizes and headers, not every byte. If replies look wrong, compare `Get-FileHash <file>` with the SHA-256 values in `adaptive_moe.json`.
- **Stopping:** Ctrl+C lets the current GPU step finish. A second Ctrl+C ends the process at once.

---

### 📁 Run an OGA Model Folder Without a Catalog Entry (GPU)

> **One package per `--model-dir` folder.** This build cannot load adaptive MoE packages. Both `flm serve` and `flm run` reject `adaptive_moe.json` before loading model extensions, with `Adaptive MoE package (adaptive_moe.json) is not supported in this build`. A directory or broken link with that name also counts. If the folder also contains `genai_config.json` or `model.q4nx`, FLM reports a conflict (`holds more than one package`) rather than choosing another package. Point `--model-dir` at a separate OGA or NPU package folder, or run a catalog tag without it; FLM has not changed the folder, so there is nothing to undo. A `.gguf` file alone does not select a backend.

Run an OGA model package that is already on disk, and is not in `model_list.json`, with `--model-dir` and `--family`:

```shell
flm serve --model-dir C:\models\Qwen3.8-27B --family qwen3.5 --ctx-len 32768
flm run   --model-dir C:\models\Qwen3.8-27B --family qwen3.5
```

- **The files say what it is.** `genai_config.json` marks an OGA package (backend `oga-hipep`, GPU). A folder without it is refused.
- **`--family`** names the model family FLM runs the package with (`qwen3.5`, `qwen3.6` and `qwen3.8` OGA packages use `qwen3.5`). It is required with `--model-dir`, and the other way round. If the family cannot run a folder in this build, FLM lists the families that can.
- **What FLM checks.** `genai_config.json`, `config.json`, `tokenizer.json`, and every model file `genai_config.json` names (`.onnx` and `.onnx.data`); `tokenizer_config.json`, `chat_template.jinja`, `processor_config.json` and `preprocessor_config.json` are used when present. FLM lists every missing file at once and starts nothing.
- **MiniCPM-V 4.7.** A MiniCPM-V package (OGA calls its type `phi3v`) runs with `--family minicpm-v-4.7`. OGA has no image processor for it, so FLM preprocesses the pictures itself, from two files in the folder: the model's own `config.json` from Hugging Face (`model_type` `minicpmv4_7`, `downsample_mode`, `vision_config.patch_size`) and `preprocessor_config.json`. The `image_processor.json` that `genai_config.json` names is not needed. The catalog has this package as `minicpm-v-4.7-oga-hipep:1b` (`amd/MiniCPM-V-4.7-1B-fp16`, about 3 GB): `flm pull` gets it and adds `config.json` from `openbmb/MiniCPM-V-4.7-1B`, which the package does not ship, so that tag needs neither `--model-dir` nor `--family`.

  ```shell
  flm serve --model-dir C:\models\MiniCPM-V-4.7-1B-fp16-ve-fp16-hipep --family minicpm-v-4.7
  ```
- **How it runs.** FLM builds a catalog entry in memory from the folder. The tag is `<folder name>-oga-hipep:local` (lower case, other characters become `-`). Vision comes from `genai_config.json`; thinking and tools come from the chat template (`chat_template.jinja`, or `chat_template` in `tokenizer_config.json`), unless overridden by `--think` / `--tools`. `/v1/models` and `/api/tags` list that tag; send it as `model`. `--ctx-len` and `--port` keep their usual defaults (the context length is the package's own limit, at most 32768).
- **Nothing is downloaded or changed.** FLM never pulls, verifies, repairs or deletes files in a `--model-dir` folder, and `model_list.json` is not modified. `--model-dir` works with `run` and `serve` only, and not together with a model tag.
- **`--think` and `--tools` override the template.** The chat template is only a guess: a template that mentions `tools` in a comment would turn tools on, and FLM cannot tell. Pass `--think on|off` or `--tools on|off` to set the flag yourself (`true`/`false` and `1`/`0` work too, in any letter case); leave it out and FLM reads the template as above. Both only work with `--model-dir`.
  - **What they do.** They only pass the value through: it becomes the model's thinking or tools flag. What the model does with it is decided by that model's frontend, as it already is for catalog models.

```shell
flm serve --model-dir C:\models\Qwen3.8-27B --family qwen3.5 --tools off
flm run   --model-dir C:\models\Qwen3.8-27B --family qwen3.5 --think on --tools on
```

---

### 🖧 Set Server Port at Launch

Set a custom port at launch:

  ```shell
  flm serve llama3.2:1b --port 8000
  flm serve llama3.2:1b -p 8000
  ```

> ⚠️ `--port` (`-p`) only affects the **current run**; it won’t change the default port.

---

### 📁 Run an NPU Model Folder Without a Catalog Entry

Run an NPU model package that is already on disk, and is not in `model_list.json`, with `--model-dir` and `--family`:

```shell
flm serve --model-dir C:\models\Qwen3-VL-4B-Instruct-NPU2 --family qwen3vl
flm run   --model-dir C:\models\Qwen3-VL-4B-Instruct-NPU2 --family qwen3vl
```

- **The files say what it is.** `model.q4nx` marks an NPU package (backend `flm`, NPU). A folder without it is refused.
- **`--family`** names the model family FLM runs the package with (`Qwen3-VL-4B-Instruct-NPU2` uses `qwen3vl`). It is required with `--model-dir`, and the other way round. If the family cannot run a folder in this build, FLM lists the families that can.
- **What FLM checks.** `config.json`, `model.q4nx`, `tokenizer.json`; `tokenizer_config.json`, `chat_template.jinja` and `vision_weight.q4nx` (a vision-language model) are used when present. Other files in the folder, such as `.xclbin` files and the README, are not read. FLM lists every missing file at once and starts nothing.
- **How it runs.** FLM builds a catalog entry in memory from the folder. The tag is `<folder name>:local` (lower case, other characters become `-`). Vision comes from `vision_weight.q4nx`; thinking and tools come from the chat template (`chat_template.jinja`, or `chat_template` in `tokenizer_config.json`), unless overridden by `--think` / `--tools`. `/v1/models` and `/api/tags` list that tag; send it as `model`. `--ctx-len` and `--port` keep their usual defaults (the context length is the package's own limit, at most 32768).
- **NPU kernels.** The `.xclbin` kernels are not read from the model folder: FLM runs its own, filed under `xclbins/<model name>`, one folder per shipped model. A folder named like a shipped model (for example `Qwen3-VL-4B-Instruct-NPU2`) uses that model's kernels. Under another name, FLM **refuses to start** and lists the kernel folders of the `--family` you can choose from. It never picks another model's kernels for you, not even when the family has only one. Running on them is your explicit choice, made with `--xclbin-folder` (`qwen3.5` has four sizes, for example):

  ```shell
  flm serve --model-dir C:\models\my-qwen35-npu --family qwen3.5 --xclbin-folder Qwen3.5-9B-NPU2
  ```

  FLM says which kernels the package runs on when you name them. Nothing checks that a package matches the kernels it is given; a mismatch gives wrong output or an NPU hang, not an error, and on Linux a hung run can wedge the `amdxdna` driver until a reboot. Name only the shipped model that your package was built from (same hidden size, layers, heads and vocabulary). An NPU package is built for one NPU generation, and FLM takes it to be this machine's.
- **Nothing is downloaded or changed.** FLM never pulls, verifies, repairs or deletes files in a `--model-dir` folder, and `model_list.json` is not modified. `--model-dir` works with `run` and `serve` only, and not together with a model tag.
- **Known limits.** A few engines recognise their model by the catalog entry's `size` (Qwen3 0.6B turns thinking off when it is exactly `600000000`), which a folder does not have; such a model keeps the engine's general behaviour. `flm_version` in an NPU package's `config.json` is not compared with this build's.

---

### 🛠️ Set Host at Launch

Specify a custom host address when starting the server:

```powershell
flm serve llama3.2:1b --host 127.0.0.1
```

⚠️ Note: --host applies only to the current session. It does not modify the default host configuration (default: `127.0.0.1`).

---

### ⏳ Connection Timeouts (Server Mode)

`flm serve` enforces per-phase network timeouts (positive whole seconds; serve-only) so stalled clients cannot hold connection slots or the accelerator indefinitely:

```shell
flm serve llama3.2:1b --idle-timeout 5 --read-timeout 30 --write-timeout 30
```

| Option | Default | Meaning |
|---|---|---|
| `--idle-timeout N` | `5` | **Header deadline**: seconds to receive a complete request header, counted from TCP accept and, on a reused connection, from the end of the previous reply. Sending partial header bytes does not extend it; time spent handling a request or writing its reply does not count. |
| `--read-timeout N` | `30` | Maximum seconds without progress while reading a request body. Progressing uploads continue normally. |
| `--write-timeout N` | `30` | Maximum seconds for a single response or stream-chunk write to complete. If a client stops reading a stream (for example, a slow consumer or paused UI) for 30 s, generation is cancelled and the connection is closed. |
| `--max-requests-per-connection N` | `100` | Requests one HTTP/1.1 connection may carry. The reply to the last one sends `Connection: close`. `1` closes the connection after every reply. |

- **Connection reuse:** An HTTP/1.1 connection stays open after a successful reply, including CORS `OPTIONS` preflight replies and streams that end normally, so pooled clients skip a new TCP handshake. The server sends `Connection: close` and closes the connection when the client asks for it, for HTTP/1.0 requests, for error replies (status 400 and above), after the last request allowed by `--max-requests-per-connection`, and after a stream that was cancelled or failed after it started. An idle connection keeps its `--socket` slot until its header deadline expires.
- **Client disconnects:** By default, FLM cancels a pending request when it receives TCP EOF. Use the serve-only `--allow-request-half-close` switch for clients that shut down sending after a complete request and keep reading the reply. In that mode, a normal disconnect also looks like a half-close, so work can continue until it finishes or a response write fails.
- See [Connection Timeouts and Lifecycle](https://fastflowlm.com/docs/instructions/server/#connection-timeouts-and-lifecycle) for server-side details.

---

### 🌐 Cross-Origin Resource Sharing (CORS)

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

---

### ⏸️ Preemption

Preemption allows high-priority tasks to interrupt ongoing NPU jobs, improving responsiveness for critical workloads. To enable preemption:

For **CLI mode**:
```shell
flm run llama3.2:1b --preemption 1
```

For **Server mode**:
```shell
flm serve llama3.2:1b --preemption 1
```

> ⚠️ Note: Preemption is for **engineering testing/optimization** only. It requires a special driver + toolkit and is **not for public use**.


---

### 🧩 Change Prefill Chunk Size at Launch

The `--prefill-chunk-len` flag controls how many tokens are processed per chunk during the prefill phase of inference. The default is the model's own `max_prefill_len`: 4096 for most models, 1024 for the flash models.

For **CLI mode**:

```shell
flm run llama3.2:1b --prefill-chunk-len 8192
```

For **Server mode**:

```shell
flm serve llama3.2:1b --prefill-chunk-len 8192
```

> - Values below 512 are raised to 512, and the value is rounded up to a power of 2 (`5000` → `8192`).
> - The chunk length is not a limit on the prompt: a longer prompt is read in more chunks. The prompt has to fit in the context length (`--ctx-len`). See [Long Prompts: Prefill Chunking](https://fastflowlm.com/docs/instructions/server/request_parameters/#-long-prompts-prefill-chunking).

---

### 🗃️ Prefix Cache (Server Mode)

In **Server mode**, Qwen3.5 (`0.8b`, `2b`, `4b`, `9b`) and `qwen3.6-moe:35b-a3b` remember the system prompt, tools and earlier turns they have already read, so an agent that sends the same long prompt again only waits for what is new. It is on by default.

```shell
flm serve qwen3.5:4b --prefix-cache-mb 8192 --prefix-slots 16
```

| Option | Default | Meaning |
|---|---|---|
| `--prefix-cache-mb N` | `4096` | Most host memory (MiB) the saved prompts may use; a limit, not a reservation |
| `--prefix-slots N` | `8` (at most `32`) | How many saved prompts to keep; `0` turns the prefix cache off |
| `--prefix-min-gain N` | `128` | A new prompt is saved only if it is at least `N` tokens longer than a saved prompt that already covers it. Larger: fewer saves and evictions, but up to `N` more tokens re-read on a resume. `0`: save every prompt. See [Tuning `--prefix-min-gain`](https://fastflowlm.com/docs/instructions/server/prefix_cache/#tuning---prefix-min-gain) |
| `--prefix-min-boundary N` | `512` | The system prompt and tools are saved as a shared start, which every request that begins with them resumes from, only when at least `N` tokens long. `0`: any length. Requests that share a long text should carry it in the system message. See [Single requests that share a long text](https://fastflowlm.com/docs/instructions/server/prefix_cache/#single-requests-that-share-a-long-text) |
| `--kv-spill-dir PATH` | off | When the server unloads a model to load another one, write its saved prompts to this folder and read them back when the model is loaded again. Files are kept only while the server runs. See [Switching models](https://fastflowlm.com/docs/instructions/server/prefix_cache/#switching-models---kv-spill-dir) |
| `--kv-spill-max-gb N` | `8` | Most disk space (GB) the files in `--kv-spill-dir` may take; the oldest are deleted first |

`flm run` (CLI mode) does not use it. On `-oga-hipep` models the same two options set how many conversations stay on the GPU (see [oga-hipep](#oga-hipep-oga-models-on-the-gpu), "How many conversations"). See [Prefix Cache (Prompt Reuse)](https://fastflowlm.com/docs/instructions/server/prefix_cache/) for memory per model, how to check that it works, and its limits.

---

### 🎞️ Raw RGB Images (Server Mode)

`minicpm-v-4.7:1b` accepts decoded 8-bit RGB frames in `/v1/chat/completions` (`image_raw`), without JPEG or PNG encoding. These options cap what one request may carry:

| Option | Default | Meaning |
|---|---|---|
| `--max-raw-frames N` | `128` | Most raw frames in one request |
| `--max-raw-mb N` | `128` | Most MiB of raw pixels in one request |
| `--allow-raw-path DIR` | off | Let `image_raw` read frame files (`"path"`) from `DIR`; nothing outside it is read |

See [Raw RGB Images](https://fastflowlm.com/docs/instructions/server/raw_rgb_images/).

### 🎙️ ASR (Automatic Speech Recognition)

**Requirement:** The ASR model (`whisper-v3:turbo`, the default, or `whisper:medium`) must run **with an LLM loaded concurrently**. Enabling `--asr <model tag>` (or `--asr 1` for the default) starts Whisper in the background **while** your chosen LLM loads.

#### CLI mode
```shell
flm run gemma3:4b --asr whisper-v3:turbo  # Load Whisper (whisper-large-v3-turbo) in the background and load the LLM (gemma3:4b) concurrently.
flm run gemma3:4b --asr whisper:medium    # The same with whisper-medium (smaller, slower per token).
```

Then `/input clip.mp3 <follow-up prompt>` (`.wav`, `.flac`, `.mp3`, `.ogg` or `.opus` with Vorbis, Opus or FLAC, `.webm` with Opus; AAC in `.m4a` is not decoded, flm prints why and the session goes on) prints the transcript after `Audio content:` and sends it to the LLM with your prompt.

Add `--timestamps` to print the transcript as timed segments instead, like the openai-whisper CLI (`MM:SS.mmm`, with hours from one hour on):
```shell
flm run gemma3:4b --asr whisper:medium --timestamps
```
```text
Audio content:
[00:00.000 --> 00:04.200]  The first sentence.
[00:04.200 --> 00:07.900]  The second sentence.
```
Each line shows up when the next segment starts; the last one when the clip is done. The LLM still gets the plain text, without times. `--timestamps` works only with `flm run` and a Whisper `--asr` model (`whisper-v3:turbo`, `whisper:medium`). A model that takes audio by itself (Gemma 4, `r2t2:1.7b`) has no segments: there the flag is ignored, with a one-line warning at start-up. A text-only build (`FLM_ENABLE_AUDIO=OFF`) refuses the flag. For timed segments from the server, ask `/v1/audio/transcriptions` for `response_format` `verbose_json`, `srt` or `vtt`.

#### Server mode
```shell
flm serve gemma3:4b --asr whisper-v3:turbo  # Background-load Whisper and initialize the LLM (gemma3:4b) concurrently.
```

`--asr` also takes `r2t2:1.7b` (Confucius4-R2T2, Qwen3-ASR based) in server mode: `flm serve gemma3:4b --asr r2t2:1.7b`, or `flm serve --asr r2t2:1.7b` for speech-to-text only. See the [R2T2 page](https://fastflowlm.com/docs/models/r2t2/). `qwen3-asr:1.7b` works the same way; see the [Qwen3-ASR page](https://fastflowlm.com/docs/models/qwen3-asr/).

> **Note:** In CLI mode (`flm run`) an LLM must be present for end-to-end voice→text→LLM workflows.

See the ASR guide [here](https://fastflowlm.com/docs/models/whisper/)

---

### 🔊 TTS (Text to Speech)

```shell
flm tts qwen3-tts:1.7b-customvoice "Hello there, this is the NPU speaking." --voice ryan -o hello.wav
flm serve qwen3-tts:1.7b-customvoice                   # POST /v1/audio/speech
flm serve qwen3:8b --tts qwen3-tts:1.7b-customvoice    # a chat model and a TTS model side by side
```

`flm tts <model> "<text>"` writes a WAV file (24 kHz, 16-bit, mono; `-o`, default `speech.wav`). It takes `--voice`, `--instructions`, `--language` and `--seed`, and for the voice clone model `qwen3-tts:1.7b-base` `--ref-audio`, `--ref-text` and `--x-vector-only`. `--tts` works with `flm serve` only. See the [Qwen3-TTS page](https://fastflowlm.com/docs/models/qwen3-tts/).

---

### 🧭 Decision Model (System One)

`--decision <tag>` loads a decision model (`d3:lite`) next to the chat model, or alone, and serves `POST /v1/systemone`
(text and images, up to 32,768 input tokens per question; FastFlowLM 1.0.11 or later). `d1:2b` reads text and pictures
(FastFlowLM 1.0.17 or later), `d1-omni:2b` also audio clips and spoken questions (FastFlowLM 1.0.16 or later); both take
32,768 input tokens per question set. `d1-omni:600m` is the small one (yes / no, choice and score questions about text,
pictures or one audio clip, 16,384 positions per question; FastFlowLM 1.0.17 or later), `d1:3b` the largest (yes / no,
choice and score questions about text and pictures, 32,768 input tokens per question set; FastFlowLM 1.0.17 or later).
Decision models run in **Server Mode only** (`flm run d3:lite` prints how to serve it).

```shell
flm serve --decision d3:lite                 # decision model only
flm serve qwen3.5:4b --decision d3:lite      # next to a chat model
flm serve --decision d1:2b                   # d1: text and pictures
flm serve --decision d1-omni:2b              # text, pictures and audio
flm serve --decision d1-omni:600m            # small: text, pictures or one audio clip
flm serve --decision d1:3b                   # largest: text and pictures (yes / no, choice, score)
```

See the d3 guide [here](https://fastflowlm.com/docs/models/d3/) and the d1 guide [here](https://fastflowlm.com/docs/models/d1/)

---

## 💻 Commands Inside CLI Mode

Once inside the CLI, use the following commands. System commands always start with `/` (e.g., `/help`).

---

### 🆘 Help

```text
/?
```

> Displays all available interactive system commands. Highly recommended for first-time users.

---

### 🪪 Model Info

```text
/show
```

> View model architecture, size, **max context size (Adjustable – see bottom)** and more.

---

### 🔄 Change Model

```text
/load [model_name]
```

> Unload the current model and load a new one. KV cache will be cleared.

---

### 💾 Save Conversation

```text
/save
```

> Save the current conversation history to disk.

---

### 🧹 Clear Memory

```text
/clear
```

> Clear the KV cache (model memory) for a fresh start.

---

### 📊 Show Runtime Stats

```text
/status
```

> Display runtime statistics like token count, throughput, etc.

---

### 🕰️ Show History

```text
/history
```

> Review the current session's conversation history.

---

### 🔍 Toggle Verbose Mode

```text
/verbose
```

> Enable detailed performance metrics per turn. Run again to disable.

---

### 📦 List Models

Display all available models and locally downloaded models:

```text
/list
```

---

### 👋 Quit CLI Mode

```text
/bye
```

> Exit the CLI.

---

### 🧠 Think Mode Toggle

Type `/think` to toggle Think Mode on or off interactively in the CLI.

> 💡 **Note**: This feature is only supported on certain models, such as **Qwen3**.

---

### 📂 Load a Local Text File in CLI Mode

Use any file that can be opened in Notepad (like `.txt`, `.json`, `.csv`, etc.).

Format (in CLI mode):

```shell
/input "<file_path>" prompt
```

Example:

```shell
/input "C:\Users\Public\Desktop\alice_in_wonderland.txt" Summarize it into 200 words
```

> Notes:

* Use quotes **only around the file path**
* **No quotes** around the prompt
* File must be plain text (readable in Notepad)

👉 [Download a sample prompt (around 40k tokens)](https://github.com/ROCm/FastFlowLM/blob/main/assets/alice_in_wonderland.txt)  

> ⚠️ **Caution:** a model’s supported context length is limited by available DRAM capacity. For example, with **32 GB** of DRAM, **LLaMA 3.1:8B** cannot run beyond a **32K** context length. For the full **128K** context, we recommend a larger memory system.

If DRAM is heavily used by other programs while running **FastFlowLM**, you may encounter errors due to insufficient memory, such as:

```error
[XRT] ERROR: Failed to submit the command to the hw queue (0xc01e0200):
Even after the video memory manager split the DMA buffer, the video memory manager
could not page-in all of the required allocations into video memory at the same time.
The device is unable to continue.
```

> 🤔 Interested in checking the DRAM usage?

<!-- **Method 1 – Task Manager (Quick View)**   -->
1. Press **Ctrl + Shift + Esc** (or **Ctrl + Alt + Del** and select **Task Manager**).  
2. Go to the **Performance** tab.  
3. Click **Memory** to see total, used, and available DRAM, as well as usage percentage.  

<!-- **Method 2 – Resource Monitor (Detailed View)**  
1. Press **Windows + R**.  
2. Type:  ```resmon```
3. Press **Enter**.  
4. Go to the **Memory** tab to view detailed DRAM usage and a per-process breakdown. -->

---

### 🌄 Loading Images in CLI Mode (for VLMs only, e.g. gemma3:4b)

Supports **.png** and **.jpg** formats.  

```shell
/input "<image_path>" prompt
```

Example:

```shell
/input "C:\Users\Public\Desktop\cat.jpg" describe this image
```

> Notes:

* Make sure the model you are using is a **vision model (VLM)** (e.g., gemma3:4b) 
* Put quotes **only around the file path**  
* Do **not** use quotes around the prompt  
* Image must be in **.jpg** or **.png** format  

---

### ⚙️ Set Variables

```text
/set
```

> Customize decoding parameters like `top_k`, `top_p`, `temperature`, `context length (max)`, `generate limit`, etc.

> ⚠️ **Note:** Providing invalid or extreme hyperparameter values may cause inference errors.
> `generate limit` sets an upper limit on the number of tokens that can be generated for each response. Example:

```text
/set gen-lim 128
```

---

## 📊 Benchmarking Tool

Use the FLM benchmarking tool to measure a model's performance across different context lengths.

Each benchmark tests context lengths from `1k` to `32k`, running `2` iterations at each length.

```shell
flm bench llama3.2:1b
```

If the model is not downloaded yet, `flm bench` pulls it first, like `flm run` and `flm serve` (add `--modelscope` to download from ModelScope):

```shell
flm bench llama3.2:1b --modelscope
```

Change the iteration times by `bench-iterations`:

```shell
flm bench llama3.2:1b --bench-iterations 4
```

Cap the longest context tested with `-c` / `--ctx-len`:

```shell
flm bench llama3.2:1b --ctx-len 8192
```

The value is rounded down to a power-of-two number of `k` (e.g. `-c 5000` tests `1k`, `2k` and `4k`), and model-specific limits still apply. Without it, the benchmark runs up to `32k`.

FLM prints the results in your terminal and also saves them as a CSV file in the current folder for later reference.

```text
[FLM]  === Benchmark Results ===

 Context Length |              TTFT (s) |      Prefill Speed (tok/s) |     Decoding Speed (tok/s)
----------------------------------------------------------------------------------------------------
             1k |       0.815 ±   0.012 |        1233.57 ±     17.91 |       61.39 ±      0.46
             2k |       1.144 ±   0.035 |        1728.16 ±     55.68 |       59.04 ±      0.36
             4k |       1.955 ±   0.009 |        2001.55 ±      9.22 |       54.32 ±      0.47
             8k |       3.821 ±   0.010 |        2037.62 ±      5.40 |       46.89 ±      0.19
            16k |       9.144 ±   0.011 |        1698.20 ±      2.08 |       37.20 ±      0.14
            32k |      26.346 ±   0.037 |        1177.16 ±      1.53 |       26.38 ±      0.07
----------------------------------------------------------------------------------------------------
```

---

## 🗂️ Others

### 🛠 Change Default Context Length (max)

You can find more information about available models here:  

```
C:\Program Files\flm\model_list.json
```

You can also change the `default_context_length` setting.

> ⚠️ **Note:** Be cautious! The system reserves DRAM space based on the context length you set.  
> Setting a longer default context length may cause errors on systems with smaller DRAM.
> Also, each model has its own context length limit (examples below).  
> - **qwen3-tk:4b** → up to **256k** tokens  
> - **gemma3:4b** → up to **128k** tokens
> - **gemma3:1b** → up to **32k** tokens
> - **llama3.x** → up to **128k** tokens
