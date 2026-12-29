---
layout: docs
title: Get Started (Linux)
nav_order: 2
has_children: false
---

# Linux NPU Support

This article will teach you how to run LLMs on your **AMD XDNA2 NPU** on Linux using **FastFlowLM**.  
Get set up and then show us what you build!

**Date:** March 5, 2026  
**Authors:** [Lemonade-server🍋](https://lemonade-server.ai/) and FastFlowLM contributors

## 📢 FastFlowLM Linux Support

[FastFlowLM](https://github.com/ROCm/FastFlowLM) is a lightweight LLM runtime optimized for **AMD NPUs**.  
Today, FastFlowLM is adding support for **Ubuntu, Arch, and other distros** to enable **fast, low-power LLMs** on **Ryzen™ AI PCs that run Linux**.

This article will help you:

- Understand **Linux NPU support status** and required platform versions
- Install the **FLM + driver stack** for your distribution
- Validate your setup with `flm validate`
- Fix common **firmware, driver, and memlock issues**

---

## ⚙️ Hardware Requirements

### Supported processors

NPU models (the `flm` family, for example `qwen3.5:9b`) on Linux require an **AMD XDNA2 NPU**. GPU models (the `-oga-hipep` family) do not need an NPU. They need a supported AMD GPU and the hip-ep package; see [oga-hipep](instructions/cli.md#oga-hipep-oga-models-on-the-gpu).

| Ryzen AI family | Codename | Status |
|---|---|---|
| Max 300-series | Strix Halo | Supported |
| 300-series | Kraken Point, Strix Point | Supported |
| 400-series | Gorgon Point | Supported |
| Z2 Extreme | Handheld devices | Supported |

> **Note:** Ryzen AI 7000 / 8000 / 200-series chips have **XDNA1**, which is **not supported**.

---

## 🧰 Software Requirements

### Runtime stack

The NPU requires specific firmware, kernel version, driver, and runtime software to function.  
The quickstart guide below will help you install these requirements.

| Item | Requirement |
|---|---|
| NPU firmware | Version 1.1.0.0 or later |
| Kernel + driver | Kernel **7.0+** with `amdxdna`, or `amdxdna-dkms` |
| Runtime | FastFlowLM installed |
| Memlock limit | Must be high enough for NPU execution |

---

## 🚀 Quickstart

## Supported Distributions
- Ubuntu 24.04 LTS
- Ubuntu 25.10
- Ubuntu 26.04
- Arch Linux
- ALT Linux (Sisyphus)
- Other (Generic Linux)

---

## 1. Prerequisites
- `amdxdna` driver (included in kernel 7.0+, or via `amdxdna-dkms`)
- NPU firmware version 1.1.0.0 or later
- Python 3.8+
- XRT stack from AMD

---

## 2. System Preparation

### Ubuntu (24.04, 25.10)

#### 1. Add the AMD XRT PPA (Required for NPU/XDNA)
The AMD XRT stack is a prerequisite for NPU support. Add AMD's PPA:
```sh
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
```
See [lemonade-team/stable PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable) for details.

#### 2. Install XRT and NPU Drivers
```sh
sudo apt install libxrt-npu2 amdxdna-dkms
```

#### 3. Reboot
```sh
sudo reboot
```

#### 4. Install FastFlowLM
- Download the latest `.deb` package from the [Releases page](https://github.com/ROCm/FastFlowLM/releases):

```sh
sudo apt install ./fastflowlm*.deb
```

#### 5. (NPU) Check memlock limit
- Run:
   ```sh
   ulimit -l
   ```
- If not `unlimited`, add to `/etc/security/limits.conf`:

   `*    soft    memlock    unlimited`   
   `*    hard    memlock    unlimited`
- Reboot system

---

### Ubuntu 26.04, Arch, and Others

For Ubuntu 26.04 and other distributions, check this [Linux NPU setup guide](https://lemonade-server.ai/flm_npu_linux.html).

#### Arch Linux

Arch users need the `amdxdna` kernel driver, NPU firmware, XRT, and the AMD XDNA XRT plugin:

```sh
sudo pacman -Syu
sudo pacman -S linux-firmware-other xrt xrt-plugin-amdxdna
sudo reboot
```

Check the running kernel version and which `amdxdna` module it uses:

```sh
uname -r
modinfo -F filename amdxdna
```

**Kernel 7.0 or later:** use the in-tree driver. The path should be under `kernel/drivers/accel/amdxdna/`, and you do not need `amdxdna-dkms`. If it is installed, DKMS may skip the build because of the package's `BUILD_EXCLUSIVE` directives; this is harmless.

**Kernel older than 7.0:** install the headers package for your kernel (for example `linux-lts-headers` for `linux-lts`) and `amdxdna-dkms` from the AUR using your preferred AUR workflow, then reboot. If needed, rebuild the DKMS module for the running kernel:

```sh
sudo dkms autoinstall -k "$(uname -r)"
sudo depmod -a
sudo reboot
```

If you need to rebuild a specific DKMS version, check `dkms status` and use that version explicitly.

After rebooting, `modinfo -F filename amdxdna` should contain `updates/dkms`. If it still points under `kernel/drivers/accel/amdxdna/` on a kernel older than 7.0, the in-tree driver is being used instead of the DKMS module.

Then confirm XRT can see the NPU:

```sh
xrt-smi examine
```

If `flm validate` passes but `flm run` fails with `No such device with index '0'`, XRT does not see a device. Make sure `xrt-plugin-amdxdna` is installed and `xrt-smi examine` lists the NPU.

If `flm run` or `xrt-smi examine` prints `libxrt_driver_xdna.so.2: undefined symbol: _ZN8xrt_core7elf_int18get_partition_sizeERKN3xrt3elfE`, the `xrt` and `xrt-plugin-amdxdna` packages do not match: Arch ships `xrt` 2.25.0, while `xrt-plugin-amdxdna` is still built from the 2.21.75 tag, so XRT cannot load the plugin and finds no device ([amd/xdna-driver#1806](https://github.com/amd/xdna-driver/issues/1806)). Until a matching plugin is released, install the `xrt` build that matches the plugin and hold it:

```sh
sudo pacman -U https://archive.archlinux.org/packages/x/xrt/xrt-1:2.21.75-14-x86_64.pkg.tar.zst
```

Add `IgnorePkg = xrt` under `[options]` in `/etc/pacman.conf`, confirm that `flm run` starts a model, and remove the `IgnorePkg` line once `xrt-plugin-amdxdna` moves past 2.21.75. Preloading a library that only provides the missing symbol is not a fix: the two versions also number XRT's device queries differently.

`xrt-smi` from this older package is linked against Boost 1.92, so with Boost 1.93 installed it stops with `libboost_filesystem.so.1.92.0: cannot open shared object file`. This does not affect `flm`; use `flm run` as the check instead.

> **Arch firmware note:** Some `linux-firmware-other` versions ship both 1.0 and 1.1 NPU firmware for `17f0_10`. On stock Linux 6.19, forcing `npu.sbin.zst` to 1.1 firmware can make the NPU disappear because the in-tree driver expects the older firmware protocol. Use `amdxdna-dkms` or a newer kernel that supports the protocol-7 firmware path, then verify `flm validate` reports firmware `1.1.x`.

---

### ALT Linux (Sisyphus)

FastFlowLM is packaged in the ALT Linux **Sisyphus** repository, together with the XRT userspace stack (`xdna-driver`). No third-party repositories are needed.

#### 1. Check the requirements

- Kernel **7.0+** with the in-tree `amdxdna` driver (Sisyphus `kernel-image-7.x`).
- NPU firmware **1.1.0.0 or later**, provided by the `firmware-linux` package.

#### 2. Install FastFlowLM and the XRT stack

```sh
sudo apt-get update
sudo apt-get install fastflowlm
```

This installs `flm` into `/usr/bin`, the engine libraries into `/usr/lib64/fastflowlm`, and the model metadata into `/usr/share/flm`. The `xrt-plugin-amdxdna` package connects XRT to the in-kernel `amdxdna` driver and also installs `/etc/security/limits.d/99-amdxdna.conf`, which raises the memlock limit for the `render` group.

#### 3. Reboot

Reboot to load the new driver and firmware, and to apply the memlock limits (re-login is enough for the limits change).

#### 4. Verify

```sh
xrt-smi examine
flm validate
flm run llama3.2:1b
```

---

### Building from Source

1. Clone the repository:
   ```sh
   git clone https://github.com/ROCm/FastFlowLM.git
   cd FastFlowLM
   ```
2. Build:
   ```sh
   cd src
   cmake --preset linux-default
   cmake --build --preset linux-default -j$(nproc)
   cmake --install --preset linux-default
   ```

#### Optional Gemma 4 Source Build

By default, FLM links the prebuilt Gemma 4 engine from `src/lib/<backend>/`. To build the engine from `src/detail/` on Linux:

```sh
cd src
cmake --preset linux-default -DFLM_BUILD_GEMMA4E=ON
cmake --build build
```

CMake caches `FLM_BUILD_GEMMA4E`. To switch back to the prebuilt engine, reconfigure with `-DFLM_BUILD_GEMMA4E=OFF` or use a fresh build directory.

| Option | Default | Effect |
|---|---:|---|
| `FLM_BUILD_GEMMA4E` | `OFF` | Build `gemma4e_npu` from `src/detail/` instead of using the prebuilt engine. |
| `FLM_ENGINE_NATIVE_ARCH` | `OFF` | Add `-march=native`. This produces host-specific binaries that should not be redistributed. |
| `FLM_ENGINE_VERBOSE` | `0` | Set the logging level for the source-built engine. |
| `FLM_ENGINE_DEBUG_LEVEL` | `0` | Set the debug level for the source-built engine. |
| `FLM_OVERRIDE_FLAGS` | empty | Add compile flags for operator overrides. See `src/include/flm_override.hpp`. |

#### Text-only Build (no audio)

`FLM_ENABLE_AUDIO=OFF` builds FLM without any audio code. The `linux-text-only` preset sets it and builds into `src/build_text_only`:

```sh
cd src
cmake --preset linux-text-only
cmake --build --preset linux-text-only -j$(nproc)
sudo cmake --install build_text_only
```

What the text-only build leaves out:

- the audio decoders: libopus, libogg and libvorbis (not downloaded, built or linked) and dr_wav / dr_flac / dr_mp3
- pocketfft (the FFT behind the audio features) and all audio feature code
- the speech-to-text models Whisper (`whisper-v3:turbo`, `whisper:medium`), Qwen3-ASR (`qwen3-asr:1.7b`, `r2t2`), Cohere Transcribe (`cohere-transcribe2:nano`) and Parakeet-TDT (`parakeet-tdt-v2:0.6b`, `parakeet-tdt-v3:0.6b`): their code, their engine libraries (`libwhisper_npu.so`, `libqwen3_asr_npu.so`, `libcohere_asr_npu.so`, `libparakeet_tdt_npu.so`) and their NPU kernels are not installed
- the text-to-speech models Qwen3-TTS (`qwen3-tts:1.7b-customvoice`, `qwen3-tts:1.7b-base`): their code, their engine library (`libqwen3_tts_npu.so`) and their NPU kernels are not installed
- loading FFmpeg at run time for video input (`FLM_VIDEO_FFMPEG` is forced `OFF`): flm never opens libavformat or libavcodec

What still works: every text model, image input, embeddings, and the d3 decision models (frame lists; encoded videos are refused). Gemma 4, Nemotron 3.5 Bolt and EmbeddingGemma 2 (`embed-gemma2:740m`) keep text and image input and lose only audio input.

How a text-only build answers audio requests:

| Request | Answer |
|---|---|
| `flm list`, `GET /v1/models` | no speech-to-text or text-to-speech models; no model lists `audio` |
| `flm pull` / `flm run` / `flm serve` / `flm tts` of a speech model | error: not in this build |
| `flm run` / `flm serve` with `--asr` / `-a`, `flm serve` with `--tts` | error: not in this build |
| `POST /v1/audio/transcriptions`, `POST /v1/audio/speech` | HTTP 400 |
| audio in a chat request (`input_audio` parts, `audios`) | HTTP 400 |
| `flm version` | `FLM v<version> (text-only build: no audio)`; `--json` and `GET /api/version` add `"audio": false` |

**Audio libraries and their licences.** FLM no longer uses FFTW (GPL-2.0-or-later): v1.0.10 replaced it with pocketfft. In the standard build the audio code is:

| Library | Licence | How it is used |
|---|---|---|
| pocketfft | BSD-3-Clause (its FFTW-derived DCT-IV part is under the same BSD-3-Clause licence by permission of the FFTW authors, and FLM does not compile it in) | compiled into flm |
| libopus 1.6.1, libogg 1.3.6, libvorbis 1.3.7 | BSD-3-Clause | static libraries linked into flm |
| dr_wav, dr_flac, dr_mp3 (dr_libs) | public domain (Unlicense) or MIT-0, your choice | compiled into flm |
| FFmpeg | LGPL-2.1-or-later, or GPL when built with GPL parts | not linked and not shipped; the standard build loads the FFmpeg already installed on the machine at run time, only to decode video for d3 |

Their notices are in `THIRD_PARTY_NOTICES.txt`, which every package installs. The text-only build removes all of the libraries in this table.

#### Advanced Build Options

**Static Build with Bundled XRT/XDNA**

To build a fully static binary that bundles XRT and the XDNA driver (no system XRT required):

```sh
cd src
cmake --preset linux-static
cmake --build build -j$(nproc)
sudo cmake --install build
```

This will automatically fetch and build XRT (v2.21.75) and the XDNA driver from source if not found on your system. The resulting binary is fully self-contained and more portable.

---

## 3. Validating NPU Setup

To validate your NPU setup, run:
```sh
flm validate
```
You should see output similar to:
```
[Linux]  Kernel: 7.0.0-rc1-00052-g27936bfca73d
[Linux]  NPU: /dev/accel/accel0
[Linux]  NPU FW Version: 1.1.2.64
[Linux]  Memlock Limit: infinity
```

On Linux, `flm validate` checks the kernel DRM path. `flm run` uses XRT. If validation succeeds but running a model fails with `No such device with index '0'`, run `xrt-smi examine` and install the XRT AMD XDNA plugin for your distribution.

---

## 📚 Additional resources

- [Lemonade-server🍋](https://lemonade-server.ai/)
- [Lemonade GitHub issues](https://github.com/lemonade-ai/lemonade/issues)
- [Lemonade Discord](https://discord.gg)

---