<p align="center">
  <a href="https://www.fastflowlm.com" target="_blank">
    <img src="assets/logo.png" alt="FastFlowLM Logo" width="200"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/NPU-Optimized-red" />
  <a href="https://rocm.github.io/hip-ep/docs/benchmarks/"><img src="https://img.shields.io/badge/GPU-hip--ep%20benchmarks-red" alt="GPU models and performance on hip-ep" /></a>
</p>

## ⚡ FastFlowLM (FLM) — Unlock Ryzen™ AI

**Chat, see, listen, and search with local AI — on the silicon already inside your Ryzen™ AI PC.**

FastFlowLM runs LLMs with **Vision**, **Audio**, **Embedding**, and **MoE** support on AMD Ryzen™ AI, on both the **NPU** and the **iGPU** for full SoC support. Setup takes minutes.

The iGPU path (`oga-hipep`) runs on Windows and on Linux with glibc 2.43 and the libstdc++ of GCC 15 or newer (Ubuntu 26.04 or later); on Linux it needs `libamdhip64-7` and `libhipblaslt1` (or another ROCm that provides `libhipblaslt.so.1`), which the XRT `.deb` recommends.


- 🔋 **No discrete GPU needed.** Over 10× more power-efficient than GPU-first stacks, and faster.
- 🧠 **Long context.** Up to 256k tokens.
- 🪶 **Tiny and quick to install.** A 17 MB runtime that installs in about 20 seconds.
- 💻 **Familiar to use.** One command to run a model, built for NPUs from the first line of code.
- 📦 **Dedicated to Ryzen™ AI.** The only out-of-box runtime built exclusively for Ryzen™ AI, with both NPU and iGPU support.
- 🔓 **Open NPU backend.** The FLM NPU backend design is now fully open source: engines, NPU kernels and the weight converter are in [`flm-dev-kit/`](./flm-dev-kit/README.md).
- 📊 **GPU models and performance.** hip-ep is the GPU (iGPU) side of FLM. Check supported GPU models and measured speeds in [`hip-ep-benchmarks`](https://rocm.github.io/hip-ep/docs/benchmarks/).

Your Ryzen™ AI silicon is ready to work. FastFlowLM puts all of it to use.

> FastFlowLM (FLM) supports all Ryzen™ AI Series chips with XDNA2 NPUs (Strix, Strix Halo, Kraken, and Gorgon Point).

---

## 🔗 Quick Links

  🔽 **[Download](https://github.com/ROCm/FastFlowLM/releases/latest/download/flm-setup.msi)** | 📊 **[Benchmarks](https://fastflowlm.com/docs/benchmarks/)** | 📦 **[Model List](https://fastflowlm.com/docs/models/)** | 🖥️ **[GPU Benchmarks (hip-ep)](https://rocm.github.io/hip-ep/docs/benchmarks/)**  

  🐧 **[Linux Getting Started Guide](./docs/linux-getting-started.md)**

  📖 **[Docs](https://fastflowlm.com/docs)** | 📺 **[Demos](https://www.youtube.com/playlist?list=PLf87s9UUZrJoDdz639Yc6w1UTyJ4cFHZ1)** | 💬 **[Discord](https://discord.gg/z24t23HsHF)** 

---

## 🚀 Quick Start

A packaged FLM Windows installer is available here: [**flm-setup.msi**](https://github.com/ROCm/FastFlowLM/releases/latest/download/flm-setup.msi). For more details, see the [release notes](https://github.com/ROCm/FastFlowLM/releases/).

📺 [**Watch the quick start video (Windows)**](https://www.youtube.com/watch?v=mYOfDNkyBII)

> [!IMPORTANT]  
> ⚠️ Use the **latest** AMD NPU driver — **32.0.203.311 or above** (check via Task Manager→Performance→NPU or Device Manager). Earlier versions are no longer supported.  
> ⚙️ **Tip:**
>   * **RECOMMENDED**: Try running **Windows Update** or **[Driver Download](https://www.amd.com/en/support)**.
>   * **[Official AMD Install Doc](https://ryzenai.docs.amd.com/en/latest/inst.html#install-npu-drivers)** *(AMD account required)*.
>   * **[Unofficial forum downloads](https://www.elevenforum.com/t/drivers-amd-npu-ryzen-8xxx-9xxx-apu.24220/)** *(CAUTION: third-party content not verified by AMD; download and use at your own risk)*.

After installation, open **PowerShell** (`Win + X → I`). To run a model in terminal (**CLI Mode**):
```powershell
flm run llama3.2:1b
```
> **Notes:**
> - Internet access to HuggingFace is required to download the optimized model kernels.
> - Sometimes downloads from HuggingFace may get corrupted. If this happens, run `flm pull <model_tag> --force` (e.g. `flm pull llama3.2:1b --force`) to re-download and fix them.
> - By default, models are stored in:
>   - **Windows**: `C:\Users\<USER>\.flm\models\`
>   - **Linux**: `~/.config/flm/`
> - During installation on Windows, you can select a different base folder (e.g., if you choose `C:\Users\<USER>\flm`, models will be saved under `C:\Users\<USER>\flm\models\`).
> - On Linux, you can override the default location by setting the `FLM_MODEL_PATH` environment variable.
> - To disable the startup version check, set `FLM_DISABLE_UPDATE_CHECK=1`.
> - ⚠️ If HuggingFace is not accessible in your region, manually download the model ([check this issue](https://github.com/ROCm/FastFlowLM/issues/2)) and place it in the chosen directory.   

🎉🚀 FastFlowLM (FLM) is ready — your NPU is unlocked and you can start chatting with models right away!

Open **Task Manager** (`Ctrl + Shift + Esc`). Go to the **Performance** tab → click **NPU** to monitor usage.  

> **⚡ Quick Tips:**  
> - Use `/verbose` during a session to turn on performance reporting (toggle off with `/verbose` again).   
> - Type `/bye` to exit a conversation.  
> - Run `flm list` in PowerShell to show all available models.  

To start the local server (**Server Mode**):
```powershell
flm serve llama3.2:1b
```
> The model tag (e.g., `llama3.2:1b`) sets the initial model, which is optional. If another model is requested, FastFlowLM will automatically switch to it. The local server runs on port 52625 (default).  

**[![FastFlowLM Docs](https://img.shields.io/badge/FastFlowLM-Detailed%20Instructions-red?style=flat&logo=readthedocs)](https://fastflowlm.com/docs/instructions/)**

---

## 📰 In the News

- 12/04/2026 🎉 The **FLM NPU backend design is now fully open source.** The engine libraries, NPU kernels (`.xclbin`) and weight converter are all in **[`flm-dev-kit/`](./flm-dev-kit/README.md)**, with build instructions for each part.

- 11/30/2026 🎉 The **Tencent Hy Translate** browser extension now runs **fully offline on the Ryzen™ AI NPU**, powered by FLM — webpage, selection and text translation with **Hy-MT2-1.8B** (4-bit), and **[Hy-MT3-1.8B](https://fastflowlm.com/docs/models/hy-mt3/)** is also supported. Install it for **[Chrome](https://chromewebstore.google.com/detail/tencent-hy-translate-a-pe/plkeongecagdacbbldjkoaijdogfkhof)** or **[Edge](https://microsoftedge.microsoft.com/addons/detail/npohaablejgdcokflkffadojdconaacm)**.

- 11/23/2026 🎉 Starting from **v1.0.13**, FLM has a **HIP EP backend** that enables **GPU (iGPU)** execution, alongside the NPU, for full SoC support on Ryzen™ AI.

- 10/19/2026 🎉 FLM now powers **live-stream danmaku (bullet comment) translation** in **[Bilibili](https://www.bilibili.com/)**'s official streaming app — the translation runs locally on the Ryzen™ AI NPU. Become a streamer and try it on your AI PC: **[download the Bilibili Live app](https://link.bilibili.com/p/eden/download#/web)**.

- 08/11/2026 🎉 FLM is now part of **[ROCm](https://github.com/ROCm/FastFlowLM)** (v1.0.0) — the repo has moved to AMD's open-source ROCm organization.

<details>
<summary><b>See more</b></summary>

- 08/11/2026 🎉 FLM releases its first **SmolVLA** model (v1.0.0) — a Vision-Language-Action robotics policy running on the NPU. See the **[model card](https://fastflowlm.com/docs/models/smolvla/)** and **[benchmarks](https://fastflowlm.com/docs/benchmarks/smolvla_results/)**.

- 07/28/2026 🎉 FLM can now download models from **[ModelScope](https://modelscope.cn/)** (v0.9.46) — add `--modelscope` to `flm pull`, `flm run` or `flm serve` to get the same models from ModelScope instead of Hugging Face. See the **[CLI guide](https://fastflowlm.com/docs/instructions/cli/)**.

- 07/17/2026 🎉 FLM is now part of AMD **[news](https://www.amd.com/en/blogs/2026/fastflowlm-joins-amd-to-advance-ai-inference.html)**. Read **[our story](./flm_story.md)** — from a 2025 university project to AMD.

- 03/11/2026 🎉 FLM now supports Linux 🐧 ! To get started, check out the **[quick start guide](https://fastflowlm.com/docs/install_lin/)** or the **[Lemonade Server docs](https://lemonade-server.ai/flm_npu_linux.html)**, and watch the **[short video](https://www.youtube.com/watch?v=tXRchP3sKA8)** for a quick walkthrough of FLM on Linux via Lemonade 🍋.

- 10/01/2025 🎉 FLM was integrated into AMD's **[Lemonade Server](https://lemonade-server.ai/)** 🍋. Watch this **[short demo](https://www.youtube.com/watch?v=w0Tb3h4WUnE)** about using FLM in Lemonade.

</details>

---

## 🧠 Local AI on Ryzen™ AI

FLM makes it easy to run cutting-edge **LLMs** (and now **VLMs**) locally with:
- ⚡ Fast and low power
- 🧰 Simple CLI and API (REST and OpenAI API)
- 🔐 Fully private and offline

No model rewrites, no tuning — it just works.

---

## 💡 Real-World Use Cases

FLM runs real applications locally on Ryzen™ AI — exactly like llama.cpp or Ollama, but on the NPU and iGPU:

- **Offline translation** — the [Tencent Hy Translate](https://chromewebstore.google.com/detail/tencent-hy-translate-a-pe/plkeongecagdacbbldjkoaijdogfkhof) browser extension translates webpages, selections and text fully offline on the NPU.
- **Live-stream translation** — Bilibili's official streaming app uses FLM for local danmaku (bullet comment) translation.
- **Writing and world-building tools** — [Ghostwriter](https://github.com/Atomic-Germ/Ghostwriter) checks manuscripts for continuity and consistency, using [NuExtract3-4B-NPU2](https://huggingface.co/Atomic-Germ/NuExtract3-4B-NPU2) to extract characters, places and events over the OpenAI-compatible API.
- **Desktop and server assistants** — FLM is integrated into [Lemonade Server](https://lemonade-server.ai/) and exposes REST and OpenAI-compatible endpoints, so existing chat apps, RAG pipelines, structured-output tools and IDE assistants can target it with no model rewrites.
- **Multimodal and embeddings** — local image understanding, audio transcription and summarization, and document search/embeddings all stay on-device.
- **Robotics** — the [SmolVLA](https://fastflowlm.com/docs/models/smolvla/) Vision-Language-Action policy runs on the NPU.

If you built something with FLM, share it in [Discussions](https://github.com/ROCm/FastFlowLM/discussions) or [Discord](https://discord.gg/z24t23HsHF).

---

## ✅ Highlights

- **Dedicated to AMD Ryzen™ AI** — runs on the NPU and the iGPU for full SoC support, no discrete GPU needed
- **Lightweight runtime (17 MB)** — installs within **20 seconds**, easy to integrate    
- **Familiar to use** — a single-command CLI, built for NPUs from the start  
- **Support for long context windows** — up to 256k tokens (e.g., Qwen3-4B-Thinking-2507)  
- **No low-level tuning required** — You focus on your app, we handle the rest

---

## 📄 License

- All of FastFlowLM is open-source under the MIT License: orchestration code, CLI tools and the NPU kernels.  
- The FastFlowLM developer kit in [`flm-dev-kit/`](./flm-dev-kit/) (NPU engine and kernel sources, the Q4NX converter, and the prebuilt aiebu libraries the engines link) is open-source under the MIT License. Files that carry their own license line, such as code derived from mlir-aie, keep that license.  
- Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.txt](./THIRD_PARTY_NOTICES.txt).
- Please acknowledge FastFlowLM in your README/project page (or product) as follows:
  ```
  Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)
  ```
  
---

💬 Have **feedback/issues** or want **early access** to our new releases? [Open an issue](https://github.com/ROCm/FastFlowLM/issues/new) or [Join our Discord community](https://discord.gg/z24t23HsHF)

---

## 🙏 Acknowledgements

- Powered by the advanced **AMD Ryzen™ AI NPU architecture**
- Inspired by the widely adopted [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Ollama](https://github.com/ollama/ollama)
- Tokenization accelerated with [MLC-ai/tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp)
- Chat formatting via [Google/minja](https://github.com/google/minja)
- Constrained decoding (tool calls, structured output) powered by [MLC-ai/xgrammar](https://github.com/mlc-ai/xgrammar)
- Low-level kernels optimized using the powerful [IRON](https://github.com/amd/iron)+[AIE-MLIR](https://github.com/Xilinx/mlir-aie)

---

## 🛠️ Building from Source

For developers who want to build FastFlowLM from source, we provide CMake presets for a convenient and consistent build experience.

To build the NPU engines, kernels and weight converter themselves, see [flm-dev-kit/README.md](flm-dev-kit/README.md).

### Prerequisites

- Git
- CMake (version 3.22 or higher)
- A C++20 compatible compiler (e.g., GCC, Clang, MSVC)
- Ninja (recommended)

### Build Instructions

More details on the exact procedure, with dependencies to be installed, for Linux can be found in [linux-getting-started.md](docs/linux-getting-started.md).

1.  **Clone the repository:**

    ```bash
    git clone --recursive https://github.com/ROCm/FastFlowLM.git
    cd FastFlowLM/src
    ```

2.  **Configure CMake using presets:**

    -   **For Linux:**

        ```bash
        cmake --preset linux-default
        ```

        This will configure the build to install to `/opt/fastflowlm`.

        To build the Gemma 4 engine from source instead of using the prebuilt engine:

        ```bash
        cmake --preset linux-default -DFLM_BUILD_GEMMA4E=ON
        cmake --build build
        ```

        CMake caches this option. To switch back to the prebuilt engine, reconfigure with `-DFLM_BUILD_GEMMA4E=OFF` or use a fresh build directory.

    -   **For Windows (in a developer command prompt):**

        ```bash
        cmake --preset windows-default
        ```

        Add `-DFLM_BUILD_GEMMA4E=ON` to build the Gemma 4 engine from source.

3.  **Build the project:**

    ```bash
    cmake --build build
    ```

4.  **Install the project (optional):**

    -   **For Linux:**

        ```bash
        sudo cmake --install build
        ```

    -   **For Windows (with administrator privileges):**

        ```bash
        cmake --install build
        ```
