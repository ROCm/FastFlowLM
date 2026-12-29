---
layout: docs
title: Qwen4
parent: Benchmarks
nav_order: 25
---

## ⚡ Performance and Efficiency Benchmarks

This section reports the performance of Qwen4 on NPU with FastFlowLM (FLM).

> **Note:** 
> - Linux prefill results for `Qwen4-35B-A3B` reflect **FastFlowLM v1.0.18** (`SHARE_Q8_0` dense prefill + 16-channel routed MoE + control-packet switches, +14% to +19% faster over v1.0.17 on the same Linux machine: 1k `903 → 1075`, 2k `1180 → 1362`, 32k `854 → 974` tokens/s; teacher-forced KL vs BF16 `0.0683`, top-1 `94.66%` over 51 prompts / 3,223 positions). Windows prefill, decode and image results are based on FastFlowLM v1.0.17 (2k prompt: 1169 tokens/s; image TTFT 1.7x to 2.3x lower than v1.0.16). The DFlash 2 table was measured with v1.0.16.
> - Qwen4-35B-A3B-lowmem (`qwen4-lowmem:35b-a3b`, routed experts on the CPU) and `qwen4-dflash2:35b-a3b` need v1.0.16, the first release that supports them. `qwen4-lowmem-dflash2:35b-a3b` (low-memory package with the same DFlash 2 draft) needs v1.0.18 or later.
> - Under FLM's default NPU power mode (Performance)  
> - Decoding runs the step's matrix work (the 8 routed experts and the shared expert, the dense projections and the LM head) on the NPU.
> - Newer versions may deliver improved performance.

---

### **Test System:** 

Two Strix Halo machines, both running v1.0.17 (the v1.0.18 Linux prefill row and the long-context table come from the same Linux machine running v1.0.18); performance is comparable to other Strix Halo and Strix Point systems.

- **Linux:** AMD Ryzen™ AI MAX+ PRO 395 with 128 GB DRAM, the development system behind the v1.0.16 tables, running `main` at f8ea432 (v1.0.17).
- **Windows:** AMD Ryzen™ AI MAX+ 395 FastFlowLM CI runner, running the v1.0.17 CI build with the Windows host fix (`main` at dea0fbe). The image tables come from this runner.

> Qwen4-35B-A3B prefill on Windows is now within about 3% of Linux (2k prompt: 1169 against 1180 tokens/s; a second Windows CI runner measures 1171), up from 789 before the Windows host fix: v1.0.17 writes the host math between the NPU stages (exp, sigmoid, softmax, norms) in AVX-512 itself, where the Windows compiler had left it scalar, and on Windows pins its host threads one per CPU core (`Q4M_POOL_PIN=0` in the environment turns the pinning off). Decode is about the same on both. Qwen4-35B-A3B-lowmem, which runs its routed experts on the CPU, is still slower on Windows (2k prompt: 293 against 414 tokens/s). The DFlash 2 table came from the Linux development system with v1.0.16. Compare versions within one machine, not across the two (for example, with the v1.0.16 vision code the 720p image TTFT is 2.7 s on the development system and 2.9 to 3.1 s on the CI runner).

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **OS** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen4-35B-A3B**  | XDNA2    | Linux | 14.9 | 14.8 | 14.5 | 14.4 | 14.1 | 13.9 |
| **Qwen4-35B-A3B**  | XDNA2    | Windows | 14.7 | 14.6 | 14.4 | 14.2 | 13.9 | 13.7 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | Linux | 15.1 | 15.1 | 15.1 | 14.6 | 14.4 | 14.2 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | Windows | 12.8 | 12.7 | 12.4 | 12.3 | 12.1 | 11.7 |

> `flm bench`, mean of 3 runs. Qwen4-35B-A3B-lowmem runs its routed experts on the CPU, so its speed depends most on the machine's CPU and memory and on other load.

---

### 🚀 DFlash 2 draft: decode speed against `qwen4:35b-a3b` (TPS, greedy, 256 new tokens, thinking on)

`qwen4-dflash2:35b-a3b` is the same model decoded with a [DFlash 2 draft](https://fastflowlm.com/docs/models/qwen/#-model-card-qwen4-35b-a3b-with-a-dflash-2-draft) (FLM v1.0.16 or later). Both columns ran with v1.0.16 on the 128 GB development system, one request at a time.

| **Prompt** | **`qwen4:35b-a3b`** | **`qwen4-dflash2:35b-a3b`** | **Speedup** | **Accepted per step (of 7)** |
|---|--------:|--------:|--------:|--------:|
| Open chat | 14.57 | 22.8 | 1.56x | 1.7 |
| Code | 14.75 | 27.6 | 1.87x | 2.3 |
| Word problem 1 | 14.89 | 55.2 | 3.71x | 5.9 |
| Word problem 2 | 15.15 | 45.7 | 3.02x | 4.7 |
| Math | 14.65 | 48.8 | 3.33x | 4.5 |
| **Mean** | **14.80** | **40.0** | **2.70x** | |

One speculative step (the draft plus the NPU check of 8 positions) takes about 127 ms, against about 68 ms for a plain token. A step pays off once it commits about 2 tokens; when the draft predicts worse than that, the adaptive guard decodes plainly, so no answer runs below the plain speed. Over a wider mix of 27 prompts (math, code, chat, writing, Chinese and Japanese, translation, tools, thinking off, long documents) the mean is 28.5 against 14.8 TPS, 1.14x to 3.7x per prompt.

#### Low-memory package with DFlash 2 (`qwen4-lowmem-dflash2:35b-a3b`, v1.0.18)

`qwen4-lowmem-dflash2:35b-a3b` pairs [`qwen4-lowmem:35b-a3b`](https://fastflowlm.com/docs/models/qwen/#-model-card-qwen4-35b-a3b-low-memory-package-with-a-dflash-2-draft) with the same 405 MiB DFlash 2 draft package (`Qwen4-35B-A3B-DFlash2-NPU2`), keeping NPU pinned memory at 4.0 GB while adding ~0.6 GiB of host RSS. During verification, the NPU checks all 8 positions' dense projections, shared expert and LM head in one pass while the CPU evaluates only the unique routed experts hit across the 8 tokens in parallel.

Measured on an AMD Ryzen™ AI 9 HX 370 (Strix Point, 32 GB DRAM, Linux, FLM v1.0.18, greedy, 256 new tokens, Performance power mode):

| **Prompt (thinking off)** | **`qwen4-lowmem:35b-a3b`** | **`qwen4-lowmem-dflash2:35b-a3b`** | **Speedup** |
|---|--------:|--------:|--------:|
| Coding (BST) | 12.6 | 32.4 | 2.57x |
| Math word problem | 12.6 | 31.1 | 2.47x |
| Structured JSON | 12.6 | 40.1 | 3.18x |
| Technical Q&A | 12.6 | 16.2 | 1.29x |
| Creative prose | 12.6 | 12.5 | 1.00x |
| Code refactoring | 12.6 | 40.8 | 3.24x |
| **Mean** | **12.6** | **28.9** | **2.29x** |

With thinking on over the same 6 prompts, pure decode averages 25.2 vs 13.0 TPS (1.94x; 16.1 to 39.8 TPS per prompt). On `flm bench` (`-c 4096`), prefill matches `qwen4-lowmem:35b-a3b` (283–296 vs 285–302 TPS at 1k–4k) while decode rises from 12.9–13.3 to 23.1–23.9 TPS (1.74x–1.85x), with peak RSS 14.8 vs 14.2 GiB.

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **OS** | **1k** | **2k** | **4k** | **8k** | **16k** | **32k** |
|------------------|--------------------|--------|--------:|--------:|--------:|--------:|---------:|---------:|
| **Qwen4-35B-A3B (v1.0.18)**  | XDNA2    | Linux | 1075 | 1362 | 1188 | 1102 | 1039 | 974 |
| **Qwen4-35B-A3B (v1.0.17, before)**  | XDNA2    | Linux | 903 | 1180 | 1043 | 952 | 902 | 854 |
| **Qwen4-35B-A3B (v1.0.17)**  | XDNA2    | Windows | 875 | 1169 | 1042 | 975 | 914 | 837 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | Linux | 389 | 414 | 398 | 391 | 385 | 377 |
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | Windows | 287 | 293 | 284 | 278 | 274 | 267 |

> `flm bench`, mean of 2–3 runs (v1.0.18 Linux measured on the same AMD Ryzen™ AI MAX+ PRO 395 development system as v1.0.17; 2k prompt TTFT drops from 1.66 s to 1.44 s and 32k prompt TTFT from 36 s to 31.8 s).

#### Extended Long-Context Scaling up to 1M (`1024k`) Tokens (v1.0.18, Linux)

Measured with `flm bench qwen4:35b-a3b -c 1048576 --bench-iterations 1` on the same AMD Ryzen™ AI MAX+ PRO 395 (128 GB DRAM) Linux development system:

| **Metric** | **64k** | **128k** | **256k** | **512k** | **1M (1024k)** |
|---|--------:|--------:|--------:|--------:|---------:|
| **Prefill Speed (tok/s)** | 892 | 797 | 663 | 463 | 277 |
| **TTFT (s)** | 69.4 | 155.5 | 373.7 | 1070.2 | 3580.2 |
| **Decoding Speed (tok/s)** | 13.3 | 12.6 | 11.1 | 9.1 | 7.2 |

---

### 🚀 Prefill TTFT with Image Input (Seconds)

Prefill time-to-first-token (TTFT) for Qwen4-35B-A3B on NPU (FastFlowLM) with different image resolutions.

**Mid Resolution Images:**

| Model        | HW  | 720p (1280×720) | 1080p (1920×1080) | 
|--------------|-----------|----------------:|------------------:|
| **Qwen4-35B-A3B**  | XDNA2 |       1.8      |      3.8      |
| Qwen4-35B-A3B, before the Windows host fix | XDNA2 |       2.1      |      4.6      |
| Qwen4-35B-A3B, v1.0.16 vision code | XDNA2 |       3.1      |      6.4      |


**High Resolution Images:**

| Model        | HW  | 2K (2560×1440) | 4K (3840×2160) |
|--------------|-----------|---------------:|---------------:|
| **Qwen4-35B-A3B**  | XDNA2 |      7.1       |    19.2            |
| Qwen4-35B-A3B, before the Windows host fix | XDNA2 |      9.0       |    23.5            |
| Qwen4-35B-A3B, v1.0.16 vision code | XDNA2 |      13.7       |    44.4            |


> This test uses a short prompt: “Describe this image.” The image is sent at its original size (`-r 0`), with the prefix cache off; mean of 2 runs. The second and third rows ran on the same runner in one session, the third with the earlier vision path switched back on; the first row ran later, with the Windows host fix (see the test system). v1.0.17 runs the vision tower's attention as one NPU kernel over all 16 heads and keeps its matrix multiplications and attention in one NPU context: the tower takes about 0.4 s for a 720p image, against about 1 s before.

---

## 🖥️ Krackan Point / 24 GB RAM / Linux

### **Test System:**

ASUS Vivobook S 16 M5606KA — AMD Ryzen™ AI 7 350 (Krackan Point, 8 cores / 16 threads, Radeon 860M, XDNA2 `aie2p` 8-column NPU) with 24 GB LPDDR5X (~22.6 GiB usable after the iGPU carveout) and an NVMe SSD, running CachyOS Linux (kernel 7.3.8, `amdxdna` 0.10, NPU firmware 1.1.2.64, XRT 2.21.75) and FastFlowLM `main` (v1.0.16, XRT backend), on AC power with the Performance platform profile.

> **Note:**
> - `qwen4:35b-a3b` pins 22.2 GB for the NPU and does not fit in 24 GB RAM; only `qwen4-lowmem:35b-a3b` (4.0 GB pinned for the NPU, routed experts on the CPU) was measured.
> - Measured with `flm bench qwen4-lowmem:35b-a3b -c 8192 --bench-iterations 3` (mean of 3 runs, Performance power mode), loading an 8k KV cache rather than the default 32k benchmark capacity, on an otherwise idle system.
> - Decoding speed is ~8% below Strix Halo on v1.0.16 (13.47–14.23 vs 14.8–15.4 TPS), while prefill is ~2.4x slower (~148–160 vs ~352–373 TPS): during chunked prefill the CPU-routed experts saturate the dual-channel memory bandwidth of Krackan Point.

---

### 🚀 Decoding Speed (TPS, or Tokens per Second, starting @ different context lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | 14.23 | 14.20 | 13.96 | 13.47 |

> Cold page cache (model files evicted with `POSIX_FADV_DONTNEED` before launch); per-stage standard deviation ≤ 0.34 TPS. A warm-cache rerun gave the same steady-state speed (14.05 / 14.05 / 13.68 / 13.57 TPS across iterations 2–3).

---

### 🚀 Prefill Speed (TPS, or Tokens per Second, with different prompt lengths)

| **Model**        | **HW**       | **1k** | **2k** | **4k** | **8k** |
|------------------|--------------------|--------:|--------:|--------:|--------:|
| **Qwen4-35B-A3B-lowmem**  | XDNA2 + CPU experts | 154 | 160 | 154 | 148 |

> Corresponding mean TTFT: 6.44 s (1k), 12.21 s (2k), 25.30 s (4k), 52.62 s (8k).

---

### 🧠 Real Memory Usage (`-c 8192`)

On Linux kernel 7.3 (`amdxdna`), NPU-pinned GEM buffers are accounted in `RssShmem`, not `VmPin`. Most of the peak RSS is clean, memory-mapped expert and n-gram table data (`RssFile`) that the OS drops on demand.

| **Metric** | **Value** |
|---|---:|
| NPU-pinned memory (`RssShmem`) | 3.81 GiB (4.00 GB) |
| Host anonymous memory (`RssAnon`: KV cache + runtime) | 1.11 GiB |
| Non-reclaimable total (NPU + host) | ~5.0 GiB |
| Peak RSS during 8k prefill (includes 11.77 GiB `RssFile`) | 16.75 GiB |
| Steady-state RSS after prefill (4k / 2k / 1k stages) | 14.7–15.4 GiB |
| Minimum `MemAvailable` across load + all 12 bench runs | 13.36 GiB |

---

### ❄️ Cold Start vs. Warm Cache (`flm serve`)

256-token greedy responses (`reasoning_effort: "none"`, `temperature: 0`), measured over HTTP streaming on a fresh `flm serve qwen4-lowmem:35b-a3b -c 8192` instance. Cold start evicts all model files from the page cache before launch; NVMe bytes include one-time model loading (~2.8 s) plus the request.

| **Run** | **TTFT** | **Decode (TPS)** | **NVMe read during request** |
|---|---:|---:|---:|
| Cold (first response after cache eviction) | 6.64 s | 12.45 | 20.65 GB |
| Warm (repeat on the same server) | 0.56 s | 14.61 | 0.02 GB |
| Warm (new prompt on the same server) | 0.76 s | 13.50 | 1.54 GB |

> Across a full `flm bench` run, NVMe reads drop from **18.28 GB** (cold) to **7.82 GB** (warm, −57%). With 22.6 GiB of usable RAM, the 38.4 GB package never fits entirely in the page cache, so new prompts still read untouched experts from disk.

---

### 🐢 CPU-Load Sensitivity (Warm Decode)

Same 256-token decode on an already-warm server while background CPU threads (`taskset`-pinned, ALU + 32 MB buffer loop) compete with the CPU expert kernels:

| **Competing CPU load** | **Decode (TPS)** | **Change vs. idle** |
|---|---:|---:|
| Idle (baseline) | 14.61 | — |
| 4 threads on 4 physical cores (`0-3`) | 7.97 | −45% |
| 8 threads on 8 physical cores (`0-7`) | 5.94 | −59% |
| 16 threads on 8C/16T (`0-15`) | 1.59 | −89% |
| Idle again (after stopping load) | 14.25 | −2% |

> Decoding recovers as soon as competing load stops. Avoid full-core builds or heavy CPU work while generating on 8-core Krackan Point systems.
