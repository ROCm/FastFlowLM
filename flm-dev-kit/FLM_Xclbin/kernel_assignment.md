<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Kernel Assignment

Each table below maps a `model_tag` to its model folder, the kernel (slot) files in it, and the
CI build each comes from: `xclbins-<unit, / as _>[_<MODEL_TYPE>]`, a folder of the run's
`devkit-xclbins-shard-<i>` artifacts (download them all with
`gh run download <run id> -R ROCm/FastFlowLM -p 'devkit-xclbins-shard-*' -D <dir>`).

| Kernels | Artifacts | Compiler |
|---|---|---|
| slot file (`.xclbin` or `.switches`) | CI build (folder in `devkit-xclbins-shard-<i>`) | compiler |

## How to Test Your Kernel Code

Open a pull request that changes files under `flm-dev-kit/FLM_Xclbin`. Its **Build and Test**
run's `devkit-xclbins` jobs build the kernels the change touches (and those of any model whose
`kernel_assignment.json` entry it changes) with Peano in the pinned `aie-build` image, then
assemble them per model. To try them on your machine:

1. Download the `devkit-xclbins` artifact from that run (the run's page, or
   `gh run download <run id> -R ROCm/FastFlowLM -n devkit-xclbins -D <dir>`). It is laid out as
   FastFlowLM's xclbins tree: `<model folder>/<slot>` (`.xclbin`, or a `.switches` file), the folders and slots of the
   tables below. A model only some of whose kernels the change rebuilt gets only those.
2. Copy the model folders you want over the installed ones, keeping the file names:
   - **Linux:** `<install dir>/opt/fastflowlm/share/flm/xclbins/`
   - **Windows:** `<install dir>/xclbins/`

The run also compares each kernel with the one FastFlowLM ships (the job summary and the
`devkit-xclbins-compare` artifact; a report, never a failure). It fails when a kernel's RTP
addresses differ from `rtp_addresses.lock.txt`: the engines hard-code them, so in the same pull
request update the constants in `flm-dev-kit/FLM_DLL/detail/<engine>/` of every engine serving a
model that uses the kernel (and FastFlowLM's `src/detail/<engine>/`), and regenerate the lock
from the run's shards:
`gh run download <run id> -R ROCm/FastFlowLM -p 'devkit-xclbins-shard-*' -D <dir>`, then
`python3 .github/script/ci/devkit_rtp_lock.py generate <dir> -o flm-dev-kit/FLM_Xclbin/rtp_addresses.lock.txt --update`.
`devkit_check.py` fails a pull request that changes a lock stanza without touching each of
those engines.

To build a kernel yourself, run `make bitstream` (with `MODEL_TYPE=<type>` for the units that fan
out) in its directory, either inside the `ghcr.io/rocm/fastflowlm/aie-build` image, which holds
the toolchain CI uses, or after `source setup.sh` with a local toolchain. The kernels land in
`build/[<MODEL_TYPE>/]xclbins/`; copy the one a table below assigns to a slot to
`<model folder>/<slot>.xclbin` as in step 2.

## Limitations (will fix in the future)

- Qwen3.5-Omni — no FastFlowLM model tag yet, so CI doesn't bench it. FastFlowLM ships its
  `Qwen3.5-OMNI-NPU2` folder; see
  [Qwen3.5-Omni](#qwen35-omni) for what CI builds for it. `layer`, `lm_head` and `mm` have no CI
  build yet.

---

## Models

- [LLaMA](#llama)
- [DeepSeek](#deepseek)
- [Qwen](#qwen)
- [Gemma](#gemma)
- [MedGemma](#medgemma)
- [TranslateGemma](#translategemma)
- [Qwen3.6 MoE](#qwen36-moe)
- [Qwen3.8 MTP](#qwen38-mtp)
- [Hy-Memory](#hy-memory)
- [MiniCPM5](#minicpm5)
- [Flint](#flint)
- [Muse-Glimmer](#muse-glimmer)
- [Qwen4](#qwen4)
- [MiniCPM-V](#minicpm-v)
- [GPT-OSS](#gpt-oss)
- [LiquidAI/LFM](#liquidailfm)
- [Microsoft/Phi](#microsoftphi)
- [Nanbeige](#nanbeige)
- [Hunyuan](#hunyuan)
- [Parakeet-TDT](#parakeet-tdt)
- [Whisper](#whisper)
- [EmbeddingGemma](#embeddinggemma)
- [SmolVLA](#smolvla)

### LLaMA

#### `llama3.1:8b` → `Llama-3.1-8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_LLAMA_3_1_8B` | Peano |
| `llama_prefill.switches` | `xclbins-Llama_prefill_switches_LLAMA_8B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16_q41.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |

#### `llama3.2:1b` → `Llama-3.2-1B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_LLAMA_3_2_1B` | Peano |
| `llama_prefill.switches` | `xclbins-Llama_prefill_switches_LLAMA_1B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16_q41.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |

#### `llama3.2:3b` → `Llama-3.2-3B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_3` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_LLAMA_3_2_3B` | Peano |
| `llama_prefill.switches` | `xclbins-Llama_prefill_switches_LLAMA_3B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16_q41.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |

### DeepSeek

#### `deepseek-r1:8b` → `Deepseek-R1-Distill-Llama-8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_LLAMA_3_1_8B` | Peano |
| `llama_prefill.switches` | `xclbins-Llama_prefill_switches_LLAMA_8B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16_q41.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |

#### `deepseek-r1-0528:8b` → `DeepSeek-R1-0528-Qwen3-8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_8B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

### Qwen

#### `qwen2.5-it:3b` → `Qwen2.5-3B-Instruct-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen2_5_prefill_attention_3b` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-Qwen2_5_decoding_3b_QWEN2_3B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen2.5vl-it:3b` → `Qwen2.5-VL-3B-Instruct-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen2_5_prefill_attention_3b` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-Qwen2_5_decoding_3b_QWEN2VL_3B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `vision_attention.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN_2_5-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN2_5_3B-VISION-MM` | Peano |
| `vision_window_attention.xclbin` | `xclbins-VisionAttention_hostWindowAttention_while_array_QWEN2_5-VISION-WINDOW` | Peano |

#### `qwen3:0.6b` → `Qwen3-0.6B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_2` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_0_6B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen3:1.7b` → `Qwen3-1.7B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_2` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_1_7B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen3:4b` → `Qwen3-4B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q8_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen3:8b` → `Qwen3-8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_8B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen3-it:4b` → `Qwen3-4B-Instruct-2507-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q8_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen3-tk:4b` → `Qwen3-4B-Thinking-2507-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q8_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `qwen3-reranker:8b` → `Qwen3-Reranker-8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-Qwen3_Reranker_dequant_mm_bfp_QWEN3_8B` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_8B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

`dequant_mm_bfp.xclbin` runs the prefill projections (K1); `dequant.xclbin` and `mm.xclbin` serve the old prefill path
behind `FLM_RERANK_NO_K1=1`.

#### `qwen3vl-it:4b` → `Qwen3-VL-4B-Instruct-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_4B-VISION-MM` | Peano |

#### `qwen3vl-flash:4b` → `Qwen3-VL-4B-Instruct-NPU2`

Same checkpoint as `qwen3vl-it:4b`, run by the `qwen3vl_flash` engine. Prefill
runs one fused overlay instead of separate `mm.xclbin` and `attn.xclbin`, so the
array is never reconfigured mid-layer. Columns 1-6 are the dequant+matmul half
and columns 0 and 7 a single attention compute unit, which keeps three matmul
columns on each of the two DDR channels.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `fused_prefill.xclbin` | `xclbins-Qwen3VL_fused_prefill` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_4B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_4B-VISION-MM` | Peano |

#### `qwen3.5:0.8b` → `Qwen3.5-0.8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_08B` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_0_8B` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_0_8B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_0_8B-VISION-MM` | Peano |

#### `qwen3.5:2b` → `Qwen3.5-2B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_2B` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_2B` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `mm_acc16.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_TEXT` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |
| `mm_rtm2_glu.xclbin` | `xclbins-dequant_mm_bfp16_rtm2_glu_512x512x512` | Peano |
| `qwen3_5.switches` | `xclbins-Qwen3_5_prefill_switches` | Peano |
| `qwen3_5_acc16.switches` | `xclbins-Qwen3_5_prefill_switches_acc16` | Peano |
| `qwen3_5_acc16s.switches` | `xclbins-Qwen3_5_prefill_switches_acc16s_2b` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_2B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_2B-VISION-MM` | Peano |

#### `qwen3.5:4b` → `Qwen3.5-4B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_4B` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_4B` | Peano |
| `lm_head_q4k.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_4B_Q4K` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `mm_acc16.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_TEXT` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |
| `mm_rtm2_glu.xclbin` | `xclbins-dequant_mm_bfp16_rtm2_glu_512x512x512` | Peano |
| `qwen3_5.switches` | `xclbins-Qwen3_5_prefill_switches` | Peano |
| `qwen3_5_acc16.switches` | `xclbins-Qwen3_5_prefill_switches_acc16` | Peano |
| `qwen3_5_acc16s.switches` | `xclbins-Qwen3_5_prefill_switches_acc16s` | Peano |
| `qwen3_5_decode.switches` | `xclbins-Qwen3_5_decode_switches` | Peano |
| `qwen3_5_verify.switches` | `xclbins-Qwen3_5_verify_switches` | Peano |
| `qwen3_5_vision.switches` | `xclbins-Qwen3_5_vision_switches` | Peano |
| `qwen3_5_vision_acc16.switches` | `xclbins-Qwen3_5_vision_switches_acc16` | Peano |
| `verify.xclbin` | `xclbins-Qwen3_5_verify_switches` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_4B-VISION-MM` | Peano |
| `vision_mm_acc16.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_VISION` | Peano |

`mm_acc16.xclbin` and `vision_mm_acc16.xclbin` are the two builds of `dequant_mm_bfp16_acc16_512x1024` (bfp16
operands, bf16 partial sums between k slices): when they are in the folder the prompt matmuls and the vision encoder's
linears run on them instead of `mm_rtm2_glu.xclbin` and `vision_mm.xclbin`, with `qwen3_5_acc16.switches` and
`qwen3_5_vision_acc16.switches` in place of `qwen3_5.switches` and `qwen3_5_vision.switches` (same apps, the acc16
matmul). `QWEN35_NO_BF16ACC=1` (prefill) and `QWEN35_VIS_NO_BF16ACC=1` (vision) turn them off.
`mm_acc16s.xclbin` (the `SHARE` build: the 4 cores of a column split n, so each Q4_K block is dequantised once per
column) with `qwen3_5_acc16s.switches` takes the place of `mm_acc16.xclbin` and `qwen3_5_acc16.switches` in the prompt
when both are in the folder; `QWEN35_NO_MM_SHARE=1` turns it off.

`qwen3_5.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches that let the prefill's conv1d,
gated delta net and attention run in the hardware context of `mm_rtm2_glu.xclbin` (about 0.1 ms per switch instead of
about 2.6 ms for a second context); see `Qwen3_5/prefill_switches/README.md`. The engine uses it when it is in the
folder and `mm_rtm2_glu.xclbin` is the mm kernel; `QWEN35_NO_SWITCH=1` turns it off. `qwen3_5_vision.switches` does
the same for the vision encoder: its attention runs in the hardware context of `vision_mm.xclbin` (see
`Qwen3_5/vision_switches/README.md`); `QWEN35_VISION_NO_SWITCH=1` turns it off. `qwen3_5_decode.switches` lets the
decode's q4_k lm_head run in the hardware context of `layer.xclbin` (see `Qwen3_5/decode_switches/README.md`);
`QWEN35_DECODE_NO_SWITCH=1` turns it off.

Speculative decoding (`qwen3.5-dflash2:4b`, which uses this folder) adds `verify.xclbin`, the 8-row verify context,
with `qwen3_5_verify.switches`: the 8-row gated delta net and attention layers (`Qwen3_8/gate_delta_net_verify` and
`Qwen3_8/gated_attention_verify` built for the 4B), the 8-row q4_k lm_head (`Qwen3_5/lm_head8`) and the DFlash2
drafter (`Qwen3_5/dflash2_layer`) as apps of one hardware context (`Qwen3_5/verify_switches` builds both). The XRT
engine only; HRX runs `qwen3.5-dflash2:4b` as plain decode.

#### `qwen3.5:9b` → `Qwen3.5-9B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_9B` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_9B` | Peano |
| `lm_head_q4k.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_9B_Q4K` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `mm_acc16.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_TEXT` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |
| `mm_rtm2_glu.xclbin` | `xclbins-dequant_mm_bfp16_rtm2_glu_512x512x512` | Peano |
| `qwen3_5.switches` | `xclbins-Qwen3_5_prefill_switches` | Peano |
| `qwen3_5_acc16.switches` | `xclbins-Qwen3_5_prefill_switches_acc16` | Peano |
| `qwen3_5_acc16s.switches` | `xclbins-Qwen3_5_prefill_switches_acc16s` | Peano |
| `qwen3_5_verify.switches` | `xclbins-Qwen3_5_verify_switches_9b` | Peano |
| `verify.xclbin` | `xclbins-Qwen3_5_verify_switches_9b` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_9B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_9B-VISION-MM` | Peano |

The prompt runs on the 4B's prefill files, unchanged: the matmul kernels take any size, and the switch packages fix
only the gated delta net and attention shapes, which are the 4B's (16 key / 32 value linear-attention heads of dim 128,
16 query / 4 kv heads of dim 256). So `mm_acc16s.xclbin` with `qwen3_5_acc16s.switches` runs the prompt matmuls,
conv1d, chunked gated delta net and attention in one hardware context, and the same switches as for the 4B step back
(`QWEN35_NO_MM_SHARE=1` → `mm_acc16.xclbin`, `QWEN35_NO_BF16ACC=1` → `mm_rtm2_glu.xclbin`, `QWEN35_NO_SWITCH=1`). The
decode and the vision encoder keep the 9B's own kernels.

As for the 4B, decode reads the lm_head re-quantized to q4_k at load (`lm_head_q4k.xclbin`; `QWEN35_LMHEAD_Q8=1` keeps
`lm_head.xclbin`), and speculative decoding (`qwen3.5-dflash2:9b`, which uses this folder) adds `verify.xclbin` with
`qwen3_5_verify.switches`: the 4B's verify apps built for the 9B (`Qwen3_5/verify_switches_9b` builds both; the
drafter's attention head dim is 128). The XRT engine only; HRX runs `qwen3.5-dflash2:9b` as plain decode.

#### Qwen3.5-Omni

No model tag yet → `Qwen3.5-OMNI-NPU2`. CI neither assembles
nor benches it. `attn`, `conv` and `GateDeltaNet_prefill` are the same files the Qwen3.5 models
use. `—` means CI has no build target for that kernel yet; FastFlowLM ships a Chess build.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | — | — |
| `lm_head.xclbin` | — | — |
| `mm.xclbin` | — | — |
| `mm_high.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5-OMNI-VISION-MM-HIGH` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_OMNI-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5-OMNI-VISION-MM` | Peano |
| `window_attention.xclbin` | `xclbins-VisionAttention_hostWindowAttention_while_array_QWEN3_5-OMNI-VISION-WINDOW` | Peano |

### Sweep Next-Edit

#### `sweep-next-edit:0.5b` → `Sweep-Next-Edit-0.5B-NPU2`

As `sweep-next-edit:1.5b` below, from the 0.5B builds: the decode layer is `Sweep_Next_Edit/decoding` with
`SWEEP_NEXT_EDIT_0_5B`, built with its check layer by `Sweep_Next_Edit/check_switches` (the converter pads the model to hidden 1024, 16 Q / 4 KV heads, FFN 5120), and the prefill
attention is `Sweep_Next_Edit/prefill_attention_d64` (`generic_prefill_attention/attention_DH_64_GQA_1_4` with an
exact Q.K), built with the GEMM and the switches by `Sweep_Next_Edit/prefill_switches_0_5b`.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Sweep_Next_Edit_prefill_switches_0_5b` | Peano |
| `layer.xclbin` | `xclbins-Sweep_Next_Edit_check_switches_SWEEP_NEXT_EDIT_0_5B` | Peano |
| `mm_bfp16.xclbin` | `xclbins-Sweep_Next_Edit_prefill_switches_0_5b` | Peano |
| `sne_check.switches` | `xclbins-Sweep_Next_Edit_check_switches_SWEEP_NEXT_EDIT_0_5B` | Peano |
| `sne_prefill.switches` | `xclbins-Sweep_Next_Edit_prefill_switches_0_5b` | Peano |

#### `sweep-next-edit:1.5b` → `Sweep-Next-Edit-1.5B-NPU2`

Prefill runs its matmuls on `mm_bfp16.xclbin` (`MiniCPM_V_BF16/bfp16_mm`) and its attention on `attn.xclbin`
(`generic_prefill_attention/attention_DH_128_GQA_1_3`); both come from `Sweep_Next_Edit/prefill_switches`, which
also packs `sne_prefill.switches`, the control-packet switches that run the attention in the GEMM's hardware
context (see `Sweep_Next_Edit/prefill_switches/README.md`). The decode layer (`Sweep_Next_Edit/decoding`) and the
9-row check layer of speculative decoding (`Sweep_Next_Edit/check_decoding`) come from `Sweep_Next_Edit/check_switches`,
which packs `sne_check.switches`, the switches that run the check pass in the decode layer's hardware context (see
`Sweep_Next_Edit/check_switches/README.md`).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Sweep_Next_Edit_prefill_switches` | Peano |
| `layer.xclbin` | `xclbins-Sweep_Next_Edit_check_switches_SWEEP_NEXT_EDIT_1_5B` | Peano |
| `mm_bfp16.xclbin` | `xclbins-Sweep_Next_Edit_prefill_switches` | Peano |
| `sne_check.switches` | `xclbins-Sweep_Next_Edit_check_switches_SWEEP_NEXT_EDIT_1_5B` | Peano |
| `sne_prefill.switches` | `xclbins-Sweep_Next_Edit_prefill_switches` | Peano |

### Gemma

#### `gemma3:1b` → `Gemma3-1B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_256_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Gemma3_small_gemma_text_dequant_npu_bin` | Peano |
| `layer.xclbin` | `xclbins-Gemma3_small_gemma_text_npu_bin` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma3_small_gemma_text_lm_head_npu_bin` | Peano |
| `mm.xclbin` | `xclbins-Gemma3_small_gemma_text_prefill_mm_npu_bin` | Peano |

#### `gemma3:4b` → `Gemma3-4B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma3_prefill_attention_DH256_GEMMA3_4B_RNE` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B` | Peano |
| `dequant_mm_bfp_glu_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_glu_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M64` | Peano |
| `dequant_mm_bfp_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M64` | Peano |
| `layer_lm.xclbin` | `xclbins-Gemma3_gemma_npu_lm_bin` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA3_4B-VISION-MM` | Peano |

#### `gemma4-it:e2b` → `Gemma4-E2B-IT-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma4_attention_DH_512_prefill` | Peano |
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `gemma4e_prefill.switches` | `xclbins-Gemma4_prefill_switches` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E2B` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E2B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16_q41.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |
| `swa.xclbin` | `xclbins-Gemma4_attention_DH_256_prefill` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E2B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `gemma4-it:e4b` → `Gemma4-E4B-IT-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma4_attention_DH_512_prefill` | Peano |
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-dequant_mm_Q4_1_bfp16_GEMMA4_E4B` | Peano |
| `gemma4e_decode.switches` | `xclbins-Gemma4_decode_switches_e4b` | Peano |
| `gemma4e_prefill.switches` | `xclbins-Gemma4_prefill_switches_e4b` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B_KVBFP` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |
| `swa.xclbin` | `xclbins-Gemma4_attention_DH_256_prefill` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `nemotron3.5-bolt:e4b` → `Nemotron-3.5-Bolt-E4B-NPU2`

NVIDIA Nemotron-3.5-Bolt-E4B: Gemma-4-E4B-it with more post-training, same text architecture (42 layers, hidden 2560,
vision and audio towers byte-identical to Gemma-4-E4B-it's). Same engine (`gemma4e_npu`) and the same kernels as
`gemma4-it:e4b`, in a folder of its own so this model's xclbins are built and shipped separately. The weights are
Q4_1 (converted from NVIDIA's Q4_K_M GGUF), as for `gemma4-it:e4b`.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma4_attention_DH_512_prefill` | Peano |
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-dequant_mm_Q4_1_bfp16_GEMMA4_E4B` | Peano |
| `gemma4e_decode.switches` | `xclbins-Gemma4_decode_switches_e4b` | Peano |
| `gemma4e_prefill.switches` | `xclbins-Gemma4_prefill_switches_e4b` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B_KVBFP` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |
| `swa.xclbin` | `xclbins-Gemma4_attention_DH_256_prefill` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `nemotron3.5-bolt-dflash:e4b` → `Nemotron-3.5-Bolt-E4B-DFlash-NPU2`

DFlash speculative decoding for Nemotron-3.5-Bolt-E4B (engine `gemma4e_dflash`, a fork of `gemma4e_npu`). The tag needs `nemotron3.5-bolt:e4b`
installed (`base_model`): the main weights, tokenizer and chat template come from that package, this package holds only the draft weights.
Its xclbin folder has the full base kernel set plus `lm_head_8.xclbin` (`Gemma4/lm_head_8`: the final vocabulary projection for 8 token rows per
dispatch, used for the verify rows and the draft rows) and `verify.xclbin` (`Gemma4/verify_decoding`: the decoder layer on the 8 verify rows,
`DESIGN=fused8`). Both builds check their RTP addresses against `rtp_expected/` because the engine compiles them in.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma4_attention_DH_512_prefill` | Peano |
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-dequant_mm_Q4_1_bfp16_GEMMA4_E4B` | Peano |
| `gemma4e_prefill.switches` | `xclbins-Gemma4_prefill_switches_e4b` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `lm_head_8.xclbin` | `xclbins-Gemma4_lm_head_8_GEMMA4_E4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |
| `swa.xclbin` | `xclbins-Gemma4_attention_DH_256_prefill` | Peano |
| `verify.xclbin` | `xclbins-Gemma4_verify_decoding_GEMMA4_E4B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `nemotron3.5-bolt-dflash-flash:e4b` → `Nemotron-3.5-Bolt-E4B-DFlash-NPU2`

Single-turn flash serving with DFlash speculative decoding (engine `gemma4e_dflash_flash`: the `gemma4e_flash` fused prefill plus the
`gemma4e_dflash` draft/verify decode). Same package folder as `nemotron3.5-bolt-dflash:e4b` (and the same `base_model`,
`nemotron3.5-bolt:e4b`), so no new weights; the tag uses `fused_prefill.xclbin` instead of that tag's `attn`/`swa`/`mm`/`dequant`
prefill kernels, which is 9 NPU hardware contexts in total.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `fused_prefill.xclbin` | `xclbins-Gemma4_fused_prefill` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `lm_head_8.xclbin` | `xclbins-Gemma4_lm_head_8_GEMMA4_E4B` | Peano |
| `verify.xclbin` | `xclbins-Gemma4_verify_decoding_GEMMA4_E4B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `gemma4-mtp:e4b` → `Gemma4-E4B-MTP-NPU2`

Gemma4-E4B with the Gemma4 MTP NPU assistant drafter (engine `gemma4e_dflash`, `base_model: gemma4-it:e4b`). The base package supplies the main weights, tokenizer and chat template; this package holds only `config.json` and `mtp_weight.q4nx`. Its xclbin folder pairs the base kernel set and fused 8-row verifier (`verify.xclbin`, `lm_head_8.xclbin`) with the three assistant kernels (`mtp_projection.xclbin`, `mtp_attention.xclbin`, `mtp_ops.xclbin`).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma4_attention_DH_512_prefill` | Peano |
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-dequant_mm_Q4_1_bfp16_GEMMA4_E4B` | Peano |
| `gemma4e_prefill.switches` | `xclbins-Gemma4_prefill_switches_e4b` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `lm_head_8.xclbin` | `xclbins-Gemma4_lm_head_8_GEMMA4_E4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_1` | Peano |
| `mtp_attention.xclbin` | `xclbins-Gemma4_mtp_assistant_attention` | Peano |
| `mtp_ops.xclbin` | `xclbins-Gemma4_mtp_assistant_ops` | Peano |
| `mtp_projection.xclbin` | `xclbins-Gemma4_mtp_assistant` | Peano |
| `swa.xclbin` | `xclbins-Gemma4_attention_DH_256_prefill` | Peano |
| `verify.xclbin` | `xclbins-Gemma4_verify_decoding_GEMMA4_E4B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `gemma4e-mtp-flash:e4b` → `Gemma4-E4B-MTP-NPU2`

Single-turn flash serving (`gemma4e_dflash_flash`) with the Gemma4 MTP NPU assistant drafter. Shares the `Gemma4-E4B-MTP-NPU2` folder and `gemma4-it:e4b` base package with `gemma4-mtp:e4b`, replacing the standalone prefill overlays with `fused_prefill.xclbin`.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `fused_prefill.xclbin` | `xclbins-Gemma4_fused_prefill` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `lm_head_8.xclbin` | `xclbins-Gemma4_lm_head_8_GEMMA4_E4B` | Peano |
| `mtp_attention.xclbin` | `xclbins-Gemma4_mtp_assistant_attention` | Peano |
| `mtp_ops.xclbin` | `xclbins-Gemma4_mtp_assistant_ops` | Peano |
| `mtp_projection.xclbin` | `xclbins-Gemma4_mtp_assistant` | Peano |
| `verify.xclbin` | `xclbins-Gemma4_verify_decoding_GEMMA4_E4B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `gemma4e-flash:e2b` → `Gemma4-E2B-IT-NPU2`

Same checkpoint as `gemma4-it:e2b`, run by the `gemma4e_flash` engine. Gemma4
alternates four sliding-window layers to one full-attention layer and the two
use different head dims, so the standalone flow needs three prefill overlays per
layer — `mm.xclbin`, `attn.xclbin` (DH 512) and `swa.xclbin` (DH 256) — and swaps
between them constantly. `fused_prefill.xclbin` holds all three at once: columns
1-6 are the dequant+matmul array, column 0 the full-attention CU and column 7
the sliding-window CU, so the array is never reconfigured mid-layer.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `fused_prefill.xclbin` | `xclbins-Gemma4_fused_prefill` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E2B` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E2B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E2B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `gemma4e-flash:e4b` → `Gemma4-E4B-IT-NPU2`

Same checkpoint as `gemma4-it:e4b`, run by the `gemma4e_flash` engine. Gemma4
alternates four sliding-window layers to one full-attention layer and the two
use different head dims, so the standalone flow needs three prefill overlays per
layer — `mm.xclbin`, `attn.xclbin` (DH 512) and `swa.xclbin` (DH 256) — and swaps
between them constantly. `fused_prefill.xclbin` holds all three at once: columns
1-6 are the dequant+matmul array, column 0 the full-attention CU and column 7
the sliding-window CU, so the array is never reconfigured mid-layer.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `audio_conv1d.xclbin` | `xclbins-Gemma4_conv1d_prefill` | Peano |
| `fused_prefill.xclbin` | `xclbins-Gemma4_fused_prefill` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_decoding_GEMMA4_E4B_KVBFP` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_lm_head_npu_bin_GEMMA4_E4B` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA4_E4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

#### `gemma4-it:12b` → `Gemma4-12B-IT-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn_global_image.xclbin` | `xclbins-Gemma4_12B_QAT_attention_global_image` | Peano |
| `attn_global.xclbin` | `xclbins-Gemma4_12B_QAT_attention_DH_512_prefill` | Peano |
| `attn_sliding.xclbin` | `xclbins-Gemma4_12B_QAT_attention_DH_256_prefill` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_12B_QAT_decoding` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_12B_QAT_lm_head_npu_bin` | Peano |
| `dequant_mm.xclbin` | `xclbins-Gemma4_12B_QAT_dequant_mm` | Peano |
| `audio_image_mm.xclbin` | `xclbins-Gemma4_12B_QAT_audio_image_mm` | Peano |

#### `gemma4-it:26b-a4b` → `Gemma4-26B-A4B-IT-NPU2`

Gemma-4-26B-A4B-it (engine `gemma4_moe_npu`): 30 layers, 128 experts top-8 beside a dense GELU MLP, Q4_K weights.
`layer.xclbin` holds one app per layer kind (sliding / global) and the runlist that decodes all 30 layers in one call.
`gemma4_moe_decode.switches` lets lm_head run in the layer hardware context (see
`Gemma4_26B_A4B/decode_switches/README.md`); `GEMMA4_MOE_DECODE_NO_SWITCH=1` turns it off.
`prefill_overlay.xclbin` runs the whole batched prefill: dequant_mm (Q4_K -> bfp16) and both layer kinds' attention (sliding dh 256, global dh 512) as ops of one xclbin, switched in ~0.1 ms instead of a hw context switch.
The image encoder (27 layers, hidden 1152, head dim 72) reuses the Gemma4 E4B vision matmuls and the Qwen3.6-35B-A3B
vision attention (the same head dim).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `gemma4_moe_decode.switches` | `xclbins-Gemma4_26B_A4B_decode_switches` | Peano |
| `layer.xclbin` | `xclbins-Gemma4_26B_A4B_moe_decoding` | Peano |
| `lm_head.xclbin` | `xclbins-Gemma4_26B_A4B_lm_head_npu_bin` | Peano |
| `prefill_overlay.xclbin` | `xclbins-Gemma4_26B_A4B_prefill_overlay` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_6_35B-VISION-ATTENTION` | Peano |

### MedGemma

#### `medgemma:4b` → `Medgemma-4B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma3_prefill_attention_DH256_GEMMA3_4B_RNE` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B` | Peano |
| `dequant_mm_bfp_glu_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_glu_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M64` | Peano |
| `dequant_mm_bfp_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M64` | Peano |
| `layer_lm.xclbin` | `xclbins-Gemma3_gemma_npu_lm_bin` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA3_4B-VISION-MM` | Peano |

#### `medgemma1.5:4b` → `Medgemma-1.5-4B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma3_prefill_attention_DH256_GEMMA3_4B_RNE` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B` | Peano |
| `dequant_mm_bfp_glu_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_glu_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M64` | Peano |
| `dequant_mm_bfp_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M64` | Peano |
| `layer_lm.xclbin` | `xclbins-Gemma3_gemma_npu_lm_bin` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA3_4B-VISION-MM` | Peano |

### TranslateGemma

#### `translategemma:4b` → `Translategemma-4B-Instruct-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Gemma3_prefill_attention_DH256_GEMMA3_4B_RNE` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `dequant_mm_bfp.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B` | Peano |
| `dequant_mm_bfp_glu_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_glu_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_glu_GEMMA3_4B_M64` | Peano |
| `dequant_mm_bfp_m32.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M32` | Peano |
| `dequant_mm_bfp_m64.xclbin` | `xclbins-Gemma3_dequant_mm_bfp16_GEMMA3_4B_M64` | Peano |
| `layer_lm.xclbin` | `xclbins-Gemma3_gemma_npu_lm_bin` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_GEMMA3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA3_4B-VISION-MM` | Peano |

### Qwen3.6 MoE

#### `qwen3.6-moe:35b-a3b` → `Qwen3.6-35B-A3B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_6_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_6_qwen3_6_moe_decoding_QWEN3_6_35B_A3B` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_2B` | Peano |
| `dequant_mm.xclbin` | `xclbins-dequant_mm_256x512x512` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_6_35B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_6_35B-VISION-MM` | Peano |

### Qwen3.8 MTP

#### `qwen3.8-mtp:27b` → `Qwen3.8-27B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attention_layer.xclbin` | `xclbins-Qwen3_8_gated_attention_verify` | Peano |
| `attention_prefill.xclbin` | `xclbins-Qwen3_8_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_8_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_8_gate_delta_net_prefill` | Peano |
| `deltanet_layer.xclbin` | `xclbins-Qwen3_8_gate_delta_net_verify` | Peano |
| `MTP_layer.xclbin` | `xclbins-Qwen3_8_MTP_decoding` | Peano |
| `dequant_mm.xclbin` | `xclbins-Qwen3_8_dequant_mm` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_8_lm_head_npu_bin` | Peano |
| `lm_head_8.xclbin` | `xclbins-Qwen3_8_lm_head_8` | Peano |
| `vision_attn.xclbin` | `xclbins-Qwen3_8_vision_attn` | Peano |
| `vision_mm_a.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |
| `vision_mm_b.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |

### Hy-Memory

#### `hy-memory:30b-a3b` → `Hy-Memory-30B-A3B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `dense_layer.xclbin` | `xclbins-Hy_mem_30BA3B_dense_decoding` | Peano |
| `moe_layer.xclbin` | `xclbins-Hy_mem_30BA3B_moe_decoding` | Peano |
| `lm_head.xclbin` | `xclbins-Hy_mem_30BA3B_lm_head_npu_bin` | Peano |
| `prefill_overlay.xclbin` | `xclbins-Hy_mem_30BA3B_prefill_overlay` | Peano |

### MiniCPM5

#### `minicpm5:15b-a2.5b` → `MiniCPM5-15B-A2.5B-NPU2`

OpenBMB MiniCPM5-15B-A2.5B (MoE). One layer xclbin serves all 28 layers: layer 0's dense MLP
(8,192 wide) runs as 16 fixed experts of 512 on the MoE overlay. Batched prefill has its own
overlay: the Hy-Memory prefill attention (the same 32 q / 4 kv heads of 128 after the host
duplicates the 2 KV heads) beside a bfp16 dequant_mm with a run-time row count and a fused GLU,
reading the decode weight buffers.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `moe_layer.xclbin` | `xclbins-MiniCPM5_moe_decoding` | Peano |
| `lm_head.xclbin` | `xclbins-MiniCPM5_lm_head_npu_bin` | Peano |
| `prefill_overlay.xclbin` | `xclbins-MiniCPM5_prefill_overlay` | Peano |
| `minicpm5_decode.switches` | `xclbins-MiniCPM5_decode_switches` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |
| `minicpm5_prefill.switches` | `xclbins-MiniCPM5_prefill_switches` | Peano |

### Flint

#### `flint1.1:40b-a2.5b` → `Flint-v1.1-NPU2`

RecursiveSI Flint 1.1 (40B-A2.5B MoE, 49 layers). Layers 0 and 1 are dense (6,144 wide) and run on
their own xclbin; one MoE xclbin serves the other 47 (256 experts of 512, top 6, sigmoid router, a
1,024-wide shared expert). Attention has learned sinks, per-head QK norms, a 513-token sliding window
on most layers and no RoPE on the full-attention ones. Batched prefill has its own overlay: a bfp16
dequant_mm with a run-time row count and a fused GLU beside the prefill attention (sinks, sliding
window), reading the decode weight buffers.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `dense_layer.xclbin` | `xclbins-Flint_dense_decoding` | Peano |
| `moe_layer.xclbin` | `xclbins-Flint_moe_decoding` | Peano |
| `lm_head.xclbin` | `xclbins-Flint_lm_head_npu_bin` | Peano |
| `prefill_overlay.xclbin` | `xclbins-Flint_prefill_overlay` | Peano |

### Muse-Glimmer

#### `muse-glimmer1.5:30b` → `Muse-Glimmer-1.5-30B-NPU2`

Muse-Glimmer-1.5-30B (dense, 52 layers, 6,656 wide, 19,968 SwiGLU FFN). One decode xclbin serves every
layer: Q4_K projections (the two KV heads loaded twice, one per attention core), per-head QK norms, a
sigmoid output gate, sandwich norms, NEOX RoPE with a 2,048-token sliding window on three layers in
four and full attention without RoPE on the fourth; the host runs one sequence per kind. The prompt is
prefilled by the prefill overlay into the decode KV caches: one xclbin that switches between a 32-core
Q4_K dequant + bfp16 matmul (runtime row count, fused SwiGLU on the up|gate projection) and a
causal flash attention (sliding window or full, 4 query heads per round); the host runs the norms,
RoPE and the output gate in between. Without `prefill_overlay.xclbin` the prompt is prefilled on the
host. The final norm and the Q4_K lm_head (202,752 padded rows) run on `lm_head.xclbin`, 32 cores, in
their own hardware context; the embedding and the logit soft cap run on the host (without
`lm_head.xclbin`, the lm_head runs on the host too). With `mm_acc16s.xclbin` (the Qwen3.5
`dequant_mm_bfp16_acc16_512x1024` SHARE build, falling back to `mm_acc16.xclbin` with `MUSE_NO_ACC16_SHARE=1`
or if absent) the prompt's k|v|q|gate, o, up|gate + SwiGLU and down projections run on it, reading the decode
Q4_K weights in place; `MUSE_NO_ACC16=1` turns it off. `muse_prefill.switches` is not a kernel: it packs the
aie2p-launchlib control-packet switches that run the overlay's 32-core attention inside the hardware context
of `mm_acc16s.xclbin` (eliminating the two context switches per layer between matmul and attention;
`MUSE_PREFILL_NO_SWITCH=1` turns it off and falls back to `prefill_overlay.xclbin`, which also handles HRX,
preemption, and short tail chunks).

Images and video go through the engine's own vision tower (50 ViT layers, 1,536 wide, head dim 96), set up
on the first image. Its linears (patch embedding, q|k|v, o, fc1 + GELU, fc2, the 6,144 -> 4,096 -> 4,096
adapter with GELU and the 6,656-wide output) run on `vision_mm_acc16.xclbin` (the Qwen3.5
`dequant_mm_bfp16_acc16_512x1024` VISION build: bf16 weights packed into bfp16 once, its own hardware
context). The attention, 32 x 32-patch windows on most layers and the whole image on every fourth and
the last, runs on `vision_attn.xclbin` (`VisionAttention/hostAttention_whoel_array` built for head
dim 96, one batch per window). The host runs the layer norms, residuals, position embeddings and the
2D RoPE. Without the two files (or with `MUSE_VISION_NPU=0`) the tower runs on the host.
`muse_vision.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches that run the
attention inside the hardware context of `vision_mm_acc16.xclbin` (about 0.1 ms per switch instead of about
2.7 ms for a second context, two per layer; see `MuseGlimmer/vision_switches/README.md`). The engine uses it
when it is in the folder and preemption is off; `MUSE_VISION_NO_SWITCH=1` turns it off.

Speculative decoding (`muse-glimmer1.5-dflash2:30b`, which uses this folder) adds `verify.xclbin` with
`muse_verify.switches`: one hardware context whose apps are the 8-row verify layer (`MuseGlimmer/verify_layer`,
Q4_K projections and both attention kinds, appending the 8 rows' K/V to the decode caches), the 8-row Q4_K
lm_head (`MuseGlimmer/lm_head8`, reading the decode `lm_head.xclbin` weights in place) and the drafter
(`Qwen3_5/dflash2_layer`, head dim 128), switched by control packets (`MuseGlimmer/verify_switches` builds
both; see its README). The XRT engine only.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `layer.xclbin` | `xclbins-MuseGlimmer_dense_decoding` | Peano |
| `lm_head.xclbin` | `xclbins-MuseGlimmer_lm_head_npu_bin` | Peano |
| `mm_acc16.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_TEXT` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |
| `muse_prefill.switches` | `xclbins-MuseGlimmer_prefill_switches` | Peano |
| `muse_verify.switches` | `xclbins-MuseGlimmer_verify_switches` | Peano |
| `muse_vision.switches` | `xclbins-MuseGlimmer_vision_switches` | Peano |
| `prefill_overlay.xclbin` | `xclbins-MuseGlimmer_prefill_overlay` | Peano |
| `verify.xclbin` | `xclbins-MuseGlimmer_verify_switches` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_MUSE_GLIMMER-VISION-ATTENTION` | Peano |
| `vision_mm_acc16.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_VISION` | Peano |

### Qwen4

#### `qwen4:35b-a3b` → `Qwen4-35B-A3B-NPU2`

Qwen4-35B-A3B (MoE, 40 layers: 3 gated delta net to 1 gated attention, four hyper-connection streams, an
n-gram embedding table). One decode xclbin serves every layer and the Q8_0 lm_head: the Q8_0 matrices and
the 256-expert top-8 Q4_K MoE with its shared expert run as GEMV rounds beside the stream-mixing glue.
Batched prefill has its own overlay: a bfp16 dequant_mm for Q8_0 and Q4_K weights with a run-time row
count and a fused GLU, reading the decode weight buffers. The vision tower (Qwen3.6's) runs its projections
and MLP on `vision_gemm.xclbin` (`bfp16_gemm`, GLU and GELU builds) and its attention on `vision_attn2.xclbin`
(`Qwen4/vision_attention`: 16 heads of 72, bidirectional, all 32 cores on one head); both come from
`Qwen4/vision_switches`, which also packs `q4m_vis.switches`, the control-packet switches that run the attention
in the GEMM's hardware context (see `Qwen4/vision_switches/README.md`). Without them the engine falls back to
`vision_mm.xclbin` and `vision_attn.xclbin` (`Q4M_VIS_VG=0`, `Q4M_VIS_VA2=0`).
Speculative decoding (`qwen4-dflash2:35b-a3b` and `qwen4-lowmem-dflash2:35b-a3b`, which use this folder) adds `verify.xclbin`: the matmuls of
a block of 8 tokens (Q8_0 and Q4_K, the routed experts of the 8 rows at once), on the decode's buffers.
A prefill's dense attention (the tokens before the first sparse selection, 256 or more) runs on Qwen3.5's
chunked bfp16 gated-attention kernel (dh 256, 16 query heads over 2 kv heads); the gate stays on the host.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn_bfp16c.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill_chunked` | Peano |
| `decode.xclbin` | `xclbins-Qwen4_decode_layer` | Peano |
| `prefill_overlay.xclbin` | `xclbins-Qwen4_prefill_switches` | Peano |
| `q4m_prefill.switches` | `xclbins-Qwen4_prefill_switches` | Peano |
| `q4m_vis.switches` | `xclbins-Qwen4_vision_switches` | Peano |
| `verify.xclbin` | `xclbins-Qwen4_verify_layer` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_6_35B-VISION-ATTENTION` | Peano |
| `vision_attn2.xclbin` | `xclbins-Qwen4_vision_switches` | Peano |
| `vision_gemm.xclbin` | `xclbins-Qwen4_vision_switches` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_6_35B-VISION-MM` | Peano |

### MiniCPM-V

#### `minicpm-v-4.7:1b` → `MiniCPM-V-4.7-1B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `attn_bfp16c.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill_chunked` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_08B` | Peano |
| `layer_lm_sl.xclbin` | `xclbins-MiniCPM_V_decoding_QWEN3_5_08B_SL` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_0_8B` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `mm_rtm2_glu.xclbin` | `xclbins-dequant_mm_bfp16_rtm2_glu_512x512x512` | Peano |
| `vision_attn.xclbin` | `xclbins-Qwen3_8_vision_attn` | Peano |
| `vision_attn_kv.xclbin` | `xclbins-MiniCPM_V_vision_attn_kv` | Peano |
| `vision_mm_a.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |
| `vision_mm_b.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |
| `vision_mm_c.xclbin` | `xclbins-MiniCPM_V_vision_mm_c` | Peano |
| `vision_mm_p.xclbin` | `xclbins-MiniCPM_V_vision_mm_p` | Peano |

The tower uses `vision_mm_p` (design C on packed bfp16 operands) and `vision_attn_kv` when they are present.
`vision_mm_c` / `vision_mm_a` / `vision_mm_b` / `vision_attn` are the fallbacks (`FLM_MINICPM_V_VISION_MM_P=0`,
`FLM_MINICPM_V_VISION_ATTN_KV=0`). `vision_mm_a` is also the single-context home of the attention.

#### `minicpm-v-4.7-bf16:1b` → `MiniCPM-V-4.7-1B-BF16-NPU2`

The unquantized (bf16) MiniCPM-V-4.7-1B. Every kernel builds from its own folder `FLM_Xclbin/MiniCPM_V_BF16/`: copies
of the 1B model's units, plus a bf16 weight path in `decoding` (`QWEN3_5_08B_BF16_SL`, the lm_head is a run of
`layer.xclbin`) and `bfp16_mm` (a copy of `bfp16_gemm`) for the prefill projections. The conv1d and the gated delta
rule run on the host.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn_bfp16c.xclbin` | `xclbins-MiniCPM_V_BF16_gated_attention_prefill_chunked` | Peano |
| `layer.xclbin` | `xclbins-MiniCPM_V_BF16_decoding_QWEN3_5_08B_BF16_SL` | Peano |
| `mm_bfp16.xclbin` | `xclbins-MiniCPM_V_BF16_bfp16_mm` | Peano |
| `vision_attn.xclbin` | `xclbins-MiniCPM_V_BF16_vision_attn` | Peano |
| `vision_attn_kv.xclbin` | `xclbins-MiniCPM_V_BF16_vision_attn_kv` | Peano |
| `vision_mm_a.xclbin` | `xclbins-MiniCPM_V_BF16_vision_mm` | Peano |
| `vision_mm_b.xclbin` | `xclbins-MiniCPM_V_BF16_vision_mm` | Peano |
| `vision_mm_p.xclbin` | `xclbins-MiniCPM_V_BF16_vision_mm_p` | Peano |

As in `minicpm-v-4.7:1b`, the tower uses `vision_mm_p` and `vision_attn_kv`; `vision_mm_a` / `vision_mm_b` /
`vision_attn` must be present too (fallbacks; A / B also run the ops whose N is not a multiple of 384).
`MiniCPM_V_BF16/vision_mm_c` is built but not shipped: only `vision_mm_p`'s host test uses it, so
`FLM_MINICPM_V_VISION_MM_P=0` falls back to A / B.

#### `minicpm-v-4.7-q80:1b` → `MiniCPM-V-4.7-1B-Q80-NPU2`

MiniCPM-V-4.7-1B with Q8_0 language weights. Only the decode layer is its own: `FLM_Xclbin/MiniCPM_V_Q80/decoding`
(`QWEN3_5_08B_Q80_SL`, Q8_0 projections and lm_head, the lm_head is a run of `layer.xclbin`). Every other slot is the
same artifact as `minicpm-v-4.7-bf16:1b`: the engine turns the Q8_0 weights back into bf16 at load for the bfp16
prefill projections, and the vision tower is unchanged.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn_bfp16c.xclbin` | `xclbins-MiniCPM_V_BF16_gated_attention_prefill_chunked` | Peano |
| `layer.xclbin` | `xclbins-MiniCPM_V_Q80_decoding_QWEN3_5_08B_Q80_SL` | Peano |
| `layer_batch.xclbin` | `xclbins-MiniCPM_V_Q80_decoding_batch_QWEN3_5_08B_Q80_SL` | Peano |
| `layer_rows5.xclbin` | `xclbins-MiniCPM_V_Q80_decoding_batch_QWEN3_5_08B_Q80_SL_B5` | Peano |
| `layer_rows8.xclbin` | `xclbins-MiniCPM_V_Q80_decoding_batch_QWEN3_5_08B_Q80_SL_B8` | Peano |
| `mm_bfp16.xclbin` | `xclbins-MiniCPM_V_BF16_bfp16_mm` | Peano |
| `prefill_overlay.xclbin` | `xclbins-MiniCPM_V_Q80_prefill_overlay` | Peano |
| `vision_attn.xclbin` | `xclbins-MiniCPM_V_BF16_vision_attn` | Peano |
| `vision_attn_kv.xclbin` | `xclbins-MiniCPM_V_BF16_vision_attn_kv` | Peano |
| `vision_mm_a.xclbin` | `xclbins-MiniCPM_V_BF16_vision_mm` | Peano |
| `vision_mm_b.xclbin` | `xclbins-MiniCPM_V_BF16_vision_mm` | Peano |
| `vision_mm_p.xclbin` | `xclbins-MiniCPM_V_BF16_vision_mm_p` | Peano |
| `vision_overlay.xclbin` | `xclbins-MiniCPM_V_Q80_vision_overlay` | Peano |
| `vision_overlay2.xclbin` | `xclbins-MiniCPM_V_Q80_vision_overlay2` | Peano |

`layer_batch.xclbin` (`FLM_Xclbin/MiniCPM_V_Q80/decoding_batch`, same RTP addresses as `layer.xclbin`) runs the lm_head for up
to 8 sequences at once; the engine loads it instead of `layer.xclbin` only with `FLM_MINICPM_V_BATCH >= 2` (several requests
decoded per step), for every decode then. One row gives the same bits as `layer.xclbin`.

`layer_rows5.xclbin` (the same unit built with `BATCH_B=5`, same RTP addresses) runs every decoder layer for 5 sequences
at once. With `FLM_MINICPM_V_BATCH >= 2` the engine runs decode steps of two or more requests on it (idle rows run as
dummies); one request keeps `layer_batch.xclbin`. Each request gives the same bits as alone. `layer_rows8.xclbin` (`BATCH_B=8`,
same RTP addresses) does the same for 8 sequences; the engine loads the smallest of the two that holds `FLM_MINICPM_V_BATCH`
slots (5 or fewer: `layer_rows5`, 6 to 8: `layer_rows8`).

`vision_overlay.xclbin` (`FLM_Xclbin/MiniCPM_V_Q80/vision_overlay`) holds `vision_mm_p` and `vision_attn_kv` (64- and
48-row q tiles) in one xclbin, switched by register writes; used only with `FLM_MINICPM_V_VISION_V2=3|4`. Its inputs
`MiniCPM_V_Q80/vision_mm_p` and `MiniCPM_V_Q80/vision_attn_kv` are built but not shipped.

`vision_overlay2.xclbin` (`FLM_Xclbin/MiniCPM_V_Q80/vision_overlay2`) is the same overlay on `vision_mm_p2` (design P
with 128-deep k chunks and a vector bias set-up; the same bits as `vision_mm_p`); used only with
`FLM_MINICPM_V_VISION_V2=9`. Its input `MiniCPM_V_Q80/vision_mm_p2` is built but not shipped.

`prefill_overlay.xclbin` (`FLM_Xclbin/MiniCPM_V_Q80/prefill_overlay`) holds the prefill matmul (`bfp16_mm`, built with a
3 KB stack) and the prefill attention (`gated_attention_prefill_chunked`) in one xclbin, switched by register writes; used
only with `FLM_MINICPM_V_PREFILL_V2=6` (else `mm_bfp16.xclbin` + `attn_bfp16c.xclbin`). Its inputs
`MiniCPM_V_Q80/bfp16_mm` and `MiniCPM_V_Q80/gated_attention_prefill_chunked` are built but not shipped.

#### `minicpm-v-4.7-moe:35b-a3b` → `MiniCPM-V-4.7-35B-A3B-NPU2`

Text = the Qwen3.6-35B-A3B kernels, vision = the MiniCPM-V-4.7-1B / Qwen3.8 tower kernels; no kernel of its own.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_6_gated_attention_prefill` | Peano |
| `conv.xclbin` | `xclbins-Qwen3_5_conv1d_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-Qwen3_5_gate_delta_net_prefill_hostDeltaNetPrefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_6_qwen3_6_moe_decoding_QWEN3_6_35B_A3B` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_2B` | Peano |
| `dequant_mm.xclbin` | `xclbins-dequant_mm_256x512x512` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `vision_attn.xclbin` | `xclbins-Qwen3_8_vision_attn` | Peano |
| `vision_mm_a.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |
| `vision_mm_b.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |

#### `minicpm-ocr:1.0` → `MiniCPM-OCR-1.0-NPU2`

Text = the Qwen3.5-0.8B kernels, vision = the Qwen3.8 tower kernels, as `minicpm-v-4.7:1b`; GatedDeltaNet prefill is
its own rewritten kernel. The faster paths come from `FLM_Xclbin/minicpm_ocr/`: decode with the lm_head inside the
layer (`layer_with_lm_head`, and `layer_with_lm_head_kvb` reading K/V as bfp16; matrix type `QWEN3_5_08B_KVB` =
`make bitstream KV_BFP16=1`), bfp16 prefill attention (`attn_bfp16`), bfp16 prefill mm with the GLU on the array
(`mm_bfp16_glu`) and `vision_overlay` (vision mm + vision attention in one xclbin). The engine opens each of these when
present and falls back to `attn` / `layer` + `lm_head` / `mm` / `vision_attn` + `vision_mm_a` (env switches turn them
off); `vision_mm_b` is always needed. The overlay's switch table and layout are compiled into the engine
(`FLM_DLL/detail/minicpm_ocr_npu/image/npu/`); after any change to the overlay or the two vision folders run
`make engine` there and commit the copies. `make bitstream` fails if they differ (`check_engine`). No conv kernel:
conv1d runs on the host.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-Qwen3_5_gated_attention_prefill` | Peano |
| `attn_bfp16.xclbin` | `xclbins-minicpm_ocr_gated_attention_prefill` | Peano |
| `GateDeltaNet_prefill.xclbin` | `xclbins-minicpm_ocr_gate_delta_net_prefill` | Peano |
| `layer.xclbin` | `xclbins-Qwen3_5_qwen3_5_decoding_QWEN3_5_08B` | Peano |
| `layer_with_lm_head.xclbin` | `xclbins-minicpm_ocr_decoding_QWEN3_5_08B` | Peano |
| `layer_with_lm_head_kvb.xclbin` | `xclbins-minicpm_ocr_decoding_QWEN3_5_08B_KVB` | Peano |
| `lm_head.xclbin` | `xclbins-Qwen3_5_lm_head_npu_bin_QWEN3_5_0_8B` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `mm_bfp16_glu.xclbin` | `xclbins-minicpm_ocr_dequant_mm_prefill` | Peano |
| `vision_attn.xclbin` | `xclbins-Qwen3_8_vision_attn` | Peano |
| `vision_mm_a.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |
| `vision_mm_b.xclbin` | `xclbins-Qwen3_8_vision_mm` | Peano |
| `vision_overlay.xclbin` | `xclbins-minicpm_ocr_vision_overlay` | Peano |

### GPT-OSS

#### `gpt-oss:20b` → `GPT-OSS-20B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-GPTOSS_gpt_prefill_attn_v1_npu_bin` | Peano |
| `dequant.xclbin` | `xclbins-GPTOSS_gpt_dequant_mxfp4_npu_bin` | Peano |
| `expert.xclbin` | `xclbins-GPTOSS_gpt_prefill_expert_mm` | Peano |
| `layer.xclbin` | `xclbins-GPTOSS_gpt_npu_bin` | Peano |
| `mm.xclbin` | `xclbins-GPTOSS_gpt_prefill_mm_GPTOSS-MAIN` | Peano |
| `short_seq_mm.xclbin` | `xclbins-GPTOSS_gpt_prefill_mm_GPTOSS-SHORT-SEQ` | Peano |

#### `gpt-oss-sg:20b` → `GPT-OSS-Safeguard-20b-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-GPTOSS_gpt_prefill_attn_v1_npu_bin` | Peano |
| `dequant.xclbin` | `xclbins-GPTOSS_gpt_dequant_mxfp4_npu_bin` | Peano |
| `expert.xclbin` | `xclbins-GPTOSS_gpt_prefill_expert_mm` | Peano |
| `layer.xclbin` | `xclbins-GPTOSS_gpt_npu_bin` | Peano |
| `mm.xclbin` | `xclbins-GPTOSS_gpt_prefill_mm_GPTOSS-MAIN` | Peano |
| `short_seq_mm.xclbin` | `xclbins-GPTOSS_gpt_prefill_mm_GPTOSS-SHORT-SEQ` | Peano |

### LiquidAI/LFM

#### `lfm2:1.2b` → `LFM2-1.2B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `conv.xclbin` | `xclbins-LiquidAI_conv1d` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm_npu_bin_LFM_1_2B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `lfm2:2.6b` → `LFM2-2.6B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `conv.xclbin` | `xclbins-LiquidAI_conv1d` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm_npu_bin_LFM_2_6B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `lfm2-trans:2.6b` → `LFM2-2.6B-Transcript-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `conv.xclbin` | `xclbins-LiquidAI_conv1d` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm_npu_bin_LFM_2_6B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `lfm2.5-it:1.2b` → `LFM2.5-1.2B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `conv.xclbin` | `xclbins-LiquidAI_conv1d` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm_npu_bin_LFM_1_2B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `lfm2.5-tk:1.2b` → `LFM2.5-1.2B-Thinking-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `conv.xclbin` | `xclbins-LiquidAI_conv1d` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm_npu_bin_mixed` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

#### `lfm2.5-tk:2.6b` → `LFM2.5-2.6B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_64_GQA_1_4` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm_npu_bin_LFM_2_5_2_6B` | Peano |
| `mm_acc16s.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |

The layer weights are held once, in Q4_K blocks: the engine converts the package's Q4_1 blocks at load, `layer.xclbin`
decodes from them and the prompt's matmuls on `mm_acc16s.xclbin` read the same buffers. Attention stays on
`attn.xclbin` and the prompt's short convolution runs on the CPU.

### Microsoft/Phi

#### `lfm3:1.7b` → `LFM3-1.7B-NPU2`

`lfm3-dspark:1.7b` uses the same folder. Its drafter runs on `dspark.xclbin`
and the target's eight-row path uses `verify.xclbin` and `lm_head_8.xclbin`.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_0_w128x512` | Peano |
| `dspark.xclbin` | `xclbins-Inkling2_dflash2_layer` | Peano |
| `layer.xclbin` | `xclbins-LiquidAI_lfm3_npu_bin_LFM3_1_7B` | Peano |
| `lfm3_prefill.switches` | `xclbins-LiquidAI_lfm3_prefill_switches` | Peano |
| `lm_head_8.xclbin` | `xclbins-LiquidAI_lfm3_lm_head_8_LFM3_1_7B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |
| `mm_acc16_q40.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_0` | Peano |
| `verify.xclbin` | `xclbins-LiquidAI_lfm3_verify_decoding_LFM3_1_7B` | Peano |

#### `d1-omni:2b` → `D1-Omni-2B-NPU2`

LiquidAI d1-Omni-2B is a one-pass decision model on the `lfm3:1.7b` backbone (13 conv, 6 full-attention and 5
sliding-window attention layers), served by the `lfm3_npu` engine. Its full-attention layers use a set mask (a state
row sees every token; a question row sees the state and its own question, not the other questions), so attention is
its own kernel, and its matmuls are the acc16 build with bfp16 weights and bfp16 activations (`TEXT_W16`).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-LiquidAI_d1_set_attention` | Peano |
| `d1.switches` | `xclbins-LiquidAI_d1_switches` | Peano |
| `mm.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE_Q4_0` | Peano |

`d1.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches that let attention run in the
hardware context of `mm.xclbin` (about 0.1 ms per switch instead of ~2.7 ms for a second context); see
`LiquidAI/d1_switches/README.md`. The engine uses it when it is in the folder and preemption is off; `D1_NO_SWITCH=1`
turns it off.

`d1:2b` (LiquidAI d1-2B: the same backbone and vision tower, no audio) runs these kernels from this folder
(`"xclbin_folder": "D1-Omni-2B-NPU2"` in its catalog entry); its package ships the linears pre-packed in the bfp16
tiles of `mm.xclbin` (`convert_d1_omni.py --weights bfp16`).

#### `d1-omni:600m` → `D1-Omni-600M-NPU2`

LiquidAI d1-Omni-600M is a one-pass decision model on a bidirectional 16-layer LFM2 encoder (10 conv and 6 attention
layers, 1024 wide), served by the `d1o_npu` engine. Its products run on the bfp16 GEMM (`bfp16_gemm`) with
host-generated sequences, and its attention on the whole-array attention (`VisionAttention/hostAttention_whoel_array`,
head dim 64) built with `ATTN_EXP2_MCORR` and `ATTN_ROUND_EVEN`. All three files come from one build, so the switches
always match the two kernels they switch between.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-LiquidAI_d1o_switches` | Peano |
| `d1o.switches` | `xclbins-LiquidAI_d1o_switches` | Peano |
| `gemm.xclbin` | `xclbins-LiquidAI_d1o_switches` | Peano |

`d1o.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches that let the attention run in the
hardware context of `gemm.xclbin` (each attention layer then costs about 0.1 ms of switching instead of ~2.3 ms); see
`LiquidAI/d1o_switches/README.md`. The engine uses it when it is in the folder and preemption is off; `D1O_NO_SWITCH=1`
turns it off.

#### `d1:3b` → `D1-3B-NPU2`

LiquidAI d1-3B is a one-pass decision model on the LFM2-2.6B backbone (22 conv and 8 attention layers, 2048 wide),
served by the `lfm3_npu` engine (`d1_lfm2.cpp`). Its prompt pass reads a tree: the state is a causal trunk and every
question a causal branch that sees the trunk and itself, so attention is `LiquidAI/d1_set_attention` in its tree mode.
The package keeps most linears in Q4_K (the acc16 matmul, `MODEL_TYPE=TEXT`, `mmq.xclbin`) and the rest in 8 bits as
bfp16 tiles (`MODEL_TYPE=TEXT_W16`, `mm16.xclbin`). All four files come from one build, so the switches always match
the kernels they switch between.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-LiquidAI_d1q_switches` | Peano |
| `d1q.switches` | `xclbins-LiquidAI_d1q_switches` | Peano |
| `mm16.xclbin` | `xclbins-LiquidAI_d1q_switches` | Peano |
| `mmq.xclbin` | `xclbins-LiquidAI_d1q_switches` | Peano |

`d1q.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches that let the bfp16-tile matmul
and the attention run in the hardware context of `mmq.xclbin`; see `LiquidAI/d1q_switches/README.md`. The engine uses
it when it is in the folder and preemption is off; `D1_NO_SWITCH=1` turns it off.

#### `phi4-mini-it:4b` → `Phi4-mini-Instruct-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_3` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_PHI4_4B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

### EXAONE

#### `exaone3.5:2.4b` → `EXAONE-3.5-2.4B-Instruct-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-EXAONE3_5_attention_prefill` | Peano |
| `dequant_mm.xclbin` | `xclbins-dequant_mm_bfp16_acc16_512x1024_SHARE` | Peano |
| `exaone.switches` | `xclbins-EXAONE3_5_prefill_switches_q4k` | Peano |
| `layer.xclbin` | `xclbins-EXAONE3_5_decoding_EXAONE_2_4B_Q4K` | Peano |

#### `exaone3.5-q80:2.4b` → `EXAONE-3.5-2.4B-Instruct-Q80-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-EXAONE3_5_attention_prefill` | Peano |
| `dequant_mm.xclbin` | `xclbins-EXAONE3_5_prefill_mm` | Peano |
| `exaone.switches` | `xclbins-EXAONE3_5_prefill_switches` | Peano |
| `layer.xclbin` | `xclbins-EXAONE3_5_decoding_EXAONE_2_4B` | Peano |

### Nanbeige

#### `nanbeige4.1:3b` → `Nanbeige4.1-3B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_4` | Peano |
| `dequant.xclbin` | `xclbins-Dequant_Q4_1_w128x512` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_NANBEIGE_3B` | Peano |
| `mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GENERIC` | Peano |

### Hunyuan

#### `hy-mt2-flash:1.8b` → `Hy-MT2-1.8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `layer.xclbin` | `xclbins-Hy_MT2_1.8B_decoding` | Peano |
| `prefill_overlay.xclbin` | `xclbins-Hy_MT2_1.8B_prefill_overlay` | Peano |

### Bonsai

#### `bonsai:8b` → `Bonsai-8B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `layer.xclbin` | `xclbins-Bonsai_decoding` | Peano |
| `prefill_attn.xclbin` | `xclbins-Bonsai_prefill_attn` | Peano |
| `prefill_mm.xclbin` | `xclbins-Bonsai_prefill_mm` | Peano |
| `prefill_overlay.xclbin` | `xclbins-Bonsai_prefill_overlay` | Peano |

#### `bonsai2.5:27b` → `Bonsai-2.5-27B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `layer.xclbin` | `xclbins-Bonsai27B_decoding` | Peano |
| `prefill_attn.xclbin` | `xclbins-Bonsai27B_prefill_attn` | Peano |
| `prefill_mm.xclbin` | `xclbins-Bonsai27B_prefill_mm` | Peano |

`prefill_overlay.xclbin` runs the prefill matmuls and attention in one hardware context; `prefill_mm.xclbin` and `prefill_attn.xclbin`
are the fallback when the overlay cannot load (or with `BONSAI_PREFILL_OVERLAY=0`).

### Confucius4-R2T2 (Qwen3-ASR)

#### `r2t2:1.7b` → `Confucius4-R2T2-NPU2`

The prompt prefill's projections (q/k/v, o, up/gate, down) run on `prefill.xclbin`, a 32-core GEMM that reads the decode
weights below in place and multiplies them as block float; the host keeps the norms, RoPE and the last token's LM head.
Prompts of about 384 tokens or more also run their attention on the NPU, the shared prefill attention, inside
`prefill.xclbin`'s hardware context through `r2t2.switches` (shorter ones, or with `QWEN3_ASR_CPU_ATTENTION=1`, keep it
on the host). Without `r2t2.switches`, or with `QWEN3_ASR_NO_SWITCH=1`, `attn.xclbin` runs it in its own context from
about 1024 tokens (switching contexts twice per layer costs more below). Without
`prefill.xclbin`, or with `QWEN3_ASR_CPU_PREFILL=1`, the prompt is prefilled on the host (AVX-512). The audio
encoder's matrix products (conv2/3, conv_out, qkv, o, fc1, fc2, proj1/2) run on `audio_gemm.xclbin`, a 32-core block-float
GEMM for its bf16 weights; the host keeps conv1 (K = 9), LayerNorm and window attention. Without that file, or with
`QWEN3_ASR_CPU_ENCODER=1`, the encoder runs on the host. Mixed
decode weights (`QWEN3_ASR_1_7B_MIX`): Q4_1 for q/k/o/gate/up and the LM head, Q8_0 for v_proj and down_proj (4-bit
everywhere breaks this fine-tune); the package's `npu_q41.q4nx` holds the Q4_1 copies. `QWEN3_ASR_1_7B` is the all-Q8_0
build (packages without that file).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-generic_prefill_attention_attention_DH_128_GQA_1_2` | Peano |
| `audio_gemm.xclbin` | `xclbins-bfp16_gemm` | Peano |
| `layer.xclbin` | `xclbins-generic_decoding_layer_QWEN3_ASR_1_7B_MIX` | Peano |
| `prefill.xclbin` | `xclbins-dequant_mm_mix_bfp16` | Peano |
| `r2t2.switches` | `xclbins-r2t2_switches` | Peano |

`r2t2.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches between `prefill.xclbin`'s GEMM and
the attention; see `r2t2_switches/README.md`.

#### `qwen3-asr:1.7b` → `Qwen3-ASR-1.7B-NPU2`

The same engine and slots as `r2t2:1.7b` (a different fine-tune of the same base model). The decode layer, the prompt
prefill GEMM, the prompt attention and their switches come from `qwen3_speech_*` copies of the shared units
(`generic_decoding_layer`, `dequant_mm_mix_bfp16`, `generic_prefill_attention/attention_DH_128_GQA_1_2`,
`r2t2_switches`) whose kernels round fp32 → bf16 results to nearest even (the shared units round down); see each copy's
README. `audio_gemm.xclbin` already rounds to nearest and is shared.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-qwen3_speech_prefill_attention` | Peano |
| `audio_gemm.xclbin` | `xclbins-bfp16_gemm` | Peano |
| `layer.xclbin` | `xclbins-qwen3_speech_decoding_QWEN3_ASR_1_7B_MIX` | Peano |
| `prefill.xclbin` | `xclbins-qwen3_speech_prefill_mm` | Peano |
| `r2t2.switches` | `xclbins-qwen3_speech_switches` | Peano |

### Qwen3-TTS

Both packages (CustomVoice and Base) run on the same kernels, all from the round-to-nearest copies (`qwen3_speech_*`,
as `qwen3-asr:1.7b`). Talker decode: `layer.xclbin` (`QWEN3_TTS_TALKER`, the `QWEN3_ASR_1_7B_MIX` layer with a
3072-row Q8_0 codec head). Code predictor: `cp.xclbin` (`QWEN3_TTS_CP`, the Qwen3-0.6B layer in Q8_0 with a 2048-row
head, 15 heads), in its own hardware context. The prompt prefill's projections run on `prefill.xclbin`, and prompts of
about 384 rows or more run their attention inside its hardware context through `r2t2.switches`, with the host code of
`qwen3-asr:1.7b`; where the switches do not load (HRX), the same rows run their attention on `attn.xclbin` in its own
hardware context (same samples); if `attn.xclbin` is missing or does not register, the host runs that attention. The
host keeps the norms, RoPE and shorter attention. Without `prefill.xclbin`, or with `QWEN3_TTS_CPU_PREFILL=1`, the
prompt runs as decode steps. The codec decoder runs on the host. `QWEN3_TTS_TALKER=cpu` and `QWEN3_TTS_CP=cpu` run
those parts on the host.

#### `qwen3-tts:1.7b-base` → `Qwen3-TTS-12Hz-1.7B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-qwen3_speech_prefill_attention` | Peano |
| `cp.xclbin` | `xclbins-qwen3_speech_decoding_QWEN3_TTS_CP` | Peano |
| `layer.xclbin` | `xclbins-qwen3_speech_decoding_QWEN3_TTS_TALKER` | Peano |
| `prefill.xclbin` | `xclbins-qwen3_speech_prefill_mm` | Peano |
| `r2t2.switches` | `xclbins-qwen3_speech_switches` | Peano |

#### `qwen3-tts:1.7b-customvoice` → `Qwen3-TTS-12Hz-1.7B-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn.xclbin` | `xclbins-qwen3_speech_prefill_attention` | Peano |
| `cp.xclbin` | `xclbins-qwen3_speech_decoding_QWEN3_TTS_CP` | Peano |
| `layer.xclbin` | `xclbins-qwen3_speech_decoding_QWEN3_TTS_TALKER` | Peano |
| `prefill.xclbin` | `xclbins-qwen3_speech_prefill_mm` | Peano |
| `r2t2.switches` | `xclbins-qwen3_speech_switches` | Peano |

### Cohere Transcribe 2

#### `cohere-transcribe2:nano` → `Cohere-Transcribe-2.0-Nano-NPU2`

The whole request runs in one hardware context on `cohere_enc.xclbin`, switching between eight aie2p-launchlib apps
through `cohere_enc.switches`: the features (`melfe`, from the samples), the subsampler (`sub`), the 24 encoder blocks
(`gemm`, `rowops`, `attn`), the boundary head's norm (`bnorm`), the decoder's steps (`dec`: `gemm_bf16` and `dec_rows`
side by side) and the word alignment (`align`); the host keeps the audio decoding, the chunk cuts and the control loop.
Without the package, or with preemption on (a chain is a runlist), the encoder's products run on `audio_gemm.xclbin` and
the rest on the host. `COHERE_ASR_NPU=off` keeps the decoder and the aligner on the host; see
`FLM_DLL/detail/cohere_asr_npu/README.md`. The weights are the bf16 safetensors checkpoint as published.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `audio_gemm.xclbin` | `xclbins-bfp16_gemm` | Peano |
| `cohere_enc.switches` | `xclbins-cohere_asr_encoder_switches` | Peano |
| `cohere_enc.xclbin` | `xclbins-cohere_asr_encoder_switches` | Peano |

`cohere_enc.xclbin` is the `gemm` app's xclbin, the context the switches run in; `cohere_enc.switches` packs a cold start
of every app and a warm switch for every ordered pair (`cohere_asr/encoder_switches/README.md`). The engine has the
package's RTP addresses built in (the lock's `xclbins-cohere_asr_encoder_switches` stanza).

### Parakeet-TDT

#### `parakeet-tdt-v2:0.6b` → `Parakeet-TDT-0.6B-v2-NPU2`

On Linux with XRT the encoder's 24 Conformer blocks run on `block_fused.xclbin` (two array runs per block, the rel_pos
attention core on the host between them); the features, the subsampling and the joint projection stay on the host. The
greedy TDT loop runs on the array by default on Linux XRT, in its own hardware context, on `dec_loop_e.xclbin` (path
E', the default) or `dec_loop.xclbin` (paths (a) and (b)); `PARAKEET_DECODER=host` keeps it on the host. On HRX and Windows the encoder runs
on the host unless `PARAKEET_ENCODER=npu`, and the NPU decoder uses path (b) on HRX. See
`FLM_DLL/detail/parakeet_tdt_npu/README.md`. The weights are the bf16 safetensors checkpoint, packed to bfp16 at load.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `block_fused.xclbin` | `xclbins-parakeet_tdt_block_fused_g1` | Peano |
| `dec_loop.xclbin` | `xclbins-parakeet_tdt_dec_loop_g1` | Peano |
| `dec_loop_e.xclbin` | `xclbins-parakeet_tdt_dec_loop_g1` | Peano |

The engine has `block_fused`'s RTP address built in (every core at 64000, the lock's
`xclbins-parakeet_tdt_block_fused_g1` stanza); `dec_loop` has no RTP buffers.

#### `parakeet-tdt-v3:0.6b` → `Parakeet-TDT-0.6B-v3-NPU2`

The same engine and encoder as v2 (the encoder's shapes are v2's): `block_fused.xclbin` is the same artifact. v3's
joint head (8198 outputs, 25 European languages) does not fit v2's resident head, so on Linux XRT the greedy TDT loop
runs on `dec_loop_v3.xclbin` (path E' only): tokens 0..1023, the blank and the durations stay resident as in v2, and
the rows of tokens 1024..8191 are streamed from DDR to 15 of the cores every step. It is built by the same
`parakeet_tdt/dec_loop` unit as v2's two xclbins. `PARAKEET_DECODER=host` keeps the loop on the host; on HRX and
Windows it runs on the host.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `block_fused.xclbin` | `xclbins-parakeet_tdt_block_fused_g1` | Peano |
| `dec_loop_v3.xclbin` | `xclbins-parakeet_tdt_dec_loop_g1` | Peano |

### Whisper

#### `whisper-v3:turbo` → `Whisper-V3-Turbo-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `decoder_mv.xclbin` | `xclbins-Whisper_decoder_mv_dequant_mv` | Peano |
| `encoder_attn.xclbin` | `xclbins-Whisper_encoder_attention_888` | Peano |
| `encoder_dequant.xclbin` | `xclbins-Whisper_encoder_dequant` | Peano |
| `encoder_mm.xclbin` | `xclbins-Whisper_encoder_MM` | Peano |
| `whisper_head.xclbin` | `xclbins-Whisper_whisper_lm_head_npu_bin` | Peano |

#### `whisper:medium` → `Whisper-Medium-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `decoder_mv.xclbin` | `xclbins-Whisper_decoder_mv_dequant_mv` | Peano |
| `encoder_attn.xclbin` | `xclbins-Whisper_encoder_attention_888` | Peano |
| `encoder_dequant.xclbin` | `xclbins-Whisper_encoder_dequant` | Peano |
| `encoder_mm.xclbin` | `xclbins-Whisper_encoder_MM` | Peano |
| `whisper_head.xclbin` | `xclbins-Whisper_whisper_medium_lm_head_npu_bin` | Peano |

The four encoder/decoder kernels are turbo's, unchanged: they take every shape from the host sequences and
RTPs. Only the LM head has the hidden size built in, so medium has its own copy of that unit (K = 1024).

### EmbeddingGemma

#### `embed-gemma:300m` → `Embedding-Gemma-300M-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn_full_mask.xclbin` | `xclbins-Embedding_Gemma_gemma_embed_attention_full_mask` | Peano |
| `mm.xclbin` | `xclbins-Embedding_Gemma_MM` | Peano |
| `mv.xclbin` | `xclbins-Embedding_Gemma_mv` | Peano |
| `sliding_attn.xclbin` | `xclbins-Embedding_Gemma_gemma_embed_attention_sliding_non_causal_mask` | Peano |

### EmbeddingGemma 2

#### `embed-gemma2:740m` → `EmbeddingGemma-2-NPU2`

The text encoder (bidirectional attention, no LM head) runs every projection on `mm.xclbin`; the sliding-window layers run the fused attention of `attn_sliding.xclbin` and the global layers that of `attn_global.xclbin`, both in the same hardware context, switched by the control packets of `eg2.switches`. The vision tower's linears also run on `mm.xclbin` and its attention on `vision_attn.xclbin`, a guest of the same context; its patch embedding and output projection reuse the Gemma 4 E4B tower matmuls (`vision_mm*.xclbin`). The audio encoder runs all its linears on `mm.xclbin` and its attention and convolutions on the host.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `attn_global.xclbin` | `xclbins-Embedding_Gemma2_attention_global_mqa` | Peano |
| `attn_sliding.xclbin` | `xclbins-Embedding_Gemma2_attention_sliding_chunked` | Peano |
| `eg2.switches` | `xclbins-Embedding_Gemma2_eg2_switches` | Peano |
| `mm.xclbin` | `xclbins-Embedding_Gemma2_mm_eg2_TEXT_W16_GEGLU` | Peano |
| `vision_attn.xclbin` | `xclbins-Embedding_Gemma2_attention_vision` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM` | Peano |
| `vision_mm_high_precision.xclbin` | `xclbins-MM_host7_mt_variant_bias_GEMMA4-VISION-MM-HIGH` | Peano |

### Fused BERT Embeddings

#### `bge-small:en-v1.5` → `BGE-Small-EN-v1.5-NPU2`

Single-dispatch int8 BERT encoder (width 384, 12 layers via RTP) across 32 cores: `bert_384_256.xclbin` handles inputs and packed batches up to 256 tokens directly, and `bert_384_512.xclbin` handles up to 512 tokens in two 256-token slots.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `bert_384_256.xclbin` | `xclbins-BertFused_encoder_BERT_384_256` | Peano |
| `bert_384_512.xclbin` | `xclbins-BertFused_encoder_BERT_384_512` | Peano |

#### `all-minilm:l6-v2` → `All-MiniLM-L6-v2-NPU2`

Single-dispatch int8 BERT encoder (width 384, 6 layers via RTP) sharing the `BertFused/encoder` 384d bitstreams.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `bert_384_256.xclbin` | `xclbins-BertFused_encoder_BERT_384_256` | Peano |
| `bert_384_512.xclbin` | `xclbins-BertFused_encoder_BERT_384_512` | Peano |

#### `bge-base:en-v1.5` → `BGE-Base-EN-v1.5-NPU2`

Single-dispatch int8 BERT encoder (width 768, 12 layers via RTP) across 16 compute cores with 16 north lender tiles: `bert_768_128.xclbin` handles up to 128 tokens directly, and `bert_768_512.xclbin` handles up to 512 tokens in four 128-token slots.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `bert_768_128.xclbin` | `xclbins-BertFused_encoder_BERT_768_128` | Peano |
| `bert_768_512.xclbin` | `xclbins-BertFused_encoder_BERT_768_512` | Peano |

### Decision 3.0 (d3)

#### `d3:lite` → `D3-Lite-NPU2`

The d3 decision encoder (vllm-sr/d3-lite: the Qwen3.5-0.8B text tower, bidirectional full attention, no LM
head) runs every projection on `mm.xclbin`; conv1d and the gated delta rule run on the host, and so does
attention for short prompts. Prompts at or over the engine's cutover use `attn.xclbin`, Qwen3.5's prefill attention
made bidirectional, registered on the first such prompt (`FLM_DLL/detail/d3_npu`). Requests with images run Qwen3.5-0.8B's vision tower on
`vision_mm.xclbin` / `vision_attn.xclbin`, registered on the first image request.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_0_8B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_0_8B-VISION-ATTENTION` | Peano |

#### `d3:nano` → `D3-Nano-NPU2`

The same engine and the same text kernels as `d3:lite` (vllm-sr/d3-nano: the Qwen3.5-2B text tower, 24 layers,
hidden 2048); the engine reads its dimensions from the package. Requests with images run Qwen3.5-2B's vision tower
(24 layers, width 1024, output 2048; the blocks are stock Qwen3.5-2B's, only the merger is d3-nano's).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_2B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_2B-VISION-ATTENTION` | Peano |

#### `d3:mini` → `D3-Mini-NPU2`

The same engine and the same text kernels as `d3:lite` and `d3:nano` (vllm-sr/d3-mini: the Qwen3.5-4B text tower, 32
layers, hidden 2560, 16 heads / 4 kv heads, 16 key / 32 value linear-attention heads); the engine reads its dimensions
from the package. Requests with images run Qwen3.5-4B's vision tower (24 layers, width 1024, output 2560; every tensor,
merger included, is stock Qwen3.5-4B's).

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_4B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_4B-VISION-ATTENTION` | Peano |

#### `d3:turbo` → `D3-Turbo-NPU2`

The same engine and the same text kernels as `d3:lite`, `d3:nano` and `d3:mini` (vllm-sr/d3-turbo: the Qwen3.5-27B text
tower, 64 layers = 48 linear + 16 full attention, hidden 5120, 24 heads / 4 kv heads, 16 key / 48 value linear-attention
heads), with `prefix_bidir` attention (the state block attends within itself, the question block to everything) and the
state-once API; the engine reads its dimensions from the package. `attn.xclbin` is the same bidirectional bitstream as the
other d3 sizes (GQA 6 runs as 8 passes of 4 heads). Requests with images run Qwen3.5-27B's vision tower (27 layers, width
1152, output 5120) on the `qwen3.5:9b` vision kernels, which have the same tower shape (the merger output width is a
host-side parameter), so no new vision kernel is built.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_9B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_9B-VISION-ATTENTION` | Peano |

#### `d3:ultra` → `D3-Ultra-NPU2`

vllm-sr/d3-ultra is a new fine-tune of the d3-turbo architecture (identical config, tokenizer and engine); it uses exactly the same four kernels as `d3:turbo`.
New in the host-side format only: `prompt_layout` `header-v1` and `temperature_by_questions`.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_9B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_9B-VISION-ATTENTION` | Peano |

#### `d3:flash` → `D3-Flash-NPU2`

vllm-sr/d3-flash is the Qwen3.5-9B size of the d3 family (32 layers, hidden 4,096, FFN 12,288, 16 query / 4 kv heads = GQA 4, 16 key / 32 value linear-attention
heads; `noncausal_full_attention`, no new host-side format). Its vision tower is `qwen3.5:9b`'s (merger out 4,096), so it uses the same four kernels as `d3:turbo`
and `d3:ultra`; no kernel is built for it.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_9B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_9B-VISION-ATTENTION` | Peano |

#### `d3:edge` → `D3-Edge-NPU2`

vllm-sr/d3-edge is the Qwen3.5-0.8B size of the d3 family, pruned to 12 layers (hidden 1,024, FFN 3,584, 8 query / 2 kv heads = GQA 4, 16 key / 16 value
linear-attention heads, tied embedding; `noncausal_full_attention`, no new host-side format). Its layer pattern is not every 4th layer: full attention sits at
layers 2, 5, 8, 9, 10 and 11, and the engine reads it from `layer_types`. Its vision tower is `qwen3.5:0.8b`'s (12 layers, width 768, merger out 1,024), so it uses
that model's two vision kernels; no kernel is built for it.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `mm.xclbin` | `xclbins-dequant_mm_512x512x512` | Peano |
| `mm_rtm2_glu.xclbin` | `xclbins-dequant_mm_bfp16_rtm2_glu_512x512x512` | Peano |
| `attn.xclbin` | `xclbins-Qwen3_5_bidirectional_attention_prefill` | Peano |
| `d3.switches` | `xclbins-d3_switches` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_5_0_8B-VISION-MM` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_5_0_8B-VISION-ATTENTION` | Peano |

`d3.switches` is not a kernel: it packs the aie2p-launchlib control-packet switches that let attention (from 512 tokens) and conv1d (from 1,536 rows)
run in the hardware context of `mm_rtm2_glu.xclbin` (about 0.12 ms per switch instead of 2.2-2.8 ms for a second context); see `d3_switches/README.md`.
The engine uses it when it is in the folder and `mm_rtm2_glu.xclbin` is the mm kernel; `D3_NO_SWITCH=1` turns it off.

### Inkling

#### `inkling-2:mini` → `Inkling-2-Mini-NPU2`

Thinking Machines Inkling-2-Mini (MoE). Prefill and decode do not load one xclbin per kernel: each
phase is a set of aie2p-launchlib apps, switched between by control packets, so the slots hold
`.switches` files (`switches` and `decode_switches` build them, with the xclbin each is made for)
next to the xclbins. `mm_rtm2_glu.xclbin` and `prefill_attn.xclbin` are the base contexts of
the prefill matmul and attention apps; `decode.xclbin` the decode overlay. Speculative decoding (`inkling-2-dflash2:mini`, which uses this folder) adds
`verify.xclbin`, the 8-row verify overlay, with `inkling2_verify.switches`, its warm switches with the lm_head8 window
(`verify_switches` builds both), and `dflash2.xclbin`, the DFlash2 drafter's matrix products and context attention
(`dflash2_layer`). The vision tower
(`vision_mm.xclbin`, `vision_attn.xclbin`) is the Qwen3-VL-4B one (same 1,024 width, 16 x 64 heads):
no kernel is built for it.

| Kernels | Artifacts | Compiler |
|---|---|---|
| `decode.xclbin` | `xclbins-Inkling2_decode_switches` | Peano |
| `dflash2.xclbin` | `xclbins-Inkling2_dflash2_layer` | Peano |
| `inkling2.switches` | `xclbins-Inkling2_switches` | Peano |
| `inkling2_decode.switches` | `xclbins-Inkling2_decode_switches` | Peano |
| `inkling2_verify.switches` | `xclbins-Inkling2_verify_switches` | Peano |
| `mm_rtm2_glu.xclbin` | `xclbins-Inkling2_prefill_moe` | Peano |
| `prefill_attn.xclbin` | `xclbins-Inkling2_prefill_attention` | Peano |
| `verify.xclbin` | `xclbins-Inkling2_verify_switches` | Peano |
| `vision_attn.xclbin` | `xclbins-VisionAttention_hostAttention_whoel_array_QWEN3_4B-VISION-ATTENTION` | Peano |
| `vision_mm.xclbin` | `xclbins-MM_host7_mt_variant_bias_QWEN3_4B-VISION-MM` | Peano |

### SmolVLA

#### `smolvla:500m` → `SmolVLA-500M-NPU2`

| Kernels | Artifacts | Compiler |
|---|---|---|
| `expert.xclbin` | `xclbins-SMOLVLA_expert` | Peano |
| `expert_bf16.xclbin` | `xclbins-SMOLVLA_expert_bf16` | Peano |
| `text.xclbin` | `xclbins-SMOLVLA_text` | Peano |
| `vision.xclbin` | `xclbins-SMOLVLA_vision` | Peano |
| `vision_mm8.xclbin` | `xclbins-SMOLVLA_vision_mm8` | Peano |
| `vision.switches` | `xclbins-SMOLVLA_vision_switches` | Peano |

`vision.switches` is not a kernel: it packs the aie2p-launchlib switches that let the vision tower's attention (`vision_attn32`) run in the
hardware context of `vision_mm8.xclbin` (about 0.17 ms per switch as control packets); see `SMOLVLA/vision_switches/README.md`.
`vision.xclbin` is the `SMOLVLA_VISION_L32=0` kill switch design, `expert_bf16.xclbin` the `SMOLVLA_EXPERT_BF16=1` one.
