<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# qwen3_6_moe_npu for aie4 (Qwen3.6-35B-A3B, text + vision)

FastFlowLM's `qwen3_6_moe_npu` class (family `qwen3.6-moe`) on the aie4 NPU:
`libqwen3_6_moe_npu_aie4.so` / `qwen3_6_moe_npu_aie4.dll`. flm loads it on
npu3 silicon and calls `flm_engine_create`. The model is the Hugging Face
`qwen3_5_moe` architecture: a mixture-of-experts (MoE) model with 35B weights,
of which about 3B run for each token.

## The model (`qwen3_5_spec.hpp` holds every number)

| | |
|---|---|
| layers | 40: 30 linear attention (Gated DeltaNet), 10 full attention (layer i with i % 4 == 3) |
| D | 2048 |
| full attention | 16 q heads, 2 kv heads, head 256, output gate, rope on 64 of 256 dims (theta 1e7) |
| linear attention | 16 qk heads, 32 v heads, head 128, conv1d 4 taps |
| MoE (every layer) | 256 experts, top 8, expert width 512, plus one shared expert with a sigmoid gate |
| vocab | 248320 |
| vision | 27 ViT blocks (1152, 16 heads of 72, MLP 4304), 2 x 2 patch merger to D |
| FLM model folder | Qwen3.6-35B-A3B-NPU3 |
| images name | Qwen3.6-35B-A3B-dev04 |

The weights are one file, `model.q4nx`, in the model folder. The engine reads it
itself (FastFlowLM's `Q4NX` object is not used).

## Files

| file | what |
|---|---|
| `qwen3_5_spec.hpp` | every model number, `is_full_attention(layer)` |
| `qwen_model.hpp` | the engine's short names for the numbers, and the weight layouts |
| `engine_ops.hpp` | which op package each engine role calls; the images folder name |
| `qwen3_6_moe_npu.cpp` | FLM's class, the saved-state and soft-register tables, `flm_engine_create` |
| `engine/qwen3_6_moe_model.hpp` | weights, caches, tables, the npu manager |
| `engine/qwen3_6_moe_decode.hpp` | the decode runlist (161 calls a token) |
| `engine/qwen3_6_moe_prefill.hpp` | prefill: one set of runlists a chunk size |
| `engine/qwen3_6_moe_vision.hpp` | the vision tower |
| `engine/qwen3_6_moe_context.hpp` | the context length, checkpoints and saved states |
| `exports.map` | what leaves the .so (Linux) |
| `config/<op>.toml` | each op's numbers; `make ops` builds `../build/qwen3_6_moe_npu/ops/<op>/` |
| `docs/soft_registers.md` | the soft-register table flm reads |
| `test/test_flm.cpp`, `test/short_ids.txt`, `test/tok.py` | the NPU test below and its prompt (not shipped) |

## Ops

All ops come from `../std_ops`, the op library every engine shares. This engine
adds four of them: `moe` (decode MoE block of one row), `moe_route` (top 8 of
the router logits for a chunk), `moe_gather` (rows of a chunk grouped by expert)
and `moe_combine` (the experts' rows weighted and summed back). It builds 18
packages; two are second builds of an op with another design: `mm_dot` (`mm`,
design `dot_bf16`) and `mvm_dot` (`mvm`, design `dot_bf16`). They compute the
shared expert's gate for a chunk and for one token.

## Build

The toolchain (Linux only): `../MLIR_AIE_SETUP.md`. Nothing compiled is in git.

Linux:

```bash
cd flm-dev-kit/aie4-launchlib/qwen3_6_moe_npu
make ops                 # the 18 op packages into ../build/qwen3_6_moe_npu/ops (AIECC_J=8 at most)
make -j8 all             # ../build/lib/libqwen3_6_moe_npu_aie4.so
make copy                # images into src/xclbins/images/Qwen3.6-35B-A3B-dev04
make install             # the .so into src/lib/xrt (and the images again)
```

`make images FLM_IMAGES=<dir>` puts the images folder under `<dir>` instead.
`OPS_BUILD=<dir>` moves the op packages. A cold `make ops` with `AIECC_J=6`
took about 6 minutes here.

Windows (no AIE toolchain): run `make ops` on Linux, copy its
`build/qwen3_6_moe_npu/ops` folder to the same place here (the build needs only
each package's `include/` folder), then

```powershell
cmake -S . -B ..\build\qwen3_6_moe_npu\msvc -A x64 [-DQWEN3_6_MOE_OPS_DIR=<ops folder>]
cmake --build ..\build\qwen3_6_moe_npu\msvc --config Release --target flm_install
```

## Test

```bash
make flm_test MODEL_DIR=<Qwen3.6-35B-A3B model folder> FLM_TEST="gen --tokens 40"
```

`gen` runs `test/short_ids.txt` ("What is the capital of France? Answer in one
sentence.") and prints the ids; `python test/tok.py dec <ids>` turns them into
text. Other modes: `state` (save and restore), `grow` (context growth), `vlm`
(an image), `registers` (the soft registers).

Result on npu3 (2026-12-15): "The capital of France is Paris." then the end
token. Prefill of 24 tokens 182-190 ms, decode about 22 ms a token.

## Not here

- The MXINT8 and Q8 builds (quantized prefill and KV cache): their `#if` branches
  stay in the code but are compiled out (`engine_ops.hpp`).
- The CPU reference, the benchmarks and the op-level synthetic tests.
