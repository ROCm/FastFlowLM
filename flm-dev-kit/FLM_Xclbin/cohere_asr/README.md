<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Cohere Transcribe 2 Nano kernels

The NPU kernels of the `cohere_asr_npu` engine (`FLM_DLL/detail/cohere_asr_npu`), for
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). The engine runs them
as the apps of one aie2p-launchlib package, `encoder_switches`: one hardware context for the whole request, the array
changing app by control-packet switches. The model's kernel folder (`kernel_assignment.json`,
`Cohere-Transcribe-2.0-Nano-NPU2`) ships that package as `cohere_enc.xclbin` + `cohere_enc.switches`, and `audio_gemm.xclbin`
(`../bfp16_gemm`) for the encoder's products when the package cannot be used.

| unit | app | what it does |
|---|---|---|
| `gemm_bf16` | `gemm` | `bfp16_gemm` reading x as bf16 rows (the block-float conversion on the cores), optional exact_a, dense y: every product of the encoder, the heads and the STFT |
| `rowops` | `rowops` | everything between two products, one operation per call: residual + RMSNorm, SwiGLU / GLU / SiLU, per-head QK RMSNorm + RoPE, the conv module core |
| `attention` | `attn` | the encoder's bidirectional attention core, 8 heads x 96 |
| `subsample` | `sub` | the subsampler's convolutions (stem 3x3 s2 + SiLU + depthwise, then SiLU + depthwise) |
| `bnorm` | `bnorm` | the word-boundary head's blocks (GroupNorm over all frames, dilated-conv im2col) |
| `melfe` | `melfe` | the feature extractor around its STFT product: dither, preemphasis, power, mel filters, log, per-bin normalisation |
| `align` | `align` | the word alignment: CTC Viterbi and the boundary placement, the host aligner's words bit for bit |
| `dec_rows` | `dec` (with `gemm_bf16`) | the decoder step's row operations and attention over the self and cross caches |
| `dec_one` | `dec` | `gemm_bf16` on columns 0-3 and `dec_rows` on columns 4-7 in one design: a decoder step with no switch |
| `encoder_switches` | | the package: builds every app above and packs the cold starts and the warm switches |

Every unit with a Makefile builds as CI's `devkit-xclbins` builds it: `make bitstream` in the unit, inside the pinned
toolchain image (`../toolchain.lock`; the tag is `.github/script/ci/aie_image_hash.py`'s hash), from the repository root:

```bash
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/flm-dev-kit:/src/flm-dev-kit" \
    -w /src/flm-dev-kit/FLM_Xclbin/cohere_asr/<unit> ghcr.io/rocm/fastflowlm/aie-build:<tag> \
    bash -c 'rm -rf build && make -j"$(nproc)" bitstream'
```

The outputs are in the unit's `build/xclbins/` with its `rtp_addresses.txt`. `encoder_switches` (about a minute) makes
`cohere_enc.xclbin`, `cohere_enc.switches`, `cohere_enc.rtp` and `rtp_addresses.txt`; its stanza in
`../rtp_addresses.lock.txt` holds the addresses the engine has built in. `dec_one` has no Makefile: `dec_one/build.sh`
builds it alone for `test/dec_chain_test`.

Test hosts build on the machine itself (`make host`; with g++ newer than 13 and XRT in `/usr`:
`make host CXX="g++ -include climits" XRT_ROOT=/usr`). Each unit's README has its interface, its test and what it
measured. `tools/dump_refs.py` writes the encoder's tensors at every kernel seam of chosen blocks into `refs/`
(git-ignored) from transformers; the hosts take them with `--refs`.

On-core math the kernels share (`rowops/kernel/rowops_kernel.h`): the native `aie::exp2` returns bf16 and is off by up to a
percent, even at integer arguments, which is fine for a softmax and costs a sigmoid 1-3 % of its value. `exp2_f32` there
(integer part from bits, a degree 5 polynomial for the fraction, fp32 products of bf16 parts) is good to 3e-5.
