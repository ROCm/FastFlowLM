<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# qwen3_tts_npu — Qwen3-TTS-12Hz-1.7B (CustomVoice, Base)

`libqwen3_tts_npu.so` turns text into 24 kHz speech. Public header: `include/models/qwen3_tts/qwen3_tts_npu.hpp`.
The model makes one frame of 16 codes per 80 ms of audio: the talker (Qwen3-1.7B shape, codec vocab 3072) gives code 0,
the code predictor (5 layers, 1024 wide) gives codes 1..15, and the codec decoder turns the codes into samples.

## Parts

| Part | Where | Code |
|---|---|---|
| package (`model.q4nx` tables, `config.json`, `generation_config.json`) | host, memory-mapped | `qwen3_tts_npu.cpp`, `mapped_safetensors.hpp` |
| talker prompt (CustomVoice voices and instructions, dialect voices, Base x-vector and ICL clones) | host | `qwen3_tts_npu.cpp` (`build_prompt`, `frame_input`) |
| samplers (repetition penalty, end-code rules, suppressed codes, temperature, top-k, top-p) | host | `qwen3_tts_sampler.cpp` |
| talker, code predictor | interfaces only (`qwen3_tts_parts.hpp`); host and NPU versions come next | |
| codec decoder (`speech_tokenizer/model.safetensors`, fp32) | host, AVX-512 + OpenMP | `codec/` |

The caller tokenizes `assistant_text(text)`, `instruct_text(instruct)` and `ref_text(transcript)` with the package's
`tokenizer.json` and passes the ids; the engine checks the template ids and builds the prompt rows from the folded
tables (`model.text_embedding.weight` already holds `text_projection`).

## Codec decoder

Activations are `[channel][time]` rows. Every conv is causal, so a conv reads the columns just before its chunk: the
stream keeps them per conv (`(k - 1) x dilation` columns, one for a transposed conv), and the transformer keeps its last
71 keys and values (sliding window 72). Keys are kept before RoPE and rotated per step from the window start, so the
angles stay small on long streams. Pushing frames in any chunk size gives the samples of one whole-clip pass;
`codec_mode::reference` cuts windows of 300 frames with 25 frames of context, as the reference's `chunked_decode`.

- A conv is a sum of shifted matrix products: `conv_run` keeps an 8 x 32 output tile (8 output channels, 32 time
  steps) in 16 registers and walks input channel x tap, one weight broadcast per row. A transposed conv of stride `s`
  is `s` phase convs with two taps (input `t - 1` and `t`), interleaved.
- SnakeBeta needs `sin(x)^2`: a range reduction by pi in four parts and an odd polynomial (the sign drops out).
- Each output element is summed in a fixed order by one thread, so the samples do not depend on the thread count.
- Internal steps are at most 16 frames, which bounds the scratch memory (~60 MB per stream).

## Debug switches

`QWEN3_TTS_THREADS=n` sets the codec decoder's threads (default: half of the logical CPUs). `QWEN3_TTS_PROF=1` prints
the milliseconds of each codec stage per step.

## Build

```shell
cd FLM_DLL/detail/qwen3_tts_npu
make -j4    # -> FLM_DLL/build/lib/libqwen3_tts_npu.so
```
