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
| talker decode (28 layers + codec head) | NPU, `layer.xclbin` (`generic_decoding_layer` `QWEN3_TTS_TALKER`, the mixed Q4_1 / Q8_0 layer of Qwen3-ASR with a 3072-row Q8_0 head); the final norm of the hidden row on the host | `npu/` |
| talker prompt prefill | products on the NPU (`prefill.xclbin`, `dequant_mm_mix_bfp16`, reading the decode weights in place: `qwen3_asr_npu`'s `prefill/` code); attention on the NPU from ~384 rows (`r2t2.switches`, in that context); norms, RoPE, shorter attention on the host; its K/V rows then go into the decode cache | `npu/`, `../qwen3_asr_npu/prefill/` |
| talker on the host, code predictor (5 layers, 15 heads) | host, fp32 math on the package weights (Q4_1 / Q8_0 dequantized to bf16 once at load) | `qwen3_tts_parts.hpp` (interfaces), `cpu/` |
| frame loop (`synthesize`), teacher-forced run (`teacher_forced`) | host | `qwen3_tts_npu.cpp` |
| codec decoder (`speech_tokenizer/model.safetensors`, fp32) | host, AVX-512 + OpenMP | `codec/` |

The caller tokenizes `assistant_text(text)`, `instruct_text(instruct)` and `ref_text(transcript)` with the package's
`tokenizer.json` and passes the ids; the engine checks the template ids and builds the prompt rows from the folded
tables (`model.text_embedding.weight` already holds `text_projection`).

## Frame loop

`synthesize()`: talker prefill over the prompt rows, then per frame: code 0 from the talker sampler, codes 1..15 from
the code predictor (position 0 = `small_to_mtp_projection` of the talker's hidden row, positions 1..15 = rows of the
folded `code_predictor.input_embedding.<g>` tables, head g-1 gives code g), then `frame_input()` (+ the next trailing
text row or the pad row) is the next talker step. The end code stops the loop (that frame is dropped); frames go to a
codec stream in `chunk_frames` pieces. The code predictor's sampler has its own random stream (seed xor a constant).
`teacher_forced()` makes the same calls with every code forced and returns the raw logits (the accuracy dumps).

Host parts: `q/k/o/gate/up` come from `npu_q41.q4nx` when it holds them, everything else from `model.q4nx`. Weights are
dequantized once (fp32, rounded to bf16, ~3 GB for the talker) and every product runs in fp32 with a fixed summation
order per output, so a row gives the same values alone or inside a batch, with any thread count.

## Talker on the NPU

- Weights: `npu_q41.q4nx` (q/k/o/gate/up, Q4_1) and `model.q4nx` (v/down/head, Q8_0) packed once into the decode layer's
  10240-byte units, per layer K|V|Q, o, up|gate (512 rows of each in turn), down; the head padded to 4096 rows.
- Decode: one runlist per row (an RTP run + 28 layer runs), then the head run. Two sets of apps, rope rows and runlists
  are used in turn: the next row's runlist is built while the NPU runs this one.
- Prefill: the prompt's rows through `qwen3_asr_prefill_npu` (four product calls per layer), K/V rows copied into the
  striped decode cache (K heads 0-3, K 4-7, V 0-3, V 4-7 planes). A prompt shorter than its minimum runs as decode steps.
- After `reset()`, the cache rows the last request left past the new length are zeroed before the next NPU run: the
  decode attention reads whole 16-row chunks, so stale rows would change the next request's bits.
- RTP addresses (`npu/qwen3_tts_npu_talker.cpp`, `sequences`): attention L 9216 (qk tiles) and 33792 (kv tiles), proj
  IS_ATTN 49664, rms IS_ATTN 53248: the `QWEN3_TTS_TALKER` build's `rtp_addresses.txt` (the same as `QWEN3_ASR_1_7B_MIX`).
- Context: `QWEN3_TTS_CONTEXT` rows (default 4096, rounded up to a power of two), prompt + frames.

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

`QWEN3_TTS_THREADS=n` sets the host threads (codec decoder, host talker and code predictor; default: half of the
logical CPUs). `QWEN3_TTS_TALKER=npu|cpu` picks where the talker runs (default: the NPU when the engine got an NPU and
`layer.xclbin`, else the host); `QWEN3_TTS_CP=cpu` (the only choice for now). `QWEN3_TTS_CPU_PREFILL=1` runs the talker
prompt as decode steps; `QWEN3_TTS_CPU_ATTENTION=1` keeps its attention on the host. `QWEN3_TTS_PROF=1` prints the
milliseconds of each codec stage per step and the split of the talker prefill.

## Build

```shell
cd FLM_DLL/detail/qwen3_tts_npu
make -j4    # -> FLM_DLL/build/lib/libqwen3_tts_npu.so
```
