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
| talker decode (28 layers + codec head) | NPU, `layer.xclbin` (`qwen3_speech_decoding` `QWEN3_TTS_TALKER`, the mixed Q4_1 / Q8_0 layer of Qwen3-ASR with a 3072-row Q8_0 head); the final norm of the hidden row on the host | `npu/` |
| talker prompt prefill | products on the NPU (`prefill.xclbin`, `qwen3_speech_prefill_mm`, reading the decode weights in place: `qwen3_asr_npu`'s `prefill/` code); attention on the NPU from ~384 rows (`r2t2.switches` from `qwen3_speech_switches`, in that context; where the switches do not load, as on HRX, `attn.xclbin` from `qwen3_speech_prefill_attention` in its own context, same samples; if it does not register (XRT: an invalid or unloadable xclbin; HRX: an unreadable file or the 16-xclbin cap), the host; an HRX context failure at the first long prompt is not caught); norms, RoPE, shorter attention on the host; its K/V rows then go into the decode cache | `npu/`, `../qwen3_asr_npu/prefill/` |
| code predictor (5 layers + 15 heads), opt-in (`QWEN3_TTS_CP=npu`) | NPU, `cp.xclbin` (`qwen3_speech_decoding` `QWEN3_TTS_CP`, the Qwen3-0.6B layer in Q8_0 with a 2048-row head), its own hw_context; the input projection of the talker's hidden row and the sampling on the host | `npu/` |
| code predictor (default), talker fallback, references | host, fp32 math on the package weights (Q4_1 / Q8_0 dequantized to bf16 once at load) | `qwen3_tts_parts.hpp` (interfaces), `cpu/` |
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
- The decode layout, block packing and instruction streams are shared with the code predictor
  (`npu/qwen3_tts_npu_decode.hpp`); the talker's build uses the mixed units, the code predictor's plain Q8_0 blocks.

## Code predictor on the NPU (`QWEN3_TTS_CP=npu`)

- Weights: every projection and the 15 heads are Q8_0 as packaged (`model.q4nx`), packed into the decode layer's 8704-byte
  blocks in the same order (K|V|Q as one band, o, up|gate, down) and 2-row-block interleave as the talker.
- Positions 0..15 of a frame are fixed, so the 16 RTP / layer apps, their rope rows and the 15 runlists are built once
  at load and reused every frame (no instruction stream is made per frame). Submission 0 = position 0 (the projected
  talker row) + position 1 (code 0's input row) + head 0; submission g = position g + 1 + head g. Between submissions
  the host reads 2048 logits, draws the code and writes the next input row.
- The cache holds 16 rows and is zeroed at the start of each frame: the attention reads whole 16-row chunks, so rows
  not written yet must not hold the last frame's values (else a frame's bits would depend on the one before).
- RTP addresses (`QWEN3_TTS_CP` build): attention L 9216 / 33792, proj IS_ATTN 49664, rms IS_ATTN 51200.
- The talker and the code predictor share one mutex (the engine's), held around each part's NPU runs.

## Voice clone (Base)

`speaker_vector()` and `reference_codes()` run on the host, once per request, loaded on first use (`clone/`).

- Speaker encoder (`speaker_encoder.*` in `model.q4nx`, BF16 widened to fp32): the reference's mel front end (reflect
  pad 384, Hann 1024, hop 256, magnitude, Slaney mel 128 x 513, log) with a radix-2 FFT in double, then ECAPA-TDNN
  (a conv with "same" reflect padding = the causal `conv_run` on a row whose borders hold the mirror image).
  Attentive pooling's first conv sees `[x; mean; std]`, but mean and std are the same in every column, so their part
  is folded into a per-row bias and only the `x` part is a conv (a third of the work).
- Codec encoder (`encoder.*` in `speech_tokenizer/model.safetensors`, fp32 as its config says; the reference wrapper
  runs it in the model's bf16, which gives other deep codes): Mimi's causal SEANet convs, 8 transformer layers with full
  causal attention (the config's sliding window 250 is not applied by the reference), the stride-2 downsample, then
  split RVQ (1 semantic + 15 acoustic codebooks, nearest entry by `|e|^2 - 2 x.e` in double).
- Strided convs (kernel 2 x stride): the input is split into `stride` phase rows per channel, so the conv becomes a
  stride-1 conv over `channels x stride` rows with two taps (t - 1, t) and reuses `conv_run`.
- ICL output = the reference's decode of ref codes + new codes with the reference part cut off. `codec_stream::prime()`
  gets the same stream state cheaper: the transformer (it needs every frame: 8 layers of window 72) runs over all
  reference frames, the conv stack after it only over the last `conv_reach_frames() + 1` (it is causal and reaches
  back only that far, so starting it from zero history there leaves the same history columns).

## Codec decoder

`synthesize()` pushes the frames to the codec stream on a worker thread (`codec_worker`), so the decoder runs while the
NPU makes the next frames; the frame loop takes the samples back in order and calls `on_audio` on its own thread. The
samples are the same bits as pushing in the loop (`QWEN3_TTS_CODEC_THREAD=0`).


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

## In the app

- Wrapper `Qwen3TTS` (`src/common/qwen3_tts/`, header `src/include/qwen3_tts/`; the engine header is copied to
  `src/include/models/qwen3_tts/flm/aie2p/`, keep both copies the same). It tokenizes with the package's
  `tokenizer.json` through the app's `Tokenizer`, checks the request (voice, language, instructions, sampling) and turns
  the samples into 16-bit PCM (clamped to [-1, 1], times 32767, rounded to nearest) or a 44-byte-header WAV.
- The engine gets the app's `npu_xclbin_manager` and `<xclbins>/<xclbin_folder>`; with `--preemption` it gets none, so
  every part runs on the host (the talker's runlists need the NPU to itself).
- Frames are capped at `max_rows()` minus the prompt rows (the talker's KV cache); a larger `max_new_tokens` is cut
  to that, not refused, and the reply says so. `synthesis_options::talker` carries a request's sampling fields (the
  code predictor keeps `generation_config.json`'s `subtalker_*` values).
- `flm tts <tag> "<text>"` writes a WAV; `flm serve <tag>` serves the model alone and `--tts <tag>` next to a chat
  model; `POST /v1/audio/speech` takes OpenAI's fields plus `language`, `seed`, `do_sample`, `temperature`, `top_k`,
  `top_p`, `repetition_penalty`, `max_new_tokens`. `stream_format: sse` sends each block of samples as a
  `speech.audio.delta` event (base64 16-bit PCM, 24 kHz mono, whatever `response_format` says), then
  `speech.audio.done` with the usage (input tokens, frames) and the frame cap.
- Base (voice clone): `ref_audio` (base64 WAV / FLAC / MP3 in JSON, or a multipart file field; `flm tts --ref-audio`)
  is decoded and resampled to 24 kHz mono by the app's audio reader (0.5 to 30 s, else HTTP 400); `ref_text` (its
  transcript) makes an ICL clone, without it (or with `x_vector_only`) an x-vector clone. `voice` and `instructions`
  are refused on Base, the clone fields on CustomVoice.
- The prompt prefill shared with `qwen3_asr_npu` is compiled with `-fvisibility=hidden`. Its methods are virtual, and
  `-Bsymbolic-functions` does not bind vtables, so inside `flm` (which loads `libqwen3_asr_npu.so` first) the calls
  went to the ASR library's `-ffast-math` copy, and the audio no longer matched the engine run alone.

## Debug switches

`QWEN3_TTS_THREADS=n` sets the host threads (codec decoder, host talker and code predictor; default: half of the
logical CPUs, at most 8 (the host parts are memory-bound; more threads only slow the codec beside them), and 4 for
the codec decoder on its worker thread). `QWEN3_TTS_TALKER=npu|cpu` picks where the talker runs (default: the NPU when the engine got an NPU and
`layer.xclbin`, else the host); `QWEN3_TTS_CP=npu` runs the code predictor on the NPU (`cp.xclbin`; the host is the default
until the NPU one's teacher-forced distance to the fp32 reference matches the host's). `QWEN3_TTS_CODEC_THREAD=0` runs the codec stream inside the
frame loop. `QWEN3_TTS_CPU_PREFILL=1` runs the talker
prompt as decode steps; `QWEN3_TTS_CPU_ATTENTION=1` keeps its attention on the host. `QWEN3_TTS_PROF=1` prints the
milliseconds of each codec stage per step and the split of the talker prefill.

## Build

```shell
cd FLM_DLL/detail/qwen3_tts_npu
make -j4    # -> FLM_DLL/build/lib/libqwen3_tts_npu.so
```
