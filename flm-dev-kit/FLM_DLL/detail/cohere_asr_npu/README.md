<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Cohere Transcribe 2 Nano engine (`cohere_asr_npu`)

[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano): 456M parameters,
Apache 2.0, 14 languages (ar de el en es fr it ja ko nl pl pt vi zh). A FastConformer encoder (24 blocks, d = 768, 8 heads
x 96, SwiGLU 2304, conv kernel 9, RoPE + QK RMSNorm), a 4-layer Transformer decoder (d = 1024, GQA 8/4 x 128,
cross-attention, vocabulary 16384, tied LM head) and two word-timestamp heads (a CTC head on block 8, a word-boundary head
on block 18). The engine reads the checkpoint as published (`model.safetensors`, bf16), so the catalog entry
(`cohere-transcribe2:nano`) downloads Cohere's own files at a pinned revision.

`flm serve -a cohere-transcribe2:nano` makes it the server's ASR model, beside a chat model
(`src/common/cohere_asr`, `RestHandler::handle_cohere_transcription`): `/v1/audio/transcriptions` with `json`, `text`,
`verbose_json` (segments and word times), `srt`, `vtt`, and `stream` (one SSE event per segment). `flm run` does not take it.

## Where it runs

By default (`COHERE_ASR_NPU=all`) a request runs in one hardware context on `cohere_enc.xclbin`, switching between the
apps of `cohere_enc.switches` (`FLM_Xclbin/cohere_asr/encoder_switches`); the host decodes the audio, cuts the chunks
(at most 35 s, at the quietest 0.1 s of the last 5 s, as the reference does) and runs the control loops. Per chunk:

* **One pass** (`npu/cohere_asr_chain.cpp`, `encode_pcm_to`): from the samples, the features (`melfe` and an STFT
  product), the subsampler (`sub` and three products), the 24 blocks (`gemm`, `rowops`, `attn`), the final norm, the
  decoder's cross keys / values written into the decoder's cache, and both timestamp heads' logits (`bnorm` for the
  boundary head's blocks). Nothing runs on the host between the calls.
* **The decoder** (`npu/cohere_asr_dec_chain.cpp`): up to `COHERE_ASR_DECODE_BATCH` (16) chunks decode together; a step is
  one runlist of the `dec` app (`FLM_Xclbin/cohere_asr/dec_one`: products on columns 0-3, row operations and attention on
  4-7). The host embeds the tokens and takes the argmax. A chunk stays on the device from its pass to its alignment, in a
  ring slot (`COHERE_ASR_ENCODE_AHEAD` = 4 chunks encoded ahead of the decoder's slots).
* **The word alignment** (`npu/cohere_asr_align_npu.cpp`, the `align` app): CTC Viterbi and the boundary placement, the
  same words as the host aligner (`align/`) bit for bit. Chunks past its limits align on the host.

The log says where each part runs, e.g. `Cohere Transcribe features: npu, encoder: pass, decoder: npu (cohere_enc, one
context, dec_one), aligner: npu (cohere_enc)`, and why a part asked for on the NPU is not.

Fallbacks: without the package, or with preemption on (a chain is a runlist), the encoder's products run on
`audio_gemm.xclbin` (`FLM_Xclbin/bfp16_gemm`) and everything else on the host (AVX-512). The HRX build has no
control-packet switches (the chain, the NPU decoder and the NPU aligner are compiled out), so it runs that way too.

| variable | values | |
|---|---|---|
| `COHERE_ASR_NPU` | `all` (default), `off` | `off`: the encoder blocks as a chain on the NPU, the rest on the host |
| `COHERE_ASR_ENCODER` | `pass`, `chain`, `gemm` | a part's own switch wins over `COHERE_ASR_NPU` |
| `COHERE_ASR_DECODER` | `npu`, `host` | |
| `COHERE_ASR_ALIGN` | `npu`, `host` | |
| `COHERE_ASR_MEL_NPU` | `0` | the host's features in front of the pass |
| `COHERE_ASR_BOUNDARY_NPU` | `0` | the boundary head's blocks on the host |
| `COHERE_ASR_DECODE_BATCH` | 1-64 (16) | chunks decoded together |
| `COHERE_ASR_ONE_CONTEXT` | `0` | the NPU decoder in a context of its own (`cohere_dec.xclbin`, from `dec_one/build.sh`; not shipped) |

The package's RTP addresses are built in (`package_rtp()` in `npu/cohere_asr_chain.cpp`; a `cohere_enc.rtp` beside the
switches overrides them). `FLM_Xclbin/rtp_addresses.lock.txt` locks the build's addresses: a kernel change that moves
them fails CI until the table and the lock are updated together.

## Layout

| | |
|---|---|
| `cohere_asr_npu.cpp`, `../../include/models/cohere_asr/cohere_asr_npu.hpp` | the library's class: samples -> chunks of text and word times |
| `audio/` | features and chunking (`cohere_asr_mel`), the host encoder, bf16 helpers and the safetensors reader |
| `decoder/` | the host decoder (greedy, batched) and the prompt / detokenizer from `tokenizer.json` |
| `align/` | the timestamp heads on the host and the aligner (torchaudio's `forced_align` / `merge_tokens`, the boundary placement) |
| `npu/` | the NPU paths: the products on `audio_gemm.xclbin` or `gemm_bf16`, the chain and the pass, the decoder, the aligner, the run-time sequences (`*_seq.hpp`, copies of the kernels' `host/seq_gen.hpp`) |
| `test/` | standalone tests against goldens (own Makefile) |
| `tools/` | goldens from transformers, the reference decoder on our encoder output, word-time comparison |

## Numerics

The reference is transformers' `cohere_asr_v2` in bf16 on the CPU. Every op output is rounded to bf16, products accumulate
in fp32, norms, softmax, SiLU, GLU and BatchNorm compute in fp32. The features follow the reference to ~1e-6 relative L2,
its dither included (`torch.randn` seeded with the sample count, rebuilt on `std::mt19937`). The NPU's features compute
the log of mel 2^24 + 1 (the log-mel plus 24 ln 2), so that one-pass statistics stay exact in digital silence. The
library is built without `-ffast-math`: the host aligner sums the boundary placement in fixed point (2^-32), the NPU
aligner too, and the two agree bit for bit.

bf16 is chaotic on the few tokens that carry the encoder's massive activations (channels 170, 371, 602, 636); there the
bf16 reference itself is far from the fp32 one, and any change of rounding moves them. They do not change the
transcripts. So the tests compare stages from golden inputs, and the transcripts end to end.

## Tests

```bash
cd test
# goldens: transformers on the CPU, the model repository's tests/audio clips and FLEURS fr (needs transformers with
# cohere_asr_v2 and torch; the goldens go to ../goldens, git-ignored)
python -I ../tools/dump_goldens.py <model dir> ../goldens fl6=<fleurs fr wav>@10.02:16.02 \
    t10=<model dir>/tests/audio/fr_fr-1765__row_000184.wav t24=<model dir>/tests/audio/fr_fr-1735__row_000425.wav \
    fl35=<fleurs fr wav>@0:35
make run                     # host encoder vs the goldens, stage by stage
make check                   # end to end: features, decoder, transcripts
make check_chain             # the same with the package (ENC_DIR=<folder with cohere_enc.xclbin and .switches>)
make align align_chain       # word times vs transformers'
```

`MODEL` defaults to where flm keeps the model (`$FLM_MODEL_PATH/models/Cohere-Transcribe-2.0-Nano-NPU2`), `GOLDENS` to
`$FLM_REFERENCE_DIR/cohere_asr`, else `../goldens`. One golden differs by a word: in t24 the bf16 reference reads "à bec"
and ours "avec", with any encoder of ours, as the reference's decoder does on its fp32 encoder's output.

Through `flm serve qwen3-it:4b -a cohere-transcribe2:nano` (Ryzen AI 7 PRO 350, the default, everything on the NPU):

* The model repository's 28 test clips (`tests/samples.json`, 2 per language): 27 transcripts the same as transformers'
  verbatim ones; the other is t24 above.
* FLEURS fr, 50 test sentences (528 s): WER 5.65 % on 1275 reference words (punctuation and case removed), 1264 timed
  words, 4.7 s for the request, 1.4 s of server CPU.
* Digital silence (1 s, 5 s): no text, 0.2 s.
* Chat requests before, between and after the transcriptions answer as usual.
