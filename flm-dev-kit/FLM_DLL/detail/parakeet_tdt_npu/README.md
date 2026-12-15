<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Parakeet-TDT engine (`parakeet_tdt_npu`)

[nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2): about 618M parameters, CC-BY-4.0,
English speech to text with punctuation, capitals and word times. A FastConformer encoder (dw_striding subsampling by 8,
24 blocks, d = 1024, 8 heads x 128, FFN 4096, conv kernel 9 with BatchNorm, relative-position attention) and a TDT decoder
(a 2-layer LSTM predictor of 640, a joint network whose head gives 1024 tokens + blank and 5 durations).

The package (catalog tag `parakeet-tdt-v2:0.6b`) holds transformers' `ParakeetForTDT` checkpoint converted from the
official `.nemo`, with every matrix in bf16 and every vector in fp32 (`tools/make_package.py`): `model.safetensors`,
`config.json`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`.

[nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) (catalog tag `parakeet-tdt-v3:0.6b`,
CC-BY-4.0) is the same network for 25 European languages, with no language input: only the decoder's sizes differ (8192
tokens + blank, so the joint head gives 8198 outputs; `config.json` gives the vocabulary and the blank). Its package is
made the same way. The encoder, the chunking and the host decoder are v2's unchanged. The NPU decoder runs v3 on path
E' only, on `dec_loop_v3.xclbin`: v2's resident head with virtual rows (tokens 0..1023, the blank, the durations; the
engine packs them at load), the head rows of tokens 1024..8191 streamed from DDR at every joint step. In forced traces
the streamed tokens other than the best one come back as -inf. Asking for path (a) or (b) with v3 falls back to the
host decoder (so does HRX).

## Where it runs

The host path (AVX-512, OpenMP) is the reference and the fallback. On Linux (XRT) the 24 Conformer blocks run on the
NPU (`npu/`, kernel `FLM_Xclbin/parakeet_tdt/block_fused`, `block_fused.xclbin` in the xclbin folder) for chunks of up
to 384 frames (30 s). Per block, two array runs (run A: ff1, LN, qkv; run B: o, conv module, ff2, the LNs and
residuals) with the rel_pos attention core between them on the host in fp32. The weights are packed to bfp16 once at
load; the block input and output stay in an NPU buffer between blocks. Features, subsampling and the joint projection
stay on the host. On Linux (XRT) the greedy TDT loop runs on the array by default (`PARAKEET_DECODER=host` keeps it on
the host; HRX and Windows use the host by default) (`npu/parakeet_tdt_dec_npu`, kernel `FLM_Xclbin/parakeet_tdt/dec_loop`): one launch runs many steps (LSTM,
projector, joint, argmax, frame skip) and returns only tokens and durations. It uses the whole array, so it has its own
hardware context next to the encoder's (each chunk switches twice). Instruction sequences are made on first use of a
shape and cached: run B's (one per frame count) in the 8 most recently used, the decoder's launches in the 64 most
recently used; a new shape costs about 0.5 ms (encoder) or 0.3 ms (decoder). Each stage is its own function:

| stage | function |
|---|---|
| features | `parakeet_tdt_mel::features` |
| chunking | `parakeet_tdt_mel::chunks` |
| subsampling | `parakeet_tdt_encoder::subsample` |
| relative positions | `parakeet_tdt_encoder::positions` |
| Conformer block k | `parakeet_tdt_encoder::block` |
| joint encoder projection | `parakeet_tdt_encoder::project` |
| predictor step (one token) | `parakeet_tdt_decoder::predict` |
| joint step (one frame, one state) | `parakeet_tdt_decoder::joint` |
| greedy TDT loop | `parakeet_tdt_decoder::greedy` |
| detokenizer, word times | `parakeet_tdt_tokenizer::decode`, `words` |

| variable | values | |
|---|---|---|
| `PARAKEET_MAX_CHUNK_S` | seconds (30), at least 10 | longest chunk; longer audio is cut at the quietest 0.1 s of each chunk's last 5 s |
| `PARAKEET_THREADS` | 1 .. (half the logical CPUs) | threads of the host kernels |
| `PARAKEET_ENCODER` | `npu` (default on Linux when `block_fused.xclbin` loads), `host` | where the 24 blocks run; the engine logs one line when it falls back to the host |
| `PARAKEET_FEATURES` | `fast` (default), `exact` | front end: `audio/parakeet_tdt_fe_fast.hpp` (batched FFT, AVX-512) or the plain reference code |
| `PARAKEET_DECODER` | `npu` (default on Linux XRT), `host` (default elsewhere) | where the greedy TDT loop runs; the engine logs one line when it falls back to the host |
| `PARAKEET_NPU_EPRIME` | `1` (default), `0` | NPU decoder path E' (`dec_loop_e.xclbin`): W_ih0 . emb[token] from a table built at load, fetched per token by a hub-written shim BD |
| `PARAKEET_NPU_CTRL` | `0` (default), `1` | with `PARAKEET_NPU_EPRIME=0`: NPU decoder path (a) (`dec_loop.xclbin`): the hub starts each weight lap with control packets; without E' or (a), path (b): the host gives K laps per launch (no control packets; the only path on HRX) |
| `PARAKEET_PIPELINE` | `0` (default), `1` | with the host decoder: decode chunk i on a second thread while chunk i + 1 is encoded (no buffers shared; same text) |
| `PARAKEET_NPU_TIMEOUT_MS` | ms (5000) | an array run or decoder launch that takes longer is aborted (an aborted run counts as failed even if it completes); the chunk runs once more, then the host takes over for the rest of the engine's life. A run still not done 2 s after its abort is not run again: the encoder and the decoder both go to the host |
| `PARAKEET_NPU_TEST_STUCK` | unset (default), `enc:N`, `dec:N` | test only: the encoder's array run N or the decoder's launch N (from 0 since load, XRT) is aborted at once and then looks as if it never ends |

## Config fields used

| file | field | use |
|---|---|---|
| `config.json` | `encoder_config.hidden_size`, `num_attention_heads`, `intermediate_size`, `num_hidden_layers` | block shapes |
| | `encoder_config.num_mel_bins`, `subsampling_conv_channels`, `conv_kernel_size` | subsampling and conv module |
| | `encoder_config.subsampling_factor` (8), `subsampling_conv_kernel_size` (3), `subsampling_conv_stride` (2) | checked: other values are refused |
| | `encoder_config.scale_input` (false), `attention_bias` / `convolution_bias` (false), `hidden_act` (silu) | checked |
| | `decoder_hidden_size`, `num_decoder_layers`, `vocab_size`, `blank_token_id`, `durations`, `max_symbols_per_step` | decoder and greedy loop |
| | `hidden_act` (relu) | the joint's activation, checked |
| `processor_config.json` | `feature_extractor.sampling_rate`, `n_fft`, `hop_length`, `win_length`, `feature_size`, `preemphasis` | features |
| `tokenizer.json` | `model.vocab`, `added_tokens` | detokenizer |

## Stages and numerics

The reference is transformers 5.17 `ParakeetForTDT` in fp32 on the CPU. The host path computes in fp32 on the bf16
weights widened exactly; products sum in fp32. Every output element is summed by one thread in a fixed order, so the
results are the same for any thread count. Built without `-ffast-math`.

* **Features** (`audio/parakeet_tdt_mel`): preemphasis 0.97, centred STFT (n_fft 512, hop 160, symmetric Hann(400) in the
  middle of 512, zero padding), power spectrum, 128 slaney mel filters, `log(x + 2^-24)`, per-bin mean and unbiased std
  over the valid frames (`samples / 160`), `(x - mean) / (std + 1e-5)`. No dither (the reference has none). The fast
  front end computes the same with a batched radix FFT and float sums (not bit-identical; within float rounding).
* **NPU blocks** (`npu/`): bfp16 weights and activations (8 values share an exponent), fp32 accumulation, bf16
  read-backs; LayerNorm, GLU + depthwise conv + BatchNorm + SiLU and the residuals run on the array, the attention core
  on the host (fp32). Results do not depend on the thread count and repeat bit for bit.
* **Subsampling**: Conv2d 1 -> 256 (3x3, stride 2) + ReLU, then twice depthwise 3x3 stride 2 + pointwise 1x1 + ReLU, then
  the 256 x 16 values of a frame in channel-major order through Linear 4096 -> 1024. One encoder frame per 80 ms. Only the
  valid feature frames go in (zero padding in the convolutions is what the reference's masking gives).
* **Block**: `x += 0.5 FFN1(LN(x))`; `x += Attn(LN(x))`; `x += Conv(LN(x))`; `x += 0.5 FFN2(LN(x))`; `x = LN_out(x)`.
  FFN = Linear 1024 -> 4096, SiLU, Linear 4096 -> 1024, no biases. LayerNorms with bias, eps 1e-5.
* **rel_pos attention**: positions p = n-1 .. -(n-1), `pe[p, 2i] = sin(p w_i)`, `pe[p, 2i+1] = cos(p w_i)`,
  `w_i = 10000^(-2i/1024)`; `R = pe Wpos^T` (`relative_k_proj`, no bias). Per head,
  `score(i, j) = (q_i + u) . k_j / sqrt(128) + (q_i + v) . R[n-1-i+j] / sqrt(128)` (u, v = `bias_u`, `bias_v`; the second
  term is the reference's `rel_shift`), softmax over j, times V, then `o_proj`. Only the T + 31 position columns a block of
  32 queries reads are computed.
* **Conv module**: pointwise 1024 -> 2048, GLU, depthwise kernel 9 'same', BatchNorm (running statistics folded into a
  per-channel scale and shift at load), SiLU, pointwise 1024 -> 1024, no biases.
* **Joint encoder projection**: `encoder_projector`, 1024 -> 640, once per frame.
* **NPU decoder** (`npu/parakeet_tdt_dec_npu`): the LSTM, projector and joint head weights are bfp16 (converted at
  load; the E' table is summed in float64 from the same bfp16 values and stored in fp32); the h / z activations go
  into the products as bfp16; the LSTM cell state, gates and the joint's decoder half stay fp32; argmax by integer
  compare on the float bits (first index on ties). joint_enc goes in as bf16. The array runs the host decoder's greedy
  rules (start on blank, separate argmaxes, blank + duration 0 -> 1, cap `10 x frames - 1`). Every launch's output is
  checked (step numbers, frames, previous tokens, the end block); a bad or failed launch runs the chunk once more,
  then the host decoder takes over. Chunks over 512 frames use the host decoder.
* **Predictor**: embedding (the blank's row is zero), 2 LSTM layers (gates i, f, g, o; `[W_ih | W_hh]` as one product,
  `b_ih + b_hh` added once), `decoder_projector` 640 -> 640. Runs once on the blank at the start, then once per emitted
  token.
* **Joint step**: `head(relu(enc_t + dec))` -> 1025 token logits and 5 duration logits.
* **Greedy loop** (as transformers): token and duration are separate argmaxes (first index on ties); a blank with
  duration 0 advances 1 frame; a token with duration 0 stays on its frame (no per-frame symbol limit); only tokens advance
  the predictor; stop when the frame reaches the end, or after `max_symbols_per_step x frames - 1` steps.
* **Text**: the emitted tokens' pieces joined, "▁" as a space except in the first piece, special ids dropped, trimmed;
  repeated ids are not merged (`ParakeetProcessor.decode` for TDT). Chunks join with a space.
* **Word times**: a word starts at a piece with "▁". A token spans frames `[t, t + duration)`; a punctuation piece
  (`? ' ¡ ¿ - : , % / . !`) takes the end of the token before it as its start and end (the processor's TDT rule). A word
  starts at its first token's start and ends at its last token's end, times 80 ms, plus the chunk's start.

## Host constants and the kernels that will take them

| host constant / function | value | kernel (IRON object, kernel source) |
|---|---|---|
| `parakeet_tdt_encoder::subsample` | conv 1->256 3x3/2, 2 x (dw 3x3/2 + pw 256), Linear 4096->1024 | |
| FFN products (`ff*_1`, `ff*_2`) | 1024 -> 4096 -> 1024 per block | |
| `qkv` product | 1024 -> 3 x 1024 | |
| `pos` product (`relative_k_proj`) | (2n - 1) x 1024 -> 1024 | |
| `rel_attention` | 8 heads x 128, scale 1/sqrt(128), bias_u / bias_v | |
| `o` product | 1024 -> 1024 | |
| conv module (`pw1`, GLU, depthwise 9, BatchNorm, SiLU, `pw2`) | 1024 -> 2048 -> 1024 | |
| LayerNorm | 1024, eps 1e-5, 5 per block | |
| `project` (`encoder_projector`) | 1024 -> 640 | |
| `predict` (LSTM 2 x 640 + projector) | [W_ih \| W_hh] 2560 x 1280 per layer | |
| `joint` (`joint.head`) | 640 -> 1030 | |
| greedy loop | blank 1024, durations {0..4}, cap 10 x frames - 1 | |

## Layout

| | |
|---|---|
| `parakeet_tdt_npu.cpp`, `../../include/models/parakeet_tdt/parakeet_tdt_npu.hpp` | the library's class: samples -> chunks of text and word times |
| `audio/` | features and chunking, the encoder, the host products (`parakeet_tdt_gemm`), helpers and the safetensors reader |
| `decoder/` | the TDT decoder and the detokenizer |
| `npu/` | the NPU encoder: weight packing, run sequences (`parakeet_tdt_npu_seq.hpp`, from `FLM_Xclbin/parakeet_tdt/block_fused/host`), the per-block flow; the NPU decoder loop (`parakeet_tdt_dec_npu`: weight image, launch sequences, free and teacher-forced modes) |
| `test/` | standalone harness (own Makefile): traces in the scorer's layout (free and teacher-forced), the library's `transcribe()`, stage-by-stage comparison with goldens |
| `tools/` | `make_package.py`: the transformers checkpoint -> the package |

## Tests

```bash
cd test
make run_manifest
# stage by stage against goldens made with transformers (index.jsonl + fp32/<chunk>.npz: features, subsampling, block0 /
# block11 / block23, joint_enc, the decoder trace with lstm_out and dec_out)
./run_manifest <package> --goldens <goldens dir> --audio_dir <16 kHz wav dir>
# a manifest (jsonl: id, set, path) -> traces: teacher-forced on a reference run, plus the free run's text
./run_manifest <package> --manifest <manifest> --out <forced run> --forced <reference run> --free_out <free run>
# the library's transcribe(): text and word times
./run_manifest <package> --manifest <manifest> --out <run> --api
# add --xclbin_dir <dir of block_fused.xclbin> to any of these for the NPU encoder; encoder timing of one file:
./run_manifest <package> --manifest <manifest> --xclbin_dir <dir> --bench <id> [--bench_seconds 30] [--iters 10]
# whole transcribe() of one file (wall, features, encoder, decoder):
./run_manifest <package> --manifest <manifest> --xclbin_dir <dir> --bench <id> --api [--bench_seconds 30] [--iters 10]
# NPU decoder (default with --xclbin_dir; E', or PARAKEET_NPU_EPRIME=0 [+ PARAKEET_NPU_CTRL=1]); <dir with
# block_fused.xclbin, dec_loop.xclbin, dec_loop_e.xclbin (v3: dec_loop_v3.xclbin)>; forced traces then come from the array
# soak options: --abort_every N --abort_us U (abort an array run of every N-th chunk), --gap_every N --gap_s S (idle),
# --dec_abort_every N --dec_abort_us U (abort the decoder launch of every N-th chunk), --dec_reps N (warm repeats)
```

A run folder has `<chunk id>.npz` (`t`, `prev_token`, `token`, `duration`, `token_logits`, `duration_logits`, `n_frames`,
`step_cap_hit`, `span`), `transcripts.jsonl`, `meta.json` and `timing.jsonl`. The manifest's audio is read as 16 kHz WAV;
for other formats the harness reads `<audio dir>/<id>.wav`.
