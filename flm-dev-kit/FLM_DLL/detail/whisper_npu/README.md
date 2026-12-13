<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# whisper_npu

Engine for the Whisper speech models: `whisper-v3:turbo` (`Whisper-V3-Turbo-NPU2`) and `whisper:medium`
(`Whisper-Medium-NPU2`). One engine serves both; every model size comes from the package's `config.json`.
The application side (mel spectrogram, special tokens, decoding loop, timestamps) is FastFlowLM's
`src/common/whisper`; public interface `include/models/whisper/whisper_npu.hpp`.

The encoder runs one 30 s window at a time: 3000 mel frames, 1500 encoder rows padded to 1536. The decoder runs
one token at a time with a self-attention cache of 448 tokens and the cross-attention K/V the encoder made.

## config.json fields

| Field | Meaning here | turbo | medium |
|---|---|---|---|
| `d_model` | hidden size D | 1280 | 1024 |
| `encoder_layers` | encoder layers | 32 | 24 |
| `encoder_attention_heads` | encoder heads (head size 64) | 20 | 16 |
| `encoder_ffn_dim` | encoder MLP size | 5120 | 4096 |
| `decoder_layers` | decoder layers, also the number of cross-attention K/V pairs the encoder writes | 4 | 24 |
| `decoder_attention_heads` | decoder heads (head size 64) | 20 | 16 |
| `decoder_ffn_dim` | decoder MLP size | 5120 | 4096 |
| `num_mel_bins` | mel bins, the conv1 input channels | 128 | 80 |
| `vocab_size` | padded to a multiple of 32 by `Whisper_Config` (LM head rows) | 51866 | 51865 |

`WhisperDims` (`whisper_params.hpp`) reads them and throws for a config the kernels cannot run: D a multiple of
256, D = heads x 64 with heads a multiple of 4, MLP sizes multiples of 256 (encoder MLP at least 2 x D, because
conv1's output reuses the MLP buffer), mel bins even and at least 52. Fixed for every Whisper: head size 64,
3000 mel frames, 1500 (1536) encoder rows, 448 decoder positions.

## Host constants and the kernels they feed

| Host side | Value | Kernel (folder under `FLM_Xclbin/Whisper/`) | IRON / kernel source |
|---|---|---|---|
| `WhisperEncoder::prepare_mm`: M = 1536 (conv1: 3072), K, N, tile 96 x 256 x 64, `K_div_k` RTP | K and N multiples of 256 | `encoder_mm.xclbin` (`encoder_MM`) | `iron/mm_aie.py` (RTP at 61440), `kernel/mm.cc` |
| conv1 as a matmul: K = 3 x mel bins rounded up to 256 (turbo 512, medium 256), x row stride = mel bins | | `encoder_mm.xclbin` | same |
| conv2 as a matmul: K = 3 x D, x row stride 2 x D | | `encoder_mm.xclbin` | same |
| `prepare_dequant`: D_in, D_out of each projection (Q4_1 32 x 128 blocks -> bf16 64-row tiles) | D_in multiple of 256 | `encoder_dequant.xclbin` (`encoder_dequant`) | `iron/dequant_aie.py`, `kernel/dequant.cc` |
| `prepare_attention`: heads (4 per round), 512-row query/key blocks, RTPs Lq, Lk / 512, valid keys 1500 | heads multiple of 4 | `encoder_attn.xclbin` (`encoder_attention_888`) | `iron/attn_aie.py` (RTP at 61440), `kernel/attn.cc` |
| `WhisperDecoder::prepare_proj`: D_in, D_out (Q4_1 matrix-vector), RTPs M_div_m, K_div_k | D_out multiple of 128 | `decoder_mv.xclbin` (`decoder_mv_dequant_mv`), columns 2-5 | `iron/mv_aie.py` (RTPs at 61440 / 62464), `kernel/mv_dequant.cc` |
| `prepare_qkt` / `prepare_sv`: batch = decoder heads, 64 per head | | `decoder_mv.xclbin`, columns 0, 1, 6, 7 | `kernel/mv.cc` |
| `WhisperLMHead`: K = D, rows = vocab padded to 4096 | K built in | `whisper_head.xclbin`: turbo `whisper_lm_head_npu_bin` (K 1280), medium `whisper_medium_lm_head_npu_bin` (K 1024) | `iron/qmm_aie.py`, `kernel/qmm.cc` |

Only the LM head has a model size compiled in. Medium's head is a copy of turbo's unit with K = 1024, so a change
to one model's head never rebuilds or changes the other's.

## Notes

- conv1 reads K consecutive values from the row of frame t - 1 (one frame per row, row stride = mel bins), so
  with 80 mel bins its 256 inputs are the three frames it needs plus 16 values of the next frame; those 16
  weights are zero. The x buffer has 4 padding rows past the last frame so the last matmul rows stay inside it.
- The dequantised encoder weights are cached per layer after the first window (`WHISPER_CACHE_DEQUANT=0`
  turns it off); the cache grows with encoder layers x layer size.
- The encoder writes the cross-attention K/V for every decoder layer once per window; the decoder copies them
  (V transposed) into its own buffers.
- `WHISPER_PROFILE=1` prints the encoder's time per stage to stderr.
