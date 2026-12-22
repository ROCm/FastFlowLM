<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# sweep_next_edit_npu

Engine for Sweep Next-Edit 1.5B and 0.5B (`sweep-next-edit:1.5b` / `:0.5b`, packages
`Sweep-Next-Edit-1.5B-NPU2` / `Sweep-Next-Edit-0.5B-NPU2`), Qwen2-style next-edit models. It is a copy of
`qwen3_npu` with three differences: Q8_0 weights, a bias on Q, K and V (no q/k norm), and 4 KV heads instead of 8.
Every size comes from the package's `config.json`; each size has its own kernel builds. The application side is `SweepNextEdit`
(`src/common/AutoModel/modeling_sweep_next_edit.cpp`): raw-completion prompts, greedy by default, stop at
`<|file_sep|>` or `<|endoftext|>`. Public interface `include/models/sweep_next_edit/sweep_next_edit_npu.hpp`.

## config.json fields

The package's `config.json` describes the packed layout, not the original checkpoint.

| Field | Meaning here | 1.5B | 0.5B |
|---|---|---|---|
| `hidden_size` | D (0.5B: 896 padded by the converter with zero lanes) | 1536 | 1024 |
| `intermediate_size` | MLP size, padded by the converter (zero rows and columns) | 9216 (from 8960) | 5120 (from 4864) |
| `num_attention_heads` | Q heads (0.5B: 14 + two zero heads in slots 7 and 15) | 12 | 16 |
| `head_dim` | head size | 128 | 64 |
| `num_key_value_heads` | KV heads after the converter repeats each of the 2 original heads twice (`kv0 kv0 kv1 kv1`) | 4 | 4 |
| `num_hidden_layers` | layers | 28 | 24 |
| `rope_theta` | RoPE base, used for the host-side cos/sin and the K shift | 1e6 | 1e6 |
| `rms_norm_eps` | RMSNorm epsilon of the host norms (0.5B: 1e-6 x 896 / 1024, the mean runs over 1024 lanes) | 1e-6 | 8.75e-7 |
| `vocab_size` | LM head rows in the package; the engine pads the LM head with zero rows to a multiple of D | 43839 (44544) | 151936 (152576) |

`sweep_next_edit_desc` throws for any other D, head size, head counts or MLP size: the layer kernels are built
for these two shapes. It also picks the decode RTP addresses and the prefill attention per shape.

## The K bias

Layer 0's K bias is large (|k| up to ~360), which makes the attention scores reach ~13,000: bf16 cannot resolve
a softmax at that size. The K cache therefore stores `RoPE(k + bk) - bk` instead of `RoPE(k + bk)`. The scores
change by `q . bk`, the same for every key of one query, so the softmax is unchanged, and the stored keys stay
small (|k| <= ~14).

The kernel cannot form `RoPE(k + bk) - bk` itself: bf16 has already rounded `k + bk`. So the kernel computes
`RoPE(k_raw)` and adds a per-position vector `k_shift = RoPE_pos(bk) - bk`, which the host computes in double
for every token (`sweep_next_edit_desc::fill_rope_token`). Every producer of K cache rows must use the same
rule; a prefill path must store the same values.

## Per-layer RoPE buffer (bf16)

| Offset | Length | Contents | Changes |
|---|---|---|---|
| 0 | DH (1.5B 128, 0.5B 64) | cos and sin of the position | every token |
| DH | DK (512, 256) | `k_shift` for the position | every token |
| DH + DK | DQ (1536, 1024) | Q bias | at load |
| DH + DK + DQ | DV (512, 256) | V bias | at load |

Each token sends only the first `DH + DK` values (`rope_token_len`).

## Host constants and the kernels they feed

| Host side (`sweep_next_edit_desc`, 1.5B / 0.5B) | Value | Kernel (folder under `FLM_Xclbin/`) | IRON / kernel source |
|---|---|---|---|
| `rtp_rms_addr` | 52224 / 51200 | `layer.xclbin` (`Sweep_Next_Edit/decoding`, `SWEEP_NEXT_EDIT_1_5B` / `_0_5B`), `RTP_RMS_IS_ATTN_BUFFER` | `iron/rms_residual.py`, `kernels/rms_residual.cc` |
| `rtp_proj_addr` | 49664 / 49664 | `layer.xclbin`, `RTP_PROJ_IS_ATTN_BUFFER_*` | `iron/proj_tile.py`, `kernels/proj_main.cc`, `kernels/q8_core.h` |
| `rtp_qk_addr` / `rtp_kv_addr` | 5120 / 33536, 3072 / 33280 | `layer.xclbin`, `RTP_L_attn_qk_core_*` / `RTP_L_attn_kv_core_*` | `iron/attn.py`, `kernels/attn_qk.cc`, `kernels/attn_kv.cc` |
| `rope_buffer_len`, `rope_token_len` | 2688, 640 / 1600, 320 | `layer.xclbin` | `iron/RoPE.py`, `kernels/rope.cc` (`HAS_QKV_BIAS`) |
| K/V cache rows, 4 planes of `DK / 2` per row | 256 / 128 elements | `layer.xclbin` | `iron/models/sweep_next_edit.py` (`ATTN_IMPL_1x8x1`: the 3 or 4 Q heads of a KV head padded to 8) |
| `sne_mha` attention RTPs (L_begin / L_end / window) | 15360 / 25088 / 36992, 59392 / 12416 / 45184 | `attn.xclbin` (`Sweep_Next_Edit/prefill_switches`, `_0_5b`) | `generic_prefill_attention/attention_DH_128_GQA_1_3`, `Sweep_Next_Edit/prefill_attention_d64` |
| Q8_0 weights, 17 bytes per 16 values (`n / 16 * 17`), blocks of 32 rows | | `layer.xclbin` | `kernels/q8_core.h` |

The addresses are the build's `xclbins/rtp_addresses.txt`; a kernel change that moves them must change the
host constants too.

## Prefill

Prompts of 16 tokens or more go through `sweep_next_edit_prefill.hpp`; shorter ones run the decode layer once
per token (`_prefill_with_mv`).

| Step | Where |
| --- | --- |
| q/k/v, o, up/gate, down projections | `mm_bfp16.xclbin` (`MiniCPM_V_BF16/bfp16_mm`, built by `FLM_Xclbin/Sweep_Next_Edit/prefill_switches` / `prefill_switches_0_5b`) |
| attention | `attn.xclbin` (1.5B: `generic_prefill_attention/attention_DH_128_GQA_1_3`, DH 128 with 3 q heads per kv head; 0.5B: `FLM_Xclbin/Sweep_Next_Edit/prefill_attention_d64`, DH 64 with 4, exact Q.K), or the host for small batches |
| RMS norms, biases, RoPE, SiLU, residual (fp32) | host |

- Weights: at load, every layer's Q8_0 tensors are turned into bf16 (`sne_q80`) and packed into the kernel's
  bfp16 layout (`sne_mm::pack_w`, about 62 MB per layer). Output rows are padded to 1024 with zero rows.
- The kernel's Y row pitch is at most 8192, so up|gate (512-row slabs of up then gate, as in the decode layout)
  is split into calls: 1.5B 2 x 9216 rows = three calls of 6144, 0.5B 2 x 5120 = two calls of 5120.
- The new tokens run in groups of `GROUP_ROUNDS` x 256 rows; the host packs or post-processes one group while
  the NPU runs the next group's gemm.
- K cache rows follow the decode rule: RoPE(k + bk) - bk (see "The K bias").
- `sne_mha::gen_mha_seq_d128_q3` is a copy of `detail/mha`'s `_gen_mha_seq_d128_q3`, which is written for
  24 q / 8 kv heads (the fourth compute unit starts at q head 18, kv head 6). Here those are 3 * heads / 4 and
  heads / 4. `sne_mha::gen_mha_seq_d64_q4` (0.5B) is a copy of `_gen_mha_seq_d64_q4`; its chunk is 256 rows
  (128 for d128). Both expect the K03 | K47 | V03 | V47 cache planes.
- The attention runs in the GEMM's hardware context (`sweep_next_edit_launch.hpp`, a copy of
  `qwen4_moe_vision_launch.hpp`): per layer one runlist of `mm_then_attn`, the attention and `attn_then_mm`, the
  control-packet switches from `sne_prefill.switches` (about 0.25 ms in all, instead of two context switches of
  about 2.4 ms). Only layer 0's runlist starts with `cold_mm` (the array reset to the GEMM's own state): the pass
  holds the system-wide array lock and only GEMM runs of this context come between two windows. The runlists are
  kept per layer until the sequence or a buffer changes. `SNE_PREFILL_NO_SWITCH=1`, preemption, HRX or a missing file fall back
  to a second context for `attn.xclbin`.
- Host attention is used when `L_in * (L_begin + L_in / 2)` is at most `ATTN_CPU_MAX_WORK_SWITCH` (with the
  switches) or `ATTN_CPU_MAX_WORK` (two contexts): below that the NPU attention plus its switches costs more.
  Host attention writes its `attn_out` rows on the CPU, so it flushes them (`sync_to_device_range`) right after:
  otherwise a later NPU attention pass over the same rows can have those dirty cache lines written back over its
  output after its `sync_from_device_range`.
- When a prompt needs more than `MAX_L`, `update_max_length` makes larger KV BOs, copies the old rows in on the host,
  then syncs each BO to the device (after the copies, so no copied row stays only in the CPU cache).

## Speculative decoding (check pass)

- The app guesses up to 8 next tokens by prompt lookup; `check_rows` runs them with the last token as 9 rows in one
  pass and returns 9 logits rows. Every row equals one decode step byte for byte (logits and K/V rows), so the reply
  is the same as plain greedy decoding. The pass does not move the context length: the caller keeps the accepted rows
  with `set_context_length(L0 + kept)`. Rejected rows stay in the cache until a decode writes over them, and
  `dirty_rows` covers them so `clear_context()` zeroes them.
- The check layer runs as a guest of the decode hardware context through the control-packet switches in
  `sne_check.switches` (about 0.6 ms per pass, instead of two context switches of about 5 ms). Every pass starts with
  `cold_layer` and holds the system-wide array lock. The decode `layer.xclbin` must be the `check_switches` build.
- The check layer reads its own copy of the layer weights in its own layout, packed from `model.q4nx` at load (1.5B
  about +1.5 GB, 0.5B about +0.6 GB of memory).
- `speculation_fits()`: the pass writes rows `L0..L0+8` and reads keys up to `ceil16(L0 + 9)`; it is used only when
  that fits in `MAX_L` and never grows `MAX_L`.
- `speculation_break_even()`: the pass's cost in decode steps at this context length (`check_cost` in the model
  def). The app runs a pass only when its running estimate of kept tokens is above it; otherwise it decodes plainly.
- After a pass, `set_context_length` only marks the decode runlist stale; it is rebuilt when a decode step needs it
  (the next step is often another pass).
- Plain decoding only: `SNE_CHECK_NO_SWITCH=1` (nothing loaded), preemption, HRX, or a missing `sne_check.switches`.
  `FLM_DISABLE_SPECULATION=1` turns it off in the app (the check pass stays loaded). Sampled requests, penalties,
  grammar constraints and logprobs always decode plainly.
