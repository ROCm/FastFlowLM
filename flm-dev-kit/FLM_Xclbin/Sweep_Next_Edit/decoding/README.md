<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Sweep Next-Edit decoding layer

`layer.xclbin` for `sweep-next-edit:1.5b` (Qwen2 decoder, Q8_0 weights). A copy of
`../../generic_decoding_layer` cut down to this model; the overlay, tile placement and
the DDR layout are the generic ones (see that folder's README), with three changes.

## What differs from generic_decoding_layer

1. **QKV bias** (`HAS_QKV_BIAS`, `kernels/rope.cc`). The RoPE tile adds the q/k/v
   projection bias. The RoPE weight buffer is, per layer, in bf16:

   | offset | length | content | written |
   |---|---|---|---|
   | 0 | DH | cos (DH/2), sin (DH/2) of this position | every token |
   | DH | DK | k_shift = RoPE_pos(bk) - bk | every token |
   | DH + DK | DQ | bq | once |
   | DH + DK + DQ | DV | bv | once |

2. **K cache holds RoPE(k) + k_shift = RoPE(k + bk) - bk.** Subtracting the unrotated
   bk adds the same q.bk to every score of a query, so softmax is unchanged. Qwen2's k
   bias is large (|k| reaches ~360 in layer 0), which makes scores of ~13,000 that the
   bf16 / bfp16 attention cannot resolve; without bk the largest score is ~120.
   k_shift is small, so the host computes it in fp32 per position and only rounds the
   result. Every producer of this K cache (decode and prefill) must use the same rule.

3. **KV heads 2 -> 4.** The converter repeats each KV head twice (`[kv0, kv0, kv1, kv1]`)
   because the generic attention needs a multiple of 4 KV heads; the FFN is padded
   8960 -> 9216 and the LM head to a multiple of 32 rows. `ATTN_IMPL_1x8x1` pads each
   3-head Q group to 8.

RTP addresses of this build (`build/SWEEP_NEXT_EDIT_1_5B/xclbins/rtp_addresses.txt`):
RMS 52224, proj 49664, attention QK 5120, attention KV 33536.

## Build and test

```shell
make route      # IRON -> MLIR (make link does nothing in this Makefile)
make bitstream  # build/SWEEP_NEXT_EDIT_1_5B/xclbins/layer.xclbin
make host

# reference: transformers (fp32) on the upstream GGUF
python references/ref_gen.py <sweep-next-edit-1.5b.q8_0.v2.gguf> <prompt.txt> --max-tokens 1001

# <pkg>: the model folder (model.q4nx, config.json); config.json needs addr_qk / addr_kv
# for host_common's LM_Config (5120 / 33536)
./run.exe -p <pkg> -l 0     # also -l 13, -l 27
```

The test runs one layer token by token over the prompt and prints PASSED / FAILED:
layer output cosine (worst step >= 0.995 and mean >= 0.9995; plain bf16 on the CPU
reaches a worst step of 0.996 on the same input), the K/V cache at the first, middle and
last position (>= 0.999 per head), and the LM head (cosine >= 0.999, same top-1).
