<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Sweep Next-Edit decoding layer

`layer.xclbin` for `sweep-next-edit:1.5b` (`MODEL_TYPE=SWEEP_NEXT_EDIT_1_5B`, the default) and
`sweep-next-edit:0.5b` (`SWEEP_NEXT_EDIT_0_5B`) (Qwen2 decoder, Q8_0 weights). A copy of
`../../generic_decoding_layer` cut down to these models; the overlay, tile placement and
the DDR layout are the generic ones (see that folder's README), with these changes.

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

4. **0.5B padding.** The converter zero-pads the 0.5B to the shapes the cores take:
   hidden 896 -> 1024, Q heads 14 -> 16 (zero heads in slots 7 and 15), KV 2 -> 4 as above,
   FFN 4864 -> 5120. The norm weights are scaled by sqrt(896/1024) and the RMS eps is
   per model (`RMS_NORM_EPS` in `models/*.h`: 1e-6 for the 1.5B, 8.75e-7 = 1e-6 x 896/1024
   for the 0.5B), so the mean over the padded 1024 lanes gives the 896-lane result.

5. **Exact Q.K for the 0.5B** (`ATTN_QK_NATIVE_BF16`, set only in `models/sweep-next-edit-0.5b.h`).
   The default Q.K uses the 8x8x8 bf16 mmul, which aie_api emulates with bfp16 (8 values share one
   exponent). Layer 0 of the 0.5B has outlier q/k lanes, and that rounding cost the attention up to
   0.956 cosine at 1K tokens and 0.909 at 8K (CPU model). With the define, `attn_qk.cc` computes
   S^T = K Q^T on the native bf16 8x8x4 mmul (exact products, fp32 sums; the 4 heads of a CU are the
   mmul's N, so no padded head rows), keeps the scores and the running max in fp32 until the max is
   subtracted, then continues in bf16 as before (0.9998 / 0.9997 in the same model). `update_f32` is
   `noinline` so the attn_qk core stays inside its 1 KB stack. The build keeps
   `-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`: that define only swaps the 4x8x8 and 8x8x8 bf16 shapes for bfp16
   (`aie_api/detail/aie2p/mmul_bf16_bf16.hpp`); 8x8x4 always maps to the native `mac_8x8_8x4_bf16`.
6. **V tail mask** (`kernels/attn_kv.cc`, both sizes). The emulated P.V gives 8 keys of V one shared bfp16
   exponent, so V rows at or past the length in the last 8-key block changed the result even though their
   probability is 0 (whatever an earlier, longer request or rejected rows left there: up to 0.44 logit with
   real rows, top-1 flips with large values). The last 16-key chunk now zeroes those rows before P.V; the
   steady loop is unchanged. Same bytes as before when the tail is already zero.

RTP addresses (`build/<MODEL_TYPE>/xclbins/rtp_addresses.txt`):

| | RMS | proj | attention QK | attention KV |
|---|---|---|---|---|
| 1.5B | 52224 | 49664 | 5120 | 33536 |
| 0.5B | 51200 | 49664 | 3072 | 33280 |

## Build and test

```shell
make route      # IRON -> MLIR (make link does nothing in this Makefile)
make bitstream  # build/SWEEP_NEXT_EDIT_1_5B/xclbins/layer.xclbin
make bitstream MODEL_TYPE=SWEEP_NEXT_EDIT_0_5B
make host

# reference: transformers (fp32) on the upstream GGUF
python references/ref_gen.py <sweep-next-edit-1.5b.q8_0.v2.gguf> <prompt.txt> --max-tokens 1001
# 0.5B: --layers 0 12 23 --hidden-pad 1024 --out references/SWEEP_NEXT_EDIT_0_5B_ref.safetensors

# <pkg>: the model folder (model.q4nx, config.json); config.json needs addr_qk / addr_kv
# for host_common's LM_Config (5120 / 33536)
./run.exe -p <pkg> -l 0     # also -l 13, -l 27
./run.exe -m SWEEP_NEXT_EDIT_0_5B -p <pkg> -l 0   # addr_qk / addr_kv 3072 / 33280
```

The test runs one layer token by token over the prompt and prints PASSED / FAILED:
layer output cosine (worst step >= 0.995 and mean >= 0.9995; plain bf16 on the CPU
reaches a worst step of 0.996 on the same input), the K/V cache at the first, middle and
last position (>= 0.999 per head), and the LM head (cosine >= 0.999, same top-1).
