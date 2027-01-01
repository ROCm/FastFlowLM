<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->
<!-- Portions of this file consist of AI-generated content. -->

# BertFused Encoder (`FLM_Xclbin/BertFused/encoder`)

Fused single-dispatch int8 BERT encoder bitstreams for AIE2P (`npu2`), executing all transformer layers (Q/K/V/O int8 projections, BFP16 bidirectional self-attention with per-token segment masks, GELU LUT FFN, and LayerNorms) inside a single NPU run.

## Variants (`MODEL_TYPE`)

| `MODEL_TYPE` | Output xclbin | Hidden dim | Active cores | Max tokens / dispatch | RTP (`RTP_depth_core_*`) |
|---|---|---:|---:|---:|---:|
| `BERT_384_256` | `bert_384_256.xclbin` | 384 | 32 | 256 (direct) | `58560` |
| `BERT_384_512` | `bert_384_512.xclbin` | 384 | 32 | 512 (2x256 slotted) | `57024` |
| `BERT_768_128` | `bert_768_128.xclbin` | 768 | 16 (+16 north lenders) | 128 (direct) | `46912` |
| `BERT_768_512` | `bert_768_512.xclbin` | 768 | 16 (+16 north lenders) | 512 (4x128 slotted) | `44864` |

Layer depth is supplied at runtime via `RTP_depth_core_<row>_<col>[0]`, so the same 384d bitstreams serve both 6-layer (`all-minilm:l6-v2`) and 12-layer (`bge-small:en-v1.5`) encoders, and the 768d bitstreams serve `bge-base:en-v1.5`.

## Build

```bash
make bitstream MODEL_TYPE=BERT_384_256
make bitstream MODEL_TYPE=BERT_384_512
make bitstream MODEL_TYPE=BERT_768_128
make bitstream MODEL_TYPE=BERT_768_512
```

Each build emits `build/<MODEL_TYPE>/xclbins/<name>.xclbin` and `build/<MODEL_TYPE>/xclbins/rtp_addresses.txt` (locked in `../../rtp_addresses.lock.txt`).
