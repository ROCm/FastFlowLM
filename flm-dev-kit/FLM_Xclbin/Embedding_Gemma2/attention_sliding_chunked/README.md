<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# attention_sliding_chunked

Fused bidirectional sliding-window attention for the sliding layers of `embed-gemma2:740m`:
- 4 query heads over 2 kv heads of 256;
- query q sees the keys k with |k - q| <= window and k < L_valid;
- attention scale 1 (q_norm and k_norm replace 1 / sqrt(dh)).

The engine runs it as `attn_sliding.xclbin` and as the `attn` app of `../eg2_switches`.

## Layout

All 32 cores are used. A query head is a column pair: 8 cores x 32 rows, so each round covers 256 query rows.

Each core works through the keys in blocks of 128:
- `S = q K^T` goes to bf16;
- mask and online softmax: the running max only moves when a block's max is more than 32 above it, so y is rarely rescaled;
- `y += P V` runs with the y tiles held in the accumulators across the block.

A core skips any block that none of its rows can see.

Kv head i streams from shim 4 i + 3 through memtile 4 i + 3 to columns 4 i .. 4 i + 3.

## Arguments

All inputs are bfp16 (an exponent byte and 8 int8 mantissas per 8 values). Each row of 256 is 288 bytes:

| arg | buffer | layout |
|---|---|---|
| 0 | o | bf16 `[L_padded][4 * 256]` |
| 1 | q | `[head][L_padded / 16][32][2][72]`: a tile row is 8 dh values of one query row |
| 2 | kv | K as `[kv head][L_padded / 16][32][2][72]`, then V^T as `[kv head][L_padded / 128][36,864 B]`, chunk-major (see `gen_mha_bfp16_layout` in `host/host.cpp`) |

L_padded is a multiple of 256. Rows L_valid .. L_padded of q and kv must be zero.

Convert to bfp16 with round to nearest. Truncation floors every value, which biases the result over a window of keys.

RTPs on every core:

| RTP | value |
|---|---|
| `L_begin` | L_valid |
| `L_chunks` | L_padded / 256 |
| `window_size` | the window |

The build writes their addresses to `build/final/xclbins/rtp_addresses.txt`. The engine hard-codes them (`FLM_DLL/detail/embedding_gemma2_npu/eg2_swa.hpp`, a copy of `host/seq_gen.hpp`), and `../../rtp_addresses.lock.txt` holds them.

## Build and test

```
make                      # kernel, xclbin (build/final/xclbins/attn.xclbin) and run.exe
./run.exe -L 2048         # random data vs an fp32 CPU reference: cosine, us per call
./run.exe -L 2048 -z      # q = 0 (uniform attention)
EG2_QREF=1 ./run.exe      # the reference on the kernel's own bfp16-rounded inputs
```

Other options: `-W` (window, default 512), `-i` (iterations), `-c` (rows checked) and `-x` (xclbin).
