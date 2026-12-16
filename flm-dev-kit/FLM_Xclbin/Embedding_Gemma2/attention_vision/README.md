<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# attention_vision

Fused bidirectional attention for the vision tower of `embed-gemma2:740m`:
- heads of 64, each with its own K and V;
- every query sees all keys k < L_valid (2394 patches for one image at the default size);
- attention scale 1 (q_norm and k_norm replace 1 / sqrt(dh)).

The engine runs it as the `vattn` app of `../eg2_switches`.

## Layout

All 32 cores are used, in 2 groups of 16 (columns 4 g .. 4 g + 3). An item is 16 lq query rows of one head. Group
i % 2 takes item i in round i / 2, and each of its cores holds lq rows (LQ, 64 by default) of the item.

Each core works through all keys in blocks of 64, in groups of 8 query rows x 32 keys:
- `x = q K^T - m` is accumulated in fp32 and `P = exp2(x)` written as bfp16 (the host scales q by log2(e));
- m moves only when a row's P would pass 2^32: the group's row tile then moves its m to its max, rescales its y and
  l, and starts over, so y is rarely rescaled;
- `l += P 1` and `y += P V`, from the same bfp16 P.

Blocks go in pairs: the P of both K pieces (into two P buffers), then both V^T pieces in one pass over y, with the same
fp32 additions in the same order as one block at a time. The core buffers sit at fixed addresses (`iron/attn_aie.py`),
so the kernel's reads and writes stay out of the banks the DMA is filling with the next pieces.

The cores of a group share shim 4 g + 3 and its memtile, which broadcasts:
- channel 0 (core port a): the item's q of members 0-7, then K;
- channel 1 (core port b): the q of members 8-15, then V^T.

Every core receives every q piece of its port and keeps its own. Memtile 4 g + j returns o of members 4 j .. 4 j + 3.
Each of those cores has its own lock pair for its lq-row region of the memtile's o buffer, so the 4 cores drain in
parallel. Draining one after another would hold the last core, and so the group's shared streams, every round.

## Arguments

All inputs are bfp16 (an exponent byte and 8 int8 mantissas per 8 values). A tile is 8 x 8 values in 72 bytes:

| arg | buffer | layout |
|---|---|---|
| 0 | o | bf16 `[head][rows][64]` |
| 1 | q | q x log2(e), `[item][member 16][row tile lq / 8][dh tile 8][72]`: a tile row is 8 dh of one query row |
| 2 | kv | K as `[head][Lk / 64][key quad 2][dh tile 8][4][72]` (a tile row: 8 dh of one key), then V^T as `[head][Lk / 64][dh tile pair 4][key tile 8][2][72]` (a tile row: 8 keys of one dh column) |

`gen_vattn_layout` in `host/host.cpp` writes these layouts. Lk is L_valid padded to 64. Rows L_valid .. Lk of q, K
and V must be zero.

Convert to bfp16 with round to nearest. Truncation floors every value, which biases the result.

RTPs on every core:

| RTP | value |
|---|---|
| `L_valid` | real keys |
| `blocks` | Lk / 64 |
| `rounds` | the core's rounds, (items - g + 1) / 2 |

The kernel reads them only after the round's q has arrived, because the host writes them just before it streams.

The build writes their addresses to `build/final/xclbins/rtp_addresses.txt`. The engine hard-codes them
(`FLM_DLL/detail/embedding_gemma2_npu/eg2_vattn.hpp`, a copy of `host/seq_gen.hpp`), and
`../../rtp_addresses.lock.txt` holds them.

## Build and test

```
make                      # kernel, xclbin (build/final/xclbins/attn.xclbin) and run.exe
./run.exe                 # L 2394, 12 heads, random data vs an fp32 CPU reference: cosine, us per call
./run.exe -z              # q = 0 (uniform attention)
EG2_QREF=1 ./run.exe      # the reference on the kernel's own bfp16-rounded inputs
EG2_ROWS=1 ./run.exe      # per checked row and head: cosine and rms of both
```

Other options: `-L` (rows), `-H` (heads), `-q` (the build's LQ), `-i` (iterations), `-c` (rows checked) and `-x`
(xclbin). `EG2_QSCALE` scales the random q (default 0.3).
