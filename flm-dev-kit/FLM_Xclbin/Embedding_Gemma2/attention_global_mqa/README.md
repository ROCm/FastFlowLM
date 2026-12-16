<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
     Portions of this file consist of AI-generated content. -->
# attention_global_mqa

Fused bidirectional attention for the global layers of `embed-gemma2:740m`:
- 4 query heads over 1 kv head of 512;
- every query sees all keys k < L_valid;
- attention scale 1 (q_norm and k_norm replace 1 / sqrt(dh)).

The engine runs it as `attn_global.xclbin` and as the `gattn` app of `../eg2_switches`.

## Layout

All 32 cores are used. Each core holds 16 query rows of one head, so a round covers 128 positions x 4 heads. The
head of the core in column c is c / 2.

Each core works through all keys in blocks of 128:
- `S = q K^T` goes to bf16;
- mask and online softmax: the running max only moves when a block's max is more than 32 above it, so y is rarely
  rescaled;
- `y += P V`; the next block's S and this block's P V alternate piece by piece, so both input ports stream at once.

Data moves in 2304-byte pieces: a quarter of a core's q rows (128 dh), a quarter of a 16-key K tile, or one dh pair of
a 128-key V^T block. The two cores of a row pair (tile rows 2 / 3 and 4 / 5 of a column) read each other's input
buffers: the lower tile receives the even pieces and the upper tile the odd ones, and both cores use both. One stream
set feeds all 32 cores, so every K and V^T byte crosses DDR once per round:
- shim / memtile 3 broadcasts the even pieces to the 16 lower tiles, shim / memtile 4 the odd pieces to the 16 upper
  tiles;
- channel 0 (core port a): dh quarter 0 / 1 of the round's q of all 32 cores, then K;
- channel 1 (core port b): dh quarter 2 / 3 of the q, then V^T.

Core 4 c + r (column c, row r) keeps q step 4 c + r. Memtile m returns o of positions (m % 2) 64 .. + 63 of head m / 2.
Each of its 4 cores has its own lock pair for its 16-row region of the memtile's o buffer, so the 4 cores drain in
parallel. Draining one after another would hold the last core, and so the shared kv stream, every round.

## Arguments

All inputs are bfp16 (an exponent byte and 8 int8 mantissas per 8 values). Each row of 512 is 576 bytes:

| arg | buffer | layout |
|---|---|---|
| 0 | o | bf16 `[L_padded][4 * 512]` |
| 1 | q | `[round][core 32][64][2][72]`: a core's 16 rows, a tile row is 8 dh values of one query row |
| 2 | kv | K as `[L_padded / 16][64][2][72]`, then V^T as `[L_padded / 128][dh 32][key tile 8][4][72]` |

`gen_global_layout` in `host/host.cpp` writes these layouts. L_padded is a multiple of 128. Rows L_valid .. L_padded
of q and kv must be zero.

Convert to bfp16 with round to nearest. Truncation floors every value, which biases the result.

RTPs on every core:

| RTP | value |
|---|---|
| `L_begin` | L_valid |
| `L_chunks` | L_padded / 128 |

The kernel reads them only after the round's q has arrived, because the host writes them just before it streams.

The build writes their addresses to `build/final/xclbins/rtp_addresses.txt`. The engine hard-codes them
(`FLM_DLL/detail/embedding_gemma2_npu/eg2_global.hpp`, a copy of `host/seq_gen.hpp`), and
`../../rtp_addresses.lock.txt` holds them.

## Build and test

```
make                      # kernel, xclbin (build/final/xclbins/attn.xclbin) and run.exe
./run.exe -L 2048         # random data vs an fp32 CPU reference: cosine, us per call
./run.exe -L 2048 -z      # q = 0 (uniform attention)
EG2_QREF=1 ./run.exe      # the reference on the kernel's own bfp16-rounded inputs
EG2_ROWS=1 ./run.exe      # per checked row and head: cosine and rms of both
```

Other options: `-i` (iterations), `-c` (rows checked) and `-x` (xclbin). `EG2_QSCALE` scales the random q (default
0.1).
