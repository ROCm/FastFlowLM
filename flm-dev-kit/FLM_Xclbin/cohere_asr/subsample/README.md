<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# cohere_asr/subsample

The convolutions of the encoder's 8x subsampler that are not matrix products, bf16 in and out, 256 channels:

| operation | input | output |
|---|---|---|
| `STEM` | mel `[H][128]` | `rbf(dw3x3s2(a) + b)` with `a = SiLU(rbf(conv3x3s2(mel) + b0))` `[H/2][64][256]`: `[H/4][32][256]` |
| `DW` | the first pointwise product's output `[H][32][256]` | `rbf(dw3x3s2(SiLU(x)) + b)`: `[H/2][16][256]` |

Both convolutions have stride 2 and one zero row / pixel of padding; row counts round up. The whole subsampler is then

```
mel -> STEM -> GEMM 256 -> 256 (conv.3) -> DW -> GEMM 256 -> 256 (conv.6) -> SiLU (rowops) -> GEMM 4096 -> 768 (out)
```

with the host only laying rows out for the GEMMs (its bfp16 packing, and the `[16][256]` -> `[256][16]` transpose before
the last one).

## Design

`../rowops`' dataflow with other sizes: a column takes a segment of output rows (ceil(rows / 8)), its four cores 64 of
the 256 channels each; the memtile hands core i its channels of every pixel of an input row and joins the cores'
`[16 px][64 ch]` output units into `[16 px][256 ch]`. A core keeps the three input rows of the depthwise convolution in
a ring (and in `STEM` three mel rows), and fetches rows as the output row it works on needs them; rows outside the image
are zero rows it makes itself. The parameters come down the broadcast channel in blocks of 192 values at the start of a
call, and in `STEM` the mel rows follow on the same channel: every core needs the whole 128-bin row.

## API (`host/seq_gen.hpp`, namespace `cohere_asr_subsample`)

```cpp
pack_stem(w, conv0_w, conv0_b, dw_w, dw_b);   // STEM_BLOCKS x 192 slots; weights as stored, [256][1][3][3] bf16 bits
pack_dw(w, dw_w, dw_b);                       // DW_BLOCKS x 192 slots
call_t c;  c.mode = STEM;  c.H = frames;  c.rtp_address = 57728;   // rtp_subsample_* in build/xclbins/rtp_addresses.txt
gen_seq(app.seq(), c);                        // once per H
app.create_run(out, in, w).start();           // run arguments: out, in, w
```

* `out_rows(c)` rows of `[32][256]` (`STEM`) or `[16][256]` (`DW`) are written, contiguous, at `out_offset`.
* `STEM` reads 192 values per mel row, 128 apart: keep 64 readable values after the last row.
* At most 2000 output rows per call.

## Test

```bash
make bitstream && make host CXX="g++ -include climits" XRT_ROOT=/usr   # bitstream: see ../README.md
./run.exe --op stem|dw [--rows 3500]                                       # random mel / activations and weights
./run.exe --op stem|dw --model <model.safetensors> --mel <goldens/fl35/mel.npy>   # the checkpoint on a clip
```

PASSED: within 0.2 % relative L2 of the host reference (the engine's code), every value written, two runs
bit-identical. Passes at 1, 2, 3, 5, 31, 33, 600, 3500 mel rows and 1, 2, 3, 17, 150, 875 rows of the second stage.
Ryzen AI 7 PRO 350 (Krackan), the 35 s clip (3500 frames) with the checkpoint's weights:

| operation | time | vs host reference |
|---|---|---|
| `STEM` 3500 x 128 -> 875 x 32 x 256 | 12.2 ms | 99.5 % bit-exact, rel L2 3.0e-4 |
| `DW` 875 x 32 x 256 -> 438 x 16 x 256 | 2.5 ms | 99.6 % bit-exact, rel L2 3.4e-4 |

`STEM` is 28.7 M sigmoids (the stem's SiLU on 1750 x 64 x 256 values) and they are its time: about 10 ns per value and
core. With the three GEMMs and rowops' SiLU the subsampler is about 19 ms on the NPU, where the host takes 20-23 ms.
