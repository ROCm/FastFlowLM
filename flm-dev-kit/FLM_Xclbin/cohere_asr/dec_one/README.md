<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# dec_one: the decoder's two kernels side by side

`dec_one.xclbin` has `../gemm_bf16` (the products) on the array columns 0-3 and `../dec_rows` (norms, residuals, QK
norm + RoPE, attention, SwiGLU, argmax) on the columns 4-7, in one design. A decoding step alternates products and row
operations 50 times. As two apps of a launchlib package (`../dec_chain/build_package.sh`) each alternation is a
control-packet switch of about 0.12 ms, 5.8 ms per step. Here both are loaded and a call drives its own columns only.

| file | |
|---|---|
| `iron/dec_one_aie.py` | the design: both units' `iron/*_tile.py` unchanged, gemm with `total_cols = 4`, dec_rows on 4 columns |
| `gen_gemm4_seq.py` | the engine's `npu/cohere_asr_gemm4_bf16_seq.hpp` from `../gemm_bf16/host/seq_gen.hpp`: `COLUMNS = 4`, an N block is 512 columns. The packed weights are the same as for 8 columns (a chunk's index is `n / 128`) |
| `build.sh` | `build/xclbins/dec_one.xclbin`, also as `cohere_dec.xclbin` with a `cohere_dec.switches` that holds no switch (what `cohere_asr_dec_chain` takes), `rtp_addresses.txt` |

`../dec_rows/host/seq_gen.hpp` takes the columns as `call_t::columns` / `first_column` (4, 4). The attention handles 2
slots per column, so a call takes 8 slots here.

## What a step costs

The per-call times of a step (a standalone bench of the decoder step, not part of this kit), B = 16, in ms:

| | two apps, 8 + 8 columns | dec_one, 4 strips | dec_one, 1 strip |
|---|---|---|---|
| 26 products | 8.3 | 11.8 | 5.3 |
| 50 switches | 5.8 | 0 | 0 |
| 26 row calls | 0.84 | 0.72 | 0.80 |

* **Strips.** A gemm_bf16 round is 256 rows, 4 strips of 16 per core. A batch of at most 16 rows needs one strip in
  one core row: `gemm_bf16`'s RTP[3] bits 1-2 (`call_t::strips`) make a core compute only the first strips; the host
  sends x for those only. The products then run at the stream limit of their columns: 83 MB of block-float weights per
  step through 4 columns at 4 GB/s each is 5.2 ms. That is the floor of this design at any number of slots.
* **Attention.** A column streams a slot's keys, then its values (438 x 1024 bf16 each for a 35 s chunk: 1.8 MB, 0.45 ms
  at 4 GB/s), its two slots one after the other. With 4 columns, 16 busy slots of 438 rows cost 1.8 ms per layer and
  attention (twice what 8 columns took). Slots that are not busy read 2 rows.
* More product columns (5 + 3, 6 + 2) would trade product time against attention time: 6 columns give 3.5 ms of
  products and half the attention rate. 4 + 4 is the balance for 1 to 16 busy slots.

Through the engine class: `cohere_asr_dec_chain`, tested by `FLM_DLL/detail/cohere_asr_npu/test/dec_chain_test`.

## Two weight streams, one parameter stream, host-programmed y (the default build)

`iron/dec_one_aie.py` (argument `single`: the first design, as above) also

* gives every product column two weight streams (`gemm_bf16`'s `call_t::dual`): the lo halves of a chunk on the shim's
  MM2S 0, the hi halves on MM2S 1 into the memtile's S2MM 5, a ring per half. x comes from MM2S 1 of the shim 5,
  broadcast to the 16 product cores, so every core row would compute the same rows;
* has the row operations' four columns share one parameter stream (shim 4's MM2S 1, `dec_rows_memtile(shared = ...)`,
  `call_t::shared_params`), which frees the shim channel x needs;
* leaves the memtiles' y-out descriptors to the host (`gemm_memtile(y_host = True)`, `call_t::y_host`): a block returns
  the 16 x strips rows of the first core row instead of 256 per column, and the core rows 1-3 only drain their x and
  weight buffers (RTP[3] bit 3). Up to 64 rows (4 strips).

Products per step (B = 4, `dec_chain --bench`): 5.3 ms single, 4.6 ms dual (about 5.2 GB/s of weights per column), 4.0-4.1
ms with the y cut. A 512-column block of K = 1024 takes about 23 us (18 us would be 8 GB/s per column), and a run costs
about 35-40 us before its first byte; 60 runs make a step.

`cohere_asr_dec_chain`, FLEURS fr, 3 rounds alternated with the build of 44d7febc (dual, static y), median ms per step:
1 slot 5.19 -> 4.59, 4 slots 5.60 -> 5.14, 16 slots 9.08 -> 8.27 (0.69 ms per token), 48 slots 15.4 -> 13.8; 3 chunks of
35 s in 16 slots about 6.1 -> 5.5. Ids on the goldens at 1, 3, 8, 16, 20, 33, 48, 64 slots; FLEURS words unchanged.

## Fewer runs per step

`gen_gemm` / `gen_seq` take `first` / `finish` (several calls in one sequence) and `call_t::arg_*` (which run argument
is which buffer). `cohere_asr_dec_chain` keeps what the calls pass to each other in one buffer and all weights in
another, so a step is 17 runs instead of 60: per layer [o, residual + norm, cross q, its norm] and [o, residual + norm,
gate | up, SwiGLU, down, residual + norm, the next layer's q | k | v and QK norm, or the LM head and argmax] around the
two attentions, whose sequences depend on the window and the busy slots. FLEURS, 3 rounds alternated with 2c61cca6,
median ms per step: 1 slot 5.02 -> 4.25, 4 slots 5.33 -> 4.64, 16 slots 8.32 -> 8.01, 48 slots 13.97 -> 13.69 (the
rounds varied by about 1 ms). Ids on the goldens at 1, 3, 8, 16, 20, 33, 48, 64 slots; FLEURS words unchanged.
