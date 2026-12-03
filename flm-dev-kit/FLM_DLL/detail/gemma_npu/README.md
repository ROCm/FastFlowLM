<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# gemma_npu engine notes

Serves gemma3:4b, medgemma:4b, medgemma1.5:4b and translategemma:4b (registered as `"gemma3"`). All four have
the same text shape (D 2560, 34 layers, vocab 262,208).

## Result (all steps below together)

gemma3:4b, Strix Halo, Performance mode, `forward()` median of 3 alternating rounds of 128 tokens, before this
work -> now: 1K 57.38 -> 50.13 ms/token (17.4 -> 19.9 tok/s, +14.5%), 4K 59.17 -> 50.81 ms/token (16.9 -> 19.7
tok/s, +16.5%). The sections below give each step's own gain; later steps were measured on top of earlier ones.

CI dev-kit bench (Build and Test run 45301001729, `flm bench`, decode tok/s at 1k / 2k / 4k / 8k; prefill is
unchanged): gemma3:4b (Strix) 20.1 / 19.8 / 19.9 / 19.6; medgemma:4b 20.6 / 20.5 / 20.2 / 19.9;
medgemma1.5:4b 19.9 / 19.9 / 19.7 / 19.4; translategemma:4b 23.6 / 23.5 / 23.2 / 23.0 (each on its own runner
machine, so compare within a model only).

## Decode: lm_head inside the layer xclbin (2026-11-23)

Decode runs on one xclbin, `layer_lm.xclbin` (kernel folder `FLM_Xclbin/Gemma3/gemma_npu_lm_bin`, see its
README for the kernel side). Before, lm_head was its own `lm_head.xclbin` in a second hw_context, so every token
switched contexts twice (~2.4 ms into the layers, ~2.7 ms into lm_head on Strix Halo).

How a token runs now (`forward()`), same order as before:
1. the 34 layer runs as one runlist; wait;
2. host final RMS norm of x (unchanged: `_rms_norm`, so the logits keep their bits);
3. `lm_head_run.start()`: a second `npu_app` on the same xclbin, sequence `gen_lm_head_in_layer_seq()`, made once
   at load (it does not depend on the context length);
4. `set_context_length(L + 1)` rebuilds the next token's 34 runs (~4.8 ms of host work) while lm_head runs;
5. wait, read the logits.

Step 4 must stay between start and wait: lm_head (~9.8 ms) is what hides the rebuild. Appending lm_head to the
layer runlist instead would put the rebuild back on the critical path.

lm_head run arguments (5, the layer kernel's slots): 0 `x`, 1 `lm_head_weights`, 2 `lm_head_norm` (a copy of
`model.norm.weight`; the rms core takes one weight buffer even in pass-through mode), 3 `lm_head_unused`,
4 `logits`.
- `lm_head_weights` = `lm_head.weight` through `reorder_cpy(..., 2)`, the layer weights' layout (the old
  `lm_head.xclbin` used `reorder_cpy(..., 4)`).
- `logits` has `get_lm_head_in_layer_rows()` = 263,680 rows (vocab padded to whole rounds of D = 2560);
  `logits_valid` is the first 262,208. The padding rows of the weights stay zero.
- The proj cores get mode 0 and the rms core mode 2 (copy x, no norm); the layer runs write mode 1. Both are
  RTPs behind lock 6 that every sequence releases.

The old 32-core lm_head sequence lives on only in the kernel test (`host/test_lm_head.cpp`), as its reference.

### Check against the old engine (2026-11-23, Strix Halo, Performance mode)

Engine-level A/B (gemma3:4b): the engine at 995203ba (layer.xclbin + lm_head.xclbin) vs this one
(layer_lm.xclbin), same kernels otherwise, same prompts (stage0 Darwin text, 1,024 and 4,096 tokens), greedy:
- logits byte-identical at every step: 1,001 steps at 1K (prefill's last row + 1,000 decode tokens), 257 at 4K;
  same tokens; the 1K reply ends (end of turn) at token 654.
- `forward()` median over 3 alternating rounds of 128 tokens: 1K 57.38 -> 54.54 ms (-2.84 ms, +5.2%),
  4K 59.17 -> 56.40 ms (-2.77 ms, +4.9%).

The gain is less than the 5.1 ms of the two switches because lm_head in the layer design takes ~9.8 ms instead
of ~7.6 ms (the layer design's weight flow reads ~44 GB/s; see the kernel README).

## Sliding ring read order (2026-11-23)

A sliding layer keeps its last 1,024 K/V rows in a ring (row = position % 1024). Past 1,024 tokens the decode layer
now reads the ring in whole 16-row chunks, starting at the chunk after the one holding the newest row
(`ring_split` in `_move_kv_cache`), instead of oldest-first from `L % 1024`. The attention cores take keys in groups
of 16, so each group is now one ring chunk. That lets a later bfp16 copy of the cache be packed once per chunk.

Same keys, same mask (all 1,024 valid), different grouping, so past 1,024 tokens the bf16 online softmax rounds
differently. Up to 1,024 tokens, and whenever `L % 16 == 0`, the read is exactly as before.

Measured (gemma3:4b, Strix Halo; engine harness, step-2 engine vs this one, same kernels):
- 510-token prompt + 514 tokens (context <= 1,024): logits byte-identical at all 515 steps.
- 1K / 4K prompt, 256 forced tokens (same context at every step), three orders compared pairwise (old
  oldest-first, this one, and "always from row 0"): every pair differs alike, median cos 0.99984-0.99987, 5th
  percentile 0.99945-0.99963, top-1 the same at 95-99% of steps, KL median 5-10e-4. So the old order is not more
  accurate; the decode attention's bf16 running max and corrections are this sensitive to grouping.

## bfp16 KV cache (2026-11-23)

The decode layer (`layer_lm.xclbin`, kernel README "bfp16 KV") reads every finished 16-row chunk of K and V from a
bfp16 copy (44% fewer bytes) and only the chunk with the newest row as bf16. The bf16 cache stays the source of
truth: prefill, `get_k_cache` / `get_v_cache` and the state functions read and write it as before.

Where the copy lives: behind the 4 bf16 regions in the same kv buffer (arg 4 of the layer run; no new argument):
per stream (K01, K23, V01, V23) one 9,216 B unit per chunk (`gemma_npu_sequence::get_kv_bfp16_offset`; stream 4 =
the buffer's total size). Global layers: `MAX_L / 16` units per stream (+56% on top of the bf16 rows), sliding
layers: 64. `kv_bf16_elems(layer)` is the bf16 part; every sync or copy that only concerns the rows uses it, so
states, checkpoints and prefill syncs do not grow.

Who packs, when (`_kv_bfp16_ensure`, called by `set_context_length`, so before every layer run list):
- the chunk that will get the next row is marked stale (the array reads it as bf16 and writes the row);
- every other chunk the next run reads packed and that is stale is packed now: its rows are pulled from the device
  (exact ranged syncs), packed on the host (`gemma_bfp16_pack.hpp`, OpenMP over chunks) and pushed back.
- In decode `set_context_length` runs under the lm_head run, so the packing (one chunk per layer every 16 tokens)
  is hidden. After a prefill, a restore or a state write, the first run packs everything stale at once.

What makes chunks stale (`kv_packed_valid`): prefill rows written on the host (`_kv_bfp16_invalidate_positions`),
`clear_context`, `write_state`, `write_state_kv` (all chunks), `restore` (the sliding rings; global rows below the
checkpoint did not change, and a chunk above it is the newest chunk, so stale, before it is read packed again),
`update_max_length` (new global buffers). `checkpoint`, `read_state`, `new_state` only read.

Checked against the 3a engine (eded76ee: bf16 cache, same ring order, its bf16 kernel), gemma3:4b, Strix Halo,
Performance mode; one process runs six scenarios, each after `clear_context`: logits and tokens byte-identical in
all of them:
- 510-token prompt + 514 tokens (context <= 1,024); 1K and 4K prompts + 256 tokens;
- 1K prompt, 40 tokens, a second 300-token prefill, 60 tokens;
- 600-token prompt, `checkpoint`, 40 tokens, `restore`, 40 tokens;
- 700-token prompt, `read_state`, 30 tokens, another request, `write_state`, 30 tokens (replays exactly).

Decode (`forward()`), median of 3 alternating rounds of 128 tokens: 1K 54.60 -> 53.75 ms (-0.85 ms, +1.6%), 4K 56.39
-> 55.20 ms (-1.19 ms, +2.2%). Prefill time unchanged (1K 1.65 / 1.61 s, 4K 4.90 / 4.86 s, one run each, including
the packing of the whole prompt).

`restore` and a bit-for-bit replay (fixed 2026-11-23): `restore` puts back only the sliding rings, so the global
rows above the checkpoint kept what was decoded after it. The attention takes the softmax max over all 16 lanes of
the newest chunk without a mask, so those rows changed the rounding (cos 0.99983 at the first step, greedy tokens
differed from step 9; the same before this engine). `restore` now zeroes them as `write_state` does
(`kv_rows_zero` up to `dirty_rows`) and marks their chunks stale: the decode after `restore` is byte-identical to
the one after `checkpoint` (40 / 40 steps); the other five scenarios are unchanged.

## lm_head without the per-round stall (2026-11-23)

The rms core now sends the next round's x before collecting the current logits (kernel README "Weight streaming
probes"): lm_head in the layer design 9.84 -> 7.81 ms. Engine, same code, old vs new `layer_lm.xclbin`: logits
byte-identical in the six scenarios above; decode, median of 3 alternating rounds of 128 tokens: 1K 53.74 -> 51.61
ms, 4K 55.19 -> 53.06 ms (-2.13 ms, +4%). Since before lm_head moved into the layer xclbin: 1K 57.38 -> 51.61 ms
(+11.2%), 4K 59.17 -> 53.06 ms (+11.5%).

## Sized syncs in decode (2026-11-23)

Every BO is padded to 1 MB (`buffer.hpp`), and a plain `sync_*_device()` flushes the whole BO. Decode used it for x
(5 KB of data), the logits (527 KB) and the 34 rope tables (only the first DH = 256 values change a token), so each
token flushed ~38 MB of cache lines. `forward`, `get_logits` and `_set_rope_rms_weights` now use the sized
`sync_*_device(elems)` (which also has the fence ranged syncs need), sized to what the host writes or reads; the
whole-buffer syncs at load and in prefill are unchanged. Engine at 454442f7 vs this one, same `layer_lm.xclbin`,
Strix Halo, Performance mode: logits and tokens byte-identical in the six scenarios above; decode, median of 3
alternating rounds of 128 tokens: 1K 50.15 -> 50.13 ms, 4K 50.86 -> 50.81 ms. Small because the rope syncs run
while lm_head runs (hidden); it matters once that rebuild is no longer hidden.

## Prefill host fixes, bit-identical (P1, 2026-11-30)

Measured first (XRT call timing of every run, sync and host gap): at MAX_L 65536 (`flm serve`'s default for these
models) a short prompt spent ~160 ms syncing whole MAX_L-sized buffers, and the host math ran on one thread. What
changed in `_prefill_with_mm` and around it:

- **Prefill buffers kept** (`prefill_kept`, `PREFILL_KEEP_ROWS` = 1024 padded rows, ~82 MB at most): made once and
  grown when a prompt needs more rows; longer prompts still allocate per call, as before. HRX keeps none (its
  ranged syncs flush the whole buffer, so a kept 1024-row buffer would sync more than today).
- **Padding rows**: a kept buffer still holds the last prompt, so each call zeroes the rows of `x` and `hid` that
  nothing writes (`[0, L_offset)` and past the prompt), as a new buffer would be. Only these two are read by the
  array without being written first in the same call. Each output row of a GEMM or of the attention depends only on
  its own input row, so padding rows cannot reach the prompt's rows anyway; the zeroing keeps every byte as before.
- **Syncs by rows**: every host <-> device sync of an activation covers only the prompt's rows
  (`sync_rows_to` / `sync_rows_from`, on `buffer.hpp`'s ranged syncs). Rule kept: every host write is flushed before
  the array touches that buffer again (an unflushed host cache line can be evicted later, over what the array
  wrote there). Rows are 2-20 KB, multiples of the 64-byte line, so a prompt row and a padding row never
  share a line.
- **Sliding scratch** (`sliding_temp_cache`, MAX_L rows): no read-back (only the host writes it), and only rows
  `[in_memory, L_end)` of its 4 regions are flushed; the rest of the window is still zero from `_zero_temp_cache`,
  which now zeroes only the rows prefills wrote (`temp_rows_lo` / `temp_rows_hi`; the whole buffer only when
  `temp_dirty`, i.e. never zeroed). Was 2 x 256 MB per sliding layer.
- **Sliding ring fill**: reads back only the ring rows of positions `[in_memory, L_begin)` and flushes only the rows
  it wrote (`_ring_positions_sync`: one row range, or two when the positions wrap). Was the whole 4 MB ring both ways
  per sliding layer, ~3.4 ms per 128-token prompt on Krackan.
- **Global K/V fill**: only rows `[L_begin, L_end)` of the 4 regions are synced (was the whole bf16 region, 256 MB,
  both ways); `dirty_rows` now also grows here, so a prefill that fails half-way still gets its rows cleared.
- **clear_context**: global layers zero only rows below `dirty_rows + 1` and the packed units below
  `packed_rows_hw` (the highest chunk `_kv_bfp16_ensure` packed); every other byte is still zero. The first call
  (from `load_weights`) still zeroes everything (`kv_never_cleared`), since nothing zeroed the new buffers on the
  host. 63-73 ms -> 8-14 ms. Sliding rings (K9b) the same way: the ring rows below `min(dirty_rows + 1, 1024)` and
  the packed chunks below `ring_packed_chunks_hw`; whole rings only after `restore` (it copies whole rings back,
  `rings_restored`). clear_context 8.3 -> 3.2 ms per fresh prompt on Krackan.
- **Sequences cached**: the 7 mm sequences are rebuilt only when the padded length changes, the 2 attention
  sequences only when the chunk range or MAX_L changes (`_prefill_sequences`).
- **Removed**: the 50 MB `dequanted_gate_weights` read-back per layer (nothing on the host reads it), the second
  flush of `buffer_q` after the v run (nothing wrote it since), and the read-back of `buffer_attn_out` (the host
  never reads it). The `buffer_o` from + to pair before the down run became one flush of the prompt's rows: the
  in-place post-attention norm writes `buffer_o`, and those lines must reach memory before the down run writes it.
- **OpenMP over rows, 4 threads** (`TOTAL_OPENMP_THREAD`, the same cap the vision code uses): norms, RoPE, residual
  adds, GLU (now only over the prompt's rows, was all padded rows), and the K/V copies. Each row runs the same code
  as before, so results do not change. In the sliding fill, the ring keeps only the last `SLIDING_WINDOW` new rows,
  so only those are copied into it (the old in-order loop overwrote earlier ones; with threads the order would race).
  `_kv_bfp16_ensure` is capped at 4 threads too.
- Found while measuring: these host loops are limited by memory speed, not by threads. GLU at 4K moves 240 MB a
  layer and runs at ~57 GB/s on 4 threads (was ~32 GB/s on one), so 4 threads give ~1.8x, not 4x. Moving GLU into
  the GEMM run (plan step P6) removes it and its 3 syncs.

Check against the engine before this change (98cbc6e1), same xclbins, MAX_L 65536, Strix Halo, Performance mode:
logits and tokens byte-identical at 15 / 256 / 1024 / 4096 tokens (3 prefills in one process + 100 decode steps),
and in 8 scenarios: the six above plus prompts of changing length from a clear context (4K, 15, 1K, 256, 15, 512,
4K, 15: kept buffers grow, are reused smaller, are skipped past the cap) and one conversation of 7 continued
prefills (padding rows on both sides, chunk offsets, scratch zeroed by rows). No new data or unique symbols in
`libgemma_npu.so` (`nm -D`). Prefill time, median of 3 alternating rounds (each the median of prefills 2-4 of 5 in
one process):

| prompt tokens | before | after | gain |
|---|---|---|---|
| 15 | 894 ms | 695 ms | -199 ms (22%) |
| 256 | 930 ms | 731 ms | -199 ms (21%) |
| 1024 | 1664 ms | 1422 ms | -242 ms (15%) |
| 4096 | 4966 ms | 4333 ms | -633 ms (13%) |

What is left at 256 tokens (730 ms): 137 context switches (~335 ms), dequant (131 ms of kernel), the mm runs
(~212 ms), host math ~25 ms. At 4K: mm ~2.9 s, host math ~400 ms, activation syncs ~195 ms, the 1024-row cap
(allocation + free ~77 ms).

## Prefill on the block-float kernel (P2, 2026-11-30)

`_prefill_with_bfp` runs q, k, v, o, up, gate (GELU on the core) and down on `FLM_Xclbin/Gemma3/dequant_mm_bfp16`, which reads the
layer's packed Q4_1 weights directly and multiplies native block float (bfp16ebs8). The dequant runs, the 190 MB of bf16
weights they wrote every layer, and their two context switches a layer are gone. Code: `gemma_bfp_gemm.hpp` (packer, control
sequence, check helper) and `_prefill_with_bfp` / `_bfp_setup` / `_bfp_buffers` / `_bfp_check` in `gemma_npu.cpp`.

**Path choice, at load only.** The engine uses this path when both `dequant_mm_bfp.xclbin` (128 batch rows per core row, 512
rows a pass) and `dequant_mm_bfp_m64.xclbin` (64, 256 rows a pass) are in the model's xclbin folder (`dequant_mm_bfp_m32.xclbin`,
32 rows and 128 a pass, is used when present: "Which build" below) and
`FLM_GEMMA3_PREFILL_BFP` is not `0`; otherwise it keeps the dequant + mm path (`_prefill_with_mm`, unchanged). On the new path
`dequant.xclbin` and `mm.xclbin` are not registered and the bf16 weight buffers are not allocated. There is no fallback at run
time (as for decode). The off switch gives logits and tokens byte-identical to the engine before this change.

**A layer:** pre-attention norm -> pack x -> q, k, v (k and v overlap RoPE as before) -> K/V fill, attention (`attn.xclbin`,
unchanged) -> read back and pack the attention output -> o -> post-attention norm, residual, pre-MLP norm -> pack x -> up,
gate -> gate * up packed in one pass -> down -> post-MLP norm, residual. Two context switches a layer remain (into and out of
`attn.xclbin`), plus one into `layer_lm.xclbin` for the logits.

**Packing** (`pack_tiles`): the host writes X in the tile order the cores read (blocks of m rows, see the kernel README), each
block of 8 values on the grid of its largest exponent, **rounded half to even**; a block whose largest value rounds up to 128
takes the next exponent. AVX-512 BW on 16-bit lanes, 4 threads, no VBMI (the 9-byte blocks are written with small stores, so
MSVC builds it too). Rows outside the prompt become zero blocks, so the padding rows of every output are zero. The GLU
product is formed in fp32, rounded half to even to bf16 and packed in the same pass, so `hid` and its syncs are gone (the
dequant + mm path truncates this product). The test host's packer in the kernel folder is the same arithmetic, and with
it the NPU output matches the block-float model to cos 1.000000.

**Weights**: the matrices sit in the layer buffer in `load_weights`' order (`w_off_*`); `reorder_cpy` interleaves pairs of
32-row blocks, which is the layout the kernel reads; up and gate alternate in 512-row bands, so their sequences step two
bands at a time. RTP addresses per build are in `VARIANT_M128` / `VARIANT_M64` / `VARIANT_M32` (and in `rtp_addresses.lock.txt`).

**Which build**: 128-row passes (`dequant_mm_bfp_m32.xclbin`, 32 rows per core row) when the prompt's rows in the padded
buffers end at row 128 or before (`row_end <= 128`, a second turn included); 256-row passes when the padded length is 256 or
768 (a 512-row pass would compute 256 empty rows); else 512-row passes (more rows share each dequantized tile). Kernel time
of one layer: 3.80 ms at 256 rows (64-row build) vs 6.05 ms padded to 512 (128-row build).

The 128-row build is optional: without its file the choice is the one above without that rule (the other two files decide
the path). With it, only the projections run on 128 rows; the prompt is still padded to 256 for attention (`L_MIN`), so the
prefill buffers are sized by max(R, L_padded): the attention kernel reads L_padded rows of q. Rows 128-255 of q then hold
old data instead of zeros; that is safe because every attention query row is independent and only the prompt's rows are
used (the K/V scratch rows past the prompt are zero from `_zero_temp_cache`). Rows are independent in the GEMM too, so the
prompt's rows are byte-identical to the 256-row build's.

**Accuracy check**: `FLM_GEMMA3_BFP_CHECK=1` compares 4 prompt rows of every projection with fp32 on the host (the bf16
input as given, the Q4_1 weights dequantized exactly) and prints min / mean cos and the largest mean(err) / mean(|err|) per
projection at the end of each prefill; `=2` prints every call. Debug only (slow); off by default.

### Results (Strix Halo, Performance mode, MAX_L 65536)

Prefill time, median of 3 alternating rounds (each the median of prefills 2-4 of 5 in one process), against the engine of
P1 (above) and the measurement before both (98cbc6e1):

| prompt tokens | 98cbc6e1 | P1 | this | gain over P1 |
|---|---|---|---|---|
| 15 | 922 ms | 700 ms | **354 ms** | -49% |
| 255 | 940 ms | 735 ms | **387 ms** | -47% |
| 510 | - | 955 ms | **528 ms** | -45% |
| 768 (the 1K prompt cut) | - | 1191 ms | **743 ms** | -38% |
| 1024 | 1711 ms | 1422 ms | **854 ms** | -40% |
| 4096 | 4959 ms | 4334 ms | **2965 ms** | -32% |

Where the 387 ms of a 255-token prompt go now: kernels ~150 ms (projections 134, attention 8, lm_head 8), the attention
switches ~172 ms (2 x 34 x ~2.5 ms), host ~40 ms (norms + packing 31, RoPE 4, K/V fill 3), syncs 18 ms. Host attention for
short prompts (plan step P3) would remove the switches.

Accuracy, three levels:
1. Per call, real activations (`FLM_GEMMA3_BFP_CHECK=1`, 255 / 1024 / 4096-token prompts, all 34 layers): cos vs fp32 at
   least 0.99993 (q, k), 0.99964 (v), 0.99995 (o), 0.99991 (up), 0.99995 (down); mean(err) / mean(|err|) at most 0.06. Gate
   (GELU on the core) has cos >= 0.99973 with a one-sided error (ratio ~0.7): the matmul is unbiased (up, the same
   product without GELU, is at 0.02), so it is the core's tanh / bf16 GELU. The dequant + mm path's GELU is
   x sigmoid(1.702 x), whose own error against the tanh GELU is ~40 times larger (CPU estimate: mean |err| 7.3e-3 vs 1.6e-4).
2. Chained, against the P1 engine, with the new engine decoding the old engine's greedy tokens (teacher forcing, 101 steps):

   | prompt | top-1 same | mean KL(old, new) | centered cos mean | top-1 of the prefill row |
   |---|---|---|---|---|
   | 15 | 94.1% | 0.028 | 0.9949 | same |
   | 255 | 97.0% | 0.028 | 0.9911 | same |
   | 510 | 96.0% | 0.036 | 0.9929 | same |
   | 768 | 96.0% | 0.015 | 0.9936 | same |
   | 1024 | 92.1% | 0.040 | 0.9916 | same |
   | 4096 | 98.0% | 0.048 | 0.9951 | same |

   The two paths differ in every rounding (bfp16 vs emulated mmul, round half to even vs floor in the dequant, tanh vs sigmoid
   GELU), so this is a distance between them, not an error of one; level 1 is the comparison with fp32.
3. Greedy text: both engines write fluent, on-topic text; the 1024-token summary is word for word the same for its first
   ~50 tokens, the shorter prompts take different but equally coherent wording from the first sentences on. The eight
   scenarios (continued prefills, checkpoint / restore, read / write_state, prompt lengths changing across both builds) all
   run; within the new engine, every prompt of the changing-length scenario gives the same logits byte for byte as the same
   prompt in a fresh process, and three prefills in one process are byte-identical.

Not run locally: `npu_test` (the product test jobs run it for the four models on the staged package), the HRX and Windows
builds.

## Host attention for short prompts (P3, 2026-11-30; on by default since 2026-12-01)

`FLM_GEMMA3_HOST_ATTN=<limit>` makes `_prefill_with_bfp` compute the attention on the host for a prompt whose attention work
(keys seen, summed over its rows: `rows x L_begin + rows (rows + 1) / 2`) is at most `<limit>`. Then no layer switches into
`attn.xclbin` and back (2 x 34 switches of ~2.5 ms), and the prefill has two switches in all (into the block-float kernel, into
`layer_lm.xclbin` for the logits). Nothing is kept on the NPU. `0`: the attention stays on the NPU, byte-identical to the
engine before this change. Unset: the default limit `90000` (below).

`gemma_host_attention.hpp`: for each K/V head and each block of 8 prompt rows, the 16 query vectors (8 rows x the 2 query heads
of the K/V head, pre-scaled by 1/sqrt(query_pre_attn_scalar) = 1/16) are scored against a transposed fp32 copy of the keys,
16 keys a step (one key load feeds 16 FMAs), then the causal mask plus the 1024-token window per token (`p - j < 1024`, as the
decode ring), softmax with a vectorized exp (degree-6 series of 2^f, ~1e-7 relative), P.V, and the output rounded half to even
to bf16. 4 threads. Global layers read the K/V cache rows (rows before the prompt are read back from the device first);
sliding layers read the linear window the fill builds in `sliding_temp_cache` (the ring may already hold the prompt's own
rows), whose device sync is then skipped. The output goes to a host-only buffer (`attn_host`): written into the BO the NPU
attention writes, unflushed lines could land over a later NPU output.

Break-even, measured (prefill ms, Strix Halo, Performance; host always vs never):

| prompt | host attention | NPU attention | work |
|---|---|---|---|
| 15 | 173 | 356 | 120 |
| 127 | 195 | 380 | 8,128 |
| 255 | 223 | 377 | 32,640 |
| 510 | 473 | 514 | 130,305 |
| 768 | 693 | 739 | 295,296 |
| 1024 | 1006 | 869 | 524,800 |
| 127 after a 1024-token context | 317 | 396 | 138,176 |
| 255 after a 1024-token context | 428 | 405 | 293,760 |

so `250000` is the limit to use. With it, median of 3 alternating rounds against the engine without host attention: 15 tokens
352 -> 173 ms, 127 -> 194, 255 -> 225, 510 -> 401; 768 and 1024 unchanged (above the limit, byte-identical).

Accuracy:
1. Host vs fp64 on the same inputs (`FLM_GEMMA3_BFP_CHECK=1`, 4 rows x 8 heads x 34 layers): cos >= 0.999998.
2. The NPU attention kernel (`generic_prefill_attention`, DH 256, GQA 1:2) on the same inputs, against exact attention: cos
   0.9985-0.9997 in most layers but 0.72-0.94 in layers 9, 11, 12, 13, 15, 18, 21, 23, 26, 28, 29, with a one-sided error
   (mean err / mean |err| ~ -0.8). At prompt row 0, which has one key so the answer is exactly V[0], it returns vectors 2-5
   times longer than V[0] at cos 0.34-0.64 in layers 9 and 11. Its mmuls run bf16 through bfp16 emulation
   (`AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`, floor rounding): an attention whose Q.K and P.V operands are put on bfp16
   blocks of 8 along the reduction (floor) matches the NPU output better than exact attention in every layer (layer 11:
   0.874 vs 0.718, layer 29: 0.991 vs 0.915). So the kernel's deviation is block-float rounding (a small value, such as the
   first token's V, sharing a block with large ones), not different semantics; the rest is its bf16 exp and rescale steps.
3. Against the engine without host attention, teacher forcing, 101 steps: top-1 same 86-91% (15 / 127 / 255 tokens), 84%
   (510), mean KL 0.08-0.23 nats; the prefill row's top-1 is the same.
4. **Open question.** Mean negative log-likelihood of the true continuation of book text (Darwin, three passages; BOS + text,
   no chat template) is *higher* with host attention in every case: decoding 100 forced tokens after prefixes of 128 / 256 /
   512 tokens, +0.01 to +0.25 nats against the NPU attention (9 of 9); scoring 50 tokens by fresh prefills only (no decode),
   3.02 vs 2.82, 3.02 vs 2.93, 3.28 vs 3.23 nats. More accurate projections (P2 against P1) lowered the same score, so
   this is not noise. Which of the two is closer to the model needs a reference outside this engine (the original weights
   on a CPU, or llama.cpp with a GGUF of the same model, on the same text); until then the default stays off.
   Answered 2026-12-01: against the original model in fp32 on a CPU, host attention is the closer one at every prompt
   length tried, so it is now on by default.

Default limit `90000` (2026-12-01): fresh prompts up to 423 tokens. It is the break-even on the slowest target CPU (Ryzen AI 5
340, Krackan) with a small margin; faster CPUs (the Strix Halo table above) break even later, so they lose nothing. The work
form fits follow-up turns too (`rows x L_begin` counts the cached keys every new row reads). After a long context it counts
more keys than the sliding layers read (at most 1024 per row), so there it leans toward the NPU.

## Kept prefill runs (2026-12-01)

`_prefill_with_bfp` starts 7 projections (and, with NPU attention, 1 attention run) per layer. Each new `xrt::run` copies the
app's instruction stream into its own buffer object (16-80 KB: create, map, copy, unmap, close). Now `_prefill_run` keeps one
run per (app, layer) in `kept_runs` and starts it again. A kept run is made again when the app's sequence version changed (a
new row count or attention range) or any bound buffer is a different object. The cache holds copies of the bound `xrt::bo`
handles, so a compared buffer can never be a freed one whose address was reused. It is cleared when the kept prefill buffers
grow and in `update_max_length` (new K/V caches), so it never keeps old large buffers alive. Prompts whose buffers are not the
kept ones (more than `PREFILL_KEEP_ROWS` padded rows) and HRX builds (an HRX run is only a handle and a binding list, and its
prefill buffers are new every prompt) still make a new run per call.

## Decode runlist built when needed (2026-12-01)

The decode program depends on the context length, so `set_context_length` used to rebuild the 34-run decode runlist each time
(34 new runs, and the two layer programs). Before the first token of a prompt that happened twice: in `clear_context` /
`write_state` / `restore` (a runlist the prefill then threw away) and after the prefill's logits. Now `set_context_length` only
empties `layers_run` (as before, so the old runs and their buffers are released at the same moment) and sets
`layers_run_stale`; `_build_layers_run` fills it. The two users of the runlist build it right before `execute()`: `forward()`
and `_prefill_with_mv`. `forward()` and the end of the prefill (`_prefill_logits`, both prefill paths) also build it right
after `set_context_length` while the lm_head run is in flight, the order `forward()` already used, so decode is unchanged and
the prefill's rebuild is hidden behind its lm_head.

## Old decode runlist emptied while the next token runs (2026-12-01)

Emptying the decode runlist (`xrt::runlist::reset()`) took ~6 ms on the host per decode token, after lm_head started and
before the next token could start. Most of it is the runlist's own cleanup: keeping copies of the 34 run handles alive did
not make `reset()` cheaper. So there are two runlists, `layers_runs[0]` and `[1]`, made once and used in turn
(`_layers_run()` is the current one). On XRT, `set_context_length` no longer empties the current list: it switches to the
other, empty list and marks the old one retired. `forward()` (and `_prefill_with_mv`) empty the retired list right after
`execute()` of the new one, so the cleanup runs while the NPU computes the layers. The retired list has completed (it was
waited on); its runs point only at buffers that live as long as the engine, except in `update_max_length` (old K/V
caches), which empties it at once. If a second length change comes before any `forward()`, the older retired list is
emptied there, as before. The runlist objects are never copied. HRX builds keep the old order (an HRX run has no buffer).

## Up and gate in one run (2026-12-01)

The MLP's up and gate projections are one run of the block-float kernel (`generate_upgate_sequence`): the RTPs (act = none),
every up pass into argument 0 (`buffer_up`), a wait for every up Y task, the act RTP set to GELU, every gate pass into
argument 3 (`buffer_gate`, the xclbin's fourth buffer slot), a wait for every gate Y task. The cores read `rtp_act` once
per pass, after the last k slab and before the pass's Y. When every up Y has arrived, every core has read its act and waits
for the next pass's weights, which are only sent after the GELU write: the cores are in the same state as between two runs,
and the bytes are the same as with two runs. On HRX `BFP_GATE` has no sequence (its slot is kept for `FLM_GEMMA3_BFP_CHECK`);
on XRT it runs the second half (next section).

## Up and gate in two halves (2026-12-02)

On XRT the up+gate run is split over the channels: `apps[BFP_UP]` computes bands 0-9 (channels [0, 5120)) and
`apps[BFP_GATE]` bands 10-19, each with the sequence above (`generate_upgate_sequence` with a band range). Both runs are
started back to back on the same context (they run in order). While the second runs, the host reads back the rows of up and
gate, packs gate * up of down's k slabs 0-9 and flushes them (`_bfp_mlp_pack`); after it, the same for slabs 10-19. Band j
of up/gate is k slab j of down, and `pack_tiles` writes each slab of each m-row block to its own bytes from its own 512
columns, so packing by halves gives the same bytes as one pack. The second read-back is again over whole rows: while the
array was writing the second half, the cache may have pulled in some of its lines. HRX keeps one run with no host work
during it (`GEMMA3_UPGATE_HALVES`), because HRX syncs whole buffers.

## clear_context work done in the next prefill (2026-12-02)

On XRT `clear_context` no longer zeroes the sliding rings or empties the old decode runlist itself. It marks each sliding
ring (`ring_zero_pending`, with the row count and packed bytes it would have zeroed; a second clear before they are done
zeroes the larger of both ranges, and the rows above both are zero already) and passes `defer_retire` to
`set_context_length(0)` (`retire_pending`). The block-float prefill zeroes ring i while the array computes layer i's q
projection, before that layer's fill, and empties the runlist while the array computes layer 0's down projection. Nothing
reads a ring between `clear_context` and its layer's fill, so every fill sees the same bytes as before. Every other way in
(`forward`, `read_state`, `write_state`, `restore`, `set_context_length`, the mm and decoder prefills, ...) first does what is
left (`_finish_clear`); `_build_layers_run` and any later retire do a pending retire first. HRX builds still do both inside
`clear_context`.

## GLU on the array (FLM_GEMMA3_GLU_NPU, 2026-12-02)

By default (XRT builds; `FLM_GEMMA3_GLU_NPU=0` turns it off; the variable is read once, when the engine loads) the 256- and 128-row builds load
`dequant_mm_bfp_glu_m64.xclbin` / `dequant_mm_bfp_glu_m32.xclbin` instead of `dequant_mm_bfp_m64` / `_m32`, each only when its
file is there. These come from `FLM_Xclbin/Gemma3/dequant_mm_bfp16_glu`: acts 0-2 are the plain kernel's, so q, k, v, o and
down run on the same xclbin (one hw context), with that build's RTP addresses (`VARIANT_M64_GLU`, `VARIANT_M32_GLU`). Act 3
(`generate_glu_sequence`, the kernel README's "GLU pair") writes the bf16 product gelu(gate) * up into `buffer_up`, bit for
bit what the host computed before, so the host reads back only the product and packs it with `pack_tiles<false>`
(`_bfp_mlp_pack` without a gate buffer). The two halves of the previous section stay: `apps[BFP_UP]` runs bands 0-9,
`apps[BFP_GATE]` bands 10-19, and the first half is packed while the second runs. The 512-row build (more than 768 padded
rows), the dequant + mm path and HRX keep the plain kernel; `FLM_GEMMA3_GLU_NPU=0` is the path above.
