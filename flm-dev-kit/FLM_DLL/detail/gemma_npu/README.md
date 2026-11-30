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
- **Global K/V fill**: only rows `[L_begin, L_end)` of the 4 regions are synced (was the whole bf16 region, 256 MB,
  both ways); `dirty_rows` now also grows here, so a prefill that fails half-way still gets its rows cleared.
- **clear_context**: global layers zero only rows below `dirty_rows + 1` and the packed units below
  `packed_rows_hw` (the highest chunk `_kv_bfp16_ensure` packed); every other byte is still zero. The first call
  (from `load_weights`) still zeroes everything (`kv_never_cleared`), since nothing zeroed the new buffers on the
  host. Sliding layers (small rings) are zeroed whole as before. 63-73 ms -> 8-14 ms.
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
