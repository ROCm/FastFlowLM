<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# vision_attn — attention of the vision tower (images only), 12 cores

Note: commit 01b1d046a (2026-11-16) removed `../deprecated/`. A path `../deprecated/X` here is in git history: `git show 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/X`.

Full (not causal) attention of one image: `out = softmax(q k^T / sqrt(HEAD_DIM)) v` for HEADS = 16 heads of
HEAD_DIM = 72 (Qwen3.6-35B-A3B vision tower, `config.toml`). The engine calls it once per vision block
(27 blocks; the Qwen3.6 engine's `qwen3_6_moe_vision.hpp`, not in the dev kit: one app for each (row count, key block
count), the blocks share it); the op has no cap on the rows (see "Size of a call" below).
`NOTES.md` has the numbers, the tries and the audit.

One program: `vision_attn_row` (2026-11-11), the program for each S. The first program `vision_attn` (a unit = 64 q rows
against all key blocks) went to `../deprecated/vision_attn/` on 2026-11-12, now removed (the engine calls only the row program).

`iron/vision_attn_row_design.py` is the only place of the numbers and has the floorplan. It writes
`gen/vision_attn_row_params.hpp`, which the kernel (`kernel/vision_attn_row.cc`) and the host
(`host/vision_attn_seq.hpp`) include. Raw IRON placed style: each buffer, lock (explicit id), flow and DMA BD chain is
written out. The host makes the runtime sequence (`sequence()`, `metadata`); the design's own sequence is empty (or,
with `--trace-size`, the traced call).

## Program vision_attn_row (2026-11-11)

The op in row form (`iron/vision_attn_row_design.py`, `kernel/vision_attn_row.cc`, hand asm leaves in
`kernel/asm_row/` made by `gen_attn_asm.py`, host `namespace vision_attn_row` in `host/vision_attn_seq.hpp`).

```
shim MM2S 0 (K, V^T images of a head, one BD a head, repeated for each round) --> mem S2MM 0 --> FIFO of 16 key-block
                                              buffers --> mem MM2S 0 --> stream port 1 of the 4 cores (broadcast)
shim MM2S 1 (q items of the column, one BD) --> mem S2MM 1 --> mem MM2S 1,2,3,5 --> core r S2MM 0 (2 buffers)
core r MM2S 0 (out of a unit) --> mem S2MM 2..5 --> mem MM2S 4 (cores 0..3 in turn) --> shim S2MM 0 (one BD a head)
```

A round = 4 units of a head (256 q rows), one on each core of a column. The 16 x R / 256 rounds of a call (head order)
are split over the 3 columns in runs of the same length (one uC a column, `rerun`).
A unit = 64 q rows against the key blocks, in passes of 2 to 4 key blocks:

1. `attn_qk`: s = q K^T, 3 MMAC steps, x = q rows from L1, K images from the stream; the 64 x 64 score tile stays in the
   64 accumulators. Head dim 72 is padded to 96: lane 72 = mask (q 1, K 0 or -1e30), lanes 74, 75 = bias (K 1; q has
   BIAS0 and - (the score of key 0 of the row): `pack_block` computes that reference on the host, a dot of 72), so
   every score carries the bias. Lanes 76, 77 of a q row: the rescale count of the row (the host packs 0).
2. `attn_expn`: P = 2^(scale s - 895) as bf16 straight from the accumulators (`vmul.f` of an accumulator half,
   `vexp2.bf16`, `vst`: one half row a cycle), P of the pass in L1.
3. `attn_mm`: y tile = P V^T (x = P from L1, V^T images [64 d][32 keys] from the stream), 2 d tiles (d 0..63; d 64..71
   and a ones lane that gives the softmax sum l); `attn_s` / `attn_merge` add the tile to y in L1 and give the largest
   l of the unit (a running `vmax_lt.fp32` in a free slot).
4. `rescale` (after a pass, if more passes come and a row has l above 2^-56): each row with l >= 2^-87 gets y and l
   times 2^-(10.9 k) (k from the exponent of l) and its bias lane in q goes down by 64 k (exact in bf16).
5. `finalize`: out = y / l as bf16. No transpose.

Host: `vision_attn_row::pack_block` (q, k, v columns of the qkv rows and the rope tables), `sequence(seq, S, R, q, kv, out,
o_row)`, `metadata(S, R, ...)` with `rerun = true`. S = tokens, R = `padded_rows(S)`. Only `key_blocks(S)` key blocks are
streamed (S / 64 rounded up, 2 or more; a pass has 2 to 4 of them). out is `[R][o_row]` as before.

Range (2026-11-12): the softmax has one pass; the scale of a row follows its sum l from pass to pass (`rescale`). The
scores can grow by 2775 log2 units (1923 in the natural-log score) above key 0 over the keys of a call. The limit that
stays: the keys of ONE pass (2 to 4 key blocks) can be at most about 214 log2 units (148 in the natural-log score) above
the sum of the row before that pass (pass 0: 228 above key 0); the P of a pass are bf16 (2^-126 to 2^128). Beyond that
limit a P is infinite: the kernel sets ALL 64 rows of that unit (one head) to NaN, so it is not silent. The test cases
`300s`, `1024s` (scores to 300 log2 units above key 0) and `300a`, `1024a`, `2304a` (the last key the largest, up to
1273 log2 units above key 0) pass with no flag. The old program (`../deprecated/vision_attn`) had no such limit (a row maximum of each block).

Sizes (all in `config.toml`): TUNED for HEADS 16, HEAD_DIM 72. GENERAL: an even HEAD_DIM up to 94 with HEAD_DIM % 64
below 32 (2 to 30, 64 to 94: the softmax sum is in the low half of the last d tile; padded dim = next multiple of 32
above HEAD_DIM + 8; 3 steps use `attn_qk`, more use `attn_mm`; at most 2 d tiles), up to 18 heads
(7 heads with rounds on a column: shim BDs). There is no key for the rows. Tested on hardware: 16 x 72 and 8 x 76. The 4-step QK path (HEAD_DIM 90 to 94) is not tested. The design stops with a message for a
size that it cannot build.

Numbers (HW, 2026-11-12, 1 cold + 100 reruns (20 from 2304 rows), us a call, the old program -> row; the old program was in `../deprecated/vision_attn`): S 1 .. 127: 43 - 45 ->
41 - 43; 129: 44.7 -> 47.1; 160: 45.0 -> 45.3; 192: 45.8 -> 46.2; 256: 53.7 -> 49.7; 257: 114.3 -> 100.1; 511: 158.1 ->
124.3; 513: 263.3 -> 190.0; 1024: 571.9 -> 347.9; 2304: 2687.5 -> 1565.5; 4096: 8357.5 -> 4508.2. Range cases: 300s
149.3 -> 105.8; 1024s 824.6 -> 539.9; 1024a 636.4 -> 611.5.
cosine 0.9999976 .. 0.9999995, rel L2 1.05e-3 .. 2.18e-3 (old: 1.04e-3 .. 2.14e-3).
`vision_attn_row` is for each S. At S 129 .. 192 it was about 1.5 us slower than the old program (run noise 1.5 us).

Size of a call (2026-11-12): `MAX_ROWS` is gone. R = S rounded up to a multiple of 256, any size. Long S, one call, row
program, us (TFLOP/s; K / V read GB/s): S 4096 4543 (17.0; 103), 8192 16824 (18.4; 112), 16384 66449 (18.6; 113), 32768
264937 (18.7; 114), 65536 1058620 (18.7; 114); the time grows as S^2 (the K / V is read once a round of 256 rows, so
the traffic grows as R^2; the DDR feed and the core are both bounds). Limits (`NOTES.md` section 7): one launch must take
less than about 1 s (S about 65,000; S 81920 timed out), a uC must not wait more than about 0.36 s for a token (the sequence
cuts the out into pieces of about 100 ms with a token each), and the shim BD base offset is 32 bit (S 638,976). The
host throws with the name of the BD for a call past a BD field.
Bounds: the feed of K / V^T (read from DDR once a round, R / 256 times a head, one shim channel a column) and from 1024
rows also the core (about 930 cycles a (64 q rows, 64 keys) block; its MMAC work is 448). `NOTES.md` has the limits
(section 7) and the open items (section 6: a range with no limit of a pass; K / V^T resident in the mem tile).

## Run

```
make -C vision_attn/bf16 package        # build/pkg/vision_attn/ (the program vision_attn_row)
make -C vision_attn/bf16 test           # the test on the NPU: ARGS="--attn 256,1024 --calls 100 --rerun 1"
make -C vision_attn/bf16 trace          # build/trace/vision_attn_row/studio.html, summary.txt, funcs.txt (core 0 of column 0, one round, R = TRACE_R = 256)
make -C vision_attn/bf16 dataflow       # build/trace/vision_attn_row/dataflow.html (routes, locks; no run)
python3 kernel/asm_row/gen_attn_asm.py                       # writes kernel/asm_row/attn_asm.s again
bash bench_row/build_bench.sh b1 1 1 256 256 bench_row/bench1.toml   # one-core plain-XRT bench of the row design in
                                   # bench_row/out/b1 (only its cold run is a valid test: bench_host.cpp)
```

`build/test_vision_attn_row.exe` (`--attn 256,1024s --calls N --iters N`): each S is a runlist of 1 cold call + N reruns,
the output poisoned, timed, and checked against fp64: cosine >= 0.99999, the excess over the bf16 rounding of the out <= 2e-3,
no NaN and no flagged unit, the out row padding untouched, the rows after S finite, the rerun output equal to the cold output.
The old program and the A/B of the two were in `../deprecated/vision_attn` (git history).
