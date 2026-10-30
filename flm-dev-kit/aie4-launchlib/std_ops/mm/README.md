# mm — y = x W^T with bf16 W held in the mem tiles, on 12 cores

The second half of a dequantized projection: `../dequant` turns the Q4_K
weights into bf16 once, mm multiplies them. dqmm (`../dqmm`) dequantizes a
panel on the core for every 64-row L block, so at L rows each weight is
dequantized L / 64 times; that is ~77% of its time (~0.106 cycles a weight
against the MMAC's ~0.031 per 64 rows). With the launch library a program
switch costs ~13.5 us, so dequant and mm run as two calls.

The kernel is dqmm.cc's with `DQ_BF16W` (`kernel/mm_bf16_design.h`), K 2048.
An item is one round (4 panels, one per core of a column) against
`MM_W_REPLAYS` = 8 L blocks of 64 rows: the mem tile holds the round's W (1 MB,
double buffered) and replays core r's panel once per L block.

| program | x |
|---|---|
| `mm` | read once, through column 0: its mem tile sends it to all 12 cores; an item is 3 rounds, one a column (the engine's) |
| `mm_cols` | through every column, each its own item (kept to compare) |

```
shim MM2S 0 -> x -> mem S2MM 0 -> MM2S 0 -> the cores' S2MM 0 (mm: column 0 only, to all 12)
shim MM2S 1 -> W round -> mem S2MM 1 -> MM2S 1,2,3,5 (replayed per L block) -> core r S2MM 1
core r MM2S 0 -> y -> mem S2MM 2+r -> MM2S 4 (core by core) -> shim S2MM 0
```

Sequences and metadata: `host/mm_seq.hpp` (`mm::metadata(L, N, x, wb, y,
shared = true)`); L is padded to 512 rows (`mm::padded_rows`). `kernel/mm_design.h`
has the op's numbers without the kernel's knobs, so hosts can include it next to dqmm's.
Mem tile notes: a stride-0 (repeat) dimension does not encode (steps are stored
as step - 1), so the W replay is a chain of P BDs per buffer (a mem tile channel
has 16 BDs: P <= 8); a BD has both lock fields or none, so the first replay
takes the fill and holds it in `w_held`, the middle ones run unlocked, the last
frees the buffer.

## Measured (2026-10-29, `make test`, random weights, us per op, best of 5 runlists of 8)

mm's and mm_cols' y are bit-exact against dqmm's on every row (same W, same
MMAC order). dequant + mm alternate in the timed runlist (each call a PM
switch, as in the engine).

| shape (K 2048) | L | dqmm | dequant + mm | mm | mm_cols | speedup |
|---|---:|---:|---:|---:|---:|---:|
| qkv 8192 | 512 | 1536 | 1232 | 822 | 924 | 1.25x |
| | 1024 | 3048 | 2036 | 1602 | 1853 | 1.50x |
| | 2048 | 6086 | 3582 | 3178 | 4044 | 1.70x |
| qkv (attention) 9216 | 512 | 1715 | 1342 | 892 | 994 | 1.28x |
| | 1024 | 3396 | 2192 | 1742 | 2041 | 1.55x |
| | 2048 | 6769 | 3892 | 3446 | 4473 | 1.74x |
| z 4096 | 512 | 799 | 664 | 455 | 492 | 1.20x |
| | 1024 | 1540 | 1093 | 872 | 939 | 1.41x |
| | 2048 | 3052 | 1925 | 1720 | 1989 | 1.59x |
| router 512 | 512 | 132 | 145 | 105 | 101 | 0.91x |
| | 2048 | 413 | 355 | 311 | 258 | 1.16x |

dequant: ~415 us for qkv (`../dequant`), ~1/6 of the pair. The switch between
the two is not measurable (dequant + mm - mm = dequant alone). mm runs at
~21.5 TFLOP/s (dqmm ~11.3; the MMACs' peak ~52): with x per column the
matmul was DDR-bound on x (each column re-read all of x per round, ~105 GB/s in
all); x once through column 0 (mm) moved that, now W re-reads (L / 512) and the x
stream (64 B/cycle feeds a core at exactly its MMAC rate) bound it.

In the engine (`qwen3_6_moe_prefill.hpp`: dequant + mm for linear qkv and z, attention qkv,
on chunks of whole 512-row groups), `bench --mode prefill`, NPU runlists:
L 512 259 -> 241 ms, 1024 504 -> 448, 2048 1026-1043 -> 904; tokens and logits
unchanged (bit-exact op), FLM gen/state/grow pass.

## Not done / next

- K 4096 (out_proj / o_proj, dqmm 1585 us at L 1024): a round's 4 panels are
  2 MB, 4 MB double buffered, over the mem tile's 3 MB; needs 2 panels a round
  or single-buffered W.
- The shared expert's gate|up (GLU) the same way (mm with `DQ_GLU`).
- Larger P (fewer W re-reads at L 2048): task repeat counts from the sequence, or
  the iteration dimension, instead of a BD per replay.
