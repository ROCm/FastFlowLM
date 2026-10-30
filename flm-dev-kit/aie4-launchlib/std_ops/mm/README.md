# mm — y = x W^T with bf16 W held in the mem tiles, on 12 cores

The second half of a dequantized projection: `../dequant` turns the Q4_K
weights into bf16 once, mm multiplies them. dqmm (`../dqmm`) dequantizes a
panel on the core for every 64-row L block, so at L rows each weight is
dequantized L / 64 times; that is ~77% of its time (~0.106 cycles a weight
against the MMAC's ~0.031 per 64 rows). With the launch library a program
switch costs ~13.5 us, so dequant and mm run as two calls.

The kernel is dqmm.cc's with `DQ_BF16W` (`kernel/mm_bf16_design.h`). An item
is one round (4 panels, one per core of a column) against `MM_W_REPLAYS` = 8
L blocks of 64 rows: the mem tile holds the round's W and replays core r's
panel once per L block. x comes in core order (the shim reorders it: [L block][K
chunk][64 rows][256]), so the mem tile only forwards 32 KiB chunks through a
ring (`MM_X_DEPTH`), whatever K is.

| program | knobs | x | used for |
|---|---|---|---|
| `mm` | K 2048 | once, through column 0, to all 12 cores | qkv, z |
| `mm_k4096` | K 4096, one W buffer a core (a round is 2 MiB) | once | out_proj, o_proj |
| `mm_glu` | K 2048, GLU (h = silu(g) u, 32 wide) | once | (tests) |
| `mm_k512` | K 512 | once | the shared expert's down |
| `mm_cols` | K 2048 | per column | the router (N 512) |
| `mm_glu_cols` | GLU | per column | the shared expert's gate\|up (N 1024) |
| `mm_k512_cols` | K 512 | per column | (tests) |

Shared x runs rounds 3 at a time (one a column, the last round again when N
/ 256 is not a multiple of 3), so a small N (router: 2 rounds, gate|up: 4)
wastes up to a third; its x is small, so x per column wins there.

```
shim MM2S 0 -> x (core order) -> mem S2MM 0 -> ring -> MM2S 0 -> the cores' S2MM 0 (shared: column 0 only, to all 12)
shim MM2S 1 -> W round -> mem S2MM 1 -> MM2S 1,2,3,5 (replayed per L block) -> core r S2MM 1
core r MM2S 0 -> y -> mem S2MM 2+r -> MM2S 4 (core by core) -> shim S2MM 0
```

Sequences and metadata: `host/mm_seq.hpp` (`mm::metadata(shape, L, N, x, wb, y,
shared = true)`, `mm::kK2048 / kK4096 / kK512 / kGlu`, `app_name(shape, shared)`);
L is padded to 512 rows (`mm::padded_rows`). `kernel/mm_design.h` has the op's
numbers without the kernel's knobs, so hosts can include it next to dqmm's;
`mm_bf16_design.h` and `mm_<v>_design.h` are the programs' knobs.

**Why K is a program, not an RTP:** the core's K loop could read an RTP, but
K is also in the mem tile's BDs: the W fill and the 16 replay BDs a channel
each move one panel (K x 128 B). Rewriting them per call would be ~70 mem
tile BD writes a column behind sync BDs, more than the program switch they
save, so each K is a program of one design (iron/mm_aie.py), as in dqmm.
`dequant` is runtime-configurable as it is (N and K are the sequence's).

Mem tile notes: a stride-0 (repeat) dimension does not encode (steps are stored
as step - 1), so the W replay is a chain of P BDs per buffer (a mem tile channel
has 16 BDs: buffers x P <= 16); a BD has both lock fields or none, so the first
replay takes the fill and holds it in `w_held`, the middle ones run unlocked, the
last frees the buffer.

## Measured (2026-10-29, `make test`, random weights, us per op, best of 5 runlists of 8)

Every program's y is bit-exact against dqmm's on every row (same W, same MMAC
order); all but GLU also against `cpux::q4_matmul` on sampled rows. dequant +
mm alternate in the timed runlist (each call a PM switch, as in the engine);
"pair" uses the program the engine uses.

| shape | program | L | dqmm | dequant + mm | mm | *_cols | speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| qkv 8192 x 2048 | mm | 512 | 1536 | 1228 | 814 | 1042 | 1.25x |
| | | 1024 | 3050 | 2018 | 1598 | 2212 | 1.51x |
| | | 2048 | 6040 | 3570 | 3155 | 4519 | 1.69x |
| qkv (attention) 9216 x 2048 | mm | 1024 | 3408 | 2249 | 1810 | 2463 | 1.52x |
| | | 2048 | 6829 | 3941 | 3491 | 5040 | 1.73x |
| z 4096 x 2048 | mm | 1024 | 1604 | 1197 | 953 | 1136 | 1.34x |
| | | 2048 | 3119 | 1989 | 1731 | 2343 | 1.57x |
| out 2048 x 4096 | mm_k4096 | 512 | 811 | 730 | 517 | | 1.11x |
| | | 1024 | 1585 | 1231 | 1025 | | 1.29x |
| | | 2048 | 3074 | 2231 | 2019 | | 1.38x |
| shared gate\|up 1024 x 2048 | mm_glu_cols | 512 | 275 | ~268 | 207 | 203 | ~1.0x |
| | | 1024 | 484 | ~370 | 381 | 305 | ~1.3x |
| | | 2048 | 941 | ~680 | 741 | 615 | ~1.38x |
| down 2048 x 512 | mm_k512 | 512 | 124 | 126 | 82 | 103 | 0.99x |
| | | 1024 | 223 | 201 | 157 | 194 | 1.11x |
| | | 2048 | 403 | 335 | 292 | 396 | 1.20x |
| router 512 x 2048 | mm_cols | 512 | 132 | ~138 | 100 | 96 | ~0.96x |
| | | 2048 | 413 | ~330 | 312 | 286 | ~1.25x |

(~: dequant + *_cols from dequant + mm - mm + *_cols.) dequant is ~415 us for
qkv (`../dequant`); the switch between the two is not measurable. mm runs at
~21.5 TFLOP/s on K 2048 (dqmm ~11.3; the MMACs' peak ~52), bound by W re-reads
(L / 512) and the x stream (64 B/cycle feeds a core at exactly its MMAC rate);
K 4096 at ~17 (one W buffer: the cores wait for each round's fill). x per
column is slower than before the shim reorder (qkv L 1024 1853 -> 2212 us: x read in
512 B pieces three times over), but only the small shapes use it.

In the engine (`qwen3_6_moe_prefill.hpp`: every projection of a chunk of whole
512-row groups), `bench --mode prefill`, NPU runlists: L 512 259 -> 238 ms,
1024 504 -> 429, 2048 ~1035 -> 831; tokens and logits unchanged (bit-exact
ops), FLM gen/state/grow pass.

## Not done / next

- Larger P (fewer W re-reads at L 2048): task repeat counts from the sequence,
  or the iteration dimension, instead of a BD per replay.
- K 4096 with two W buffers (needs a round of 2 panels, or neighbour mem tiles).
- The batched MoE's expert jobs stay on dqmm: a job is one expert's 32-64 rows,
  so it dequantizes each expert once anyway.
