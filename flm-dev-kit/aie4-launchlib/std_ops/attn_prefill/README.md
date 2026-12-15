<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# attn_prefill — prefill attention (causal, L rows at pos, all 12 cores)

```
out[L][16][256] = sigmoid(gate) * softmax(q K^T / 16, causal) V    token t at cache row pos + t
```

The gate is a config flag: `HAS_GATE = true` (Qwen3.6, the default `config.toml`) or `false` (`config_nogate.toml`: out =
softmax(q K^T / 16, causal) V, as Llama). `false` has no gate channel, BD, buffer or app argument, and a cheaper finalize (y / l).
Open (2026-11-19): with `false`, runlists of 3 long calls (16384 keys and more) time out in about 2 of 9 runs; the gated
program does not (NOTES.md section 7).

FLM_Xclbin_AIE4 `gated_attention`'s 12-core prefill (attn_prefill image),
made position-independent. The cache must already hold this
chunk's k and v (qk_norm_rope writes them). History, numbers, assumption
audit and open items: [NOTES.md](NOTES.md).

2026-11-12: the op has ONE program, `attn_prefill_row`. The old program `attn_prefill` (16 q rows a core; its design, kernel,
`kernel/attn_core.hpp` copy, test and old host namespace) moved to `../deprecated/attn_prefill/`; the sections of this README
from "Floorplan" on describe that old program and stay as its description (the copy of this README as it was went to
`../deprecated/attn_prefill/op_files_before_move/`). Commit 01b1d046a removed `../deprecated/`; git history keeps it
(`01b1d046a^`, `qwen3_6_moe_launch/deprecated/attn_prefill/`). The op has no key or constant that limits L or pos + L.

## Programs

| program | use | state |
|---|---|---|
| `attn_prefill_row` | each L and each pos + L up to the cache rows (tested to 32768 keys: 16 shapes with L 8 .. 1024, and L 32768 at pos 0); 1 to 4 kv heads; one sequence a L (the key count is a run-time value); `rerun` | in the package, tested (2026-11-12): `host/test_attn_prefill_row.cpp` (with a chain `qk_norm_rope -> attn_prefill_row`), `make trace` |
| `attn_prefill` (old) | moved to `../deprecated/attn_prefill/`: it was faster only for L 97 to about 104 near pos 0 (9 to 20 %) and for 4 kv heads with L <= 64, and it could hang at long calls | not built |

The engine calls `attn_prefill_row` for each chunk (8, 16, 32, 128, 512, 2048 tokens) at each pos. The numbers, the limits (the
time of one launch, about 1.1 to 1.6 s; a uC wait of about 0.36 s: a call of more than about 0.7 s, L above about 37,000 at
pos 0, times out) and the engine change list are in NOTES.md.

### attn_prefill_row: the program (2026-11-12)

Dataflow of a column (design: `iron/attn_prefill_row_design.py`; sequence: `host/attn_prefill_seq.hpp`, `namespace
attn_prefill_row`; history: NOTES.md section 2):
- A launch starts with a header block on the K channel: pos, L, the key blocks of the call, the rounds of each column,
  and the lengths of the shim BDs that depend on the key count (`pack_header`). The header goes through the K gather of
  the mem tile: a core keeps the words 0..15 of key rows 0 and 1 of the block (`hdr_at`). Core (c, 0) releases the header
  lock; the uC of column c takes it, copies the BD lengths from the L1 header buffer into word 2 of the shim BDs
  (READ_32 / WRITE_32_D) and pushes the BDs. So the sequence depends on L only: one app a L. All BD chains are rings:
  `rerun` works. One uC a column.
- Which column runs what (`split_heads`, `group0`, `group_stride`): L <= 64 with 2 or 3 kv heads: column c runs only kv
  head c on all token groups (1 or 2 rounds), so the heads run at the same time. Else column c runs the token groups
  c, c + 3, .. for each kv head in turn.
- For each kv head of a column: (1) transposer: the natural V blocks stream to the 4 cores; the owner of a block (block
  mod 4) makes its V^T d tiles on the MMAC (one-hot x rows) and sends them to a scratch buffer in DDR
  ([kv head][block][d tile][64 d][64 keys]); (2) rounds: a round = 4 token groups of 8 tokens, one a core (64 q rows a
  core). Each round streams its K blocks and V^T pass units from DDR through 2 mem tile slots (the mem tile gathers the
  image order) to the 2 stream ports of the 4 cores (2 broadcasts). A pass = QK + bias step + exp2 for 2 key blocks (P
  in L1), then PV a d tile onto y, then the range check of the row sums. Then out = y sigmoid(gate) / l (C, one
  reciprocal a value), 2 chunks a core.
- The rounds of a column are in at most 6 classes (rounds in a row, by L only; a shim BD with a repeat count each). A
  round reads the key blocks up to the key of the last token of its class (`class_blocks`), a multiple of 2 blocks.
- Not as the report (`../../redesign/attention/REPORT.md` 2.4): K and V^T are not resident in the mem tile, and there is
  no state store for long context: a core keeps its 64 q rows over all key blocks of its round, and each round reads K
  and V^T from DDR (measured: the rounds are core bound, the streams keep up).

Numerics (HW, same data, `make test` prints it): rel L2 1.1e-3 .. 2.65e-3, cosine >= 0.9999965 against the fp32 CPU
reference with bf16 output, from 1 to 30464 keys (old program: 2.8e-3 .. 5.5e-3, cosine down to 0.999985 at 16448 keys).
Not bit-exact. The bf16 rounding of the output alone is 1.65e-3. The excess over that floor is 1.64e-3 .. 1.71e-3 from
1000 to 30000 keys: it is the bf16 rounding of P, the vector operand of the PV MMAC (a CPU model that only rounds P to
bf16 gives 1.52e-3 .. 1.64e-3 on the same data). It does not grow with the keys.
Softmax range: the reference score of a row is the largest score of its first key block. When the sum l of a row is
above 2^24 after a pass, the kernel scales y and l of the row by 2^-23.08 and sets one more lane of its bias x row (the
bias image has -256 there), at most 6 times a pass. A score can be 173 log2 units above the first block (tested,
`--adv`); the limit is 23 rescales a q block (15 with 4 q heads a kv head).

Sizes (`config.toml`; the design script stops with a message for other sizes):
| sizes | state |
|---|---|
| HEAD_DIM 256, Q_HEADS 16, KV_HEADS 2 (8 q heads a kv head) | TUNED: all tests, trace, timing |
| HEAD_DIM 256, Q_HEADS 8, KV_HEADS 2 (4 q heads a kv head) | GENERAL: the same kernel; 8 shapes PASS on hardware (2026-11-12) |
| HEAD_DIM 256, Q_HEADS 16, KV_HEADS 4 | GENERAL: 6 shapes PASS on hardware (2026-11-12); the kv heads of a column run in turn (slow for L <= 64) |
| HEAD_DIM 256, 16 q heads a kv head; KV_HEADS 1 or 3 | GENERAL: the same code, not run |
| HEAD_DIM other than 256; other head ratios; KV_HEADS > 4 | NOT SUPPORTED (message) |

Measured (HW, 2026-11-12 14:06, Peano; 1 cold + 100 `rerun` calls, 3 timed runlists, median us a call, output poisoned
and checked; the old program in turn on the same data, warm calls; the long shapes with 10 or 20 calls; more shapes and
the floors: NOTES.md section 3):
| L @ pos | `attn_prefill_row` us | old `attn_prefill` us | row rel L2 / cosine | old rel L2 / cosine |
|---|---:|---:|---|---|
| 8 @ 0 | 47.3 | 49.9 | 1.81e-3 / 0.9999984 | 2.90e-3 / 0.9999959 |
| 32 @ 0 | 45.9 | 67.8 | 2.02e-3 / 0.9999980 | 2.97e-3 / 0.9999957 |
| 64 @ 0 | 69.8 | 80.1 | 2.12e-3 / 0.9999978 | 2.97e-3 / 0.9999957 |
| 100 @ 0 | 138.8 | 127.1 | 2.02e-3 / 0.9999980 | 3.00e-3 / 0.9999956 |
| 128 @ 56 | 169.3 | 177.8 | 2.53e-3 / 0.9999968 | 3.16e-3 / 0.9999950 |
| 256 @ 0 | 218.9 | 273.0 | 1.93e-3 / 0.9999982 | 2.98e-3 / 0.9999957 |
| 32 @ 824 | 89.4 | 166.4 | 2.63e-3 / 0.9999966 | 3.24e-3 / 0.9999948 |
| 256 @ 1000 | 494.4 | 1093.7 | 2.56e-3 / 0.9999967 | 3.25e-3 / 0.9999947 |
| 512 @ 312 | 636.2 | 1201.8 | 2.58e-3 / 0.9999967 | 3.25e-3 / 0.9999947 |
| 1024 @ 0 | 1021.5 | 2040.8 | 1.76e-3 / 0.9999985 | 2.96e-3 / 0.9999957 |
| 1024 @ 1000 | 1792.3 | 4827.2 | 2.60e-3 / 0.9999966 | 3.28e-3 / 0.9999946 |
| 1 @ 1984 | 143.0 | 177.9 | 2.61e-3 / 0.9999966 | 3.40e-3 / 0.9999942 |
| 64 @ 1984 | 230.2 | 592.4 | 2.59e-3 / 0.9999967 | 3.30e-3 / 0.9999946 |
| 2048 @ 0 | 2807.9 | (hung) | 1.60e-3 / 0.9999987 | - |
| 256 @ 4000 | 1256.5 | 3347.4 | 2.61e-3 / 0.9999966 | 3.43e-3 / 0.9999941 |
| 256 @ 8000 | 2218.5 | 6197.8 | 2.54e-3 / 0.9999968 | 3.90e-3 / 0.9999924 |
| 1024 @ 4000 | 4066.0 | 13212.5 | 2.60e-3 / 0.9999966 | 3.47e-3 / 0.9999940 |
| 64 @ 16384 | 1446.0 | 3381.8 | 2.58e-3 / 0.9999967 | 5.49e-3 / 0.9999850 |
| 64 @ 30000 | 2543.4 | - | 2.56e-3 / 0.9999967 | - |
| 256 @ 30000 | 7524.7 | 21905 (2026-11-10) | 2.56e-3 / 0.9999967 | 8.9e-3 / 0.99996 (2026-11-10) |

Where the time goes (trace of 256 @ 1000, 2026-11-12, NOTES.md section 4): the op is core bound (issue 82 %; the K and
V^T streams keep up). A key block costs 2734 cycles a core (MMAC floor 1024), the C `finalize` 18.6 k cycles a q block
and kv head, the transposer about 1.2 k cycles a V block. Open items: NOTES.md section 6.

Buffers of a call (`attn_prefill_row::metadata(L, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out)`; with
`HAS_GATE = false`: `metadata(L, kv_rows, hdr, q, k, v, scratch, out)` and no gate buffer):
| Bind | layout |
|---|---|
| hdr | `HDR_WORDS` int32; `pack_header(hdr, pos, L, key_blocks(pos, L))` before each call |
| q | [L8][Q_HEADS][256] bf16 (L8 = L rounded up to 8) |
| gate (HAS_GATE only) | L8 rows of `gate_stride` bf16, the Q_HEADS x 256 gate at the start |
| k_cache, v_cache | [KV_HEADS][kv_rows][256] bf16; rows 0..pos+L-1 hold data; kv_rows >= 64 x `key_blocks(pos, L)` |
| scratch | `scratch_elems(kv_rows / 64)` bf16: the op writes V^T there and reads it back (the size of the V cache + 3 blocks) |
| out | [L8][Q_HEADS][256] bf16 (rows >= L: garbage) |

Build and test: `make -C attn_prefill/bf16 test` (the row test and the chain `qk_norm_rope -> attn_prefill_row`). One shape:
`build/test_attn_prefill_row.exe --package build/pkg --prefill 256@1000 --calls 100 --reps 3`. Long context:
`--prefill 256@30000 --calls 10` (the table of NOTES.md section 3: pos + L 4096 .. 32768). Adversarial scores: `--prefill
64@4000a`. No chain: `--chain 0`. Trace: `make -C attn_prefill/bf16 trace TRACE_PROGRAM=attn_prefill_row`, then `make dataflow
TRACE_PROGRAM=attn_prefill_row`. Engine use: NOTES.md section 8.

### attn_prefill_row: the kernel leaves (verified on one core, `bench_row/`, 2026-11-11)

A core holds 64 q rows (8 tokens x the 8 q heads of a kv head). The 64 MMAC accumulators hold a 64 x 64 tile
between the calls of the asm leaves (`kernel/asm_row/gen_attn_asm.py`; not in `kernel/asm/`: the makefiles link each
`kernel/asm/*.s` into each kernel, and the PM of the old kernel has no room):

| leaf | what | cycles | PM B |
|---|---|---:|---:|
| `attn_mm(x, port, steps, cfg0)` | `steps` MMAC steps (64 rows x 32 x 64 lanes): x rows from L1, images from a stream port. QK: x = q, images = K rows. PV: x = P, images = V^T. | 91 + 64 steps | 3958 |
| `attn_mm2(x, port, 0, cfg0)` | the same with 2 steps (V transposer: x = one-hot rows, images = natural V rows) | 219 | 1292 |
| `attn_s(S)` | accumulators to L1 as fp32 | 128 | 514 |
| `attn_exp(P, xb, img, P1, c)` | bias step (row bias + causal mask as one more MMAC step, image from L1), then P = 2^(c acc - 895) as bf16 straight from the accumulators | 263 | 2122 |
| `attn_l(P, ones_l)` | l += row sums of P (2 MMACs: x = ones, image = P) | 125 | 420 |
| `attn_ld(y)` | accumulators from L1 (a later pass adds to y) | 134 | 528 |
| `attn_vt(vt)` | accumulators to L1 as bf16 (V^T tile) | 65 | 258 |
| `attn_hdr(dst, port, pairs)` | header block of a launch from the stream | | 206 |

Measured on one core (HW, 2026-11-11; random data, fp64 reference): scores exact to 7.6e-8; P exact to the bf16 of
`vexp2.bf16` (rms 1.7e-3 a value); masked P exactly 0; V^T bit-exact; out = y / l: rel L2 1.1e-3 .. 1.6e-3, cosine
>= 0.9999987 from 128 to 2048 keys; with all P equal (only the accumulate path) 9e-8 at 2048 keys. About 1950 cycles a
(64 rows x 64 keys) block with a `vadd.f` merge leaf (the old kernel: 8.8 k cycles for 64 rows). The program uses
`attn_ld` + accumulate + `attn_s` instead of the merge leaf (PM size): 2643 cycles a block in the 12-core program
(trace of 256 @ 1000, 2026-11-11: 1325 QK + exp + l, 2 x 659 PV a d tile and pass; 2026-11-12: 2734 with the range check).
The bias tables (`TABLES`: the pieces of the bias image, the bias x row of each token) are const data (1088 B of data
memory): the program has no init function.

## Floorplan

An item is (group n of TOKENS = 8 tokens, kv head g). Column c takes groups
n = c, c+3, .. (all KV_HEADS heads, g inner); core r of the column takes the
TPC = 2 tokens 8n + 2r, 8n + 2r + 1; the mem tile broadcasts each 64-key
block of the item's K / V prefix to the four cores. A core computes
MR = TPC x GROUP = 16 rows (2 tokens x the 8 q heads of its kv head) as one
matrix: Q (16 x 256) . K^T on the MMAC (a K image of 64 keys x 32 d), the
softmax on the vector unit, P . V on the MMAC again. V is transposed on the
MMAC once per block (an identity MMAC, ~830 cycles), and that cost does not
grow with the rows: with TPC = 2 it serves 16 rows (it served 8 before).
The numbers below are the default config (Qwen3.6-35B: KV_HEADS 2, GROUP 8).

```
shim c MM2S 0 / 1: K / V prefix of each item -> mem S2MM 0 / 1 (2 block slots) -> MM2S 0 -> all 4 cores' S2MM 1
shim c MM2S 2: pos, then q of the column's items (one strided BD) -> mem S2MM 4 (2 item slots) -.
shim c MM2S 3: gate of the column's items (one strided BD)         -> mem S2MM 5 (2 item slots) -+-> MM2S 1/2/3/5 -> core r S2MM 0
core r MM2S 0 -> 2 tokens x 8 heads x 256 out -> mem S2MM 2/3/6/7 -> MM2S 4 (cores 0..3 in turn) -> shim c S2MM 1 (one strided BD)
```

Kernel, per block of 64 keys (about 2.2k cycles for the 16 rows, was 2.5k
for 8 rows): `attn_qk_mma` (S = Q K^T into 64 accumulators, 385 cycles),
`attn_softmax_p` (row max, exp2, P as bf16, row sums, 385), `rescale_y` (only
when a row max grew by more than MAX_SLACK), `attn_fv_d` (V transposes and
P V straight onto y in L1, 1355). A block whose keys are all after the last
token of the core is taken and given back without work. Blocks are summed
in runs of SUB = 8 from zero (y), each run merged into the token's partial
(ym, `merge_partial_fast`): the AIE4's biased fp32 adds would otherwise drift
linearly with the prefix. The finalize is `sigmoid_gate_fast` and
`gate_out_fast` (about 3.4k cycles a core and item).

PM 14,656 of 16,128 B; stack 5,120 B. The kernel is split in
`attn_qk_mma` and `attn_softmax_p`: one function with both overflows the PM.

## Position independence

The sequence is built per L. Each item's prefix is two transfers:

- **A**: blocks [0, P), P = pos / 64 — start fixed (head base), length P blocks
  (pos-dependent, the same for every item; 0 is a legal zero-length BD);
- **B**: blocks [P, P + m_n), m_n = (8n + 70) / 64 + 1 (enough for every
  pos % 64) — start pos-dependent (the same for every item), length fixed per item.

Core (0, 0) gets the K / V base addresses (`rtp_write_bd_address` of column
0's A-BDs), kv_rows and pos; it writes A's length and B's starts (64-bit add,
the BD's upper word bits kept) and releases `ap_bdw_lock_0_0`. The uC waits for
it, copies the words into every column's A-BDs and its `SLOTS` (1) B-BDs per
head (READ_32 / WRITE_32_D), then per item writes the B-BD's static length
(WRITE_32) and pushes A and B. B carries a token; before rewriting a B-BD the
uC waits for the token of the item that used it (KV_HEADS x SLOTS items back).
K (and V) has 8 shim BDs (0..7, 8..15): an A and SLOTS B BDs of each kv head,
so KV_HEADS <= 4 with SLOTS 1. SLOTS 3 (the old value, 2 kv heads) added ~12
us a call (L 64 pos 0: 130 against 118 us) and no gain at large pos.

## More kv heads (Qwen3.5-4B: KV_HEADS 4, GROUP 4)

The engine gives its config (`make package CONFIG=.../attn_prefill.toml
OP_BLD=...`). One call does all kv heads. The kernel, the mem tile and the
sequence take GROUP (so MR = 2 GROUP), Q_WORDS and ITEM_WORDS from the config;
BDW_LEN grows to 2 + 4 KV_HEADS words. The test makes its CPU reference from
the config's numbers. Its chain runs qk_norm_rope and attn with the 35B
numbers, so the Makefile gives them (TEST_OPS) only with the default config:

    make -C attn_prefill/bf16 test CONFIG=/abs/qwen3_5vl_npu/config/attn_prefill.toml OP_BLD=/abs/bld \
        ARGS="--prefill 256@0,1024@0,64@16384 --max-l 16640"

## Sequence

```cpp
#include "attn_prefill_seq.hpp"
attn_prefill::prefill(seq, L, kv_rows, gate_stride, pos, q, gate, k_cache, v_cache, out);
```

| Bind | layout |
|---|---|
| pos | int32 pos at word 0; 8 words read |
| q | [L8][Q_HEADS][256] bf16 (L8 = L rounded up to TOKENS = 8; was 4) |
| gate | L8 rows of `gate_stride` bf16 (35B: 9216, 4B: 10240 when it is qkv's gate: Bind at qkv + 4096 elements) |
| k_cache, v_cache | [KV_HEADS][kv_rows][256] bf16, rows 0..pos+L-1 valid |
| out | [L8][Q_HEADS][256] bf16 (rows >= L: garbage) |

The last items read whole blocks up to ~126 rows past pos + L8 (masked keys):
keep pos + L8 + 126 <= kv_rows, or the read runs into the next head / tensor
(read only). Change against the 4-token version: q, gate and out are read and
written in whole groups of 8 rows, so their buffers must have L rounded up to 8
(the engine's activation arena is larger: not a problem there).

## Run

    make -C attn_prefill/bf16 test                      # all shapes below + the chain; rel L2 and us/call
    make -C attn_prefill/bf16 test ARGS="--prefill 256@30000 --rows 24 --reps 1"
    make -C attn_prefill/bf16 trace                     # 256 tokens at pos 1000, column 0: build/trace/attn_prefill/{summary,funcs}.txt
    make -C attn_prefill/bf16 dataflow

The default shapes are the edges (L = 1, 7, 8, 9, 37, 64, 100, 128, 130, 256, 1024; pos 0 .. 4032 with a first
block that ends inside the chunk). Each call is checked on `--rows` tokens (first, last, block edges, spread).

## Measured on Peano (2026-11-10, `make test`, host/test_attn_prefill.cpp)

Random q, gate (qkv-like rows), K, V; rows past pos + L NaN; against the
test's CPU loop. us/call = median of 3 x runlists of 4 calls / 4. Baseline =
the op before this work (TOKENS 4), same test.

| L | pos | baseline us | now us | speedup | rel L2 now | cos |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0 | 127.8 | 79.8 | 1.6x | 3.0e-3 | 0.9999956 |
| 37 | 5 | 101.8 | 68.6 | 1.5x | 3.1e-3 | 0.9999954 |
| 128 | 300 | 598.9 | 236.8 | 2.5x | 3.2e-3 | 0.9999949 |
| 256 | 0 | 509.5 | 256.3 | 2.0x | 3.0e-3 | 0.9999957 |
| 256 | 1000 | 2,266.6 | 953.4 | 2.4x | 3.2e-3 | 0.9999948 |
| 1024 | 0 | 4,316.9 | 1,916 | 2.3x | 2.9e-3 | 0.9999958 |
| 1024 | 2000 | 16,565 | 7,534 | 2.2x | | |
| 64 | 16384 | 7,508 | 3,689 | 2.0x | 5.6e-3 | |
| 512 | 8192 | 26,760 | 12,360 | 2.2x | | |
| 256 | 30000 | 47,946 | 21,905 | 2.2x | 8.9e-3 | 0.99996 |

L = 1 .. 9 (the launch floor): 48 - 51 us. The error is the same as the
baseline's or lower (the bf16 P and the biased fp32 adds set it).

Hangs (ERT_CMD_STATE_TIMEOUT, HWSCH_FAILURE, no uC report): see NOTES.md
"Hang hunt". The baseline hangs the same way; it is not new.

## Measured on chess (2026-10-29, `make run_attn`, test/test_attn.cpp)

Random q, gate (read from [L][9216] rows: gate_stride 9216), K, V; rows past
pos + L NaN; against `cpux::attention`. us/call = a runlist of 4 calls / 4.

| L | pos | rel L2 | us/call |
|---:|---:|---:|---:|
| 37 | 5 | 3.2e-3 | 85.9 |
| 256 | 0 | 3.3e-3 | 328 |
| 1024 | 0 | 3.4e-3 | 2,648 |
| 256 | 1000 | 3.7e-3 | 1,288 |
| 1024 | 2000 | 3.8e-3 | 10,254 |
| 64 | 16384 | 5.9e-3 | 4,502 |
| 256 | 30000 | 9.1e-3 | 29,920 - 30,040 |

Compute-bound in the kernel: ~1,600 cycles per (64-key block, token) and a
3.1 k-cycle sigmoid-gated finalize per token (old engine: L = 1024 at pos 0
~2.7 ms/layer, the same). At pos 2000 every token streams ~40 blocks per head
from DDR as well (each column its own copy, ~130 GB/s): both limits meet near
10 ms. The way past it is a kernel that keeps 2-4 tokens per core against one
K / V block (V transposes and DDR traffic shared), not done here.

One run of the long-context set timed out once (ERT_CMD_STATE_TIMEOUT on the
L = 256, pos 30000 call, HWSCH_FAILURE, no uC report); three reruns and a
60 ms call (L = 512, pos 30000) passed. Not understood.

---

# attn_prefill_mxint8 — prefill attention with an MXINT8 K / V cache (causal, L rows at pos, all 12 cores)

```
out[L][16][256] = sigmoid(gate) * softmax(q K^T / 16, causal) V    K, V = dequant(MXINT8 cache rows)
```

Copy of `attn_prefill` (program `attn_prefill_row`) with MX tensors: each cache row of a kv head is 8 MXINT8
blocks of 33 B (`[E][32 int8]`, 264 B); q, out and the gate rows (the MX36 qkv of the dqmm) are MX36 (36 B units); the kernel decodes the gate in
L1. The bf16 round math is as in `attn_prefill`. Decision 12 phase 1 only: the MX QK and the V dequant in L1 are not built (L1 blocker, NOTES.md).
The dataflow of the rounds, floorplan and position independence: [../bf16/README.md](../bf16/README.md).
The MX changes, PM, test and times: [NOTES.md](NOTES.md).

## Program
- `attn_prefill_mx` (`iron/attn_prefill_mx_design.py`, `kernel/attn_prefill_mx.cc`).
- A launch starts with one dequant pass over all 12 cores (MX K / V to bf16 K and V^T blocks in the scratch buffer),
  then runs the rounds of `attn_prefill`.
- The runtime sequence (`host/attn_prefill_mxint8_seq.hpp`) runs on uC 0 only.
- The op has no key or constant that limits L or pos + L.

## Asm leaves
- `kernel/asm_row/attn_asm.s` and `fin_asm.s` are generated and checked in. The Makefile does not regenerate them.
- Regenerate (in `kernel/asm_row/`, `PEANO_BIN` = Peano bin dir):
  `python3 gen_attn_asm.py -o attn_asm.s` and `python3 gen_fin_asm.py fin_asm.s`.
- `attn_pv` has a zero-overhead loop with compact bundles. Only `_loop` and `_lend` are 32-B aligned, and the
  `_lend` bundle uses the full form. The generator pads one body bundle to keep this (NOTES.md, PM).

## Run
```
make -C attn_prefill/mxint8 package     # build the PDI / ELF
make -C attn_prefill/mxint8 trace       # traced call (trace.toml; nogate: trace_nogate.toml)
make -C attn_prefill/mxint8 test        # HW test (host/test_attn_prefill_mx.cpp), CPU ref = common/mxint8_ref.hpp
```
