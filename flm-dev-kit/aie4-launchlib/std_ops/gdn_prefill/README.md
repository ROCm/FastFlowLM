<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# gdn_prefill — the gated delta rule over L tokens, 12 cores

Per v head h (32) and token t, with q, k l2-normed and rounded to bf16 (q also
times bf16(1/sqrt(128))), v head h using q, k head h/2:

```
decay = exp(A softplus(a + dt_bias)),  beta = sigmoid(b)       (on the cores, from the raw a | b)
u = beta v - (beta decay) S^T k;   S = decay S + k u^T;   o = S^T q      S fp32 [128 k][128 v]
```

One program, `gdn_prefill/gdn_prefill`, serves every L >= 1 (`host/gdn_prefill_seq.hpp`, `gdn_prefill::metadata`).
It works in chunks of 32 tokens, the matrix products on the MMAC (`kernel/gdn_prefill.cc`): 3.27 us a token at L 2048.
The token-serial program that served L < 16 (5.22 us a token; L 1: 48.8 us against 83 us now) moved to
`../deprecated/gdn_prefill/` on 2026-11-12 (removed in 01b1d046a; git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/gdn_prefill/`; its README has the numbers and how to build it again). The chunk program was
called `gdn_prefill_chunk` before that; there is no `MIN_L` any more.

## Chunks (2026-11-11)

The gated delta rule in chunks of CHUNK = 32 tokens (= 2 input blocks of T = 16). For a chunk (K^, Q^: the normed keys and
queries [32][128] bf16; d, b: decay and beta; S0 the state; G_i = d_0 .. d_i; E_ij = d_(j+1) .. d_i, only factors <= 1):

```
X = K^ S0, P = Q^ S0                      MMAC; S0 as 2 bf16 pieces (hi + lo), transposed to [k block][64 v][32 k]
KK = K^ K^^T, QK = Q^ K^^T                MMAC (exact bf16 operands)
Y_i = b_i v_i - b_i G_i X_i
u_i = Y_i - sum_{j<i} b_i E_ij KK_ij u_j  fp32 vector MAC (forward substitution)
o_i = G_i P_i + sum_{j<=i} E_ij QK_ij u_j fp32 vector MAC
S   = G_C S0 + K^^T U'                    MMAC; accumulator k = state row k (64 v lanes, loaded from L1 as fp32),
                                          vec = row k of K^^T (32 tokens), matrix = U'^T in 3 bf16 pieces
```

- The state layout in DDR and in L1 is [128 k][32 v] halves. The MMAC matrix order is [n][k]
  (k = the summed index, fastest). Each transpose (pieces of S, K^, pieces of U') is 32 MMACs with one-hot vecs: MMAC c
  gives column c of a [64][32] bf16 block in its 64 lanes, exact.
- A chunk with fewer than 32 tokens has null tokens (k = q = v = 0, beta = 0, decay = 1): exact. Its token loops stop at n.
  So L = 1 .. 31 is one (partial) chunk, and a tail of any size is right.
- L1 of a core: ONE state unit and ONE input slot, 2 piece buffers of 16 KB beside
  the state halves (X, P and the Gram rows take their place after the MMACs), a chunk buffer (K^ | Q^ rows 16 KB + v 4 KB).
- The error gate: cosine >= 0.99999, rel L2 <= 1e-3 against the fp64 recurrence.

Sizes (`config.toml`; the design stops with a message for other sizes):

| size | tuned | general | not supported |
|---|---|---|---|
| `DK` (key head dim) | 128 | - | any other (L1: state 32 KB + pieces 32 KB; 4 k blocks of the MMAC vec) |
| `DV` (value head dim) | 128 (2 units of 64 MMAC lanes) | - | any other |
| `CHUNK` | 32 (optional key, default 32) | - | any other (one MMAC vec of tokens = 2 input blocks) |
| `V_HEADS`, `QK_HEADS` | 32, 16 | - | V_HEADS even, QK_HEADS = V_HEADS / 2 (GROUP 2) or V_HEADS (GROUP 1, since 2026-11-17: a round carries 2 q, k heads, the out slots move to L1 bank 1; tested 16 / 16, Qwen3.5-2B) |
| `D` | any (only the size of an `ab_w` record) | | |
| L | any L >= 1: a call of more than `PASS_ROWS` = 4064 tokens runs in passes (the 12-bit wrap of the q\|k, v and ab BDs); the state goes through DDR from pass to pass. Only the byte offsets of the BDs (32 bit) end it: qkv above 4 GiB, L about 260000 | | |

Measured (HW, 2026-11-14, `make test` with the per-column uC split, 1 cold + 100 reruns, 20 above L 2048; all 20 cases PASS,
cosine 1.0000000), us a call. The split (the part of column c on uC 2c, the tokens of shim c to the controller of column c)
saves 5.5 to 6.4 us at L 1 to 64 (`NOTES.md` section 3):

| L | 1 | 2 | 5 | 8 | 15 | 16 | 31 | 32 | 33 | 100 | 256 | 2048 | 2048s | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdn_prefill` | 82.9 | 86.4 | 87.8 | 90.6 | 99.6 | 99.3 | 133.8 | 130.5 | 189.3 | 405.2 | 870.5 | 6690.0 | 6689.8 | 13369 | 26708 | 53381 |

L 2048: 3.27 us a token = 653 cycles a unit-token. Errors (o / S rel L2): L 2048 8.4e-5 / 1.6e-6; L 16384 7.7e-5 / 2.6e-7;
slow gates (`2048s`, decay near 1) 1.6e-4 / 2.5e-5, L 16384 with slow gates 1.7e-4 / 1.3e-5: the error does not grow with L.
PM image 15776 B of 16128 B.
A tail chunk is cheaper than a full one (its token loops stop at n), but a call just past a multiple of 32 pays one more
chunk (L 33: 189 us, L 32: 131 us). L 1: 83 us (the removed token-serial program: 49 us; the user accepts the loss).
The op is bound by the core (C code of the kernel: `NOTES.md` has the trace table), not by the MMAC slot.

## Floorplan

A unit is one v head's 64 state columns (u = 2h + vc, 64 units); the 4 units
4m .. 4m+3 share q, k head m and are a round. Column c takes rounds
[m0, m0 + nr) = [0, 6), [6, 11), [11, 16); core r takes unit 4m + r of each.
Tokens go in blocks of T = 16.

```
shim MM2S 0 -> state of the column's units (one run)  -> mem S2MM 0 (8 x 32 KB) -> MM2S r -> core r S2MM 0
shim MM2S 1 -> q|k [Lp][2][128] of each round          -> mem S2MM 1 -+
shim MM2S 2 -> v [Lp][256] of each round               -> mem S2MM 4 -+-> MM2S 5: one block of each in turn,
shim MM2S 3 -> A, dt_bias once; a|b [Lp][64] per round -> mem S2MM 5 -+   broadcast to every core's S2MM 1
core r MM2S 0 -> per unit its o blocks [16][64], then its state (2 KB slots) -> mem S2MM 2, 3, 6, 7
mem MM2S 4 -> the 4 cores slot by slot (o: [T rows][32 words] of each core; state: 4 units) -> shim S2MM 0
```

The broadcast keeps the 4 cores of a column in step (a shared buffer read by
4 channels could be lapped). Shim BDs: 5 MM2S (one for all rounds each, the
d3 dimension stepping the head), 2 per round on S2MM 0 (o, then state), BDs 2 .. 13
for them, 15 is the trace's. One S2MM channel carries all the output (1 GB/s at most);
this leaves S2MM 1 free for the trace sink and saves 4 BDs a column.
A core's rounds, first round and row are constants of its kernel call; L (of the pass) is the
one RTP word; its scratch is a design buffer. `chunk_model.py` is the numpy model of
the chunked (WY) form.

## Interface

`host/gdn_prefill_seq.hpp`:

```cpp
std::make_unique<gdn_prefill::metadata>(L, ab_row, qkv, ab, ab_w, S, o);   // program gdn_prefill/gdn_prefill, any L >= 1
void gdn_prefill::sequence(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o);
```

Lp = 16 ceil(L / 16): rows L .. Lp-1 of qkv and ab are read (the kernel does not use them), of o written (zeros).
L >= 1 with no upper limit (passes of 4064 tokens; `NOTES.md` section 7 lists the BD fields).

| Bind | layout |
|---|---|
| qkv | `[Lp][8192]` bf16, conv1d's output |
| ab | `[Lp][ab_row]` bf16, alpha cols 0..31, beta 32..63 (bf16 as the model); ab_row = 64, or `dqmm::kRoundCols` for the dqmm_ab app's y |
| ab_w | `gdn_decode::pack_ab_w` records (only A, dt_bias of each are read) |
| S | `[32][4][128 k][32 v]` fp32 (`gdn_state_at`), in place |
| o | `[Lp][4096]` bf16 |

## Run

```
make -C gdn_prefill/bf16 test [ARGS="--L 1,2,5,8,15,16,31,32,33,100,256,2048,2048s,4095,4096,4097,8192,16384 --calls 100"]
                               # NPU vs the fp64 recurrence; an L with the suffix s uses slow gates
make -C gdn_prefill/bf16 trace      # build/trace/gdn_prefill/: studio.html, summary.txt, funcs.txt (L 128, column 0)
make -C gdn_prefill/bf16 dataflow   # build/trace/gdn_prefill/dataflow.html (no run)
```

`GP_DIAG=1` in the environment of the test prints the o error by token, by head and by column of a unit.

The test checks o and S against the fp64 recurrence (o rounded to bf16): cosine >= 0.99999 and relative L2 <= 1e-3;
then 3 calls (cold + 2 reruns) on one state (L <= 256); then the timing: 1 cold call + `--calls` reruns, run once untimed,
o poisoned, run timed, o and S finite and no poison left. The rows after L in qkv and ab are NaN: a kernel that uses them fails.

---

# gdn_prefill_mxint8

The gated delta rule prefill (Qwen3.6 linear attention) with MXINT8 q, k, v inputs (the conv1d_mxint8 output,
33-B blocks). Output o is MX36 `[ceil32(L)][V_HEADS DV / 32][36]` (the rms_gated input format; rows >= L are zero).
State S is fp32. o bytes and S bits are equal to the CPU model `host/gdn_prefill_mxint8_ref.hpp` + `round_mx36`.
Design notes, results and open items: `NOTES.md`. The chunk math is in `../bf16/README.md` and its NOTES.md.

## Program
| Program | Design | Sequence | Kernel |
|---|---|---|---|
| `gdn_prefill_mxint8` | `iron/gdn_prefill_mxint8_design.py` | `host/gdn_prefill_mxint8_seq.hpp` | `kernel/gdn_prefill_mxint8.cc`, `kernel/asm/*.s` |

- The core dequantizes each pop of 4 MX blocks with an identity MX MMAC (`deq_block`, asm leaf `gdn_deq_asm`),
  runs the chunk math (forward substitution in the asm leaf `gdn_sub_asm`, make_pieces k loop in `gdn_pieces_asm`),
  and writes o as MX36 (`o_chunk`).
- L is a run-time value. The runtime sequence runs on uC 0 (single uC). `rerun = true`.
- Speed (2026-11-25, HW): L 1 72.6 us, L 2048 3465.4 us, L 32768 55104.7 us; 0.83-0.97 x the bf16 twin (NOTES.md §3).
- `cfg/` holds copies of the configs of this op, gdn_prefill and gdn_decode (the test builds gdn_prefill too).

## Run
```
make -C gdn_prefill/mxint8 package
flock /tmp/npu_hw.lock make -C gdn_prefill/mxint8 test
```
The test checks o and S against an fp32 CPU reference (o cos >= 0.999, rel L2 <= 3e-2; S cos >= 0.9999,
rel L2 <= 1e-2), bit-exact against the CPU model, and times the op against gdn_prefill (bf16).
`--L 1,33,1024x2` picks cases; `AxN` runs N chained calls.
