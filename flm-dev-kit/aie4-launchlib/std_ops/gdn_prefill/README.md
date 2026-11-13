# gdn_prefill — the gated delta rule over L tokens, 12 cores

Per v head h (32) and token t, with q, k l2-normed and rounded to bf16 (q also
times bf16(1/sqrt(128))), v head h using q, k head h/2:

```
decay = exp(A softplus(a + dt_bias)),  beta = sigmoid(b)       (on the cores, from the raw a | b)
u = beta v - (beta decay) S^T k;   S = decay S + k u^T;   o = S^T q      S fp32 [128 k][128 v]
```

Kernel: FLM_Xclbin_AIE4 `gated_deltanet/kernel/gdn.cc` (prefill path: S = c S~
within a unit, 6 MACs a row at II 6, S^T k of the next token in the same pass),
plus decay / beta / 1/decay per block from decode_block's `ab_finish` (no
vector exp or log on AIE4: exp2 from mul/add, ln(1+e) as a series).
`cpux::gdn_recurrence(..., scaled = true)` is its model. A core's rounds,
first round and row are constants of its kernel call; L is the one RTP word;
its scratch is a design buffer.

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
mem MM2S 4 / 9 -> cores 2p, 2p+1 slot by slot (units 4m+2p, +1 = head 2m+p) -> shim S2MM p
```

The broadcast keeps the 4 cores of a column in step (a shared buffer read by
4 channels could be lapped). Shim BDs: 5 MM2S (one for all rounds each, the
d3 dimension stepping the head), 2 per round per S2MM (o, then state) = 27.

## Interface

`host/gdn_prefill_seq.hpp`:

```cpp
void gdn_prefill::sequence(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o);
```

Lp = 16 ceil(L / 16): rows L .. Lp-1 of qkv and ab are read, of o written (zeros).

| Bind | layout |
|---|---|
| qkv | `[Lp][8192]` bf16, conv1d's output |
| ab | `[Lp][ab_row]` bf16, alpha cols 0..31, beta 32..63 (bf16 as the model); ab_row = 64, or `dqmm::kRoundCols` for the dqmm_ab app's y |
| ab_w | `gdn_decode::pack_ab_w` records (only A, dt_bias of each are read) |
| S | `[32][4][128 k][32 v]` fp32 (`gdn_state_at`), in place |
| o | `[Lp][4096]` bf16 |

## Measured (2026-10-29, `make run_gdn_prefill`, 2 runs of the final build)

Random state, qkv, a|b against `cpux::decay_beta` + `cpux::gdn_recurrence(scaled)`:

| L | o rel L2 | S rel L2 | us / call (runlist of 4, best) | us / token |
|---:|---:|---:|---:|---:|
| 1 | 7.5e-8 | 5.3e-8 | 64 - 65 | |
| 16 | 1.6e-5 | 2.1e-7 | 106 | 6.6 |
| 37 | 4.4e-5 | 3.9e-7 | 210 - 211 | 5.7 |
| 256 | 6.9e-5 | 4.6e-5 | 1250 | 4.88 |
| 2000 | 9.6e-5 | 1.8e-6 | 9642 - 9777 | 4.8 - 4.9 |
| 2048 | 9.6e-5 | 1.3e-6 | 9795 - 9896 | 4.8 |

**Peano** (since 2026-11-02 every kernel builds with Peano). 2026-11-11, `make test`,
us / call, best of 5, range over 5 runs, all PASS (o / S rel L2 unchanged by the rework):

| L | before | now | Chess (above) |
|---:|---:|---:|---:|
| 1 | 76 - 89 | 66 - 68 | 64 - 65 |
| 37 | 379 - 486 | 271 - 276 | 210 - 211 |
| 256 | 2237 - 2385 | 1561 - 1725 | 1250 |
| 2048 | 17,489 - 17,582 | 12,183 - 12,341 | 9795 - 9896 |

The token loops: Peano II 11 (token_step_scaled) / 15 (token_step) before,
6 / 12 now (Chess 6 / 7). Three causes: an index (`lo + i * LANES`) made a
serial address chain; one pointer for the read and the write of a state row
ordered the store of row i before the load of row i + 1 (II >= 9); and x held
in two vector registers left none to pipeline with (8 in all; Chess keeps it
in an accumulator register as a MAC operand, Peano does not). The kernel now
steps pointers, reads and writes the rows through two restrict pointers, and
reloads x from the stack each row (xp + i xstep, xstep = 0 so it cannot be
hoisted). The rest of the gap: the per-token scalar code in run_tokens and the
13-argument call of the token step, the fold path (token_step, rare), and
pipeline fill a token.

(The build with the scratch as statics ran L = 2048 in 9567 us and L = 1 in
71 us: the DM rewrite costs small calls more than the 2.5% it saves here.)

Compute-bound: ~830 cycles per unit-token, 6 units on column 0's cores (5
on the others). The old 6-core image was 12-14 us/token. Beyond this, the
chunked (WY) form of the delta rule on the MMAC is the way down.
