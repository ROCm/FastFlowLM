<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# gdn_decode — a linear-attention layer's middle for one decode token, one v head per core step, 12 cores

One call replaces conv1d (L = 1), the a | b projection, the gated delta rule and the gated norm:

```
conv     = silu(conv1d([conv_state; qkv_raw]))     conv_state <- its last 3 rows   (per head's q, k, v channels)
a, b     = x W_alpha[:, h], x W_beta[:, h];  decay = exp(A softplus(a + dt_bias)),  beta = sigmoid(b)
q, k     = l2norm(q), l2norm(k) (bf16), q *= bf16(1/sqrt(128))
w = S^T k, z = S^T q, u = beta v - (beta decay) w,  o = decay z + (k . q) u,  S' = decay S + k u^T
y        = bf16(rmsnorm_128(o) ssm_norm silu(z_gate))
```

The engine calls this op. The old C-kernel op of the same math was removed (git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/gdn_decode_old/`; the math file
`COMPUTE_FLOW.html` is there too). Agent notes, tries and numbers: [NOTES.md](NOTES.md).

## Floorplan

The unit of work is 1 v head. In round i, core r of column c does the v head
`12i + 4c + r`, `i < COL_NH[c]` (COL_NH = 3, 3, 2). QK_REP = V_HEADS / QK_HEADS v heads
share one q, k head: at QK_REP 2 the pair p of a column (cores 2p, 2p + 1) has one, at QK_REP 1 (Qwen3.5-2B, since
2026-11-16) each core has its own and the pair's output channel also writes back the odd core's q|k conv state. The header of
`iron/gdn_decode_design.py` has the full channel map and the lock scheme.

```
shim MM2S 0 --> mem S2MM 0: q|k rows (raw, state, w) of all rounds -> area A_QK; ab, S of core 0
shim MM2S 1 --> mem S2MM 1: v rows (raw | z, state, w) of all rounds -> area A_V; ab, S of core 1
shim MM2S 2 --> mem S2MM 4: ab, S of core 2
shim MM2S 3 --> mem S2MM 5: stage 0 (x, ssm_norm, A | dt_bias); ab, S of core 3
mem MM2S r  --> core r S2MM 0: per head the S (4 slabs), then the head input (q|k set, v set + z, ab)
mem MM2S 5  --> all cores S2MM 1: stage 0
core r stream --> mem S2MM 2, 3, 6, 7: per head S' (4 slabs), then a tail (y, new conv state of the q|k and v set);
      S' of all its heads into a buffer of the core, the tails into a buffer of the pair (write-behind)
mem MM2S 4 / 9 (pair 0 / 1) --> shim S2MM 0 / 1: per round S' of the 2 heads of the pair (128 KB in a row in DDR);
      when all tails are in: y, the q|k state (even core), the v state (both cores)
```

One shim BD a part for all rounds of a column (13 inputs + 8 outputs = 21 a column, 63 a launch), all queued at
the start; the sequence waits only on the 2 output tokens of each column. All actions run on uC 0 (no `seq.uc()`):
the tokens of all shims go to the controller of column 0. The core never waits for its output: S' goes
into a mem tile buffer (3 MiB; the op uses ~1.7 MB a column). The q|k and v areas have 4 readers (the 4 cores); the
design header explains why a reader cannot take the token of a slower reader (the S BD is the first of a reader's launch).
The last stream word of a launch has TLAST (`put_last_word`): the next program needs it (NOTES.md section 7).

## Interface

`host/gdn_decode_seq.hpp`:

```cpp
void gdn_decode::pack_ab_w(uint32_t *ab_w, const uint16_t *alpha, const uint16_t *beta,
                           const float *A, const float *dt_bias);
void gdn_decode::sequence_fused(npu_utils::npu_sequence &seq, Bind qkvz, Bind conv_w, Bind conv_state,
                                Bind x, Bind ab_w, Bind S, Bind ssm_norm, Bind y);
struct gdn_decode::metadata;   // the same arguments; program "gdn_decode/gdn_decode"
```

| Bind | layout |
|---|---|
| qkvz | bf16: the qkv projection's row (`ROW_LEN` = 2 QK_HEADS DK + V_HEADS DV = 8192 at the model), then z (V_HEADS DV) at `Z_OFFSET` (config.toml, 10240) |
| conv_w | `[TAPS][ROW_LEN]` bf16, `ssm_conv1d.weight` as q4nx stores it |
| conv_state | `[TAPS - 1][ROW_LEN]` bf16, in place |
| x | `[D]` bf16, the input norm row |
| ab_w | `[V_HEADS][ABW_WORDS]` words from `pack_ab_w` (q4nx's alpha / beta `[D][V_HEADS]` bf16, A, dt_bias); gdn_prefill reads A, dt_bias from it too |
| S | `[V_HEADS][4][128 k][32 v]` fp32, in place |
| ssm_norm | `[DV]` bf16 |
| y | `[V_HEADS DV]` bf16, out_proj's input |

z sits in `qkvz` so that one shim BD reads v and z. The engine arena (`activations`) keeps the parts "qkv" and "z" 4 KiB
aligned in reserve order, so z is `Z_OFFSET` bf16 after qkv there (ATT_QKV 9216 padded to 10240). The op runs as a
`rerun` (`meta->rerun = true`: no once-only BD). A kernel takes at most 6 buffer arguments: the Binds share BOs.

## Build and test

```
make package
make test      # cold, chain and rerun checks against the CPU, timing (the header of host/test_gdn_decode.cpp); then mvm after the op
make trace     # build/trace/gdn_decode/{studio.html, summary.txt, funcs.txt}: cores 0_2, 0_3 + the mem tile of column 0
make dataflow  # build/trace/gdn_decode/dataflow.html (no run)
# other shapes (V_HEADS 12, 24, 36, 48; QK_HEADS = V_HEADS / 2; Z_OFFSET 12288 at 48): a folder with gdn_decode.toml (the config),
# conv1d.toml and conv1d/bf16 (a copy of conv1d/bf16/build); the test maps the 35B data to the heads h % 32
make test CONFIG=/abs/dir/gdn_decode.toml OP_BLD=/abs/dir/gdn_decode
```

`iron/gdn_decode_design.py --trace-size N` makes the traced build: no launch routes, all tokens to column 0
(the aiecc sequence waits on uC 0), and one launch (a copy of `host/gdn_decode_seq.hpp`: change both together).
`host/trace_gdn_decode.cpp` runs it with plain XRT against the CPU.

## Numbers (HW, `make test`; the tables and the tries are in NOTES.md)

`make test` runs 1 cold call (against the CPU), a chain of 101 calls (against the CPU chain), and the timed runlist: 1 cold call +
100 reruns, once untimed, then from the start state with y poisoned, timed 5 times (its outputs must equal the chain's bit for
bit). us a call, rerun median of 5 runs of 101 calls; warm = 20 calls without rerun (reset and state load in each call, as the engine).

| V_HEADS | rerun us (2026-11-09) | warm us |
|---|---:|---:|
| 12 | 22.9 | 29.3 |
| 24 | 39.5 | 45.3 |
| 32 (the model: 3, 3, 2 rounds a column) | 46.9 (2026-11-12: 47.5; before the work of 11-09: 57.6) | 53.2 (2026-11-12: 53.8) |
| 36 | 53.7 | 59.6 |
| 48 | 68.8 | 76.2 |

Accuracy at 32 heads (CPU fp32/fp64 reference): y rel L2 2.41e-03 (cosine 0.9999971), S rel L2
5.00e-04 (cosine 0.9999999), conv state bit-exact; the 101-call chain: y 2.44e-03, S 1.51e-03.

Bound: DDR. About 4.65 MB a call (S 2 MiB in and out, ab_w 0.26 MB) plus ~11.6 us of launch is 45.6 us at the 137 GB/s of pure reads;
the call moves 122 - 132 GB/s of mixed traffic. The cores are not the bound (`make trace`: they run 20 - 22k of the 56k cycles of
the traced launch; the hot loops are at the slot bound).

Limits: QK_REP = 2, V_HEADS 12 to 48. Only the model shape is checked against the CPU.
