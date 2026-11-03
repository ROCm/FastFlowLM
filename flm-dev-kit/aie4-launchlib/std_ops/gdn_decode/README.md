# gdn_decode — a linear-attention layer's middle for one decode token, 12 cores

One call replaces conv1d (L = 1), the gated delta rule and the gated norm:

```
conv     = silu(conv1d([conv_state; qkv_raw]))     conv_state <- its last 3 rows   (per head's q, k, v channels)
a, b     = x W_alpha[:, h], x W_beta[:, h];  decay = exp(A softplus(a + dt_bias)),  beta = sigmoid(b)
q, k     = l2norm(q), l2norm(k) (bf16), q *= bf16(1/sqrt(128))
w = S^T k, z = S^T q, u = beta v - (beta decay) w,  o = decay z + (k . q) u,  S' = decay S + k u^T
y        = bf16(rmsnorm_128(o) ssm_norm silu(z_gate))
```

Arithmetic: the conv1d app's (fp32 conv, VEXP2 SiLU), decode_block's `gdn.cc` /
`gdn_stream.hpp` streaming step (loops pipelined, not unrolled: 5.5 KB of
program) and `ab_finish`, the rms app's gated norm. Model: `cpux::conv1d_silu`,
`decay_beta`, `gdn_recurrence(scaled = false)`, `gated_norm`, and the a | b
projection in the test with the D of the config (`cpux::alpha_beta` has D = 2048).

## Floorplan

Core r of column c takes v heads 12c + r + 4i, i < nh (nh = 3, 3, 2). Quad i
of a column = heads 12c + 4i .. +3; pair p (cores 2p, 2p+1) has heads
12c + 4i + 2p, +1, which share q, k head g. A column's channels (its 2nh q, k
heads, 4nh v heads) are read once and gathered per pair in the mem tile.

```
shim MM2S 1 --> q|k rows (raw, state 0..2, w 0..3) of the column; core 1's ab_w, state --> mem S2MM 1
shim MM2S 2 --> v rows (raw, state 0..2, w 0..3, z); x, ssm_norm; core 2's ab_w, state  --> mem S2MM 4
mem MM2S 2 / 3 (pair 0 / 1) --> x, ssm_norm, the pair's q|k and v rows per quad --> cores' S2MM 1
shim MM2S 0 / 3 --> core 0 / 3 S2MM 0;  mem MM2S 0 / 1 --> core 1 / 2 S2MM 0: ab_w once, state slabs (ring of 3)
core r stream --> per head 4 S' slabs, then a tail: y, its conv state share --> mem S2MM 2, 3, 6, 7
      (even core: the pair's q|k channels, odd core: the pair's v channels, 3 rows x 256)
mem MM2S 9 --> per quad slab j of cores 0..3 in turn (heads h..h+3: one run of S) --> shim S2MM 1
mem MM2S 4 --> per quad y of cores 0..3, then the conv state shares --> shim S2MM 0
```

The conv state is read by the column loaders at the start and written by
the tails after: a column only touches its own channels. Shim BDs: 29 per
column (16 + 13 per bank pair); a mem tile channel takes 16 BDs at most, so
S' and the tails leave on separate channels.

## Interface

`host/gdn_decode_seq.hpp`:

```cpp
void gdn_decode::pack_ab_w(uint32_t *dst, const uint16_t *alpha, const uint16_t *beta, const float *A, const float *dt_bias);
void gdn_decode::sequence_fused(npu_utils::npu_sequence &seq, Bind qkv_raw, Bind conv_w, Bind conv_state, Bind x, Bind ab_w,
                                Bind S, Bind z, Bind ssm_norm, Bind y);
```

| Bind | layout |
|---|---|
| qkv_raw | `[8192]` bf16, the qkv projection's row |
| conv_w | `[4][8192]` bf16, `ssm_conv1d.weight` as q4nx stores it |
| conv_state | `[3][8192]` bf16 ("conv" cache), in place |
| x | `[2048]` bf16, the input norm row |
| ab_w | `[32][2064]` words from `pack_ab_w` (q4nx's alpha / beta `[2048][32]` bf16, A, dt_bias); gdn_prefill reads A, dt_bias from it too |
| S | `[32][4][128 k][32 v]` fp32 (`gdn_state_at`), in place |
| z | `[4096]` bf16, the z projection's row |
| ssm_norm | `[128]` bf16, as q4nx stores it |
| y | `[4096]` bf16, out_proj's input |

A kernel takes at most 6 arguments (aiebu patches only 0..6): the Binds must
share BOs (the test uses 3: activations, weights, cache).

## Measured (2026-10-29, `make run_gdn_decode`, 3 runs)

Random inputs against the CPU chain: conv state bit-exact; y rel L2 2.4e-3,
S rel L2 5.0e-4. Fed the conv the NPU computes (the conv1d app on the same
inputs), the CPU rule + norm match to y 6.6e-5, S 6.7e-8: the rest is the
SiLU approximation's 1 ulp in the conv, as with the separate conv1d app.

| | us / call (runlist of 16, best) |
|---|---:|
| fused (this app) | 54.3 - 54.4 |
| before: conv1d (29) + gdn_decode (54) + gated norm, three calls | ~83 + the norm's call |

The output BDs are pushed after every column's input BDs (3 us better than
column by column).

## Not done

- 87 shim BDs at ~0.26 us each are now most of a call beside the 4 MB of state.
