# conv1d — causal depthwise conv1d + SiLU (gated DeltaNet's short conv), 12 cores

`y[t][c] = silu(sum_k w[k][c] xs[t+k][c])`, `xs = [state (3 rows); x (L rows)]`,
8192 channels (q | k | v), kernel 4, `w[3]` on the newest row; the last 3 rows
of `xs` go back into the conv cache. One app for decode (L = 1) and prefill
(any L up to 4095). Kernel: FLM_Xclbin_AIE4 `conv1d/kernel/conv1d.cc` (rows in
pairs, VEXP2 SiLU with a cubic reciprocal step); the channel width is a
constant of each core, L the one RTP word; the fp32 row scratch is a design
buffer (every call rewrites a core's DM image, statics included).

## Floorplan

Core r of column c takes `W_c` channels from `base[c] + r W_c`: W = 704 on
column 0, 672 on columns 1 and 2 (bases 0, 2816, 5504). Cores 2p, 2p+1 are a
pair: adjacent channels, so their rows side by side are one run of a y row.

```
shim c MM2S r --> w [4][W], state [3][W], x [L][W] --> core r S2MM 0 (w once, ring of 8 row slots)
core r MM2S 0 --> L y rows, 3 state rows --> mem c S2MM y_in(r) = 2, 3, 6, 7 (2 slots)
mem c MM2S 4 / 9 --> pair p's rows in turn --> shim c S2MM p --> y [L][2W], state [3][2W]
```

The mem tile only merges the 4 cores' rows onto the 2 shim S2MM channels
(mem switch: from the cores only S2MM {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7}).

## Interface

`host/conv1d_seq.hpp`:

```cpp
void conv1d::sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out);
```

| Bind | layout |
|---|---|
| x | `[L][8192]` bf16, qkv (q 2048 \| k 2048 \| v 4096) |
| w | `[4][8192]` bf16, `ssm_conv1d.weight` as q4nx stores it |
| state_in, state_out | `[3][8192]` bf16, the engine's "conv" cache; may be the same Bind |
| y | `[L][8192]` bf16 |

48 shim BDs (3 per MM2S, 2 per S2MM), 12 RTP words (L) + 12 lock writes.

## Measured (2026-10-29, `make run_conv1d`, 3 runs)

Random inputs against `cpux::conv1d_silu` (max 1 ulp); state in place.

| L | y rel L2 | state | us / call (runlist of 16, best) |
|---:|---:|---|---:|
| 1 | 6.8e-4 | exact | 28.9 - 29.2 |
| 2 | 7.4e-4 | exact | 28.8 - 29.1 |
| 37 | 7.0e-4 | exact | 43.2 - 43.5 |
| 256 | 7.1e-4 | exact | 136.1 - 136.4 |
| 2048 | 7.1e-4 | exact | 871 - 929 (0.45 us/token; 2.35 ms on the old 4-core image) |

**Peano** (since 2026-11-02 every kernel builds with Peano). 2026-11-11, `make test`
(`host/test_conv1d.cpp`: reference inline at `conv1d::D`, any config), us / call, best of 5,
range over 5 runs, all PASS (y rel L2 and state unchanged by the loop rework):

| L | before (pointer-free loops) | now |
|---:|---:|---:|
| 1 | 28.2 - 28.7 | 27.6 - 28.0 |
| 37 | 65.3 - 65.9 | 45.9 - 46.3 |
| 256 | 295.2 - 296.5 | 158.0 - 158.6 |
| 2048 | 2179 - 2208 | 1080 - 1112 |

Peano did not pipeline the old loops: an index (`v + i`) made each load wait on
a shifted offset (copy II 6, conv_row2 II 22), and one SiLU vector a step
found no schedule (40 cycles, no overlap). Now the loops step pointers
(conv_row2 II 12, copy II 1) and silu_row does 4 vectors a step (54 cycles,
13.5 a vector; Chess ~10). The rest of the gap to Chess is that SiLU loop.

L = 1 is all fixed cost: the program switch (~14 us) and the sequence on the
uC (measured: ~0.08 us a write32, ~0.18 us a shim BD write, ~0.26 us pushed).
L = 2048 moves 64 MB; its spread follows the host's memory load.

## Decode

gdn_decode's `sequence_fused` does the decode conv itself; this app is for
prefill (it still runs L = 1).
