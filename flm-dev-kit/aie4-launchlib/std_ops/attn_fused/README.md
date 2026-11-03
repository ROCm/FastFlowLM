# attn_fused — decode: q / k norm + rope, K / V cache write and attention in one call

```
qkv row [9216] at pos -> q, k = rope(rmsnorm(.) * norm); K, V cache row pos = k, v;
out[16][256] = sigmoid(gate) * softmax(q K[0..pos]^T / 16) V[0..pos]
```

qk_norm_rope (L = 1) followed by attn, as one app: it saves one call
switch (~13.5 us) and qk_norm_rope's own sequence per attention layer per token.
The existing apps are unchanged.

## Floorplan

The config sets the heads (`config.toml`: Qwen3.6-35B, 2 kv heads of 8 q
heads). The design also has a floorplan for 4 kv heads of 4 q heads
(Qwen3.5-4B, below). The floorplan for 2 kv heads:

- Norm cores (2, 1) and (2, 3), one per kv head g. Each takes its 8 q heads,
  k head g and v head g, the norms and the rope row, all as one mem tile
  buffer. It sends q | k | v back to shim 2 S2MM g: q into `out` (scratch
  until the result lands), k and v into the cache rows at pos.
- Attention: attn's flash decoding on the other 10 cores, 5 units per kv
  head. Block b goes to unit b % 5: columns 0 and 1 hold two units each,
  column 2 one. Merge chain: (2, 2g) -> (1, 2g+1) -> (1, 2g) -> (0, 2g+1) -> (0, 2g),
  and the last core applies the gate. Kernel: `kernel/attn_fused.cc` on
  `attn/kernel/attn_core.hpp`. PM is 14960 B; the BD words moved to the
  norm core.

```
shim 2 MM2S 0: pos, q 0..7, k0, v0, norms, rope | q (normed) | K0 -> mem 2 S2MM 0 -> MM2S 1 -> norm core (2, 1)
shim 2 MM2S 2: q 8..15, k1, v1, norms, rope | K1                 -> mem 2 S2MM 4 -> MM2S 3 -> norm core (2, 3)
norm core g MM2S 0 -> shim 2 S2MM g: q half -> out, k -> K row pos, v -> V row pos
other streams: as attn (columns 0, 1: super-blocks of 2 blocks every 5; column 2: one block every 5)
```

### 4 kv heads (Qwen3.5-4B)

- Norm cores (2, 1) and (2, 3), two kv heads each (8 q heads, 2 k, 2 v). Each
  writes q | k | v to shim 2 S2MM i: q into `out`, then 4 cache rows.
- Attention: 2 units per kv head, both in one column: heads 0, 1 in column 0
  and heads 2, 3 in column 1, head h of the column on rows 2h, 2h+1. Chain
  (c, 2h+1) -> (c, 2h) -> shim c S2MM h. Cores (2, 0) and (2, 2) are idle.
- Each column of attention gets one contiguous K / V stream for each of its 2
  heads (shim MM2S 0..3). Column 2 has only the norm streams.
- The kernels take GROUP = 4 q rows. One call does all 4 kv heads.

Columns' heads and units are in `COL_HEAD0`, `COL_UNIT0`, `COL_UNITS`
(`attn_fused_params.hpp`); the kernel, the norm kernel (K / V lengths) and the
sequence read them.

## Position independence

The sequence is built once for kv_rows. Core (2, 1) gets pos first. From the
rope, K and V base addresses (`rtp_write_bd_address`) and kv_rows it computes:

- the rope row address (both norm cores);
- the four cache-row addresses;
- the three columns' K / V stream lengths.

The uC waits on its lock, copies the words into the BDs and pushes the rope
reads and the cache-row writes. It then waits for those writes (tokens) before
it pushes q (read back from `out`), the gate and the K / V streams. The row at
pos is read back with its block.

## Sequence

```cpp
#include "attn_fused_seq.hpp"
attn_fused::decode(rt, kv_rows, pos, qkv, norm, rope, k_cache, v_cache, out);   // app "attn_fused"
```

| Bind | layout |
|---|---|
| pos | int32 pos (cache row) at word 0, int32 rope_offset at word 1 (rope row = pos + rope_offset; 0 for plain text); 8 words read |
| qkv | bf16: q [Q_HEADS][256], gate [Q_HEADS][256], k [KV_HEADS][256], v [KV_HEADS][256] (35B: 9216) |
| norm | [q_norm 256, k_norm 256] bf16 |
| rope | [>= pos + 1][64] bf16 (cos, sin per position), static |
| k_cache, v_cache | [KV_HEADS][kv_rows][256] bf16; rows 0..pos-1 read, row pos written; kv_rows % 64 == 0 |
| out | [16][256] bf16 (gated attention); also the q scratch during the call |

## Measured (2026-10-29, `make run_attn_fused`)

Random qkv row, norms, cache (rows past pos NaN). The check covers:

- the cache row at pos: k against `cpux::qk_norm_rope`, v exact;
- the row after pos: untouched;
- `out` against `cpux::attention` over the CPU's q and the cache with that row.

us/call is a runlist of 16 calls divided by 16. The separate-ops column is
qk_norm_rope + attn, measured alone.

| pos | out rel L2 | k row rel L2 | fused us/call | separate us |
|---:|---:|---:|---:|---:|
| 0 | 2.9e-3 | 3.5e-4 | 34.5 | 23.0 + 24.9 |
| 100 | 3.7e-3 | 1.5e-3 | 35.5 - 37.7 | 23.0 + 26.3 = 49.3 |
| 1000 | 3.8e-3 | 1.2e-3 | 49.3 - 49.8 | 23.0 + 40.2 = 63.2 |
| 4000 | 4.1e-3 | 1.2e-3 | 96.4 - 98.4 | 23.0 + 87.1 = 110.1 |
| 8000 | 4.1e-3 | 1.1e-3 | 163.3 | |
| 30000 | 4.4e-3 | 1.5e-3 | 515.3 | |

An empty call of this app costs 13.0 us. The norm stage puts ~10 us of serial
latency in front of the attention: pos -> BD words -> uC copies -> rope ->
norm -> cache-row write -> uC wait. At long context, 10 attention cores
instead of 12 are still DDR-bound.

## Measured: 4 kv heads (2026-11-02, Qwen3.5-4B config)

`make test CONFIG=.../qwen3_5vl_npu/config/attn_fused.toml OP_BLD=...`. The test
gets the reference from cpux (2 kv heads of 8 q heads): one call for each pair
of kv heads, each q head two times. One call a token. The chess build of the 4B
did two calls a token (68 / 104 / 210 us at pos 0 / 1000 / 4000).

| pos | out rel L2 | k row rel L2 | us/call |
|---:|---:|---:|---:|
| 0 | 2.8e-3 | 2.5e-4 | 38.2 - 39.4 |
| 1000 | 3.9e-3 | 1.4e-3 | 67.4 |
| 4000 | 4.0e-3 | 1.5e-3 | 159.2 |
| 8000 | 4.1e-3 | 1.3e-3 | 282.4 |
| 30000 | 5.9e-3 | 1.6e-3 | 931.3 |

At pos 30000 the call reads 123 MB of K / V (2 times the 35B): ~132 GB/s,
DDR-bound. The out error at long context is larger than for the 35B (4.5e-3):
a unit sums 2.5 times more blocks (UNITS 2, not 5).

