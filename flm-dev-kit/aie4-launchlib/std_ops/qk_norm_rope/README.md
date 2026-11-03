# qk_norm_rope — q / k RMSNorm + partial rope, k and v into the KV cache

```
qkv rows [L][9216] (q 16x256 | gate 16x256 | k 2x256 | v 2x256) at positions pos .. pos+L-1
  q  [L][16][256]  = rope(rmsnorm(q) * q_norm)       -> activations
  K cache rows pos.. (head-major [2][kv_rows][256])  = rope(rmsnorm(k) * k_norm)
  V cache rows pos..                                 = v
```

Rope: rotate-half on dims 0..63, theta 1e7, cos | sin per position from a
**static table** `[positions][64]` bf16 the host fills once (row p = cos(p f_j),
j < 32 | sin(p f_j), HF's fp32 angle rounded to bf16). Arithmetic is
FLM_Xclbin_AIE4's qk_norm_rope kernel (norm weights as q4nx stores them, i.e.
already 1 + w; Quake rsqrt + 2 Newton steps).

## Floorplan (all 12 cores)

Column c takes rows `[qr_row0(L, c), + qr_rows(L, c))` (L split in 3).

```
shim MM2S 0 -> q rows        -> mem S2MM 2 (6 slots) -> MM2S r   -> core r S2MM 0   (r = 0..2: rows 3j + r)
shim MM2S 1 -> q_norm, rope  -> mem S2MM 3 (6 slots) -> MM2S 5+r -> core r S2MM 1
core r MM2S 0 -> q row -> mem S2MM 0/1/4 -> MM2S 4 (cores 0,1,2 in turn) -> shim S2MM 0 -> q
shim MM2S 2 -> pos, k0 rows, k1 rows, v0 rows, v1 rows -> core 3 S2MM 0 (3 row slots)
shim MM2S 3 -> k_norm, rope, rope                      -> core 3 S2MM 1
core 3 MM2S 0 -> K0, K1, V0, V1 rows -> shim S2MM 1 -> caches (4 BDs in turn)
```

## Position independence

The sequence is built per L only. What depends on pos is 6 shim BD addresses
per column (rope rows for cores 0..2 and core 3, the K0, K1, V0, V1 cache rows):

1. The sequence writes those BDs unpushed; column 0's carry the tensors' base
   addresses as XRT patched them. `actions::rtp_write_bd_address` copies the
   rope, K and V bases (BD words 1, 0) into core (0, 3)'s RTP.
2. Core (0, 3) gets pos as the first item of its k stream (`pos` buffer, word 0),
   computes every column's addresses (64-bit add, the BD's upper word bits kept),
   writes them to `qr_bdw_0_3` and releases `qr_bdw_lock_0_3`.
3. The uC waits on that lock (`Rt::lock_acquire`: MASK_POLL on the lock request
   address), copies 2 words per BD (`actions::npu_addr_to_addr`: READ_32 /
   WRITE_32_D) and pushes the BDs.

No host address arithmetic; the host writes only pos.

## Rope rows (M-RoPE)

- Word 1 of the pos block is a signed **rope_offset**. The rope rows are
  `pos + rope_offset + t` of the static table (core (0, 3) adds it). It is 0
  for plain text and the M-RoPE shift for text after an image; the cache rows
  stay `pos + t`.
- `rope_per_chunk = true`: the rope Bind is this call's own `[L][64]` table,
  row t for row t, read at fixed addresses (no rope copy). Use it for image
  chunks whose rows mix t / h / w frequencies (frequency j at position t, h, w
  for j % 3 = 0, 1, 2).

## Sequence

```cpp
#include "qk_norm_rope_seq.hpp"
qk_norm_rope::sequence(rt, L, kv_rows, pos, qkv, norm, rope, q, k_cache, v_cache,
                       /*rope_per_chunk=*/false);
```

| Bind | layout |
|---|---|
| pos | int32 pos (cache row) at word 0, int32 rope_offset at word 1; 8 words are read (32 B) |
| qkv | [L][9216] bf16 |
| norm | [q_norm 256 \| k_norm 256] bf16 |
| rope | static [>= pos + rope_offset + L][64] bf16; with rope_per_chunk the chunk's own [L][64] |
| q | [L][16][256] bf16 out |
| k_cache, v_cache | [2][kv_rows][256] bf16; rows pos .. pos+L-1 written, nothing else |

L in 1..4095; pos + L <= kv_rows.

## Measured (2026-10-28, `make run_qk_norm_rope`, kv_rows 4160)

Random qkv, norm weights 0.8..1.2; checked against `cpux::qk_norm_rope`
(q, k rel L2), v bit-exact, the cache rows just before and after untouched.
us/call = a runlist of 16 calls (the first a chain_start, ~36 us) / 16.

| L | pos | q rel L2 | k rel L2 | v | us/call |
|---:|---:|---:|---:|---|---:|
| 1 | 100 | 1.1e-3 | 1.0e-3 | exact | 23.2 |
| 1 | 1000 | 1.3e-3 | 1.5e-3 | exact | 23.0 |
| 1 | 4000 | 1.3e-3 | 1.4e-3 | exact | 23.1 |
| 37 | 5 | 1.1e-3 | 1.1e-3 | exact | 40.3 |
| 256 | 0 | 1.2e-3 | 1.2e-3 | exact | 81.7 |
| 256 | 300 | 1.3e-3 | 1.3e-3 | exact | 79.3 |
| 1024 | 0 | 1.3e-3 | 1.3e-3 | exact | 247.3 |
| 1024 | 2000 | 1.3e-3 | 1.3e-3 | exact | 247.7 |
| 2048 | 60000 (kv_rows 131136) | 1.4e-3 | 1.4e-3 | exact | 469.9 |
| 1 | 131000 (kv_rows 131136) | 1.4e-3 | 1.2e-3 | exact | 23.0 |

2026-10-29, rope variants (all PASS): L 1 at pos 1000 with offset -300, at
pos 500 with offset +2000, L 256 at pos 300 with offset -200: against
cpux::qk_norm_rope at positions pos + offset + t. L 256 at 300 and L 37 at 5
with a per-chunk M-RoPE table (t fixed, h / w over a 16-wide grid): against a
reference in the test with cpux's arithmetic on any cos / sin row, q / k rel
L2 1.0-1.3e-3, the same times as plain text.

The rel L2 is the kernel rounding the normed row to bf16 before rope (the
CPU reference keeps it fp32), as in FLM_Xclbin_AIE4. L = 1024 moves ~20 MB
(q in / out 16 MB, k, v, rope): ~81 GB/s. An empty call of this app costs
12.3 us (test_overhead), so L = 1 spends ~10 us on the sequence (the pos ->
address round trip through core (0, 3) is on its critical path) and the work.

## Other configs (Qwen3.5-4B: KV_HEADS 4, row 10240)

Shim BDs 16..31 (MM2S 2 / 3, S2MM 1) hold param, one k / v input BD (all k
heads, then all v heads: sizes {2 KV_HEADS, n, HEAD_DIM}), k_norm, k rope and
2 KV_HEADS output BDs. The test takes its shapes from the op's params.

2026-11-02, `make test CONFIG=FLM_DLL/detail/aie_next/qwen3_5vl_npu/config/qk_norm_rope.toml OP_BLD=...`,
all PASS (q / k rel L2 0.9-1.5e-3, v exact). us/call: L 1 24-26, L 64 59,
L 256 108-113, L 1024 360, L 2048 673-678 (pos 0 and 60000). Core 3 does 8
heads a row (35B: 4), so it is the limit at large L.
