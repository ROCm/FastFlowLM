<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# attn_fused — decode: q / k norm + rope, K / V cache write and attention in one call

```
qkv row at pos -> q, k = rope(rmsnorm(.) * norm)        (HAS_QK_NORM; else q, k = rope(.))
K, V cache row pos = k, v
out[16][256] = sigmoid(gate) * softmax(q K[0..pos]^T / 16) V[0..pos]     (HAS_GATE; else no sigmoid(gate) factor)
```

qk_norm_rope (L = 1) followed by attn, as one app: it saves one call switch (~13.5 us) and qk_norm_rope's own
sequence per attention layer per token. Agent notes, tries and the audit: [NOTES.md](NOTES.md).

## Program

| program | entry point | for |
|---|---|---|
| `attn_fused_s` | `attn_fused_s::decode` / `attn_fused_s::metadata` | each pos up to kv_rows - 64; HEAD_DIM 256; KV_HEADS 2 or 4 (both tested on HW) |

The old programs `attn_fused` (2 norm cores) and `attn_fused_r` (rerun variant) were removed (git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/attn_fused/`).

## Config: sizes and two flags (`config.toml`)

| key | Qwen3.6-35B | meaning |
|---|---|---|
| `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `ROPE_DIM`, `EPS` | 256, 16, 2, 64, 1e-6 | model sizes (HEAD_DIM 256; KV_HEADS 2: 5 units a head, KV_HEADS 4: 2 units a head; other sizes: the design stops) |
| `HAS_QK_NORM` | true | true: RMS norm with `q_norm \| k_norm` on q and k, then the rope. false: the rope only; the header has no norm weights, the sequence has one shim BD less, the kernel has no norm code |
| `HAS_GATE` | true | true: the qkv row is q \| gate \| k \| v and out = sigmoid(gate) * attention. false: the qkv row is q \| k \| v and out = attention |

The flags are build-time (the config makes `constexpr bool` in `attn_fused_s_params.hpp`): one build, one combination.
No RTP chooses the kernel. The output of the last core is written over the gate of its kv head, or over its q when there is
no gate (q is not used after the blocks); the DMA is the same in both cases (`HDR_IDX_OUT`).
`make test_flags` builds and tests all 4 combinations (`flag_configs/*.toml`).

## Floorplan

2 kv heads of 8 q heads (Qwen3.6-35B): 10 attention cores (of the 12 of 3 columns x 4 rows), 5 units for each kv head. Block b goes to unit
b % 5: columns 0 and 1 hold two units each, column 2 one. Merge chain: (2, 2g) -> (1, 2g+1) -> (1, 2g) -> (0, 2g+1) -> (0, 2g),
and the last core (unit 0) makes the output. Kernel: `kernel/attn_fused_s.cc` on `kernel/attn_core.hpp` (the block math)
and `kernel/attn_core_x.hpp` (merge, sigmoid, output).

- No norm cores. Each of the 10 attention cores gets the header of the call: [param \| rope row of the token]
  (`POS_WORDS` = 48 words), then [qkv row \| (q_norm \| k_norm)] (`HDR_WORDS`), 3 (2 with no norm) shim BDs a column on MM2S 0 in
  front of K of head 0. The core makes the (normed,) roped q and k of its kv head in the header, then does its blocks.
- The host writes the rope row of the token behind the param (the device does not read a rope table).
- Unit 0 of a head sends [new k row \| new v row \| out] from its header (3 core BDs): shim S2MM h takes 2 row BDs (their
  address is patched for pos) and the out BD. Core (c, 1) makes the BD words of the cache rows (RTP: the address of row 0,
  kv_rows) before its blocks.
- The block with key pos is read from DDR before the row is written; the kernel uses the new k and v row of the header there
  (`patch_k_row`, `patch_v_row`).
- Core (c, 0) of each column turns pos into the length of the column's K / V streams (LEN buffer and lock); the controller of
  the column copies it into the BDs.
- Each column runs the same sequence on its own uC: header, K / V BDs + length from core (c, 0) + 4 pushes; column 0 then the
  rows and the output.

```
shim c MM2S 0: param + rope row, qkv, (norms) | K0 -> mem c S2MM 0 -> MM2S r -> every attention core of the column (header),
                                                       then the K / V blocks of its unit
shim c MM2S 1..3: V0, K1, V1
core MM2S 0 -> the next core S2MM 0 (the partial), or (unit 0) shim c S2MM h: k row, v row (cache rows at pos), out
```

4 kv heads (Qwen3.5-4B, `config_4kv.toml`): 2 units per kv head, both in one column: heads 0, 1 in column 0 and heads 2, 3 in
column 1; chain (c, 2h+1) -> (c, 2h) -> shim c S2MM h; column 2 is idle; GROUP = 4 q rows. Columns' heads and units are in
`COL_HEAD0`, `COL_UNIT0`, `COL_UNITS` (`attn_fused_s_params.hpp`). Tested on HW with `attn_fused_s` (2026-11-12 night, all 4 flag combinations: PASS; numbers in NOTES.md section 9).

## Sequence

```cpp
#include "attn_fused_seq.hpp"
attn_fused_s::decode(rt, kv_rows, pos, qkv, norm, k_cache, v_cache, out);   // app "attn_fused/attn_fused_s"
```

| Bind | layout |
|---|---|
| pos | 16 int32 of param (pos at word 0, rope offset at word 1; the device reads word 0), then the rope row of the token: 64 bf16 (cos, sin) = row pos + rope_offset of the rope table; 48 words read. The host writes it for each token |
| qkv | bf16: q [Q_HEADS][256], gate [Q_HEADS][256] (HAS_GATE only), k [KV_HEADS][256], v [KV_HEADS][256] (Qwen3.6-35B: 9216; no gate: 5120) |
| norm | [q_norm 256, k_norm 256] bf16; not read with HAS_QK_NORM = false (bind any buffer) |
| k_cache, v_cache | [KV_HEADS][kv_rows][256] bf16; rows 0..pos-1 read, row pos written; kv_rows % 64 == 0, kv_rows >= 128 |
| out | [16][256] bf16 |

One sequence serves each pos up to kv_rows - 64.

## Measured (HW, 2026-11-12, `make test`, 35B sizes, warm calls: reset and state load, no PM write)

Random qkv row, norms, cache (rows from pos NaN). The check covers: the cache row at pos (k against the CPU reference, v
exact); the row after pos (untouched); `out` against `cpux::attention` over the CPU's q and the cache with that row. The
output is poisoned before the timed runs and checked after the last one. us/call = a runlist of 100 calls of the same app / 100,
median of 5 runs (earlier A/B runs, norm + gate):

| pos | us | out rel L2 / cos |
|---:|---:|---|
| 0 | 21.1 - 21.7 | 2.90e-3 / 0.9999958 |
| 63 | 20.0 - 20.2 | 3.72e-3 / 0.9999931 |
| 256 | 24.6 - 29.7 | 3.89e-3 / 0.9999925 |
| 1000 | 35.4 - 37.0 | 3.78e-3 / 0.9999929 |
| 4000 | 80.6 - 86.5 | 4.1e-3 / 0.99999 |
| 30000 | 463.8 - 468.9 | 4.4e-3 / 0.99999 |

6.4 us of each number are the warm kernel (reset and state load). An empty call of this app costs ~13 us. At pos 30000 the call
reads 61.5 MB of K / V: ~133 GB/s with the 13 us of the launch in it, at the DDR ceiling of 12 streams
(.github/memory/aie4-facts.md). Positions that `make test` lists: block ends, the first block of each column, all 5 units, the
end of the first group of 8 blocks of a unit, the last row of the cache, rope offsets.

The 4 flag combinations (`make test_flags`, 20 positions each, 2 x 20 calls): all PASS. Norm + gate: the same out and cache bits
as before the flags change. No gate: out rel L2 3.4e-3 at pos 1000 (0 at pos 0: out = v). No norm: k rel 0 (the rope on bf16 values).
Program memory (largest core image of 16128 B): norm + gate 14080 B; norm, no gate 13088; no norm, gate 13280; neither 12288.

## make trace, make dataflow

`make trace`: the call at TRACE_POS (2500: 40 blocks, the last one partial) with the 5 cores of kv head 0 and the mem
tile of column 0 traced (`trace.toml`, trace column 1), `build/trace/attn_fused_s/studio.html`, `summary.txt`, `funcs.txt`.
`make trace CONFIG=<abs>/flag_configs/<name>.toml OP_BLD=<abs build dir>` traces another flag combination. The trace build
runs its own runtime sequence (iron/attn_fused_s_design.py, end of `design()`): one uC, static (the lengths and the DDR
addresses of the cache rows are known, so no uC work), the host is `host/trace_attn_fused.cpp` (it also checks the result
against the CPU). The order of the DMA pushes is that of the host sequence, not its timing.
`make dataflow`: `dataflow.html` of the same build (no run).

---

# attn_fused_mxint8 — decode attention of `attn_fused` with an MXINT8 K / V cache

```
qkv row at pos -> q, k = rope(rmsnorm(.) * norm)        (HAS_QK_NORM; else q, k = rope(.))
K, V cache row pos = MXINT8(k), MXINT8(v)       row = 8 blocks [E][32 int8] = 264 B (bf16: 512 B)
out[16][256] = sigmoid(gate) * softmax(q K[0..pos]^T / 16) V[0..pos]     (HAS_GATE; else no sigmoid(gate) factor)
```

Same dataflow, floorplan and flags as `../bf16` (its README below is kept where it still holds).
Differences: program `attn_fused_mx`, entry points `attn_fused_mx::decode` / `attn_fused_mx::metadata`,
kernel `kernel/attn_fused_mx.cc`, L1 layout and MX math in [NOTES.md](NOTES.md). Test: `make test` (CPU reference
over the dequantized cache rows; also prints the error vs a bf16 reference).

## Program

| program | entry point | for |
|---|---|---|
| `attn_fused_mx` | `attn_fused_mx::decode` / `attn_fused_mx::metadata` | each pos up to kv_rows - 64; HEAD_DIM 256; KV_HEADS 2 or 4 (both tested on HW) |

The old programs `attn_fused` (2 norm cores) and `attn_fused_r` (rerun variant) were removed (git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/attn_fused/`).

## Config: sizes and two flags (`config.toml`)

| key | Qwen3.6-35B | meaning |
|---|---|---|
| `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `ROPE_DIM`, `EPS` | 256, 16, 2, 64, 1e-6 | model sizes (HEAD_DIM 256; KV_HEADS 2: 5 units a head, KV_HEADS 4: 2 units a head; other sizes: the design stops) |
| `HAS_QK_NORM` | true | true: RMS norm with `q_norm \| k_norm` on q and k, then the rope. false: the rope only; the header has no norm weights, the sequence has one shim BD less, the kernel has no norm code |
| `HAS_GATE` | true | true: the qkv row is q \| gate \| k \| v and out = sigmoid(gate) * attention. false: the qkv row is q \| k \| v and out = attention |

The flags are build-time (the config makes `constexpr bool` in `attn_fused_mx_params.hpp`): one build, one combination.
No RTP chooses the kernel. The output of the last core is written over the gate of its kv head, or over its q when there is
no gate (q is not used after the blocks); the DMA is the same in both cases (`HDR_IDX_OUT`).
`make test_flags` builds and tests all 4 combinations (`flag_configs/*.toml`).

## Floorplan

2 kv heads of 8 q heads (Qwen3.6-35B): 10 attention cores (of the 12 of 3 columns x 4 rows), 5 units for each kv head. Block b goes to unit
b % 5: columns 0 and 1 hold two units each, column 2 one. Merge chain: (2, 2g) -> (1, 2g+1) -> (1, 2g) -> (0, 2g+1) -> (0, 2g),
and the last core (unit 0) makes the output. Kernel: `kernel/attn_fused_mx.cc` on `kernel/attn_core.hpp` (the block math)
and `kernel/attn_core_x.hpp` (merge, sigmoid, output).

- No norm cores. Each of the 10 attention cores gets the header of the call: [param \| rope row of the token]
  (`POS_WORDS` = 48 words), then [qkv row \| (q_norm \| k_norm)] (`HDR_WORDS`), 3 (2 with no norm) shim BDs a column on MM2S 0 in
  front of K of head 0. The core makes the (normed,) roped q and k of its kv head in the header, then does its blocks.
- The host writes the rope row of the token behind the param (the device does not read a rope table).
- Unit 0 of a head sends [new k row \| new v row \| out] from its header (3 core BDs): shim S2MM h takes 2 row BDs (their
  address is patched for pos) and the out BD. Core (c, 1) makes the BD words of the cache rows (RTP: the address of row 0,
  kv_rows) before its blocks.
- The block with key pos is read from DDR before the row is written; the kernel uses the new k and v row of the header there
  (`patch_k_row`, `patch_v_row`).
- Core (c, 0) of each column turns pos into the length of the column's K / V streams (LEN buffer and lock); the controller of
  the column copies it into the BDs.
- Single uC: the whole sequence runs on uC 0 (no `seq.uc()`): per column the header, K / V BDs + length from core (c, 0)
  + 4 pushes; then the cache rows and the output. The tokens of all shims go to the controller of column 0.

```
shim c MM2S 0: param + rope row, qkv, (norms) | K0 -> mem c S2MM 0 -> MM2S r -> every attention core of the column (header),
                                                       then the K / V blocks of its unit
shim c MM2S 1..3: V0, K1, V1
core MM2S 0 -> the next core S2MM 0 (the partial), or (unit 0) shim c S2MM h: k row, v row (cache rows at pos), out
```

4 kv heads (Qwen3.5-4B, `config_4kv.toml`): 2 units per kv head, both in one column: heads 0, 1 in column 0 and heads 2, 3 in
column 1; chain (c, 2h+1) -> (c, 2h) -> shim c S2MM h; column 2 is idle; GROUP = 4 q rows. Columns' heads and units are in
`COL_HEAD0`, `COL_UNIT0`, `COL_UNITS` (`attn_fused_mx_params.hpp`). MX op on HW: `config_4kv.toml` and the 4 flag builds PASS (NOTES.md section 4, 5).

## Sequence

```cpp
#include "attn_fused_mxint8_seq.hpp"
attn_fused_mx::decode(rt, kv_rows, pos, qkv, norm, k_cache, v_cache, out);   // app "attn_fused_mxint8/attn_fused_mx"
```

| Bind | layout |
|---|---|
| pos | 16 int32 of param (pos at word 0, rope offset at word 1; the device reads word 0), then the rope row of the token: 64 bf16 (cos, sin) = row pos + rope_offset of the rope table; 48 words read. The host writes it for each token |
| qkv | bf16: q [Q_HEADS][256], gate [Q_HEADS][256] (HAS_GATE only), k [KV_HEADS][256], v [KV_HEADS][256] (Qwen3.6-35B: 9216; no gate: 5120) |
| norm | [q_norm 256, k_norm 256] bf16; not read with HAS_QK_NORM = false (bind any buffer) |
| k_cache, v_cache | [KV_HEADS][kv_rows] MXINT8 rows of 264 B (8 blocks [E][32 int8]); rows 0..pos-1 read, row pos written; kv_rows % 64 == 0, kv_rows >= 128 |
| out | [16][256] bf16 |

One sequence serves each pos up to kv_rows - 64.

## Measured (MX op: NOTES.md section 3)

HW 2026-11-25, same session as the bf16 op, `--max-l 32832`, warm median of 5 x 100 calls:

| pos | bf16 `attn_fused` us | MX op us | out rel L2 / cos (MX) |
|---:|---:|---:|---|
| 127 | 24.2 | 24.7 | 4.06e-3 / 0.9999918 |
| 1023 | 35.2 | 33.9 | 4.53e-3 / 0.9999898 |
| 8191 | 141.9 | 90.7 | 4.71e-3 / 0.9999890 |
| 32767 | 502.5 | 290.9 | 5.25e-3 / 0.9999862 |

At 32767 the MX op is at its DDR floor (about 275 us). PM: 15512 B of 16128.
`--chain P`: runlist qk_norm_rope_mxint8 (P rows) -> attn_fused_mx (pos P); P 1 and 300 PASS.

## Measured (bf16 op `attn_fused`, HW, 2026-11-12, `make test`, 35B sizes, warm calls: reset and state load, no PM write)

This section holds the numbers of the bf16 op, for comparison. The numbers of the MX op are in NOTES.md section 4.

Random qkv row, norms, cache (rows from pos NaN). The check covers: the cache row at pos (k against the CPU reference, v
exact); the row after pos (untouched); `out` against `cpux::attention` over the CPU's q and the cache with that row. The
output is poisoned before the timed runs and checked after the last one. us/call = a runlist of 100 calls of the same app / 100,
median of 5 runs (earlier A/B runs, norm + gate):

| pos | us | out rel L2 / cos |
|---:|---:|---|
| 0 | 21.1 - 21.7 | 2.90e-3 / 0.9999958 |
| 63 | 20.0 - 20.2 | 3.72e-3 / 0.9999931 |
| 256 | 24.6 - 29.7 | 3.89e-3 / 0.9999925 |
| 1000 | 35.4 - 37.0 | 3.78e-3 / 0.9999929 |
| 4000 | 80.6 - 86.5 | 4.1e-3 / 0.99999 |
| 30000 | 463.8 - 468.9 | 4.4e-3 / 0.99999 |

6.4 us of each number are the warm kernel (reset and state load). An empty call of this app costs ~13 us. At pos 30000 the call
reads 61.5 MB of K / V: ~133 GB/s with the 13 us of the launch in it, at the DDR ceiling of 12 streams
(.github/memory/aie4-facts.md). Positions that `make test` lists: block ends, the first block of each column, all 5 units, the
end of the first group of 8 blocks of a unit, the last row of the cache, rope offsets.

The 4 flag combinations (`make test_flags`, 20 positions each, 2 x 20 calls): all PASS. Norm + gate: the same out and cache bits
as before the flags change. No gate: out rel L2 3.4e-3 at pos 1000 (0 at pos 0: out = v). No norm: k rel 0 (the rope on bf16 values).
Program memory (largest core image of 16128 B): norm + gate 14080 B; norm, no gate 13088; no norm, gate 13280; neither 12288.

## make trace, make dataflow

`make trace`: the call at TRACE_POS (2500: 40 blocks, the last one partial) with the 5 cores of kv head 0 and the mem
tile of column 0 traced (`trace.toml`, trace column 1), `build/trace/attn_fused_mx/studio.html`, `summary.txt`, `funcs.txt`.
The trace build runs its own runtime sequence (end of `design()` in `iron/attn_fused_mx_design.py`): one uC, static
(the lengths and the DDR addresses of the cache rows are known, so no uC work). Host: `host/trace_attn_fused_mxint8.cpp`
(it also checks the result against the CPU). Result at pos 2500: NOTES.md section 4.
`make dataflow`: `dataflow.html` of the same build (no run).
