<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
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
already 1 + w; Quake rsqrt + 2 Newton steps). The table stays: M-RoPE needs
arbitrary tables, and AIE4 has no vector sin / cos (`aie::cos` is a scalar op of AIE1).

## Floorplan (all 12 cores)

Column c takes rows `[col_row0(L, c), + col_rows(L, c))`: L split in 3; L <= 8 (`ONE_COL_ROWS`) runs on column 0 only.

```
shim MM2S 0 -> q rows        -> mem S2MM 2 (6 slots) -> MM2S r   -> core r S2MM 0   (r = 0..2: rows 3j + r)
shim MM2S 1 -> q_norm, rope  -> mem S2MM 3 (6 slots) -> MM2S 5+r -> core r S2MM 1   (q_norm: 4 rope items a core, each launch)
core r MM2S 0 -> q row -> mem S2MM 0/1/4 -> MM2S 4 (cores 0,1,2 in turn) -> shim S2MM 0 -> q
shim MM2S 2 -> k0 rows, k1 rows, v0 rows, v1 rows -> core 3 S2MM 0 (ring of 16 row slots, 4 BDs of 4 rows)
shim MM2S 3 -> header [pos | pad | k_norm] (6 rope items), rope rows (one BD, each row for each k head) -> core 3 S2MM 1 (ring of 8 rope rows, 4 BDs of 2)
core 3 MM2S 0 -> K0, K1, V0, V1 rows -> shim S2MM 1 -> caches (one BD for K and one for V when kv_rows <= 32767, else 4 BDs in turn)

All BD chains are rings (2026-11-11): the norm tables and pos come through the rope rings in each launch, the
kernels (one call a launch: `qr_q`, `qr_kv`) copy them. So each launch is the same sequence and the program can `rerun`.
```

The k core (core 3) does its rows in batches of up to 8 (`K_BATCH`): one
`acquire` / `release` pair for the batch (a lock operation counts rows), one rsqrt
for all of them. It never touches the v rows except for their locks: the DMAs
move them. A core tile has 16 BDs for all its channels, so the k ring has BDs of
whole blocks (4 rows; the passes are 4 n rows, always a multiple of 4).

q core kernel (`kernel/qk_norm_rope.cc`): sums of squares 4 heads at a time, one
rsqrt (16 lanes) for the row, then a software pipeline over the heads (rope of
head h with the norm of head h + 1). ~850 cycles for a q row (was 1950).

## Position independence

The sequence is built per L only. What depends on pos is 6 shim BD addresses
per column (rope rows for cores 0..2 and core 3, the K0, K1, V0, V1 cache rows).
**Each column runs on its own uC** (uC 2c; the task tokens of shim c go to the
Controller32 of column c):

1. The sequence writes those BDs unpushed (they carry the tensors' base
   addresses as XRT patched them). One Bundle copies the base words (BD words 1, 0)
   of the rope, K and V BDs into the RTP of the k core of the column.
2. The cores get their RTP words (row count; k core: kv_rows, first row) before the first push. The k core
   gets pos as the first item of its rope stream (the header). It computes the addresses of its column (64-bit add, the
   BD's upper word bits kept), writes them to `qr_bdw_<c>_3` and releases
   `qr_bdw_lock_<c>_3`.
3. The uC waits on that lock (`Rt::lock_acquire`: MASK_POLL on the lock request
   address), copies 2 words per BD (Bundles of 8 words: READ_32 / WRITE_32_D) and
   pushes the BDs.

No host address arithmetic; the host writes only pos. Caller duties (not
checked, pos is in device memory): `pos + L <= kv_rows`, and the rope rows
`pos + rope_offset .. + L - 1` exist (`pos + rope_offset >= 0`).

## Rope rows (M-RoPE)

- Word 1 of the pos block is a signed **rope_offset**. The rope rows are
  `pos + rope_offset + t` of the static table (the k core adds it). It is 0
  for plain text and the M-RoPE shift for text after an image; the cache rows
  stay `pos + t`.
- `rope_per_chunk = true`: the rope Bind is this call's own `[L][64]` table,
  row t for row t, read at fixed addresses (no rope copy). Use it for image
  chunks whose rows mix t / h / w frequencies (frequency j at position t, h, w
  for j % 3 = 0, 1, 2). It is also the fast form for short chunks of plain text (the host copies the L rope rows
  of the chunk once for all layers): the rope BDs are pushed at once, the q path does not wait for the pos
  round trip: 1.8-2.5 us less at L <= 16 (below).

## Sequence

```cpp
#include "qk_norm_rope_seq.hpp"
qk_norm_rope::sequence(rt, L, kv_rows, pos, qkv, norm, rope, q, k_cache, v_cache,
                       /*rope_per_chunk=*/false, /*cols=*/0);   // cols: columns used, 0 = by L (tests)
```

| Bind | layout |
|---|---|
| pos | int32 pos (cache row) at word 0, int32 rope_offset at word 1; 8 words are read (32 B) |
| qkv | [L][9216] bf16 |
| norm | [q_norm 256 \| k_norm 256] bf16 |
| rope | static [>= pos + rope_offset + L][64] bf16; with rope_per_chunk the chunk's own [L][64] |
| q | [L][16][256] bf16 out |
| k_cache, v_cache | [2][kv_rows][256] bf16; rows pos .. pos+L-1 written, nothing else |

L >= 1, no upper limit; pos + L <= kv_rows. A shim BD holds at most 4095 rows of a column (12-bit D1 wrap, design number
`BD_ROWS_MAX`), so a call of more than 3 x 4095 rows (`cols` x 4095) runs in equal **passes**: the sequence repeats
the launch (header, RTP words, BDs, token waits) for each part of the rows. The k core adds the first row of its column in
the whole call to pos, so the cache rows are right in every pass. No pad rows. The qkv and q rows must end below 4 GiB
(32-bit BD offset: L 233016); `sequence()` throws past it. The engine's sequence interface is the same as
before (program `qk_norm_rope/qk_norm_rope`, same Binds); the sequence calls
`seq.uc(...)` (one uC for each column), as mvm's does. `metadata::rerun` can be true (2026-11-11).

## Sizes (library; all numbers in `config.toml`)

| | sizes | state |
|---|---|---|
| tuned | HEAD_DIM 256, Q_HEADS 16, KV_HEADS 2, ROPE_DIM 64 (this model) | measured below |
| general | HEAD_DIM 128 or 384 (a multiple of 128: the k header is whole ring BDs and fits the 8 rope slots), Q_HEADS 1..16, KV_HEADS even, 2..16 | built from the config; not run on hardware in this pass |
| not supported | ROPE_DIM other than 64 (the rope halves are one 32-lane vector each), HEAD_DIM not a multiple of 128 or above 384, odd KV_HEADS, more than 16 heads a row | `qk_norm_rope_design.py` stops with a message |

## Measured (HW, 2026-11-11, `make test`: 1 cold + 100 reruns, median of 5; A/B interleaved with the build of 2026-11-10)

| L | 2026-11-10 (warm calls) us | now (rerun) us | now + `rope_per_chunk` us | bits |
|---:|---:|---:|---:|---|
| 1 | 20.4 | 11.6 | 9.8 | same checksum |
| 2 | 20.4 | 11.8 | | same |
| 4 | 20.5 | 12.5 | | same |
| 8 | - | 13.4 | 10.9 | same |
| 16 | 21.4 | 15.4 | 13.2 | same |
| 36 / 37 | 23.2-23.8 | 16.1-18.6 | | same |
| 64 | 28.2 | 22.2 | 22.5 | same |
| 256 | 69.0-72.1 | 64.5-67.3 | | same |
| 1024 | 231.3 | 225.2-225.8 | | same |
| 2048 | 440.7-462.0 | 435.7-459.9 | | same |
| 4095 | 848.9 | 852.0 | | same |
| 4096 / 4097 | not allowed | 849 / 848 | | new case |
| 8192 | not allowed | 1674 (102 GB/s) | | new case |
| 12286 (2 passes) | not allowed | 2497 (103 GB/s) | | new case |
| 16384 (2 passes) | not allowed | 3313 (103 GB/s) | | new case |
| 40000 (4 passes) | not allowed | 8065 (104 GB/s) | | new case |

The gains: `rerun` (7.6 us), one column for L <= 8, one output BD for the 2 heads of K and of V, static rope BDs.
In the engine a call after another program is a warm call (no rerun). Long L is at the DDR bound (99 GB/s, R : W = 1 : 1).

## Measured before (2026-11-09, `make test`, 100 calls, median of 5 runs, HW; the "now" column: median of 3 builds)

1 cold + 99 warm calls of one app (the app has a once-only q_norm BD: no
`rerun`, so each call pays the ~12 us reset of a warm kernel, as in the engine).
q / k rel L2 is against the CPU fp32 reference (the kernel rounds the normed
row to bf16 before the rope; the reference does not); v is exact; the cache
rows around the written rows stay. The bits of q / k / v are the same as before.
See `NOTES.md` for the table of tries.

| L | pos | before us | now us | q rel L2 | k rel L2 | cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 21.0 | 20.6 | 1.13e-3 | 1.03e-3 | 0.9999994 |
| 2 | 7 | 27.2 | 20.5 | 1.04e-3 | 9.3e-4 | 0.9999995 |
| 4 | 0 | 33.3 | 20.5 | 8.7e-4 | 6.4e-4 | 0.9999996 |
| 37 | 5 | 37.1 | 23.9 | 1.10e-3 | 1.16e-3 | 0.9999994 |
| 64 | 0 | 40.9 | 28.2 | 1.12e-3 | 1.12e-3 | 0.9999994 |
| 256 | 300 | 81.9 | 70.2 | 1.26e-3 | 1.25e-3 | 0.9999992 |
| 1024 | 2000 | 244.0 | 232.8 (226-241) | 1.34e-3 | 1.33e-3 | 0.9999991 |
| 2048 | 0 | 468.9 | 435 (432-446) | 1.29e-3 | 1.28e-3 | 0.9999992 |
| 4095 | 17 | - | 842-863 | 1.32e-3 | 1.31e-3 | 0.9999991 |

L = 2048 moves 42.7 MB (q and kv in and out, rope): 98 GB/s with the 12 us
launch taken out. The DDR takes about 100 GB/s of mixed read and write (dequant:
103 GB/s, same method), so from L ~ 1000 up the op is at the DDR limit.
Rope variants (offset -300, +400, M-RoPE table), L = 3, 5 at pos 131000
(kv_rows 131197), and L = 4095 all PASS. 2026-11-12: L = 4096, 4097, 8192, 12285, 12286, 16384 (pos 0 and 1000) and 40000
(4 passes, 4 output BDs) PASS; `--cols 1` and `--cols 2` with calls of 2 passes PASS.

## make trace, make dataflow

```
make trace      # build/trace/qk_norm_rope/studio.html, summary.txt, funcs.txt (L = 768, column 0)
make dataflow   # build/trace/qk_norm_rope/dataflow.html (routes and locks, no run)
```

`trace.toml` + `host/trace_qk_norm_rope.cpp` (plain XRT, one launch, checks q / k / v).
The trace build has no launch routes and a Python sequence at pos 0 with static BDs
(the uC copy of the pos-dependent words is not in the trace). It traces the 3 q cores
and the mem tile; `TRACE_K_CORE = 1` (design number) adds the k core, but its walk can
fail (the trace loses the frame of a runtime loop count) and `make trace` then exits 1.

---

# qk_norm_rope_mxint8 — q / k RMSNorm + partial rope, q, k and v as MX33

A copy of `bf16` (prefill and decode, L is a run-time value). Same math, same floorplan, same rope
modes (plain, rope offset, M-RoPE rows per chunk), same position independence (pos is in device memory).
All MX ports (`qkv` in, `q` out, `k` and `v` caches) use native 33-B `MX33` blocks (`[E8M0][32 int8]`).

## qkv input (MX33)

- qkv = `[L][ROW / 32][33 B]` uint8 (`QKV_ROW_WORDS = 2376` int32 words at `ROW = 9216`): the `MX33` output of `dqmm_mxint8`.
- A core DMAs its MX33 row into the tail of its bf16 slot and decodes it in place (`deq33` / `qnr_deq33_asm`: an
  identity MX MMAC, 2 x 132-B pops per 256-d head). `aie4_common::mx_load_identity(idm, 127)` stages the identity
  matrix once at init before the launch loop; `norm_rope` does not change it.
- The decode is exact (an int8 times a power of two fits bf16), so the outputs are the bf16-input outputs of the
  decoded qkv.

## Cache and q format (MX33)

- A head (`HEAD_DIM = 256`) = `HEAD_DIM / 32 = 8` blocks of 33 B (`[E uint8][32 int8]`) = `MX_ROW_BYTES` 264 B (`MX_ROW_WORDS` 66).
- K / V cache row r of head h is at byte `(h * kv_rows + r) * 264` (`KV_HEADS * kv_rows * 264` B per cache).
- A q row (`Q_LEN = 4096`) = `Q_LEN / 32 = 128` blocks of 33 B = `QM_ROW_BYTES` 4224 B (`QM_ROW_WORDS` 1056; bf16: 8192 B).
- q buffer: `[L][QM_ROW_BYTES]` uint8, rows packed. `common/mxint8_ref::pack33 / unpack33` model it bit for bit.
- Both the q cores (`qn_heads_asm`, II = 24 cyc/head) and the k core (`qnr_put_mx33_asm` II = 2 cyc/block,
  `qnr_v_deq33_put_asm` II = 12 cyc/head) emit exact 33-B MX33 blocks on their core output stream (`MS0`
  `vmov.conv.mxint8.fp32 ms` / `put_ms_v32mxint8_ebs32`) with no L1 bounce buffer and no core MM2S.
- Readers: `attn_prefill_mxint8` (prefill) and `attn_fused_mxint8` (decode KV cache).

## Dataflow (3 columns, Dual-AXI Shim split + bank separation)

- Rows 2..4 of a column: q cores (`qa[0..1]` in L1 banks 0/1, `w`/`idm` in bank 2, `ro` in bank 3). Each q row
  streams out directly on `Core MS0 -> MT_S2MM_OUT[r] -> MT_MM2S_OUT -> SHIM_S2MM_Q` (AXI interface 1), with
  `TLAST` on the last block of each row; the 18 MemTile buffers occupy disjoint 128-KiB hardware banks (`mt_step = 131264`).
- Row 5: the k core (`ka` in bank 0, `w`/`idm` in bank 2, `ro` in bank 3). It sends its k and v rows as MX33 on
  `Core MS0 -> SHIM_S2MM_KV` (AXI interface 0), asserting `TLAST` on the final block of the launch.
- Shim channels split 50/50 across the two NoC AXI interfaces: AXI 0 carries `Q` read + `KV` write (`5,408 B`/row),
  AXI 1 carries `KV` read + `Q` write (`5,536 B`/row).
- Single uC: all shim tokens go to the Controller32 of column 0 (`BdBatch` sequence). `rerun` works.

## Sequence

```c++
#include "qk_norm_rope_mxint8_seq.hpp"
qk_norm_rope_mx::sequence(seq, L, kv_rows, pos, qkv, norm, rope, q, k, v, rope_per_chunk);
```
Buffers: see the head comment of `host/qk_norm_rope_mxint8_seq.hpp`. q is `[L][4224]` uint8 (MX33). k and v are
`[KV_HEADS][kv_rows][264]` uint8 (MX33).

## Sizes

`config.toml`: HEAD_DIM (a multiple of 128), Q_HEADS (<= 16), KV_HEADS, ROPE_DIM (64), EPS.
L has no limit (passes of at most 3 * 4095 rows, as the bf16 op).

## Measured (HW, 2026-12-02, `make all_tests`: 1 cold + 100 reruns, median of 5)

| L | `qk_norm_rope_mxint8` (MX33) us | `qk_norm_rope` (bf16) us | MX33 / bf16 |
|---:|---:|---:|---:|
| 1 | 13.1 | 13.1 | 1.00 |
| 16 | 18.4 | 17.5 | 1.05 |
| 37 | 22.7 | 22.0 | 1.03 |
| 64 | 27.5 | 25.9 | 1.06 |
| 256 | 50.0 | 66.6 | 0.75 |
| 1024 | 151.3 | 219.8 | 0.69 |
| 2048 | 277.2 | 431.1 | 0.64 |
| 4096 | 536.9 | 839.7 | 0.64 |
| 8192 | 1055.3 | 1663.6 | 0.63 |
| 12286 | 1591.3 | 2488.7 | 0.64 |
| 16384 | 2096.2 | 3317.0 | 0.63 |

All 25 cases + 50-call mixed rerun runlist PASS bit-exact (`bad q 0 k 0 v 0 out 0`). Quality vs fp64:
q cos 0.99996, q rel L2 8.5-9.0e-3, k rel 8.3-9.2e-3 (k cos 0.99996), v rel 0.00.

## Build, test

```
make all_packages
make all_tests
```
`--cases L@pos[:off|m]` (off: rope offset, m: M-RoPE rows), `--calls N`, `--runs R`, `--cols N`.
`make trace`: one call at L = `TRACE_L` (768), the q cores of column 0 traced;
`build/trace/qk_norm_rope_mx/summary.txt`, `funcs.txt`. Result: NOTES.md section 4.
