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

# qk_norm_rope_mxint8 — q / k RMSNorm + partial rope, q as MX36, k and v into an MXINT8 KV cache

A copy of `../bf16` (prefill and decode, L is a run-time value). Same math, same floorplan, same rope
modes (plain, rope offset, M-RoPE rows per chunk), same position independence (pos is in device memory).
The difference: the K and V cache rows are MXINT8 (33-B blocks), q goes out as MX36 (36-B units), and the qkv
input is MX36 (2026-11-27, plan step 9 "4c"), not bf16.

## qkv input (MX36)

- qkv = `[L][ROW / 32][36 B]` uint8: the x36 output of `dqmm_mxint8` (no bf16 qkv in DDR any more).
- A core DMAs its MX36 row into the tail of its bf16 slot and decodes it in place (`deq36`: an identity MX MMAC,
  2 ebs8 pops a step). `stage()` sets the identity matrix once a launch; norm_rope does not change it.
- The decode is exact (an int8 times a power of two fits bf16), so the outputs are the bf16-input outputs of the
  decoded qkv.

## Cache format

- A cache row (one head, one token) = HEAD_DIM / 32 blocks of 33 B: `[E uint8][32 int8]`.
  HEAD_DIM 256: 8 blocks = `MX_ROW_BYTES` 264 B (`MX_ROW_WORDS` 66).
- Row r of head h is at byte `(h * kv_rows + r) * 264` of the k (or v) cache. The rows are packed (no pad).
- The quantizer is the hardware conversion `put_ms_v32mxint8_ebs32` (shared exponent of 32 values) on the
  bf16 values (K after norm + rope, V as it comes). `common/mxint8_ref` models it bit for bit.
- The engine must size the K / V cache at `KV_HEADS * kv_rows * 264` B (bf16: `* 512`).

## q format (MX36)

- A q row = Q_LEN / 32 units of 36 B: `4 x [E uint8][8 int8]` (the AIE4 conv-store form of
  `fifo_st_push_conv_v64mxint8_ebs32`). Q_LEN 4096: 128 units = `QM_ROW_BYTES` 4608 B (bf16: 8192 B).
- q buffer: `[L][QM_ROW_BYTES]` uint8, rows packed. `common/mxint8_ref::pack36 / unpack36` model it bit for bit.
- The value = the bf16 q after norm + rope, quantized with a shared exponent of 32 values.
- Readers: `attn_prefill_mxint8` (prefill). The engine passes the q buffer from this op to it.

## Dataflow (3 columns, as the bf16 op)

- Rows 2..4 of a column: q cores. The rope step converts each head and pushes it into a qm double buffer
  (2 slots, slot in the pp buffer); core MM2S -> mem tile -> `SHIM_S2MM_Q` (words). Row 5: the k core.
- The k core has no MM2S. It sends its k and v rows as MXINT8 on its core output stream. A direct flow
  `core stream -> SHIM_S2MM_KV` takes them to the shim. The shim BD writes words (Dtype word):
  dims `{1, KV_HEADS, n, 66}`, strides `{0, kv_rows * 66, 66, 1}` (one BD for K and V heads when the step fits).
- The kernel releases its k row slot (k_free = the k done lock) after the puts.
- TLAST: the last block of a launch goes out with TLAST. Without it an odd row count leaves a partial
  512-bit beat in the core, the S2MM BD does not end, and uC 0 hangs on the KV wait.
- Single uC: all shim tokens go to the Controller32 of column 0. `rerun` works.

## Sequence

```c++
#include "qk_norm_rope_mxint8_seq.hpp"
qk_norm_rope_mxint8::sequence(seq, L, kv_rows, pos, qkv, norm, rope, q, k, v, rope_per_chunk);
```
Buffers: see the head comment of `host/qk_norm_rope_mxint8_seq.hpp`. q is `[L][4608]` uint8 (MX36). k and v are
`[KV_HEADS][kv_rows][264]` uint8. The rest is as `../bf16`.

## Sizes

`config.toml`: HEAD_DIM (a multiple of 32), Q_HEADS (<= 16), KV_HEADS, ROPE_DIM (64), EPS.
L has no limit (passes of at most 3 * 4095 rows, as the bf16 op).

## Measured (HW, 2026-11-25, same session, `make test`: 1 cold + 100 reruns, median of 5)

| L | MX36 q us | old mx (bf16 q) us | bf16 op us | MX36 / bf16 |
|---|---|---|---|---|
| 1 | 13.3 | 13.3 | 13.0 | 1.02 |
| 16 | 19.0 | 18.2 | 17.2 | 1.10 |
| 64 | 28.9 | 28.2 | 25.8 | 1.12 |
| 1024 | 213.0 | 212.6 | 222.0 | 0.96 |
| 2048 | 411.5 | 409.1 | 431.3 | 0.95 |
| 4096 | 795.2 | 809.2 | 838.5 | 0.95 |
| 4097 | 804.6 | 810.9 | 830.8 | 0.97 |
| 8192 | 1582.3 | 1591.1 | 1661.8 | 0.95 |

2026-11-26, q head loop in hand asm (`kernel/asm/`): 1024 212.1, 2048 397.4, 4096 773.6-775.6, 4097 799.9,
8192 1539.9, 16384 3170.7 us; L 1 13.3. The q core is no longer the bound: the k core (norm_rope + MX puts)
or the DMA path is. DDR floor about 604 us at 4096. See NOTES §5. All cases bit-exact (bad q / k / v / out = 0). Quality vs fp: q cos 0.99996, q rel L2 8.9e-3,
k rel 8.9e-3 (k cos 0.99996), v rel 8.6e-3.

Decode (2026-11-25, same session as the bf16 op): L 1 13.3 us at pos 0 / 1000 / 5000 (bf16 13.2-13.3),
L 8 15.2 (15.1), L 64 28.3 (26.2). L 1 is launch bound. Outputs bit-exact to commit 84386ce79 (hash of all 25 cases).

MX36 qkv input (HW 2026-11-27, 1 cold + 100 reruns; 51 cases PASS, bit-exact):

| L | MX36 qkv us | bf16 qkv us (above) | no-decode bound us |
|---|---|---|---|
| 1 | 13.4 | 13.3 | |
| 64 | 30.2 | 28.3 | |
| 4096 | 907.7 | 775.6 | 781.7 |
| 8192 | 1807 | 1540 | |
| 16384 | 3699 | 3171 | |

The op is about 17 % slower at long L, but the engine saves the bf16 qkv write and read in DDR: attention layer
L512 2.084 vs 2.076 ms, L2048 8.22 vs 8.25 ms (neutral, kept). Decode tuning: NOTES §2.

## Build, test

```
make package
make test NPU_LOCK="flock /tmp/npu_hw.lock" ARGS="--cases 37@5,1024@2000"
```
`--cases L@pos[:off|m]` (off: rope offset, m: M-RoPE rows), `--calls N`, `--runs R`, `--cols N`.
`make trace`: one call at L = `TRACE_L` (768), the q cores of column 0 traced;
`build/trace/qk_norm_rope_mx/summary.txt`, `funcs.txt`. Result: NOTES.md section 4.
