# qk_norm_rope: notes

> STATE 2026-11-14 (step 9 check): 1 program, `qk_norm_rope`. `make test` 51 PASS, 924 checks of weird L (step 7a), 0 timeouts. Final speed: L 1 14.6 us (11.7 us with `fill_idle` OFF), L 2048 438.0,
> L 40000 8174 us (97.6 GB/s at L 2048, 92 % of model; [../BENCHMARK_2026-11-14.md](../BENCHMARK_2026-11-14.md)). Per-column uCs (`cert::uc(2 * c)`). Overview: [../HANDOVER.md](../HANDOVER.md).

The op is the q / k step of a full-attention layer in prefill. For L rows of qkv (q 16 x 256 | gate | k 2 x 256 | v 2 x 256
bf16) it computes `q = rope(rmsnorm(q) q_norm)`, writes `K = rope(rmsnorm(k) k_norm)` and `V = v` into the cache rows
pos .. pos + L - 1. The rope rows (cos | sin, 64 bf16) come from a table in DDR.
State today: one program. It supports `rerun`. Short L has a faster sequence form (`rope_per_chunk`). Long L is DDR bound.
L has no limit (2026-11-12): a call of more than 3 x 4095 rows runs in passes (section 2, section 7). Tested up to L 40000.
BD field limits of the sequence: section 2b.

All numbers: us a call, 1 cold call + 100 reruns, warm median, measured on HW, unless a line says something else.
GB/s = all bytes of the call (q in + k, v in + q out + K, V out + rope = 20.9 KB a row) divided by the time of the call.

## 1. Programs

| program | use it for | design in one line | state |
|---|---|---|---|
| `qk_norm_rope/qk_norm_rope` | every L >= 1 (any L: passes above 12285 rows) | 3 columns; 3 q cores + 1 k core a column; q rows through mem tile rings; the k core makes the pos-dependent BD addresses; one uC a column | main |

Entry point: `qk_norm_rope::metadata(L, kv_rows, pos, qkv, norm, rope, q, k, v, rope_per_chunk = false, cols = 0)` in
`host/qk_norm_rope_seq.hpp`. The sequence, not a second program, has the variants:

| sequence option | when | effect |
|---|---|---|
| column 0 only | L <= 8 (`ONE_COL_ROWS`), automatic | L 2: 14.1 -> 11.8 us |
| one output BD for the 2 heads of K, and one for V | `kv_rows <= 32767`, automatic | L 1: 12.9 -> 11.7 us |
| `rope_per_chunk = true` | the caller gives the L rope rows of the chunk as its own table | L 1: 11.6 -> 9.8 us; no gain at L 64 |

## 2. Progress log

| date | change | what changed | before -> after | why it helped |
|---|---|---|---|---|
| before 2026-11-09 | baseline | q core 1952 cycles a row (97 % busy). One uC for all columns. The q_norm / k_norm BD runs one time a launch, so no `rerun`. | L 1 21.0; L 4 33.3; L 37 37.1; L 256 81.9 (65 GB/s); L 2048 468.9 us (91 GB/s). Warm calls. | - |
| 2026-11-09 | sums of squares, 4 heads at a time | kernel: 4 independent accumulators | 38 -> about 10 cycles a head | the accumulate chains overlap |
| 2026-11-09 | pass 2 as a software pipeline | kernel: one pointer walks over the heads; the norm of head h + 1 runs before the rope of head h | 43-45 -> 35 bundles a head; a q row 1950 -> about 850 cycles | Peano pipelines only with one walking pointer |
| 2026-11-09 | k core ring of 4-row blocks | dataflow: BDs of 4 rows (lock counts 4 / 2), batches of 8 rows, v rows get only their locks | L 256 82 -> 76; L 2048 469 -> 450 us (91 -> 95 GB/s). Bit-exact. | fewer lock operations; one rsqrt a batch |
| 2026-11-09 | one uC a column | sequence: `seq.uc(cert::uc(2c))`; the k core of each column makes its BD words | L 2 27.0 -> 20.8; L 4 33.2 -> 20.7; L 37 36.3 -> 24.0; L 64 39.4 -> 28.3 us | the 3 uCs work in parallel |
| 2026-11-09 | fewer uC actions | sequence: Bundles merged, one rope BD for both k heads, q / K BD pushes after the RTP | L 1024 236.2 -> 225.8; L 2048 453.7 -> 432.4 us (94 -> 99 GB/s); L 1 20.7 -> 20.6 us | the q path starts earlier |
| 2026-11-09 | sum of the day | warm calls (median of 3 builds for the new code) | L 1 21.0 -> 20.6; L 4 33.3 -> 20.5; L 37 37.1 -> 23.9; L 256 81.9 -> 70.2; L 2048 468.9 -> 435 us | - |
| 2026-11-11 | `rerun` | dataflow + kernel: all BD chains are rings. The norm tables and pos come through the rope rings in each launch. One kernel call a launch. | L 1 20.4 -> 12.9; L 36 23.2-23.5 -> 18.6; L 256 69.0-72.1 -> 64.5-67.3; L 2048 441-462 -> 440-460 us. Same checksums. | a rerun call does not reset and reload the cores (7.6 us) |
| 2026-11-11 | one output BD for K and for V | sequence: the 2 heads of K (and of V) in one BD when `kv_rows <= 32767` | L 1 12.9 -> 11.7; L 8 15.9 -> 14.6; L 64 23.4 -> 22.2 us | 2 BDs and 2 pushes less |
| 2026-11-11 | short L on column 0 | sequence: L <= 8 uses one column | L 2 14.1 -> 11.8; L 4 14.4 -> 12.5; L 8 14.6 -> 13.4 us | each more column costs 1.4 us of uC time and its BDs |
| 2026-11-11 | `rope_per_chunk` for short chunks | sequence: the rope BDs are static and pushed at once | L 1 11.6 -> 9.8; L 8 13.4 -> 10.9; L 16 15.4 -> 13.2 us; L 64: no gain | the q path does not wait for the pos round trip |
| 2026-11-12 | no limit on L (user rule) | sequence: `MAX_ROWS` (4095) removed. `sequence_pass` = the old per-column body for the rows p0 .. p0 + Lp - 1; `sequence` runs `ceil(L / (cols 4095))` equal passes, each waits for its tokens. Design constant `BD_ROWS_MAX` = 4095 (the D1 wrap of a shim BD), not a limit on L. Kernel, dataflow, program unchanged (same ELF of the cores). | L 1 / 36 / 256 / 2048: 11.6 / 17.15 / 64.0 / 436.4 us before, 11.6 / 17.15 / 63.6 / 440.2 us after (A/B, 4 rounds, same checksums). L 4096 .. 16384 and 40000 work (section 3). | the BD field that depends on L is the D1 size; a pass is a launch (rings go on as in a rerun) |
| 2026-11-14 | final benchmark after `fill_idle` | no code change. One method for all ops: 1 cold + 100 reruns, 3 rounds, load 0.4 to 1.5 (`../BENCHMARK_2026-11-14.md`) | L 1 11.6 -> 14.6; L 8 13.4 -> 16.5; L 64 22.2 -> 22.9; L 256 67.3 -> 65.1; L 1024 225.2 -> 225.6; L 2048 459.9 -> 438.0; L 40000 8065 -> 8174. Unit: us a call. | `fill_idle`: +2.9 us at L 1 and L 8; L >= 256 within 5 % (L 2048 -4.8 % is noise of the notes) |
| 2026-11-18 | `BdBatch` (decode fixed time) | sequence only: steps 1 + 2 of all columns are one BdBatch (RTP + BD words in one uC DMA chain, the base-word reads/writes in the same uC job, then the pushes by rank, q_out token last). Step 3: the pushes of rope Q/K and of all out BDs but the last are WRITE_32 in the same Bundle as the BD-word copies. Single uC. | A/B, 2 rounds, same checksums: 1@100 rerun 15.1 -> 13.0, warm 19.2 -> 17.4; 1@100m rerun 13.2 -> 11.6, warm 17.3 -> 16.0; 2048@0 432.6-433.5 -> 425.7-430.5 us | fewer uC actions; the round trip to the k core stays (lock + base words) |

Test 2026-11-12 (HW): `make test` 3 times PASS (25 cases + mixed runlist, 51 PASS lines each time); 20 cold process starts (37@5, 2048@0, 12286@5) PASS; `make trace`, `make dataflow` rc 0. The 20 cases of before have the same checksums as the build of 2026-11-12 08:25 (old exe + old package, same run).

### 2b. BD fields that depend on L or on `kv_rows` (checked 2026-11-12)

Field limits: `launchlib/include/launch/rt/shimbd.hpp`. Sizes below: n = rows of one column in one pass.

| BD | field | value | limit | action |
|---|---|---|---|---|
| q rows in (BD_Q) | D1 size = n; D0 = Q_LEN / 2 words = 2048 | n | 12 bit: 4095 | passes (n <= 4095) |
| k, v rows in (BD_KV) | D1 size = n; D2 = 4 heads; D0 128 words | n | 4095 | passes |
| rope rows of K (BD_ROPE_K) | D1 size = n; D2 = KV_HEADS | n | 4095 | passes |
| rope rows of q (BD_ROPE_Q, linear) | buffer length n 32 words | - | 32 bit | none |
| q out (BD_Q_OUT, linear) | buffer length n 2048 words | - | 32 bit | none |
| K / V out, one BD (kv_rows <= 32767) | D1 size = n; D2 step = kv_rows 128 words | n; kv_rows | 4095; 22 bit | passes; above 32767 rows: one linear BD a head (existing) |
| all BD base offsets (qkv, q, rope, caches) | byte offset in word 1 | rows of a column x row size | 32 bit (4 GiB) | `sequence()` throws for L with qkv or q rows past 4 GiB: L 233016 (qkv) |
| mem tile and core BDs | rings, fixed sizes | - | - | none |
| RTP words (rows, kv_rows, row0), RTP / BDW 64-bit address add in the k core | 32 bit rows; 64-bit address | - | - | none |

Split: all passes have the same size `L / passes` (the first `L % passes` have one more row). Pass p starts at row p0. The
static BD offsets (qkv, q out, rope_per_chunk table) use `p0 + col_row0`. The pos-dependent BDs use RTP_IDX_ROW0 = `p0 + col_row0`:
the k core adds it to pos (cache rows) and to the rope row. So the K / V cache address of row `pos + i` is right in every pass.
Pass cost: not visible. L 16384 (2 passes of 8192): 3313 us = 103 GB/s; L 8192 (1 pass) 1674 us = 102 GB/s.

Fault fixes of 2026-11-09: the test could not fail (tolerance 3x the real error, no poison): now poison, checksums, cache
guard rows. `make dataflow` exited 2 (the tool counted a one-time BD in the round balance): fixed in `NPU_Visualization`.

## 3. Speed today

<!-- bench-2026-11-14 -->
Final benchmark 2026-11-14 (after the `fill_idle` fix of the launch library; load 0.4 to 1.5; 1 cold call + 100 reruns, median of 5 runs, median of 3 rounds; logs `<work>/r2/t7d/logs/`; every case, the method and the model in `../BENCHMARK_2026-11-14.md`). This table replaces the numbers of 2026-11-12. `% of model` = model time / measured time. `change` = against the value of 2026-11-12 (the table below).

| case | warm us | rerun us | min | GB/s | % of model | 11-12 | change |
|---|---:|---:|---:|---:|---:|---:|---:|
| L 1 (pos 100) | 19.3 | 14.6 | 14.5 | 1.4 | 49 | 11.6 | +25.9 % |
| L 8 (pos 100) | 21.2 | 16.5 | 16.4 | 10.1 | 52 | 13.4 | +23.1 % |
| L 64 (pos 100) | 28.2 | 22.9 | 22.5 | 58.3 | 85 | 22.2 | +3.2 % |
| L 256 (pos 100) | 69.3 | 65.1 | 64.8 | 82.0 | 87 | 67.3 | -3.3 % |
| L 1024 (pos 100) | 230.5 | 225.6 | 225.5 | 94.7 | 91 | 225.2 | +0.2 % |
| L 2048 (pos 100) | 446.6 | 438.0 | 434.6 | 97.6 | 92 | 459.9 | -4.8 % |
| L 40000 (pos 100) | 8169 | 8174 | 8154 | 102.1 | 95 | 8065 | +1.3 % |

- `fill_idle`: L 1 14.6 us (11.7 OFF), L 8 16.5 (13.5 OFF), L 64 22.9 (22.1 OFF), L 256 65.1 (64.1 OFF). The op has one column at small L. Above L 256 no change.
- A warm call (no rerun) minus a rerun call, us: L 1 +4.7, L 8 +4.7, L 64 +5.3, L 256 +4.2, L 1024 +4.9, L 2048 +8.6, L 40000 -4.6.

Reference: the measurement of 2026-11-12 (kept; the `change` column above is against it).


| L | us | with `rope_per_chunk` us | GB/s | build of 2026-11-10 us (warm) | floor us (model) | % of floor |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.6 | 9.8 | launch bound | 20.4 | 7 | 60 (71 with the flag) |
| 2 | 11.8 | not measured | launch bound | 20.4 | - | - |
| 8 | 13.4 | 10.9 | launch bound | 20.5 (L 4) | - | - |
| 16 | 15.4 | 13.2 | 22 | 21.4 | - | - |
| 36 / 37 | 16.1-18.6 | not measured | 40-48 | 23.2-23.8 | 14.5 | 78-90 |
| 64 | 22.2 | 22.5 | 60 | 28.2 | - | - |
| 256 | 64.5-67.3 | not measured | 79-83 | 69.0-72.1 | 56 | 83-87 |
| 1024 | 225.2 | not measured | 95 | 231.3 | 205 | 91 |
| 2048 | 435.7-459.9 | not measured | 93-98 | 440.7-462.0 | 403 | 88-92 |
| 4095 | 852.0 (848-852) | not measured | 100 | 848.9 | 798 | 94 |
| 4096 | 849 (847-851) | not measured | 101 | - (not allowed) | 800 | 94 |
| 4097 | 848 (847-849) | not measured | 101 | - | 800 | 94 |
| 8192 | 1674 (1673-1677) | not measured | 102 | - | 1600 | 96 |
| 12286 (2 passes) | 2497 (2495-2498) | not measured | 103 | - | 2400 | 96 |
| 16384 (2 passes) | 3313 (3312-3313) | not measured | 103 | - | 3200 | 97 |
| 40000 (4 passes, kv_rows 40197: 4 output BDs) | 8065 | not measured | 104 | - | 7800 | 97 |

The ranges at L >= 256 are DDR noise of a loaded machine (other jobs used the DDR). Floor: `../redesign/rowops/REPORT.md` section 2.
L >= 4096: measured 2026-11-12 on a quiet machine (load < 1), 1 cold + 100 reruns, median of 5 runs, 3 `make test` runs
(range in the brackets); 40000: median of 3 runs, one process. GB/s = L x 20864 B / time. The floor at L >= 4096 is the model floor of L 4095 (798 us)
scaled with L (`model`, not measured again). The rows 4096 .. 40000 are checked against the CPU reference
(q / k rel L2 1.3e-3 .. 1.4e-3, cosine 0.999999, v exact, cache rows around untouched).
Numerics: q / k rel L2 6e-4 .. 1.4e-3 against the CPU fp32 reference (the kernel rounds the normed row to bf16 before
the rope; the reference does not). Cosine >= 0.9999990. v is exact. All checksums of q / k / v are equal to the first
version of the op (bit-exact in all 20 test cases).

## 4. What limits the speed now

- L <= 16 is launch bound. L 1 is 9.8 us with `rope_per_chunk` (2026-11-12; 14.6 us without the flag since `fill_idle`, 11.7 us with it OFF). About 2 us of it is the pos round trip for the K / V
  write address (k core -> lock -> uC: 8 reads, 8 writes, 2 pushes).
- `rerun`: in the op test it saves 7.6 us a call (L 1: 20.4 -> 12.9 us). The engine gets it only where two calls of the
  same program follow each other in a runlist and the app sets `rerun`. Today the engine sets `rerun` nowhere, and this op
  runs one time a layer (code read, 2026-11-12). So an engine call is a warm call. The sequence gains (one column, one
  output BD, `rope_per_chunk`: 3.1 us at L 1) do not need `rerun`. They were measured only with `rerun`.
- L >= 256 is DDR bound: 93-100 GB/s for R : W = 1 : 1, at 88-94 % of the DDR model.
- Evidence (trace, L 768, 2026-11-09): faster cores did not move the time (469 -> 450 us). The cores wait on their input
  lock 38 % of the time. The mem tile q-in channel is starved 57 %. Its q-out channel sees back pressure 58 %.
- The q core needs about 850 cycles a row. It is not the bound at L >= 256.
- The lever that stays at long L is a fusion with the op before (the qkv projection) or after (`attn_prefill`): the q, k, v
  rows are not written to DDR and read back (items 1 and 2 of section 6).

## 5. Tries that did not work

| try | result | rule to keep |
|---|---|---|
| pass 2 in groups of 4 heads (constant offsets) | 49 bundles a head, register spills: worse than 35 | one walking pointer, one head a trip |
| k core ring of 32 one-row BDs | build error | a core tile has 16 BDs for all its channels. Use BDs of whole blocks with lock counts. |
| `per_column` uC split with `npu_addr_to_addr` | throws "bundle needs one uC" | a Bundle needs an explicit uC: `cert::uc(2c)` |
| q rows on shim MM2S 2 (the other AXI interface) | L 2048 436-439 against 436-443 us; L 4095 853-866 against 851-873 us | the interface split gives nothing at the DDR bound |
| one column for L 16 / 32 / 64 | 15.8 / 20.0 / 28.9 us against 15.4 / 17.0 / 22.2 us on 3 columns | one column only for L <= 8 |
| `rerun` alone at L 2 and L 4 (3 columns) | 15.3 / 15.6 us against 12.9 us at L 1 | the warm reset hid the cost of a column (1.4 us + BDs) |
| `make trace` with the k core | the trace walker fails on the runtime loop count (2 of 3 builds) | trace the q cores only (`TRACE_K_CORE = 0`) |
| hand asm for pass 2 (not built) | model: 850 -> 630 cycles a row; no gain at the DDR bound | do not tune a core that waits |
| third read stream for the q rows (not built) | all 4 shim MM2S of a column are in use | - |
| both k heads in one pass (not built) | the K cache is head-major; the head stride is above the 22-bit BD step for kv_rows > 32767 | one BD a head for a large cache |

## 6. Open items

1. Fusion "qkv projection -> qk_norm_rope" (REPORT section 6, F3): the q, k, v rows (10 KB) are not written and not read
   back. Model: 388 us at L 2048 (the op is 435 us) and one launch less. Blocked: user decision; needs a post stage in the
   matmul program (a head is 256 columns = 4 output tiles of 64).
2. Fusion "qk_norm_rope -> attn_prefill": q (8 KB a row) is not written and not read back. Not in the report. Not measured.
   The decode path has this form (`attn_fused`).
3. Engine: `rope_per_chunk` for chunks of L <= 32 (item 3 of section 8). 1.8-2.5 us a call at L <= 16.
4. K / V write address with no uC patch: about 2 us at L 1. Needs the address at launch time (a sub-buffer of the cache
   as the argument; the launch library has no rebind call).
5. L 16 .. 32 on 2 columns: not measured.
6. General sizes (HEAD_DIM 128 / 384, other head counts): built from the config, not run on HW.
7. Hand asm pass 2 of the q core: only if the DDR time drops (after a fusion).

## 7. Known faults and limits

- The caller must keep `pos + L <= kv_rows`. pos is in device memory, so the sequence cannot check it. A larger pos writes
  past the cache rows. The same for the rope rows: `pos + rope_offset >= 0` and `pos + rope_offset + L` inside the table.
- L has no limit (2026-11-12). `sequence()` throws only for L < 1, `kv_rows < L`, and qkv / q rows past 4 GiB (the BD offset
  is 32 bit: L 233016 for qkv; section 2b). A call of more than `cols x 4095` rows runs in passes. No pad rows are read or written.
- Passes cost the uC time of a full launch (BDs, RTP words, header, token waits): about the time of a small call, not visible at
  L 8192 or more. Passes are not overlapped (the cores drain at the end of a pass). Not measured alone: the time of the drain.
- HEAD_DIM above 384 is not supported: the k header is one block of the 8-slot rope ring. ROPE_DIM must be 64. KV_HEADS must be even.
- `make trace` does not show the k core and the pos round trip (static BDs at pos 0 in the trace build).
- Platform fault (CAUSE FOUND AND FIXED 2026-11-14: a uC with no work in a call of a runlist; the launch library now gives every kernel work on every uC; see `../rms_add/NOTES.md` section 7. The old record follows): on 2026-11-11 a test process of this op did not return from a launch while 7 job chains used the
  NPU. The NPU was wedged until that process was stopped. Before it, `make test` passed 3 times and 20 cold starts passed.
  `make test` passes on the final code (2026-11-12). No hang and no wrong result of this design is known.
- L 4095 measured 848.9 (old, loaded machine) against 852.0 us (new, quiet machine, `make test` 2026-11-12). No loss.

## 8. Engine change list

1. Refresh `pkg/qk_norm_rope` (`make copy`). The call `metadata(L, kv_rows, pos, qkv, norm, rope, q, k, v)` works as before.
2. `rerun` is legal. It pays only when two calls of this program follow each other. The engine has no such place today.
3. Chunks of L <= 32: set `rope_per_chunk = true`. Before `forward_chunk`, copy the L rope rows of the chunk (rows
   `pos + rope_offset ..`, or the M-RoPE rows) to the spare rows at row `kv_rows` of `params` "rope" and sync them. Make
   the apps of these chunk sizes with `rope = params.bind(kArgParams, "rope", kv_rows * 128)`. For L >= 64 keep the offset form.
4. `kv_rows <= 32767` (the default is 4288) gives the one-BD output. No engine change.
5. L limit removed (2026-11-12): the generated header `qk_norm_rope_params.hpp` has no `MAX_ROWS` any more (it has `BD_ROWS_MAX`).
   The engine does not use `MAX_ROWS` of this op (code grep). No pad rows: the rows read and written are exactly L. No engine change.

## 9. How to build, test, trace; where the detail is

```
make -C qk_norm_rope package | test    # 25 cases (L up to 16384) + a mixed rerun runlist; ARGS="--cases 1@100,8@0m --calls 100 --rerun 0|1 --cols N"
                                       # more: ARGS="--cases 40000@5 --calls 20 --runs 3" (4 passes; about 1.2 GB of buffers)
make -C qk_norm_rope trace | dataflow  # one call of 768 rows, column 0 (q cores + mem tile)
```

A case is `L@pos`; the suffix `m` uses `rope_per_chunk`. The same inputs give the same checksum in each build.
`config.toml`: `HEAD_DIM`, `Q_HEADS`, `KV_HEADS`, `ROPE_DIM`, `EPS`. Tuned: 256 / 16 / 2 / 64. General: HEAD_DIM 128 or 384,
Q_HEADS 1 .. 16, KV_HEADS even 2 .. 16 (not run on HW). Not supported: see section 7.

- Floorplan, position independence, M-RoPE, Bind layouts: `README.md`.
- Floors, the DDR model, the stream form `qk_norm_rope_s` (not built), the fusion list: `../redesign/rowops/REPORT.md`.
- The full old work log (time model, assumption audit, review): `../redesign/notes_archive_2026-11-12/qk_norm_rope_NOTES.md`.
- There is no prototype. The arithmetic is that of the chess kernel of `FLM_Xclbin_AIE4` (bit-exact).
