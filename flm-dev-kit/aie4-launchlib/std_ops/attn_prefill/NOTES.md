# attn_prefill_mxint8 — NOTES

Copy of `attn_prefill` (see `../bf16/NOTES.md`) with an MXINT8 K/V cache, MX36 q in and MX36 out
(W2-attn, decision 12 phase 1, 2026-11-25; section W2-attn below). The rounds keep the bf16 math (stream-fed MMAC
leaves, classes, rounds) on bf16 K and V^T that the dequant pass makes.

## Inputs
- K and V: MXINT8 rows. A row = 8 blocks of 33 B (`[E][32 int8]`), value = int8 * 2^(E-133), 264 B a row a head.
  Row address = (head * rows + row) * 264 B. Rows past pos + L are not read for the result (the test fills them with E=255 and random m).
- q and out: MX36 rows `[L8][Q_HEADS * HEAD_DIM / 32][36 B]` (decision 21). gate (HAS_GATE): MX36 rows of
  `gate_stride` (the MX36 qkv of the dqmm; since 2026-11-27, plan step 9 "4c"; before: bf16). header: its own buffer (`hdr`, HDR_WORDS int32, `pack_header`).

## Design (what changed vs attn_prefill)
- The transposer pass is replaced by one dequant pass at the start of a launch, split over all 12 cores (v2, 2026-11-23).
  Column c takes the key blocks c, c + COLS, .. (`cnt` = header word `HDR_IDX_DQ + c`, in units). For each kv head h the
  column reads a K segment and a V segment of `cnt` MX units (shim BDs on `SHIM_K`, lengths from `HDR_IDX_DQE`).
- A unit = BLK = 64 MX rows. The mem tile K path (`kb[2]`, fixed length BLOCK_WORDS = 8192 words) needs 8192 words a
  unit, so each MX unit is read with a 2x overlap (4224 words of data + the next unit). Core `row` keeps unit `row` of
  each group of ROWS units (`read_mx`: its unit to L1, the other units to 576 B of junk in y0).
- Dequant on the core (`dequant`, `deq_k`, `deq_vt`, `stage`): `v128mxint8` pops + identity MMAC
  (`mac_conf(extract_v64mxint8(a,e), v64accfloat{}, 1)`, identity [64][66 B], E 127). K: 64 pops, into bf16
  [32][256] x 2 chunks. V: identity pops, filter_even / filter_odd into V^T d tiles. Keys past `kv_end` are zeroed.
  `deq_k` and `deq_vt` do 2 pops an iteration (one load latency for both; about 2x faster loops, v2).
- Out: O_DONE / O_CONS handshake (O_DONE released once at the start, so no dummy chunk). The scratch gets
  [unit][2 chunks]; the rounds read it as attn_prefill reads K and V^T. A core with no unit in the last group
  (odd KV_HEADS) sends 2 pad chunks (not tested on HW: the test model has an even KV_HEADS).
- Sequence (single uC): the dequant pass of all columns, wait, then the rounds of attn_prefill.

## PM
- Images 14624 B (gate) of 16128 B: 1504 B free. (verified 2026-11-26, build, `llvm-size` of all 12 core.elf)
  Nogate 14496 B (1632 B free; verified 2026-11-26, build only). Before step 4a: 16064 B (gate), 15936 B (nogate).
- Step 4a (2026-11-26): the zero-overhead loop of `attn_pv` (II 64) now uses compact bundles. Only the last
  bundle of the body (at `_lend`) uses the full 32-B form. `gen_attn_asm.py` adds one nop slot (`loop_pad`) to a
  body bundle so that `_lend` stays 32-B aligned. `attn_pv` 5010 -> 3570 B (-1440 B). The schedule is the same:
  same cycles, same output. HW `make test`: the hashes of all 25 cases are identical to the old asm; the times are
  the same (512@0 561.4 -> 561.3, 2048@0 3018.4 -> 3017.4, 4096@0 8875.9 -> 8876.8 us).
  `attn_exp` (2354 B) stays straight line: its rows use different accumulators, so a loop needs a new schedule.
- PM lessons (W2-attn): unsigned `/` and `%` by a power of 2 (signed adds fix-up code); a ternary select in place
  of an if/else store; `zero_after` merged to one AND branch for K and V^T (-128 B). Each saved 32..96 B.

## Test (old: bf16 q / out, 2026-11-23; the current numbers are in section W2-attn)
- CPU reference = bf16 attn_prefill reference on the dequantized K/V (`common/mxint8_ref.hpp`). Each dequantized
  value is exact in bf16. Tolerances as attn_prefill: rel L2 < 5e-3, cos >= 0.99999, all finite.
- 25 cases PASS: rel L2 1.12e-3 .. 2.77e-3, cos >= 0.9999962, nonfinite 0.

## Times (us/call, warm median, 1 cold + N reruns)
Old MX = first copy (transposer replaced by a per-column dequant, 2026-11-18). bf16 = `attn_prefill` (2026-11-18).
| L@pos | old MX | MX v2 | bf16 | v2 - bf16 |
|---|---|---|---|---|
| 1@0 | 63.7 | 58.3 | 42.2 | +16.1 |
| 1@63 | 60.2 | 53.3 | 39.5 | +13.8 |
| 8@1 | 66.1 | 58.5 | 42.0 | +16.5 |
| 64@0 | 77.2 | 70.9 | 54.4 | +16.5 |
| 64@64 | 77.1 | 71.6 | 55.6 | +16.0 |
| 100@63 | 160.2 | 125.1 | 119.9 | +5.2 |
| 256@0 | 197.4 | 174.9 | 170.6 | +4.3 |
| 512@0 | 401.2 | 352.4 | 359.5 | -7.1 |
| 1@1984 | 247.4 | 176.3 | 135.4 | +40.9 |
| 64@1984 | 319.2 | 262.3 | 225.9 | +36.4 |
| 100@1000 | 413.8 | 292.8 | 300.5 | -7.7 |
| 256@1000 | 529.3 | 405.6 | 450.9 | -45.3 |
| 1024@0 | 882.8 | 803.2 | 813.9 | -10.7 |
| 1024@1000 | 1719.9 | 1528.2 | 1570.0 | -41.8 |
| 2048@0 | 2476.1 | 2300.3 | 2304.4 | -4.1 |
| 64@2048 | 344.8 | 287.5 | 236.7 | +50.8 |
| 256@4000 | 1494.0 | 1056.3 | 1153.6 | -97.3 |
| 64@4000 | 765.2 | 626.6 | 570.5 | +56.1 |
| 4096@0 | 7925.6 | 7522.0 | 7606.1 | -84.1 |
| 8192@0 | 28626.4 | 27988.1 | 28107.3 | -119.2 |
| 16384@0 | 106520.0 | 104516.5 | 105285.1 | -768.6 |
| 16384@16384 | 279879.8 | 275640.8 | 277034.1 | -1393.3 |
| 8192@24576 | 161302.5 | 157420.7 | 158409.5 | -988.8 |

## Bound
- MX v2 is at or below bf16 from L >= 256 (and at L = 100@1000). It is slower at short L: +14..17 us at 4 key
  blocks, +36..56 us at 32..64 key blocks with L <= 64.
- The dequant pass is data-movement bound. A build with the dequant compute removed (wrong output, HW 2026-11-23):
  1@0 50.9, 1@1984 166.0, 64@1984 238.4 us (v1 with compute: 59.9, 178.7, 247.6). The movement alone at 1@1984 is
  above bf16 (135.5). Compute adds about 7..12 us, not hidden at short L (one group, nothing to overlap).
- DDR per group: 32 KB bf16 written a core + 32 KB MX read a unit (2x overlap) = about 768 KB over 3 columns,
  about 7.1 us at 108 GB/s. The bf16 transposer moves about half of this.

## Open items
- Remove the 2x MX overlap read: the uC rewrites the mem tile K S2MM / MM2S BDs (length 4224, linear) for the
  dequant pass and restores them after. Estimate: -15..20 us at 1@1984. Risky (BD restore, locks).
- Dequant straight into the round images (no scratch write + reread) would remove most of the DDR traffic.
- PM: 1504 B free (step 4a). More: compact bundles in the other straight-line leaves (`attn_exp`, `attn_mm`).
- Odd KV_HEADS (pad chunks) and HAS_GATE = 0 are not tested on HW. No chain test with an MX cache writer.
- MX x MX QK / PV: not built. Feasibility, measured steps, design and the remaining steps: section MX QK / PV.

## MX QK / PV (Agent C, 2026-11-24): feasibility and measured steps

Result: the MX QK / PV path is NOT built. The blocker is core L1 (128 KiB), not PM and not the MMAC rate.
The op code is the v2 code above (test PASS 25/25, 2026-11-23).

### Measured steps (HW, one core, bench <work>/r2/mxint8/opt/Cw/bench, bit-exact vs common/mxint8_ref)
| step | what | cycles | check |
|---|---|---:|---|
| S1 | MX tile 64 x 64 x 256 (dqmm `mx_leaf`, x33 A, W36 staged B, acc fp32 in L1 loaded and stored) | 563 | exact |
| S1 | the same, 2 chunks (512 K) | 762 (+199 a chunk) | exact |
| S2 | P bf16 [64][64] -> MX 36-B A form [row][72] (C, `fifo_st_push_conv_v64mxint8_ebs32`, 4 rows unrolled) | 269 | exact (pack36 of quantize) |
- Method: wall time of REPS 1 vs REPS 201 / 1001 in one launch (median of 4), 1.2 GHz. Scripts `run_leaf3.py`, `run_pconv.py`.
- An A operand in the 36-B form pops as `v128mxint8_ebs8_unaligned` (144 B = 2 rows) (dqmm bench `leaf2.cc`, C form).
  So P and V^T need no 36 -> 33 B repack: the conv store output feeds the MMAC.

### Cycle model of one key block (64 q rows x 64 keys), long L
| part | bf16 now (trace 11-12) | MX (from S1, S2) |
|---|---:|---:|
| QK | about 600 (`attn_mm`, 8 steps, stream-fed) | about 290 (one chunk, acc not stored) |
| bias step + exp2 + l (`attn_exp` 263, `attn_l` 125) | 388 | 388 |
| C glue (calls, mask, range check) | about 390 + 140 | about 530 |
| P -> MX | 0 | 269 (C) / about 100 (asm, estimate) |
| PV (4 d tiles) | 1358 | 4 x 563 / 4 = 563 with PASS 4 (one chunk = 256 keys); about 920 with PASS 2 |
| sum | 2734 | about 1870 - 2040 (PASS 4): 1.34 - 1.46x |

### Why it does not fit now (L1 of a core, sizes from routed.mlir, KiB)
- Now: q bf16 32, y 4 x 16 = 64, P 16, img 4, xb 4, ol + hdr 0.6, stack 3: 123.6 of 128 KiB.
- MX QK needs K staged from L1: `mxi_za` loads only from memory (ISA rule-1335, `vldb mxi_za`); no stream path.
  K block in W36 form [step 4][key 64][72] = 18 KiB.
- MX PV needs V^T and P in L1. The PV gain needs many keys a y load + store (S1: about 360 cycles of fixed cost a
  64 x 64 tile). PASS 4 (one 256-key chunk): V^T 18 KiB a d tile, P MX 18 KiB.
- PASS 4, q MX 36-B (18 KiB), no bf16 P, one K buffer, two V^T tile buffers: 18 + 64 + 18 + 36 + 18 + 8.6 + 3 =
  about 166 KiB. Over by 38 KiB. PASS 1 fits nearly (about 133 KiB) but then PV pays the y round trip a block: no gain.
- ROWS_Q 32 fits (about 111 KiB), but each core then reads K / V for 32 q rows: the DDR bytes a q row are those of
  bf16 today. At 16384@0 the op reads about 8.4 GB in 104 ms (80 GB/s); 1.4x needs about 112 GB/s of the 137 GB/s
  read ceiling (aie4-facts.md). Possible, no margin.
- PV only (QK bf16, PASS 2, one V^T buffer of 9 KiB): about 134 KiB, and V^T needs a core S2MM (both are in use:
  q, gate) or a core copy from the stream (144 cycles a tile, not hidden). Gain about 150 cycles a block (5 %).

### PM (not the blocker)
- `.text` now (llvm-nm of kernel/attn_prefill_mx.o): attn_pv + attn_mm 5010, attn_prefill_mx_core 2656, attn_exp 2122,
  dequant 1184, rescale 768, zero_after 704, deq_vt 608, row_bias 480, attn_l 420, deq_k 416, read_mx 352,
  attn_fin_asm 276, attn_hdr 206, mask_image 192, stage 160. Image 16064 B (64 B free).
- MX path: remove attn_pv / attn_mm (5010), add one MX leaf for QK and PV (dqmm `mx_leaf` 4360 B; an attention leaf
  with no acc load for QK is smaller). deq_k / deq_vt become the conv stores of the prep pass. About PM neutral.

### Ways forward (each needs a lead / user decision; remaining steps in order)
A. MX QK only, ROWS_Q 64 (about 1.1x at long L; fits L1 at about 127.6 KiB with one K buffer):
   1. Contract: q from `qk_norm_rope_mxint8` in the 36-B MX form [step][row][72] of a core block. A q core makes it
      with a conv store to L1 + core MM2S (no stream puts, so not the put bound of the 11-24 MX q test).
   2. Prep pass (replaces the dequant pass for K): K -> W36 [block][step][key][72] in the DDR scratch (identity MMAC,
      then conv store). Lossless for a HW-quantized cache (max |m| >= 64 keeps E). V^T stays bf16 (as now).
   3. K blocks by core S2MM into one 18 KiB L1 buffer (K(b+1) lands during exp(b)). q and K share one S2MM channel
      (the mem tile sends q, then the K blocks of the round, on one route).
   4. MX QK leaf (no acc load / store), then the bias step (bf16 MMAC config) and `attn_exp` as now. QK about
      600 -> 290 cycles a block (S1 model): -310 of 2734.
   5. Test: bit-exact S (mx_matmul) by a debug dump of one block; op level as now; quality vs bf16 reported.
B. MX QK + PV, ROWS_Q 32 (model 1.34-1.46x on the key block, DDR near its ceiling at long L): a new program
   (all of design.py, sequence, tables, leaves for 32 rows). P -> MX in the exp leaf (agent I), V^T requant along
   keys in the prep pass (MX error, accepted), MX PV leaf with one 256-key chunk a y round trip.
- PM is about neutral for A and B (MX leaf in, `attn_mm` / `attn_pv` out). 64 B free now: build A or B as a swap.

## Softmax for agent I (2026-11-24, from kernel/asm_row/gen_attn_asm.py and the 11-12 trace)
- Per key block: `attn_exp` (asm, 263 cycles, 2122 B PM, straight line, no loop): 32 `vldb za` of the bias image,
  64 MMACs (bias step: row bias + causal mask), then 128 half rows: `vmul.f` (c acc) -> `vexp2.bf16` (+7) -> `vst` (+2),
  one half row a cycle (v slot bound: 128). The exp part starts after the last MMAC + ACC_GAP 7.
- `attn_l` (asm, 125 cycles, 420 B): l += P x ones (2 MMACs on the P images).
- C around it, per block (about 390 cycles in the QK + exp + l part): `mask_image` (192 B, a block with a partial
  mask), `zero_after` (704 B, the last block), call / branch overhead. Per pass: `rescale` (768 B, about 45 cycles
  when no row is over L_LIMIT). Per round: `row_bias` (480 B).
- Gains in sight: overlap the exp of row r with the bias MMACs of rows > r (about -80 cycles), fold `zero_after` /
  `mask_image` into the bias image (they are lane masks), and do the range check in the exp leaf. PM free: 64 B, so
  a new leaf must replace C code of the same size.

## Softmax asm, agent I (2026-11-24, HW runs, logs in <work>/r2/mxint8/opt/I)

Changes (math untouched; all 25 test outputs bit-identical to the base, FNV hash per case):
- `attn_exp` and `attn_l` merged into one asm leaf `attn_exp(P, xb, img, P1, c, ones_l)`. The l row sums use
  MMACs on the P images inside the exp schedule (`L_MMAC_ROW = 36`), and a short tail does vlda/vadd.f/vst of l.
  The C call of `attn_l` and the zero glue before it are gone. Accumulator ring of 2 (`mmac_step` ring param).
- `attn_prefill_mx.cc`: after `deq_k`, K rows at or above the valid key count are zeroed. Keys >= kv_end then give
  a finite score; the mask sets their P to 0 (no NaN from stale L1 in the l MMACs).
- `EXP_LAG = 40`: the exp read of a row starts 40 cycles after its bias MMAC (row r at T+6+r). Measured rule:
  30 and 37 give wrong rows, 35 gives NaN, 40 is bit-exact. Reason not known (MMAC throughput or bank effect).
- vexp2 outputs must not use the MMAC x ring (x4..x7 for XE): an alias gave wrong data.
- `ST_LD = 4` (was 8): vst -> vldb of the same L1 line. 8, 4 and 2 give the same hashes; 4 is kept for margin.
- Test only: `host/test_attn_prefill_mx.cpp` prints `hash %016llx` (FNV-1a of the output) per case.

Cycles per key block (softmax part): before attn_exp + C glue + attn_l (about 390 cyc incl. calls);
after one call of 280 bundles. Calibration: +30 nop bundles in attn_exp = +1115 us at 16384@0 (37 us/cyc/block);
removing attn_exp costs 14640 us less -> the call costs about 395 cyc/block in the runtime. So about 110 cyc/block
are stalls or call overhead not in the bundle count (no trace host for this op; open).
Net gain measured: about -70 cyc/block (2580 us at 16384@0).

Times (us/call, default test calls; bf16 = attn_prefill):
| case | before | after | bf16 | after vs bf16 |
|---|---|---|---|---|
| 1024@0 | 781.0 | 770.2 | 813.9 | 1.057x |
| 4096@0 | 7486.7 | 7324.1 | 7606 | 1.039x |
| 16384@0 | 104367.0 | 101719.1 | 105285 | 1.035x |
| 16384@16384 | 275441.7 | 268030.9 | - | - |
PM: largest image 16064 -> 16032 B (96 B free in the bank).

Tried, not kept: l check inline before rescale (same hashes, no gain, +32 B PM).
Probe: no rescale = -1.9 % at 16384@0 (rescale events are real cost; a fast path must stay bit-exact).
Open: the 1.1x target is not reached. Softmax is about 14 % of the time at 16384@0; the 110 unexplained
cyc/block and the QK/PV part are the bigger levers.

## W2-attn (2026-11-25): decision 12 phase 1 (MX q in, MX o out)
Decision 12 (user, 2026-11-25): MX Q K^T with K as stored, fp32 S / softmax / m / l / O, bf16 P, V dequantized to
bf16 in L1 overlapped with the matmuls, bf16 P V, MX o out. Done here: MX36 q in (the core makes bf16 q), MX36 o out,
padded scratch. NOT done: MX QK and the V dequant in L1 (blocker below).
- Dequant layout SHARE = PIECES / 2 cores a unit: core `row` makes unit row / SHARE, pieces 2 (row % SHARE) and + 1.
  Reason: MT_MM2S_O sends 2 out chunks of each core in turn, so a unit must come from SHARE cores in that order.
- Scratch: a block is SBLOCK_WORDS (PIECES pieces, OUT_CHUNK_WORDS apart, as the cores send them); a dump area of
  DUMP_BLOCKS takes the pad items (`scratch_elems`).
- K BD of the rounds: sizes {rounds, blocks, 1, PIECES, PIECE_WORDS}, strides {0, SBLOCK, 0, OUT_CHUNK, 1} (the
  pieces are OUT_CHUNK_WORDS apart, not contiguous).
- Test (verified 2026-11-25, HW run, `make test`): gate 25 cases + chain PASS, cos 0.99995, relL2 about 9-10e-3
  (MX tolerance cos >= 0.999, relL2 <= 3e-2). Nogate (`config_nogate.toml`, build_nogate): 25 cases PASS.
- Trace build: `make trace` (trace.toml, buffer 7) and `make trace CONFIG=<abs>/config_nogate.toml
  TRACE_TOML=<abs>/trace_nogate.toml OP_BLD=<abs>` (buffer 6). Host `host/trace_attn_prefill_mxint8.cpp`.
  Trace L 256 pos 1000 (verified 2026-11-25, HW run): gate launch 820.6 us, cos 0.99995, relL2 9.9e-3;
  nogate launch 790.3 us, cos 0.99996, relL2 8.5e-3. Core 0,2 issue 92 %.

Times (us/call, warm median; gate / nogate):
| L@pos | gate | nogate |
|---|---|---|
| 1@0 | 78.6 | 77.3 |
| 64@0 | 122.9 | 126.5 |
| 256@0 | 274.0 | 278.8 |
| 1024@0 | 1168.8 | 1117.6 |
| 1024@1000 | 1897 | 1866.9 |
| 2048@0 | 3031 | 2974.4 |
| 4096@0 | 8860 | 8756.2 |
| 8192@0 | 30116 | 30012.8 |
| 16384@0 | 107955 | 107490.5 |
| 16384@16384 | 274388 | 273437.6 |
| chain (gate) | 262.4 | - |

Blocker (reported, not solved): L1 of a core at ROWS_Q 64: q MX 18 + y 64 + P 16 + img/xb 8 + stack 3 = 110 KiB;
+ one MX K block (16.5 KiB, `vldb mxi_za` loads only from L1) = about 126 of 128 KiB. No room for the MX V block and
the bf16 V^T tile of the V dequant in L1.
ROWS_Q 32 frees L1 but needs a rewrite of all asm leaves (attn_asm, fin_asm, exp). This needs a lead / user decision.

## 4c (2026-11-27): MX36 gate input

- The gate rows come from the MX36 qkv (`dqmm_mxint8` x36 output); the kernel decodes them to bf16 (identity MX
  MMAC). Rule: a bf16 MMAC overwrites the MX staging matrix, so the kernel restages the identity before each MX
  decode that follows bf16 MMACs. The identity is made with vector zero stores.
- Test (verified 2026-11-27, HW run): 26 cases PASS. PM 14944 B. Chain with `qk_norm_rope_mxint8` (MX36 qkv in)
  at L64: cos 0.9999498, 252 us.
- Engine A/B (ED synth, attention layer): L512 2.084 vs 2.076 ms, L2048 8.22 vs 8.25 ms. Neutral; KEEP.
