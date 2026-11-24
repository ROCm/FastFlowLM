# attn_prefill_mxint8 — NOTES

Copy of `attn_prefill` (see `../attn_prefill/NOTES.md`). Only the K/V inputs change: the KV cache is MXINT8.
q stays bf16. The bf16 math (stream-fed MMAC leaves, classes, rounds) is unchanged.

## Inputs
- K and V: MXINT8 rows. A row = 8 blocks of 33 B (`[E][32 int8]`), value = int8 * 2^(E-133), 264 B a row a head.
  Row address = (head * rows + row) * 264 B. Rows past pos + L are not read for the result (the test fills them with E=255 and random m).
- q, gate, out, header: as `attn_prefill`.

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
- Package PM image 16064 B of 16128 B (64 B free). `read_mx` 0x160, `dequant` 0x4a0. (verified 2026-11-23, build)

## Test (verified 2026-11-23, HW run, `make test`, log <work>/r2/mxint8/review/test_v2.log)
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
- PM: 64 B free. A hand asm dequant must replace C code of the same size.
- Odd KV_HEADS (pad chunks) and HAS_GATE = 0 are not tested on HW. No chain test with an MX cache writer.
