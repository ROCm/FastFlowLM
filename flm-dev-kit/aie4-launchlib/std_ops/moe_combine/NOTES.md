<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe_combine / moe_combine_mxint8: notes

Weighted sum for one round of the prefill MoE token pool (`D = 2048`, 3 columns x 4 cores):
`out[t] = start[t] + sum_{k=0..n_t-1} bf16(w_tk * deq(y[row_tk]))` in fp32 table order.
`start` is `bf16(sw_t * deq(sy[t]))` (`kShared`) or fp32 `acc[t]`; `out` is bf16 (`kBf16`) or fp32 `acc[t]`.

## 1. Programs (verified 2026-11-28, HW build)

| Package | Programs (`mode & 3`) | Cores | Largest PM | Serves |
|---|---|---|---|---|
| `moe_combine_mxint8` | `moe_combine_mx_0..3` | 12 (3 x 4) | 4480 B | all `L >= 1`, `mode = 0..3` (+ `kSwDev`), `rerun = true` |
| `moe_combine` | `moe_combine_0..3` | 12 (3 x 4) | 3616 B | all `L >= 1`, `mode = 0..3` (+ `kSwDev`), `rerun = true` |

Mode bits: `0` (`fp32 -> fp32`), `1` (`kShared: mx36/bf16 -> fp32`), `2` (`kBf16: fp32 -> bf16`), `3` (`kShared|kBf16`).

## 2. Lineage

| Date | Change | Result |
|---|---|---|
| 2026-11-20 | 4 cores per column on `moe_combine` (`bf16`), core 0 steers shim MM2S 2 | L=2048 R=1: 3.44 ms -> 1.88 ms; PM ~11 KB |
| 2026-11-24 | `moe_combine_mxint8`: MX36 `y` + `sy` (2304 B/row), identity MMAC deq | PM 5280 B; bit-exact L=1..4096, R=1,2,4 |
| 2026-11-26 | `kSwDev = 4`: shim loopback copies `sw[t]` into `tab` word `TAB_IDX_SW` | +1..+17 us per call; bit-exact |
| 2026-11-28 | 4 mode programs (`0..3`), exact 1D `start`/`out` DDR bursts, 4x MemTile `y` slice, `*_init` identity load, in-register 2-step `acc`, isolated L1 banks, `BdBatch` + `rerun = true` | PM 4480 B (mx) / 3616 B (bf16); 1.25x-2.17x faster across modes; bit-exact L=1..4097 |

## 3. Warm NPU latency by mode (verified 2026-11-28, HW run, 20 reruns median, us)

| Design | Mode | L=1 (old -> new) | L=64 (old -> new) | L=512 (old -> new) | L=2048 (old -> new) | Speedup (L=2048) |
|---|---|---|---|---|---|---|
| `mxint8` | `0` (`mid`, n=8) | 49.3 -> 44.9 | 96.3 -> 77.0 | 343.6 -> 261.3 | 1181.0 -> 875.0 | 1.35x |
| `mxint8` | `1` (`kShared`, n=4) | 49.2 -> 44.4 | 85.4 -> 69.8 | 255.8 -> 204.3 | 829.7 -> 660.2 | 1.26x |
| `mxint8` | `5` (`kShared\|kSwDev`, n=4) | 49.9 -> 45.6 | 88.6 -> 71.5 | 259.0 -> 209.0 | 833.5 -> 665.6 | 1.25x |
| `mxint8` | `2` (`kBf16`, n=4) | 49.4 -> 44.4 | 85.9 -> 66.8 | 256.3 -> 190.1 | 825.3 -> 597.1 | 1.38x |
| `mxint8` | `3` (`kShared\|kBf16`, n=0 cvt) | 48.0 -> 43.5 | 74.3 -> 60.3 | 168.8 -> 133.1 | 460.6 -> 380.9 | 1.21x |
| `mxint8` | `3` (`kShared\|kBf16`, n=8) | 49.7 -> 44.8 | 102.0 -> 78.6 | 389.4 -> 271.5 | 1374.7 -> 917.9 | 1.50x |
| `mxint8` | `7` (`+kSwDev`, n=8) | 51.2 -> 46.1 | 105.5 -> 80.6 | 392.7 -> 274.6 | 1380.2 -> 921.7 | 1.50x |
| `bf16` | `0` (`mid`, n=8) | 43.3 -> 39.7 | 79.2 -> 72.9 | 265.5 -> 254.4 | 891.3 -> 866.2 | 1.03x |
| `bf16` | `1` (`kShared`, n=4) | 43.4 -> 39.7 | 75.6 -> 63.2 | 215.6 -> 192.4 | 686.7 -> 623.6 | 1.10x |
| `bf16` | `5` (`kShared\|kSwDev`, n=4) | 44.3 -> 40.5 | 78.7 -> 65.4 | 218.5 -> 196.1 | 692.7 -> 629.4 | 1.10x |
| `bf16` | `2` (`kBf16`, n=4) | 43.4 -> 39.1 | 74.9 -> 61.7 | 288.2 -> 185.4 | 1006.1 -> 593.1 | 1.70x |
| `bf16` | `3` (`kShared\|kBf16`, n=0 cvt) | 43.0 -> 38.5 | 71.4 -> 54.6 | 183.5 -> 123.7 | 559.2 -> 352.6 | 1.59x |
| `bf16` | `3` (`kShared\|kBf16`, n=8) | 43.8 -> 39.7 | 92.0 -> 70.1 | 347.7 -> 249.3 | 1246.2 -> 846.5 | 1.47x |
| `bf16` | `7` (`+kSwDev`, n=8) | 45.5 -> 41.0 | 95.0 -> 72.4 | 363.7 -> 251.8 | 1266.5 -> 849.8 | 1.49x |

Random-scatter suite (`make test`, 10 runs, verified 2026-11-28, HW run):
- `test_moe_combine_mxint8` (median us): L=3 R=1 `63.4 -> 47.7`, R=4 `170.2 -> 115.5`; L=1024 R=1 `741.2 -> 478.2`;
  L=2048 R=1 `1872.8 -> 907.6` (swdev `1978.9 -> 912.7`, **2.17x**), R=2 `1671.3 -> 1293.6` (swdev `2182.7 -> 1298.6`), R=4 `3327.7 -> 2126.8`.
- `test_moe_combine` (`bf16`, best us): L=3 R=1 `91.7 -> 67.2`, R=4 `277.4 -> 202.4`; L=1024 R=1 `1271.3 -> 926.9`;
  L=2048 R=1 `2676.2 -> 1817.5` (mean `3034.5 -> 1890.9`, **1.60x**), R=2 `3508.6 -> 2656.8`, R=4 `4608.2 -> 4315.6`.
- `test_moe_pool_mxint8` (L=2048, pool 8448, 3 rounds): `20.79 -> 15.05 ms` (`0` differ). `test_moe_pool` (`bf16`): `18.05 ms` (`0` differ).

## 4. Architecture and limits (verified 2026-11-28, HW run)

- Exact DDR bytes (1.00x): linear 1D shim bursts read `2304 B` (`mx36`) or `4096 B` (`bf16`) on `kShared` and `8192 B` (`fp32`) else,
  and write `4096 B` (`kBf16`) or `8192 B` else. No 12-bit BD wrap limit on `L` (verified at `L = 4097`).
- MemTile `MT_S2MM_Y` receives full `y` rows into a 16-slot ring across banks 4..7 and `MT_MM2S_Y` (`ch 4..7`) slices quarter `k`
  (`576 B` `mx36` or `1024 B` `bf16`) to core `k`. Symmetric ring BDs + persistent `pp` keep ring phase valid across `rerun = true`.
- `*_init` loads `ident` once before `range_(sys.maxsize)` (`mxint8`). `combine_token` keeps 128 fp32 lanes in `s0..s3` across `k += 2`
  with zero L1 `acc` round-trips. L1 buffers sit in isolated 32 KB banks (`0`: `ring`/`ident`/`rtp`/`pp`, `1`: `tb0`/`sb0`/`cw`/`cp`, `2`: `tb1`/`sb1`, `3`: `out_ring`).
- Remaining limit: per-token Shim `TileControl` BD steering packets (`cw[0..7]` + `cp`) and random DRAM row activation on scattered `y` rows.
