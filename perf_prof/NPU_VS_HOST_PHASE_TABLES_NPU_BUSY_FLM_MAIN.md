# NPU vs Host Compute — Device-Busy Phase Breakdown (FastFlowLM `main`, source HRX)

Device-busy (`npu_busy`) decomposition of host-vs-NPU time for the HRX text engines, in the same
5-quantity style as [`NPU_VS_HOST_PHASE_TABLES_NPU_BUSY.md`](NPU_VS_HOST_PHASE_TABLES_NPU_BUSY.md)
(which supersedes the host-wait-only [`NPU_VS_HOST_PHASE_TABLES_SHIPPED.md`](NPU_VS_HOST_PHASE_TABLES_SHIPPED.md)).
Every phase is split into the five quantities:

| metric | definition | meaning |
|---|---|---|
| **wall** | measured wall-clock for the phase | total time |
| **npu_busy** | NPU-executing wall on the single in-order stream (union of `[flush-submit, drain-wait-return]` intervals) | time the NPU is genuinely busy |
| **pure_host** | `wall − npu_wait` (`npu_wait` = host blocked in `hrx_stream_wait`) | host wall not blocked on the stream |
| **host_overlap** | `npu_busy − npu_wait` | host work **already hidden** behind a busy NPU |
| **npu_idle** | `wall − npu_busy` | host active **while the NPU is idle** — the only truly *reclaimable* host |

Identity (per row): `pure_host = host_overlap + npu_idle`. `npu_idle` (= the old report's
`reclaimable`) is the real host-optimization lever; `pure_host` over-states it by `host_overlap`.

---

## Status: 29 / 41 text configs clean — 12 not reported (see below)

The text-model set was **derived dynamically** from the live catalog (`src/model_list.json` ×
`engines.json`) so newly-introduced text models are included automatically — **41** text configs
(vs 28 in the prior report). Of these, **29 swept clean**; 2 of the 29 are further dropped from the
busy tables because their device-busy did not hook (see the note under Table 4), leaving **27–28
fully-decomposed rows per table**.

**The 12 non-clean configs are NOT an instrumentation problem** (a clean, *un*instrumented
upstream-`main` `flm` reproduces the crashes identically). They split into:

| bucket | configs | cause |
|---|---|---|
| decision models (not benchable) | `d1:2b`, `d1:3b` | `flm bench` N/A — these serve via `flm serve --decision`; derivation now excludes them |
| MTP speculative stall | `gemma4-mtp:e4b`, `gemma4e-mtp-flash:e4b` | hang right after "Speculative decoding enabled" (note: `qwen3.8-mtp:27b` is clean) |
| **HRX recycle-chain SIGSEGV** (iteration 2) | `bonsai:8b`, `llama3.1:8b`, `qwen3:8b`, `qwen3.5:9b`, `gemma4-it:26b-a4b`, `gemma4-it:e4b`, `gemma4e-flash:e4b`, `hy-memory:30b-a3b` | **pre-existing incompatibility between FastFlowLM `main` and source HRX `1cd2913922`** ("recycle chain commands") — segfault in `iree_hal_amdxdna_native_command_prepare_chain`. Full root-cause + minimal repro in **[`HRX_RECYCLE_CHAIN_SIGSEGV_REPRO.md`](HRX_RECYCLE_CHAIN_SIGSEGV_REPRO.md)** (for the HRX-fix agent). `hy-memory:30b-a3b` surfaced the same fault as an explicit `ERT state 5 / DEADLINE_EXCEEDED` dispatch timeout. |

The wedge-guard (serial, 3× retry, 20 s cooldown, hardware-context recreation) kept the NPU healthy
throughout; no run left the device wedged.

---

## Methodology

- **Runtime:** **source HRX built locally for the NPU** — `hrx-system @ 1cd2913922` configured with
  `IREE_HAL_DRIVER_AMDXDNA=ON` (the amdxdna native HAL; the default `IREE_HAL_DRIVER_AMDGPU`/HIP
  build does **not** drive the NPU). Install at `hrx-system/build/hrx-install`.
- **Instrumentation:** device-busy + phase-tag accounting added to the HRX C++ shim
  (`hrx_cpp.hpp`, byte-identical in the engine and app copies) and the bench harness
  (`benchmarking.hpp`). A busy "segment" opens at the first `hrx_stream_flush` after the NPU went
  idle (`note_flush`) and closes when the draining `hrx_stream_wait` returns (`note_busy_done`); the
  per-phase `npu_busy` is the union of those intervals. A shared mutex makes it safe for engines that
  dispatch from a background thread, and `set_phase()` drops any open segment at each phase boundary.
  A single process-wide accumulator is shared across `flm` and every engine `.so` via STB_GNU_UNIQUE
  (`u`) linkage on ELF (and the `__HRX_PH_ACCUM_PTR` env-pointer on Windows), so the harness and the
  engines read/write the same counters.
- **Engines:** all HRX engine `.so` in `src/lib/hrx` rebuilt from this worktree with the device-busy
  shim, linked and run against the source amdxdna HRX above.
- **Harness:** `perf_prof/phase_sweep.py` → `flm bench <tag> -i bench_1k_20.json` with
  `FLM_PUREHRX_PROFILE=1`; serial, wedge-guarded. Parsed with `perf_prof/make_report.py`.
- **Workload:** 1k context, **20 iterations** per model; each iteration = one prefill (`insert`) +
  a 32-token decode (`generate`). Per-request = 20-iter totals ÷ 20; per-token divides decode by
  generated tokens.
- **Caveats on a few rows:** fully-async-decode models (e.g. `qwen4:35b-a3b`) block the host for
  almost no `npu_wait`, so nearly all of `npu_busy` shows up as `host_overlap` (hidden), not
  `npu_idle`; a couple of models show a tiny negative `npu_idle` in per-token decode (sub-0.2%,
  measurement noise where the async busy union marginally exceeds the short per-token wall).

---

### Table 1 — Prefill (whole prefill phase, per request)

| model | wall (ms) | npu_busy (ms) | pure_host (ms) | host_overlap (ms) | npu_idle (ms) | % npu_idle | prompt tok |
|---|---|---|---|---|---|---|---|
| flint1.1:40b-a2.5b | 1180.347 | 500.624 | 681.138 | 1.415 | 679.723 | 57.6% | 45 | <!-- was 1323.204 / 665.938 / 658.735 / 1.469 / 657.266 / 49.7% at FLINT_BATCH_GROUPS=4; see note [f1] -->
<!-- [f1] flint1.1 prefill after FLINT_BATCH_GROUPS default 4->1 (commit a58e3e732): wall -10.5%, npu_busy -24.8%, waits -53%, bit-identical, 0 wedges. %npu_idle *rose* 49.7->57.6% because the extra expert-pipeline groups were counting padded device dispatches as "busy"; removing them cut wall/TTFT and device work but exposed that the real reclaimable work is ~680ms of host-serial stages (router/gather/weighted-sum/norms). That ~680ms is the target of the next async-overlap commits (see perf_prof/FLINT_PREFILL_IDLE_ATTRIBUTION.md). Re-measured 2026-12-18 on worktree_for_flint_prefill_perf, source-HRX, bench_1k_20.json 20 iters. -->
| gemma3:1b | 455.380 | 402.788 | 54.984 | 2.391 | 52.592 | 11.5% | 53 |
| gemma3:4b | 141.639 | 104.169 | 40.695 | 3.226 | 37.470 | 26.5% | 53 |
| gemma4-it:12b | 1468.292 | 1364.539 | 108.379 | 4.626 | 103.753 | 7.1% | 53 |
| gemma4-it:e2b | 324.851 | 291.650 | 33.991 | 0.789 | 33.202 | 10.2% | 53 |
| gemma4e-flash:e2b | 174.279 | 141.364 | 33.323 | 0.408 | 32.915 | 18.9% | 53 |
| gpt-oss:20b | 2481.266 | 2326.248 | 217.202 | 62.184 | 155.018 | 6.2% | 114 |
| hy-mt2-flash:1.8b | 98.914 | 55.653 | 44.791 | 1.530 | 43.261 | 43.7% | 49 |
| lfm2:1.2b | 290.745 | 271.658 | 20.255 | 1.169 | 19.087 | 6.6% | 65 |
| lfm2:2.6b | 595.597 | 557.750 | 39.744 | 1.897 | 37.847 | 6.4% | 65 |
| llama3.2:1b | 290.453 | 271.958 | 19.739 | 1.245 | 18.494 | 6.4% | 81 |
| llama3.2:3b | 626.533 | 585.781 | 44.053 | 3.300 | 40.753 | 6.5% | 81 |
| nanbeige4.1:3b | 727.997 | 683.872 | 47.321 | 3.195 | 44.126 | 6.1% | 76 |
| phi4-mini-it:4b | 720.019 | 675.318 | 47.654 | 2.954 | 44.701 | 6.2% | 50 |
| qwen2.5-it:3b | 715.594 | 673.030 | 46.568 | 4.003 | 42.565 | 5.9% | 75 |
| qwen2.5vl-it:3b | 724.117 | 668.199 | 59.681 | 3.764 | 55.917 | 7.7% | 65 |
| qwen3.5:0.8b | 280.438 | 263.942 | 18.706 | 2.210 | 16.495 | 5.9% | 54 |
| qwen3.5:2b | 369.370 | 349.379 | 23.503 | 3.512 | 19.991 | 5.4% | 54 |
| qwen3.5:4b | 440.743 | 418.792 | 25.947 | 3.995 | 21.951 | 5.0% | 54 |
| qwen3.6-moe:35b-a3b | 2309.882 | 2062.232 | 345.599 | 97.949 | 247.650 | 10.7% | 54 |
| qwen3.8-mtp:27b | 4014.337 | 3302.362 | 712.079 | 0.104 | 711.975 | 17.7% | 58 |
| qwen3:0.6b | 357.312 | 332.029 | 26.654 | 1.371 | 25.283 | 7.1% | 59 |
| qwen3:1.7b | 468.701 | 435.073 | 35.325 | 1.697 | 33.628 | 7.2% | 59 |
| qwen3:4b | 822.465 | 767.166 | 57.522 | 2.224 | 55.298 | 6.7% | 59 |
| qwen3vl-flash:4b | 217.941 | 191.998 | 31.189 | 5.246 | 25.943 | 11.9% | 54 |
| qwen3vl-it:4b | 828.426 | 776.823 | 57.319 | 5.716 | 51.603 | 6.2% | 54 |
| qwen4:35b-a3b | 610.178 | 488.535 | 303.080 | 181.437 | 121.643 | 19.9% | 68 |

### Table 2 — Per-token decode

| model | wall (ms) | npu_busy (ms) | pure_host (ms) | host_overlap (ms) | npu_idle (ms) | % npu_idle | tok/s |
|---|---|---|---|---|---|---|---|
| flint1.1:40b-a2.5b | 46.301 | 43.112 | 4.591 | 1.402 | 3.189 | 6.9% | 21.6 |
| gemma3:1b | 22.565 | 21.196 | 2.352 | 0.984 | 1.368 | 6.1% | 44.3 |
| gemma3:4b | 48.281 | 46.359 | 3.176 | 1.253 | 1.922 | 4.0% | 20.7 |
| gemma4-it:12b | 156.151 | 151.408 | 7.544 | 2.801 | 4.744 | 3.0% | 6.4 |
| gemma4-it:e2b | 37.953 | 36.358 | 3.389 | 1.793 | 1.596 | 4.2% | 26.3 |
| gemma4e-flash:e2b | 39.096 | 37.581 | 3.010 | 1.495 | 1.515 | 3.9% | 25.6 |
| gpt-oss:20b | 51.573 | 50.584 | 2.034 | 1.045 | 0.989 | 1.9% | 19.4 |
| hy-mt2-flash:1.8b | 23.078 | 21.519 | 2.002 | 0.443 | 1.559 | 6.8% | 43.3 |
| lfm2:1.2b | 14.321 | 13.715 | 1.593 | 0.987 | 0.606 | 4.2% | 69.8 |
| lfm2:2.6b | 30.780 | 29.558 | 2.355 | 1.133 | 1.222 | 4.0% | 32.5 |
| lfm3:1.7b | 22.247 | 20.910 | 1.341 | 0.003 | 1.338 | 6.0% | 44.9 |
| llama3.2:1b | 15.026 | 14.568 | 1.061 | 0.604 | 0.458 | 3.0% | 66.6 |
| llama3.2:3b | 38.092 | 37.064 | 1.822 | 0.794 | 1.028 | 2.7% | 26.3 |
| nanbeige4.1:3b | 42.107 | 40.912 | 2.032 | 0.837 | 1.195 | 2.8% | 23.7 |
| phi4-mini-it:4b | 45.260 | 44.040 | 2.076 | 0.856 | 1.220 | 2.7% | 22.1 |
| qwen2.5-it:3b | 38.703 | 37.382 | 1.818 | 0.497 | 1.320 | 3.4% | 25.8 |
| qwen2.5vl-it:3b | 38.668 | 37.442 | 1.778 | 0.552 | 1.226 | 3.2% | 25.9 |
| qwen3.5:0.8b | 20.021 | 19.509 | 1.177 | 0.665 | 0.513 | 2.6% | 49.9 |
| qwen3.5:2b | 33.654 | 33.509 | 0.908 | 0.764 | 0.145 | 0.4% | 29.7 |
| qwen3.5:4b | 57.730 | 57.854 | 0.727 | 0.852 | -0.125 | -0.2% | 17.3 |
| qwen3.6-moe:35b-a3b | 58.432 | 58.500 | 0.670 | 0.738 | -0.068 | -0.1% | 17.1 |
| qwen3.8-mtp:27b | 293.926 | 277.034 | 16.897 | 0.005 | 16.891 | 5.7% | 3.4 |
| qwen3:0.6b | 20.584 | 18.791 | 2.113 | 0.321 | 1.793 | 8.7% | 48.6 |
| qwen3:1.7b | 21.659 | 20.448 | 1.951 | 0.740 | 1.210 | 5.6% | 46.2 |
| qwen3:4b | 48.201 | 46.541 | 2.455 | 0.796 | 1.660 | 3.4% | 20.7 |
| qwen3vl-flash:4b | 48.645 | 46.832 | 2.549 | 0.736 | 1.812 | 3.7% | 20.6 |
| qwen3vl-it:4b | 48.190 | 46.547 | 2.284 | 0.641 | 1.643 | 3.4% | 20.8 |
| qwen4:35b-a3b | 68.102 | 67.520 | 68.041 | 67.459 | 0.582 | 0.9% | 14.7 |

### Table 3 — All-token decode (per request)

| model | wall (ms) | npu_busy (ms) | pure_host (ms) | host_overlap (ms) | npu_idle (ms) | % npu_idle | tokens/iter |
|---|---|---|---|---|---|---|---|
| flint1.1:40b-a2.5b | 1481.623 | 1379.582 | 146.900 | 44.858 | 102.042 | 6.9% | 32 |
| gemma3:1b | 722.069 | 678.279 | 75.270 | 31.481 | 43.790 | 6.1% | 32 |
| gemma3:4b | 1545.000 | 1483.483 | 101.617 | 40.099 | 61.517 | 4.0% | 32 |
| gemma4-it:12b | 4996.842 | 4845.048 | 241.415 | 89.621 | 151.794 | 3.0% | 32 |
| gemma4-it:e2b | 1214.509 | 1163.440 | 108.433 | 57.365 | 51.069 | 4.2% | 32 |
| gemma4e-flash:e2b | 1251.067 | 1202.582 | 96.330 | 47.846 | 48.484 | 3.9% | 32 |
| gpt-oss:20b | 1650.324 | 1618.675 | 65.088 | 33.439 | 31.649 | 1.9% | 32 |
| hy-mt2-flash:1.8b | 738.509 | 688.616 | 64.053 | 14.161 | 49.893 | 6.8% | 32 |
| lfm2:1.2b | 458.267 | 438.872 | 50.983 | 31.588 | 19.395 | 4.2% | 32 |
| lfm2:2.6b | 984.959 | 945.856 | 75.356 | 36.252 | 39.104 | 4.0% | 32 |
| lfm3:1.7b | 711.915 | 669.106 | 42.901 | 0.092 | 42.809 | 6.0% | 32 |
| llama3.2:1b | 465.791 | 451.600 | 32.904 | 18.713 | 14.191 | 3.0% | 31 |
| llama3.2:3b | 1218.933 | 1186.038 | 58.289 | 25.393 | 32.896 | 2.7% | 32 |
| nanbeige4.1:3b | 1347.436 | 1309.182 | 65.025 | 26.771 | 38.254 | 2.8% | 32 |
| phi4-mini-it:4b | 1448.331 | 1409.293 | 66.437 | 27.400 | 39.037 | 2.7% | 32 |
| qwen2.5-it:3b | 1238.493 | 1196.238 | 58.160 | 15.906 | 42.254 | 3.4% | 32 |
| qwen2.5vl-it:3b | 1196.779 | 1158.822 | 55.043 | 17.086 | 37.957 | 3.2% | 30 |
| qwen3.5:0.8b | 640.677 | 624.274 | 37.676 | 21.274 | 16.402 | 2.6% | 32 |
| qwen3.5:2b | 1076.919 | 1072.289 | 29.062 | 24.433 | 4.630 | 0.4% | 32 |
| qwen3.5:4b | 1847.350 | 1851.335 | 23.276 | 27.261 | -3.985 | -0.2% | 32 |
| qwen3.6-moe:35b-a3b | 1869.839 | 1872.001 | 21.442 | 23.605 | -2.162 | -0.1% | 32 |
| qwen3.8-mtp:27b | 9405.622 | 8865.094 | 540.699 | 0.171 | 540.528 | 5.7% | 32 |
| qwen3:0.6b | 658.687 | 601.322 | 67.630 | 10.265 | 57.364 | 8.7% | 32 |
| qwen3:1.7b | 693.074 | 654.340 | 62.416 | 23.682 | 38.734 | 5.6% | 32 |
| qwen3:4b | 1542.433 | 1489.326 | 78.565 | 25.457 | 53.107 | 3.4% | 32 |
| qwen3vl-flash:4b | 1556.635 | 1498.635 | 81.567 | 23.567 | 58.000 | 3.7% | 32 |
| qwen3vl-it:4b | 1542.065 | 1489.505 | 73.088 | 20.527 | 52.561 | 3.4% | 32 |
| qwen4:35b-a3b | 2179.271 | 2160.654 | 2177.308 | 2158.692 | 18.617 | 0.9% | 32 |

### Table 4 — Whole-run (prefill + decode, per request)

| model | wall (ms) | npu_busy (ms) | pure_host (ms) | host_overlap (ms) | npu_idle (ms) | % npu_idle | — |
|---|---|---|---|---|---|---|---|
| flint1.1:40b-a2.5b | 2804.827 | 2045.520 | 805.635 | 46.328 | 759.308 | 27.1% |  |
| gemma3:1b | 1177.450 | 1081.068 | 130.254 | 33.872 | 96.382 | 8.2% |  |
| gemma3:4b | 1686.639 | 1587.652 | 142.312 | 43.325 | 98.987 | 5.9% |  |
| gemma4-it:12b | 6465.133 | 6209.586 | 349.794 | 94.247 | 255.547 | 4.0% |  |
| gemma4-it:e2b | 1539.360 | 1455.090 | 142.424 | 58.154 | 84.270 | 5.5% |  |
| gemma4e-flash:e2b | 1425.346 | 1343.946 | 129.653 | 48.254 | 81.399 | 5.7% |  |
| gpt-oss:20b | 4131.590 | 3944.923 | 282.290 | 95.623 | 186.667 | 4.5% |  |
| hy-mt2-flash:1.8b | 837.423 | 744.269 | 108.844 | 15.691 | 93.154 | 11.1% |  |
| lfm2:1.2b | 749.012 | 710.530 | 71.239 | 32.757 | 38.482 | 5.1% |  |
| lfm2:2.6b | 1580.557 | 1503.606 | 115.100 | 38.149 | 76.951 | 4.9% |  |
| llama3.2:1b | 756.243 | 723.558 | 52.643 | 19.958 | 32.685 | 4.3% |  |
| llama3.2:3b | 1845.467 | 1771.818 | 102.342 | 28.693 | 73.649 | 4.0% |  |
| nanbeige4.1:3b | 2075.433 | 1993.054 | 112.346 | 29.966 | 82.380 | 4.0% |  |
| phi4-mini-it:4b | 2168.349 | 2084.611 | 114.091 | 30.353 | 83.738 | 3.9% |  |
| qwen2.5-it:3b | 1954.087 | 1869.268 | 104.728 | 19.910 | 84.819 | 4.3% |  |
| qwen2.5vl-it:3b | 1920.896 | 1827.022 | 114.724 | 20.849 | 93.874 | 4.9% |  |
| qwen3.5:0.8b | 921.114 | 888.217 | 56.382 | 23.485 | 32.897 | 3.6% |  |
| qwen3.5:2b | 1446.289 | 1421.668 | 52.565 | 27.945 | 24.621 | 1.7% |  |
| qwen3.5:4b | 2288.093 | 2270.127 | 49.223 | 31.256 | 17.966 | 0.8% |  |
| qwen3.6-moe:35b-a3b | 4179.721 | 3934.233 | 367.042 | 121.554 | 245.488 | 5.9% |  |
| qwen3.8-mtp:27b | 13419.959 | 12167.456 | 1252.778 | 0.276 | 1252.503 | 9.3% |  |
| qwen3:0.6b | 1015.998 | 933.351 | 94.284 | 11.637 | 82.647 | 8.1% |  |
| qwen3:1.7b | 1161.775 | 1089.413 | 97.741 | 25.379 | 72.362 | 6.2% |  |
| qwen3:4b | 2364.898 | 2256.492 | 136.087 | 27.681 | 108.406 | 4.6% |  |
| qwen3vl-flash:4b | 1774.576 | 1690.633 | 112.756 | 28.813 | 83.943 | 4.7% |  |
| qwen3vl-it:4b | 2370.491 | 2266.327 | 130.407 | 26.244 | 104.164 | 4.4% |  |
| qwen4:35b-a3b | 2789.448 | 2649.189 | 2480.388 | 2340.129 | 140.259 | 5.0% |  |

> **Device-busy not captured (rows dropped above):** inkling-2:mini, lfm3:1.7b. These models swept clean (they emit an `[hrxphase]` block) but their engine's device dispatch did not route through the instrumented `run`/`runlist` shim in at least one phase, so `npu_busy = 0` there. Reporting them would show a false 100% `npu_idle`; excluded instead.

<!-- raw: [{"tag": "flint1.1:40b-a2.5b", "iters": 20, "prompt_tokens": 900, "gen_tokens": 640, "pf_wall": 26464.0797, "pf_npu": 13289.3759, "de_wall": 29632.467, "de_npu": 26694.4638, "other_npu": 0.0, "pf_busy": 13318.7599, "de_busy": 27591.6321}, {"tag": "gemma3:1b", "iters": 20, "prompt_tokens": 1060, "gen_tokens": 640, "pf_wall": 9107.6095, "pf_npu": 8007.935, "de_wall": 14441.381, "de_npu": 12935.9752, "other_npu": 0.0, "pf_busy": 8055.765, "de_busy": 13565.5893}, {"tag": "gemma3:4b", "iters": 20, "prompt_tokens": 1060, "gen_tokens": 640, "pf_wall": 2832.7822, "pf_npu": 2018.8726, "de_wall": 30900.002, "de_npu": 28867.6712, "other_npu": 0.0, "pf_busy": 2083.3844, "de_busy": 29669.6548}, {"tag": "gemma4-it:12b", "iters": 20, "prompt_tokens": 1060, "gen_tokens": 640, "pf_wall": 29365.8327, "pf_npu": 27198.2514, "de_wall": 99936.835, "de_npu": 95108.5368, "other_npu": 0.0, "pf_busy": 27290.7724, "de_busy": 96900.9523}, {"tag": "gemma4-it:e2b", "iters": 20, "prompt_tokens": 1060, "gen_tokens": 640, "pf_wall": 6497.026, "pf_npu": 5817.2075, "de_wall": 24290.177, "de_npu": 22121.509, "other_npu": 0.0, "pf_busy": 5832.9942, "de_busy": 23268.8059}, {"tag": "gemma4e-flash:e2b", "iters": 20, "prompt_tokens": 1060, "gen_tokens": 640, "pf_wall": 3485.5811, "pf_npu": 2819.1121, "de_wall": 25021.33, "de_npu": 23094.7334, "other_npu": 0.0, "pf_busy": 2827.2785, "de_busy": 24051.6468}, {"tag": "gpt-oss:20b", "iters": 20, "prompt_tokens": 2280, "gen_tokens": 640, "pf_wall": 49625.3253, "pf_npu": 45281.2822, "de_wall": 33006.474, "de_npu": 31704.7141, "other_npu": 0.0, "pf_busy": 46524.9596, "de_busy": 32373.4938}, {"tag": "hy-mt2-flash:1.8b", "iters": 20, "prompt_tokens": 980, "gen_tokens": 640, "pf_wall": 1978.2726, "pf_npu": 1082.4541, "de_wall": 14770.179, "de_npu": 13489.1104, "other_npu": 0.0, "pf_busy": 1113.0576, "de_busy": 13772.3234}, {"tag": "inkling-2:mini", "iters": 20, "prompt_tokens": 1240, "gen_tokens": 640, "pf_wall": 19708.9569, "pf_npu": 0.0, "de_wall": 39976.322, "de_npu": 0.0, "other_npu": 0.0, "pf_busy": 0.0, "de_busy": 0.0}, {"tag": "lfm2:1.2b", "iters": 20, "prompt_tokens": 1300, "gen_tokens": 640, "pf_wall": 5814.89, "pf_npu": 5409.7816, "de_wall": 9165.347, "de_npu": 8145.6798, "other_npu": 0.0, "pf_busy": 5433.1578, "de_busy": 8777.4416}, {"tag": "lfm2:2.6b", "iters": 20, "prompt_tokens": 1300, "gen_tokens": 640, "pf_wall": 11911.9489, "pf_npu": 11117.0724, "de_wall": 19699.19, "de_npu": 18192.0723, "other_npu": 0.0, "pf_busy": 11155.0085, "de_busy": 18917.1114}, {"tag": "lfm3:1.7b", "iters": 20, "prompt_tokens": 1180, "gen_tokens": 640, "pf_wall": 3890.1982, "pf_npu": 0.0, "de_wall": 14238.306, "de_npu": 13380.2889, "other_npu": 0.0, "pf_busy": 0.0, "de_busy": 13382.1236}, {"tag": "llama3.2:1b", "iters": 20, "prompt_tokens": 1620, "gen_tokens": 620, "pf_wall": 5809.0512, "pf_npu": 5414.2614, "de_wall": 9315.814, "de_npu": 8657.7397, "other_npu": 0.0, "pf_busy": 5439.168, "de_busy": 9032.0007}, {"tag": "llama3.2:3b", "iters": 20, "prompt_tokens": 1620, "gen_tokens": 640, "pf_wall": 12530.6673, "pf_npu": 11649.606, "de_wall": 24378.667, "de_npu": 23212.8966, "other_npu": 0.0, "pf_busy": 11715.6114, "de_busy": 23720.7513}, {"tag": "nanbeige4.1:3b", "iters": 20, "prompt_tokens": 1520, "gen_tokens": 640, "pf_wall": 14559.9458, "pf_npu": 13613.5322, "de_wall": 26948.724, "de_npu": 25648.2244, "other_npu": 0.0, "pf_busy": 13677.4345, "de_busy": 26183.6426}, {"tag": "phi4-mini-it:4b", "iters": 20, "prompt_tokens": 1000, "gen_tokens": 640, "pf_wall": 14400.3713, "pf_npu": 13447.2822, "de_wall": 28966.616, "de_npu": 27637.8753, "other_npu": 0.0, "pf_busy": 13506.356, "de_busy": 28185.8687}, {"tag": "qwen2.5-it:3b", "iters": 20, "prompt_tokens": 1500, "gen_tokens": 640, "pf_wall": 14311.8829, "pf_npu": 13380.5221, "de_wall": 24769.854, "de_npu": 23606.6451, "other_npu": 0.0, "pf_busy": 13460.5908, "de_busy": 23924.7671}, {"tag": "qwen2.5vl-it:3b", "iters": 20, "prompt_tokens": 1300, "gen_tokens": 619, "pf_wall": 14482.3358, "pf_npu": 13288.717, "de_wall": 23935.583, "de_npu": 22834.7304, "other_npu": 0.0, "pf_busy": 13363.9885, "de_busy": 23176.4434}, {"tag": "qwen3.5:0.8b", "iters": 20, "prompt_tokens": 1080, "gen_tokens": 640, "pf_wall": 5608.7532, "pf_npu": 5234.638, "de_wall": 12813.53, "de_npu": 12060.0019, "other_npu": 0.0, "pf_busy": 5278.8457, "de_busy": 12485.4894}, {"tag": "qwen3.5:2b", "iters": 20, "prompt_tokens": 1080, "gen_tokens": 640, "pf_wall": 7387.4024, "pf_npu": 6917.3425, "de_wall": 21538.371, "de_npu": 20957.1239, "other_npu": 0.0, "pf_busy": 6987.5802, "de_busy": 21445.7792}, {"tag": "qwen3.5:4b", "iters": 20, "prompt_tokens": 1080, "gen_tokens": 640, "pf_wall": 8814.8656, "pf_npu": 8295.9282, "de_wall": 36946.995, "de_npu": 36481.4745, "other_npu": 0.0, "pf_busy": 8375.837, "de_busy": 37026.695}, {"tag": "qwen3.6-moe:35b-a3b", "iters": 20, "prompt_tokens": 1080, "gen_tokens": 640, "pf_wall": 46197.6438, "pf_npu": 39285.6556, "de_wall": 37396.776, "de_npu": 36967.9295, "other_npu": 0.0, "pf_busy": 41244.6364, "de_busy": 37440.0205}, {"tag": "qwen3.8-mtp:27b", "iters": 20, "prompt_tokens": 1160, "gen_tokens": 640, "pf_wall": 80286.7348, "pf_npu": 66045.1569, "de_wall": 188112.436, "de_npu": 177298.4498, "other_npu": 0.0, "pf_busy": 66047.242, "de_busy": 177301.8786}, {"tag": "qwen3:0.6b", "iters": 20, "prompt_tokens": 1180, "gen_tokens": 640, "pf_wall": 7146.2345, "pf_npu": 6613.1496, "de_wall": 13173.732, "de_npu": 11821.1413, "other_npu": 0.0, "pf_busy": 6640.579, "de_busy": 12026.4478}, {"tag": "qwen3:1.7b", "iters": 20, "prompt_tokens": 1180, "gen_tokens": 640, "pf_wall": 9374.0195, "pf_npu": 8667.5255, "de_wall": 13861.479, "de_npu": 12613.1515, "other_npu": 0.0, "pf_busy": 8701.4672, "de_busy": 13086.794}, {"tag": "qwen3:4b", "iters": 20, "prompt_tokens": 1180, "gen_tokens": 640, "pf_wall": 16449.298, "pf_npu": 15298.8555, "de_wall": 30848.657, "de_npu": 29277.3663, "other_npu": 0.0, "pf_busy": 15343.3289, "de_busy": 29786.5116}, {"tag": "qwen3vl-flash:4b", "iters": 20, "prompt_tokens": 1080, "gen_tokens": 640, "pf_wall": 4358.8207, "pf_npu": 3735.0395, "de_wall": 31132.691, "de_npu": 29501.3564, "other_npu": 0.0, "pf_busy": 3839.9629, "de_busy": 29972.6912}, {"tag": "qwen3vl-it:4b", "iters": 20, "prompt_tokens": 1080, "gen_tokens": 640, "pf_wall": 16568.5198, "pf_npu": 15422.1304, "de_wall": 30841.308, "de_npu": 29379.5475, "other_npu": 0.0, "pf_busy": 15536.4579, "de_busy": 29790.092}, {"tag": "qwen4:35b-a3b", "iters": 20, "prompt_tokens": 1360, "gen_tokens": 640, "pf_wall": 12203.5537, "pf_npu": 6141.9609, "de_wall": 43585.41, "de_npu": 39.2435, "other_npu": 0.0, "pf_busy": 9770.7006, "de_busy": 43213.0752}] -->
