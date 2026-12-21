# flint1.1 prefill: async opportunity catalog

Every candidate for cutting `npu_idle` in flint prefill, each priced against measurement,
so we stop re-discovering the same wall. Built 2026-12-21 from `FLINT_TRACE` timelines in
`perf_prof/flint_baseline/trace/`. Model flint1.1:40b-a2.5b, 1938-tok chunk, warm forward,
`FLINT_BATCH_GROUPS=4`.

**Headline: 40% of the idle is the dispatch path, and most of that is cache maintenance,
not device work.** The three attempts before this catalog all chased overlap and all came
back neutral-or-worse. The timeline says the host is not actually short of parallelism; it
is spending 658 ms/forward inside submit-path bookkeeping with the NPU parked.

Companion docs: `FLINT_PREFILL_IDLE_ATTRIBUTION.md` (how we got here, and the three
rejected attempts), `knowledge/docs/08-perf-profiling-workflow.md` (the standing workflow).

## How to reproduce

```bash
cd FastFlowLM/perf_prof
FLINT_TRACE=$PWD/out.json FLINT_TIME_HOST=1 ./run_flint.sh bench_flint_1k_dev.json /tmp/run.log
python3 trace_report.py out.json
```
`run_flint.sh` sets the HRX environment and the hash check. Other probes:
`FLINT_SYNC_STATS=1` (bytes handed to the driver, and the live/allocated ratio of the batch
buffer), `FLINT_SEQ_PROBE=1` (how much of a run's control code is the op-configuration
switch), `FLINT_POOL_STATS=1` (per-stage core occupancy; implied by `FLINT_TRACE`).

The tracer is off unless `FLINT_TRACE` is set, and measurably free when off: TTFT with it
compiled in is 2.634 s / 3.47 s at 970 / 1938 tok against a 2.625 s / 3.506 s baseline, and
both prefill hashes match.

## The measured baseline (G=4, 1938 tok, warm)

- wall 3500 ms, npu_busy 1853 ms, **npu_idle 1647 ms (47.1%)**
- The idle is **528 separate gaps**: median **2.07 ms**, p90 7.3 ms, max 16.4 ms.
  It is not a handful of fillable blocks.
- 527 device segments, median 3.2 ms.

### Where the idle goes

| owner | ms/forward | share of idle |
|---|---|---|
| **dispatch path (host)** | **658** | **40%** |
| ... `h2d flush` (flush dirty bindings) | 346 | 21% |
| ... `hrx_stream_flush` | 292 | 18% |
| ... `hrx_stream_dispatch` + `create run` + `mark dispatched` | 19 | 1% |
| `scatter: sync_from_device` (serial, inside the weighted-sum stage) | 136 | 8% |
| host compute (router, weighted sum, rope, norms, gather, GLU) | ~850 | 52% |

The two sync lines together are **483 ms/forward, 29% of all idle and 14% of wall**, and
they are 100% idle-owned: the NPU is never running during them.

### Why the syncs cost that much

`sync_to_device()`/`sync_from_device()` land on `hrx_buffer_flush_range` /
`hrx_buffer_invalidate_range`, and on this driver (`shim/linux/kmq/bo.cpp`) that is
`clflush_data()`: a **serial `_mm_clflush` loop, one 64-byte line at a time, bracketed by
`mfence`**. Two separate problems, both measured by comparing G=1 against G=4 (same total
bytes, 4x fewer calls):

1. **A fixed per-call cost.** `h2d flush` is 658 us x 527 calls at G=4 but 1219 us x 245 at
   G=1; solving the two gives **~170 us fixed per dispatch** plus ~257 ms of byte-walking.
   `scatter: sync_from_device` is 725 us x 188 vs 2026 us x 47, giving **~291 us fixed per
   call** plus ~82 ms of byte-walking.
2. **The byte-walk covers the whole allocation, not the live rows.** `buffer<T>::sync_to_device(elems)`
   forwards to `sync_to_device_bytes`, which `buffer.hpp` documents as *"HRX has no partial
   flush, so these sync the whole buffer"*. `FLINT_SYNC_STATS` on the expert batch buffer:
   **live 25.17 MB of 58.72 MB allocated (42.9%)**. Over a whole bench run the engine hands
   the driver **189 GB h2d and 157 GB d2h**.

Note the buffer is already dimensioned for an even routing and then grown for skew, and it
never shrinks -- so the 57% waste is permanent once any skewed chunk has gone through.

### THE PRICE OF A DISPATCH (use this to judge every candidate below)

From the `FLINT_BATCH_GROUPS` sweep (G = 1/2/4/8 -> 94/184/373/717 expert dispatches, mean
device time 11085/6178/3484/2033 us) plus the per-call fits above:

| component | cost per added dispatch |
|---|---|
| fixed device cost (inflates `npu_busy`) | ~666 us |
| `hrx_stream_flush` (marginal) | ~376 us |
| `h2d flush` (fixed part) | ~170 us |
| dispatch record / create run / mark | ~30 us |
| **total** | **~1.24 ms** |

Sweep totals: wall 3335 / 3384 / 3500 / 3821 ms for G = 1/2/4/8, with npu_idle roughly flat
(1618-1747 ms) while npu_busy climbs 1606 -> 2074 ms. **Extra dispatches add busy; they do
not convert idle into useful overlap.** Against a median idle gap of 2.07 ms, any scheme
that fills a gap by adding a dispatch recovers almost nothing. That single fact explains
all three earlier rejected attempts.

### Host core occupancy (24 cores available)

Every host-serial stage is `prefill_pool()`-parallel, but none saturate the machine:

| stage | ms | cores of 24 |
|---|---|---|
| `batched experts: weighted sum` | 273 | 7.0 |
| `router` | 215 | 15.2 |
| `batched experts: gather` | 105 | 11.9 |
| `rms norm` | 72 | 11.9 |
| `q/k norm + rope + kv store` | 61 | 13.3 |
| `glu + residual + gather` | 25 | 11.7 |

The weighted-sum figure is now explained: 136 of its 273 ms is the serial
`sync_from_device`, outside the pool entirely. Its actual pool loop runs at about 14 of 24.

## The dependency chain (why free overlap slots are rare)

```
rms_norm(host) -> kvq proj(dev) -> rope+kv store(host) -> attention(dev)
  -> o proj(dev) -> residual(host) -> rms_norm(host) -> router(host)
  -> gather(host) -> expert matmuls(dev) -> weighted sum(host)
```

Every arrow is a true data dependency, and layer N+1's first `rms_norm` needs layer N's
finished output, so there is no cross-layer parallelism either. The only
routing-independent work in a layer is the shared expert.

---

## Catalog

Ordered by expected value. Dispatch-adding schemes are priced at 1.24 ms each.

### A. Sync only the live rows of the batch buffers -- VIABLE, top priority

- **Targets:** the byte-walk half of the sync tax: ~257 ms (`h2d flush`) + ~82 ms
  (`scatter: sync_from_device`) per forward.
- **Blocking dependency:** none. Pure waste.
- **Work:** `_moe_batched` already knows the live extent (`gr.rows * D`) and already passes
  it -- `sync_to_device((size_t)gr.rows * D)` -- but that overload widens to the whole
  buffer. `buffer.hpp` already exposes the exact forms, `sync_range_to_device_exact()` and
  `sync_range_from_device_exact()`, which reach `bo::flush_range` / `bo::invalidate_range`
  with a real offset and length. Switch the batched path to them.
- **Dispatches added:** 0. **Risk:** low, but `invalidate_range` deliberately leaves
  `dev_dirty` set, so a later whole-buffer read still invalidates; verify the hash.
- **Predicted:** 42.9% live means ~57% of the batch-buffer byte-walk disappears.
  **-100 to -190 ms/forward (3-5%).**

### B. Cut the per-call sync overhead -- VIABLE, source HRX

- **Targets:** ~90 ms/forward of `h2d flush` fixed cost and ~55 ms of `scatter` fixed cost
  that do not depend on size at all.
- **Work:** find what `clflush_data()` / `sync_drm_bo()` pay per call rather than per byte
  -- the `mfence` pair, the `sysconf` guard, the ioctl round-trip for `AMDXDNA_BO_DEV`
  buffers owned by a context. Also worth testing `_mm_clflushopt`: it is available on this
  CPU, though a microbenchmark says it is no faster than `_mm_clflush` here, so the win is
  likely in the per-call path, not the instruction.
- **Dispatches added:** 0. **Predicted: -50 to -145 ms/forward.**

### C. Make `hrx_stream_flush` cheaper -- VIABLE, source HRX

- **Targets:** 292 ms/forward, **18% of all npu_idle**, 554 us per call (376 us marginal).
- **Blocking dependency:** none; pure submit-path cost in `libhrx`.
- **Work:** profile command construction, BO sync packets and the submit ioctl in
  `hrx-system`; separate what is per-call from what is per-command.
- **Dispatches added:** 0. **Predicted:** halving it is ~145 ms/forward (4%).

### D. Stop writing the op configuration on every run -- VIABLE

- **Targets:** the 666 us fixed device cost per dispatch (527 dispatches = ~350 ms of
  npu_busy) plus part of the 712 ms/forward of sequence generation and 267 ms of ELF.
- **Evidence:** `FLINT_SEQ_PROBE` says the switch is **38,388 of 94,648 control words
  (40.6%)** of every batched run. `gen_dq_seq` skips it only when `from == OP_DQ`, but on
  HRX `flint_prefill_overlay::after()` returns `OP_NONE` *unconditionally*, so every run
  pays a full switch: reset every channel, rewrite the non-shared BDs of **both** ops.
- **Why it is believed unnecessary:** the defence is "HRX may destroy the overlay's context
  and create a new one between two runs". `runtime/src/iree/hal/drivers/amdxdna/context_cache.h`
  keys hardware contexts on **PDI/xclbin image + CU name and explicitly not on control
  code**, so all overlay runs share one cached hwctx.
- **Dispatches added:** 0. **Risk:** if the assumption is wrong the cores wait forever (a
  wedge). Keep it env-gated (`FLINT_KEEP_OVERLAY_CFG=1`) until a 20-iter run is clean.
- **Predicted:** up to ~270 us/dispatch off the device, **~140 ms/forward (4%)**, plus
  cheaper sequence and ELF work on the writer thread.

### E. Improve the parallel efficiency of the host-serial stages -- VIABLE, zero risk

No dispatches, no dependency changes, and the occupancy table says the headroom is real.

- **E1 router** -- 215 ms at 15.2 cores. `router_logits` parallelises over `steps`, `route`
  over L. **Predicted: -50 to -70 ms.**
- **E2 gather** -- 105 ms at 11.9 cores. **Predicted: -40 ms.**
- **E3 rms norm / rope+kv / glu+residual** -- 158 ms combined at ~12 cores.
  **Predicted: -60 ms.**
- **E4 the weighted-sum pool loop** -- ~137 ms at ~14 cores once A has removed the serial
  sync. Parallelising over output rows / D-blocks rather than the token list would help.
  **Predicted: -30 ms.** Do this after A, not instead of it.

### F. Skip the staging copies on the projection path -- VIABLE, medium

- **Targets:** `copies 165 ms` + `sync mm out 60 ms`/forward; the `dequant_mm k|v|q, o` and
  `attention` stages hold 230 + 226 ms of idle over 147 dispatches.
- **Work:** `dequant_mm` copies the caller's rows into `mm_x` and the result out of `mm_y`
  (`flint_cpu::copy_rows`). Binding the caller's buffer directly, as the batched path
  already does, removes both copies.
- **Dispatches added:** 0. **Predicted: -80 to -120 ms.**

### G. One flush per layer for the expert runs -- VIABLE but small

- **Targets:** the 554 us flush, 8 expert dispatches/layer -> 1.
- **Status:** the mechanism was already built and measured (see
  `FLINT_PREFILL_IDLE_ATTRIBUTION.md`, "#3 runlist batching"): batching `{U(g+1), D(g)}`
  saved 84 flushes = ~48 ms = 1.4%, which is why it read as neutral. Batching **all** of a
  layer's expert dispatches saves 7 x 28 = 196 flushes = **~109 ms (3.1%)**.
- **Dispatches added:** 0 (it only merges flushes). **Verdict:** worth redoing after B and
  C, when the saving is a larger share of a cheaper dispatch.

### H. Shared expert issued before the router -- BLOCKED ON THE GATE

- **Targets:** the 215 ms router window, during which the NPU is fully parked and the
  shared expert (which does not depend on routing) could be running.
- **Cost:** needs its own dispatch pair per layer = 56 dispatches x 1.24 ms = **69 ms**, and
  it un-fuses the shared expert from the batched run, adding gather and scatter work.
- **Status:** implemented and measured once: **+4 to +7% slower** (see the attribution doc,
  "#2 REJECTED"). **Re-price after A-D**: if a dispatch costs ~0.5 ms this flips.

### I. Micro-batch pipelining of a sub-chunk through a layer -- BLOCKED ON THE GATE

- **Targets:** the ~850 ms of host-compute idle -- the only scheme that can attack it
  structurally, by overlapping sub-chunk i+1's host work with sub-chunk i's device work.
- **Cost:** doubles the dispatch count: +527 x 1.24 ms = **+653 ms**, against a best case of
  maybe half the host compute hidden (~-425 ms). **Net negative today.**
- **Needs:** per-dispatch cost below ~0.5 ms. Revisit only after B, C and D.

### J. `FLINT_BATCH_GROUPS` -- SETTLED FOR NOW

G=1 is fastest (wall 3335 ms vs 3500 at G=4 vs 3821 at G=8); idle is flat across G while
busy grows. The default is deliberately left at 4 as the testbed for the dispatch-cost work
(see `flint_prefill.hpp`). Re-sweep after A-D land -- note A makes larger groups cheaper,
since a group's sync cost becomes proportional to its live rows.

### K. kv-cache syncs -- DEAD

`kv cache sync` is 0.2 ms/forward. Nothing to win.

---

## Recommended order

1. **A** (sync only live rows) -- biggest single lever, zero dispatches, the waste is
   measured at 57% and the exact API already exists.
2. **D** (op-configuration write) -- 40.6% of control code, already justified by the HAL
   contract.
3. **B** and **C** (source HRX: per-call sync cost, `hrx_stream_flush`) -- together 40% of
   all idle sits on this path.
4. **E**, then **F**, then **G**.
5. Re-price **H** and **I** once A-D have moved the dispatch price, and re-sweep **J**.

Each follows the standing loop: one change per commit, rebuild the engine, prefill hash
must match `970 -> b67f6026baa21ae2` / `1938 -> ac64eb9c6f672c03`, 20 iters, 0 wedges,
delta recorded here and in `task.md`.

---

## Outcomes, 2026-12-21

Measured on branch `avarma/flint_prefill_perf` against a locally built hrx-system at
`1cd2913922`. Bar: logits hash bit-identical, 0 wedges, 20-iteration TTFT medians.

| candidate | verdict | delta (970 / 1938) |
|---|---|---|
| A — sync only the live rows | **landed**, 4 commits | cumulative −12.80% / −10.21% with the staging-copy removal below |
| staging copies (not in the original list) | **landed** `34c1eb1f4`, `f41607a7a` | host copies 165.9 → 39.4 ms per forward |
| D — stop rewriting the op config | **measured, blocked** `aef73fdc8` | −13.7% / −10.7% but 7 of 40 forwards wedge |
| host-side parallel efficiency | **rejected** `9f0ba0112` | +5% / +3% slower; the cores are taken, not asleep |
| B, C — source-HRX per-call sync and flush cost | open | — |

Three things the implementation round changed about the list itself:

1. **The coherence rule that makes direct binding safe.** A host write to a buffer a later
   dispatch will *write* must be recorded with `sync_range_to_device_exact`, or its dirty cache
   lines are written back over the device's DMA result. Any future candidate that stops staging
   a buffer and starts binding it has to satisfy this; the failure is intermittent.
2. **Host parallel efficiency is not available.** Candidates priced on "this stage only uses
   11 of 24 cores" should be re-read: the batch writer thread alone is ~800 ms of a forward, so
   the machine is full. Only removing host work helps, not scheduling it differently.
3. **D is the single biggest lever and its blocker is not understood yet.** The amdxdna HAL
   context cache has been *ruled out* by instrumentation (0 events across a run with 7 wedges).
   The next measurement is `shim/linux/kmq/hwctx.*` and the native KMQ device, not the cache.


## Correction and close-out, 2026-12-21 (end of round)

The "Outcomes, 2026-12-21" table above was measured across two different HRX installs and is
superseded. Re-run back to back against the shipped
`FastFlow-SDK/build/hrx-install`, 20 iterations, both hashes exact in all 40 forwards, 0
retried dispatches:

| | 970 tok | 1938 tok |
|---|---|---|
| baseline `5f05da0ab` | 2.6194 | 3.5036 |
| head `c824ed304` | 2.2426 | 3.0372 |
| delta | **−14.39%** | **−13.31%** |

Added since: **`FLINT_SUBMIT_AHEAD`** (`c824ed304`, `d25bb1495`), default 1. The batched
expert dispatch now runs on one dispatch thread, with a per-run host wait
(`hrx_semaphore_wait` on the point `hrx_stream_get_timeline_position` reports straight after
the flush) so draining the older run does not drain the newer one. Depth 2 is bit-identical
with 0 retries over 20 iterations and worth −1.38% at 970 tok / −0.33% at 1938 — real but
too small to default on, for the same reason `FLINT_BATCH_GROUPS` stays at 4: what is left
to hide is small because this round already took the host work off the critical path.

Note for anyone reaching for it: `hrx_stream_wait_on()` is **not** a host wait. It enqueues a
device-side barrier and returns immediately, so used as one it reads output before the device
writes it and breaks the next `hrx_stream_wait()`. See `knowledge/docs/08`.

Also corrected: the amdxdna HAL context cache was **not** validly ruled out earlier — the
instrumented runtime could not initialise, so its 0 trace events meant nothing. Measured
properly it is quiet (4 creates at startup, 4 destroys at teardown, nothing in between), and
the `FLINT_KEEP_OVERLAY_CFG` blocker is a KMQ dispatch timeout
(`native_linux_kmq.cc:1509 DEADLINE_EXCEEDED, ert state 8`), 3–6 per 20 iterations against 0
with the gate off. With that gate on the prize is **−26.4% / −22.3%** against baseline, so it
remains the largest single lever in the list.
