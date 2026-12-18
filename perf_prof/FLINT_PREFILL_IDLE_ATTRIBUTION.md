# flint1.1:40b-a2.5b — prefill `npu_idle` attribution & optimization roadmap

Task: drive down `%npu_idle` in flint1.1 **prefill** (decode out of scope), keeping
every change **bit-identical** (prefill hidden-state hash unchanged), **0 wedges**,
measured over **≥20 iters**. Engine/xclbin/kernel are frozen — only host-side
scheduling (async / overlap / redundant-sync removal) is in play.

## How this is measured

- **`npu_busy`** = true device-busy wall, the union of every
  `[flush→submit, drain→wait-return]` interval, accumulated process-wide in the
  `PhaseAccum` shim (`src/include/hrx_cpp/hrx_cpp.hpp`). `npu_idle = wall − npu_busy`
  is the reclaimable lever.
- **Per-stage attribution** (`FLINT_TIME_HOST=1`): each prefill stage brackets its
  wall and samples `hrx::ph_accum().busy_now()` at entry/exit, so every stage reports
  `wall / npu_busy / npu_idle (% idle)` and a `[flint idle]` per-forward summary.
  `busy_now()` was added to the shim for exactly this per-region attribution.
- **Bit-identical verifier** (`FLINT_DUMP_LOGITS_HASH=1`): FNV-1a over each chunk's
  prefill hidden state. Prefill compute is deterministic (decode samples, so tokens
  can't prove equivalence); this hash is the exact signature compared before/after a
  change. Baseline: `970→b67f6026baa21ae2`, `1938→ac64eb9c6f672c03`.

Harness: `perf_prof/bench_flint_1k.json` (20 iters, max_length 2048 → two prefill
stages: 970 and 1938 tok). Run env in `task.md`.

## Baseline (shim-instrumented, `FLINT_BATCH_GROUPS=4` as originally shipped)

20 iters × 2 stages, `[hrxphase]`:

- prefill wall 122493.7 ms, npu_busy 65461.1 ms → **npu_idle 57032.6 ms (46.6%)**
- TTFT 1k 2.625 s, 2k 3.506 s; 0 wedges

## Per-stage attribution (warm 1938-tok stage, current `G=1` default)

Stable per-forward breakdown (one of 28 layers' worth summed per stage):

- `dequant_mm experts` — wall ~1380 ms, busy ~910 ms, **idle ~470 ms (34%)**
- `dequant_mm k|v|q, o` — wall ~405 ms, busy ~166 ms, **idle ~240 ms (59%)**
- `attention` — wall ~285 ms, busy ~117 ms, **idle ~165 ms (59%)**
- `router` — wall ~205 ms, busy 0, **idle 205 ms (100% host-serial)**
- `batched experts: weighted sum` — ~160 ms, **100% host-serial**
- `batched experts: gather` — ~85 ms, **100% host-serial**
- `q/k norm + rope + kv store` — ~62 ms, **100% host-serial**
- `rms norm` — ~56 ms, **100% host-serial**
- `dequant_mm dense mlp` — ~22 ms, busy ~12 ms, idle ~10 ms (47%)
- `glu + residual + gather` — ~23 ms, **100% host-serial**
- `kv cache sync` — ~0.1 ms
- **summary: wall ~3251 ms, npu_busy ~1601 ms, npu_idle ~1650 ms (~50.7%)**

### Two structural buckets of idle

1. **100%-idle host-serial stages** (~400–650 ms/stage, NPU fully idle): router,
   expert gather, weighted sum, rms norm, q/k-norm+rope+kv store, glu+residual+gather.
   The NPU is parked while the host runs these serially. **Prime async target** —
   issue the next device op (or the shared-expert / router-independent matmul) before
   running this host work, the way `qwen4_moe_npu` issues its NPU shared-expert ahead
   of the CPU router.
2. **~33–60%-idle device stages**: expert matmul, k/v/q/o + attention + dense-mlp
   projections. Each does synchronous copy→sync→run→sync per layer; the idle is
   per-dispatch host overhead + sync waits. **Target** — flush-stride pipelining,
   cross-layer ping-pong scratch, split-phase prep, ranged/removed `sync_from_device`
   (catalog: `archive/docs_and_scripts/PUREHRX_PERF_OPT_HANDOFF.md`).

## Optimizations (one per commit, bit-identical + 0 wedges, ≥20 iters)

### #1 — `FLINT_BATCH_GROUPS` default 4 → 1  ✅ landed (`a58e3e732`)

Fewer expert groups = fewer dispatches. The extra groups added device padding + host
sequence/ELF build that outweighed the gather/scatter overlap.

- TTFT 1k 2.625→2.531 s (−3.6%), 2k 3.506→3.340 s (−4.7%)
- prefill npu_busy 65461→56698 ms (−13.4%), prefill waits 21120→9840 (−53%)
- prefill hash identical (G=1/4/8 and shipped default); 0 wedges

Note: this *raises* the idle **percentage** (46.6→51.7%) because busy fell faster than
wall — expected and fine; the absolute wall/TTFT and device work both dropped. The
remaining idle is now almost entirely bucket-1 host-serial + bucket-2 per-dispatch.

#### Why fewer groups win — full `FLINT_BATCH_GROUPS` sweep (incl. long context)

Challenge raised: if 4 groups *should* give more host/device overlap, prove it fails before
dropping it, and check long context where there is more to hide. Swept G∈{1,2,4,8} ×
{1k,2k,4k,8k} (6 iters) + a 16k (4-chunk) confirm; TTFT (s), 0 wedges throughout:

| ctx (tok)              | G=1    | G=2    | G=4    | G=8    |
|------------------------|--------|--------|--------|--------|
| 1k (~970)              | 2.576  | 2.558  | 2.648  | 3.010  |
| 2k (~1938)             | 3.391  | 3.398  | 3.521  | 3.947  |
| 4k (~3900, ≈full chunk)| 5.036  | 5.033  | 5.298  | 5.828  |
| 8k (~7800, 2 chunks)   | 10.565 | 10.568 | 11.044 | 12.131 |
| 16k (4 chunks)         | 23.037 | —      | 24.143 | —      |

G=1 ≈ G=2 (tie); G≥4 is strictly worse at **every** length. Per-stage attribution on a full
4096-tok chunk shows **why the overlap does not materialize**:

| stage         | G=1                   | G=4                              |
|---------------|-----------------------|----------------------------------|
| gather        | 178 ms (100% idle)    | 230 ms (**96% idle**, ~9 ms hid) |
| weighted sum  | 242 ms (100% idle)    | 433 ms (**99.8% idle**, ~0 hid)  |
| npu_busy/chunk| ~2475 ms              | ~2735 ms (**+260 ms**)           |

More groups hide <5% of gather and ~0% of weighted-sum, yet *inflate* host work (smaller
row-ranges hurt the AVX-512 streaming stores + multiply `sync_from_device` invalidate calls)
**and** device work (+260 ms of dispatch sequence/ELF/sync overhead, 2·G runs/layer vs 2). The
host gather/scatter is dominated by `sync_to_device`/`sync_from_device` cache flush/invalidate
on the shared `x` buffer, which serializes against the single in-order HRX stream instead of
running concurrently with a live dispatch — so the pipeline's design-intent overlap is
effectively broken on this runtime.

**Chunking bounds it:** prefill runs in `PREFILL_CHUNK=4096` chunks, so any context >4096 is
just more identical chunks (plus KV-cache growth in attention, a device stage). The 4k stage
already exercises a near-full chunk; 8k/16k confirm. So G=1 generalizes to 32k.

**Consequence for the roadmap:** the real lever is not the group count but making
gather/scatter genuinely overlap — **ranged `sync_from_device`** (only the rows the next host
stage reads) + keeping the stream fed across the sync (candidates #3/#4). If that lands, re-sweep
G, because grouping may finally pay off once the sync stops serializing. Sweep logs:
`perf_prof/flint_baseline/ctx_sweep/`.

### #2 — router / shared-expert overlap  ❌ REJECTED (regression, discarded)

Hypothesis: the shared expert (every token, weight 1, routing-independent) can run on the
device while the 100%-idle host router runs, hiding the ~205 ms/forward router. Implemented
as a `_moe_shared` pass (both halves as one overlay group, `route()` injected between the
up_gate launch and its wait) + `_moe_batched` routed-only; the shared sequence/ELF build was
put on a writer thread so it overlaps (not on the critical path). Bit-identical
(`FLINT_DUMP_LOGITS_HASH` matched), 0 wedges. **But it regressed:**

| metric (20 iters)   | OFF (shipped G=1) | ON (overlap) |
|---------------------|-------------------|--------------|
| TTFT 1k             | 2.539 s           | 2.730 s (**+7.5%**) |
| TTFT 2k             | 3.349 s           | 3.499 s (**+4.5%**) |
| prefill npu_busy    | 56619 ms          | 58312 ms (+3.0%)    |

Why: hiding the router requires giving the shared expert its **own dispatch pair**, and its
now-unfused down-run / gather / scatter cost more than the ~205 ms router it hides. This is the
**same lesson as #1**: on a single in-order stream, *adding a dispatch to create overlap loses*,
because per-dispatch cost (device padding + sequence/ELF build + sync serialization) dominates
any host work the overlap reclaims. Discarded (not shipped, not kept as dead code). Logs:
`perf_prof/flint_baseline/shared_overlap/`.

### Generalized lesson (from #1 reject-more + #2)

Both negative results converge: **you cannot win by adding overlap that needs an extra
dispatch.** The productive levers are the opposite — reduce dispatch count / per-dispatch cost,
or remove the thing that *prevents* the existing overlap from working:

- **#3 (next) — attack the per-dispatch tax directly.** Characterize the sequence+ELF rebuild
  per expert run (is it rebuilt when expert shapes repeat across the 28 MoE layers? the
  `dq_runs` cache keys on `{L_pad,Din,Dout,op,glu,w}`), and the `sync_to/from_device` cost.
  Then: (a) cache/reuse sequences across layers to cut ELF build, and/or (b) **ranged / async
  `sync_from_device`** so the gather/scatter the grouping already issues actually overlaps the
  device — likely **source-HRX** work. If the sync stops serializing, re-sweep `FLINT_BATCH_GROUPS`
  and re-test the #2 shared/router overlap: both may then pay.
- **#4 — the ~34%-idle expert matmul** (biggest absolute idle, ~470 ms/forward) without adding
  dispatches.

Each candidate: implement → rebuild engine → `FLINT_DUMP_LOGITS_HASH` must match baseline →
20-iter `[hrxphase]` + wedge scan → record delta here and in `task.md`.

---

## ROOT CAUSE of the per-dispatch tax: flint prefill never batches stream submissions

Found while scoping #3, by reading the submit path end to end instead of only the engine.
This supersedes the "characterize the ELF rebuild" framing above: the sequence+ELF build is
**already hidden** (677 ms of build behind 1321 ms of device runs at G=1), so it is not the
lever. The lever is that **every single matmul is its own submit-and-drain round-trip.**

### The path, per dispatch

`overlay::run_batch` -> `npu_app::run_for_state` (`npu_utils.hpp:331`) ->

```
hrx::run run = _create_hrx_run();   // acquire executable
run.add_binding(...) x3;
run.start();                        // hrx_stream_dispatch + hrx_stream_flush
return run.wait();                  // hrx_stream_wait  <-- drains the WHOLE stream
```

`hrx::run::start()` flushes the stream and `hrx::run::wait()` waits for it to go idle
(`src/include/hrx_cpp/hrx_cpp.hpp:970-989`). So the stream is submitted and fully drained
once **per matmul**. There is no stream-level pipelining anywhere in flint prefill.

### HRX already supports batching this -- flint just doesn't use it

`hrx::runlist` (`hrx_cpp.hpp:993`) records N dispatches (`record()` = `hrx_stream_dispatch`)
and then does **one** `hrx_stream_flush` and **one** `hrx_stream_wait` for all of them.

`llama_npu`, `hunyuan_npu` and `qwen3_5_omni` all use it. `llama_prefill.hpp:124-143` is
explicit that the per-run path is the degraded fallback:

> `// preemption is enabled: the runlist is unavailable, so the first three are serialized`
> `// and only the last one overlaps the caller.`

**flint prefill is permanently in that serialized fallback.** That is where the measured
~2.8 ms/dispatch comes from, and it explains every negative result so far: #1 (G=4 loses to
G=1) and #2 (shared/router overlap loses) are both just "an extra dispatch costs a full
host<->device round-trip". It is not a kernel or a padding problem.

### The concrete fix (#3, next): one runlist for up+down

In `_moe_batched` with the fused GLU, `up_sync == down_sync == SYNC_NONE`
(`flint_prefill.cpp:586-587`): the hidden rows are the NPU's alone, so **there is no host
dependency between a group's up and its down**. They are two dispatches separated by a
flush+wait for no reason. Putting them in one `runlist` halves the round-trips in the expert
path, and more groups can likely be chained after that (group g's buffers are disjoint from
g+1's).

Work needed in `flint_prefill_overlay`:
1. split `run_batch` into enqueue (`create_run` + `runlist::add`) and `wait`;
2. advance the op-chain state (`configured = after(OP_DQ)`) at **enqueue** time, not run time
   -- the stream is in-order so the op sequencing stays valid;
3. rework `run_again_on_failure`, which today assumes failure is known synchronously; with a
   runlist it is only known at `wait()`.

Keep `FLINT_BATCH_GROUPS=4` while doing this: the whole point is that grouping should pay
once a dispatch stops costing a round-trip.

### #3 runlist batching of the expert runs — ❌ NEUTRAL, discarded (but it settles the question)

Implemented exactly as planned above: `enqueue_batch()` / `wait_batches()` on the overlay
(record into a `flm_rt::runlist`, one `hrx_stream_flush` + one `hrx_stream_wait` for the whole
submission, SYNC_X at enqueue, SYNC_Y after the wait, whole-submission re-run on failure), and
`_moe_batched` submitting `{U(g+1), D(g)}` together — they are adjacent in NPU order, touch
different buffer sets, and with the fused GLU the host has nothing to do between them. At G=4
that is 5 submissions per layer instead of 8 dispatches.

Bit-identical (`970 → b67f6026baa21ae2`, `1938 → ac64eb9c6f672c03`), 0 wedges, and **no change
at all**: 970 tok 2.538 s vs 2.534 s baseline, 1938 tok 3.448 s vs 3.431 s, npu_busy 1405 vs
1399 ms. Discarded.

**This is a useful negative.** It disproves the submit-round-trip theory: if a
`flush`+`wait` pair cost anything meaningful, removing 3 of 8 per layer would have shown.

### Two hypotheses for the per-dispatch cost, both now dead

1. ~~Submit-and-drain round-trip per matmul~~ — disproved by #3 above.
2. ~~A hardware-context switch per run~~ (each slot has its own executable, and
   `hrx_cpp.hpp` warns an executable is "backed by its own NPU hardware context") — disproved by
   reading the HAL. `runtime/src/iree/hal/drivers/amdxdna/context_cache.h:62-68`:

   > Two contexts are interchangeable only when they use the same native context image inputs.
   > For Linux KMQ PDI contexts this is PDI + CU name; for native-xclbin backends this is the
   > xclbin image. **Dispatch control code is command identity, not context identity**: the
   > native context constructor does not consume it, and splitting one logical PDI context by
   > control-code content creates redundant hwctx objects.

   Every overlay slot uses the same xclbin and kernel name, so they all share **one** cached
   hardware context. HRX is already doing the right thing; there is no per-run context switch
   to remove.

### Where the ~2.1–2.8 ms/run actually is: inside the device run

From the 4096-tok attribution: G=1 is 1321 ms over 56 runs (23.6 ms/run), G=4 is 1799 ms over
224 runs (8.0 ms/run). A quarter of the rows should cost 5.9 ms, so each run carries
**~2.1 ms that does not scale with rows**. Two candidates, both device-side:

- **The full op-configuration write every run does.** `gen_dq_seq` emits
  `if (switched) gen_switch(seq, OP_DQ, from)` with `switched = from != OP_DQ`, and on HRX
  `after()` returns `OP_NONE` *unconditionally* (`flint_prefill_overlay.hpp`), so **every**
  overlay run writes the whole configuration into the array. The header justifies this with
  "HRX ... may destroy the overlay's context and create a new one between two overlay runs".
  **The context-cache contract above says that fear is unfounded for same-xclbin runs.**
- The kernel's round pipeline fill/drain (`in_flight = 3`), paid once per run. Kernel territory,
  out of scope.

### #4 (next): stop writing the configuration on every run

Make `after(OP_DQ)` return `OP_DQ` on HRX (env-gated, e.g. `FLINT_KEEP_OVERLAY_CFG=1`) so a DQ
run that follows a DQ run skips `gen_switch`, and measure. This is the first candidate that
*removes* per-run device work instead of rearranging host work, it is justified by the HAL
contract rather than by hope, and it should pay at every G — most at G=4, where there are 4x as
many runs each paying the switch. Risk if the assumption is wrong is a hang on the cores, so it
stays env-gated until a 20-iter run is clean.
