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

### Candidate queue (next commits)

- **#2 router / shared-expert overlap** — issue the device-side work that does not
  depend on the router result before the 100%-idle host router+gather runs.
- **#3 cross-layer projection ping-pong** — double-buffer k/v/q/o scratch so layer
  N+1's copy/prep overlaps layer N's attention drain (attacks the ~59% projection idle).
- **#4 redundant / ranged `sync_from_device`** — only sync the rows actually consumed
  by the next host stage (gather/weighted-sum), not the full tensor.

Each candidate: implement → rebuild engine → `FLINT_DUMP_LOGITS_HASH` must match
baseline → 20-iter `[hrxphase]` + wedge scan → record delta here and in `task.md`.
