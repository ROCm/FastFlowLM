# Reproduce a Qwen4 DFlash2 context baseline

This opt-in Linux tool compares plain and DFlash2 decoding of the **same shipped
35B-A3B target and draft**, using an unchanged FastFlowLM bundle. It measures
existing context sizes only (1,024–131,072 total model tokens). Normal CI runs
only CPU fixtures; it does not fetch models, start FastFlowLM or need a device.

## Plan without starting FastFlowLM

From the repository root, with the exact executable you intend to use:

```sh
python3 src/test/qwen4_context/qwen4_context.py \
  --flm-bin "$FLM_BIN" --out "$EMPTY_RESULTS" --contexts 1024 --repetitions 3
```

Use the absolute path to the ELF, not a package wrapper or another executable
on `PATH`. Output must be a new or empty directory **outside** the checkout.
Planning reads the binary and Linux metadata but never launches the binary or
opens the NPU. An execution request that cannot pass admission emits blocked
rows instead of attempting a load.

## Prepare an authorized hardware run

1. Follow the [build instructions](../../../CONTRIBUTING.md#build) in the
   repository's [Docker build environment](../../../Dockerfile): initialize
   recursive submodules; from the source directory configure with the
   `linux-default` preset and build. Use a single unmodified distribution for
   both arms. With installed bundles, point the harness at the actual ELF and
   set the library search path as needed for that bundle. The harness will
   check the executable and mapped runtime/engine; it never substitutes one.
2. Separately provision the official target and draft into **read-only** local
   directories, and keep the bundle read-only for the run. The required files
   are the catalog entries `qwen4:35b-a3b` and `qwen4-dflash2:35b-a3b`; file sizes
   and OIDs come from the pinned [package manifest](../../model_info.json).
   Point `--assets` at the directory containing the matching model catalog,
   package manifest and overlay directory. The tool byte-checks the shipped
   Qwen4 engine/overlays and hashes the package files before launch. The runner
   uses `serve --model-dir` with the DFlash2 family and the official draft path
   to prevent implicit model pulls, so the server API uses a local alias rather
   than the catalog tag. An ordinary local model package is never downloaded.
3. Keep an artifact lock **outside the checkout**, from trusted build or
   package outputs. The lock's structure is:

   ```json
   {
     "source_sha": "checked-out Git commit used to build the bundle",
     "binary_sha256": "sha256 of the exact ELF",
     "runtime": "xrt",
     "libraries": {
       "/absolute/path/to/libqwen4_moe_npu.so": "sha256",
       "/absolute/path/to/libxrt_coreutil.so": "sha256"
     },
     "build": {
       "compiler": "version",
       "cmake": "version",
       "container_digest": "sha256:...",
       "mlir_aie": "unknown",
       "peano": "unknown"
     },
     "runtime_versions": {"xrt": "version", "amdxdna": "version", "firmware": "version"}
   }
   ```

   Include **all** the mapped XRT or HRX libraries in the lock, not just those
   in the example. For HRX, use `hrx` with the HRX engine and runtime libraries.
   Record unknown build metadata as `unknown`; don't infer a version from a
   marketing name. The runner captures exit status and digests for the exact
   binary's help/version/validate output and the parsed product version. It
   does not publish absolute paths, raw terminal logs or raw prompt text by default.
4. Arrange exclusive, authorized access to a single idle amdxdna accelerator.
   Run from a Docker container with `--network none`, explicit authorized
   device access, read-only input mounts and a separate writable output mount.
   The runner refuses execution if the namespace has any non-loopback
   interface; even an unexpected downloader code path cannot reach a registry.
   The runner checks device permissions and scans visible process descriptors;
   that scan cannot establish idleness for processes outside your visibility.
   Do not sign the authorization flag unless you can independently confirm
   idleness and the artifacts will stay immutable. Budget host/cgroup memory
   for weights, packed NPU buffers, context state, scratch, working pages and
   (if used) warm prefix snapshots, **plus** an explicit OS reserve. Package
   size plus the context allowance is only a floor, not a peak estimate.

Start with 1K and expand only after reviewing a valid pair, memory pressure and
device behavior. The following variables must be set by the operator based on
the actual bundle and host; there are no default execution budgets:

```sh
python3 src/test/qwen4_context/qwen4_context.py \
  --flm-bin "$FLM_BIN" --assets "$ASSETS" --target-dir "$TARGET" --draft-dir "$DRAFT" \
  --artifact-lock "$LOCK" --out "$EMPTY_RESULTS" --contexts 1024 --repetitions 3 --seed 41 \
  --working-set-gib "$WORKING_SET_GIB" --reserve-gib "$RESERVE_GIB" \
  --timeout-s "$STAGE_SECONDS" --run-timeout-s "$RUN_SECONDS" \
  --execute --authorize-idle-npu
```

For exactly one cold code pair, use `--repetitions 1 --workload code
--no-boundaries` and omit `--warm`. Opt in to `--capture-server-logs` to retain
the owned server's raw stdout/stderr per executed case in the output directory;
keep those logs private because they can contain local paths and prompt data.

### HTTP evidence

Template previews, tokenizer probes, errors and completions use the same local
HTTP reader. It requires one exact `Content-Length` or HTTP/1.1 `chunked` framing
with plain hexadecimal sizes, CRLF delimiters, a zero chunk and a complete
trailer section (including its final blank line). Ordinary trailers are ignored;
they cannot redefine framing or content metadata. The runner does not accept
close-delimited bodies, chunk extensions, compressed content or ambiguous framing.
It checks the wire boundaries directly because the standard HTTP decoder can
accept EOF inside the last chunk-size line or trailers.

JSON replies and SSE event objects must be UTF-8 with unique property names at
every level. A failed prompt probe stops the run before completion. Its sample
identifies the endpoint (`failed_probe`) and retains the body bytes read so far
in `raw_response`, not a successful prompt-verification result. Keep these files
private: they can include rendered prompts. Successful previews are not saved.

### Private synthetic retrieval diagnostics

Synthetic retrieval drivers can opt in through
[`run_synthetic()`](retrieval_diagnostics.py), passing their pinned prompt
builder and tokenizer loader. It runs only one cold workload at a time (omit
`--warm`, set `--no-boundaries` and one `--workload`). Keep the normal artifact,
reservation, and telemetry checks. The default CLI never enables this capture.

Each submitted retrieval completion writes a private case directory under the
requested output directory. It contains the exact API request bytes, case and
expected-answer metadata, response body bytes read from HTTP, decoded visible
text, and strict evaluation and qualification records. Body bytes received
before a stream or transport error are retained. The parsed answer is not
repaired: only a JSON array with the expected number of elements is scored and
each value is compared exactly. Content, finish and usage must share one completion
ID, with only choice zero and no duplicate JSON properties. The stream terminator
does not override an incomplete HTTP body. Received bytes remain evidence even
when transport or stream validation prevents qualification. Host
contamination is recorded separately from collection and scoring. Any token
probabilities exposed by the response are retained; the capture does not
request them or change generation settings. Keep diagnostic outputs for
synthetic cases only and outside commits, along with raw logs and telemetry.

The legacy answer score remains unchanged. The separate
[`synthetic-associations-v1`](retrieval_semantics.py) research metrics require
ordered fixture keys and values. The canonical schema is an exact-length
array of strings; value correctness is independent of syntax and schema.
Semantic scoring also accepts a flat string map, an array of singleton
string maps, or either of those inside one neutral field (optionally in a
singleton outer array). A neutral field must not be a fixture key or value.
Mappings must use one orientation throughout: exactly one side of each
pair identifies an expected key. Extra, ambiguous, duplicate or conflicting
associations cannot pass; values are never searched for in unrelated text.
Wrong-length positional arrays are not aligned by guessing which item is missing.

A schema failure remains a strict failure even if all associations are
correct. The historical v1/v2 gate also required complete collection,
matching rendered/observed prompt counts and capacity, a clean environment,
and the requested mode with positive verification for speculation. It does
not replace separate reservation, device, memory, or numerical checks.

[`synthetic-associations-v2`](retrieval_semantics_v2.py) is an additional
metric, not a replacement for strict or v1. For each of at most two JSON
documents it checks a limit of 65,536 UTF-8 bytes and 16 levels of array/object
nesting before parsing. It parses the complete outer document and decodes once
more **only** if the outer root is a string. That inner document must be a
complete supported v1 representation, not another string. It never decodes
string members of arrays or objects. Duplicate keys at either level, extra
content and repeated encodings cannot pass. Normalization uses only the outer
root type, never the expected values or a candidate score. Ordered values use
the original declared order. Syntax and schema metrics still describe the
outer response, not the normalized document. An unsupported representation
stays unresolved, distinct from an understood response with incorrect or
missing facts. Do not extend these frozen rules in response to individual
validation outputs.

### Pinned prompt rendering

Some shipped frontends do not implement prompt diagnostics. For the fixed
text-only workload, `--allow-pinned-template` permits offline rendering with
Jinja2 only when the server explicitly returns HTTP 501 for missing frontend
prompt diagnostics. Bind the verified model template and an installed Jinja2
runtime read-only in the execution environment. Both arms still receive the
same JSON messages; the harness still requires the exact input count and
context capacity from measured server usage. It records the template digest,
Jinja2 version and evidence method; direct server tokenizer-ID parity is
unavailable on this path. Before using it with an unfamiliar bundle, compare
the pinned template's rendered bytes for these messages against the native
renderer. Other HTTP failures and count mismatches still fail the run.

The run budget includes binary diagnostics and the sweep, after artifact
hashing. The stage budget bounds load, counting, prefill and decode. The harness
binds its own server to loopback with an OS-assigned port, does not attach to
stock services, and stops only its child. It stops the sweep on unsafe memory
pressure, timeouts, device errors, fallback or inconsistent token counts. A missing
warm cache hit or cycle proof marks that cell incomplete. No global cache
drop, swap, driver or power-mode changes are performed by the harness. Run on a
trusted host; loopback is not a security boundary against other local users.

### Memory admission and supervision

Effective headroom is the lower of host `MemAvailable` and remaining memory up
to any finite cgroup `memory.max` or `memory.high` in the visible ancestry.
Admission requires the full working-set budget plus reserve, including after
artifact verification and before each cold launch. During a run the reserve is
a hard minimum; a drop from the launch baseline exceeding the working set, or
PSS above that budget, stops the child. New system OOM kills and cgroup
`high`, `max`, `oom`, `oom_kill` or `oom_group_kill` events stop it immediately.
Allocation and device errors are separate hard failures. PSS does not bound
pinned device buffer bytes, and available memory is not a device allocation
guarantee.

In a memory-capped container, buffered verification of a large model can
itself charge file cache to the benchmark cgroup. On filesystems that support
Linux direct I/O, `--direct-model-hash` reads and hashes every LFS model byte
without populating that cache. Failure to read or a digest mismatch still
blocks execution. This does not evict already resident pages or change the
admission limits; process-cold does not imply a cold filesystem cache.

Samples are taken every 0.5 s, with rates computed from monotonic elapsed
time and Linux's actual base page size. Evaluate non-overlapping windows of
at least 3 s, and stop on **two consecutive windows** over any limits below.
Admission needs at least two completed windows and a final non-elevated
window. These durations reject sustained activity rather than reacting to one
short burst, while leaving headroom, OOM, allocation and device guards immediate.

| Window signal | Pre-launch limit | Runtime limit | Rationale |
|---|---:|---:|---|
| Host swap-in | 1 MiB/s | 4 MiB/s | Reading old swapped pages is not evidence of fresh reclamation. These limits tolerate isolated faults without treating sustained paging as a clean benchmark. |
| Host swap-out | 64 KiB/s | 256 KiB/s | New paging out is a stronger signal of reclamation, so its allowed rate is lower. |
| Memory PSI `some` | 5% | 10% | Significant time with one or more tasks stalled says more about contention than swap occupancy. |
| Memory PSI `full` | 1% | 2% | All non-idle tasks stalling is more disruptive. Use the higher observed host or benchmark-cgroup stall fraction for each PSI signal. |
| Effective headroom decline | 256 MiB/s | 1 GiB/s | Sustained loss before launch threatens the budget. During load, growth is expected; act on trend only when it projects crossing the reserve within another window. |

Thresholds are conservative benchmark operating defaults, not universal OOM
predictors. For example, 22 swap-in pages in 14 s with 4 KiB pages is only
6.29 KiB/s; without other pressure it is diagnostic. Swap occupancy is not
swap traffic, and a major fault may be a file-backed weight read. The harness
requires observable available memory, swap counters, page size and scoped
cgroup memory limits/events. Unsupported PSI, system OOM counter and process
statistics are recorded as unavailable, not zero.

Use `--memory-policy` with a JSON object to override defaults. Fields are
`window_s` (1–30 s), `sustained_windows` (2–5), `strict_swap`, and nested
`admission` or `runtime` objects with `swap_in_bytes_per_s`,
`swap_out_bytes_per_s`, `some_psi_percent`, `full_psi_percent`, and
`headroom_drop_bytes_per_s`. Omitted fields retain defaults. For example:

```json
{"admission":{"swap_in_bytes_per_s":524288},"window_s":4}
```

Use `--strict-swap` to retain the old zero-I/O rule. The manifest records the
effective policy. Samples retain raw page counters, interval bytes and rates,
PSI totals and interval stall fractions, faults, cgroup events, and RSS/PSS
where observable. A successful arm with swap-out or a window crossing the
stricter admission limits is marked potentially contaminated: the raw result
is retained, the pair is excluded from summary timings, and the runner
returns incomplete for performance purposes.

## Interpret results

- Cold cells use a fresh process and zero prefix slots. The reported load
  number is process start to ready; OS page-cache residency is unknown. An
  opt-in `--warm` cell is an identical repeat in the same live server after an
  unmeasured one-token primer, using one prefix slot capped at 4 GiB. Missing
  cache reuse is recorded separately, never pooled with cold. Compare like
  process/cache states only.
- The main sweep uses synthetic code and prose, deterministically seeded, and
  requests `C − B` rendered prompt tokens and at most `B` generated tokens.
  `B` defaults to 32; a separate run can request 256. The whole rendered prompt
  is counted offline; when live diagnostics are supported, a short rendered
  probe must agree with the server tokenizer. Completion usage must always
  match the exact prompt count. Dedicated
  full and one-token-over input probes use the smallest selected context and
  are not throughput samples. An early EOS records the actual completion count.
- Plain leaves the drafter resident but disables speculation. Spec keeps the
  normal adaptive guard and is only confirmed by an acceptance log from the
  measured request. Rounded acceptance length/hit rate are not token counters.
  Guarded and tail steps can still run plainly. The measured log is checked again
  through shutdown. Late warnings or evidence contradicting plain execution invalidate
  the arm; shutdown-only statistics cannot qualify a speculative arm. Missing proof is
  `spec_unconfirmed`, not speculative throughput. Visible output hashes are
  available for comparison without retaining generated text.
- The manifest records configuration and preflight; sample rows record actual
  status, counts, timing, bounded-mode evidence and sampled memory. Timing is
  in seconds, memory in bytes and swap I/O in pages, bytes and bytes/s. Client first visible token
  and completion are wall times; the stock server's engine phase metrics are
  separate. Null or absent measurements are unavailable. In particular, RSS
  and PSS are not device BO usage. The summary only aggregates valid matched
  plain/spec cells, reports the median and range, and does not report p95.
- Exit status 2 means blocked or incomplete; read the row reasons. A CPU
  fixture, boundary refusal, plan or failed run does not validate any hardware
  context length. The highest completed length needs an actual matched pair.
  For nominal stock throughput stages, see the existing
  [dev-kit benchmark runner](../../../.github/script/devkit-bench/perf.py); those stage labels and CSVs are not exact
  rendered Chat Completions counts and must not be pooled into these summaries.

## CPU fixture reproduction

Use an existing Python Docker image (no device access or network needed):

```sh
docker run --rm --pull=never --network none \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=ci \
  -v "$(pwd):/work:ro" -w /work/.github/script python:3.12-slim \
  python3 -m unittest discover -s ci -p 'test_qwen4*.py' -t ci
```

Python's standard library suffices for planning and fixtures. Install the
Hugging Face `tokenizers` Python package separately in the execution
environment for offline counting; the runner records its version and never
installs dependencies itself.

Execution requires live Linux cgroup v2 evidence. Use the host cgroup namespace and
an unobscured, read-only view of the full hierarchy. The runner verifies the cgroup2
filesystem root, memory controller, and its own PID in the selected leaf. If automatic
path resolution cannot establish that view, `--enclosing-cgroup PATH` may identify the
job leaf on a separately mounted full host hierarchy. The same live checks apply; a
number from a scheduler, a private mount root, or host MemAvailable alone cannot admit
a run. Each non-root ancestor must expose current usage, max, high, and memory events.
Effective headroom is the minimum of host availability and remaining finite max/high
at each ancestor. A verified global root is not subject to those child controls.

**Frozen semantic progression contract (v3).** Strict, v1 and v2 are historical
scores, not alternative progression gates. V3 reads one complete JSON document
(maximum 65,536 UTF-8 bytes and 16 nesting levels). It accepts only a root array
of strings in fixture order or a root object of direct key-to-string assertions.
No wrapper, reverse orientation, encoded root/member, or trailing content is
interpreted. Duplicate keys are ambiguous. Missing, incorrect or extra facts never
pass. An unsupported representation is unresolved, not demonstrated information
loss. Schema compliance still requires the canonical array. Only v3 is used for
semantic progression, subject to operational and environmental qualification.
Request-scoped stock statistics prove verification even at zero accepted draft
length; they do not disclose the cycle count or prove target-state equivalence.
Do not revise this grammar in response to future model output.

For the shipped seven-depth synthetic experiment, use `python3 src/test/qwen4_context/retrieval_fixture.py` with the same bundle, budget and
supervision arguments as the baseline, plus `--workload prose --no-boundaries`
(without `--warm`). Repetition *i* uses fixture seed 41 + *i* at depths 1, 10,
25, 50, 75, 90 and 99 percent; request seed is a separate generation setting.
The benchmark checkout need not be the runtime checkout: retain the build's
commit in the local Git object database and its trusted, read-only artifact lock.
Catalogs, engine and overlays are verified against that commit's blobs, not
against the benchmark HEAD. The manifest separates build metadata from runner
revision, dirty state, executed module and generator hashes, evaluator versions,
tokenizer and renderer identity. A local lock is not upstream build certification.

### Interpreting timing rows

Stock HTTP **prefill TPS** is `(prompt_tokens - cached_tokens) / prefill_duration_ttft`.
Stock **decode TPS** is **all generated tokens** divided by engine `decoding_duration`
(seconds). The first generated token is produced during prefill but is included in
that numerator. The decode timer accumulates timed plain forward and speculative
steps; the engine subtracts drafter priming from decode after the HTTP prefill
interval has already been captured. Adding the two HTTP phase times therefore does
not recover request time. A paired spec/plain decode TPS ratio is **not** an
end-to-end speedup.

Client time to first nonempty visible content and client completion time start
at HTTP request start. Completion includes collection through stream termination;
it is not engine decode time. A derived client TPOT is `(completion - first_visible)
/ (generated_tokens - 1)` only when both times exist and more than one token was
generated. Stream chunks need not be individual tokens. Process start-to-ready,
request latency, and total load/request/unload wall time have different scopes.
Equal work does not imply equal token IDs, logits, text, or state.

Early EOS and partial warm hits remain individual execution measurements. The
pair qualification file labels unequal actual work separately and excludes it
from fixed-work summaries. Raw bytes read before failure are private evidence.

During a Linux benchmark arm, parent SIGINT, SIGTERM and SIGHUP request cooperative
cancellation. The runner records an interrupted row and attempts bounded shutdown
of its own server only. If the monitor cannot start after spawn, the same cleanup
runs before recording the failure. An unreaped child or a monitor still running
after the bounded wait sets `termination.cleanup_unresolved`; the sweep stops.
Check that the job has actually stopped before retrying. Cleanup and persistence
cannot be guaranteed after SIGKILL, host loss, blocked kernel I/O or storage failure.
