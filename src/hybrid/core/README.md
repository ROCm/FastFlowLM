# h1/v1: one FFN, one publication

This is an opt-in C++20 contract, not a model, plugin ABI, or device backend.
To run the executable examples without vendor libraries or a model:

```sh
cmake -S src/test/hybrid -B build-hybrid
cmake --build build-hybrid
ctest --test-dir build-hybrid --output-on-failure --no-tests=error
```

`recipe` creates one of two templates. Dense (`experts = k = 0`) runs a
single SwiGLU projection. MoE forks the same normalized `X` into:

* `shared_raw`: `S = down(SiLU(gate(X)) * up(X))`, **without** a scalar gate.
* `routed_and_gate`: one F32 softmax, top K (lower ID first for equal
  probabilities), renormalize just the selected weights, sum their weighted
  SwiGLU results into `R`, and compute `g = sigmoid(X w_scalar)` separately.
* `combine`: `Y = R + g*S`. For `R=(1,-1)`, `S=(4,-2)`, logit 0, the only
  correct answer is `(3,-2)`. A tap sees `(4,-2)`; gating twice gives `(2,-1.5)`.

`h1-f32-v1` requires finite F32 activations, decoded weights, projection,
activation, accumulation and output. No downcast. `fixtures/tensors.hpp`
generates sparse GGUF-layout blocks (not a GGUF file), including a Q5 high
bit, signed Q8 and a half scale distinguishable from BF16. The independent
double oracle compares each channel with `1e-5 + 1e-4 * abs(expected)`;
route IDs and order are exact. The fakes implement only this sparse case.

## Binding a provider

Use `h1.hpp`'s `OpenRegion`, `MakeGpu`, `MakeShared` and `ExecuteH1` function
types. See `contract()` in `src/test/hybrid/core/conformance.cpp` for the
four stand-ins. Replace a factory, not the recipe. Child test directories
`storage`, `hip`, `simnpu`, `prefill` supply `hybrid_storage`, `hybrid_hip`,
`hybrid_simnpu`, `hybrid_prefill` respectively and register `hybrid.<dir>.*`
host tests in their own CMakeLists. Native tests require explicit opt-in;
never substitute a fake for a missing integration dependency.

1. `admit` the whole graph before borrowing. `graph`, `effect`, `tap`,
   `numeric` reject changes to the fixed DAG, pure effects, observables or
   arithmetic. `role`, `shape`, `codec` check the ordered axes (first axis
   encoded in whole blocks); `rows`, `bounds`, `alias`, `access`, `domain`,
   `stale` protect live storage. The byte offset already points at the first
   row. Reserve pitch times **physical** rows; expose only **valid** rows.
   `budget` counts the spans, result, requested taps, simultaneous scratch and
   binding bytes, not RSS. `OpenRegion` separately caps the whole allocation
   including any guards. Distinct root IDs must denote disjoint allocations.
2. A probe is pure. A lease is provider-local. Borrow all regions, unwind in
   reverse order on failure. A decline has no ticket; accepted work must
   drain, even after cancellation. One immutable input may have two readers.
   A ticket identifies a unique `(request, invocation, attempt, generation,
   op)`. The caller must not recycle this identity or mix owners.
3. `complete` ends producer access, not reader synchronization. `busy` is not
   drain: a blocking `Wait::drain` must retire the ticket. Acquire for the consumer and exact interval even on a coherent
   path. Hold the raw and routed leases through the join; hold Y through
   the final copy. One caller drives the invocation; cancel competes with
   publication at one atomic decision. A cancelled invocation may still return
   a drain error; it cannot publish. Keep the invocation alive until the caller
   and any cancellers finish. No retries in the test script.
4. `Tap::branches` requests host snapshots of R, g and S. They are separately
   acquired before release and published only with Y. Private tails may be
   written; the oracle consumes valid rows only. The shared `conformance()`
   in `fixtures/script.hpp` takes all four factories; an ordinary owner does
   not need red zones. Task scheduling and speculative execution are refused
   by the toy session, not enabled in the runtime.

For a provider mismatch report the role, shape, smallest failing bytes or
ordering, precision, owner, scratch, and the safe refusal. New semantics
need a versioned positive and negative fixture, not a relaxed v1 test.
