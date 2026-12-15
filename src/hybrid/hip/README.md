# Experimental blocking HIP provider

Only the [standalone suite](../core/README.md) builds this reference. By default
`hybrid.hip.eligibility` checks descriptors, packing and the ticket protocol
without HIP. To also run `shared_read`, `routes` and `control`, configure a
separate Windows x64 MSVC build with `-DFLM_HYBRID_HIP_DEVICE=ON` and
`-DHYBRID_HIP_ROOT=<Windows HIP SDK 7.2 root>`. Use the dynamic CRT. The
current device must be gfx1151. No host fallback or skip on registration failure.

Use `admit` before borrowing. The only profiles are the small v1 conformance
shapes and a 2048/512 FFN with 256 routed experts, top 8 and up to 512 valid
rows. The latter matches Qwen4 experimental layer 8 descriptors at artifact
revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. No model loading here.
The kernels decode directly, rank F32 softmax probabilities (lower ID on equal
values), renormalize selected weights and combine `R + g*S` once. Exact IDs on
one fixture do not guarantee identical transcendental rounding on other devices.

Use bounded, stable, disjoint host roots suitable for mapped registration.
The owner must budget **whole allocations** including any gaps. Each invocation
registers each entire root once while its leases overlap, not just the slices;
never pass a whole model mapping. Registration aliases existing bytes, not
another weight allocation. `peak_registered` is separate from scratch, taps
and results. Binding witnesses expire on release. No claim about driver copies.

One caller drives one provider. `submit` blocks: a stream drain (or recovery
fence) precedes synchronous status and optional pick copies. `acquire` verifies
the receipt and interval after completion, not another wait. `Stage::waits`
counts explicit fences only. Each `hipFree` also implicitly synchronizes;
allocation, registration and unregistration can stall and are included in the
stage timings. Teardown releases registration on the last lease. A lost fence
or failed cleanup quarantines the queue and owner until process exit. Stop
using that provider. This is not an overlap or throughput implementation.
