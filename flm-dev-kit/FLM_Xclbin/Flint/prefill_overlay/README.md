<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_overlay — Flint dequant_mm (bfp16) and attention in one xclbin

Flint-v1.1 (40B-A2.5B) prefill alternates dequant_mm (k|v|q, o, the routed and
shared experts, the dense MLP of layers 0-1) and attention in every layer. This
is the MiniCPM5 overlay (`../../MiniCPM5/prefill_overlay`) with two attention
changes for Flint:

* **learned sinks** (`self_attn.softmax_offset`, one per q head, logit units):
  RTP words `at_sink + c` (fp32) hold the sink of call c's head per CU. The
  running max starts at the sink and the final sum adds `exp(sink - m)`, i.e.
  one extra key with value 0. A head without a sink passes -max (adds 0).
* **sliding window 513** (35 of 49 layers; key kept iff q - k < 513): the key
  stream starts at `q - window + 1`; the host's `kv_begin` / `kv_length` match
  the kernel's block count. Causal (NoPE full layers) is `window = MAX_L`, as
  before.

The dequant_mm side and the op table (`host/op_configs.hpp`) are unchanged.

| (Strix Halo, NPU2, Peano, 2026-12-16) | standalone xclbins | overlay |
|---|---|---|
| dequant_mm 2048 rows, 2048 -> 5120 (k\|v\|q) | 2975 us | 2760 us |
| dequant_mm 2048 rows, 4096 -> 2048 (o) | 2370 us | 2243 us |
| dequant_mm 2048 rows, 512 -> 2048 (expert down) | 601 us | 513 us |
| dequant_mm 2048 rows, 2048 -> 1024 + GLU (expert up\|gate) | 701 us | 696 us |
| dequant_mm 2048 rows, 2048 -> 12288 (dense up\|gate) | 6700 us | 6375 us |
| dequant_mm 2048 rows, 6144 -> 2048 (dense down) | 3379 us | 3173 us |
| attention, L 1024, 32 q / 4 kv heads, window 513 + sinks | — | 1746 us |
| switch dq <-> attention | ~2 ms (context switch) | 110 us |

The MiniCPM5 description below holds for everything else.

---

MiniCPM5-15B-A2.5B prefill alternates dequant_mm (k|v|q|gate, o, the routed and
shared experts) and attention in every layer. Between two separate xclbins
each change of op is a hardware context switch, ~2 ms. This overlay keeps both
ops in one xclbin; a switch costs **~0.1 ms**.

| (Strix Halo, NPU2, Peano) | standalone xclbins | overlay |
|---|---|---|
| dequant_mm 2048 rows, 2048 -> 8704 (k\|v\|q\|gate) | 4846 us | 4771 us |
| dequant_mm 2048 rows, 4096 -> 2048 (o) | 2302 us | 2196 us |
| dequant_mm 2048 rows, 512 -> 2048 (expert down) | 487 us | 487 us |
| dequant_mm 2048 rows, 2048 -> 1024 + GLU (expert up\|gate) | 719 us | 674 us |
| attention, L 512, 32 q / 4 kv heads | — | 792 us |
| attention, L 2048 | — | 6.7 ms |
| switch dq <-> attention | ~2 ms (context switch) | 116 us |

**dequant_mm** is the kernel of `../../dequant_mm_bfp16_rtm2_glu_512x512x512`:
Q4_K weights dequantized to bfp16 inside the matmul, activations in bfp16,
128 x 512 x 64 tiles, 32 cores. Two of its features:

* **runtime m**: a dispatch of `rows` tokens runs `rtm_pick_geometry(rows)`
  rounds of 4 x m rows (m 16 .. 128), so a routed expert with 40 tokens does not
  pay for 512. The host re-arms the mem tiles' x / y descriptors for m before the
  run and puts them back to m = 128 after it (`rtm_rearm`); the cores get m in
  their RTP block.
* **fused GLU** (act 3): a core pair takes 32 up rows and the matching 32 gate
  rows and writes `silu(gate) * up`, Dout / 2 columns.

The overlay's copy differs in one thing: it reads the weight blocks in the order
the decode kernels keep them (`relaid`, `kernel/dq/q4_core.h`), so the engine
needs no second copy of the weights for prefill. For the GLU the decode keeps
up and gate interleaved in pieces of 64 (routed experts) or 256 (shared expert)
rows; `glu_gather_dma` gathers each core pair's [up | gate] blocks from there
with the shim DMA, no repacking. Both copies round with `conv_even`, so the
overlay's output is bit for bit the standalone's.

**attention** is the Hy-Memory prefill attention kernel (online softmax, dh 128,
GQA, KV cache in the decode layout) on all 32 cores: 4 CUs of 2 columns, one q
head each per round (8 heads per round). A CU's q comes from its even column's
shim and mem tile; the two CUs of a half of the array (columns 0-3, 4-7) share
one KV head, streamed from shim 3 / 7 through mem tile 3 / 7 to all 16 cores of
the half (GQA needs an even number of q heads per KV head).

## How it works

An xclbin fixes the stream routes, DMA BDs and lock values at load time, and the
two ops need different ones (they feed the same core ports from different mem
tiles). So the xclbin only holds what both ops share, and the host writes the
rest into the array when the op changes.

* **base xclbin** (`iron/overlay_aie.py base`): per core an *arena* (one buffer
  both ops lay their buffers into, `iron/layout.py`), an RTP block and an op
  lock; per mem tile an arena; the core programs. No routes, no DMA chains.
* **op variants** (`overlay_aie.py dq | attn`): base + that op's original locks,
  chains and routes (`iron/dq_tiles.py`, `iron/attn_tiles.py`). Never run:
  `aiecc --aie-generate-txn` dumps their load-time configuration as register
  writes, `tools/extract_txn2.py` turns it into `host/op_configs.hpp`.
  `tools/check_memtile_bds.py` then checks that the dq op's mem tile descriptor
  ids, lengths, channel starts and lock values are the ones `rtm_rearm` rewrites.
* **switch** (`host/overlay_host.hpp`, `gen_switch`): reset the old op's DMA
  channels (they loop forever on a lock), write the routing registers that
  differ, the shared BDs, the lock values, then start the new op's chains.
* **core program** (`kernel/fused_e.cc`, `fused_o.cc`): both kernels in one
  object, each `#include`d inside its own namespace. `kernel/dispatch.h` waits on
  the op lock, reads the RTP block (op, number of calls, "just switched", dq's
  K / 512, m / 16 and act), resets the op's ping/pong flags after a switch (the
  chains restart at ping), and runs the op's kernel calls.
* **rounding mode**: `aie::set_rounding` is per-core state that lasts across
  calls; both kernels set `conv_even` themselves. A kernel added here must set
  its own mode too.

A run of an op = [switch if needed] + [dq: re-arm for m / GLU] + RTP blocks +
op lock = 1 on the op's cores + the op's usual shim DMAs + [dq: re-arm back to
m = 128] (`gen_dq_run`, `gen_attn_run`).

## Rules for the caller

* Keep `configured` (the op the array is set up for) across runs.
* **After any other xclbin ran** (decode layers, lm_head), pass `configured = -1`:
  the NPU reloads the overlay and everything the host wrote is gone. A partial
  switch then hangs (`qds_device::wait() unexpected command state`).
* **On HRX, every run is a full switch** (`configured = -1` for each run). HRX
  manages the hw contexts itself and may destroy the overlay's context and create
  a new one between two runs of the overlay alone (seen right after it releases an
  executable built before): the same reload, with no other xclbin in between, so
  the caller cannot tell when it happens. The full switch costs ~6% of a 2K
  prefill (measured on XRT, bit-identical output).
* A dq run computes `rtm_pick_geometry(rows).covered` rows: x and y must span
  that many (the extra rows' outputs are whatever their x gives).

## Build and test

```
export MLIR_AIE_DIR=/path/to/mlir-aie
export PEANO_INSTALL_DIR=/path/to/llvm-aie-22.0.0.2026090201/llvm-aie   # the pinned Peano
source ../../setup.sh   # FLM_Xclbin/setup.sh
make            # kernels, base xclbin, both txn dumps, op table (+ check), run.exe
./run.exe       # --iters N (timing), --soak N (dispatches per shape),
                # --attn-l L (attention rows = keys, default 1024),
                # --attn-window W (sliding window, default 513)
```

`run.exe` needs `../../dequant_mm_bfp16_rtm2_glu_512x512x512` built (`make
bitstream` there): it is the bit-exact dequant_mm reference. It checks

1. Flint's nine dequant_mm shapes (k|v|q, o, expert down, routed up|gate GLU
   in pieces of 64 and 256, shared up|gate and down, dense up|gate and down)
   at 64 .. 2048 rows, bit for bit against
   the standalone at m = 128, nothing written past the covered rows; and each
   against an fp64 reference (rel-rms ~1.6-1.9%, GLU ~3.0-3.2%; plain + host GLU
   is printed beside it, ~2.7-2.8%);
2. switches dq <-> attention both ways, next to reduced m and GLU runs;
   attention with sinks (window 513 and causal) against the CPU (cos >= 0.999)
   and its own first run;
3. a soak: 400 dispatches per shape, shapes and row counts shuffled;
4. speed, and the switch cost.

Result (MiniCPM5) 2026-12-03: PASSED, soak 2000 / 2000; attention cos 0.99945
(L 512), 0.99941 (2048), 0.99960 (8192).

Result (Flint) 2026-12-16: PASSED; all nine dq shapes bit for bit; attention
cos 0.99930 (L 1024, window 513, sinks), 0.99934 (causal, sinks).

The engine (`FLM_DLL/detail/flint_npu`) keeps a copy of the op table: copy
`host/op_configs.hpp` to its `flint_overlay_configs.hpp` after a
rebuild. Its `RTP_*` constants must match `iron/layout.py`.

## Peano

Peano is the default (`ENABLE_CHESSCC ?= 0`). Notes carried over from the
attention kernel's earlier overlays:

* `kernel/attn/attn.cc`: no function-local `static const` vectors. Peano's
  loader does not zero `.bss`, so a static's "already built" guard can read as
  true and the vector is never built.
* the ping/pong flags use `AIE_PING_FLAG` (in `.data`, volatile: Peano does not
  treat a lock acquire as a barrier for a flag it can prove).
* `tools/check_stack.py` checks the deepest call chain of both kernels against
  the 4 KB stack (every build).

## Not done yet

* Attention at very long KV: cos 0.989 but NMSE 1.8 at 128K keys (the online
  softmax rescale is kept in bf16); fine to ~8K.
* Fewer writes per switch: lock values only where they change, a block-write
  instruction in `npu_sequence`.
