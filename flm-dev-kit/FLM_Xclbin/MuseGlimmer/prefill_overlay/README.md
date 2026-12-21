<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_overlay — Muse-Glimmer dequant_mm (bfp16) and attention in one xclbin

Muse-Glimmer-1.5-30B prefill alternates dequant_mm (k|v|q|gate, o, the
SwiGLU up|gate and down) and attention in each of its 52 layers. This is the
Flint overlay (`../../Flint/prefill_overlay`, itself the MiniCPM5 one) with
Muse-Glimmer's weights and attention:

* **dequant_mm** reads the Q4_K blocks in the order the decode kernels keep
  them (64-row pairs, `kernel/dq/q4_core.h`), so prefill uses the decode copy
  of the weights. up and gate are interleaved in pieces of 256 rows; the fused
  GLU (act 3) writes `silu(gate) * up`, 19,968 columns.
* **attention**: 32 q heads, the two KV heads loaded twice ([h0|h0|h1|h1], 4 KV
  heads to the kernel), dh 128, no learned sinks (the sink words hold -max and
  add 0). Sliding layers (three in four) keep key k for query q iff
  q - k < 2048; the full layers (no RoPE) are causal, `window = MAX_L`.

The op table (`host/op_configs.hpp`) and the switch are Flint's.

| (Strix Halo, NPU2, Peano, 2026-12-18, CPU busy) | standalone xclbin | overlay |
|---|---|---|
| dequant_mm 2048 rows, 6656 -> 9216 (k\|v\|q\|gate) | 24.7 ms | 26.2 ms |
| dequant_mm 2048 rows, 4096 -> 6656 (o) | 11.4 ms | 11.8 ms |
| dequant_mm 2048 rows, 19968 -> 6656 (down) | 54.2 ms | 50.0 ms |
| dequant_mm 2048 rows, 6656 -> 39936 + GLU (up\|gate) | 97.3 ms | 101.4 ms |
| attention, L 4096, 32 q / 4 kv heads | — | 31.3 ms |

These were taken with a 32-thread host job running beside the NPU, which slows
the NPU's memory traffic; on an idle host the matmuls run ~1.5x faster.

**dequant_mm** is the kernel of `../../dequant_mm_bfp16_rtm2_glu_512x512x512`:
Q4_K weights dequantized to bfp16 inside the matmul, activations in bfp16,
128 x 512 x 64 tiles, 32 cores. Two of its features:

* **runtime m**: a dispatch of `rows` tokens runs `rtm_pick_geometry(rows)`
  rounds of 4 x m rows (m 16 .. 128), so a short prompt does not pay for 512.
  The host re-arms the mem tiles' x / y descriptors for m before the run and
  puts them back to m = 128 after it (`rtm_rearm`); the cores get m in their RTP
  block.
* **fused GLU** (act 3): a core pair takes 32 up rows and the matching 32 gate
  rows and writes `silu(gate) * up`, Dout / 2 columns. `glu_gather_dma` gathers
  each core pair's [up | gate] blocks from the decode's 256-row pieces with the
  shim DMA, no repacking.

Both copies round with `conv_even`, so the overlay's output is bit for bit the
standalone's.

**attention** is the Hy-Memory prefill attention kernel (online softmax, dh 128,
GQA, KV cache in the decode layout) on all 32 cores: 4 CUs of 2 columns, one q
head each per round (8 rounds for 32 heads). A CU's q comes from its even
column's shim and mem tile; the two CUs of a half of the array (columns 0-3,
4-7) share one KV head, streamed from shim 3 / 7 through mem tile 3 / 7 to all
16 cores of the half.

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
* **After any other xclbin ran** (the decode layers), pass `configured = -1`:
  the NPU reloads the overlay and everything the host wrote is gone. A partial
  switch then hangs (`qds_device::wait() unexpected command state`).
* **On HRX, every run is a full switch** (`configured = -1` for each run). HRX
  manages the hw contexts itself and may destroy the overlay's context and create
  a new one between two runs of the overlay alone, so the caller cannot tell when
  a reload happened.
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
                # --attn-window W (sliding window, default 2048)
```

`run.exe` needs `../../dequant_mm_bfp16_rtm2_glu_512x512x512` built (`make
bitstream` there): it is the bit-exact dequant_mm reference. It checks

1. Muse-Glimmer's six dequant_mm shapes (k|v|q|gate, o, down, up|gate GLU in
   pieces of 256 at full and reduced width, plain up|gate) at 64 .. 2048 rows,
   bit for bit against the standalone at m = 128, nothing written past the
   covered rows; and each against an fp64 reference;
2. switches dq <-> attention both ways, next to reduced m and GLU runs;
   attention (window 2048 and causal, no sinks) against the CPU (cos >= 0.999)
   and its own first run; attention resumed mid-prompt and ending mid-round
   against the whole run;
3. a soak: `--soak` dispatches per shape, shapes and row counts shuffled;
4. speed, and the switch cost.

Result 2026-12-18 (`--attn-l 4096 --soak 4`): PASSED, soak 24 / 24; every dq
shape bit for bit; fp64 rel-rms k|v|q|gate 1.96%, o 1.93%, down 1.79%, GLU
2.88% (plain + host GLU 2.85%); attention cos 0.99954 (window 2048), 0.99951
(causal); resumed and partial rounds identical to the whole run.

The engine (`FLM_DLL/detail/muse_glimmer_npu`) keeps a copy of the op table:
copy `host/op_configs.hpp` to its `muse_glimmer_overlay_configs.hpp` after a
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

* The dequant_mm runs at ~10 TOPS here (busy host); a 2K prompt spends ~10 s in
  it. A faster matmul (accumulation in fewer passes, control packets) is the
  main lever for prefill time.
* Attention at very long KV: the online softmax rescale is kept in bf16; fine to
  ~8K keys.
