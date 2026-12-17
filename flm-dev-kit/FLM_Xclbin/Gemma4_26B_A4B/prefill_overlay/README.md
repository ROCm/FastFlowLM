<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_overlay — Gemma4-26B-A4B dequant_mm (bfp16) and attention in one xclbin

Gemma4-26B-A4B prefill alternates dequant_mm (q|k|v, o, the dense MLP, the
routed experts) and attention (sliding or global) in every layer. Between two
separate xclbins each change of op is a hardware context switch, ~2 ms. This
overlay keeps all of them in one xclbin; a switch costs **~0.11 ms**.

| (Strix Halo, NPU2, Peano) | 2048 rows | 264 rows | 128 rows |
|---|---|---|---|
| dequant_mm 2816 -> 8192 (sliding q\|k\|v) | 5871 us (16.1 TOPS) | 1174 us | 718 us |
| dequant_mm 2816 -> 9216 (global q\|k) | 6583 us (16.1 TOPS) | 1272 us | 784 us |
| dequant_mm 4096 -> 3072 (sliding o) | 3597 us (standalone 3394 us) | 697 us | 452 us |
| dequant_mm 8192 -> 3072 (global o) | 7190 us (standalone 6572 us) | 1286 us | 803 us |
| dequant_mm 2816 -> 4608 + GELU GLU (dense up\|gate) | 3564 us | 749 us | 488 us |
| dequant_mm 2304 -> 3072 (dense down) | 1866 us | 467 us | 322 us |
| dequant_mm 2816 -> 1536 + GELU GLU (expert up\|gate) | 1281 us | 340 us | 250 us |
| dequant_mm 768 -> 3072 (expert down) | 705 us | 241 us | 201 us |
| attention, sliding: 16 q / 8 kv heads, dh 256, window 1024 | 3430 us | | |
| attention, global: 16 q / 2 kv heads, dh 512, causal | 8750 us | | |
| switch dq <-> attention | 113 us (vs ~2 ms context switch) | | |

(`run.exe --iters 10 --attn-l 2048`, 2026-12-16; Dout is padded to whole 512s:
the hidden size 2816 is computed as 3072.)

**dequant_mm** is the kernel of `../../dequant_mm_bfp16_rtm2_glu_512x512x512`:
Q4_K weights dequantized to bfp16 inside the matmul, activations in bfp16,
128 x 512 x 64 tiles, 32 cores. This copy steps through K one Q4_K block (256)
at a time, so it takes Gemma's Din 2816 / 2304 / 768 (Din % 256, Dout % 512).
Its features:

* **runtime m**: a dispatch of `rows` tokens runs `rtm_pick_geometry(rows)`
  rounds of 4 x m rows (m 16 .. 128), so a routed expert with 40 tokens does not
  pay for 512. The host re-arms the mem tiles' x / y descriptors for m before the
  run and puts them back to m = 128 after it (`rtm_rearm`); the cores get m in
  their RTP block.
* **fused GLU**: a core pair takes 32 up rows and the matching 32 gate rows and
  writes `act(gate) * up`, Dout / 2 columns. act 4 is Gemma's GELU (tanh
  approximation), act 3 SiLU.
* **relaid weights**: it reads the weight blocks in the order the decode kernels
  keep them (`relaid`, `kernel/dq/q4_core.h`), so the engine needs no second copy
  of the weights for prefill. For the GLU the decode keeps up and gate
  interleaved in pieces of 64 (routed experts) or 256 (dense MLP) rows;
  `glu_gather_dma` gathers each core pair's [up | gate] blocks from there with
  the shim DMA, no repacking. Rounding is `conv_even`, as in the standalone. The
  dequantized weight goes from fp32 straight to bfp16 (one rounding,
  `DQ_RT 1` in `kernel/dq/q4_core.h`); the standalone rounds it to bf16 first.
  Built with `EXTRA_KFLAGS=-DDQ_RT=0` the overlay's output is bit for bit the
  standalone's on the shapes both take (Din % 512, no GLU).

**attention** is the prefill attention kernel of Gemma 4's sliding layers
(online softmax, dh 256, 16 q / 8 kv heads, window 1024, scale 1: q and k are
RMS-normed) on all 32 cores: 4 CUs of 2 columns, one q head each per round
(4 heads per round). q is read in place from the q|k|v rows of the projection
(row pitch `q_stride`); K / V come as bfp16 tiles of 16 keys (8 values per
shared exponent, `host/kv_bfp16.hpp`; the engine packs them on the host), K
tiles key-major, V tiles transposed for P V. The run starts at kv row
`L_begin` (rounded down to a whole tile), and the kernel masks keys outside
(q - window, q]. A CU's q comes from its even column's
shim and mem tile; the two CUs of a half of the array (columns 0-3, 4-7) share
one KV head, streamed from shim 3 / 7 through mem tile 3 / 7 to all 16 cores of
the half (GQA needs an even number of q heads per KV head).

**attention (global)** (op `attn_g`) is the same kernel at dh 512 (the head dim
is a runtime argument, so one core program serves both) for Gemma 4's global
layers (16 q / 2 kv heads, causal over the whole prompt; K = V there, the
engine writes the one tensor to both halves of its kv buffer). A dh-512 core
needs its 16 x 512 fp32 accumulator (32 KB) beside q, K / V ping-pong and the
scores, which does not fit one arena, so the cores work in (south, north)
pairs that split each kv block: the even-row core runs Q K^T and the online
softmax and leaves the 16 x 128 probabilities (bf16, ping-pong slots guarded by
two locks of its tile) and the rescale factors in its arena; the odd-row core
above reads them through the shared memory, rescales its accumulator and adds
P V, and sends o. Columns 0-3 take one q head, 4-7 the next (both share a KV
head), 32 q rows per column per round, 128 per round; q goes through each
column's shim and mem tile to the even cores, o from the odd cores back the
same way, and two KV streams through mem tile 3 (K from shim 3 to the 16 even
cores, V from shim 2 to the 16 odd cores) halve the bytes per core stream.
A layer is heads / 2 calls. The pair does the same arithmetic as one core, so
the result is the same bit for bit.

## How it works

An xclbin fixes the stream routes, DMA BDs and lock values at load time, and the
two ops need different ones (they feed the same core ports from different mem
tiles). So the xclbin only holds what both ops share, and the host writes the
rest into the array when the op changes.

* **base xclbin** (`iron/overlay_aie.py base`): per core an *arena* (one buffer
  both ops lay their buffers into, `iron/layout.py`), an RTP block and an op
  lock; per mem tile an arena; the core programs. No routes, no DMA chains.
* **op variants** (`overlay_aie.py dq | attn | attn_g`): base + that op's original locks,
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
m = 128] (`gen_dq_run`, `gen_attn_run`, `gen_attn_g_run`).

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
                # --attn-l L (attention query rows, default 512), --attn-begin B
                # (kv row of the first query), --window W, --attn-only,
                # --global (the attn_g op: dh 512, 2 kv heads, window = all),
                # --std-exact (dq kernels built with -DDQ_RT=0)
```

`run.exe` compiles against `../../dequant_mm_bfp16_rtm2_glu_512x512x512/host`;
with that kernel built (`make bitstream` there) it also runs the Din % 512
shapes (the o projections) on the standalone. It checks

1. the eight dequant_mm shapes of the table, a GELU GLU with gates out to |50|
   and a SiLU GLU, at 64 .. 2048 rows: every row count bit for bit against the
   overlay's own m = 128 run, nothing written past the covered rows; and each
   against an fp64 reference (rel-rms 1.8-2.0%, GLU 2.7-2.9%; plain + host GLU,
   the engine's fallback, is printed beside it and is no closer). Where the
   standalone takes the shape, the overlay's fp64 error must be within 2% of
   the standalone's (it is lower: 1.926 vs 1.938%, 1.955 vs 1.969%); with
   `--std-exact` the standalone is the bit-exact reference instead;
   every shape and row count again with x as bfp16 A tiles converted on the
   host (XB, the engine's `to_bfp16` layout), bit for bit the bf16 x run, and
   the GELU GLU shapes with y leaving as bfp16 A tiles too (YB), byte for byte
   the host conversion of the bf16 run's y;
2. switches dq <-> attention both ways, next to reduced m, GLU, XB and YB runs
   (in the engine's order: qkv, attention, o, dense up|gate, dense down), and
   bf16 runs after XB / YB ones; attention against the CPU (cos >= 0.998: bf16
   P.V over up to 1024 random keys) and its own first run;
3. a soak: 400 dispatches per shape and x / y mode (bf16, XB, XB + YB), shapes,
   modes and row counts shuffled;
4. speed (bf16 and XB x), and the switch cost.

Result 2026-12-16: PASSED (`--soak 50 --attn-l 2048`, standalone present;
`--global --soak 400`: 9200 dispatches, 0 failed); sliding attention cos
0.99941 at L 2048, 3.43 ms. XB x at 2048 rows: o 3964 -> 2330 us, qkv 5715 ->
4406 us, dense up|gate 3454 -> 2683 us. Global (`--global --attn-only --attn-l 2048`): cos
0.99935, 8.75 ms (core pairs; 14.6 ms on the even cores alone), the same rows after a partial and a full switch, and dq bit for bit
after switching back. Earlier runs (2026-12-15): soak 500 / 500; sliding cos
0.99960 (L 256), 0.99899 (L 512 from kv row 1024, full window); global 0.99954
(L 256, 852 us), 0.99914 (L 512 from kv row 1000, 6.95 ms).

The engine (`FLM_DLL/detail/gemma4_moe_npu`) keeps a copy of the op table:
copy `host/op_configs.hpp` to its `gemma4_moe_overlay_configs.hpp` after a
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
  3 KB of the 4 KB stack (every build): dequant_mm's first XB x buffer is the
  stack's top 1 KB.

## Not done yet

* Attention at very long KV: cos 0.989 but NMSE 1.8 at 128K keys (the online
  softmax rescale is kept in bf16); fine to ~8K.
* Fewer writes per switch: lock values only where they change, a block-write
  instruction in `npu_sequence`.
