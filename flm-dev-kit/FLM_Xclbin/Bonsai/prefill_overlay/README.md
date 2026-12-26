<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_overlay: Bonsai-8B prefill matmul + prefill attention in one xclbin

`../prefill_mm` and `../prefill_attn` as two xclbins cost two context switches per layer (72 per prompt
piece). Here both run from one xclbin and the host switches the array between them by writing registers
(the method of `../../MiniCPM_V_Q80/prefill_overlay`). The engine (`FLM_DLL/detail/bonsai_npu`) uses it by
default; `BONSAI_PREFILL_OVERLAY=0` runs the two xclbins.

## Build

Peano only, same environment as the other Bonsai designs:

```
make            # standalone designs if missing, layout, base xclbin, switch tables
make engine     # copy host/*.hpp into FLM_DLL/detail/bonsai_npu (then rebuild the engine)
make bitstream  # build/xclbins/prefill_overlay.xclbin + check_engine (what CI builds)
```

**After any change in `../prefill_mm` or `../prefill_attn`, rebuild them, `make clean_all && make && make
engine`, and rebuild the engine**: the switch tables and the memory map come from their builds.
`Q1_W7` and `Q1_SPLIT` follow `../prefill_mm` (default `Q1_W7=1`); use the same flags in both folders.

## How it works

* **Base design** (`iron/overlay_aie.py`) = `../prefill_mm/iron` unchanged (routes, DMA chains, locks, pinned
  buffers), with three additions per core: the core program `fused_e.o` / `fused_o.o`, a 16-byte buffer for
  the dispatcher words, and core lock 10 (the go lock). So the xclbin loads set up for the matmul.
* **Core program** (`kernel/fused.cc`): both kernels `#include`d unchanged, each in its own namespace, and a
  dispatcher: wait on the go lock, read the op and the call count, call the kernel that many times. The
  attention's buffers are reached at their standalone addresses from the matmul's `x_0` pointer.
* **Switch tables** (`host/op_configs.hpp`, `tools/extract_txn2.py`): `aiecc --aie-generate-txn` of the base
  design (= the matmul setup) and of `../prefill_attn`'s design, as register lists.
* **Runs** (`host/prefill_overlay.hpp`): a matmul run is `gen_go` + the usual matmul sequence; an attention run
  is switch to the attention + `gen_go` + the usual attention sequence + switch back. **Every run leaves the
  array as the xclbin loads**, so nothing the host wrote has to survive between runs: a reload in between
  (another xclbin ran, the device slept) gives back exactly the setup the next run expects.
* Call counts: matmul, row blocks x 512-column passes (one kernel call each); attention, heads / 4.

| core memory | matmul (even / odd row) | attention |
|---|---|---|
| 0x0000-0x1000 | stack | stack |
| 0x1000-0x1800 | x_0 (part) | stack (the attention path needs 4416 B) |
| 0x1800-words | its buffers (`../prefill_mm` pins them) | its buffers (`../prefill_attn` addresses) |
| words (0xE580 with `Q1_W7=1`) | dispatcher words (16 B, above the highest buffer of either op) | dispatcher words |
| above | program data | program data |

### Checks in the build

* `tools/gen_layout.py`: reads both standalone maps; the matmul's `x_0` must sit right after its 4 KB stack,
  every attention buffer above the attention's 6 KB stack.
* `tools/check_arena.py`: every matmul buffer of the base design where `../prefill_mm` put it, the words in
  place, program data clear of every buffer of both ops.
* `tools/check_stack.py`: the deepest call chain of each op (call graph, `jl` edges) within that op's own
  stack: matmul 4096 B, attention 6144 B. The base design declares the matmul's 4 KB stack; the attention
  path goes past it into `x_0`, which no run uses while the attention runs.
  This is also why the Makefile passes `--no-measure-stack-size` to `aiecc` for the base design only.
  `aiecc` knows one `stack_size` per core and measures the deepest path over the whole core program. Here
  that is the attention's 4416 B against the matmul's declared 4096 B, so it would stop the build. The two
  ops never run at once, so `check_stack.py` checks each one against its own budget instead, and it fails
  the build on an indirect call, on recursion, or when the ELF glob matches nothing. Measured on this
  toolchain: matmul path 1984 B of 4096 B, attention path 4416 B of 6144 B.
* Program memory per core (both kernels): must stay under 16384 B (now ~15.4 KB with the default `Q1_W7=1`, ~16.3 KB with `Q1_W7=0`).
* `check_engine`: the engine's copies of the tables equal this build's.

## Limits

* No state is kept between runs, but a run that fails part way leaves the array in an unknown state: the
  engine then uses the two xclbins for the rest of the process.
* Everything is in `namespace bonsai_pf_overlay` (engine libraries share `inline` tables of the same name).
