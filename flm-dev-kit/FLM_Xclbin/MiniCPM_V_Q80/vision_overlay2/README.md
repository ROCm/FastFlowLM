<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# vision_overlay2: the vision overlay on design P2

A copy of `../vision_overlay` with one change: the matmul is `../vision_mm_p2` (design P with 128-deep k chunks and a
vector bias set-up; **the same bits as design P**). Used only at `FLM_MINICPM_V_VISION_V2=9`, when the model folder
has `vision_overlay2.xclbin`; levels 3-8 keep `vision_overlay.xclbin`.

What differs from `../vision_overlay`:
* `kernel/fused.cc` includes `../vision_mm_p2/kernel/mm.cc`.
* Three dispatcher words (op, calls, **matmul restart**). With k_slice 128 a matmul call takes an odd number of w
  chunks, so the core's w ping/pong selector is kept across calls; every switch to the matmul restarts the core DMA's
  w chain at its first buffer and writes the restart word, and the dispatcher then resets the selector
  (`mm_reset_w()`). Same rule as `../prefill_overlay`.
* Switch words as blockwrites: in a switch, every run of write32s to consecutive stream-switch or BD registers (one BD at
  a time, as aiecc writes them) becomes one blockwrite (`merge_writes`): the same registers, values and order, in under
  half the instructions (mm <- attn: 3,986 -> 1,792). The command processor's time per instruction was most of a switch.
* Host tables in `namespace mcv_q80_overlay2` / `mcv_q80_overlay2_layout`; `make engine` writes
  `vision_overlay2.hpp`, `vision_overlay2_configs.hpp` and `vision_overlay2_layout.hpp` into the engine.
* Core memory: mm buffers 0x0C00-0xECC0 (RTP 0xEC80), dispatcher words 0xECC0, attention static data after the
  arena (program data ends at 0xF840).

The rest of this file is `../vision_overlay`'s README, which applies unchanged.

## vision_overlay: MiniCPM-V-4.7 q80 vision mm (design P) + vision attention in one xclbin

At `FLM_MINICPM_V_VISION_V2=2` the vision tower runs the design-P matmul (`../vision_mm_p`) and the attention
(`../vision_attn_kv`) as two configurations of one hardware context, switched by in-stream reconfiguration: about
1.5 ms per attention call there and back, 27 calls per encode. This folder puts both ops in one xclbin; the host
switches between them by writing registers (the method of `../../minicpm_ocr/vision_overlay`, whose tools are reused
here). Used at `FLM_MINICPM_V_VISION_V2=3`. The merger's fc2 (design B) stays its own xclbin, once per shot.

## Build

Peano only. Same environment as the other `MiniCPM_V_Q80` designs, then:

```
make            # standalone designs (../vision_mm_p, ../vision_attn_kv MODEL_TYPE=OVL), layout, base xclbin, switch tables
make pm         # program size of one core (limit 16384)
make engine     # copy host/*.hpp into FLM_DLL/detail/minicpm_v_4_7_q80_npu/image/npu
```

`build/xclbins/vision_overlay.xclbin` + `host/op_configs.hpp`. **After any rebuild, run `make engine` and rebuild the
engine**: the switch tables must match the xclbin and the standalone designs they came from.

## How it works

* **Base xclbin** (`iron/overlay_aie.py`): all 32 cores run one program (`kernel/fused.cc`: both kernels, unchanged,
  `#include`d from `../vision_mm_p/kernel/mm.cc` and `../vision_attn_kv/kernel/attn.cc` in their own namespaces,
  plus a dispatcher), a 3 KB stack, one arena per core, and core lock 10 as the go lock. No routes, no DMA chains.
* **Switch tables** (`host/op_configs.hpp`): `aiecc --aie-generate-txn` on the two standalone designs, turned into
  per-op register lists (routes, shim mux, BDs, lock values, channel starts) by `tools/extract_txn2.py`.
* **Each run** (`host/vision_overlay.hpp`): `gen_go()` (op number and call count to all 32 cores at
  `DISPATCH_ADDR`, then the go lock) in front of the engine's own sequence, joined into one run by `join()`.

| core memory | use |
|---|---|
| 0x0000-0x0C00 | stack (both ops) |
| 0x0C00-0xADC0 | mm buffers (RTP 0xAD80) |
| 0x0C00-0xCC20 | attention buffers (RTP 0xCC00) |
| 0xCC20-0xCC28 | dispatcher words: op, calls |
| 0xCC40-0xD740 | program data (attention's arrays) |

### Choices

* **Attention is built with a 3 KB stack** (`MODEL_TYPE=OVL` of `../vision_attn_kv`; the default build keeps 8 KB).
  Its real stack use is 0x640 B. Then both designs' buffers start at 0x0C00 and each op keeps its standalone
  addresses, so the standalone register dumps are already right for the overlay.
* **The array rests in the mm setup.** An mm run is only `gen_go()` + its sequence. An attention call is one or more
  runs, one per 4-head group; the first one starts with the switch mm -> attention, the last one ends with the switch
  attention -> mm. So the engine never needs a separate run just to switch, except after the state was lost.
* **Call count**: mm, `N / tile_N` (one `mm()` call per core per N strip); attention, `segments x heads / 4`.
* **Rounding mode**: `mm()` sets round-to-nearest-even and restores the old mode (`KernelRneScope`); `attn()` sets it
  and leaves it. So no reset is needed in the dispatcher (the OCR overlay needed one).
* **BDs are rewritten at every switch** (2,304 words for mm, 2,432 for attention), as in the OCR overlay.
* Ping/pong flags are locals that start at ping on every call (each call flips them an even number of times), so
  they agree with the DMA chains that every switch restarts.

### In the engine (`FLM_DLL/detail/minicpm_v_4_7_q80_npu`)

Used when `FLM_MINICPM_V_VISION_V2 >= 3`, `vision_overlay.xclbin` is in the model's xclbin folder, design P is on and
attention runs kv_once. Otherwise levels 0-2 run unchanged.

* `image/npu/vision_overlay_ctl.hpp` holds the setup the array is in (mm, attention, or unknown). Before an mm run or
  the first group of an attention call it switches to mm if the state is not mm (a small run of its own). A run of any
  other xclbin (design B, the language model) and any failed run make the state unknown.
* A run that does not complete is run again from a full switch (pauses 0, 100, 1000 ms); after a second timeout it
  is not tried again and the error goes up.

## Limits

* Another process using the NPU in the middle of an encode loses the host-written setup, as for every overlay.
* Everything here is in `namespace mcv_q80_overlay` (the OCR overlay uses `minicpm_ocr_overlay`): FastFlowLM loads
  several engine libraries into one process, and on Linux `inline` tables with the same name are shared
  (`STB_GNU_UNIQUE`). Check with `nm -D --defined-only <lib> | grep ' u '`.
* CI runs only `make bitstream`; `check_engine` fails when the engine's copies of the tables differ from this build.
