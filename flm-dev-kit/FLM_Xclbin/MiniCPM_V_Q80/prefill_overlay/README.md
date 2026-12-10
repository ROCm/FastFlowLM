<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# prefill_overlay: MiniCPM-V-4.7 q80 prefill matmul + prefill attention in one xclbin

The language prefill runs its projections on `mm_bfp16.xclbin` and the 6 full-attention layers' attention on
`attn_bfp16c.xclbin`: two hardware contexts, so every attention layer pays two context switches. This folder puts both ops
in one xclbin; the host switches between them by writing registers (the method of `../vision_overlay`, whose tools are
reused here). It works with any runtime (Linux XRT, Windows, HRX). Used at `FLM_MINICPM_V_PREFILL_V2=6`.

## Build

Peano only. Same environment as the other `MiniCPM_V_Q80` designs, then:

```
make            # standalone designs (../bfp16_mm MODEL_TYPE=OVL, ../gated_attention_prefill_chunked), layout, base xclbin, switch tables
make pm         # program size of an even and an odd core (limit 16384)
make engine     # copy host/*.hpp into FLM_DLL/detail/minicpm_v_4_7_q80_npu
```

`build/xclbins/prefill_overlay.xclbin` + `host/op_configs.hpp`. **After any rebuild, run `make engine` and rebuild the
engine**: the switch tables must match the xclbin and the standalone designs they came from.

## How it works

* **Base xclbin** (`iron/overlay_aie.py`): a 3 KB stack, one arena per core, core lock 10 as the go lock, no routes and no
  DMA chains. Two core programs (`kernel/fused.cc`): rows 2 and 4 hold the matmul's even core (`gemm_e`), rows 3 and 5 the
  odd core (`gemm_o`); both hold the attention and a dispatcher. The kernels are `#include`d unchanged, each in its own
  namespace. The two cores of a vertical pair read each other's weight buffers, so each core gets its pair's arena too.
* **Switch tables** (`host/op_configs.hpp`): `aiecc --aie-generate-txn` on the two standalone designs, turned into per-op
  register lists (routes, shim mux, BDs, lock values, channel starts) by `tools/extract_txn2.py`.
* **Each run** (`host/prefill_overlay.hpp`): `gen_go()` (op number and call count to all 32 cores at `DISPATCH_ADDR`,
  then the go lock) in front of the engine's own sequence, joined into one run by `join()`.

| core memory | use |
|---|---|
| 0x0000-0x0C00 | stack (both ops) |
| 0x0C00-0xE740 | matmul buffers (RTP 0xE700) |
| 0x0C00-0xFB60 | attention buffers (RTPs 0xFB00, 0xFB20, 0xFB40) |
| 0xFB60-0xFB6C | dispatcher words: op, calls, matmul restart flag |
| 0xFB80-0xFC00 | program data |

### Choices

* **The matmul is built with a 3 KB stack** (`MODEL_TYPE=OVL` of `../bfp16_mm`, every core buffer 1 KB higher, RTP at
  59136; the default build is unchanged). Then both designs' buffers start at 0x0C00 and each op keeps its standalone
  addresses, so the standalone register dumps are already right for the overlay.
* **The array rests in the matmul setup.** A matmul run is only `gen_go()` + its sequence. An attention call is one run:
  the switch matmul -> attention, the attention, the switch attention -> matmul. So the engine never needs a separate run
  just to switch, except after the state was lost.
* **Call count**: matmul, 1 (one `gemm` call per core per call sequence); attention, heads / 4.
* **Matmul weight buffer parity**: `gemm` keeps which weight buffer comes next in a static (`w_pong`), because a call may
  use an odd number of weight chunks. Every switch to the matmul restarts the cores' weight chains at buffer 0, so it also
  sets the restart flag, and the dispatcher then resets `w_pong` before the next matmul call.
* **Channels**: a switch resets the channels of the op it leaves and of the op it enters. The matmul's memtile weight
  channels are started by its call sequence, not by its design, so they are only in the attention's list.
* **Rounding mode**: both kernels set round-to-nearest-even and restore the old mode, so the dispatcher does not touch it.
* **BDs are rewritten at every switch**, as in `../vision_overlay`. The matmul's host-written memtile weight path (BDs
  18-23 and 44-47, locks 8-11) is written by every matmul call anyway.

## Limits

* Another process using the NPU in the middle of a prefill loses the host-written setup, as for every overlay. The engine
  starts every prefill with a full switch and runs a failed run again from a full switch.
* Everything here is in `namespace mcv_q80_pf_overlay` (`../vision_overlay` uses `mcv_q80_overlay`): FastFlowLM loads
  several engine libraries into one process, and on Linux `inline` tables with the same name are shared
  (`STB_GNU_UNIQUE`).
* CI runs only `make bitstream`; `check_engine` fails when the engine's copies of the tables differ from this build.
