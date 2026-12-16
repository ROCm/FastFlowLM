<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->
# moe_route — each row's top 8 experts and their softmax, 12 cores

Prefill's batched MoE routing: per row of router logits (the router's
`[L][512]` output, the first 256 read) the top 8 experts, largest first (of
equal logits the lower expert first), and `w_k = exp(l_k - l_0) / sum_j exp(l_j - l_0)`.
The result is the same, bit for bit, as the first version's (experts and weights).
The kernel is new: 4 bf16 lanes for each row, an insertion network in hand asm,
a bitonic merge of 32-bit keys, `exp2` and a Newton reciprocal.
Agent notes, tries and the assumption audit: `NOTES.md`.

## Floorplan (per column)

```
shim MM2S 0 --> mem S2MM 0 --> mem MM2S 0, 1 --> core 0, 1 S2MM 0   (in blocks of 32 rows)
shim MM2S 1 --> mem S2MM 1 --> mem MM2S 2, 3 --> core 2, 3 S2MM 0
core k MM2S 0 --> mem S2MM 2 + k --> mem MM2S 4 (core by core) --> shim S2MM 0
```

Only shim MM2S 0 and 1 are on the fast network (2 and 3 are on the 32-bit one), so two
in streams feed the four cores through the mem tile (two slots for each core).
Blocks of 32 rows go in rounds of 4 (one per core of a column), the rounds to the
columns in contiguous runs. When the last round has fewer real blocks than cores,
the spare cores take the last block again and the shim writes their rows over it
(the same bytes): no rows past `L_pad` are touched. One uC for each column.

The core DMAs transpose the block (pairs of 32-bit words: the innermost dimension of a
tile BD is linear). A core calls the kernel for each block: 8 levels of an insertion
network over the stream of 128 vectors of 64 bf16 (4 lanes for each row, the experts mod
4; hand asm, 4 cycles a vector, the M slot is the bound), a merge of the 4 lists of
each row, the softmax and the out block. The values of the levels go between two L1
buffers in different banks (a store and the next load of one buffer stall the core).
Details: `iron/moe_route_design.py`, `kernel/moe_route.cc`, `kernel/asm/gen_level_asm.py`.

## Sequence

```cpp
#include "moe_route_seq.hpp"
moe_route::sequence(rt, L, logits_cols, Bind logits, Bind out);
//   logits [L_pad][logits_cols] bf16 (512 for the router's output), L_pad = L rounded up to 32
//   out    [L_pad][16] u32: 8 experts (u32), then their 8 weights (fp32)  (old engine's "moe_top")
```

Rows past L (to the next 32) are read and written. Logits must be finite. L has no limit (see below).

## Measured (2026-11-10, `make test`, 1 cold call + 100 reruns, warm median of 5)

| L | us/call | before (same method, same session) |
|---:|---:|---:|
| 1 .. 128 | 12.8 | 52.6 - 58.3 |
| 129 .. 256 | 16.0 | 53.9 - 58.7 |
| 384 | 17.2 | |
| 1024 | 29.2 | 150 - 156 |
| 2048 | 43.0 | 288 |
| 4096 | 70.4 | |

Every row's 8 experts are the CPU's, in the CPU's order; weights: max |dw| 6.3e-5, cosine 1.0,
relative L2 < 1e-4. (The older numbers of this file, 38 / 39 / 88 / 150 us, were an 8-call runlist.)

## Sizes (library; all numbers in `config.toml`)

| | sizes | state |
|---|---|---|
| tuned | EXPERTS 256, TOP_K 8 (this model) | measured above |
| general | EXPERTS = a multiple of 4 (the DMA moves pairs of words) with an even count of word pairs; TOP_K a power of 2 | built from the config; other sizes were not run on hardware |
| not supported | TOP_K not a power of 2 (the bitonic merge), odd TOP_K | `moe_route_design.py` stops with an assert message |

## One program for every L

`moe_route/moe_route` serves every L >= 1. The short-L program `moe_route_s` (blocks of 16 rows, 2 cores a column, shim to core
direct: L 1 9.1 us against 12.7 us here) moved to `../deprecated/moe_route/` on 2026-11-12 (user decision: an old design does
not stay for a small gain at some L; its README has the numbers and how to build it again). The engine never called it. Commit 01b1d046a removed that folder
(git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/moe_route/`).

L has no limit of its own (2026-11-12). The rounds of a stream are the D3 dimension of the in BD (it has no size field): the
old check of 4095 rounds a column (L 1.57 million) is gone. Tested to L 1.7 million (more than 4095 rounds a column) and in a probe to
3 million: wrong experts 0, the time is linear (13.1 ns a row). Only the 32-bit byte offset ends it: a logits buffer of 4 GiB
(4.19 million rows of 512 bf16); `sequence()` throws there (`NOTES.md` section 7 lists the BD fields).

Measured (HW, 2026-11-12, `make test`, 1 cold call + 100 reruns, warm median of 5), us a call:

| L | 1 | 8 | 32 | 64 | 128 | 256 | 1024 | 2048 | 4096 | 16384 | 65536 | 1.7 million |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `moe_route` | 12.7 | 12.8 | 12.9 | 12.8 | 12.7 | 15.9 | 28.5 | 42.8 | 68.7 | 234 | 882 | 22202 |

## Tools

```
make test             # the NPU against the CPU (poisoned out, guard block, ties, -0 / +0), ARGS="--L 1,256 --calls 100 --runs 5 --cols 512 --save F --cmp F"
make trace            # build/trace/moe_route/studio.html, summary.txt, funcs.txt (one call of TRACE_L rows, column 0)
make dataflow         # build/trace/moe_route/dataflow.html (the routes and locks, no run)
```

After a change of `kernel/asm/gen_level_asm.py`: `python3 kernel/asm/gen_level_asm.py` (writes `moe_route_level.s`).
