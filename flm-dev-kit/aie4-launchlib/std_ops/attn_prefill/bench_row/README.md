<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# bench_row: one-core bench of the leaves of `attn_prefill_row`

One core, one launch a process. q (64 rows x 256, step order) goes into L1 by DMA. The K / V^T images of `nd` key
blocks come from a mem tile ring on core stream port 1. Out: y (4 d tiles, fp32), ones + l, P of the last pass.
The host checks against an fp64 reference. Results: `../NOTES.md`, "Implementation log (2026-11-11)".

| file | what |
|---|---|
| `gen_attn_asm.py` | generator of the asm leaves (the same file as `../kernel/asm_row/gen_attn_asm.py`) |
| `attn_asm_r4d_verified.s` | the leaves of bench build `r4d`: every leaf in it passed its data check on hardware (it has the `vadd.f` merge leaf and the unsplit `attn_exp`) |
| `bench_row.cc` | the core: modes 0 full pass, 1 QK + exp only, 3 scores of block 0, 4 / 5 V transposer, 6 header leaf |
| `bench_row_design.py` | the one-core design (`--nd` key blocks in the mem tile ring) |
| `bench_row_host.cpp` | host: `host x.elf nd nb [mode] [seed] [q sigma] [t0]` (t0 = last key that token 0 sees: causal mask) |
| `build_row.sh <name> <nd>` | builds `out/<name>/<name>.elf` (`P` is this folder, or `BENCH_DIR`) |
| `go_row*.sh` | the runs of 2026-11-11 (data checks, time against the block count, numerics, transposer, mask) |

The 12-core program `attn_prefill_row` is in the op now (`../kernel/attn_prefill_row.cc`, `../kernel/asm_row/`,
`../iron/attn_prefill_row_design.py`; verified on hardware 2026-11-11). `program_wip/` was removed. The program's leaf file
`../kernel/asm_row/attn_asm.s` has the split `attn_exp` / `attn_l` and `attn_ld` (bench builds `r4e`, `r4f`: PASS on
hardware, 2026-11-11) and no `vadd.f` merge leaf. `vision_attn` copies `attn_asm_r4d_verified.s` and `gen_attn_asm.py`
from this folder: do not move or rename them.

Run: `source ~/setup.sh` (../../../MLIR_AIE_SETUP.md), copy the folder to a work area (or set `BENCH_DIR`), `bash build_row.sh r4 4`,
then `flock /tmp/iron_npu.lock ./bench_row_host.exe out/r4/r4.elf 4 2 0`.
