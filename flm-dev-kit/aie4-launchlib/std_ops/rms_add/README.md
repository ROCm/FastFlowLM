<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# rms_add — h = x + r, y = rmsnorm(h) w, over L rows

```cpp
#include "rms_add_seq.hpp"
rms_add::sequence(seq, L, x, r, w, out);                   // or
std::make_unique<rms_add::metadata>(L, x, r, w, out);      // program rms_add/rms_add: every L >= 1
```

Users: the prefill input and post-attention norms, the final norm (L = 1),
and the tests of `moe` and `mvm`. An app can set `rerun` (since 2026-11-11): a call after a
call of the same program then runs only its sequence (7 us less a call).

## Program

One program, `rms_add/rms_add`, for every L (2026-11-12). The small-L program `rms_add_s` (a row stream, 6 cores, for
L <= 64) moved to `../deprecated/rms_add/`, removed in 01b1d046a (git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/rms_add/`; its README has the numbers and how to build it again): since the out path changed,
`rms_add` is as fast as it from L 32 up and faster from L 64 up; at L 1 it is 1.6 us slower (7.6 against 6.0 us).

| L | 1 | 8 | 32 | 64 | 256 | 2048 | 16384 | 65536 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| us a call | 7.6 | 10.2 | 13.1 | 17.6 | 45.8 | 309.6 | 2417 | 9377 |

Long L is bound by the DDR write rate (16 KB a row read and written, 108-114 GB/s at long L), not by the cores: see `NOTES.md`.

## Sizes

| size | support |
|---|---|
| D = 2048 | tuned (Qwen3.6-35B-A3B): all the numbers above |
| any D that is a multiple of 64, 64 .. 2048 | general: the same kernel and design, built from `config.toml` (PASS on HW for D = 64, 192, 1024, L 1 .. 256, 2026-11-11, before the change of the out path; not run again) |
| D not a multiple of 64, or D > 2048 | not supported: the design script stops with a message |
| L | any L >= 1 (tested to 65536). The x, r, y and h BDs of a column are linear: no field depends on L. Only the 32-bit byte offset of the h plane ends it: L about 628000 at D 2048; `sequence()` throws there |

## Files

| file | what it is |
|---|---|
| `config.toml` | The model numbers: `D` (hidden size, a multiple of 64), `EPS`. The default is Qwen3.6-35B-A3B. |
| `iron/rms_add_design.py` | The design (placed style, `common/placed.py`). It reads the config and makes all the other numbers. `--trace-size N` makes the `make trace` build. |
| `kernel/rms_add.cc` | The core kernel `rms_add_row`: one row a call. Both loops are software-pipelined (4 cycles a trip). `rms_add_take_w`: the w of a launch. |
| `host/rms_add_seq.hpp` | The runtime sequence and the metadata class: `rms_add::` (program `"rms_add/rms_add"`). |
| `host/test_rms_add.cpp` | The test. It has its own fp64 reference that uses the params header, so it works for each config. |
| `host/trace_rms_add.cpp`, `trace.toml` | `make trace`: runs the traced ELF once (L = `TRACE_L` = 96) and checks it. |
| `NOTES.md` | Agent notes: tries with numbers, progress log, limits, engine change list. |
| `build/gen/rms_add_params.hpp` | GENERATED, read-only. `make gen` writes it from the config. Kernel, host and package include it. |

The package `build/pkg/rms_add/` has the program, `include/` (`rms_add_seq.hpp`, `rms_add_params.hpp`) and `config.toml`.

## Data

All bf16, rows packed. Each argument is a `Bind` (buffer, byte offset).

| argument | shape |
|---|---|
| x | `[L][D]` |
| r | `[L][D]` |
| w | `[D]` |
| out | `[2][L][D]`: rows 0..L-1 are y, rows L..2L-1 are h |

With L = 1, out is `[y | h]`. Arithmetic: fp32 sum of squares, w as stored. No row outside [0, L) is read or written.

## Floorplan

```
per column c (x COLS), core k (x CORES):
  shim MM2S 0: w, x rows      -> mem S2MM 0       -> mem MM2S k         -> core k S2MM 0
  shim MM2S 1: r rows         -> mem S2MM 1       -> mem MM2S CORES+k   -> core k S2MM 1
  core k MM2S 0: [y | h]      -> mem S2MM 2+k  -+-> mem MM2S 2*CORES     (y part of each core's slot, in turn) -> shim S2MM 0: y rows
                                                +-> mem MM2S 2*CORES + 1 (h part of each core's slot, in turn) -> shim S2MM 1: h rows
```

The core makes one out buffer `[y | h]` a row. The mem tile reads its y half on one channel and its h half on the other
(a lock `mid` between the two reads, so the slot is free only after both). Each of the shim BDs x, r, y, h of a column is
ONE linear BD: the y rows of the column go to `out[0]` and the h rows to `out[1]`, L rows later (the h BD has its own
base offset). So no BD has a step of L rows (a step has 22 bits of words, which ended the op at L 4095 before 2026-11-12).
The sequence uses one uC for each column (`seq.uc(per_column)`). Shim S2MM 1 uses the shim BDs 16 and 17 (the second bank).

A launch of a column is the same sequence each time (no BD that runs only once), so `rerun` works:

1. One RTP word for each core of the column: its row count (written before the BDs; no RTP lock).
2. x channel: w `CORES + PAD` times, then the x rows. Each core takes its first x buffer of a launch as w
   (`rms_add_take_w`), then does its rows.
3. `PAD = (CORES - rows % CORES) % CORES` pad rows come first (x: w again, r: the first r row again, y and h: to the
   place of the first row of their plane; the real row comes later on the same channel and stays). The mem tile rings
   deal the rows to the cores in turn and never restart under `rerun`, so each launch must end at core 0.
   A call with L a multiple of `CORES` (4) has no pad: every column gets whole groups of 4 rows.

```
make -C rms_add/bf16 trace      # build/trace/rms_add/studio.html, summary.txt, funcs.txt (one call, 96 rows)
make -C rms_add/bf16 dataflow   # build/trace/rms_add/dataflow.html (no run)
```

## Build for another model

```
make -C rms_add/bf16 package CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
make -C rms_add/bf16 test    CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
```

Both paths must be absolute. When the config content changes, make builds
the header, the kernel, the design and the package again. When it does not
change, make does nothing.

## Numbers

HW, 2026-11-12: median of 3 interleaved rounds of a runlist of 1 cold call + 100 reruns, old build (before the change of the out
path) against the new one; the output is bit for bit the same (`--save` / `--cmp`, 0 words differ at L 1 .. 4095). us a call:

| D = 2048, L | old `rms_add` | now |
|---:|---:|---:|
| 1 | 7.0 | 7.6 |
| 2 | 7.4 | 7.5 |
| 5 | 10.3 | 10.8 |
| 8 | 10.5 | 10.2 |
| 13 | 12.2 | 11.9 |
| 16 | 12.0 | 11.5 |
| 32 | 13.9 | 13.1 |
| 64 | 19.5 | 17.6 |
| 100 | 25.7 | 22.9 |
| 256 | 52.7 | 45.8 |
| 2048 | 367.2 | 309.6 |
| 4095 | 710.2 | 641.1 |

L 4096 .. 65536 (the old build threw above 4095): 605 / 611 / 1208 / 2417 / 9377 us at L 4096 / 4097 / 8192 / 16384 / 65536 (`make test`).

A call that is not a rerun (another program ran before it) costs about 7 us more (the reset and reload of the
cores: an empty warm launch is 11.9 us). The absolute numbers move by a few percent with the load of the machine (the DDR is
shared): compare only runs of one session.

---

# rms_add_mxint8 — h = x + r, y = rmsnorm(h) w, over L rows, y as MX36

```cpp
#include "rms_add_mxint8_seq.hpp"
rms_add_mxint8::sequence(seq, L, x, r, w, out);                   // or
std::make_unique<rms_add_mxint8::metadata>(L, x, r, w, out);      // every L >= 1
```

The MXINT8 form of `../bf16`: h is bf16 (bit for bit as `rms_add`), y is MX36 for an MX consumer.
Set `rerun = true`: a call after a call of the same program then runs only its sequence.
Notes, order of operations, numbers, open items: `NOTES.md`.

## Program

One program, `rms_add_mxint8/rms_add_mxint8`, for every L. The runtime sequence runs on uC 0 (single uC). No hand asm.

| L | 1 | 37 | 256 | 2048 | 4096 | 65536 |
|---|---:|---:|---:|---:|---:|---:|
| us a call | 12.4 | 18.4 | 47.1 | 285.6 | 544.7 | 8488.2 |

Long L is bound by DDR (14592 B a row, 105-113 GB/s), not by the cores: see `NOTES.md`.

## Sizes

| size | support |
|---|---|
| D = 2048 | tuned (Qwen3.6-35B-A3B): all the numbers here |
| D a multiple of 128, 128 .. 4096 | general, from `config.toml`; no HW result |
| other D | not supported: the design script stops with a message |
| L | any L >= 1 (tested 1 .. 65536). Linear BDs as in `rms_add`; the 32-bit h plane offset ends it (about L 628000 at D 2048) |

## Files

| file | what it is |
|---|---|
| `config.toml` | `D` (a multiple of 128), `EPS`. Default Qwen3.6-35B-A3B. |
| `iron/rms_add_mxint8_design.py` | The design (placed style). `--trace-size N` makes the `make trace` build (TRACE_L 96). |
| `kernel/rms_add_mxint8.cc` | The core kernel: `rms_add_mxint8_take_w` once a launch, `rms_add_mxint8_row` for each row. |
| `host/rms_add_mxint8_seq.hpp` | The runtime sequence (uC 0 only) and `metadata`. Program `"rms_add_mxint8/rms_add_mxint8"`. |
| `host/test_rms_add_mxint8.cpp` | The test: CPU model of the exact order, mx pass rule for y, `--save` / `--cmp`. |
| `host/trace_rms_add_mxint8.cpp`, `trace.toml` | `make trace`. |
| `NOTES.md` | Agent notes. |

## Data

Each argument is a `Bind` (buffer, byte offset).

| argument | shape |
|---|---|
| x | `[L][D]` bf16 |
| r | `[L][D]` bf16 |
| w | `[D]` bf16 |
| out | the `[2][L][D]` bf16 places of `rms_add`: y rows `[L][D / 32 * 36]` bytes from byte 0 (9 / 16 of the plane; the rest is not written), h `[L][D]` bf16 at out + L D bf16 |

MX36 unit (32 values): 4 x [E8M0 E][8 int8], the same E 4 times; value = m 2^(E - 133).
Arithmetic: fp32 sum of squares, w as stored, y quantized by the HW conv (round to nearest even).

## Floorplan

```
per column c (x 3), core k (x 4):
  shim MM2S 0: w, x rows -> mem S2MM 0 -> mem MM2S k     -> core k S2MM 0
  shim MM2S 1: r rows    -> mem S2MM 1 -> mem MM2S 4 + k -> core k S2MM 1
  core k put_ms: [h | y] a row -> mem S2MM 2+k -+-> mem MM2S (h part of each slot, in turn) -> shim S2MM: h rows
                                                +-> mem MM2S (y part of each slot, in turn) -> shim S2MM: y rows
```

The core streams h with `put_ms` in the add loop, then writes y into L1 with the conv store fifo and streams it.
Pads, RTP word and rerun as in `rms_add`.

## Build for another model

```
make -C rms_add/mxint8 package CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
make -C rms_add/mxint8 test    CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
```

## Test, trace, dataflow

```
make -C rms_add/mxint8 test [ARGS="--L 1,256,4096 --calls 20 --iters 5 --rerun 0|1 --save F --cmp F"]
make -C rms_add/mxint8 trace      # build/trace/rms_add_mxint8/summary.txt, funcs.txt (one call, 96 rows)
make -C rms_add/mxint8 dataflow
```

## Numbers

HW 2026-11-25, us a call (1 cold + 20 reruns, median of 5), same session as bf16 `rms_add`:
L 2048 285.6 vs 317.7, L 4096 544.7 vs 622.0, L 65536 8488.2 vs 9553.3. h exact; y cos 0.99995, rel L2 9.4e-3.
PM: 2400 B `.text`. Trace: 1465 cycles a row (DDR bound, LOCK stalls).
