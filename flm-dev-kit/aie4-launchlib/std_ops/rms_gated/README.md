# rms_gated — y = rmsnorm_HEAD(o) w silu(z) for each head, over L rows

```cpp
#include "rms_gated_seq.hpp"
rms_gated::sequence(seq, L, o, z, w, y);           // or
std::make_unique<rms_gated::metadata>(L, o, z, w, y);
```

User: the DeltaNet ssm_norm in prefill.

## Files

| file | what it is |
|---|---|
| `config.toml` | The model numbers: `HEAD` (bf16 in a head, a multiple of 64), `HEADS` (heads in a row), `EPS`. The default is Qwen3.6-35B-A3B. |
| `iron/rms_gated_design.py` | The design (placed style, `common/placed.py`). It reads the config and makes all the other numbers. |
| `kernel/rms_gated.cc` | The core kernel. The kernel is called once a launch and does `RTP_UNITS` units. |
| `host/rms_gated_seq.hpp` | The runtime sequence and `rms_gated::metadata`. Program `"rms_gated/rms_gated"`. |
| `host/test_rms_gated.cpp` | The test. It has its own fp64 reference that uses the params header, so it works for each config. |
| `build/gen/rms_gated_params.hpp` | GENERATED, read-only. `make gen` writes it from the config. |

## Data

All bf16, rows packed. Each argument is a `Bind` (buffer, byte offset).

| argument | shape |
|---|---|
| o | `[L][HEADS * HEAD]` |
| z | `[L][HEADS * HEAD]` |
| w | `[HEAD]` |
| y | `[L][HEADS * HEAD]` |

Arithmetic: fp32 sum of squares, w as stored, silu from its own exp and
reciprocal approximations.

## Units

A unit is `UNIT_HEADS` heads (`UNIT = UNIT_HEADS * HEAD` bf16). `UNIT_HEADS` is
the largest divisor of `HEADS` with `UNIT <= 2048`. A row is `UNITS_ROW`
units. The units of all rows are in a line; a core does one unit at a time.
The unit size is fixed: the old `rms` op used smaller units for L = 1. Now
L = 1 is 2 units on 2 cores.

| config | UNIT_HEADS | UNIT | UNITS_ROW |
|---|---:|---:|---:|
| HEAD = 128, HEADS = 32 | 16 | 2048 | 2 |
| HEAD = 64, HEADS = 48 | 24 | 1536 | 2 |

## Floorplan

```
per column c (x COLS), core k (x CORES):
  shim MM2S 0: w once, o units -> mem S2MM 0   -> mem MM2S k        -> core k S2MM 0
  shim MM2S 1: z units         -> mem S2MM 1   -> mem MM2S CORES+k  -> core k S2MM 1
  core k MM2S 0: y unit        -> mem S2MM 2+k -> mem MM2S 2*CORES  -> shim S2MM 0
```

Each used core gets one RTP word (`RTP_UNITS`) and then its RTP lock
(`set_lock_value`).

## Build for another model

```
make -C rms_gated package CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
make -C rms_gated test    CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
```

Both paths must be absolute.

## Numbers

Peano, `make test` (best of runlists of 16 calls). All cases PASS.

| config | L | us/call |
|---|---:|---:|
| empty sequence (launch floor) | | 14.0 |
| HEAD = 128, HEADS = 32 | 1 | 29.1 |
| HEAD = 128, HEADS = 32 | 36 | 91.9 |
| HEAD = 128, HEADS = 32 | 256 | 534.8 |
| HEAD = 64, HEADS = 48 | 1 | 27.4 |
| HEAD = 64, HEADS = 48 | 36 | 81.1 |
| HEAD = 64, HEADS = 48 | 256 | 448.8 |

## Open items

- With Peano, the kernel is approximately 2.5 times slower than with chess
  (chess, old `rms`: L = 36 36.7 us, L = 2048 1016 us). The cause is not known.
- L = 1 is 29.1 us. The old `rms` op was 23.6 us with Peano: it used units of
  8 heads on 4 cores. The fixed unit size makes the design simpler.
- The kernel is compute-bound in prefill: silu (exp and reciprocal) costs
  approximately 42 bundles per 32 elements.
