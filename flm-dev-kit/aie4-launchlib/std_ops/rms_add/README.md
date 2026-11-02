# rms_add — h = x + r, y = rmsnorm(h) w, over L rows

```cpp
#include "rms_add_seq.hpp"
rms_add::sequence(seq, L, x, r, w, out);           // or
std::make_unique<rms_add::metadata>(L, x, r, w, out);
```

Users: the prefill input and post-attention norms, the final norm (L = 1),
and the tests of `moe` and `mvm`.

## Files

| file | what it is |
|---|---|
| `config.toml` | The model numbers: `D` (hidden size, a multiple of 64), `EPS`. The default is Qwen3.6-35B-A3B. |
| `iron/rms_add_design.py` | The design (placed style, `common/placed.py`). It reads the config and makes all the other numbers. |
| `kernel/rms_add.cc` | The core kernel. The kernel is called once a launch and does `RTP_ROWS` rows. |
| `host/rms_add_seq.hpp` | The runtime sequence and `rms_add::metadata`. Program `"rms_add/rms_add"`. |
| `host/test_rms_add.cpp` | The test. It has its own fp64 reference that uses the params header, so it works for each config. |
| `build/gen/rms_add_params.hpp` | GENERATED, read-only. `make gen` writes it from the config. Kernel, host and package include it. |

The package `build/pkg/rms_add/` has the program, `include/` (`rms_add_seq.hpp`,
`rms_add_params.hpp`) and `config.toml`.

## Data

All bf16, rows packed. Each argument is a `Bind` (buffer, byte offset).

| argument | shape |
|---|---|
| x | `[L][D]` |
| r | `[L][D]` |
| w | `[D]` |
| out | `[2][L][D]`: rows 0..L-1 are y, rows L..2L-1 are h |

With L = 1, out is `[y | h]`. Arithmetic: fp32 sum of squares, w as stored.

## Floorplan

```
per column c (x COLS), core k (x CORES):
  shim MM2S 0: w once, x rows -> mem S2MM 0       -> mem MM2S k         -> core k S2MM 0
  shim MM2S 1: r rows         -> mem S2MM 1       -> mem MM2S CORES+k   -> core k S2MM 1
  core k MM2S 0: [y | h]      -> mem S2MM 2+k     -> mem MM2S 2*CORES   -> shim S2MM 0
```

One out buffer `[y | h]` per row is necessary. A separate h stream needs
more mem tile S2MM channels than the 8 that the mem tile has. The shim S2MM
BD puts the two halves L rows apart. Each used core gets one RTP word
(`RTP_ROWS`) and then its RTP lock (`set_lock_value`).

## Build for another model

```
make -C rms_add package CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
make -C rms_add test    CONFIG=/abs/model.toml OP_BLD=/abs/build_dir
```

Both paths must be absolute. When the config content changes, make builds
the header, the kernel, the design and the package again. When it does not
change, make does nothing.

## Numbers

Peano, `make test` (best of runlists of 16 calls). All cases PASS.

| config | L | us/call |
|---|---:|---:|
| empty sequence (launch floor) | | 14.2 |
| D = 2048 | 1 | 16.8 |
| D = 2048 | 2 | 17.7 |
| D = 2048 | 36 | 24.6 |
| D = 2048 | 256 | 60.3 |
| D = 1024, EPS = 1e-5 | 1 | 15.9 |
| D = 1024, EPS = 1e-5 | 36 | 21.5 |
| D = 1024, EPS = 1e-5 | 256 | 40.5 |
