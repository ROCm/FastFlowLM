<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# launchlib/iron: the IRON side of the launch library

One Python file, `launch_routes.py`. It adds the routes and shim allocations that the launch library needs. With it, a
native IRON design can be used by the library with **one call in the design, one C++ function, and one name in a list**.

## Migrate a design in 4 steps

**1. Add one call to the design** (`<name>_placed.py`), after the tiles are made:

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "launchlib", "iron"))  # path to launchlib/iron
from launch_routes import launch_routes

# inside device_body(), after shim, mem tile and compute tiles exist:
launch_routes(shim, mem, computes, COL)
```

The design must have a column of 4 core tiles (rows 2 to 5), one mem tile and one shim tile, and **no trace**. Its
runtime sequence stays as it is. The call adds: the request routes (shim control DMA to the mem tile and the cores),
the answer routes (back to the trace S2MM channel of the shim) and their shim allocations.

**2. Make the design** with its own Makefile (`aiecc` and Peano, as always). Add the file `launch_routes.py` to the
Makefile dependencies of the `*_placed.mlir` rule so that a change makes it again.

**3. Write its runtime sequence in C++** in the host program's `sequence.hpp` (it is not in the library). One function
with the same calls and names as the Python `runtime_sequence` (`npu_dma_memcpy_nd`, `npu_dma_wait`, &hellip;; see `rt.hpp`),
and one line in `sequences()`:

```cpp
inline void myop_sequence(launch::Rt &rt) { /* the calls of the Python sequence */ }
inline launch::SequenceMap sequences() { return {{"myop", myop_sequence}, ...}; }
```

The C++ call has the element size of a kernel argument, in bytes, and it is required: `.mem = Arg{1, sizeof(float)}` for fp32,
`.mem = Arg{1, 2}` for bf16 (`Arg{1}` does not compile). The package does not have it, and `make_package.py` does not read the Python
`runtime_sequence`.

**4. Add the design to the package and to a list.** `make package DESIGNS="vadd vmul myop"` links its cores at both PM
banks and checks that its C++ sequence equals the control code that `aiecc` made from the Python sequence. Then put
`myop` in a list of configurations (`--apps vadd,myop`). The host program builds the ELF at run time.

## What the call does not do

- It does not make the packets or the ELF. The library does that at run time, from the CDO and the core images.
- It does not need a trace, a reset of the mem-tile DMA channels or any change of the kernel. The library resets the DMA
  channels in the reset step of every kernel that has one.
- The uC-DMA transport (`"transport": "ucdma"`) needs no route. A design without `launch_routes` works with it
  (slower: 70 to 82 &micro;s against 50 &micro;s).

## The ids and the channel plan

They are in ONE table, `launch_plan.py` (next to `launch_routes.py`). Nothing of them is written in C++. `launch_routes.py`
builds the routes from the table. `make_package.py` writes the routes of the built design (`aie.packet_flow`) into
`manifest.txt` (`route` lines), where the library reads them. To change a number, change it in `launch_plan.py`, build the designs again (their Makefiles
depend on it) and run `make package`.

Each tile has its own line, named by its logical **column** and **row** (row 1 = mem tile, 2 and up = core tiles):

```python
TILE_ROUTES = [
    TileRoute(column=0, row=1, request_id=26, chan=0),   # mem tile
    TileRoute(column=0, row=2, request_id=27, chan=0),   # core tiles
    TileRoute(column=0, row=3, request_id=29, chan=0),
    TileRoute(column=0, row=4, request_id=30, chan=1),
    TileRoute(column=0, row=5, request_id=31, chan=1),
]
ANSWER_ROUTES = [AnswerRoute(column=0, answer_id=1)]     # one line for each column
```

The fields are keyword-only, so a line says which number is which. `request_id` is the packet id of the requests to the tile
(it is also the `controller_id` of the tile; `make_package.py` stops if the MLIR has another one), `chan` is the shim control
MM2S channel that sends them (the shim has 0 and 1), `answer_id` is the packet id of the answers of every tile of the column,
from `Control32` of the tile to `DMATrace` of the shim (`ctrlpkt_col<c>_answer`).

**A new column** is new lines in both tables, with the ids that the tile map gives it. Nothing else changes. `launch_plan.py`
checks the table when it is imported (ids of 5 bits, one line for each tile, no request id used twice in a column, an answer
id for each column) and stops with the name of the tile. A tile or a column that has no line stops `launch_routes.py` and
`make_package.py` with its name. Column 0 is the only one that is built and tested.
