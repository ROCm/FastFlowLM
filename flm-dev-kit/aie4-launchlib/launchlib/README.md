# launchlib: make one ELF of launch kernels at run time

> Language: ASD-STE100 Simplified Technical English. One term has one meaning (section 0).
> Code names (`build`, `Tile`, ...) are technical names. They do not change.

`launchlib` is a header-only C++20 library. The host gives it a list of configurations.
The library reads the package of each design. It makes one ELF and one packet buffer.
The ELF has one kernel instance for each configuration.

The library does not start a tool. It does not load a PDI. It does not write a file.
`cert/elf.hpp` writes the ELF (no aiebu library; byte for byte the aiebu ELF). The host loads the ELF and starts the kernels.

```cpp
#include "launch/launch.hpp"   // build, Result; includes launch/config.hpp (config_from_json, ...)

launch::ConfigList list = launch::config_from_json(text);  // or fill the list in C++ (section 2.3)
launch::SequenceMap seqs = {{"vadd", vadd_sequence}};      // app name -> runtime sequence (section 4)
launch::Result r = launch::build(list, seqs);              // r.elf, r.packets, r.kernel_names
```

The host starts `r.kernel_names[i]` (`main:<name>`) with the arguments A, B and C.
For the packets transport, argument 3 is `r.packets`.
A full host program is `../pm_runtime_load_singletile/host_test/test.cpp`.

**Requirements**

| Item | Used by |
|---|---|
| C++20 compiler | all headers |
| `nlohmann-json3-dev` (header only) | `config.hpp` only (the JSON form of the list) |
| XRT: `-I$XILINX_XRT/include`, `$XILINX_XRT/lib/libaiebu.a` | `tests/test_elf_ref.cpp` only (the reference check of `cert/elf.hpp`). The library does not need it. |
| Python 3 | `make test`, `tools/` |

---

## 0. Terms

| Term | Meaning in this document |
|---|---|
| app, design | One IRON design (for example `vadd`). "App" is the name in a configuration. "Design" is the built files. |
| package | The folder that `tools/make_package.py` writes. It has one subfolder for each design. |
| configuration | One entry of `ConfigList`. One configuration gives one kernel instance. |
| kernel | One kernel instance in the ELF (`main:<name>`). The host starts it. |
| bank | One half of the core PM. Bank 0 starts at PM address `0x0000`. Bank 1 starts at `0x4000`. |
| uC | The microcontroller in the shim tile of column 0. It runs the kernel. |
| job, page | One job is the ops from `START_JOB` to `END_JOB`. One job is one page of 8 KiB maximum. |
| transport | The method that writes the design state into the tiles: `packets` or `ucdma`. |
| stream | The control packets for one tile in one kernel. One BD sends one stream. |
| answer | The one-word response of a tile to a "write with response" packet. |
| barrier | The `WAIT_TCTS` ops that wait for the answers. |
| part | One part of a kernel: reset, load (also starts the app), next_pm, sequence. The kind of a kernel says which parts it has (its recipe). See section 4. |
| reset set | The registers that the reset part of one kernel resets or clears: the whole array (`reset`), the cores, DMA channels and switch registers of its app (`cold`, `chain_start`), or of `prev` and `run` (`warm`). See section 4. |
| logical row | The row in the design: 0 shim, 1 mem tile, 2 and higher core tiles. |
| address row | The row field of an array address. See section 7. |

---

## 1. Data flow

```mermaid
flowchart LR
  subgraph Offline["Offline (Python)"]
    LP[iron/launch_plan.py<br/>packet ids, channels] --> LR[iron/launch_routes.py<br/>routes in the design]
    LR --> AIECC[aiecc + Peano<br/>design build]
    AIECC --> MP[tools/make_package.py]
    LP --> MP
  end
  MP --> PKG[(package<br/>init.cdo, core_*.img,<br/>manifest.txt)]

  subgraph Build["launch::build (C++, run time)"]
    PKG --> LBD[load_package<br/>Package per app]
    CL[ConfigList<br/>config.hpp] --> V[validate]
    V --> KP
    LBD --> KP[KernelPipeline::build_kernel<br/>the parts of the recipe]
    TS[TransportStrategy<br/>packets or ucdma] --> KP
    SQ[SequenceMap<br/>host sequence.hpp] --> RT[Rt<br/>rt/]
    RT --> KP
    KP --> W[cert::Writer<br/>cert::Program per kernel]
    W --> E[cert::write_elf<br/>ELF writer]
  end

  E --> ELF[(Result.elf)]
  TS --> PB[(Result.packets)]
  ELF --> HOST[host: XRT load, run main:name]
  PB --> HOST
```

The order in `build()` (`launch.hpp`):

1. Validate the list (`validate`).
2. Load the package of each app (`run`, `next` and `prev`) one time into `Apps` (`load_package`). The loader puts each fact on its tile and sorts and checks the init writes by class (`assemble_package`).
3. Stop if a manifest has `trace 1`.
4. Make the transport (`make_transport`).
5. For each configuration, make one `cert::Program` (`KernelPipeline::build_kernel`).
6. Write all programs into one ELF (`cert::write_elf`).

### 1.1 Include graph

```mermaid
flowchart TD
  launch[launch.hpp] --> pipeline[kernel/pipeline.hpp]
  launch --> ps[transport/packets_strategy.hpp]
  launch --> us[transport/ucdma_strategy.hpp]
  launch --> elf[cert/elf.hpp]
  ps --> pk[rt/packets.hpp]
  ps --> st[transport/strategy.hpp]
  us --> st
  st --> ctx[kernel/context.hpp]
  st --> rt[rt/rt.hpp]
  pipeline --> st
  pipeline --> reset[kernel/reset.hpp]
  reset --> ctx
  reset --> regs
  ctx --> cfg[config.hpp]
  ctx --> bd[formats/package.hpp]
  bd --> regs[hw/regs.hpp]
  rt --> bd
  rt --> shimbd[rt/shimbd.hpp]
  pk --> bd
  pk --> shimbd
  shimbd --> axi[rt/axi.hpp]
  bd --> cdo[formats/cdo.hpp]
  bd --> img[formats/image.hpp]
  bd --> man[formats/manifest.hpp]
  man --> tile[hw/tile.hpp]
  tile --> regs
  regs --> rg[hw/hw_gen.hpp]
  elf --> cert[cert/cert.hpp]
```

---

## 2. Files

### 2.1 `include/launch/`

| File | Role | Content |
|---|---|---|
| `launch.hpp` | Facade | `build()`, `Result`, `KernelStats`, `make_transport()`. |
| `kernel/pipeline.hpp` | Context of the strategy | `Recipe`, `recipe(kind)` (the table of section 4), `KernelPipeline::build_kernel` (the parts in a fixed order), `run_sequence`. |
| `kernel/context.hpp` | Shared data | `Apps`, `KernelContext` (the one argument of a part: the Writer, the entry, and the packages `run`, `next`, `prev`, found once by name). |
| `kernel/reset.hpp` | Reset part | `ResetTargets`; WHICH registers (`ResetScope`: `none`, `whole_array`, `used_by`; `reset_targets`); HOW (`reset_part`: five stages `reset_cores`, `disable_cores`, `reset_dma`, `reset_switches`, `enable_processor_bus`; the switches go by uC-DMA: `switch_values`, `contiguous_runs`, `cert::Writers::spread`). The same for every transport; `pipeline.hpp` calls it. |
| `config.hpp` | Input | `ConfigList`, `Config`, `AppBank`, `Transport`. The functions `reset()`, `cold()`, `chain_start()`, `warm()`, `rerun()`, `cycle()`, `validate()`, and the JSON form `config_from_json()`, `config_to_json()`. This is the only file that includes nlohmann. |
| `transport/strategy.hpp` | Strategy (interface) | `TransportStrategy` (lives for one `build()`: `load`, `write_next_pm`, `wait_next_pm` (by default does nothing), `reserved_arg`, `packet_buffer`). The header gives the order of the calls. |
| `transport/packets_strategy.hpp` | Strategy | Load with control packets, answers and a barrier. |
| `transport/ucdma_strategy.hpp` | Strategy | Load with uC-DMA chains. |
| `rt/packets.hpp` | Packets | Control word, `PacketStream`, `PacketBuf` (answer area, then the streams), control BD, answer BD. |
| `rt/rt.hpp` | Runtime sequence | Class `Rt` (the calls of `aiex.py`), `Arg`, `Memcpy`, `SequenceFn`, `SequenceMap`. The library has no runtime sequence. The host program has them. |
| `rt/shimbd.hpp` | Runtime sequence | The 9 words of a shim data BD (`build_shim_bd`). Used by `Rt` and by `packets.hpp`. |
| `rt/axi.hpp` | Runtime sequence | `AxiAttr` = `AxCache`, `DataReuse`, `IoCoherence`: the AXI hints of the DDR access of a shim BD (words 7, 6, 8). `Memcpy::axi` and `ShimTransfer::axi` hold it; the default is the reset value (0), so a BD is as before. `Memcpy::burst_bytes` (64, 128, 256 or 512; default 512) sets the burst length of the BD (word 3). `check_axi` rejects an illegal value. KeyIdx and AxUSER[40:37] (word 0) are not exposed. |
| `formats/package.hpp` | Loader | `read_file`, `TileInit`, `CoreState`, `MemState`, `ShimState`, `Package`, `for_each_init()`, `assemble_package()`, `load_package()`. This is the only file in `formats/` that reads files or classifies registers. A `Package` holds the facts of each tile, by value: its init writes sorted by class, and for a core or mem tile its control plan, named buffers and named locks. A core tile also has its program (the images of both banks). The header comment gives the reasons for the sort. |
| `formats/cdo.hpp` | Parser | `init.cdo` -> `CdoWrite`. |
| `formats/image.hpp` | Parser | `.img` -> `Image`. The library has no ELF reader. `make_package.py` reads the core ELFs. |
| `formats/manifest.hpp` | Parser | `manifest.txt` -> `Manifest`. `Bundle`, `Port`, `Route`, `Buffer`, `Lock`. |
| `hw/tile.hpp` | Tile model | `Tile`, `ShimTile`, `MemTile`, `CoreTile`. Section 2.3. |
| `hw/regs.hpp` | Registers | Lookups on the generated tables: `locate(address)` gives the column, row, kind, offset and register class of an address (it makes no `Tile`). `kind_name()`, `cls_name()`. |
| `hw/hw_gen.hpp` | Hardware | **Generated** by `tools/gen_hw.py`. Do not edit. The npu9 facts in namespace `launch::hw`: array size and address layout, tile kinds, register classes (`kRanges`), shim DMA channels and token actors (`kShimChans`), BD and lock banks, switch and DMA control registers, DM/PM size. |
| `cert/cert.hpp` | Program | `Opcode`, `Op`, `Bd`, `Chain`, `Block`, `Job`, `Program`, `Writer`. It does not encode bytes. |
| `cert/elf.hpp` | ELF | `write_elf()` writes the pages, sections and notes itself. The bytes are the bytes of aiebu (`aie4_config`, flag `disabledump`) (verified 2026-11-16, `test_elf_ref`: 800 random ELFs equal). `cert/asm.hpp`: `asm_text()` prints a `Program` as aiebu assembly. `fill_idle(instances)` gives every kernel work on every uC of the ELF (section 3.3). |

The three parsers in `formats/` are pure. Bytes or text go in. A structure comes out.
They do not read files. They do not use one another.

### 2.2 Other folders

| File | Content |
|---|---|
| `iron/launch_plan.py` | **The control plan.** It is the one table of packet ids and channels. One `TileRoute` for each tile (for example `TileRoute(column=0, row=2, request_id=27, chan=0)`). One `AnswerRoute` for each column (`AnswerRoute(column=0, answer_id=1)`). No number of the plan is in C++. |
| `iron/launch_routes.py` | `launch_routes(shim, mem, computes, COL)`. A design calls it in its `device_body`. It adds the request routes, the answer routes and their shim allocations. |
| `iron/README.md` | How to change a native IRON design for the launch library. |
| `tools/make_package.py` | Makes the package. It links each core at PM base 0 and at `0x4000` with the Peano linker. It writes the control plan into `manifest.txt`. |
| `tools/gen_hw.py` | Makes `hw/hw_gen.hpp` from `registers.tsv` of the knowledge base and from `tools/device_npu9.py` (the device facts that are not registers: array size, address fields, token actors, each with its source). It checks the table (no overlap, every range in its window, the same Ctrl->queue distance and field bits on every channel). `--check` compares the file with a new output. |
| `tests/` | Section 8. |
| `docs/multi_uc_proposal.html` | Design of the control program: IR, job borders, the 6 uCs (`UcSplit`, barriers rb0..rb3), barrier device tests. |

### 2.3 Tile model (`hw/`)

`Tile` is a logical position (column, logical row). It is 8 bytes. You can copy it, sort it and use it as a map key.
`Tile` does all arithmetic on rows and array addresses: `base`, `addr`, `contains`, `offset_of`.
`locate(address)` (regs.hpp) gives the kind, the row, the offset and the register class of an address. It does not make a `Tile`.

The array is four counts in `hw_gen.hpp`, as aiecc (`AIE4TargetModel`) has them: `kCols` (3), `kMemRows` (1), `kCoreRows` (4) and `kMemAddressRows` (5).
Logical row 0 is the shim tile, rows 1 to `kMemRows` the mem tiles (5 address rows each), the next rows the core tiles (1 address row each).
A `Tile` is in the array: column 0 to `hw::kCols - 1`, row 0 to `Tile::kLastRow` (5). `locate` decodes any address, also one past the array.

`ShimTile`, `MemTile` and `CoreTile` derive from `Tile`. They have no data members.
All BD and lock lookups go through one function, `Tile::reg_addr(array, id, what)`, on a register array of `hw_gen.hpp`. A wrong id throws `std::out_of_range` with the valid range.

| Class | Functions of this kind only |
|---|---|
| `ShimTile` | `chan(dir, ch)`, `bd_addr(dir, ch, id)` (data, control and trace BDs), `actor(dir, ch)`, `wait_tile`, `token_field(packet_id)` |
| `MemTile` | `lock_addr` (64 locks) |
| `CoreTile` | `core_control`, `core_pc`, `core_processor_bus`, `pm_addr`, `lock_addr` (16 locks) |

`as_shim()`, `as_mem()` and `as_core()` give a `Tile` as its kind.
A call on the wrong kind does not compile.
A wrong column, row, offset or lock id throws an exception.
The control plan (channel, answer id) is not in `hw/`. It comes from the routes of the manifest (`Package::routes`).

---

## 3. The input

### 3.1 Package of a design

`make_package.py -o PKG NAME=DESIGN_FOLDER ...` writes `PKG/NAME/` for each design.
`DESIGN_FOLDER` is a design folder after `make`. It contains `project/`.

| File | Content |
|---|---|
| `init.cdo` | A copy of `project/cdo_main/main_aie_cdo_init.bin`. It has the register writes of the setup: switches, locks, BDs, start queues, core control. |
| `core_<c>_<r>_b0.img`, `core_<c>_<r>_b1.img` | The PM and DM images of one core. Bank 0 is linked at PM base `0x0000`. Bank 1 is linked at `0x4000`. See 3.1.1. |
| `manifest.txt` | One fact on each line. See 3.1.2. |

#### 3.1.1 Core images

Each bank is a separate link. It uses the same link command as `aiecc` (Peano `clang` with `ld.lld`
and the linker script `project/ldScripts_main_core_<c>_<r>.ld.script`).
The script has two changed lines: `program (RX) : ORIGIN = <base>, LENGTH = 0x4000` and `. = <base>;`.
Thus a design with a global jump or call operates correctly from each bank.
Peano puts no data in DM, so the images have PM blocks only.
Between the two banks, 6 to 18 PM words are different (absolute addresses in the code).

The linked ELF stays in `work/<design>/<c>_<r>_b<bank>/core.elf`. The image format is:

```
u32 'AIMG'
u32 blocks
for each block: u32 space (0 PM, 1 DM), u32 byte offset, u32 words, words...
```

PM blocks come first, in increasing order, with no overlap.
`.bss` and the end of a segment inside a word are zero bytes.
`make_package.py` compares the bank 0 images with `project/cdo_main/main_aie_cdo_elfs.bin` of `aiecc`.
This also shows that the bank 0 link is equal to the link of `aiecc`.

#### 3.1.2 Manifest

| Line | Meaning |
|---|---|
| `design NAME` | The name of the design. |
| `core COL ROW` | A core tile with a program. |
| `route ID COL ROW BUNDLE CHAN COL ROW BUNDLE CHAN` | One `aie.packet_flow(ID)` of the design: source port, then destination port (one line per destination). `make_package.py` reads them from `project/input_with_symbols.mlir` and checks the id against the `controller_id` of the tile (TileControl of a mem or core tile, and shim Control32 -> Controller32). The library looks up in them: the request route (shim DMAControl -> TileControl) and answer route (Control32:0 -> shim DMATrace:0) of a tile (`pkt::PacketStream`), and the id of the shim's Control32:0 route that the task-complete tokens must carry to reach the uC (`ShimTile::token_field`; WAIT_TCTS does not check it). `Package::route_from` / `route_to` throw if there is no route or two routes with different ids. The C++ code does not check that the token route goes to Controller32. A bundle the library does not know is refused. |
| `buffer NAME COL ROW ADDRESS BYTES` | A named buffer of a mem or core tile. |
| `lock NAME COL ROW ID INIT` | A named lock of a mem or core tile and its initial value. `NAME` is the `sym_name` of the lock, else its SSA name. |
| `trace 0\|1` | 1 if the design has a trace. |

The C++ code does not read MLIR. The manifest has facts of the device only.
It has no fact of the Python runtime sequence. Thus a design without a runtime sequence also gets a package.
The shim DMA allocations are not in the manifest. The runtime sequence names each shim channel itself (`ShimChannel`, section 5).
A name of a buffer or a lock is unique in a design. A tile without a `core` line gets a core state without a program (a route can go through it).

### 3.2 Rules for a design

1. The design must call `launch_routes(shim, mem, computes, COL)` (see `iron/README.md`).
2. The design must not have a trace. `build()` stops if the manifest has `trace 1`.
3. Each register that the CDO writes must have a class in `hw/hw_gen.hpp` (`hw::kRanges`). A register without a class stops the build.
4. The runtime sequence must be a C++ function in the host file `sequence.hpp` (section 4).

### 3.3 List of configurations

One configuration gives one kernel. In `chain_start` and `warm`, `run.bank` and `next.bank` must be different.

In C++, `Config::spec` is a `std::variant` of one struct for each kind (`Config::Reset`, `Cold`, `ChainStart`, `Warm`, `Rerun`).
Each struct has only the fields of its kind, so a wrong field (a `next` on a cold kernel) does not compile.
`kind()`, `run()`, `next()` and `apps()` read the fields in the same way for all kinds.
In JSON, a key of another kind is an error (`a cold kernel has no 'next'`).

| Kind | PM of `run` | PM of `next` | Default name |
|---|---|---|---|
| `reset` (no app) | &mdash; | &mdash; | `reset` |
| `cold` (`app`, bank 0) | Loaded | Not written | `cold_<app>` |
| `chain_start` (`run`, `next`) | Loaded | Written | `cold_<run>_b<bank>_prep_<next>` |
| `warm` (`prev`, `run`, `next`) | Not loaded. It is already in its bank. | Written | `<prev>_then_<run>_b<bank>_prep_<next>` |
| `warm` (`prev`, `run`), no `next` | Not loaded. It is already in its bank. | Not written | `<prev>_then_<run>_b<bank>` |
| `rerun` (`app`) | Not loaded. The app is still in the array. | Not written | `rerun_<app>` |

```json
{ "package_dir": "build/pkg", "transport": "packets",
  "configs": [
    { "kind": "reset" },
    { "kind": "cold", "app": "vadd" },
    { "kind": "chain_start", "run": {"app": "vadd", "bank": 0}, "next": {"app": "vmul", "bank": 1} },
    { "kind": "warm", "prev": "vadd", "run": {"app": "vmul", "bank": 1}, "next": {"app": "vadd", "bank": 0}, "name": "x" } ] }
```

`prev` (only for `warm`) is the app of the kernel that the host runs just before this kernel.
The reset part of a `warm` kernel resets and clears only the registers of `prev` and `run` (section 4).
The host must keep this order. The ELF does not check it.

`next` is optional in a `warm` kernel. Without it the kernel writes no PM. The banks keep their PM.
Example: two apps that take turns with no PM load (`host_test/ping_pong.json`):

```json
{ "kind": "chain_start",          "run": {"app": "vadd", "bank": 0}, "next": {"app": "vmul", "bank": 1} },
{ "kind": "warm", "prev": "vadd", "run": {"app": "vmul", "bank": 1} },
{ "kind": "warm", "prev": "vmul", "run": {"app": "vadd", "bank": 0} }
```

The host starts the chain start one time, then the two warm kernels in turn, again and again.

A `cold` or `chain_start` kernel resets only the registers of its own app.
Thus the host must launch a `reset` kernel first if another app ran before it.

A `rerun` kernel runs only the runtime sequence of `app`.
The kernel before it must leave `app` running in the array.

`package_dir` and `transport` are optional. The default transport is `packets`. The other value is `ucdma`.
`packet_arg` (optional, default 4) is the kernel argument of the packet buffer (packets transport).
The runtime sequences must not use it; `build()` throws if one does. The host puts the buffer in `Result::packet_arg`.

`fill_idle_ucs` (optional, default `true`; `ConfigList::fill_idle_ucs`) makes `build()` call `cert::fill_idle` (`cert/program.hpp`).
Every kernel gets a job of one NOP on every uC that any kernel of the ELF uses.
A kernel with no job at all stays empty, and `verify` (V7) reports it.
Why: in a runlist, a uC with no work in one call and work in a later call hung the runlist (`ERT_CMD_STATE_TIMEOUT`).
A NOP job on every such uC removed the hang (**MEASURED**: `rms_add`, 39-kernel list, 0 faults in 30 runs; before: 7 in 10).
The cause (a stale work cache of the uC in the CERT firmware) is a **GUESS** from the firmware source.
Cost (**MEASURED** 2026-11-16): one job (one page, about 36 B of content) for each filled uC and kernel.
The ELF grows about 8.4 KB for each job (each page is 8192 B plus its section header, relocations and group entry; verified 2026-11-16, elf.hpp) (`vadd`: +5 jobs, +41,968 B; `vadd`, `vmul`, `vminus`: +15 jobs, +125,904 B).
Each uC with code also adds 24 B to every run command, and a call that used fewer uCs takes about 3 &micro;s more.
A list whose kernels use the same uCs, uC 0 included, does not change.
Set it to `false` only for an A/B test.

`cycle({"vadd","vmul","vminus"})` makes one `chain_start` and the `warm` kernels of a fixed cycle. It sets `prev` of each `warm` kernel.
The banks alternate. For 3 apps, the state repeats after 6 kernels. Thus the list has 7 kernels.
The host starts kernel 1 one time. Then it starts kernels 2 to 7 again and again.

`validate()` stops with an error that names the configuration. It checks:
- the kind,
- the bank (0 or 1),
- the same bank for `run` and `next`,
- a `warm` kernel with an empty `prev`,
- (JSON only) a key of another kind, for example `next` on a `cold` kernel; in C++ the types prevent this,
- two configurations with the same name,
- an empty list.

`build()` also checks the items that need the package:
a missing file, an app without a runtime sequence, a design with a trace.

---

## 4. The launch

Each kernel runs on the uC of column 0. A kernel has the same parts, always in the same order.
The kind of the kernel says which parts it has: its recipe (`pipeline.hpp`, `recipe`).

| Kind | reset | load (and start) | next_pm | sequence |
|---|---|---|---|---|
| `reset` | `whole_array` | | | |
| `cold` | `whole_array` | x | | x |
| `chain_start` | `whole_array` | x | x | x |
| `warm` | `used_by` (prev, run) | x | x | x |
| `rerun` | | | | x |

The load part also starts the app. Each transport starts it its own way (section 4.3).

A new kind is a new row of `recipe`. A new transport is a new subclass of `TransportStrategy`.

### 4.1 Design

`KernelPipeline` uses one `TransportStrategy` (Strategy pattern) for the parts that depend on the transport.
Each step of the strategy takes the `KernelContext` of the kernel. `UcdmaStrategy` keeps no state.
`PacketsStrategy` keeps the packet buffer (all kernels) and the state of one kernel (the free BD ids, the columns of the
next PM); `load` resets the state of one kernel, so none leaks to the next kernel.
The reset part and the runtime sequence are the same for every transport. They are not in the strategy.

Two rules found on the NPU (packets transport and PM banks):

- In a core stream, a PM write packet must not be followed directly by a BD write packet
  (0xAC000): the tile then stops taking packets (BDs, Core_Control and the answer are never
  applied) and the app hangs. Chess has the same hang when its DM image is moved after the BDs;
  it never showed before because the chess DM image (0xC00) always sat between PM and BDs, and
  Peano images have no DM data.
  `PacketsStrategy::add_init` writes the locks before the BDs, so in an app stream the PM is
  followed by DM or lock writes (tested: PM then BDs hangs; PM then locks passes). `app_streams`
  fails for a core with BDs but no locks or DM. The next-PM streams are PM only (they pass).
- A bank image must end at least 256 B before the end of its bank (`BANK_TAIL_FREE` in
  `tools/make_package.py`, which checks it). A bank-1 image with code up to 0x7FE0 hangs the core;
  the same code up to 0x7EE0 runs. The core likely fetches past the end of the PM.

```mermaid
classDiagram
  class KernelPipeline {
    +build_kernel(Config) KernelBuild
    -run_sequence(KernelContext) unsigned
  }
  class Recipe {
    ResetScope reset
    bool load
    bool next_pm
    bool sequence
  }
  class ResetScope {
    <<enumeration>>
    none
    whole_array
    used_by
  }
  class TransportStrategy {
    <<abstract>>
    +load(KernelContext)*
    +write_next_pm(KernelContext)*
    +wait_next_pm(KernelContext)
    +reserved_arg() optional~unsigned~
    +packet_buffer() optional~bytes~
  }
  class PacketsStrategy
  class UcdmaStrategy
  class KernelContext {
    Writer w
    Config c
    Package run
    Package* next
    Package* prev
    int run_bank
    int next_bank
  }
  KernelPipeline ..> Recipe : recipe(kind)
  Recipe --> ResetScope
  KernelPipeline --> TransportStrategy
  TransportStrategy <|-- PacketsStrategy
  TransportStrategy <|-- UcdmaStrategy
  KernelPipeline ..> KernelContext : makes one per kernel
  TransportStrategy ..> KernelContext
```

`build_kernel` in short:

```cpp
const Recipe r = recipe(c.kind());
const bool next_pm = r.next_pm && k.has_next_pm();
reset_part(k, r.reset);
if (r.load)     transport_.load(k);                 // load and start
if (next_pm)    transport_.write_next_pm(k);
if (r.sequence) run_sequence(k, out);               // out.args: the kernel arguments it uses
if (next_pm)    transport_.wait_next_pm(k);
```

All the work of a part is written before the runtime sequence. Only a wait may go after it (`wait_next_pm`).
The runtime sequence does not know the transport.
`build()` gives the ELF the largest argument used + 1, over all kernels and the `reserved_arg()` of the transport.
It throws if a runtime sequence uses `reserved_arg()` (the packet buffer).

The recipe gives WHAT and WHEN (the reset scope too). The strategy gives HOW.
`recipe(kind)` checks that `next_pm` comes with `load`.

### 4.2 The reset part

The reset part is `include/launch/kernel/reset.hpp` (`reset_part`). It is the same for every transport, so it is not in the strategy.
It writes the switch values with uC-DMA chains (one copy per run of consecutive registers). MEASURED (3 columns, `reset` kernel in a runlist): 295 us with one write32 per register, 39 us with uC-DMA.
It has two parts: WHICH registers (`ResetTargets`: Core_Control, DMA control, switch routing), and HOW they are written (five stages, the same for every scope: `reset_cores`, `disable_cores`, `reset_dma`, `reset_switches`, `enable_processor_bus`).

| Scope | Kinds | Registers (`reset_targets`) | Source | Why |
|---|---|---|---|---|
| `whole_array` | `reset`, `cold`, `chain_start` | Every core, every mem/core DMA channel and every switch routing register of the array: `hw::kCols` columns, and in each rows 0 to `Tile::kLastRow` (the shim, the mem and the core tiles) | Register table (`hw::kSw_*`, `hw::kDmaCtrl_*`, made by `tools/gen_hw.py`) | Any kernel can run before it, also one of another ELF. |
| `used_by` | `warm` | What `prev` and `run` use | Init CDOs | Only `prev` can have state in the array. |

Invariant: after a kernel, only the cores and DMA channels of its app run, and only the switch registers of its app are not 0.
A `reset`, `cold` or `chain_start` kernel makes it true from any state.
(MEASURED, before: when a `cold` kernel reset its own app only, `cold_vminus` after `cold_vadd`/`cold_vmul` timed out, `CTX_ERR_UC_CRITICAL_ERROR`. This is why `cold` and `chain_start` now reset the whole array.)
Each `warm` kernel keeps it true: it writes 0 to each switch register of `prev` that `run` does not use.
The host must keep the `prev` order.
The routing registers are every `Stream_Switch_*` register except the parity ones (privileged or write-to-clear) and `Event_Port_Selection`: 171 shim, 198 mem, 192 core (registers.tsv, variant `driver`).
Locks are not reset: the load part writes the locks of `run`.

No AIE4 register clears all switch registers. Modular reset does not reset the stream switch
(AM029 mem tile §6.9 pp.321-322, core tile §4.11 p.252, shim §7.7 p.370). The application reset
(`Application_Reset_Control_HW_Clk_Stop`, shim `0x000E00A0`, Table 3-48 pp.168-169) also resets the uC,
the cores, the DMAs and the locks, and stops the clock. Thus the kernel cannot use it.
The reset value of each `Stream_Switch_*` register is 0, and 0 disables the port (bit 31) and the slot (bit 8).
Thus a write of 0 is the correct "off" state.

### 4.3 What the uC does in each part

| Part | Function | What the uC does | Op |
|---|---|---|---|
| reset | 1 `reset_cores` | For each core of the reset set: `Core_Control` = 2 (reset). | `WRITE_32` |
| reset | 2 `disable_cores` | For each core of the reset set: `Core_Control` = 0 (release, `Enable` = 0). If the app is in bank 1: `Core_PC` = `0x4000` for each core of the app. | `WRITE_32` |
| reset | 3 `reset_dma` | For each array DMA control register of the reset set: set bit 1 (Reset), then clear it. | `MASK_WRITE_32` |
| reset | 4 `reset_switches` | For each switch routing register of the reset set: write the value of this app, or 0. | uC-DMA chains |
| reset | 5 `enable_processor_bus` | `Core_Processor_Bus` = 1 for each core of the app (`assemble_package` checks that the CDO writes the same 1). | `WRITE_32` |
| load | `TransportStrategy::load` | **Packets:** all on uC 0. Write the token (one `MASK_WRITE_32` per column). Then ONE `Writers::spread` call writes the shim BDs of the app and pushes them: the answer BD (id 0) of each column and one control BD per tile stream. Each BD carries `patch_arg`, so the printer puts its `APPLY_OFFSET_57` before the `DES_SYNC`. The stream of a tile is PM (not for `warm`), DM, BDs, locks, then the start: the start queues of the tile, then `Core_Control` = 1 (core with a program). Wait for the answer of each column (the barrier). Then write the start queues of the shim (a shim takes no control packets). **ucdma:** copy the same data with uC-DMA chains on all 6 uCs, barrier, then `Core_Control` = 1 on uC 0. | patched BD, `WRITE_32`, `WAIT_TCTS` |
| next_pm | `TransportStrategy::write_next_pm` | Write the PM of the next app into the other bank. Skipped if there is no next app (a `warm` kernel without `next`) or it has no PM (`KernelContext::has_next_pm`). Packets: the same `send` as `load`: token, then one `Writers::spread` call with the answer BD (id 1) and the control BDs (the BD ids that the app left). ucdma: uC-DMA chains on the minor uC of each column, before the sequence. | patched BD, `WRITE_32` |
| sequence | `KernelPipeline::run_sequence` | The runtime sequence writes the shim BDs and queues for A, B, C, and waits for C. | patched BD, `WRITE_32`, `WAIT_TCTS` |
| next_pm | `TransportStrategy::wait_next_pm` | Packets: wait for the answers of the PM write. ucdma: barrier rb3 (uC 0 and the helpers). | `WAIT_TCTS`, barrier |

Reasons for this order:

- **`reset_cores` and `disable_cores` are first.** If a core is enabled too early, it starts at PC 0 with old PM code and new data.
  The writes to other cores are between the release and the PC write. A PC write directly after the release can be lost (SPEC 5.13.2.2, p.283).
  A write of 0 to `Core_PC` stops the launch. Thus bank 0 writes no `Core_PC`.
- **`reset_dma`.** A channel is not reset when the host loads an ELF.
  After a launch, a ping-pong chain stays at pong (SPEC 10.4.1, p.460). A design does not reset its channels.
- **`reset_switches` is before load.** A design sets only its own ports. A port that only another design used keeps its old route.
  A packet gets to a tile only through these routes.
- **The barrier.** The control token only shows that the shim sent a BD. It does not show that the tile applied it (SPEC 10.11).
  The answer to the last packet shows that the tile applied all packets before it.
  **ucdma:** the start comes after all the state of all tiles. **Packets:** a tile starts at the end of its own stream,
  so its DMA channels and its core start after its own BDs, locks and PM/DM (a tile applies its packets in order).
  A tile can start before another tile has its state. Data it sends to that tile waits in the stream (backpressure)
  until the channel there is started. The shim starts after the barrier, so no input arrives before all tiles have their state.

---

## 5. Runtime sequences

A runtime sequence is the C++ form of the Python `runtime_sequence` of a design. It uses the same calls and names (`rt/rt.hpp`).
The host program has one function for each design. A `SequenceMap` maps the app name to the function (`host_test/sequence.hpp`).
The host gives the map to `build(list, seqs)`. `build` calls the function of the app of each kernel.
An app can have more than one sequence (other shapes, other buffers): a config with `sequence` (JSON `"sequence": "vadd_rev"`)
uses that key of the map instead of the app name (`Config::sequence_key()`; `host_test/sequence.json`).
The library does not know a design.

```cpp
constexpr ShimChannel A_0{0, DmaDir::mm2s, 0}, C_0{0, DmaDir::s2mm, 0}; // column, direction, channel

inline void vadd_sequence(Rt &rt) {
  rt.npu_dma_memcpy_nd({.metadata = A_0, .bd_id = 0, .mem = Arg{0, sizeof(float)}, .offsets = {0,0,0,0},
                        .sizes = {1,1,1,1024}, .strides = {0,0,0,1}, .issue_token = false});
  /* B_0: the same, bd 1.  C_0: bd 2, issue_token = true. */
  rt.npu_dma_wait(C_0);
}
```

`ShimChannel{col, dir, channel}` is the `aie.shim_dma_allocation` of the Python name. The sequence defines it; the library does not check it against the design. A `ControlMM2S` channel cannot be used for a transfer.

| Call | What the library writes |
|---|---|
| `npu_dma_memcpy_nd` | The 9 words of the shim BD. The sizes, strides and offsets count elements of `Arg::elem_bytes`. The kernel argument patches the address (`APPLY_OFFSET_57`). A uC-DMA block copies the BD to `0x18000 + 0x30 * id`. With a token: a masked write of the packet id of the shim's Control32:0 route (a `route` line of the manifest) into bits 12:8 of the channel control register. Then the start queue: BD id, bit 31 = token. |
| `npu_dma_wait(channel)` | `WAIT_TCTS` with the tile (column), the actor and count 1. Actors: S2MM 0 = 0, S2MM 1 = 2, MM2S 0 to 3 = 6 to 9, trace S2MM 0 = 1. |
| `npu_rtp_write("buffer", index, value)`, `set_lock_value("lock", value)` | One `WRITE_32`. The name is the `sym_name` of the `aie.buffer` or `aie.lock` (a `buffer` or `lock` line of the manifest). A name that is not in the manifest stops the build. Used by the vminus design (core tiles). |
| `npu_write32`, `npu_maskwrite32` | One `WRITE_32` or `MASK_WRITE_32`. **Not tested on the device.** |

`Arg{index, elem_bytes}` has two required values. There is no default. `Arg{1}` does not compile.
Use `Arg{1, sizeof(float)}` for fp32 and `Arg{1, 2}` for bf16.
You cannot give a type that is smaller than one byte. The manifest does not have this width.

**Procedure: add a design**

1. Write the sequence function in the host file `sequence.hpp`.
2. Add one line in `sequences()`.
3. In `host_test`, run `make package`.
4. Make sure that the check passes. The check compares each write with the control code that `aiecc` made from the Python sequence.

---

## 6. Control packets

A control packet writes a maximum of 16 words into one tile (SPEC 3.4.6).
One BD sends the stream of a tile. The BD adds the routing header one time. Thus the buffer has no header.
The last packet of a stream is a **write with response**.
The tile answers with one header word when it has applied all packets before it.

| Item | Value |
|---|---|
| Control word | `[31:27]` answer stream id. `[26:25]` operation: 0 write, 1 read, 2 write with response. `[24:21]` words minus 1. `[20:0]` tile word address. |
| Mem tile address | Address rows 1 to 5 are one address space. The DM is at `0x100000`. The DM is **3 MiB**. The address window is 4 MiB. |
| Core PM address | `0x80000` + the PM address. |
| Routes | Requests: shim control MM2S 0 to the mem tile (id 26) and to core rows 2 and 3 (ids 27, 29). Control MM2S 1 to core rows 4 and 5 (ids 30, 31). Answers: `Control32` of each tile to `DMATrace` of the shim, with the id of the column (1 for column 0). The values are in `iron/launch_plan.py`. |
| Answers | Trace BD 0 receives the answers of the load part (5 words). Trace BD 1 receives the answers of the PM write of the next_pm part (4 words). Each BD has a token. The uC pushes them before the first packet. The answer area is the first 64 words of the packet buffer. |
| BD pool | A control channel has 8 BDs (`hw::kShimCtrl0Bds`, `hw::kShimCtrl1Bds`). `bd_addr` stops at BD 8. |
| Packet buffer | The buffer keeps one copy of equal streams. Each stream starts at a 64-byte boundary. |

---

## 7. Results

**MEASURED** on 2026-10-20 and 2026-10-21. 1,000 launches, 4 compute tiles. The data check of C passes. The values are the median for each launch.

| ELF | vadd | vmul | vminus |
|---|---|---|---|
| Old: single ELF of `aiecc` | 70.1 &micro;s | 72.1 | 80.4 |
| Old: `pmtool chainpkt` (removed) | 77.2 | 82.0 | 72.6 |
| Library, ucdma, one app | 70 to 73 | 74 to 76 | 81 to 84 |
| Library, ucdma, chain | 72 | 82 | 69 |
| **Library, packets, one app** | **50.6** | **50.7** | **51.3** |
| **Library, packets, chain (10 kernels)** | **51.4 to 51.8 for each kernel** | | |

| Item | Value |
|---|---|
| Build time of the 10-kernel ELF | Approximately 50 to 100 ms (`-O2`, shared host). The ELF writer is about 80 times faster than aiebu: a 36 MB ELF of 40 instances takes 120 ms, aiebu takes 9.7 to 11.8 s (verified 2026-11-16, `test_elf_ref`, `-O1`). |
| ELF size, packets | 87,632 B (before `fill_idle`). Packet buffer: 117,324 B. |
| ELF size, ucdma | 940,736 B. |
| Ops of one kernel, packets | Approximately 250 `WRITE_32`, 56 `MASK_WRITE_32`, 9 to 14 patched BDs. |
| Kernel that stops after the barrier | 48 &micro;s. The reset and load parts are most of the time. |

The packets chain passed 10 runs of 1,000 launches.
A launch in the incorrect order fails the check, as it must.
Example: a `warm` kernel after a `chain_start` that wrote a different app gives the result of that app (A &times; B, not A + B).

---

## 8. Hardware facts

| Fact | Detail |
|---|---|
| `WAIT_TCTS` consumes the token. | A second wait for one token stops the launch. Use one wait for each token. |
| A write with response to an address without memory gets no answer. | The launch stops. The mem tile DM is 3 MiB, but the window is 4 MiB. Thus the response bits are on the **last real packet** of a stream. The library writes no extra address. |
| A core needs `Core_Processor_Bus` = 1. | Without it, the core does not receive control packets. `enable_processor_bus` writes it. |
| An answer BD with an incorrect length stops the launch. | The BD length is the number of tiles that have a stream. |
| One header for many packets in one BD operates correctly. | A header in front of each packet does not operate. Only the first packet arrives. |
| `Core_PC` = 0 stops the launch. The uC cannot write `Memory_Interleaving`. | The chain runs interleaved. No PM write was lost in approximately 40 runs of 1,000 launches. |
| The CDO loader of `aiecc` fills PM with the bytes of the next file. | The library fills with zeros. The check compares only the valid bytes. |
| `aiecc` can route an answer through column 1. | The switch registers of column 1 are in the CDO, thus the reset part writes them. This has no bad effect. |
| Array address = `col << 25 \| row << 20 \| offset`. | Address row 0 is the shim. Address rows 1 to 5 are the mem tile. Logical row r of a core tile is address row r + 4. Only `hw/tile.hpp` converts rows. |
| The ELF of `aiecc` cannot run two times. | The designs do not reset the mem tile channels. `reset_dma` resets them. |

---

## 9. Tests

| Where | What | Requirements |
|---|---|---|
| `make test` (this folder) | `gen_hw.py --check`: the hardware table is current. `test_elf_ref.cpp` (only with `libaiebu.a`): `write_elf` = aiebu, byte for byte, on random programs. `test_elf.*`: the ELF has the instances in name order, no `.dump`, and each page decodes to the ops that went in. `test_img.*`: core ELF -> `.img` and the C++ reader. `test_manifest.py`: the manifest and the route table. `test_tile.cpp`: the tile addresses. `test_rt.cpp`: `Rt` and the element size. `test_no_compile.py`: wrong uses of `tile.hpp`, `rt.hpp` and `config.hpp` do not compile. `test_packets.cpp`: `PacketStream`, `PacketBuf`. `test_config.cpp`: C++ list = JSON list, errors. | XRT (`libaiebu.a`) for `test_elf_ref` only; skipped without it |
| `../pm_runtime_load_singletile/host_test/checks` (`make package`) | Each register of the CDO of each design has a class. Each C++ runtime sequence is equal to the control code of `aiecc`. `make_package.py` compares the core images with the elfs CDO. | The 3 designs |
| `make test` in `host_test` | The host program makes the ELF in memory, loads it, and runs each kernel on the device. | The device |

---

## 10. Not done

- **More than one column.** The code gets the column from the manifest. But the control plan and the one answer shim are for one column (see R7).
- **The Q4K design** (RTP writes, lock writes). The calls are in `Rt`. They are not tested on the device.
- ~~A `warm` kernel without `next`~~: done. It writes no PM. `host_test` runs two of them in turn after a chain start (row `<chain start>, 2 warm no PM write`; `ping_pong.json`). Running only the runtime sequence again is the kind `rerun`.
- **A check of the launch order in the ELF.** The host must keep the order.
- **The time of each part** of the 50 &micro;s (`SAVE_TIMESTAMPS`).
- **Debug options.** The first version had options: packets to one tile only, answer-only streams, a kernel with only the barrier.
  These options found the two hangs of section 8. They are removed. The backup of that version is
  `<work>/backup_pm_runtime_load_singletile_before_restructure_2026-10-21.tar.gz`.

---

## 11. Review findings (2026-10-21)

Status: **open** for all items. No code is changed. Each item has an id for the review.
"Verify" means that the item is a possible problem. It is not confirmed.

### 11.1 Documents

| Id | File | Finding | Proposal |
|---|---|---|---|
| R1 | `hw/tile.hpp` (header comment) | The comment says that the control plan is in `packets/plan.hpp`. That file does not exist. | Done: points to the `route` lines of the manifest (`Package::route_from`). |
| R2 | `HANDOVER.md` | The file list and line counts are older than the current folders (`cert/`, `config/`, `formats/`, `hw/`, `packets/`, `rt/`, `transport/`). | Update the list, or point to section 2 of this file. |
| R3 | Old README | It referred to `include/launch/tile.md`. That file does not exist. It also gave `config_from_json` in `config.hpp`. It is in `config.hpp` (since 2026-10-26; before, `config/config_json.hpp`). | Corrected in this version. |

### 11.2 Dependencies and repeated work

| Id | File | Finding | Proposal |
|---|---|---|---|
| R4 | `rt/packets.hpp` | **Fixed.** It includes `formats/manifest.hpp` and uses only `Route`. | &mdash; |
| R5 | `rt/rt.hpp` | **Closed.** It reads buffers and locks from the tiles of `Package`, so it includes `formats/package.hpp`. | &mdash; |
| R6 | `context.hpp` | **Fixed.** `make_union` and `sort_init` called `classify()` on each CDO write. `Union`, `make_union` and `Shared` are removed. The reset part reads the switch values from the tiles of `run` (`for_each_init`). | &mdash; |
| R6b | `transport/packets_strategy.hpp` | `contains()` and then `offset_of()` decode the same address two times. | Use `locate()` one time. |

### 11.3 Assumptions and range checks

| Id | File | Finding | Proposal |
|---|---|---|---|
| R7 | `transport/packets_strategy.hpp` | The shim is `ShimTile(tiles.front().tile.col())`. Thus the strategy operates on one column only. No check stops a design with two columns. | Add a check now. Later, group the batches by column. |
| R8 | `transport/packets_strategy.hpp` | The trace answer BD id is the batch index. **Fixed.** `bd_addr(DmaDir::trace_s2mm, 0, id)` checks the id (0 to 3). | - |
| R9 | `rt/rt.hpp`, `hw/tile.hpp` | **Partly fixed.** `bd_addr()` now checks the id (0 to 31). It accepts ids 16 and higher. The queue write uses `bd_id & 0xf`. Thus an id of 16 or higher writes one BD and starts a different BD, and no error occurs. | Check `bd_id` (range 0 to 15) in `Rt` or in `ShimTile::bd_addr`. |
| R10 | `rt/shimbd.hpp` | Verify. In the non-linear path, the strides and the D0 size go into the BD as element counts. They are not changed to 32-bit words, and 1 is not subtracted. The code is a copy of FastFlowLM `npu_utils/shim_bd.hpp`. All current designs use the linear path. | Compare with the AIE4 `AIEDmaToNpu` encoding before a design uses a strided transfer. Add a check test against `aiecc`. |
| R11 | `rt/rt.hpp` `npu_rtp_write` | Verify. For a buffer on a mem tile, the manifest address can be relative to the tile DM. The mem tile DM is at `0x100000` in its window. | Compare with an `aiecc` RTP write on a mem tile (Q4K design). |

### 11.4 Names and readability

| Id | File | Finding | Proposal |
|---|---|---|---|
| R12 | `context.hpp` | **Partly fixed.** `KernelContext` no longer holds `Apps` and `d`: it holds the packages `run`, `next`, `prev`, found once by name (one source for each package, an error that names the entry if one is not loaded). `w` and `c` still have one-letter names. | Use full names (`writer`, `config`). |
| R13 | `hw/tile.hpp` | **Fixed.** The errors of `addr` and `offset_of` show the address in hex. | - |
| R14 | `cert/elf.hpp`, `hw/regs.hpp` | **Fixed.** The two hex formatters (`append_hex`, `hex`) and the `snprintf` calls are removed. All messages and the assembly text use `std::format` (`{:#x}`, `{:#010x}`). | &mdash; |
| R15 | `transport/strategy.hpp` | **Fixed.** The `Core_Processor_Bus` write was a pure virtual function, but both transports wrote the same 1. The reset part is now outside the transport (`reset.hpp`, called by `KernelPipeline`), and `Scope` / `make_scope` are removed. | &mdash; |
| R16 | `transport/strategy.hpp` | **Fixed.** `TransportStrategy` has one function per step (`load`, `write_next_pm`, `wait_next_pm`), each with the `KernelContext`. `UcdmaStrategy` keeps no state; `PacketsStrategy::load` resets the state of one kernel. (A per-kernel `KernelLoad` class was removed: it only forwarded to its strategy.) `SequenceHooks`, the `pending_` member and the `max_arg` out-parameter are removed: `build_kernel` returns a `KernelBuild`. | &mdash; |

### 11.5 Tests

| Id | Finding | Proposal |
|---|---|---|
| R17 | (done) The tests were updated to the code. | |
