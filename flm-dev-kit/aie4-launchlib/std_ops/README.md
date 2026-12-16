<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# std_ops — the aie4 ops (launch library)

**Shared by every engine** (2026-11-16): this is the one aie4 op library.
Every engine (`qwen3_6_moe_npu`, `qwen3_5vl_npu`, new models) builds its ops
from here with its own `config/<op>.toml` (model numbers only). A new op goes
here only when no op covers the math (template `../skel`, `new_op.sh`).

The ops were first written for the aie4 Qwen3.6 engine (`../qwen3_6_moe_npu`).
This folder has the ops the Qwen3.6 and Qwen3.5 engines (`../qwen3_6_moe_npu`,
`../qwen3_5vl_npu`) run, on launchlib's two PM banks. A program switch is a `warm` kernel
(~7-8 us, the next program written into the other PM bank while the current
one runs), not a `LOAD_PDI`, so there is no dataflow image: **every program
owns the whole array (3 columns x 4 cores, at least 2 columns)** and runs
alone; a token (or a prefill chunk) is an `xrt::runlist` of ops.

Every op is a folder of its own, independent of the host (one subfolder
`<op>/<tag>/` for each I/O variant; `<pkg>` below is its package name): its kernels, its
arrays, its host header and its test. Its package carries the programs *and*
the header, so a host (the engine) only includes `<op>_seq.hpp` from the
package and hands the op a metadata object.

```
<op>/<tag>/config.toml the model numbers of the op (D, HEADS, EPS, ...)
<op>/<tag>/kernel/    the cores' C++ (Peano); the numbers come from gen/<program>_params.hpp
<op>/<tag>/iron/      <program>_design.py: a program's array (common/placed.py) and all
                      its numbers; --header writes gen/<program>_params.hpp
<op>/<tag>/host/      <op>_seq.hpp: the runtime sequence(s) and the op's metadata classes
                      (npu_utils::npu_metadata, seq_gen); test_*.cpp: the op on the NPU
                      against the CPU reference (cpux)
<op>/<tag>/Makefile   OP, PROGRAMS, TEST_OPS / HEADER_OPS; make package | test | host | clean
<op>/<tag>/build/     the op's build: gen/ (the params headers), kernel/ (objects),
                      <program>/ (mlir, aiecc), work/, test_*.exe
<op>/<tag>/build/pkg/<pkg>/ the op's package: <program>/ (what launchlib reads: init.cdo, the
                      cores at both banks, manifest) and include/ (<op>_seq.hpp, the params
                      headers); the engine's `make copy` builds each op it needs in its own
                      build folder and copies the programs into FastFlowLM. build/pkg/ is the tests' package root: a TEST_OPS
                      op there is a link to the build/pkg/<test_op> of its variant folder
include/              what the tests share: cpu_ref (cpux, the CPU reference), qwen_model
                      (bind.hpp is in aie4-launchlib/include/npu_utils/aie4, q4k_chunk.hpp in .../q4nx/aie4)
common/placed.py      Numbers (the params header), Bd, Chain, dma_chains, dma_flow,
                      acquire, release, core_name, vector
makefiles/            op.mk (Peano, the design, aiecc, make_package, the header; one aiecc
                      at a time), host.mk (the tests), common.mk (tools)
```

## Ops

| op | programs | what | where used |
|---|---|---|---|
| `mvm` | mvm | Q4_K matrix-vector, several matrices a call, optional rms_add in front | decode projections, lm_head |
| `rms_add` | rms_add | h = x + r, y = rmsnorm(h) w, L rows | prefill norms, final norm |
| `rms_gated` | rms_gated | y = rmsnorm(o) w silu(z) per head, L rows | prefill gated norm |
| `gdn_decode` | gdn_decode | conv1d + gated delta rule (a\|b on the device) + gated norm, one row | decode |
| `attn_fused` | attn_fused_s | (q/k norm) + rope + K/V cache write + attention (+ gate), one row, pos on the device; flags `HAS_QK_NORM`, `HAS_GATE` | decode |
| `moe` | moe, moe_norm | a row's whole MoE (router .. sum), `moe_norm` with the norm in front | decode |
| `conv1d`, `gdn_prefill` | one each | L rows | prefill |
| `qk_norm_rope`, `attn_prefill` | one each | L rows at pos (pos on the device) | prefill |
| `dqmm` | 4 programs: `dqmm` (run-time use-once image: K, M tiles, GLU by the call), `dqmm_s` (run-time stream image: K, group, GLU, N, L by the call), `dqmm_k` (streamed K, any K), `dqmm_ab` (bf16 alpha \| beta); `plan()` picks | Q4_K matmul, any L; 32 or 64-row expert jobs | all prefill projections, a\|b, expert jobs |
| `mm` | 6 run-time images `mm_t8 mm_h6 mm mm_glu mm_k mm_glu_k` (K, N, L, bias, activation are numbers of the call; `mm::plan` picks the image; `mm_k`, `mm_glu_k` stream K for any K) | bf16 W matmul, x block resident in the mem tiles; LLM projections and the vision tower (the old static programs were removed; git history: `01b1d046a^`, `qwen3_6_moe_launch/deprecated/mm_static`) | vision tower (the LLM runs on `dqmm`) |
| `moe_route` | moe_route | top 8 + softmax per row | prefill |
| `vision_attn` | vision_attn_row | the tower's attention | images |

14 ops, 24 programs (state of 2026-11-16; commit 01b1d046a removed the op `dequant` and the old ops `attn` and `vision_mm`; the tower's projections run on `mm`,
`mm/bf16/host/test_vision.cpp` runs the whole tower). Each op's README has its floorplan; its `NOTES.md` has the numbers.
All ops use Peano. Old programs that a new design replaced are removed. Git history keeps them (before 01b1d046a, under `qwen3_6_moe_launch/deprecated/`). The state, the speed, the faults and the hand-over are in
[HANDOVER.md](HANDOVER.md); the report of 2026-11-12 to 11-14 is [FINAL_REPORT_2026-11-14.md](FINAL_REPORT_2026-11-14.md).

## Build and run

Each op has one folder for each I/O variant: `<op>/<tag>/` (tag `bf16` or `mxint8`).
The package name is `<op>` for tag `bf16` and `<op>_<tag>` for other tags.
`tools/op_dir.sh NAME` prints the folder of package NAME.
Each `variant.toml` holds the operand types. [FORMATS.md](FORMATS.md) lists them for all packages.
`tools/run_all_tests.sh` tests all 26 packages.

```bash
# first: the environment of the entry file .github/copilot-instructions.md section 1 (also in HANDOVER.md section 3.1)
make -C mvm/bf16 package       # one op: kernels, aiecc (one at a time, 8 threads), mvm/bf16/build/pkg/mvm/
make -C mvm/bf16 test          # its package, its tests' hosts, the tests on the NPU against the CPU
make -C mvm/bf16 test ARGS="--shapes 2048x2048"   # options to every test of the op
make                      # every op's package and host (make packages | hosts | <op> | test_<op> | clean)
```

Tests default to small sizes; every size is an option (`--L`, `--shapes`, ...).
`tools/run_all_tests.sh` runs `make -C <op>/<tag> test` for each package of its list one after another and prints a summary table (HANDOVER.md section 3.3).

### The model config

Each op has these files:

```
<op>/<tag>/config.toml           the model numbers of the op (D, HEADS, EPS, ...); the default
<op>/<tag>/iron/<program>_design.py the array (common/placed.py); reads the config, makes all the
                                 other numbers and writes them as a header
<op>/<tag>/build/config.toml     the copy of CONFIG that the build used
<op>/<tag>/build/gen/<program>_params.hpp the generated header (read-only, not in git): kernel,
                                 host and package include/ use it
<op>/<tag>/build/pkg/<pkg>/config.toml the config of the package
```

`make package CONFIG=/abs/x.toml OP_BLD=/abs/dir` builds the op for another
model into another folder. When the content of CONFIG changes, make builds
the header, the kernels, the design and the package again. The engine keeps
one config for each op in its `config/` folder; its `make copy`
builds each such op with that config (see the engine Makefile).

### Windows

There is no AIE toolchain on Windows: the kernels and images are not built
there, and no package is committed. Build the packages on Linux and pass their
root as `PREBUILT_PKG` (one folder with `<op>/<program>/` and `<op>/include/`);
only the tests' hosts are built, with MSVC (`makefiles/windows.mk`). GNU make from PowerShell, as the
engine DLL is built (XRT headers, `xrt_coreutil.lib` and aiebu under `C:/dev`):

```powershell
. C:\dev\flm-devenv.ps1
make                      # every op's tests' hosts (make hosts | packages | clean)
make test_rms             # one op's tests on the NPU, on the prebuilt programs
make tests                # every op's tests, one op after another
make -C mvm/bf16 test HOST_HEADERS=src   # see below
```

`make packages` (and an op's `package`) only checks that its programs are in
the prebuilt package root. The hosts compile against the package's own headers
(`pkg/<pkg>/include/`, ahead of `host/` and `kernel/`; the test is compiled from
a copy in `build/src/` so the quoted `#include "<op>_seq.hpp"` does not find
`host/`'s first): they are the ones the images were built with. When an op's
sources have moved on since the package was last refreshed and its test no
longer compiles against them, `HOST_HEADERS=src` builds it against the sources'
`host/` headers as on Linux (the generated `*_params.hpp` still come from the
package: the designs are not run on Windows); it still runs the prebuilt images,
so a failure there may only mean the package is stale (rebuild it on Linux).
Switching it, `make -C <op>/<tag> clean` first: make does not see a flag change.
`libomp140.x86_64.dll` (`-openmp:llvm`) is copied
next to the tests from VS's `debug_nonredist`.

## Writing an op

1. **Folder** `NAME/TAG/` (`bash ../skel/new_op.sh NAME [TAG]` makes it) with `kernel/`, `iron/`, `host/`,
   `variant.toml` (op, tag, package, operand types) and a Makefile:
   `OP := NAME`, `PROGRAMS := NAME [variants]`, `include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk`.
2. **Config** `NAME/TAG/config.toml`: the model numbers only.
3. **Design** `NAME/TAG/iron/PROGRAM_design.py` (see `rms_add/bf16/iron/rms_add_design.py`):
   it reads the config, makes all the other numbers (`placed.Numbers`) and
   declares the tiles, buffers, locks, cores, BD chains (`placed.Bd`,
   `Chain`, `dma_chains`) and flows. The mem tile layout, the flows and
   argparse stay in the design. `--header PATH` writes the numbers to
   `gen/PROGRAM_params.hpp` (namespace PROGRAM). No runtime sequence in
   Python. Name every buffer and lock the sequence touches (unique per
   design: `placed.core_name`, suffix `_<c>_<r>`).
4. **Kernels** (Peano): include `PROGRAM_params.hpp`; no other numbers in
   the kernel. The lock IDs and values come in as int32 arguments: use
   `acquire_greater_equal(lock, val, n)` and `release(lock, val, n)`. The
   extern "C" name is not the namespace name. Do not use signed `%`. Keep
   one live accumulator in a loop (Peano can miscompile more). Program
   memory is split in two banks: **a core's program must fit in 16 KiB**.
5. **Sequence and metadata** `NAME/TAG/host/NAME_seq.hpp` (it includes the params
   header and uses its names; one sequence function): `namespace NAME { void
   sequence(npu_utils::npu_sequence &, shape..., Bind in..., Bind out...) }`, and
   per op its metadata class `struct metadata : npu_utils::npu_metadata` (the
   function's arguments, its program `"NAME/PROGRAM"`, `static void
   seq_gen(npu_sequence &, void *meta)` calling it). A `Bind` is (buffer of
   the call, byte offset): the engine keeps many tensors in one BO.
   Shim BD rules: MM2S 0/1 and S2MM 0 take BDs 0..15, MM2S 2/3 and S2MM 1 take
   16..31; only shim MM2S 0..3 and S2MM 0..1 route; D0..D2 sizes are 12 bits;
   wait (`npu_dma_wait`) on the outputs at the end, so the next op reads DDR.
6. **Test** `NAME/TAG/host/test_NAME.cpp`: an `npu_utils::npu_app_manager` on
   `--package` (the package root), one `create_app(std::make_unique<NAME::metadata>(...))`
   per shape, runlists of calls, `build()`, check against the CPU reference
   (`include/cpu_ref.hpp`), time a runlist of repeated calls (us/call). Small
   default sizes.

The engine's tensor layouts are the Qwen3.6 engine's
(`../qwen3_6_moe_npu/qwen_model.hpp`): Q4_K
chunks `[panel 64 rows][K chunk 256][9472 B]`, KV cache head-major
`[2][kv_rows][256]` bf16, DeltaNet state slab-major (`gdn_state_at`), conv
state `[3][8192]` bf16. Keep them, so `model.q4nx` loads as it is.

## npu_utils and launchlib

`npu_utils` (`aie4-launchlib/include/npu_utils/aie4`, its README) is the program
model: `create_app(metadata object)`, `runlist.add(app, {buffers})`,
`build()`. It derives the kernels on launchlib: the first call of a runlist is
`chain_start` (resets the array, ~36 us), every other one `warm` with `prev`
the app before it, banks alternating; equal kernels are made once. A
sequence's buffer i is the call's i-th BO (launchlib's packet buffer, kernel
argument 0, stays inside npu_utils). It uses launchlib's `Config::sequence` (several
sequences per app), `ConfigList::packet_arg` and `warm` without `next` (shdu's PR #2,
merged in 13518d7db).

No launchlib code or tool is in this folder. The makefiles use them in place
(`makefiles/common.mk`, `LAUNCHLIB`):
- the headers: `aie4-launchlib/launchlib/include`
- the IRON routes: `iron/launch_routes.py`, `launch_plan.py`
- the packager: `tools/make_package.py`
- npu_utils: `aie4-launchlib/include`
`common/placed.py` holds only what these designs share.

Measured (vadd on 2x4, 2026-10-28): ~13.6 us per call in a long runlist; a
1000-call runlist runs as one `xrt::runlist`. An empty call of a 12-core app
is 12.6-13.5 us; a uC register write ~0.08 us, a shim BD write ~0.18-0.26 us.
`npu_dynamic_list`: calls known only at run time (count, arguments) on
`cold` kernels (they reset and load their app themselves, ~36 us), in any
order. At most 6 buffer arguments a call (aiebu patches offsets for argument
indices up to 6).

## Lessons (each cost a slow or wrong build)

- **The 32-bit stream network.** The pathfinder silently routes a data flow
  on the 32-bit network (4 B/cycle instead of 64) or round through the shim
  when a mem-tile channel is unreachable from the port it arrives on (AIE4
  spec Figure 6-7: from the shim, mem S2MM {0,2,3} {1,2,3} {4,6,7} {5,6,7};
  from the cores, only 4 inputs, {0,1,2} {0,1,3} {0,1,4,5,6} {0,1,4,5,7};
  mem MM2S 4 and 9 reach one north port only). `makefiles/op.mk` routes
  first and fails the build on a Switch32 data hop. mvm went 215 -> 112 us.
- **Static data costs every call.** A launch rewrites each core's whole DM
  image: a 2 KB static table cost mvm 7.7 us a call. Tables and scratch are
  named buffers of the design.
- **Header and package go together.** A host compiled against a sequence
  header that does not match the package hangs or computes garbage.

## Rules

- 8 compile threads in all on this machine; several builds at once share them (`AIECC_J=2`).
- Flat code: no helper with fewer than 3 callers; comments 1-2 lines.
- Register addresses and BD words are spelled only inside an op's own host API
  (named helpers in its `<op>_seq.hpp`, e.g. the task-mode writes of `mm` and
  `dqmm`); engines and other callers never spell them, they call the op's
  metadata and helpers (user, 2026-11-18).
