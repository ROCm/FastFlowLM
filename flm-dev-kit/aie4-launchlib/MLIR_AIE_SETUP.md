<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
-->
# Set up the AIE4 toolchain (public mlir-aie main + Peano)

Since 2026-12-10, `FLM_Xclbin_AIE4` builds with **publicly available tools
only**: no Vitis, no internal aietools, no internal mlir-aie fork.

| Tool | Where it comes from | What it does |
|---|---|---|
| mlir-aie (`main`) | nightly wheel, release `latest-wheels-5` of https://github.com/Xilinx/mlir-aie | `aiecc` (design `.mlir` -> core ELFs), `aie-opt` / `aie-translate` (single compiler passes; the build makes the CDO with `aie-translate`), the `aie` Python package (IRON: the `iron/*_design.py` files), the AIE API headers (`aie_api/`) |
| Peano (llvm-aie) | nightly wheel, release `nightly` of https://github.com/Xilinx/llvm-aie | the C++ compiler and linker of the AIE4 cores (`clang++`, `ld.lld`) |
| XRT | `/opt/xilinx/xrt` | runs the tests on the NPU |

We use the **nightly wheel of `main`**, not the v1.5.0 release: `main` has fixes
we need that v1.5.0 does not have (for example `748285d97db`, #4165: packet-id
checks across token, trace and data flows). A nightly wheel is the same
compiler a source build of that commit gives, so no build from source is needed.

**Peano is not in the mlir-aie wheel.** It is a separate wheel, `llvm-aie`.
Use the version that your mlir-aie commit pins in `utils/peano-requirements.txt`.

Both wheels go into one virtual environment ("venv": a folder with its own
Python and packages).

## 1. What you need first

- **Linux x86_64** with glibc 2.35 or newer (the mlir-aie wheel is `manylinux_2_35`).
- **Python 3.11, 3.12, 3.13 or 3.14.** Check with `python3 --version`. The
  commands below use 3.14 (`cp314`); for another version change `cp314` in the
  mlir-aie wheel name. The llvm-aie wheel works with every version (`py3-none`).
- **XRT** at `/opt/xilinx/xrt`.

## 2. Pick the versions

The version that was tested (2026-12-10):

| Wheel | Version | sha256 |
|---|---|---|
| mlir-aie | `1.5.1.dev17+gd3a1786` (`main` at `d3a178647e8`) | `2668122e2e5261cf7458b5755b75dd1e60ddd6c5831ecf3708b8d871c9ca142f` |
| llvm-aie | `22.0.0.2026120701+1ebbbcbd` (the pin of `d3a1786`) | `859255d7a0ebeda6322d87986bbe08407f58a515adf330adc6530df21bbdfe8f` |

The part after `+g` in the mlir-aie version is the commit it was built from
(`1.5.1.dev17+gd3a1786` = 17 commits after v1.5.0, at `d3a1786`).

To move to a newer `main`:

```bash
# 1. The newest nightly mlir-aie wheels (name = version + commit)
curl -s https://api.github.com/repos/Xilinx/mlir-aie/releases/tags/latest-wheels-5 |
  python3 -c "import json,sys; a=[x for x in json.load(sys.stdin)['assets'] if 'cp314' in x['name'] and 'linux' in x['name']]; a.sort(key=lambda x: x['updated_at']); [print(x['updated_at'], x['name'], x['digest']) for x in a[-3:]]"

# 2. Is a fix in it? "behind_by": 0 means the fix commit is in the wheel's commit
curl -s https://api.github.com/repos/Xilinx/mlir-aie/compare/<fix sha>...<wheel sha> | grep -E '"(status|behind_by)"'

# 3. The Peano that this commit pins
curl -s https://raw.githubusercontent.com/Xilinx/mlir-aie/<wheel sha>/utils/peano-requirements.txt
```

Then rebuild and test every package (section 5) before you use it.

## 3. Install

```bash
# A new, empty venv for the toolchain
python3 -m venv ~/Projects/mlir-aie-main/venv
PIP=~/Projects/mlir-aie-main/venv/bin/pip

# mlir-aie main (about 280 MB; also installs numpy, ml_dtypes, cloudpickle,
# eudsl-python-extras). The "+" in the version is "%2B" in the URL.
$PIP install "https://github.com/Xilinx/mlir-aie/releases/download/latest-wheels-5/mlir_aie-1.5.1.dev17%2Bgd3a1786-cp314-cp314-manylinux_2_35_x86_64.whl"

# Peano: the version that this mlir-aie commit pins (about 155 MB)
$PIP install -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly \
    "llvm-aie==22.0.0.2026120701+1ebbbcbd"
```

Use `mlir_aie`, not `mlir_aie_no_rtti`. To check a download, compare its
sha256 with the table in section 2 (or with the `digest` that the GitHub API
shows for the file).

The nightly releases keep only recent wheels. If the tested wheel is gone,
take a newer one (section 2) and test it.

### The `aietools` folder

The std_ops Makefiles find Peano at `$AIETOOLS_ROOT/lnx64.o/tools/peano` and the
`aie_api` headers at `$AIETOOLS_ROOT/include` (the layout of an aietools
install). Make a folder with that layout from links into the venv:

```bash
SP=$(~/Projects/mlir-aie-main/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
R=~/Projects/mlir-aie-main/aietools
mkdir -p $R/lnx64.o/tools
ln -sfn $SP/llvm-aie         $R/lnx64.o/tools/peano   # Peano: bin/clang++, bin/ld.lld
ln -sfn $SP/mlir_aie/include $R/include               # has aie_api/
```

So no Makefile change is needed, and a person with a real aietools install can
keep using it.

## 4. The setup script

Put these lines in `~/setup.sh`. The engine Makefiles source this file by
default (`AIE_SETUP`).

```bash
#!/bin/bash

# mlir-aie main + Peano (public wheels, one venv)
source ~/Projects/mlir-aie-main/venv/bin/activate

# The aietools-shaped folder of links (section 3)
export AIETOOLS_ROOT=~/Projects/mlir-aie-main/aietools

# XRT (NPU runtime + headers for the test hosts)
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1

# Large NPU buffers need locked memory
ulimit -l 16777216
```

Then, in each new shell: `source ~/setup.sh`. Do not pipe or redirect the
`source` line: a subshell would lose the settings. Nothing else is needed: no
`VITIS`, no license file, no `PEANO_INSTALL_DIR`.

## 5. Check that it works

```bash
source ~/setup.sh
which aiecc                         # .../mlir-aie-main/venv/bin/aiecc
aiecc --version                     # git SHA: d3a178647e8
$AIETOOLS_ROOT/lnx64.o/tools/peano/bin/clang++ --version   # ... llvm-aie 1ebbbcbd...
python3 -c "import aie; print(aie.__file__)"

cd std_ops
make -C mvm test PKG=mvm            # build + test on the NPU: every line PASS
```

To check all packages: build 4 at a time (8 compile threads at most), then
test one at a time:

```bash
cd std_ops
OPS=$(make -s --no-print-directory --eval='list_ops: ; @echo ${OPS}' list_ops)
echo $OPS | tr ' ' '\n' | xargs -P 4 -I{} sh -c 'make -C $(bash tools/op_dir.sh {}) cached_package PKG={} AIECC_J=2'
for p in $OPS; do make -C $(bash tools/op_dir.sh $p) test PKG=$p || echo "FAILED $p"; done
```

## 6. Rules of the new mlir-aie

The public mlir-aie checks more than the old internal fork. The code already
follows these rules (commit `8e7b4d691` and later). Keep them when you write a
new design.

**1. Never give a packet flow the packet id of a task-complete token.**
When a column finishes, its shim sends a task-complete token (TCT) to the
microcontroller. The token's packet id is the shim's `controller_id`: in our
designs the column number, ids **0, 1, 2** (`common/placed.py`,
`mvm/iron/mvm_design.py`). mlir-aie stops the build if any other packet flow
uses one of these ids:

```
error: 'aie.tile' op has controller_id 0, which another packet flow uses:
its task-complete tokens would follow that flow
```

Ids in use now: 0-2 tokens; 25 launch answers
(`aie4-launchlib/launchlib/iron/launch_plan.py`, `ANSWER_ROUTES`); 26, 27,
29-31 launch requests (16 too, in `moe_gather` / `moe_combine`); `mvm` data
3, 4, 5, 7, 15; other data flows 8-11, 17 (survey of 2026-12-08: check yours).
Check one design without a full build:

```bash
aie-opt --aie-assign-task-complete-token-routes <design>.mlir -o /dev/null
```

**2. aiecc writes no CDO for AIE4.** The CDO is the list of register writes that
sets up the array (switches, DMAs, locks). The launch library needs it: it
sends it to the array as control packets. `std_ops/makefiles/op.mk` makes it
after aiecc:

```bash
aie-translate --aie-generate-cdo --work-dir-path=project/cdo_main project/physical_with_elfs.mlir
```

`physical_with_elfs.mlir` is an intermediate of `aiecc --dump-intermediates`.
`--get-cdo` / `--get-xclbin` are errors on AIE4; use `--get-full-elf`.

**3. A runtime sequence must wait for every token it starts.** Every shim S2MM
transfer of an aiecc runtime sequence sends a token. mlir-aie stops a sequence
that ends with a token no `npu_dma_wait` takes ("ends with N task-completion
tokens no await consumes"). Wait once per transfer (`gdn_decode`). Only the
trace hosts run these sequences; the tests and the engine use `host/<op>_seq.hpp`.

**4. The CDO can set an MM2S channel's packet type.** mlir-aie writes the packet
type of an MM2S channel that sends packets (a masked write of the channel
control register). Our designs use type 0, the reset value. The launch
library's CDO loader (`launch/formats/package.hpp`) accepts a zero masked write
there and stops on any other value.

**5. No chess macros, no ADF.** The public Peano does not define the chess
macros (`chess_memory_fence()`, `chess_storage(...)`, ...): do not use them. The
public `aie_api` includes `adf.h` (Vitis only) unless `__AIE_API_AIE_ADF_HPP__`
is defined; `std_ops/makefiles/common.mk` defines it. No kernel here uses `adf::`.

Other notes:
- The `aie` package is in `venv/lib/python3.*/site-packages/mlir_aie/python/aie`,
  not in `bin/../python/aie` as in a source build.
- The device name of AIE4 is `npu3` (`AIEDevice.npu3`).

## 7. Status (2026-12-10)

mlir-aie `d3a1786` + Peano `1ebbbcbd`, std_ops at `21e0ae273`: all 51 packages
build. NPU test: all 51 pass. 49 passed in the full run; `vision_attn` and `mm`
(its `test_vision` chain) hung on the first `vision_attn_row` call until the
host fix in `vision_attn_seq.hpp` (an S2MM BD was pushed twice), then passed.
shdu's run of `8e7b4d691` with mlir-aie `44b0d81d8c3` + Peano `1ebbbcbd`: all 41
packages of that time passed.

## 8. Troubleshooting

| You see | Cause and fix |
|---|---|
| `no aiecc on PATH (source ~/setup.sh)` | the venv is not active in this shell: `source ~/setup.sh` |
| `set AIETOOLS_ROOT (the aietools of AIE4, with Peano)` | `source ~/setup.sh`; check the links of section 3 |
| `controller_id N, which another packet flow uses` | a packet flow uses a token id 0..2: pick a free id (rule 1) |
| `ends with N task-completion tokens no await consumes` | add one `npu_dma_wait` per S2MM transfer of that channel (rule 3) |
| `make_package: missing .../cdo_main/main_aie_cdo_init.bin` | `aiecc` ran without `--dump-intermediates`, so there is no `physical_with_elfs.mlir` (rule 2) |
| `has no xclbin, PDI, CDO or instruction stream on AIE4` | `--get-cdo` / `--get-xclbin` on an AIE4 design: use `--get-full-elf` |
| `write at 0x... is of class dma_ctrl, not expected in an init CDO` | a launchlib older than `8e7b4d691` (rule 4) |
| `use of undeclared identifier 'chess_...'` | a chess macro: remove it (rule 5) |
| `'adf.h' file not found` | a kernel compiled without `-D__AIE_API_AIE_ADF_HPP__` (rule 5) |
| a test hangs | power mode: `xrt-smi examine -r platform`; see the NPU notes before you change it |
