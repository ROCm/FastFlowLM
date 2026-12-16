<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# aie4-launchlib

The sources behind FastFlowLM's aie4 (npu3) engines: the launch library, the
npu_utils program model on top of it, the ops, and the engines: Qwen3.5-2B / 4B and
Qwen3.6-35B-A3B.

| Folder | What is in it |
|---|---|
| [`launchlib/`](launchlib/README.md) | The launch library: header-only C++20. It builds one control ELF at run time that loads each program into one of two PM banks and starts it, so a program switch is a `warm` kernel (~7-8 us), not a full array reload. Also its IRON side (`iron/`), tools (`make_package.py`) and host unit tests. |
| [`include/npu_utils/aie4/`](include/npu_utils/aie4/README.md) | The program model the engines use: `create_app`, runlists, `build()`. It chains the runs of a runlist on launchlib automatically (chain starts, warm calls, PM banks). |
| `include/q4nx/aie4/` | The aie4 weight layout (`model.q4nx` reader, Q4_K chunks). |
| [`std_ops/`](std_ops/README.md) | The ops the engines run (IRON designs, Peano kernels, host sequences, tests): attn_fused, attn_prefill, conv1d, dqmm, gdn_decode, gdn_prefill, mm, moe, moe_combine, moe_gather, moe_route, mvm, qk_norm_rope, rms_add, rms_gated, vision_attn. |
| [`qwen3_5vl_npu/`](qwen3_5vl_npu/README.md) | The Qwen3.5-2B and -4B engine (text + vision): one library for both sizes. |
| [`qwen3_6_moe_npu/`](qwen3_6_moe_npu/README.md) | The Qwen3.6-35B-A3B engine (MoE, text + vision). |
| [`MLIR_AIE_SETUP.md`](MLIR_AIE_SETUP.md) | The toolchain setup in full (versions, sha256, checks, troubleshooting). |
| `tools/sync_include.py` | Checks or copies `include/` into FastFlowLM's `src/include` (see below). |

The git history of these files came with them: `git log -- flm-dev-kit/aie4-launchlib`.

**Nothing compiled is in git, here or in FastFlowLM.** The op packages, the images and
the engine library are build output (`build/`, ignored). `make copy` makes the images and
puts them into this FastFlowLM checkout, and `make install` the engine library; git ignores
both there too (`.gitignore`). The packages get theirs from CI: Build and Test's
`devkit-aie4` job (`.github/workflows/devkit-aie4.yml`) builds the ops with the pinned
public toolchain, then the engine for Linux and Windows, and every XRT package build copies
them into `src/` before CMake runs. So a change here ships with the next package, with no
swap commit.

**FastFlowLM carries the same headers.** Every file under `include/` is also in
FastFlowLM's `src/include`, at the same path (`npu_utils/aie4/`, `q4nx/aie4/`,
`models/qwen3_5vl/flm/aie4/`, `models/qwen3_6_moe/flm/aie4/`). The `aie4/` folders keep them apart from the aie2p
`npu_utils` of the same file names. This folder is the source: after an edit here, run
`python tools/sync_include.py --write` (or `make headers` in an engine folder);
`python tools/sync_include.py` alone only checks and exits 1 when the two differ.

## Names

aie4 is the NPU generation, npu3 its device name in mlir-aie (`AIEDevice.npu3`) and
flm's platform id. The images folders keep their `-dev04` names for now: the engines have
them built in (`IMAGES_<size>` in `qwen3_5vl_npu/Makefile`, `kImagesName` in
`qwen3_6_moe_npu/engine_ops.hpp`). The model folders (`src/model_list.json`'s npu3 `name`)
are named after their Hugging Face repos instead. flm finds what it loads by these names:

| What | Name flm uses |
|---|---|
| engine libraries | `qwen3_5vl_npu_aie4.dll` / `libqwen3_5vl_npu_aie4.so`, `qwen3_6_moe_npu_aie4.dll` / `libqwen3_6_moe_npu_aie4.so` (in `src/lib/xrt/`) |
| images folders | `src/xclbins/images/Qwen3.5-2B-dev04/`, `Qwen3.5-4B-dev04/`, `Qwen3.6-35B-A3B-dev04/` |
| model folders | `Qwen3.5-2B-NPU3`, `Qwen3.5-4B-NPU3`, `Qwen3.6-35B-A3B-NPU3` (the FastFlowLM/<name> Hugging Face repos) |
| model_list platform | `npu3` |

## 1. Set up the toolchain (Linux)

The kernels build only on Linux, with public tools: [mlir-aie](https://github.com/Xilinx/mlir-aie)
(`aiecc`, IRON, the `aie_api` headers) and Peano ([llvm-aie](https://github.com/Xilinx/llvm-aie),
the AIE4 C++ compiler). No Vitis, no license. You need Linux x86_64 (glibc 2.35+),
Python 3.11-3.14 and XRT at `/opt/xilinx/xrt`.

```bash
# 1. One venv with the mlir-aie main nightly wheel and the Peano it pins
python3 -m venv ~/Projects/mlir-aie-main/venv
PIP=~/Projects/mlir-aie-main/venv/bin/pip
$PIP install "https://github.com/Xilinx/mlir-aie/releases/download/latest-wheels-5/mlir_aie-1.5.1.dev17%2Bgd3a1786-cp314-cp314-manylinux_2_35_x86_64.whl"
$PIP install -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly "llvm-aie==22.0.0.2026120701+1ebbbcbd"

# 2. An aietools-shaped folder of links (the makefiles find Peano and aie_api there)
SP=$(~/Projects/mlir-aie-main/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
R=~/Projects/mlir-aie-main/aietools
mkdir -p $R/lnx64.o/tools
ln -sfn $SP/llvm-aie         $R/lnx64.o/tools/peano
ln -sfn $SP/mlir_aie/include $R/include

# 3. ~/setup.sh (the engine Makefile sources it: AIE_SETUP)
cat > ~/setup.sh <<'SETUP'
source ~/Projects/mlir-aie-main/venv/bin/activate
export AIETOOLS_ROOT=~/Projects/mlir-aie-main/aietools
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
ulimit -l 16777216
SETUP

# 4. Check
source ~/setup.sh
aiecc --version                                            # git SHA: d3a178647e8
$AIETOOLS_ROOT/lnx64.o/tools/peano/bin/clang++ --version   # llvm-aie 1ebbbcbd
```

The cp314 wheel is for Python 3.14; for another version change `cp314` in its name.
The nightly releases keep only recent wheels. To move to a newer mlir-aie `main`, pick
the Peano that commit pins (`utils/peano-requirements.txt`) and test every op again.
[MLIR_AIE_SETUP.md](MLIR_AIE_SETUP.md) has the commands, the sha256 of the tested wheels
and the rules the public mlir-aie checks.

For the engine itself (host C++): g++ 13+, XRT headers, and `libq4_npu_eXpress.so` from
`../FLM_DLL/detail/q4nx`. A CPU with AVX-512.

## 2. Build and copy into FastFlowLM

```bash
cd flm-dev-kit/aie4-launchlib/qwen3_5vl_npu
make -C ../../FLM_DLL/detail/q4nx   # libq4_npu_eXpress.so, once
make copy                           # ops -> build/, then images -> FastFlowLM src/xclbins/images/
make -j8 all                        # the engine .so (against the headers of the same `make copy`)
make install                        # the .so -> FastFlowLM src/lib/xrt/
```

`make copy` copies into the FastFlowLM checkout that holds this folder (`FLM_REPO`, default
`../../..`); pass `FLM_REPO=<path>` for another one. Copy the images only into a FastFlowLM
whose flm loads the aie4 engines (`src/common/AutoModel/builtin_backends.cpp`).

| Target | What it does | Needs |
|---|---|---|
| `make copy` | builds the op packages of every config set into `../build/qwen3_5vl_npu/ops`, then copies each size's programs into `src/xclbins/images/Qwen3.5-{2B,4B}-dev04` | Linux + toolchain |
| `make all` | the engine library, `../build/lib/` | the ops folder of `make copy` |
| `make install` | `all`, then the library into `src/lib/xrt` and the images again | the ops folder |
| `make images` | the images only, from an existing ops folder | the ops folder |
| `make headers`, `make check_headers` | copy `../include` into FastFlowLM's `src/include`, or only compare them (`copy` and `install` run `headers`) | Python 3 |
| `make flm_test`, `make load_test` | the engine on the NPU (Linux) | a model folder (`MODEL_DIR`) |

`qwen3_6_moe_npu/` has the same targets (no `load_test`, no sizes): its ops go to
`../build/qwen3_6_moe_npu/ops`, its images to `src/xclbins/images/Qwen3.6-35B-A3B-dev04`.

The op headers and the images must come from the same `make copy`: a header that does
not match its programs hangs the NPU or gives NaN.

### Windows

There is no AIE toolchain on Windows. Run `make copy` on Linux, copy its
`build/qwen3_5vl_npu/ops` folder to the same place on Windows, then build the DLL with
CMake (from a Developer PowerShell, XRT under `C:\dev` as for `FLM_DLL/build.ps1`):

```powershell
cd flm-dev-kit\aie4-launchlib\qwen3_5vl_npu
cmake -S . -B ..\build\qwen3_5vl_npu\msvc -A x64
cmake --build ..\build\qwen3_5vl_npu\msvc --config Release --target flm_install
```

or with GNU make after `. C:\dev\flm-devenv.ps1`: `make install`. Put the images from
Linux into `src\xclbins\images\` (or run `make images` on Windows with the copied ops folder).

## 3. Tests

```bash
make -C launchlib test                      # launchlib host tests, no device
make -C std_ops/mvm test PKG=mvm            # one op: build + test on the NPU
make -C qwen3_5vl_npu flm_test SIZE=2b MODEL_DIR=<Qwen3.5-2B model folder>
make -C qwen3_6_moe_npu flm_test MODEL_DIR=<Qwen3.6-35B-A3B model folder>
```

## Not here

- The model folder converter for aie4 (`convert.py -p aie_next`) is not in the dev kit yet;
  get the models with `flm pull`.
- The other aie4 engines (MiniCPM-V, the MXINT8 and Q8 builds) and their ops (window_attn, ...).
- The launchlib test designs (`pm_runtime_load_singletile`, `vadd_vmul_bf16`) and the trace
  viewer (NPU_Visualization; `make trace NPU_VIZ=<its folder>`).
