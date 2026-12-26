<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
-->

# FastFlowLM xclbin projects

Every folder here with a `Makefile` builds NPU kernels (`.xclbin`): IRON Python writes the design as
MLIR, Peano compiles the per-tile C++, and `aiecc` turns both into an xclbin. Peano is the default
compiler of every folder; Chess is an option (see the end of this file).

The toolchain is **upstream** [Xilinx/mlir-aie](https://github.com/Xilinx/mlir-aie). It used to be a
fork. `UPSTREAM_PORT.md` in this folder is the how-to for porting a build unit that has not been moved
yet, and `UPSTREAM_STATUS.md` says exactly which units are done and which are not. **The migration is
not finished.** Read `UPSTREAM_STATUS.md` before assuming a folder here builds.

## The easy way: the container image

CI builds every kernel in `ghcr.io/rocm/fastflowlm/aie-build`, which already has the whole toolchain.
Nothing to install and nothing to source:

```bash
docker run --rm -it -v "$PWD/flm-dev-kit/FLM_Xclbin:/src" -w /src/Dequant_Q4_0_w128x512 \
    ghcr.io/rocm/fastflowlm/aie-build make bitstream
```

`docker/aie-build.Dockerfile` builds it. Pull it by digest wherever the output matters: once CI has
published an image built from the current `toolchain.lock`, its digest goes in a `toolchain.image` file
beside this one. There is no such file yet for the upstream toolchain, so `:latest` is all there is.
The rest of this section is for installing the same toolchain yourself.

## What you need

- x86-64 Linux, tested on Ubuntu 24.04, with Python 3.12.
- About 8 GB of free disk space. Nothing is compiled: mlir-aie is installed from a prebuilt wheel.
- To run what you build: an AMD Ryzen AI NPU (Strix, Strix Halo or Krackan) with the `amdxdna` driver
  and XRT 2.19 or newer. Building does not need the NPU.

```bash
sudo apt install build-essential git curl zstd unzip \
    python3.12 python3.12-venv \
    libboost-program-options-dev libboost-filesystem-dev
```

**Use exactly these versions.** A newer mlir-aie or Peano can build without any error and still produce
kernels that compute wrong numbers. `toolchain.lock` in this folder is the authority; this table repeats it.

| Tool | Version | Source |
|---|---|---|
| mlir-aie | commit `31a6e0cfc648ef18bd0f1a1739c55ec675978b99` (branch `main`), wheel `mlir_aie 1.5.1.dev61+g31a6e0c` | https://github.com/Xilinx/mlir-aie |
| Peano (`llvm-aie`), default | `22.0.0.2026121001+ec00ccf6` | https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly |
| Peano (`llvm-aie`), second | `22.0.0.2026090201+a36c62b9` | the same place |

**Why two Peanos.** The default is what upstream `main` pins, and it is the only one that can build
`Qwen3_5/dflash2_layer` at all. The older one is still needed by
`dequant_mm_bfp16_acc16_512x1024` for `MODEL_TYPE=TEXT` and `MODEL_TYPE=SHARE`: that core's buffers
take 63488 of the tile's 65536 bytes, leaving 2048 for the stack, and on the newer Peano the stack
needs 2304. 63488 + 2304 is more than 65536, so it is arithmetically impossible, not a tuning problem.
`toolchain.lock` writes the sum out buffer by buffer.

## One-time setup

Pick a folder for the tools; this file uses `$HOME/flm-toolchain`.

**1. Install mlir-aie** from upstream's prebuilt wheel (about a minute). Nothing is compiled: the wheel
holds the whole install tree, `aiecc` included.

```bash
export TOOLS=$HOME/flm-toolchain
mkdir -p $TOOLS && cd $TOOLS
git clone https://github.com/Xilinx/mlir-aie.git
cd mlir-aie
git checkout 31a6e0cfc648ef18bd0f1a1739c55ec675978b99

python3.12 -m venv ironenv
./utils/env_install.sh "$PWD/ironenv"
ls ironenv/lib/python3.12/site-packages/mlir_aie/bin/aiecc    # must exist
```

`env_install.sh` refuses a wheel that does not match your checkout, which is why the checkout is at the
commit above rather than at the branch tip: a wheel is published for one commit. To move to a newer one,
list https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-5, take the newest
`mlir_aie-*-cp312-*manylinux*.whl`, and read the commit out of its version
(`1.5.1.dev61+g31a6e0c` means `31a6e0c`).

**2. Install both Peanos**, each in its own folder and not in the venv (about a minute each):

```bash
$TOOLS/mlir-aie/ironenv/bin/python3 -m pip install --no-deps --target $TOOLS/peano \
    "llvm-aie==22.0.0.2026121001+ec00ccf6" \
    -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
$TOOLS/mlir-aie/ironenv/bin/python3 -m pip install --no-deps --target $TOOLS/peano-flm \
    "llvm-aie==22.0.0.2026090201+a36c62b9" \
    -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
```

**3. The NPU driver** (only to run kernels): follow AMD's [xdna-driver](https://github.com/amd/xdna-driver)
instructions or use your distribution's packages. `build_drivers.sh` in this folder is the script
mlir-aie used to ship for the same job.

## In every new shell

```bash
export MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie
export FLM_PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano-flm/llvm-aie
source flm-dev-kit/FLM_Xclbin/setup.sh
$PEANO_INSTALL_DIR/bin/clang++ --version | head -1    # clang version 22.0.0 (... ec00ccf6 ...)
```

`FLM_PEANO_INSTALL_DIR` is the older Peano, kept for the two builds that still want it. No kernel
here is built with it; every Makefile under `FLM_Xclbin` uses `PEANO_INSTALL_DIR`.

For those two builds, point `PEANO_INSTALL_DIR` at the older folder for that build only:

```bash
PEANO_INSTALL_DIR=$FLM_PEANO_INSTALL_DIR make bitstream MODEL_TYPE=SHARE
```

`setup.sh` activates the mlir-aie venv, works out where the wheel put the toolchain, and runs
mlir-aie's `utils/env_setup.sh` with **both** folders. Set `PEANO_INSTALL_DIR` before sourcing it:
without a Peano folder, `env_setup.sh` falls back to the Peano in the venv, an older version that
builds wrong kernels, and if the venv has none it pip-installs the newest nightly. `env_setup.sh` may
print `/opt/xilinx/xrt/bin/xrt-smi: No such file or directory` when XRT lives in `/usr`; that is
harmless.

One more thing `setup.sh` does for you, worth knowing because it is hard to diagnose cold:
`env_setup.sh` hunts for `pyxrt` and, if it finds one in `/usr/lib/python3/dist-packages`, prepends
that whole directory to `PYTHONPATH`. The directory also holds the distribution's older numpy, which
then shadows the venv's, and every `import aie.*` fails with a NumPy C-API error that names neither
the script nor the real cause. `setup.sh` removes that one entry afterwards. If you source
`env_setup.sh` directly, do the same.

## Build a kernel

```bash
cd flm-dev-kit/FLM_Xclbin/Dequant_Q4_0_w128x512
make bitstream          # -> build/xclbins/dequant.xclbin
```

Folders that build one kernel per model take the model on the command line, for example
`make bitstream MODEL_TYPE=LLAMA_3_2_1B` in `generic_decoding_layer` (the `Makefile`'s `MODEL_TYPE ?=` is
only the default; `kernel_assignment.md` names the type each model needs). The xclbin lands in a `xclbins/` folder under `build/`
(`find build -path '*xclbins*' -name '*.xclbin'`), often with an `rtp_addresses.txt` next to it.

**Check the RTP addresses.** After a build, run `tools/rtp/verify_rtp.py`. An engine writes run-time
parameters to addresses compiled into it, and nothing checks that the kernel's buffers are still
there, so a moved buffer gives wrong answers with no error. `tools/rtp/README.md` explains it.

Useful targets: `make kernel` (only the per-tile C++, a fast way to find compile errors), `make link`
(only the IRON Python), `make clean_all` or `make clean` (what the build made). Not every folder defines
`link` and `clean_all`; check its `Makefile`, or delete its `build/` folder.

**Which folders a model needs:** `kernel_assignment.md` lists every model's xclbins and the build that
makes each one. A build name like `xclbins-Hy_MT2_1.8B_decoding` is the folder path with `/` written as
`_` (here `Hy_MT2_1.8B/decoding`); a trailing model type, as in
`xclbins-generic_decoding_layer_LLAMA_3_2_1B`, is the `MODEL_TYPE` to pass.

## Optional: Chess

`make ... ENABLE_CHESSCC=1` builds a folder with Chess (`xchesscc`) instead of Peano. It needs Vitis AIE
Essentials and an AI Engine license: set `AIETOOLS_ROOT=<Vitis AIE Essentials folder>` and
`LM_LICENSE_FILE=<license file>` before sourcing `setup.sh`, or put `xchesscc` on `PATH`. Clean the
folder (`make clean_all`, or delete `build/`) when switching between the two compilers.

How the makefiles find Vitis (`makefiles/common.mk`): `AIETOOLS_DIR` defaults to `$AIETOOLS_ROOT`, else
to the folder above the `bin/` that holds `xchesscc`. A Peano build never reads it. The Chess flags
(`CHESSCCWRAP*_FLAGS`) start with `$(AIETOOLS_CHECK)`, which expands to nothing when `AIETOOLS_DIR` is
set and stops make with a clear message when it is not. Because make expands those flags only inside
the Chess recipes, the check fires only for `ENABLE_CHESSCC=1`. That works even in folders whose
`Makefile` sets `ENABLE_CHESSCC` after including `common.mk`, where a plain `ifeq` on it would not.
