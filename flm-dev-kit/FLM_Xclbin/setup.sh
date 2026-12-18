#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Kernel build environment (Peano). Source it after setting, if the defaults do not fit:
#   MLIR_AIE_DIR       mlir-aie folder holding ironenv/ (default: ~/mlir-aie)
#   PEANO_INSTALL_DIR  the llvm-aie (Peano) to build with; see README.md for the pinned versions
#   XILINX_XRT_SETUP   XRT's setup.sh (default: /opt/xilinx/xrt/setup.sh, skipped if missing)
# Chess only (ENABLE_CHESSCC=1): AIETOOLS_ROOT=<Vitis AIE Essentials>, LM_LICENSE_FILE=<license>.
#
# Nothing to source inside the aie-build container image: its environment is
# already set up. This script is for a toolchain you installed yourself.

MLIR_AIE_DIR="${MLIR_AIE_DIR:-$HOME/mlir-aie}"

if [ -n "${AIETOOLS_ROOT:-}" ]; then
    export AIETOOLS_ROOT
    export PATH="$PATH:$AIETOOLS_ROOT/bin"
fi
if [ -n "${LM_LICENSE_FILE:-}" ]; then
    export LM_LICENSE_FILE
fi

XILINX_XRT_SETUP="${XILINX_XRT_SETUP:-/opt/xilinx/xrt/setup.sh}"
if [ -f "$XILINX_XRT_SETUP" ]; then
    source "$XILINX_XRT_SETUP"
fi

source "$MLIR_AIE_DIR/ironenv/bin/activate"

# Where the toolchain itself is. Upstream's prebuilt mlir_aie wheel puts the
# whole install tree (bin/, include/, lib/, python/aie/) in the venv, so that
# is the normal answer. An older source build put it in $MLIR_AIE_DIR/install;
# that is still honoured if it is there.
if [ -z "${MLIR_AIE_INSTALL_DIR:-}" ]; then
    if [ -d "$MLIR_AIE_DIR/install" ]; then
        MLIR_AIE_INSTALL_DIR="$MLIR_AIE_DIR/install"
    else
        flm_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null)
        MLIR_AIE_INSTALL_DIR="$flm_site/mlir_aie"
        unset flm_site
    fi
fi
if [ ! -x "$MLIR_AIE_INSTALL_DIR/bin/aiecc" ]; then
    echo "setup.sh: no aiecc in $MLIR_AIE_INSTALL_DIR/bin." >&2
    echo "          Set MLIR_AIE_INSTALL_DIR, or see README.md for the install." >&2
fi
export MLIR_AIE_INSTALL_DIR

# env_setup.sh runs /opt/xilinx/xrt/bin/xrt-smi, which fails when XRT lives in /usr; keep that from
# ending a caller that runs with set -e.
case $- in *e*) flm_setup_errexit=1; set +e ;; *) flm_setup_errexit=0 ;; esac
if [ -n "${PEANO_INSTALL_DIR:-}" ]; then
    source "$MLIR_AIE_DIR/utils/env_setup.sh" "$MLIR_AIE_INSTALL_DIR" "$PEANO_INSTALL_DIR"
else
    source "$MLIR_AIE_DIR/utils/env_setup.sh" "$MLIR_AIE_INSTALL_DIR"
fi
if [ "$flm_setup_errexit" = 1 ]; then
    set -e
fi
unset flm_setup_errexit

# env_setup.sh looks for pyxrt and, when it finds one in a distribution
# directory, PREPENDS that whole directory to PYTHONPATH. That directory also
# holds the distribution's numpy, which then shadows the venv's, and every
# "import aie.*" dies with a NumPy C-API error that names neither the script
# nor the real cause. Drop the entry; keep everything else env_setup.sh added.
if [ -n "${PYTHONPATH:-}" ]; then
    PYTHONPATH=$(printf '%s' "$PYTHONPATH" | tr ':' '\n' \
        | grep -v -x '/usr/lib/python3/dist-packages' | paste -sd: -)
    export PYTHONPATH
fi

# aiecc packages the xclbin with xclbinutil. Pin which one, so a second copy
# on PATH cannot be picked up by accident.
if [ -z "${AIE_XCLBINUTIL:-}" ] && command -v xclbinutil > /dev/null 2>&1; then
    export AIE_XCLBINUTIL="$(command -v xclbinutil)"
fi
