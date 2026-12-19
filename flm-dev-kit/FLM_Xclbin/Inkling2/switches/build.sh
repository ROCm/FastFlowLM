#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Inkling2 prefill (see ../../../FLM_DLL/detail/inkling2_npu/inkling2_launch.hpp):
# the prompt matmul (Inkling2/prefill_moe) and attention (Inkling2/prefill_attention) kernels built as aie2p-launchlib
# packages, and from them one warm switch per ordered pair (instruction stream + control packets), packed into one
# file, inkling2.switches.
#
#   build.sh <out dir>        out/: inkling2.switches, inkling2_switches_base.xclbin (the mm build's xclbin)
#
# Each app is built from a copy of its unit (the unit's `make kernel`, its iron/ design, aiecc with the unit's
# bitstream.mk flags) plus --get-txn, so the units' own build trees are left alone; the toolchain is the one
# on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md). The switches load the mm app cold
# (cold_mm), so the engine's base hardware context only has to be an xclbin with the same partition.
#
# Ported to upstream Xilinx/mlir-aie. Six toolchain changes, nothing else:
#   1. aiecc.py -> aiecc                        upstream ships a C++ binary, no .py
#   2. --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#      (--xclbin-name= and --txn-name= are unchanged)
#   3. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#      The CDO is an inner step of the xclbin, host building is opt-in, Peano is the default.
#   4. --get-input-with-addresses is now needed, and the file lands beside the xclbin
#      instead of inside design.mlir.prj/. make_package.py reads it from there.
#   5. --alloc-scheme=basic-sequential is gone with no replacement. The apps that need fixed
#      buffer addresses pin them in their own IRON design.
#   6. The core ELF symlink loop is gone: upstream writes elfs_main_core_C_R/elfs_main_core_C_R.elf,
#      and make_package.py now looks for that name itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$HERE/build/work
FLAGS="--no-progress --get-input-with-addresses"

# build_one APP UNIT IRON_SCRIPT EXTRA_AIECC_FLAGS
build_one() {
    local app=$1 src=$X/$2 script=$3 extra=${4:-}
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($2)"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make kernel)
    mkdir -p "$out"
    python3 "$unit/iron/$script" > "$out/design.mlir"
    cp "$unit"/build/*/kernel/*.o "$out/" 2>/dev/null || cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm   Inkling2/prefill_moe       dequant_mm_aie.py ""
build_one attn Inkling2/prefill_attention attn_aie.py

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn

# The base xclbin the switches were built against (the engine's mm context is this unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/inkling2_switches_base.xclbin"
ls -l "$OUT"
