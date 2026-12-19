#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Inkling2 decode: the decode overlay (Inkling2/decode_layer) and the lm_head
# matrix-vector engine (Inkling2/lm_head) built as aie2p-launchlib packages, and from them the warm switches
# cold_dec, dec_then_lmh, lmh_then_dec in one file (format: ../../../FLM_DLL/detail/inkling2_npu/inkling2_launch.hpp).
#
#   build.sh <out dir>        out/: inkling2_decode.switches, decode.xclbin (the decode build the switches are for)
#   VERIFY=1 build.sh <out dir>  out/: inkling2_verify.switches, verify.xclbin (stamped USER:I2V8_CAPS = the glue's VERIFY_CAPS)
#
# As ../switches/build.sh: each app from a copy of its unit plus --get-txn, the toolchain on PATH.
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

# build_one APP UNIT IRON_SCRIPT "EXTRA_AIECC_FLAGS" [IRON_ARGS]
build_one() {
    local app=$1 src=$X/$2 script=$3 extra=${4:-} args=${5:-}
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($2)"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make kernel)
    mkdir -p "$out"
    (cd "$unit/iron" && python3 "$script" $args) > "$out/design.mlir"
    cp "$unit"/build/*/kernel/*.o "$out/" 2>/dev/null || cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

rm -rf "$WORK" && mkdir -p "$WORK"
# VERIFY=1: the 8-row verify batch: Inkling2/verify_layer (as `dec`) and Inkling2/lm_head8 (as `lmh`) -> inkling2_verify.switches
if [ "${VERIFY:-0}" = 1 ]; then
    build_one dec Inkling2/verify_layer verify_aie.py ""
    build_one lmh Inkling2/lm_head8     lm_head_aie.py "" INKLING2
else
    build_one dec Inkling2/decode_layer decode_aie.py ""
    build_one lmh Inkling2/lm_head      lm_head_aie.py "" INKLING2
fi

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" dec="$WORK/dec" lmh="$WORK/lmh"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/../switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$WORK" --apps dec,lmh
if [ "${VERIFY:-0}" = 1 ]; then
    mv "$WORK/inkling2.switches" "$OUT/inkling2_verify.switches"
    # the glue's opt-in ops (VERIFY_CAPS) as key-value metadata the host reads (inkling2_caps.hpp); UUID unchanged
    caps=$(sed -n 's/^constexpr int VERIFY_CAPS = \([0-9][0-9]*\);.*/\1/p' "$WORK/src_dec/kernel/glue.hpp")
    [ -n "$caps" ] || { echo "build.sh: no VERIFY_CAPS in verify_layer/kernel/glue.hpp" >&2; exit 1; }
    rm -f "$OUT/verify.xclbin"
    ${XCLBINUTIL:-xclbinutil} --input "$WORK/dec/dec.xclbin" --key-value "USER:I2V8_CAPS:$caps" --skip-uuid-insertion \
        --output "$OUT/verify.xclbin" --quiet
else
    mv "$WORK/inkling2.switches" "$OUT/inkling2_decode.switches"
    cp "$WORK/dec/dec.xclbin" "$OUT/decode.xclbin"
fi
ls -l "$OUT"
