#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Qwen3.5-4B vision encoder (see ../../../FLM_DLL/detail/qwen3_5vl_npu/
# qwen3_5vl_image.cpp): the vision matmul (MM/host7_mt_variant_bias, MODEL_TYPE QWEN3_5_4B-VISION-MM) and the vision
# attention (VisionAttention/hostAttention_whoel_array, MODEL_TYPE QWEN3_5_4B-VISION-ATTENTION) kernels built as
# aie2p-launchlib packages, and from them one warm switch per ordered pair, packed into qwen3_5_vision.switches
# (same format as ../prefill_switches).
#
#   build.sh <out dir>        out/: qwen3_5_vision.switches, qwen3_5_vision_switches_base.xclbin (the mm build's xclbin)
#   build.sh <out dir> acc16  the same with the matmul of dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE VISION), for the
#                             engine's vision_mm_acc16.xclbin: qwen3_5_vision_acc16.switches,
#                             qwen3_5_vision_acc16_switches_base.xclbin (unit ../vision_switches_acc16)
#
# Each app is built from a copy of its unit (`make kernel MODEL_TYPE=...`, its iron/ design with the unit's IRON_ARGS
# for that MODEL_TYPE, aiecc with the unit's bitstream.mk flags) plus --aie-generate-txn, so the units' own build trees
# are left alone; the toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
#
# Ported to upstream Xilinx/mlir-aie. Six toolchain changes, nothing else:
#   1. aiecc.py -> aiecc                        upstream ships a C++ binary, no .py
#   2. --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#      (--xclbin-name= and --txn-name= are unchanged)
#   3. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#      The CDO is an inner step of the xclbin, host building is opt-in, Peano is the default.
#   4. --get-input-with-addresses is now needed, and the file lands beside the xclbin
#      instead of inside design.mlir.prj/.
#   5. --alloc-scheme=basic-sequential is gone with no replacement. The acc16 matmul's two
#      load-bearing RTPs are pinned in its own IRON design, and check_rtp.py below proves it.
#   6. The core ELF symlink loop is gone: upstream writes elfs_main_core_C_R/elfs_main_core_C_R.elf,
#      and make_package.py now looks for that name itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
VARIANT=${2:-}
# beside the output, so the two variants' units build apart
WORK=$(dirname "$OUT")/work
FLAGS="--no-progress --get-input-with-addresses"
case "$VARIANT" in
    "")    MM=(MM/host7_mt_variant_bias . mm_bf16_accf32_aie.py QWEN3_5_4B-VISION-MM ""); NAME=qwen3_5_vision ;;
    acc16) MM=(dequant_mm_bfp16_acc16_512x1024 . dequant_mm_aie.py VISION "")
           NAME=qwen3_5_vision_acc16 ;;
    *)     echo "unknown variant $VARIANT" >&2; exit 1 ;;
esac

# build_one APP COPY_ROOT UNIT_SUBDIR IRON_SCRIPT MODEL_TYPE [EXTRA_AIECC_FLAGS]
#   COPY_ROOT is copied whole (VisionAttention units include ../makefiles and ../kernel)
build_one() {
    local app=$1 root=$X/$2 sub=$3 script=$4 model=$5 extra=${6:-}
    local copy=$WORK/src_$app out=$WORK/$app
    echo "== $app ($root/$sub, $model)"
    mkdir -p "$copy"
    (cd "$root" && tar cf - --exclude='./build' --exclude='./*/build' --exclude='*.exe' --exclude='*.log' .) |
        (cd "$copy" && tar xf -)
    local unit=$copy/$sub
    (cd "$unit" && make -j"$(nproc)" kernel MODEL_TYPE="$model")
    local args
    args=$(cd "$unit" && make -pn MODEL_TYPE="$model" kernel 2>/dev/null | sed -n 's/^IRON_ARGS := //p')
    [ -n "$args" ] || { echo "no IRON_ARGS for $app" >&2; exit 1; }
    mkdir -p "$out"
    # shellcheck disable=SC2086
    (cd "$unit" && python3 "iron/$script" $args) > "$out/design.mlir"
    # build/kernel/, or build/<MODEL_TYPE>/kernel/ in the units that fan out
    find "$copy" \( -path '*build/kernel/*' -o -path '*build/*/kernel/*' \) -name '*.o' -exec cp {} "$out/" \;
    # shellcheck disable=SC2086
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm   "${MM[@]}"
# the engine writes the acc16 matmul's RTPs at fixed addresses (the unit's own bitstream rule checks the same)
if [ "$VARIANT" = acc16 ]; then python3 "$X/${MM[0]}/check_rtp.py" "$WORK/mm"; fi
build_one attn VisionAttention                hostAttention_whoel_array attention_bf16_aie.py QWEN3_5_4B-VISION-ATTENTION

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator (../prefill_switches/switch_files.cpp) needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/../prefill_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --file "$NAME.switches"

# The base xclbin the switches were built against (the engine's vision mm context is this unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/${NAME}_switches_base.xclbin"
ls -l "$OUT"
