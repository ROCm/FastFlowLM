#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Muse-Glimmer-1.5 vision tower (see ../../../FLM_DLL/detail/muse_glimmer_npu/
# muse_glimmer_vision_npu.cpp): the vision matmul (dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE VISION, the engine's
# vision_mm_acc16.xclbin) and the head-dim-96 vision attention (VisionAttention/hostAttention_whoel_array, MODEL_TYPE
# MUSE_GLIMMER-VISION-ATTENTION, the engine's vision_attn.xclbin) built as aie2p-launchlib packages, and from them one
# warm switch per ordered pair, packed into muse_vision.switches (the format of ../../Qwen3_5/prefill_switches).
#
#   build.sh <out dir>   out/: muse_vision.switches, muse_vision_switches_base.xclbin (the mm build's xclbin, which
#                        nothing ships)
#
# Each app is built from a copy of its unit (`make kernel MODEL_TYPE=...`, its iron/ design with the unit's IRON_ARGS
# for that MODEL_TYPE, aiecc with the unit's bitstream.mk flags) plus --aie-generate-txn, so the units' own build trees
# are left alone; the toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
NAME=muse_vision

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
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    # aiecc names the ELFs main_core_C_R.elf; make_package.py wants core_C_R.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm   dequant_mm_bfp16_acc16_512x1024 . dequant_mm_aie.py VISION "--alloc-scheme=basic-sequential"
# the engine writes the acc16 matmul's RTPs at fixed addresses (the unit's own bitstream rule checks the same)
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$WORK/mm"
build_one attn VisionAttention hostAttention_whoel_array attention_bf16_aie.py MUSE_GLIMMER-VISION-ATTENTION

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator (../../Qwen3_5/prefill_switches/switch_files.cpp) needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --file "$NAME.switches"

# The base xclbin the switches were built against (the engine's vision mm context is the acc16 unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/${NAME}_switches_base.xclbin"
ls -l "$OUT"
