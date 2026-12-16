#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the embedding_gemma2 pass (see
# ../../../FLM_DLL/detail/embedding_gemma2_npu/eg2_launch.hpp): the acc16 matmul (Embedding_Gemma2/mm_eg2,
# MODEL_TYPE TEXT_W16_GEGLU) and the bidirectional sliding-window attention (Embedding_Gemma2/attention_sliding_chunked)
# built as aie2p-launchlib packages, with the global attention (Embedding_Gemma2/attention_global_mqa) and the vision
# tower's attention (VisionAttention/hostAttention_whoel_array, MODEL_TYPE GEMMA4_E4B-VISION-ATTENTION), and from them
# the warm switches between mm and each attention, packed into one file, eg2.switches.
#
#   build.sh <out dir>        out/: eg2.switches, eg2_switches_base.xclbin (the mm build's xclbin)
#
# Each app is built from a copy of its unit (the unit's `make kernel`, its iron/ design with the unit's IRON_ARGS,
# aiecc with the unit's bitstream.mk flags) plus --aie-generate-txn, so the units' own build trees are left alone; the
# toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md). The switches load the
# mm app cold (cold_mm), so the engine's base hardware context only has to be an xclbin with the same partition.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
MM_UNIT=Embedding_Gemma2/mm_eg2

# build_one APP UNIT IRON_SCRIPT EXTRA_AIECC_FLAGS MAKE_VARS [IRON_ARGS...]
build_one() {
    local app=$1 src=$X/$2 script=$3 extra=${4:-} vars=${5:-}
    shift 5
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($src) $vars"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make kernel $vars)
    mkdir -p "$out"
    python3 "$unit/iron/$script" "$@" > "$out/design.mlir"
    cp "$unit"/build/*/kernel/*.o "$out/" 2>/dev/null || cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    # aiecc names the ELFs main_core_C_R.elf; make_package.py wants core_C_R.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

# build_vattn: the vision attention unit's MODEL_TYPE GEMMA4_E4B-VISION-ATTENTION build (its Makefile's IRON_ARGS);
# the unit shares VisionAttention/makefiles and VisionAttention/kernel, and only the kernel it links is compiled
build_vattn() {
    local unit=$WORK/src_vattn out=$WORK/vattn k=attention/attention_8_8_8/attention_32_512_32_32_mm_8_8_8_DH_64_LOW_PRECISION
    echo "== vattn ($X/VisionAttention/hostAttention_whoel_array) GEMMA4_E4B-VISION-ATTENTION"
    mkdir -p "$unit" "$out"
    (cd "$X/VisionAttention" && tar cf - --exclude=build --exclude='*.exe' --exclude='*.log' makefiles kernel hostAttention_whoel_array) |
        (cd "$unit" && tar xf -)
    # the unit's kernel rule is ${HOME_DIR}/build/kernel/%.o with HOME_DIR = <the unit's real path>/..
    local host=$(cd "$unit/hostAttention_whoel_array" && pwd -P)
    (cd "$host" && make "$host/../build/kernel/$k.o" MODEL_TYPE=GEMMA4_E4B-VISION-ATTENTION)
    python3 "$unit/hostAttention_whoel_array/iron/attention_bf16_aie.py" npu2 8 8 8 64 32 512 32 32 16 4096 4096 8 4 2 1 1 \
        > "$out/design.mlir"
    cp "$unit/build/kernel/$k.o" "$out/"
    (cd "$out" && aiecc.py $FLAGS --aie-generate-xclbin --xclbin-name=vattn.xclbin \
        --aie-generate-txn --txn-name=vattn_txn.mlir design.mlir)
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm $MM_UNIT dequant_mm_aie.py "--alloc-scheme=basic-sequential" MODEL_TYPE=TEXT_W16_GEGLU TEXT_W16
# the engine writes the acc16 matmul's RTPs at fixed addresses (the unit's own bitstream rule checks the same)
python3 "$X/$MM_UNIT/check_rtp.py" "$WORK/mm"
python3 "$X/$MM_UNIT/check_y_out.py" "$WORK/mm"
build_one attn Embedding_Gemma2/attention_sliding_chunked attn_aie.py "" ""
build_one gattn Embedding_Gemma2/attention_global_mqa attn_aie.py "" ""
build_vattn

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn" gattn="$WORK/gattn" \
    vattn="$WORK/vattn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (eg2_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn,gattn,vattn \
    --pairs mm:attn,attn:mm,mm:gattn,gattn:mm,mm:vattn,vattn:mm --file eg2.switches

# The base xclbin the switches were built against (the engine's mm context is this unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/eg2_switches_base.xclbin"
ls -l "$OUT"
