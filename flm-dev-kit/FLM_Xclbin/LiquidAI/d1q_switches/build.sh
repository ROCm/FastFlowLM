#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the d1 prompt pass on the LFM2 backbone (d1-3B; see
# ../../../FLM_DLL/detail/lfm3_npu/d1_lfm2.cpp): the Q4_K prompt matmul (dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE
# TEXT), the bfp16-tile one (the same unit, MODEL_TYPE TEXT_W16) and the tree-mask attention (LiquidAI/d1_set_attention)
# built as aie2p-launchlib packages, and from them the warm switches mmq -> mm16, mm16 -> mmq, mmq -> attn and
# attn -> mmq, packed into one file, d1q.switches.
#
#   build.sh <out dir>        out/: d1q.switches, mmq.xclbin, mm16.xclbin, attn.xclbin
#
# As ../d1_switches/build.sh: each app is built from a copy of its unit plus --aie-generate-txn, so the units' own
# build trees are left alone; the toolchain is the one on PATH. The switches load the mmq app cold (cold_mmq), so
# the engine's base hardware context only has to be an xclbin with the same partition.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
MM_UNIT=dequant_mm_bfp16_acc16_512x1024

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

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mmq $MM_UNIT dequant_mm_aie.py "--alloc-scheme=basic-sequential" MODEL_TYPE=TEXT TEXT
build_one mm16 $MM_UNIT dequant_mm_aie.py "--alloc-scheme=basic-sequential" MODEL_TYPE=TEXT_W16 TEXT_W16
# the engine writes the acc16 matmuls' RTPs at fixed addresses (the unit's own bitstream rule checks the same)
python3 "$X/$MM_UNIT/check_rtp.py" "$WORK/mmq"
python3 "$X/$MM_UNIT/check_rtp.py" "$WORK/mm16"
build_one attn LiquidAI/d1_set_attention attn_aie.py "" ""

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mmq="$WORK/mmq" mm16="$WORK/mm16" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (d1_lfm2.cpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mmq,mm16,attn \
    --pairs mmq:mm16,mm16:mmq,mmq:attn,attn:mmq --file d1q.switches

# The apps as plain xclbins: the engine's hardware contexts (the switches load into the mmq one).
for a in mmq mm16 attn; do cp "$WORK/$a/$a.xclbin" "$OUT/$a.xclbin"; done
ls -l "$OUT"
