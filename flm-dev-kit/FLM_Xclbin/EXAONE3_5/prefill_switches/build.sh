#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the EXAONE 3.5 prefill (see ../../../FLM_DLL/detail/exaone_npu/exaone_launch.hpp):
# the matmul kernel (../prefill_mm) and the prefill attention kernel, built as aie2p-launchlib packages, and from them
# one warm switch per ordered pair (instruction stream + control packets), packed into one file, exaone.switches.
#
#   build.sh <out dir> [q4k]  out/: exaone.switches, exaone_switches_base.xclbin (the matmul build's xclbin)
# q4k (../prefill_switches_q4k): the matmul is the shared Q4_K SHARE kernel instead of the Q8_0 one.
#
# Every app is built as its own unit builds it (the unit's `make kernel`, its IRON design, aiecc with the unit's
# bitstream.mk flags) plus --aie-generate-txn, in a copy of the unit, so the units' own build trees stay as they are.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
VARIANT=${2:-}
case "$VARIANT" in
    "")  MM_UNIT=EXAONE3_5/prefill_mm            MM_ARG=SHARE_Q8_0 MM_MAKE=""                 WORK=$HERE/build/work ;;
    q4k) MM_UNIT=dequant_mm_bfp16_acc16_512x1024 MM_ARG=SHARE      MM_MAKE="MODEL_TYPE=SHARE" WORK=$(dirname "$OUT")/work ;;   # beside the output: that unit's build/
    *)   echo "unknown variant $VARIANT" >&2; exit 1 ;;
esac
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

# build_one APP UNIT IRON_SCRIPT IRON_ARG EXTRA_AIECC_FLAGS [MAKE_ARG]
build_one() {
    local app=$1 script=$3 arg=$4 extra=${5:-} make_arg=${6:-}
    local unit=$WORK/units/$app out=$WORK/$app
    echo "== $app ($2)"
    mkdir -p "$WORK/units" "$out"
    cp -r "$X/$2" "$unit"
    (cd "$unit" && rm -rf build && make kernel $make_arg)
    python3 "$unit/iron/$script" $arg > "$out/design.mlir"
    find "$unit/build" -path '*/kernel/*.o' -exec cp {} "$out/" \;
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    # aiecc names the ELFs main_core_C_R.elf; make_package.py wants core_C_R.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm   "$MM_UNIT" dequant_mm_aie.py "$MM_ARG" --alloc-scheme=basic-sequential "$MM_MAKE"
python3 "$X/$MM_UNIT/check_rtp.py" "$WORK/mm"
build_one attn EXAONE3_5/attention_prefill attn_aie.py final

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator (shared with Qwen3.5's prefill) needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$X/Qwen3_5/prefill_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --file exaone.switches

# The base xclbin the switches were built against (the engine's matmul context is this unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/exaone_switches_base.xclbin"
ls -l "$OUT"
