#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Control-packet switches for Gemma4-E4B decode:
#   layer (../decoding, MODEL_TYPE=GEMMA4_E4B_KVBFP)
#   lm    (../lm_head_npu_bin, MODEL_TYPE=GEMMA4_E4B)
# Packed into gemma4e_decode.switches (cold_layer, layer_then_lm, lm_then_layer).
#
#   build.sh <out dir>
#     out/: gemma4e_decode.switches, gemma4e_decode_switches_e4b_base.xclbin
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$HERE/build/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
export ENABLE_CHESSCC=0

build_one() {
    local app=$1 src=$X/$2 model_type=$3 script=$4
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($src MODEL_TYPE=$model_type)"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make -j8 kernel MODEL_TYPE="$model_type")
    local args
    args=$(cd "$unit" && make -pn kernel MODEL_TYPE="$model_type" 2>/dev/null | sed -n 's/^IRON_ARGS := //p')
    [ -n "$args" ] || { echo "no IRON_ARGS for $app" >&2; exit 1; }
    mkdir -p "$out"
    # shellcheck disable=SC2086
    (cd "$unit" && python3 "iron/$script" $args) > "$out/design.mlir"
    find "$unit/build" -name '*.o' -exec cp {} "$out/" \;
    rm -rf "$out/design.mlir.prj"
    # shellcheck disable=SC2086
    (cd "$out" && aiecc.py $FLAGS --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    for f in "$out"/design.mlir.prj/main_core_*.elf; do
        ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"
    done
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one layer Gemma4/decoding        GEMMA4_E4B_KVBFP layer_aie.py
build_one lm    Gemma4/lm_head_npu_bin GEMMA4_E4B       lm_head_aie.py

# Verify layer RTP buffer addresses match the locked stanza.
grep -h "%RTP" "$WORK"/layer/design.mlir.prj/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$WORK/layer_rtp.txt"
awk '/^\[xclbins-Gemma4_decoding_GEMMA4_E4B_KVBFP\/rtp_addresses.txt\]$/ { on = 1; next } on && /^$/ { exit } on' \
    "$X/rtp_addresses.lock.txt" | sort > "$WORK/lock_rtp.txt"
[ -s "$WORK/lock_rtp.txt" ] || { echo "error: no GEMMA4_E4B_KVBFP stanza in rtp_addresses.lock.txt" >&2; exit 1; }
diff "$WORK/lock_rtp.txt" "$WORK/layer_rtp.txt" || { echo "error: layer RTP addresses differ from lock" >&2; exit 1; }

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" layer="$WORK/layer" lm="$WORK/lm"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps layer,lm --pairs layer:lm,lm:layer \
    --file gemma4e_decode.switches

cp "$WORK/layer/layer.xclbin" "$OUT/gemma4e_decode_switches_e4b_base.xclbin"
ls -l "$OUT"
