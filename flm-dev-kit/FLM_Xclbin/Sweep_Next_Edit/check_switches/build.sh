#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The decode layer of sweep-next-edit (../decoding) and the 9-row check layer (../check_decoding, DESIGN=check_layer,
# CL_KV_SPLIT=1) built as one aie2p-launchlib package, and the control-packet switches between them: the check pass
# runs as a guest of the decode hardware context (S11 C2f, not for PR yet).
#
#   build.sh <out dir> <SWEEP_NEXT_EDIT_1_5B|SWEEP_NEXT_EDIT_0_5B>
#   out/: layer.xclbin (the engine's decode xclbin: the switches restore this build), sne_check.switches (cold_layer,
#         layer_then_check, check_then_layer), rtp_addresses.txt (decode layer), check_rtp_addresses.txt (check layer);
#   <out dir>/../work: the aiecc projects, the package and check_layer.xclbin
#
# Each app is built from a copy of its unit (the unit's make for the kernels and the IRON design, aiecc with the unit's
# flags) plus --aie-generate-txn, so the units' own build trees are left alone. Peano only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
M=$2
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
export ENABLE_CHESSCC=0
# RTP addresses the engine writes (sweep_next_edit_model_def.hpp): decode rms, proj, qk, kv; check qk, proj
case "$M" in
    SWEEP_NEXT_EDIT_1_5B) RTP_WANT="52224 49664 5120 33536"; CHECK_RTP_WANT="10240 37376" ;;
    SWEEP_NEXT_EDIT_0_5B) RTP_WANT="51200 49664 3072 33280"; CHECK_RTP_WANT="7168 37376" ;;
    *) echo "unknown model $M" >&2; exit 1 ;;
esac

# build_one APP UNIT DESIGN "MAKE_VARS"
build_one() {
    local app=$1 src=$X/Sweep_Next_Edit/$2 design=$3 vars=$4
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($src, $vars)"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' --exclude=__pycache__ .) | (cd "$unit" && tar xf -)
    # shellcheck disable=SC2086
    (cd "$unit" && make -j"$(nproc)" kernel $vars)
    # shellcheck disable=SC2086
    local mt
    mt=$(cd "$unit" && make -s --no-print-directory $vars --eval 'print-mt: ; @echo $(MODEL_TYPE)' print-mt)
    # shellcheck disable=SC2086
    (cd "$unit" && make $vars "build/$mt/mlir/$design.mlir")
    mkdir -p "$out"
    cp "$unit/build/$mt/mlir/$design.mlir" "$out/design.mlir"
    find "$unit/build/$mt" -name '*.o' -exec cp {} "$out/" \;
    (cd "$out" && aiecc.py $FLAGS --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    "$X/Sweep_Next_Edit/decoding/makefiles/check_peano_stack.sh" "$out"/design.mlir.prj/*.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one layer decoding layer "MODEL_TYPE=$M"
build_one check check_decoding check_layer "DESIGN=check_layer MODEL=$M CL_KV_SPLIT=1"

# check_then_layer restores this layer build: its RTPs must sit where the engine writes them (sweep_next_edit_model_def.hpp)
read -r W_RMS W_PROJ W_QK W_KV <<< "$RTP_WANT"
grep "%RTP" "$WORK"/layer/design.mlir.prj/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' | sed 's/%//g' |
    sort > "$OUT/rtp_addresses.txt"
awk -v rms="$W_RMS" -v proj="$W_PROJ" -v qk="$W_QK" -v kv="$W_KV" '
        /^RTP_RMS/ { w = rms } /^RTP_PROJ/ { w = proj } /^RTP_L_attn_qk/ { w = qk } /^RTP_L_attn_kv/ { w = kv }
        { n++; if ($2 != w) { printf "error: %s at %s, the engine writes %s\n", $1, $2, w; bad = 1 } }
        END { if (n == 0) { print "error: no layer RTPs"; bad = 1 } exit bad }' "$OUT/rtp_addresses.txt"
grep -hoE 'address = [0-9]+ : i32.*sym_name = "[^"]+"' "$WORK"/layer/design.mlir.prj/input_with_addresses.mlir |
    sed -E 's/address = ([0-9]+).*sym_name = "([^"]+)"/\1 \2/' |
    awk '$2 != "gdl_rms_state" && $1 % 64 != 0 { printf "error: buffer %s at %s not 64-byte aligned\n", $2, $1; bad = 1 } END { exit bad }'
# the check pass's RTPs too: the engine writes them at fixed addresses (sweep_next_edit_check.hpp)
read -r W_CQK W_CPROJ <<< "$CHECK_RTP_WANT"
grep "%RTP" "$WORK"/check/design.mlir.prj/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$OUT/check_rtp_addresses.txt"
awk -v qk="$W_CQK" -v proj="$W_CPROJ" '
        /^RTP_L_cl_qk_/ { w = qk; nq++ } /^RTP_P_cl_proj_/ { w = proj; np++ }
        !/^RTP_L_cl_qk_/ && !/^RTP_P_cl_proj_/ { printf "error: unknown check RTP %s\n", $1; bad = 1; next }
        $2 != w { printf "error: %s at %s, the engine writes %s\n", $1, $2, w; bad = 1 }
        END { if (nq != 4 || np != 16) { printf "error: %d qk and %d proj check RTPs, want 4 and 16\n", nq, np; bad = 1 } exit bad }' \
    "$OUT/check_rtp_addresses.txt"

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" layer="$WORK/layer" check="$WORK/check"
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$X/LiquidAI/d1o_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps layer,check --pairs layer:check,check:layer \
    --file sne_check.switches

cp "$WORK/layer/layer.xclbin" "$OUT/layer.xclbin"
cp "$WORK/check/check.xclbin" "$WORK/check_layer.xclbin"
ls -l "$OUT"
