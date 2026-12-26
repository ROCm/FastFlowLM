#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Gemma-4-26B-A4B decode (see ../../../FLM_DLL/detail/gemma4_moe_npu/gemma4_moe_npu.cpp):
# the decode layer (../moe_decoding) and the q8_0 lm_head (../lm_head_npu_bin) built as aie2p-launchlib packages, and
# from them cold_layer, layer_then_lm and lm_then_layer, packed into gemma4_moe_decode.switches (the Q35SW1 format of
# ../../Qwen3_5/prefill_switches/switch_files.cpp).
#
#   build.sh <out dir>        out/: gemma4_moe_decode.switches, gemma4_moe_decode_switches_base.xclbin (the layer build's xclbin)
#
# Each app is built from a copy of its unit (`make kernel`, its iron/ design with the unit's IRON_ARGS, aiecc with the
# unit's bitstream.mk flags) plus --get-txn, so the units' own build trees are left alone; the toolchain is the
# one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md). The layer is routed again here: as in
# its own unit, a routing that fails ../moe_decoding/check_routes.py is retried (ROUTE_TRIES).
#
# Ported to upstream Xilinx/mlir-aie:
#   1. aiecc.py -> aiecc, --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn.
#   2. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#   3. input_with_addresses.mlir and input_physical.mlir are written only on request
#      (--get-input-with-addresses, --get=input_physical.mlir), beside the xclbin.
#   4. The core ELF symlink loop is gone: make_package.py finds elfs_main_core_C_R/ itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$HERE/build/work
FLAGS="--no-progress --get-input-with-addresses"
ROUTE_TRIES=${ROUTE_TRIES:-5}
export ENABLE_CHESSCC=0

# build_one APP UNIT IRON_SCRIPT CHECK_ROUTES(0/1)
build_one() {
    local app=$1 src=$X/$2 script=$3 check=$4
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($src)"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make -j8 kernel)
    local args
    args=$(cd "$unit" && make -pn kernel 2>/dev/null | sed -n 's/^IRON_ARGS := //p')
    [ -n "$args" ] || { echo "no IRON_ARGS for $app" >&2; exit 1; }
    mkdir -p "$out"
    # shellcheck disable=SC2086
    (cd "$unit" && python3 "iron/$script" $args) > "$out/design.mlir"
    find "$unit/build" -name '*.o' -exec cp {} "$out/" \;
    local try
    for try in $(seq 1 "$ROUTE_TRIES"); do
        rm -rf "$out/design.mlir.prj" "$out/input_physical.mlir"
        # shellcheck disable=SC2086
        (cd "$out" && aiecc $FLAGS --get-xclbin --get=input_physical.mlir --xclbin-name="$app.xclbin" \
            --get-txn --txn-name="${app}_txn.mlir" design.mlir)
        [ "$check" = 1 ] || break
        if (cd "$out" && python3 "$unit/check_routes.py" input_physical.mlir design.mlir); then break; fi
        [ "$try" -lt "$ROUTE_TRIES" ] || { echo "check_routes: failed all $ROUTE_TRIES tries" >&2; exit 1; }
        echo "check_routes: try $try failed, routing again"
    done
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one layer Gemma4_26B_A4B/moe_decoding  layer_aie.py   1
build_one lm    Gemma4_26B_A4B/lm_head_npu_bin lm_head_aie.py 0

# The engine writes the layer's RTPs at fixed addresses (gemma4_moe_npu_sequence.hpp), and lm_then_layer restores this
# build's layer: its RTP buffers must sit where the moe_decoding unit's do (its stanza in ../../rtp_addresses.lock.txt).
grep -h "%RTP" "$WORK"/layer/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$WORK/layer_rtp.txt"
awk '/^\[xclbins-Gemma4_26B_A4B_moe_decoding\/rtp_addresses.txt\]$/ { on = 1; next } on && /^$/ { exit } on' \
    "$X/rtp_addresses.lock.txt" | sort > "$WORK/lock_rtp.txt"
[ -s "$WORK/lock_rtp.txt" ] || { echo "error: no moe_decoding stanza in rtp_addresses.lock.txt" >&2; exit 1; }
diff "$WORK/lock_rtp.txt" "$WORK/layer_rtp.txt" || { echo "error: the layer's RTP addresses differ from the lock" >&2; exit 1; }

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" layer="$WORK/layer" lm="$WORK/lm"

# The switch generator (../../Qwen3_5/prefill_switches/switch_files.cpp) needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$X/Qwen3_5/prefill_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps layer,lm --pairs layer:lm,lm:layer \
    --file gemma4_moe_decode.switches

# The base xclbin the switches were built against (the engine's layer context is the moe_decoding unit's xclbin).
cp "$WORK/layer/layer.xclbin" "$OUT/gemma4_moe_decode_switches_base.xclbin"
ls -l "$OUT"
