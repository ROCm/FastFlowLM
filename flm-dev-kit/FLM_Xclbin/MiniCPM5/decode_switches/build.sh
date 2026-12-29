#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Build MiniCPM5-15B-A2.5B decode control-packet switches (minicpm5_decode.switches)
# packing moe_layer (MiniCPM5/moe_decoding) and lm_head (MiniCPM5/lm_head_npu_bin)
# into one hw_context to eliminate the 2 hw_context switches (~5.4 ms) per decode token.
#
# Outputs in <out dir>:
#   minicpm5_decode.switches
#   moe_layer.xclbin
#   lm_head.xclbin
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
MODEL_TYPE=MINICPM5_15B_A2_5B
ROUTE_TRIES=${ROUTE_TRIES:-5}
export ENABLE_CHESSCC=0

rm -rf "$WORK" && mkdir -p "$WORK"

# 1. moe: MiniCPM5/moe_decoding
echo "== moe ($X/MiniCPM5/moe_decoding, $MODEL_TYPE)"
MOE_SRC="$WORK/src_moe"
MOE_OUT="$WORK/moe"
mkdir -p "$MOE_SRC" "$MOE_OUT"
(cd "$X/MiniCPM5/moe_decoding" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$MOE_SRC" && tar xf -)
(cd "$MOE_SRC" && make -j"$(nproc)" kernel MODEL_TYPE="$MODEL_TYPE" ENABLE_CHESSCC=0)
(cd "$MOE_SRC" && ENABLE_CHESSCC=0 python3 iron/layer_aie.py "$MODEL_TYPE" 0) > "$MOE_OUT/design.mlir"
cp "$MOE_SRC"/build/"$MODEL_TYPE"/kernels/*.o "$MOE_OUT/" 2>/dev/null || cp "$MOE_SRC"/build/"$MODEL_TYPE"/kernel/*.o "$MOE_OUT/"
(
    cd "$MOE_OUT"
    for try in $(seq 1 "$ROUTE_TRIES"); do
        rm -rf design.mlir.prj moe.xclbin moe_txn.mlir
        if aiecc.py $FLAGS --aie-generate-xclbin --xclbin-name="moe.xclbin" \
            --aie-generate-txn --txn-name="moe_txn.mlir" design.mlir &&
           python3 "$MOE_SRC/check_routes.py" design.mlir.prj/input_physical.mlir design.mlir; then
            break
        fi
        rm -rf design.mlir.prj moe.xclbin moe_txn.mlir
        if [ "$try" -eq "$ROUTE_TRIES" ]; then
            echo "moe aiecc/check_routes: failed all $ROUTE_TRIES tries" >&2
            exit 1
        fi
        echo "moe aiecc/check_routes: try $try failed, retrying"
    done
)
"$MOE_SRC/makefiles/check_peano_stack.sh" "$MOE_OUT"/design.mlir.prj/*.elf
for f in "$MOE_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MOE_OUT/design.mlir.prj/${f##*/main_}"
done

# 2. lm: MiniCPM5/lm_head_npu_bin
echo "== lm ($X/MiniCPM5/lm_head_npu_bin, $MODEL_TYPE)"
LM_SRC="$WORK/src_lm"
LM_OUT="$WORK/lm"
mkdir -p "$LM_SRC" "$LM_OUT"
(cd "$X/MiniCPM5/lm_head_npu_bin" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$LM_SRC" && tar xf -)
(cd "$LM_SRC" && make -j"$(nproc)" kernel MODEL_TYPE="$MODEL_TYPE" ENABLE_CHESSCC=0)
(cd "$LM_SRC" && python3 iron/lm_head_aie.py "$MODEL_TYPE") > "$LM_OUT/design.mlir"
cp "$LM_SRC"/build/"$MODEL_TYPE"/kernels/*.o "$LM_OUT/" 2>/dev/null || cp "$LM_SRC"/build/"$MODEL_TYPE"/kernel/*.o "$LM_OUT/"
(cd "$LM_OUT" && aiecc.py $FLAGS --aie-generate-xclbin --xclbin-name="lm.xclbin" \
    --aie-generate-txn --txn-name="lm_txn.mlir" design.mlir)
for f in "$LM_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$LM_OUT/design.mlir.prj/${f##*/main_}"
done

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" moe="$MOE_OUT" lm="$LM_OUT"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" \
    --apps moe,lm --cold moe,lm --pairs moe:lm,lm:moe --file "minicpm5_decode.switches"

# Base xclbin required by devkit-xclbins artifact collector (not assigned in kernel_assignment.json).
cp "$WORK/moe/moe.xclbin" "$OUT/minicpm5_decode_switches_base.xclbin"
ls -l "$OUT"
