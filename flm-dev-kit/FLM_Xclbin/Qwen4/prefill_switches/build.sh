#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Build the Qwen4-35B-A3B prefill control-packet switches (q4m_prefill.switches) and matched standalone xclbins:
#   - ovl    : Qwen4/prefill_overlay (built directly in op_sx state)
#   - convb  : Qwen3_5/conv1d_prefill (CONV_T=16, 8192 ch, L2 norm on Q/K)
#   - gdn    : Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill (GDN_CHUNK_MODE=1, GDN_QK_TILES=1)
#   - attnc  : Qwen3_5/gated_attention_prefill_chunked (bfp16 causal attention)
#   - moe    : Qwen4/moe_prefill (16-channel dedicated Q4_K routed MoE)
#
# Outputs in <out dir>:
#   q4m_prefill.switches
#   prefill_overlay.xclbin
#   convb.xclbin
#   gdn.xclbin
#   attn_bfp16c.xclbin
#   q4m_moe.xclbin
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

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
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

# build_ovl: Qwen4/prefill_overlay built directly in its sx state (identical core ELFs, arenas, RTPs, OP_LOCK=15,
# plus shim controller IDs and sx routes so aie2p-launchlib emits full 8-column control-packet switches).
build_ovl() {
    local src=$X/Qwen4/prefill_overlay unit=$WORK/src_ovl out=$WORK/ovl
    echo "== ovl ($src) [sx]"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make kernel)
    mkdir -p "$out"
    (cd "$unit/iron" && python3 overlay_aie.py sx > "$out/design.mlir")
    cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc.py $FLAGS --aie-generate-xclbin --xclbin-name="ovl.xclbin" \
        --aie-generate-txn --txn-name="ovl_txn.mlir" design.mlir)
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

rm -rf "$WORK" && mkdir -p "$WORK"

build_ovl
CONV_T=${PREFILL_CONV_T:-16}
(export CONV_T; build_one convb Qwen3_5/conv1d_prefill conv_aie.py "" "CONV_T=$CONV_T")
GDN_ARGS="npu2 0 2048 128 128 128 4 8 128 16 32 2 1"
GDN_QKT=${PREFILL_GDN_QK_TILES:-1}
build_one gdn Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill GateDeltaNet_prefill_aie.py "" \
    "GDN_CHUNK_MODE=${PREFILL_GDN_MODE:-1} GDN_QK_TILES=$GDN_QKT" $GDN_ARGS --qk-tiles $GDN_QKT
build_one attnc Qwen3_5/gated_attention_prefill_chunked attn_aie.py "" ""
build_one moe Qwen4/moe_prefill moe_aie.py "" ""
build_one mm8s dequant_mm_bfp16_acc16_512x1024 dequant_mm_aie.py "--alloc-scheme=basic-sequential" "MODEL_TYPE=SHARE_Q8_0" SHARE_Q8_0

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" \
    ovl="$WORK/ovl" mm8s="$WORK/mm8s" convb="$WORK/convb" gdn="$WORK/gdn" attnc="$WORK/attnc" moe="$WORK/moe"

# Build the switch blob (with ctrlpkt::check_kernel verification against TXN reference).
APPS=ovl,mm8s,convb,gdn,attnc,moe
COLD=ovl,mm8s,convb,gdn,attnc,moe
PAIRS=ovl:convb,convb:gdn,gdn:ovl,ovl:attnc,attnc:ovl,ovl:moe,moe:ovl,ovl:mm8s,mm8s:ovl,mm8s:convb,gdn:mm8s,mm8s:attnc,attnc:mm8s,mm8s:moe,moe:mm8s
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps "$APPS" --cold "$COLD" --pairs "$PAIRS" \
    --file "q4m_prefill.switches"

cp "$WORK/ovl/ovl.xclbin" "$OUT/prefill_overlay.xclbin"
cp "$WORK/mm8s/mm8s.xclbin" "$OUT/mm_acc16s_q8.xclbin"
cp "$WORK/convb/convb.xclbin" "$OUT/convb.xclbin"
cp "$WORK/gdn/gdn.xclbin" "$OUT/gdn.xclbin"
cp "$WORK/attnc/attnc.xclbin" "$OUT/attn_bfp16c.xclbin"
cp "$WORK/moe/moe.xclbin" "$OUT/q4m_moe.xclbin"
ls -l "$OUT"
