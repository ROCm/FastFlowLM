#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Qwen3.5 prefill (see ../../../FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_launch.hpp):
# the prompt matmul (dequant_mm_bfp16_rtm2_glu_512x512x512), conv1d (Qwen3_5/conv1d_prefill), gated delta net
# (Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill) and gated attention (Qwen3_5/gated_attention_prefill, and the
# bfp16 Qwen3_5/gated_attention_prefill_chunked) kernels
# built as aie2p-launchlib packages, and from them one warm switch per ordered pair (instruction stream + control
# packets), packed into one file, qwen3_5.switches.
#
#   build.sh <out dir>        out/: qwen3_5.switches, qwen3_5_switches_base.xclbin (the mm build's xclbin)
#   build.sh <out dir> acc16  the same with the matmul of dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE TEXT), for the
#                             engine's mm_acc16.xclbin: qwen3_5_acc16.switches, qwen3_5_acc16_switches_base.xclbin
#                             (unit ../prefill_switches_acc16)
#   build.sh <out dir> share  the same with its MODEL_TYPE SHARE build, for mm_acc16s.xclbin: qwen3_5_acc16s.switches,
#                             qwen3_5_acc16s_switches_base.xclbin (unit ../prefill_switches_acc16s)
#
# Each app is built from a copy of its unit (the unit's `make kernel`, its iron/ design with the unit's IRON_ARGS,
# aiecc with the unit's bitstream.mk flags) plus --get-txn, so the units' own build trees are left alone; the
# toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md). The switches load the
# mm app cold (cold_mm), so the engine's base hardware context only has to be an xclbin with the same partition.
#
# Ported to upstream Xilinx/mlir-aie. Six toolchain changes, nothing else:
#   1. aiecc.py -> aiecc                        upstream ships a C++ binary, no .py
#   2. --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#      (--xclbin-name= and --txn-name= are unchanged)
#   3. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#      The CDO is an inner step of the xclbin, host building is opt-in, Peano is the default.
#   4. --get-input-with-addresses is now needed, and the file lands beside the xclbin
#      instead of inside design.mlir.prj/. make_package.py reads it from there.
#   5. --alloc-scheme=basic-sequential is gone with no replacement. The acc16 matmul's
#      load-bearing RTPs are pinned in its own IRON design and check_rtp.py below proves it;
#      the attn and attnc designs pin theirs too (see their iron/attn_aie.py).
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
    "")    MM_UNIT=dequant_mm_bfp16_rtm2_glu_512x512x512; MM_VARS=""; MM_ARGS=(); NAME=qwen3_5 ;;
    acc16) MM_UNIT=dequant_mm_bfp16_acc16_512x1024; MM_VARS=MODEL_TYPE=TEXT; MM_ARGS=(TEXT); NAME=qwen3_5_acc16 ;;
    share) MM_UNIT=dequant_mm_bfp16_acc16_512x1024; MM_VARS=MODEL_TYPE=SHARE; MM_ARGS=(SHARE); NAME=qwen3_5_acc16s ;;
    *)    echo "unknown variant $VARIANT" >&2; exit 1 ;;
esac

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
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm   $MM_UNIT dequant_mm_aie.py "" "$MM_VARS" ${MM_ARGS[@]+"${MM_ARGS[@]}"}
# the engine writes the acc16 matmul's RTPs at fixed addresses (the unit's own bitstream rule checks the same)
if [ "$VARIANT" = acc16 ] || [ "$VARIANT" = share ]; then python3 "$X/$MM_UNIT/check_rtp.py" "$WORK/mm"; fi
build_one conv Qwen3_5/conv1d_prefill conv_aie.py "" ""
# convb: conv1d with CONV_T tokens per DMA block (the engine takes it when the switches have it, gen_seq_conv1d's
# conv_block); PREFILL_CONV_T=1 leaves it out
CONV_T=${PREFILL_CONV_T:-16}
APPS=mm,conv,gdn,gdn0,attn
PKG_APPS=()
PAIRS=mm:conv,conv:gdn,gdn:mm,mm:attn,attn:mm,conv:gdn0,gdn0:mm
# share: the mm's act 6 does conv1d in the qkv projection, then the engine switches straight into the delta net
if [ "$VARIANT" = share ]; then PAIRS=$PAIRS,mm:gdn,mm:gdn0; fi
if [ "$CONV_T" -gt 1 ]; then
    (export CONV_T; build_one convb Qwen3_5/conv1d_prefill conv_aie.py "" "CONV_T=$CONV_T")
    APPS=$APPS,convb
    PKG_APPS=(convb="$WORK/convb")
    PAIRS=$PAIRS,mm:convb,convb:gdn,convb:gdn0
fi
# The delta net twice: gdn with the chunked core (GDN_CHUNK_MODE=1, kernel/gdn_chunked.h), gdn0 with the per-token
# recurrence (the standalone GateDeltaNet_prefill.xclbin's), for QWEN35_GDN_RECURRENT=1. Same buffers and DMA.
# IRON_ARGS of hostDeltaNetPrefill/Makefile: DEVICE TRACE_SIZE L DQ DK DV rows columns MT_L CT_L heads QK_group layout
GDN_ARGS="npu2 0 2048 128 128 128 4 8 128 16 32 2 1"
# gdn takes Q and K as 8 x 8 tiles (GDN_QK_TILES, kernel/gdn_chunked.h); PREFILL_GDN_QK_TILES=0 keeps rows
GDN_QKT=${PREFILL_GDN_QK_TILES:-1}
build_one gdn  Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill GateDeltaNet_prefill_aie.py "" \
    "GDN_CHUNK_MODE=${PREFILL_GDN_MODE:-1} GDN_QK_TILES=$GDN_QKT" $GDN_ARGS --qk-tiles $GDN_QKT
build_one gdn0 Qwen3_5/gate_delta_net_prefill/hostDeltaNetPrefill GateDeltaNet_prefill_aie.py "" GDN_CHUNK_MODE=0 $GDN_ARGS
build_one attn Qwen3_5/gated_attention_prefill attn_aie.py "" ""
# attnc: the bfp16 attention of Qwen3_5/gated_attention_prefill_chunked (q / K / V^T as bfp16 tiles made by the
# engine, which takes it when the switches have it); PREFILL_ATTN_C=0 leaves it out
if [ "${PREFILL_ATTN_C:-1}" = 1 ]; then
    build_one attnc Qwen3_5/gated_attention_prefill_chunked attn_aie.py "" ""
    APPS=$APPS,attnc
    PKG_APPS+=(attnc="$WORK/attnc")
    PAIRS=$PAIRS,mm:attnc,attnc:mm
fi

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" conv="$WORK/conv" gdn="$WORK/gdn" gdn0="$WORK/gdn0" \
    attn="$WORK/attn" ${PKG_APPS[@]+"${PKG_APPS[@]}"}

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (qwen3_5vl_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps $APPS \
    --pairs $PAIRS${PREFILL_SW_EXTRA_PAIRS:+,$PREFILL_SW_EXTRA_PAIRS} \
    --file "$NAME.switches"

# The base xclbin the switches were built against (the engine's mm context is this unit's xclbin).
cp "$WORK/mm/mm.xclbin" "$OUT/${NAME}_switches_base.xclbin"
ls -l "$OUT"
