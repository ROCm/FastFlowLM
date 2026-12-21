#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the muse-glimmer1.5-dflash2:30b speculative cycle (see
# ../../../FLM_DLL/detail/muse_glimmer_npu/verify): one hardware context runs the 8-row verify of the 52 layers, the
# 8-row lm_head and the drafter, each built as an aie2p-launchlib package:
#   vl     the 8-row Muse layer (attention + dense FFN)  (MuseGlimmer/verify_layer, MODEL_TYPE MUSE_GLIMMER_30B)
#   lm8    the 8-row Q4_K lm_head                        (MuseGlimmer/lm_head8, MODEL_TYPE MUSE_GLIMMER_30B_Q4K)
#   draft  the drafter overlay, head dim 128             (Qwen3_5/dflash2_layer, ATTN_HD 128)
# and from them cold_draft plus the switches of the cycle (draft -> vl x 52 -> lm8 -> draft), packed into
# muse_verify.switches (same format as ../../Qwen3_5/prefill_switches).
#
#   build.sh <out dir>        out/: muse_verify.switches, verify.xclbin (the vl build's xclbin, the context's)
#
# Each app is built from a copy of its unit (`make kernel` with the unit's variables, its iron/ design with the unit's
# IRON_ARGS, aiecc with the unit's bitstream.mk flags) plus --aie-generate-txn, so the units' own build trees are left
# alone; the toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
export ENABLE_CHESSCC=0

# [KX="-D..."] build_one APP UNIT IRON_SCRIPT "MAKE_VARS" ["EXTRA_AIECC_FLAGS"]   KX: extra kernel defines
build_one() {
    local app=$1 src=$X/$2 script=$3 vars=$4 extra=${5:-} kx=${KX:-}
    local unit=$WORK/src_$app out=$WORK/$app
    echo "== $app ($src, $vars, $kx)"
    mkdir -p "$unit"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' --exclude=__pycache__ .) | (cd "$unit" && tar xf -)
    # shellcheck disable=SC2086
    (cd "$unit" && env $vars make -j"$(nproc)" kernel KERNEL_PEANO_EXTRA="$kx")
    local args
    # shellcheck disable=SC2086
    args=$(cd "$unit" && env $vars make -pn kernel 2>/dev/null | sed -n 's/^IRON_ARGS := //p')
    mkdir -p "$out"
    # shellcheck disable=SC2086
    (cd "$unit" && env $vars python3 "iron/$script" $args) > "$out/design.mlir"
    find "$unit/build" -name '*.o' -exec cp {} "$out/" \;
    # shellcheck disable=SC2086
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    # aiecc names the ELFs main_core_C_R.elf; make_package.py wants core_C_R.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

rm -rf "$WORK" && mkdir -p "$WORK"
# The verify layer's fast Q4_K path: the 8-row block (Q4K_V2) with x tiled by the core's DMA (Q4K_XT in the kernel,
# FLM_Q4K_XT=1 in the IRON design; the two go together).
KX="-DQ4K_V2 -DQ4K_XT" \
build_one vl    MuseGlimmer/verify_layer layer_aie.py   "MODEL_TYPE=MUSE_GLIMMER_30B L_TOKENS=8 ATTN_G=1 ATTN_PACK=1 FLM_Q4K_XT=1"
build_one lm8   MuseGlimmer/lm_head8     lm_head_aie.py "MODEL_TYPE=MUSE_GLIMMER_30B_Q4K"
build_one draft Qwen3_5/dflash2_layer    verify_aie.py  "ATTN_HD=128" "--alloc-scheme=basic-sequential"

# aiecc may pair the layer's packet flows on shared arbiters differently from build to build, and some pairings
# deadlock it: insist on the pairing verify_layer validated on the NPU (its bitstream.mk checks the same).
python3 "$X/MuseGlimmer/verify_layer/makefiles/check_packet_arbiters.py" "$WORK/vl/design.mlir.prj/input_physical.mlir" \
    "$X/MuseGlimmer/verify_layer/makefiles/packet_arbiters_MUSE_GLIMMER_30B.txt"

# The engine writes the attention key counts to fixed RTP addresses (muse_verify_sequence.hpp, vl_rtp): every switch
# into vl restores that build's attention, so its RTPs must be where the engine writes them.
grep -hoE 'address = [0-9]+ : i32, mem_bank = [0-9]+ : i32, sym_name = "RTP_L_attn_(qk|kv)_core_[0-9_]+"' \
    "$WORK"/vl/design.mlir.prj/input_with_addresses.mlir |
    sed -E 's/address = ([0-9]+) .*sym_name = "(RTP_L_attn_(qk|kv))_core_([0-9_]+)"/\1 \2 \4/' |
    awk '{ want = ($2 == "RTP_L_attn_qk") ? 36864 : 34816; n++ }
         $1 != want { printf "error: %s_core_%s is at %s, FLM_DLL expects %s\n", $2, $3, $1, want; bad = 1 }
         END { if (n != 8) { printf "error: %d attention RTP buffers found, expected 8\n", n; bad = 1 } exit bad }'

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" vl="$WORK/vl" lm8="$WORK/lm8" draft="$WORK/draft"

# The switch generator (../../Qwen3_5/prefill_switches/switch_files.cpp) needs no NPU and no XRT. A cycle starts from
# cold_draft (another context may have run since the last cycle); lm8:draft serves back-to-back cycles.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps vl,lm8,draft --file muse_verify.switches \
    --cold draft --pairs draft:vl,vl:lm8,lm8:draft

# The xclbin the switches were built against (the engine's verify context is this package's vl xclbin).
cp "$WORK/vl/vl.xclbin" "$OUT/verify.xclbin"
ls -l "$OUT"
