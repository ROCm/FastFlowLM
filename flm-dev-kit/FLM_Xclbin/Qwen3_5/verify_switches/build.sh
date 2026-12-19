#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Qwen3.5-4B / -9B DFlash2 speculative cycle (see
# ../../../FLM_DLL/detail/qwen3_5vl_npu/verify): one hardware context runs the 8-row verify of the 32 layers, the 8-row
# lm_head and the drafter, each built as an aie2p-launchlib package:
#   gdn    the 8-row Gated DeltaNet layer   (Qwen3_8/gate_delta_net_verify, MODEL_TYPE QWEN3_5_4B)
#   attn   the 8-row gated attention layer  (Qwen3_8/gated_attention_verify, MODEL_TYPE QWEN3_5_4B, ATTN_G 1)
#   attn2  the same with ATTN_G 2 (half the KV replays, ~1.3 ms per cycle faster; opt-in QWEN35_VERIFY_ATTN_G=2: its
#          output varied run to run on some Windows machines)
#   lm8    the 8-row q4_k lm_head           (Qwen3_5/lm_head8, MODEL_TYPE QWEN3_5_4B_Q4K)
#   draft  the drafter overlay              (Qwen3_5/dflash2_layer)
# VERIFY_MODEL=9b builds the Qwen3.5-9B set instead (MODEL_TYPE QWEN3_5_9B / QWEN3_5_9B_Q4K, the drafter's attention
# with head dim 128; ../verify_switches_9b).
# and from them cold_draft plus the switches of the cycle, packed into qwen3_5_verify.switches (same format as
# ../prefill_switches).
#
#   build.sh <out dir>        out/: qwen3_5_verify.switches, verify.xclbin (the gdn build's xclbin, the context's)
#
# Each app is built from a copy of its unit (`make kernel` with the unit's variables, its iron/ design with the unit's
# IRON_ARGS, aiecc with the unit's bitstream.mk flags) plus --get-txn, so the units' own build trees are left
# alone; the toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
#
# Ported to upstream Xilinx/mlir-aie. Six toolchain changes, nothing else:
#   1. aiecc.py -> aiecc                        upstream ships a C++ binary, no .py
#   2. --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#      (--xclbin-name= and --txn-name= are unchanged)
#   3. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#      The CDO is an inner step of the xclbin, host building is opt-in, Peano is the default.
#   4. --get-input-with-addresses is now needed, and the file lands beside the xclbin
#      instead of inside design.mlir.prj/. The RTP grep below reads it from there.
#   5. --alloc-scheme=basic-sequential is gone with no replacement, so the draft app drops it.
#      Qwen3_5/dflash2_layer has no RTP guard of its own, so check it with
#      mlir-aie-eval/rtp/verify_rtp.py after the build.
#   6. The core ELF symlink loop is gone: upstream writes elfs_main_core_C_R/elfs_main_core_C_R.elf,
#      and make_package.py now looks for that name itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work   # next to the output: ../verify_switches_9b builds from this script too
FLAGS="--no-progress --get-input-with-addresses"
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
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

case ${VERIFY_MODEL:-4b} in
4b) MT=QWEN3_5_4B DRAFT_VARS="" ;;
9b) MT=QWEN3_5_9B DRAFT_VARS="ATTN_HD=128" ;;
*)  echo "error: VERIFY_MODEL must be 4b or 9b" >&2; exit 1 ;;
esac

rm -rf "$WORK" && mkdir -p "$WORK"
# The verify kernels' fast paths: the chunked delta rule (gdn), the 8-row Q4_K block (Q4K_V2) with x tiled by the core's
# DMA (Q4K_XT in the kernel, FLM_Q4K_XT=1 in the IRON design; the two go together). ~2.3 ms per GDN layer instead of ~4.2.
# (VERIFY_GDN_KX / VERIFY_ATTN_KX replace the defines, for experiments)
KX="${VERIFY_GDN_KX:--DDELTA_CHUNKED -DQ4K_V2 -DQ4K_XT}" \
build_one gdn   Qwen3_8/gate_delta_net_verify  deltanet_layer_aie.py "MODEL_TYPE=$MT L_TOKENS=8 FLM_Q4K_XT=1"
KX="${VERIFY_ATTN_KX:--DQ4K_V2 -DQ4K_XT}" \
build_one attn  Qwen3_8/gated_attention_verify layer_aie.py          "MODEL_TYPE=$MT L_TOKENS=8 ATTN_G=${VERIFY_ATTN_G:-1} ATTN_PACK=${VERIFY_ATTN_PACK:-1} FLM_Q4K_XT=1"
KX="${VERIFY_ATTN_KX:--DQ4K_V2 -DQ4K_XT}" \
build_one attn2 Qwen3_8/gated_attention_verify layer_aie.py          "MODEL_TYPE=$MT L_TOKENS=8 ATTN_G=2 ATTN_PACK=1 FLM_Q4K_XT=1"
build_one lm8   Qwen3_5/lm_head8               lm_head_aie.py        "MODEL_TYPE=${MT}_Q4K"
build_one draft Qwen3_5/dflash2_layer          verify_aie.py         "$DRAFT_VARS"

# The engine writes the attention context length to fixed RTP addresses (gated_attention_verify/makefiles/bitstream.mk):
# every switch into attn (attn2) restores that build's attention, so its RTPs must be where the engine writes them.
# (upstream may or may not print mem_bank, so the attribute list between address and sym_name is optional)
grep -hoE 'address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = "RTP_L_attn_(qk|kv)_core_[0-9_]+"' \
    "$WORK"/attn/input_with_addresses.mlir "$WORK"/attn2/input_with_addresses.mlir |
    sed -E 's/address = ([0-9]+) .*sym_name = "(RTP_L_attn_(qk|kv))_core_([0-9_]+)"/\1 \2 \4/' |
    awk '{ want = ($2 == "RTP_L_attn_qk") ? 57344 : 36864; n++ }
         $1 != want { printf "error: %s_core_%s is at %s, FLM_DLL expects %s\n", $2, $3, $1, want; bad = 1 }
         END { if (n == 0) { print "error: no attention RTP buffers found"; bad = 1 } exit bad }'

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" gdn="$WORK/gdn" attn="$WORK/attn" attn2="$WORK/attn2" lm8="$WORK/lm8" draft="$WORK/draft"

# The switch generator (../prefill_switches/switch_files.cpp) needs no NPU and no XRT. The cycle: the drafter, the 32
# verify layers (gdn x3, attn), the lm_head; a cycle starts from cold_draft (another context may have run since the last
# cycle).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/../prefill_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps gdn,attn,lm8,draft,attn2 --file qwen3_5_verify.switches \
    --cold draft --pairs gdn:attn,attn:gdn,attn:lm8,lm8:gdn,draft:gdn,gdn:attn2,attn2:gdn,attn2:lm8

# The xclbin the switches were built against (the engine's verify context is this unit's gdn xclbin).
cp "$WORK/gdn/gdn.xclbin" "$OUT/verify.xclbin"
ls -l "$OUT"
