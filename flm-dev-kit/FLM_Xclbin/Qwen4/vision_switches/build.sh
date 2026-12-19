#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The vision tower kernels of qwen4:35b-a3b (../../../FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_image.cpp) and the
# control-packet switches between them: the bfp16 GEMM (bfp16_gemm, GLU=1 GELUX=1) and the vision attention
# (Qwen4/vision_attention, head dim 72) built as aie2p-launchlib packages, and from them the warm switches mm -> attn
# and attn -> mm, packed into q4m_vis.switches.
#
#   build.sh <out dir>        out/: vision_gemm.xclbin, vision_attn2.xclbin, q4m_vis.switches, rtp_addresses.txt
#
# The engine's vision_gemm.xclbin and vision_attn2.xclbin are these same two builds, so the switches always match the
# kernels they switch between (kernel builds are not byte-reproducible, and nothing checks a mismatch at run time).
#
# Each app is built from a copy of its unit (the unit's `make kernel`, its iron/ design with the unit's IRON_ARGS, aiecc
# with the unit's bitstream.mk flags) plus --get-txn, so the units' own build trees are left alone; the
# toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
#
# Ported to upstream Xilinx/mlir-aie. Six toolchain changes, nothing else:
#   1. aiecc.py -> aiecc                        upstream ships a C++ binary, no .py
#   2. --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#      (--xclbin-name= and --txn-name= are unchanged)
#   3. --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge are gone.
#      The CDO is an inner step of the xclbin, host building is opt-in, Peano is the default.
#   4. --get-input-with-addresses is now needed, and the file lands beside the xclbin
#      instead of inside design.mlir.prj/, so the RTP greps below read it from there.
#   5. --alloc-scheme=basic-sequential is gone with no replacement. The GEMM pins its own
#      RTP in iron/gemm_tile.py (core_layout: 60160 for the GLU build), the attention pins
#      its three in Qwen4/vision_attention/iron/attn_aie.py, and the checks below prove both.
#   6. The core ELF symlink loop is gone: upstream writes elfs_main_core_C_R/elfs_main_core_C_R.elf,
#      and make_package.py now looks for that name itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--no-progress --get-input-with-addresses"
CT_RTP_ADDR=60160   # FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_vision_gemm_seq.hpp
# FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_vision_attn2.hpp:26-28 (kv_blocks, rounds, l_valid)
ATTN_RTP_ADDRS="L_begin_attn_core=64192 L_chunks_attn_core=64224 window_size_attn_core=64256"

# build_one APP COPY_ROOT UNIT_SUBDIR IRON_SCRIPT EXTRA_AIECC_FLAGS [MAKE_VARS]
#   COPY_ROOT is copied whole; MAKE_VARS go to the unit's make (its kernel flags and IRON_ARGS)
build_one() {
    local app=$1 root=$X/$2 sub=$3 script=$4 extra=${5:-} vars=${6:-}
    local copy=$WORK/src_$app out=$WORK/$app
    echo "== $app ($root/$sub)"
    mkdir -p "$copy"
    (cd "$root" && tar cf - --exclude='./build' --exclude='./*/build' --exclude='*.exe' --exclude='*.log' .) |
        (cd "$copy" && tar xf -)
    local unit=$copy/$sub
    # shellcheck disable=SC2086
    (cd "$unit" && make -j"$(nproc)" $vars kernel)
    # the unit's IRON_ARGS (bfp16_gemm: --glu with GLU=1)
    local args
    # shellcheck disable=SC2086
    args=$(cd "$unit" && make -pn $vars kernel 2>/dev/null | sed -n 's/^IRON_ARGS := //p')
    mkdir -p "$out"
    # shellcheck disable=SC2086
    (cd "$unit" && python3 "iron/$script" $args) > "$out/design.mlir"
    find "$copy" \( -path '*build/kernel/*' -o -path '*build/*/kernel/*' \) -name '*.o' -exec cp {} "$out/" \;
    # shellcheck disable=SC2086
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm bfp16_gemm . gemm_aie.py "" "GLU=1 GELUX=1"
# the host sequence programs the memtile weight path and y out on descriptors / locks the design leaves free (the unit's
# own rule)
python3 "$X/bfp16_gemm/check_memtile_bds.py" "$WORK/mm" --glu
# the engine writes the core RTPs at a fixed address
grep "%rtp_" "$WORK"/mm/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$OUT/rtp_addresses.txt"
if [ ! -s "$OUT/rtp_addresses.txt" ] || awk -v a=$CT_RTP_ADDR '$2 != a { bad = 1 } END { exit !bad }' "$OUT/rtp_addresses.txt"; then
    echo "GEMM RTPs not all at $CT_RTP_ADDR:" >&2; cat "$OUT/rtp_addresses.txt" >&2; exit 1
fi
build_one attn Qwen4/vision_attention . attn_aie.py ""
# the engine writes the attention's three RTPs at fixed addresses too; a check that finds none fails
for pair in $ATTN_RTP_ADDRS; do
    grep -hoE 'address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = "'"${pair%=*}"'_[0-9]+_[0-9]+"' \
        "$WORK"/attn/input_with_addresses.mlir |
        sed -E 's/address = ([0-9]+) .*sym_name = "([^"]*)"/\1 \2/' |
        awk -v want="${pair#*=}" -v fam="${pair%=*}" '{ n++ } $1 != want { printf "error: %s is at %s, FLM_DLL expects %s\n", $2, $1, want; bad = 1 }
             END { if (n != 32) { printf "error: %d %s buffers found, want 32\n", n, fam; exit 1 } exit bad ? 1 : 0 }'
done

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (qwen4_moe_vision_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$X/LiquidAI/d1o_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --pairs mm:attn,attn:mm --file q4m_vis.switches

cp "$WORK/mm/mm.xclbin" "$OUT/vision_gemm.xclbin"
cp "$WORK/attn/attn.xclbin" "$OUT/vision_attn2.xclbin"
ls -l "$OUT"
