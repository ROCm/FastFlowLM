#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The kernels of d1-omni-600M (../../../FLM_DLL/detail/d1o_npu/) and the control-packet switches between them: the
# bfp16 GEMM (bfp16_gemm) and the whole-array attention (VisionAttention/hostAttention_whoel_array, DH 64, 16 heads) built
# as aie2p-launchlib packages, and from them the warm switches mm -> attn and attn -> mm, packed into d1o.switches.
#
#   build.sh <out dir>        out/: gemm.xclbin, attn.xclbin, d1o.switches, rtp_addresses.txt (the GEMM's)
#
# The engine's gemm.xclbin and attn.xclbin are these same two builds, so the switches always match the kernels they
# switch between (kernel builds are not byte-reproducible, and nothing checks a mismatch at run time).
#
# The attention is the shared kernel with two compile switches on (VisionAttention/kernel/attention):
#   ATTN_EXP2_MCORR  corrects aie::exp2 (linear between integers, up to 6% high) and the bf16 log2e;
#   ATTN_ROUND_EVEN  rounds fp32 -> bf16 to nearest even instead of truncating;
# and its online softmax from d1o_softmax.h (log2 units, a pipelined P loop: about 20% faster). attn_prep.py makes
# these changes in this build's copy of the unit only; the other models' attention builds are unchanged.
# Likewise the GEMM is the unit's GLU=1 build (act 2, SwiGLU to bfp16, and y out programmed by the host sequence); the
# unit's default build, the other models' audio_gemm.xclbin, keeps y out in the design.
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
#      instead of inside design.mlir.prj/, so the RTP grep below reads it from there.
#   5. --alloc-scheme=basic-sequential is gone with no replacement. The GEMM pins its own
#      RTP in iron/gemm_tile.py (core_layout: 60160 for the GLU build), and the check
#      below still proves it.
#   6. The core ELF symlink loop is gone: upstream writes elfs_main_core_C_R/elfs_main_core_C_R.elf,
#      and make_package.py now looks for that name itself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--no-progress --get-input-with-addresses"
CT_RTP_ADDR=60160   # FLM_DLL/detail/d1o_npu/d1o_gemm_seq.hpp
ATTN_RTP_ADDR=6144  # FLM_DLL/detail/d1o_npu/d1o_attn.cpp:32

# build_one APP COPY_ROOT UNIT_SUBDIR IRON_SCRIPT EXTRA_AIECC_FLAGS [PREP] [MAKE_VARS]
#   COPY_ROOT is copied whole (VisionAttention units include ../makefiles and ../kernel); PREP runs in the copy first;
#   MAKE_VARS go to the unit's make (its kernel flags and IRON_ARGS)
build_one() {
    local app=$1 root=$X/$2 sub=$3 script=$4 extra=${5:-} prep=${6:-} vars=${7:-}
    local copy=$WORK/src_$app out=$WORK/$app
    echo "== $app ($root/$sub)"
    mkdir -p "$copy"
    (cd "$root" && tar cf - --exclude='./build' --exclude='./*/build' --exclude='*.exe' --exclude='*.log' .) |
        (cd "$copy" && tar xf -)
    [ -z "$prep" ] || (cd "$copy" && $prep)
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

# the d1-omni-600M changes to the copy of the attention unit
attn_prep() {
    python3 "$HERE/attn_prep.py" .
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm bfp16_gemm . gemm_aie.py "" "" "GLU=1"
# the host sequence programs the memtile weight path and y out on descriptors / locks the design leaves free (the unit's
# own rule)
python3 "$X/bfp16_gemm/check_memtile_bds.py" "$WORK/mm" --glu
# the engine writes the core RTPs at a fixed address
grep "%rtp_" "$WORK"/mm/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$OUT/rtp_addresses.txt"
if [ ! -s "$OUT/rtp_addresses.txt" ] || awk -v a=$CT_RTP_ADDR '$2 != a { bad = 1 } END { exit !bad }' "$OUT/rtp_addresses.txt"; then
    echo "GEMM RTPs not all at $CT_RTP_ADDR:" >&2; cat "$OUT/rtp_addresses.txt" >&2; exit 1
fi
build_one attn VisionAttention hostAttention_whoel_array attention_bf16_aie.py "" attn_prep \
    "LQ_PER_CT=64 LK_PER_CT=64 LQ_internal=64 lk_lv_internal=64 CU_MODE=3"
# The attention's RTP is not pinned: it sits directly above the stack, which attn_prep.py
# sizes for that reason. Nothing else checks it, and upstream mlir-aie places buffers with
# its own search, so say so out loud rather than ship a silently moved RTP.
grep -hoE 'address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = "rtp_config_buffer_[0-9_]+"' \
    "$WORK"/attn/input_with_addresses.mlir |
    sed -E 's/address = ([0-9]+) .*sym_name = "([^"]*)"/\1 \2/' |
    awk -v want=$ATTN_RTP_ADDR '{ n++ } $1 != want { printf "error: %s is at %s, FLM_DLL expects %s\n", $2, $1, want; bad = 1 }
         END { if (n == 0) { print "error: no rtp_config_buffer found"; exit 1 } exit bad ? 1 : 0 }'

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (d1o_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --pairs mm:attn,attn:mm --file d1o.switches

cp "$WORK/mm/mm.xclbin" "$OUT/gemm.xclbin"
cp "$WORK/attn/attn.xclbin" "$OUT/attn.xclbin"
ls -l "$OUT"
