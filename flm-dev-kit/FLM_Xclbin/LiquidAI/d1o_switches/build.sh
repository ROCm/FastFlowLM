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
#   ATTN_ROUND_EVEN  rounds fp32 -> bf16 to nearest even instead of truncating.
# They are defined in this build's copy of the kernel source only; the other models' attention builds are unchanged.
# Likewise the GEMM is the unit's GLU=1 build (act 2, SwiGLU to bfp16, and y out programmed by the host sequence); the
# unit's default build, the other models' audio_gemm.xclbin, keeps y out in the design.
#
# Each app is built from a copy of its unit (the unit's `make kernel`, its iron/ design with the unit's IRON_ARGS, aiecc
# with the unit's bitstream.mk flags) plus --aie-generate-txn, so the units' own build trees are left alone; the
# toolchain is the one on PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
ATTN_SRC=kernel/attention/attention_8_8_8/attention_32_512_32_32_mm_8_8_8_DH_64_LOW_PRECISION.cc
CT_RTP_ADDR=58112   # FLM_DLL/detail/d1o_npu/d1o_gemm_seq.hpp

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
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    # aiecc names the ELFs main_core_C_R.elf; make_package.py wants core_C_R.elf
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

# prepends the attention's compile switches to the copy's kernel source
attn_defines() {
    { printf '#define ATTN_EXP2_MCORR\n#define ATTN_ROUND_EVEN\n'; cat "$ATTN_SRC"; } > "$ATTN_SRC.new"
    mv "$ATTN_SRC.new" "$ATTN_SRC"
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm bfp16_gemm . gemm_aie.py "--alloc-scheme=basic-sequential" "" "GLU=1"
# the host sequence programs the memtile weight path and y out on descriptors / locks the design leaves free (the unit's
# own rule)
python3 "$X/bfp16_gemm/check_memtile_bds.py" "$WORK/mm" --glu
# the engine writes the core RTPs at a fixed address
grep "%rtp_" "$WORK"/mm/design.mlir.prj/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$OUT/rtp_addresses.txt"
if [ ! -s "$OUT/rtp_addresses.txt" ] || awk -v a=$CT_RTP_ADDR '$2 != a { bad = 1 } END { exit !bad }' "$OUT/rtp_addresses.txt"; then
    echo "GEMM RTPs not all at $CT_RTP_ADDR:" >&2; cat "$OUT/rtp_addresses.txt" >&2; exit 1
fi
build_one attn VisionAttention hostAttention_whoel_array attention_bf16_aie.py "" attn_defines

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (d1o_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --pairs mm:attn,attn:mm --file d1o.switches

cp "$WORK/mm/mm.xclbin" "$OUT/gemm.xclbin"
cp "$WORK/attn/attn.xclbin" "$OUT/attn.xclbin"
ls -l "$OUT"
