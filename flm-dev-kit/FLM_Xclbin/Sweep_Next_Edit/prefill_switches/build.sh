#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The prefill kernels of sweep-next-edit:1.5b (../../../FLM_DLL/detail/sweep_next_edit_npu) and the control-packet
# switches between them: the bfp16 GEMM (MiniCPM_V_BF16/bfp16_mm) and the prefill attention
# (generic_prefill_attention/attention_DH_128_GQA_1_3) built as aie2p-launchlib packages, and from them the warm
# switches mm -> attn and attn -> mm, packed into sne_prefill.switches.
#
#   build.sh <out dir>        out/: mm_bfp16.xclbin, attn.xclbin, sne_prefill.switches, rtp_addresses.txt
#
# The engine's mm_bfp16.xclbin and attn.xclbin are these same two builds, so the switches always match the kernels they
# switch between (kernel builds are not byte-reproducible, and nothing checks a mismatch at run time).
#
# Each app is built from a copy of its unit (the unit's `make kernel`, its iron/ design, aiecc with the unit's
# bitstream.mk flags) plus --get-txn, so the units' own build trees are left alone; the toolchain is the one on
# PATH (the aie-build image, or the environment of FLM_Xclbin/README.md).
#
# Ported to upstream Xilinx/mlir-aie:
#   1. aiecc.py -> aiecc; --aie-generate-xclbin -> --get-xclbin, --aie-generate-txn -> --get-txn
#   2. Drop --aie-generate-cdo / --no-compile-host / --no-xchesscc / --no-xbridge (defaults upstream)
#   3. Add --get-input-with-addresses (file now lands beside the xclbin, not inside design.mlir.prj/)
#   4. Drop --alloc-scheme=basic-sequential (both leaf units pin their RTP addresses explicitly)
#   5. Drop the core ELF symlink loop (make_package.py finds elfs_*/*.elf directly)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--no-progress --get-input-with-addresses"
CT_RTP_ADDR=58112        # FLM_DLL/detail/sweep_next_edit_npu/sweep_next_edit_mm_bfp16.hpp
ATTN_L_BEGIN_ADDR=15360  # FLM_DLL/detail/sweep_next_edit_npu/sweep_next_edit_prefill.hpp
ATTN_L_END_ADDR=25088
ATTN_WINDOW_ADDR=36992

# build_one APP COPY_ROOT UNIT_SUBDIR IRON_SCRIPT EXTRA_AIECC_FLAGS
build_one() {
    local app=$1 root=$X/$2 sub=$3 script=$4 extra=${5:-}
    local copy=$WORK/src_$app out=$WORK/$app
    echo "== $app ($root/$sub)"
    mkdir -p "$copy"
    (cd "$root" && tar cf - --exclude='./build' --exclude='./*/build' --exclude='*.exe' --exclude='*.log' .) |
        (cd "$copy" && tar xf -)
    local unit=$copy/$sub
    (cd "$unit" && make -j"$(nproc)" kernel)
    mkdir -p "$out"
    (cd "$unit" && python3 "iron/$script") > "$out/design.mlir"
    find "$copy" \( -path '*build/kernel/*' -o -path '*build/*/kernel/*' \) -name '*.o' -exec cp {} "$out/" \;
    # shellcheck disable=SC2086
    (cd "$out" && aiecc $FLAGS $extra --get-xclbin --xclbin-name="$app.xclbin" \
        --get-txn --txn-name="${app}_txn.mlir" design.mlir)
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one mm MiniCPM_V_BF16 bfp16_mm gemm_aie.py ""
# the host sequence programs the memtile weight path on descriptors / locks the design leaves free (the unit's own rule)
python3 "$X/MiniCPM_V_BF16/bfp16_mm/check_memtile_bds.py" "$WORK/mm"
# the engine writes the core RTPs at a fixed address
grep "%rtp_" "$WORK"/mm/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $1, $6}' |
    sed 's/%//g' | sort > "$OUT/rtp_addresses.txt"
if [ ! -s "$OUT/rtp_addresses.txt" ] || awk -v a=$CT_RTP_ADDR '$2 != a { bad = 1 } END { exit !bad }' "$OUT/rtp_addresses.txt"; then
    echo "GEMM RTPs not all at $CT_RTP_ADDR:" >&2; cat "$OUT/rtp_addresses.txt" >&2; exit 1
fi
build_one attn generic_prefill_attention attention_DH_128_GQA_1_3 attn_aie.py ""
# Verify attention RTP pins match sweep_next_edit_prefill.hpp
for spec in "L_begin_attn_core_:$ATTN_L_BEGIN_ADDR" "L_end_attn_core_:$ATTN_L_END_ADDR" "window_size_attn_core_:$ATTN_WINDOW_ADDR"; do
    prefix="${spec%%:*}"; want="${spec#*:}"
    grep -hoE "address = [0-9]+ : i32(, [a-z_]+ = [^,]+)*, sym_name = \"${prefix}[0-9_]+\"" \
        "$WORK"/attn/input_with_addresses.mlir |
        sed -E 's/address = ([0-9]+) .*sym_name = "([^"]*)"/\1 \2/' |
        awk -v want="$want" -v pfx="$prefix" '{ n++ } $1 != want { printf "error: %s is at %s, FLM_DLL expects %s\n", $2, $1, want; bad = 1 }
             END { if (n == 0) { printf "error: no %s* buffer found\n", pfx; exit 1 } exit bad ? 1 : 0 }'
done

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (sweep_next_edit_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$X/LiquidAI/d1o_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --pairs mm:attn,attn:mm --file sne_prefill.switches

cp "$WORK/mm/mm.xclbin" "$OUT/mm_bfp16.xclbin"
cp "$WORK/attn/attn.xclbin" "$OUT/attn.xclbin"
ls -l "$OUT"
