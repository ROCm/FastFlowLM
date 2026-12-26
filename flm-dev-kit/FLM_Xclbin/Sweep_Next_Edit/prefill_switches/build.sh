#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The prefill kernels of sweep-next-edit (../../../FLM_DLL/detail/sweep_next_edit_npu) and the control-packet
# switches between them: the bfp16 GEMM (MiniCPM_V_BF16/bfp16_mm) and a prefill attention of
# generic_prefill_attention built as aie2p-launchlib packages, and from them the warm switches mm -> attn and
# attn -> mm, packed into sne_prefill.switches.
#
#   build.sh <out dir> [attention unit]   out/: mm_bfp16.xclbin, attn.xclbin, sne_prefill.switches, rtp_addresses.txt
#
# attention unit (path under FLM_Xclbin): generic_prefill_attention/attention_DH_128_GQA_1_3 (1.5B, the default) or
# Sweep_Next_Edit/prefill_attention_d64 (0.5B, ../prefill_switches_0_5b)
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
ATTN_UNIT=${2:-generic_prefill_attention/attention_DH_128_GQA_1_3}
WORK=$(dirname "$OUT")/work
FLAGS="--no-progress --get-input-with-addresses"
CT_RTP_ADDR=58112   # FLM_DLL/detail/sweep_next_edit_npu/sweep_next_edit_mm_bfp16.hpp
# the engine writes the attention RTPs (L_begin, L_end, window_size) here: sweep_next_edit_prefill.hpp sne_mha
case "$ATTN_UNIT" in
    generic_prefill_attention/attention_DH_128_GQA_1_3) ATTN_RTP_ADDR="15360 25088 36992" ;;
    Sweep_Next_Edit/prefill_attention_d64) ATTN_RTP_ADDR="59392 12416 45184" ;;
    *) echo "no attention RTP addresses known for $ATTN_UNIT" >&2; exit 1 ;;
esac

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
    sed 's/%//g' | sort > "$OUT/rtp_addresses.txt" || true
if [ ! -s "$OUT/rtp_addresses.txt" ] || awk -v a=$CT_RTP_ADDR '$2 != a { bad = 1 } END { exit !bad }' "$OUT/rtp_addresses.txt"; then
    echo "GEMM RTPs not all at $CT_RTP_ADDR:" >&2; cat "$OUT/rtp_addresses.txt" >&2; exit 1
fi
build_one attn "$(dirname "$ATTN_UNIT")" "$(basename "$ATTN_UNIT")" attn_aie.py ""
read -r L_BEGIN L_END WINDOW <<< "$ATTN_RTP_ADDR"
printf 'L_begin_attn %s\nL_end_attn %s\nwindow_size_attn %s\n' "$L_BEGIN" "$L_END" "$WINDOW" > "$WORK/attn_rtp_expected.txt"
grep -E "%(L_begin|L_end|window_size)_attn_core_" "$WORK"/attn/input_with_addresses.mlir |
    grep "aie.buffer" | awk '{n = $1; sub(/^%/, "", n); sub(/_core_[0-9]+_[0-9]+$/, "", n); print n, $6}' |
    sort -u > "$WORK/attn_rtp_addresses.txt" || true
if ! cmp -s "$WORK/attn_rtp_expected.txt" "$WORK/attn_rtp_addresses.txt"; then
    echo "attention RTPs moved (expected | built):" >&2
    diff "$WORK/attn_rtp_expected.txt" "$WORK/attn_rtp_addresses.txt" >&2 || true
    exit 1
fi

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$WORK/mm" attn="$WORK/attn"

# The switch generator needs no NPU and no XRT. Only the switches the engine takes (sweep_next_edit_launch.hpp names).
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$X/LiquidAI/d1o_switches/switch_files.cpp" \
    -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --pairs mm:attn,attn:mm --file sne_prefill.switches

cp "$WORK/mm/mm.xclbin" "$OUT/mm_bfp16.xclbin"
cp "$WORK/attn/attn.xclbin" "$OUT/attn.xclbin"
ls -l "$OUT"
