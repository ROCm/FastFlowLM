#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Control-packet switches for llama_npu prefill:
#   1. mm:   dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE_Q4_1)
#   2. attn: generic_prefill_attention/attention_<variant>
# Packed into llama_prefill.switches (D1SW1 format) + llama_prefill_switches_base.xclbin.
#
#   build.sh <out dir> [LLAMA_8B|LLAMA_3B|LLAMA_1B]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
MT="${2:-LLAMA_8B}"
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

case "$MT" in
    LLAMA_8B) ATTN_SUB="attention_DH_128_GQA_1_4" ;;
    LLAMA_3B) ATTN_SUB="attention_DH_128_GQA_1_3" ;;
    LLAMA_1B) ATTN_SUB="attention_DH_64_GQA_1_4" ;;
    *) echo "ERROR: unknown MODEL_TYPE=$MT (expected LLAMA_8B, LLAMA_3B, LLAMA_1B)" >&2; exit 1 ;;
esac

rm -rf "$WORK" && mkdir -p "$WORK"

# 1. mm: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE_Q4_1)
echo "== mm ($X/dequant_mm_bfp16_acc16_512x1024, SHARE_Q4_1)"
MM_SRC="$WORK/src_mm"
MM_OUT="$WORK/mm"
mkdir -p "$MM_SRC" "$MM_OUT"
(cd "$X/dequant_mm_bfp16_acc16_512x1024" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$MM_SRC" && tar xf -)
(cd "$MM_SRC" && make -j"$(nproc)" kernel MODEL_TYPE=SHARE_Q4_1)
python3 "$MM_SRC/iron/dequant_mm_aie.py" SHARE_Q4_1 > "$MM_OUT/design.mlir"
cp "$MM_SRC"/build/*/kernel/*.o "$MM_OUT/" 2>/dev/null || cp "$MM_SRC"/build/kernel/*.o "$MM_OUT/"
(cd "$MM_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="mm.xclbin" \
    --aie-generate-txn --txn-name="mm_txn.mlir" design.mlir)
for f in "$MM_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MM_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$MM_OUT"

# 2. attn: generic_prefill_attention/$ATTN_SUB
echo "== attn ($X/generic_prefill_attention/$ATTN_SUB)"
ATTN_SRC="$WORK/src_attn"
ATTN_OUT="$WORK/attn"
mkdir -p "$ATTN_SRC" "$ATTN_OUT"
(cd "$X/generic_prefill_attention/$ATTN_SUB" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$ATTN_SRC" && tar xf -)
(cd "$ATTN_SRC" && make -j"$(nproc)" kernel)
python3 "$ATTN_SRC/iron/attn_aie.py" > "$ATTN_OUT/design.mlir"
cp "$ATTN_SRC"/build/*/kernel/*.o "$ATTN_OUT/" 2>/dev/null || cp "$ATTN_SRC"/build/kernel/*.o "$ATTN_OUT/"
(cd "$ATTN_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="attn.xclbin" \
    --aie-generate-txn --txn-name="attn_txn.mlir" design.mlir)
for f in "$ATTN_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$ATTN_OUT/design.mlir.prj/${f##*/main_}"
done

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$MM_OUT" attn="$ATTN_OUT"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" \
    --apps mm,attn \
    --pairs mm:attn,attn:mm \
    --file llama_prefill.switches

cp "$MM_OUT/mm.xclbin" "$OUT/llama_prefill_switches_base.xclbin"
ls -lh "$OUT"
