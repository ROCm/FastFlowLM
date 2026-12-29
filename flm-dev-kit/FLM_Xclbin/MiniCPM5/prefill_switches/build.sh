#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Control-packet switches for MiniCPM5-15B-A2.5B prefill (minicpm5_prefill.switches):
#   - mm   : dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE, 30+ TFLOPS dense Q4_K GEMM)
#   - attn : Bonsai/prefill_attn (32-core bfp16 DH=128 causal GQA flash attention)
#   - moe  : MiniCPM5/moe_prefill (16-channel fused Q4_K routed MoE, zero-copy proj_weights)
#
# Outputs in <out dir>:
#   minicpm5_prefill.switches
#   mm_acc16s.xclbin
#   attn_bfp16.xclbin
#   mc5_moe.xclbin
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
NAME=minicpm5_prefill

rm -rf "$WORK" && mkdir -p "$WORK"

# 1. mm: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE)
echo "== mm ($X/dequant_mm_bfp16_acc16_512x1024, SHARE)"
MM_SRC="$WORK/src_mm"
MM_OUT="$WORK/mm"
mkdir -p "$MM_SRC" "$MM_OUT"
(cd "$X/dequant_mm_bfp16_acc16_512x1024" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$MM_SRC" && tar xf -)
(cd "$MM_SRC" && make -j"$(nproc)" kernel MODEL_TYPE=SHARE)
python3 "$MM_SRC/iron/dequant_mm_aie.py" SHARE > "$MM_OUT/design.mlir"
cp "$MM_SRC"/build/*/kernel/*.o "$MM_OUT/" 2>/dev/null || cp "$MM_SRC"/build/kernel/*.o "$MM_OUT/"
(cd "$MM_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="mm.xclbin" \
    --aie-generate-txn --txn-name="mm_txn.mlir" design.mlir)
for f in "$MM_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MM_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$MM_OUT"

# 2. attn: Bonsai/prefill_attn (32-core bfp16 DH=128 causal attention)
echo "== attn ($X/Bonsai/prefill_attn)"
ATTN_SRC="$WORK/src_attn"
ATTN_OUT="$WORK/attn"
mkdir -p "$ATTN_SRC" "$ATTN_OUT"
(cd "$X/Bonsai/prefill_attn" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$ATTN_SRC" && tar xf -)
(cd "$ATTN_SRC" && make -j"$(nproc)" kernel EXP2=native)
python3 "$ATTN_SRC/iron/attn_aie.py" > "$ATTN_OUT/design.mlir"
find "$ATTN_SRC/build" -name '*.o' -exec cp {} "$ATTN_OUT/" \;
(cd "$ATTN_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="attn.xclbin" \
    --aie-generate-txn --txn-name="attn_txn.mlir" design.mlir)
for f in "$ATTN_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$ATTN_OUT/design.mlir.prj/${f##*/main_}"
done
echo "== attn RTP addresses =="
grep -E "l_begin_mha|l_end_mha|window_size" "$ATTN_OUT/design.mlir.prj/input_with_addresses.mlir" | head -n 6 || true

# 3. moe: MiniCPM5/moe_prefill (16-channel fused Q4_K routed MoE)
echo "== moe ($X/MiniCPM5/moe_prefill)"
MOE_SRC="$WORK/src_moe"
MOE_OUT="$WORK/moe"
mkdir -p "$MOE_SRC" "$MOE_OUT"
(cd "$X/MiniCPM5/moe_prefill" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$MOE_SRC" && tar xf -)
(cd "$MOE_SRC" && make -j"$(nproc)" kernel)
(cd "$MOE_SRC/iron" && python3 moe_aie.py) > "$MOE_OUT/design.mlir"
cp "$MOE_SRC"/build/kernel/*.o "$MOE_OUT/"
(cd "$MOE_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="moe.xclbin" \
    --aie-generate-txn --txn-name="moe_txn.mlir" design.mlir)
for f in "$MOE_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MOE_OUT/design.mlir.prj/${f##*/main_}"
done

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$MM_OUT" attn="$ATTN_OUT" moe="$MOE_OUT"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" \
    --apps mm,attn,moe --pairs mm:attn,attn:mm,mm:moe,moe:mm \
    --file "$NAME.switches"

# Base xclbin required by devkit-xclbins artifact collector (not assigned in kernel_assignment.json).
cp "$WORK/mm/mm.xclbin" "$OUT/minicpm5_prefill_switches_base.xclbin"
ls -lh "$OUT"
