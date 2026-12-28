#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Gemma4E text prefill pass:
#   1. mm:     dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE SHARE_Q4_1)
#   2. mm_glu: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE SHARE_Q4_1_GLU, 72-row compact GeGLU act==7)
#   3. w16:    dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE TEXT_W16, pre-packed bf16 PLI projections)
#   4. swa:    Gemma4/attention_DH_256_prefill (KV4: 4 independent KV shims, one per CU)
#   5. attn:   Gemma4/attention_DH_512_prefill (KV2: 2 independent KV shims, one per CU)
# Packed into gemma4e_prefill.switches (D1SW1 format) + gemma4e_prefill_switches_base.xclbin.
#
#   build.sh <out dir>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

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

# 1b. mm_glu: identical ELF to mm, 72-row compact y_out (zero 92 KB y2_bd scratch drain)
echo "== mm_glu ($X/dequant_mm_bfp16_acc16_512x1024, SHARE_Q4_1_GLU)"
MMG_OUT="$WORK/mm_glu"
mkdir -p "$MMG_OUT"
python3 "$MM_SRC/iron/dequant_mm_aie.py" SHARE_Q4_1_GLU > "$MMG_OUT/design.mlir"
cp "$MM_SRC"/build/*/kernel/*.o "$MMG_OUT/" 2>/dev/null || cp "$MM_SRC"/build/kernel/*.o "$MMG_OUT/"
(cd "$MMG_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="mm_glu.xclbin" \
    --aie-generate-txn --txn-name="mm_glu_txn.mlir" design.mlir)
for f in "$MMG_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MMG_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$MMG_OUT"

# 2. w16: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=TEXT_W16, for BF16 PLI projections)
echo "== w16 ($X/dequant_mm_bfp16_acc16_512x1024, TEXT_W16)"
W16_SRC="$WORK/src_w16"
W16_OUT="$WORK/w16"
mkdir -p "$W16_SRC" "$W16_OUT"
(cd "$X/dequant_mm_bfp16_acc16_512x1024" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$W16_SRC" && tar xf -)
(cd "$W16_SRC" && make -j"$(nproc)" kernel MODEL_TYPE=TEXT_W16)
python3 "$W16_SRC/iron/dequant_mm_aie.py" TEXT_W16 > "$W16_OUT/design.mlir"
cp "$W16_SRC"/build/*/kernel/*.o "$W16_OUT/" 2>/dev/null || cp "$W16_SRC"/build/kernel/*.o "$W16_OUT/"
(cd "$W16_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="w16.xclbin" \
    --aie-generate-txn --txn-name="w16_txn.mlir" design.mlir)
for f in "$W16_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$W16_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$W16_OUT"

# 3. swa: Gemma4/attention_DH_256_prefill (KV4: 4 independent KV shims)
echo "== swa ($X/Gemma4/attention_DH_256_prefill, KV4)"
SWA_SRC="$WORK/src_swa"
SWA_OUT="$WORK/swa"
mkdir -p "$SWA_SRC" "$SWA_OUT"
(cd "$X/Gemma4/attention_DH_256_prefill" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$SWA_SRC" && tar xf -)
(cd "$SWA_SRC" && make -j"$(nproc)" EXTRA_KERNEL_FLAGS="-DGEMMA4_ATTN_FAST -DGEMMA4_ATTN_2H -mllvm --aie-force-postpipeliner" kernel)
python3 "$SWA_SRC/iron/attn_aie.py" KV4 > "$SWA_OUT/design.mlir"
cp "$SWA_SRC"/build/*/kernel/*.o "$SWA_OUT/" 2>/dev/null || cp "$SWA_SRC"/build/kernel/*.o "$SWA_OUT/"
(cd "$SWA_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="swa.xclbin" \
    --aie-generate-txn --txn-name="swa_txn.mlir" design.mlir)
for f in "$SWA_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$SWA_OUT/design.mlir.prj/${f##*/main_}"
done

# 4. attn: Gemma4/attention_DH_512_prefill (KV4: 4 independent KV shims, lk_mt=64, 2 heads/core = ALL 8 heads in 1 pass!)
echo "== attn ($X/Gemma4/attention_DH_512_prefill, KV4)"
ATTN_SRC="$WORK/src_attn"
ATTN_OUT="$WORK/attn"
mkdir -p "$ATTN_SRC" "$ATTN_OUT"
(cd "$X/Gemma4/attention_DH_512_prefill" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$ATTN_SRC" && tar xf -)
(cd "$ATTN_SRC" && make -j"$(nproc)" EXTRA_KERNEL_FLAGS="-DGEMMA4_ATTN_FAST -DGEMMA4_ATTN_2H -DGEMMA4_ATTN_KV4 -mllvm --aie-force-postpipeliner" kernel)
python3 "$ATTN_SRC/iron/attn_aie.py" KV4 > "$ATTN_OUT/design.mlir"
cp "$ATTN_SRC"/build/*/kernel/*.o "$ATTN_OUT/" 2>/dev/null || cp "$ATTN_SRC"/build/kernel/*.o "$ATTN_OUT/"
(cd "$ATTN_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="attn.xclbin" \
    --aie-generate-txn --txn-name="attn_txn.mlir" design.mlir)
for f in "$ATTN_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$ATTN_OUT/design.mlir.prj/${f##*/main_}"
done

# Verify SWA and ATTN RTP addresses match gemma4e_npu_sequence.cpp
python3 - "$SWA_OUT/design.mlir.prj/input_with_addresses.mlir" "$ATTN_OUT/design.mlir.prj/input_with_addresses.mlir" <<'PY'
import re, sys
def check(path, expected):
    text = open(path).read()
    for prefix, addr in expected.items():
        found = {}
        for m in re.finditer(rf'address\s*=\s*(\d+)\s*:\s*i32[^}}]*?sym_name\s*=\s*"({prefix}_\d+_\d+)"', text):
            found[m.group(2)] = int(m.group(1))
        for m in re.finditer(rf'sym_name\s*=\s*"({prefix}_\d+_\d+)"[^}}]*?address\s*=\s*(\d+)', text):
            found[m.group(1)] = int(m.group(2))
        assert len(found) == 32, f"{path}: expected 32 {prefix}, got {len(found)}"
        vals = set(found.values())
        print(f"{path}: {prefix} -> {vals} (expected {addr})")
        assert vals == {addr}, f"{path}: {prefix} drifted: {vals} != {addr}"

check(sys.argv[1], {"L_begin_attn_core": 61568, "L_end_attn_core": 11904, "window_size_attn_core": 61600})
check(sys.argv[2], {"L_begin_attn_core": 58496, "L_end_attn_core": 11520, "window_size_attn_core": 58528})
PY

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$MM_OUT" mm_glu="$MMG_OUT" w16="$W16_OUT" swa="$SWA_OUT" attn="$ATTN_OUT"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/LiquidAI/lfm3_prefill_switches/switch_files_lfm3.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" \
    --apps mm,mm_glu,w16,swa,attn \
    --pairs mm:swa,swa:mm,mm:attn,attn:mm,mm:w16,w16:mm \
    --y-pairs mm:mm_glu,mm_glu:mm \
    --file gemma4e_prefill.switches

cp "$MM_OUT/mm.xclbin" "$OUT/gemma4e_prefill_switches_base.xclbin"
ls -lh "$OUT"
