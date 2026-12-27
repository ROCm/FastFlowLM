#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Control-packet switches for Gemma4e text prefill:
#   1. mm:     dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE SHARE_Q4_1)
#   2. mm_glu: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE SHARE_Q4_1_GLU, 72-row compact act==7, zero y2_bd drain)
#   3. swa:    Gemma4_26B_A4B/prefill_overlay (variant attn: 32-core bfp16 sliding attention, DH=256)
#   4. attn_g: Gemma4_26B_A4B/prefill_overlay (variant attn_g: 32-core bfp16 global attention, DH=512)
#   5. pli:    MM/host7_mt_variant_bias (MODEL_TYPE GEMMA4-VISION-MM: BF16 PLI projections)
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
NAME=gemma4e_prefill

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

# 2 & 3. swa (attn, DH=256) and attn_g (DH=512) from Gemma4_26B_A4B/prefill_overlay
echo "== swa & attn_g ($X/Gemma4_26B_A4B/prefill_overlay)"
ATTN_SRC="$WORK/src_attn"
SWA_OUT="$WORK/swa"
GLB_OUT="$WORK/attn_g"
mkdir -p "$ATTN_SRC" "$SWA_OUT" "$GLB_OUT"
(cd "$X/Gemma4_26B_A4B/prefill_overlay" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$ATTN_SRC" && tar xf -)
(cd "$ATTN_SRC" && make -j"$(nproc)" kernel)

(cd "$ATTN_SRC/iron" && python3 overlay_aie.py attn) > "$SWA_OUT/design.mlir"
cp "$ATTN_SRC"/build/kernel/*.o "$SWA_OUT/"
(cd "$SWA_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="swa.xclbin" \
    --aie-generate-txn --txn-name="swa_txn.mlir" design.mlir)
for f in "$SWA_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$SWA_OUT/design.mlir.prj/${f##*/main_}"
done

(cd "$ATTN_SRC/iron" && python3 overlay_aie.py attn_g) > "$GLB_OUT/design.mlir"
cp "$ATTN_SRC"/build/kernel/*.o "$GLB_OUT/"
(cd "$GLB_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="attn_g.xclbin" \
    --aie-generate-txn --txn-name="attn_g_txn.mlir" design.mlir)
for f in "$GLB_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$GLB_OUT/design.mlir.prj/${f##*/main_}"
done

# Print/verify RTP addresses of swa and attn_g (expected 65024 = 4096 + CT_ARENA_BYTES)
python3 - "$SWA_OUT/design.mlir.prj/input_with_addresses.mlir" "$GLB_OUT/design.mlir.prj/input_with_addresses.mlir" <<'PY'
import re, sys
for path in sys.argv[1:]:
    text = open(path).read()
    found = {}
    for m in re.finditer(r'address\s*=\s*(\d+)\s*:\s*i32,\s*sym_name\s*=\s*"(rtp_\d+_\d+)"', text):
        found[m.group(2)] = int(m.group(1))
    for m in re.finditer(r'sym_name\s*=\s*"(rtp_\d+_\d+)"[^}]*?address\s*=\s*(\d+)', text):
        found[m.group(1)] = int(m.group(2))
    vals = set(found.values())
    assert len(found) == 32 and len(vals) == 1, f"{path}: unexpected RTP map {len(found)} vals={vals}"
    print(f"RTP check OK ({path}): all 32 cores at {next(iter(vals))}")
PY

# 4. pli: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=VISION: ~30+ TOPS BF16-in / pre-packed bfp16-weight GEMM)
echo "== pli ($X/dequant_mm_bfp16_acc16_512x1024, VISION)"
PLI_SRC="$WORK/src_pli"
PLI_OUT="$WORK/pli"
mkdir -p "$PLI_SRC" "$PLI_OUT"
(cd "$X/dequant_mm_bfp16_acc16_512x1024" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$PLI_SRC" && tar xf -)
(cd "$PLI_SRC" && make -j"$(nproc)" kernel MODEL_TYPE=VISION)
python3 "$PLI_SRC/iron/dequant_mm_aie.py" VISION > "$PLI_OUT/design.mlir"
cp "$PLI_SRC"/build/*/kernel/*.o "$PLI_OUT/" 2>/dev/null || cp "$PLI_SRC"/build/kernel/*.o "$PLI_OUT/"
(cd "$PLI_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="pli.xclbin" \
    --aie-generate-txn --txn-name="pli_txn.mlir" design.mlir)
for f in "$PLI_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$PLI_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$PLI_OUT"

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" \
    mm="$MM_OUT" mm_glu="$MMG_OUT" swa="$SWA_OUT" attn_g="$GLB_OUT" pli="$PLI_OUT"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$HERE/switch_files_gemma4e.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" \
    --apps mm,mm_glu,swa,attn_g,pli \
    --pairs mm:swa,swa:mm,mm:attn_g,attn_g:mm,mm:pli,pli:mm \
    --y-pairs mm:mm_glu,mm_glu:mm \
    --file "$NAME.switches"

cp "$MM_OUT/mm.xclbin" "$OUT/${NAME}_switches_base.xclbin"
ls -lh "$OUT"
