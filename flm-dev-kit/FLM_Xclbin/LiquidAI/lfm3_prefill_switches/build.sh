#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the LFM3 prefill pass:
#   1. mm:     dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE SHARE_Q4_0)
#   2. mm_glu: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE SHARE_Q4_0_GLU, 72-row compact act==7, zero y2_bd drain)
#   3. attn:   MuseGlimmer/prefill_overlay (variant attn_gqa4: 32-core causal/sliding flash attention,
#              4 CUs x 4 Q heads = 16 Q / 4 KV, DH=128)
# Packed into lfm3_prefill.switches (D1SW1 format) + mm_acc16_q40.xclbin.
#
#   build.sh <out dir>        out/: lfm3_prefill.switches, mm_acc16_q40.xclbin
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

rm -rf "$WORK" && mkdir -p "$WORK"

# 1. mm: dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE_Q4_0)
echo "== mm ($X/dequant_mm_bfp16_acc16_512x1024, SHARE_Q4_0)"
MM_SRC="$WORK/src_mm"
MM_OUT="$WORK/mm"
mkdir -p "$MM_SRC" "$MM_OUT"
(cd "$X/dequant_mm_bfp16_acc16_512x1024" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$MM_SRC" && tar xf -)
(cd "$MM_SRC" && make -j"$(nproc)" kernel MODEL_TYPE=SHARE_Q4_0)
python3 "$MM_SRC/iron/dequant_mm_aie.py" SHARE_Q4_0 > "$MM_OUT/design.mlir"
cp "$MM_SRC"/build/*/kernel/*.o "$MM_OUT/" 2>/dev/null || cp "$MM_SRC"/build/kernel/*.o "$MM_OUT/"
(cd "$MM_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="mm.xclbin" \
    --aie-generate-txn --txn-name="mm_txn.mlir" design.mlir)
for f in "$MM_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MM_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$MM_OUT"

# 1b. mm_glu: identical ELF to mm, 72-row compact y_out (zero 92 KB y2_bd scratch drain)
echo "== mm_glu ($X/dequant_mm_bfp16_acc16_512x1024, SHARE_Q4_0_GLU)"
MMG_OUT="$WORK/mm_glu"
mkdir -p "$MMG_OUT"
python3 "$MM_SRC/iron/dequant_mm_aie.py" SHARE_Q4_0_GLU > "$MMG_OUT/design.mlir"
cp "$MM_SRC"/build/*/kernel/*.o "$MMG_OUT/" 2>/dev/null || cp "$MM_SRC"/build/kernel/*.o "$MMG_OUT/"
(cd "$MMG_OUT" && aiecc.py $FLAGS --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name="mm_glu.xclbin" \
    --aie-generate-txn --txn-name="mm_glu_txn.mlir" design.mlir)
for f in "$MMG_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$MMG_OUT/design.mlir.prj/${f##*/main_}"
done
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$MMG_OUT"

# 2. attn: MuseGlimmer/prefill_overlay (variant attn_gqa4: 4 independent KV shims for GQA 1:4)
echo "== attn ($X/MuseGlimmer/prefill_overlay, attn_gqa4)"
ATTN_SRC="$WORK/src_attn"
ATTN_OUT="$WORK/attn"
mkdir -p "$ATTN_SRC" "$ATTN_OUT"
(cd "$X/MuseGlimmer/prefill_overlay" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$ATTN_SRC" && tar xf -)
(cd "$ATTN_SRC" && make -j"$(nproc)" ATTN_ONLY=1 EXTRA_KERNEL_FLAGS=-DLFM3_ATTN_FAST_OWN kernel)
(cd "$ATTN_SRC/iron" && python3 overlay_aie.py attn_gqa4) > "$ATTN_OUT/design.mlir"
cp "$ATTN_SRC"/build/kernel/*.o "$ATTN_OUT/"
(cd "$ATTN_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="attn.xclbin" \
    --aie-generate-txn --txn-name="attn_txn.mlir" design.mlir)
for f in "$ATTN_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$ATTN_OUT/design.mlir.prj/${f##*/main_}"
done
# verify every attention core's RTP block sits at RTP_ADDR = 64768
python3 - "$ATTN_OUT/design.mlir.prj/input_with_addresses.mlir" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
found = {}
for m in re.finditer(r'address\s*=\s*(\d+)\s*:\s*i32,\s*sym_name\s*=\s*"(rtp_\d+_\d+)"', text):
    found[m.group(2)] = int(m.group(1))
for m in re.finditer(r'sym_name\s*=\s*"(rtp_\d+_\d+)"[^}]*?address\s*=\s*(\d+)', text):
    found[m.group(1)] = int(m.group(2))
assert len(found) == 32, f"expected 32 attn RTP symbols, got {len(found)}"
bad = {k: v for k, v in found.items() if v != 64768}
assert not bad, f"attn RTP address drift (expected 64768): {bad}"
print("attn RTP check OK: all 32 cores at 64768")
PY

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$MM_OUT" mm_glu="$MMG_OUT" attn="$ATTN_OUT"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$HERE/switch_files_lfm3.cpp" -o "$WORK/switch_files_lfm3"
"$WORK/switch_files_lfm3" --package "$WORK/pkg" --out "$OUT" --apps mm,mm_glu,attn --pairs mm:attn,attn:mm --y-pairs mm:mm_glu,mm_glu:mm --file lfm3_prefill.switches

cp "$MM_OUT/mm.xclbin" "$OUT/lfm3_prefill_switches_base.xclbin"
ls -l "$OUT"
