#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Muse-Glimmer-1.5 text prefill (see
# ../../../FLM_DLL/detail/muse_glimmer_npu/muse_glimmer_acc16.cpp): the acc16
# SHARE matmul (dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE SHARE, the engine's
# mm_acc16s.xclbin) and the prefill overlay's 32-core causal/sliding attention
# (MuseGlimmer/prefill_overlay, variant attn) built as aie2p-launchlib packages,
# and from them the cold mm load and one warm switch per ordered pair, packed
# into muse_prefill.switches (the Q35SW1 format of ../../Qwen3_5/prefill_switches).
#
#   build.sh <out dir>   out/: muse_prefill.switches, muse_prefill_switches_base.xclbin
#
# Each app is built from a copy of its unit so the units' own build trees are
# left alone; the toolchain is the one on PATH (the aie-build image, or the
# environment of FLM_Xclbin/README.md).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$(dirname "$OUT")/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
NAME=muse_prefill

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
# the engine writes the acc16 matmul's RTPs at fixed addresses
python3 "$X/dequant_mm_bfp16_acc16_512x1024/check_rtp.py" "$MM_OUT"

# 2. attn: MuseGlimmer/prefill_overlay (variant attn)
echo "== attn ($X/MuseGlimmer/prefill_overlay, attn)"
ATTN_SRC="$WORK/src_attn"
ATTN_OUT="$WORK/attn"
mkdir -p "$ATTN_SRC" "$ATTN_OUT"
(cd "$X/MuseGlimmer/prefill_overlay" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) |
    (cd "$ATTN_SRC" && tar xf -)
(cd "$ATTN_SRC" && make -j"$(nproc)" ATTN_ONLY=1 kernel)
(cd "$ATTN_SRC/iron" && python3 overlay_aie.py attn) > "$ATTN_OUT/design.mlir"
cp "$ATTN_SRC"/build/kernel/*.o "$ATTN_OUT/"
(cd "$ATTN_OUT" && aiecc.py $FLAGS \
    --aie-generate-xclbin --xclbin-name="attn.xclbin" \
    --aie-generate-txn --txn-name="attn_txn.mlir" design.mlir)
for f in "$ATTN_OUT"/design.mlir.prj/main_core_*.elf; do
    ln -sf "$(basename "$f")" "$ATTN_OUT/design.mlir.prj/${f##*/main_}"
done
# verify every attention core's RTP block sits at RTP_ADDR = 64768 (muse_glimmer_prefill_overlay.cpp)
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

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" mm="$MM_OUT" attn="$ATTN_OUT"

# The switch generator (../../Qwen3_5/prefill_switches/switch_files.cpp) needs no NPU and no XRT.
${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" \
    "$X/Qwen3_5/prefill_switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$OUT" --apps mm,attn --file "$NAME.switches"

# The base xclbin the switches were built against (the engine's mm_acc16s context is the SHARE xclbin).
cp "$MM_OUT/mm.xclbin" "$OUT/${NAME}_switches_base.xclbin"
ls -l "$OUT"
