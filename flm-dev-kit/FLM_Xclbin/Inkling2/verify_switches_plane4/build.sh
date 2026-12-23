#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Inkling2 plane4 8-row verify: the plane4 verify overlay
# (Inkling2/verify_layer_plane4) and the lm_head8 matrix-vector engine (Inkling2/lm_head8) built as
# aie2p-launchlib packages, and from them the warm switches cold_dec, dec_then_lmh, lmh_then_dec in one
# file (format: ../../../FLM_DLL/detail/inkling2_npu/inkling2_launch.hpp).
#
#   build.sh <out dir>        out/: inkling2_verify_plane4.switches, verify_plane4.xclbin
#
# Its own build, independent of ../decode_switches_plane4 and ../decode_switches (do not call either):
# the work tree is this unit's own build/work. verify_plane4.xclbin is the dec xclbin stamped with
# USER:I2V8_CAPS = the glue's VERIFY_CAPS (read from the copied unit's kernel/glue.hpp; expected 7 =
# bits 0/1 + bit 2 PLANE4 = 4), the key-value metadata the host reads (inkling2_caps.hpp), UUID unchanged.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$HERE/build/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

# build_one APP UNIT IRON_SCRIPT "EXTRA_AIECC_FLAGS" [IRON_ARGS] [KERNEL_ARGS]
build_one() {
    local app=$1 src=$X/$2 script=$3 extra=${4:-} args=${5:-} kargs=${6:-}
    local unit=$WORK/units/src_$app out=$WORK/$app
    echo "== $app ($2)${kargs:+ kernel args: $kargs}"
    mkdir -p "$unit"
    # the unit's makefiles resolve shared kernel headers as $HOME_DIR/../../common/kernel: keep that
    # relative path valid inside this isolated work tree
    ln -sfn "$X/common" "$WORK/common"
    (cd "$src" && tar cf - --exclude=./build --exclude='*.exe' --exclude='*.log' .) | (cd "$unit" && tar xf -)
    (cd "$unit" && make kernel ${kargs:+EXTRA_KARGS="$kargs"})
    mkdir -p "$out"
    (cd "$unit/iron" && python3 "$script" $args) > "$out/design.mlir"
    cp "$unit"/build/*/kernel/*.o "$out/" 2>/dev/null || cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

check_switches() {
    local f=$1
    [ "$(head -n 1 "$f")" = "INK2SW1" ] || { echo "build.sh: $f is not INK2SW1" >&2; exit 1; }
    awk 'NR == 1 { next } $0 == "END" { exit } NF != 4 || $2 != 4 { exit 1 }' "$f" ||
        { echo "build.sh: $f has a kernel line without packet_arg 4" >&2; exit 1; }
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one dec Inkling2/verify_layer_plane4 verify_aie.py "--alloc-scheme=basic-sequential"
build_one lmh Inkling2/lm_head8         lm_head_aie.py ""                              INKLING2

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" dec="$WORK/dec" lmh="$WORK/lmh"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/../switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$WORK" --apps dec,lmh
mv "$WORK/inkling2.switches" "$OUT/inkling2_verify_plane4.switches"

# the glue's opt-in ops (VERIFY_CAPS) as key-value metadata the host reads (inkling2_caps.hpp); UUID unchanged.
# Any numeric value is accepted; a missing one is an error.
caps=$(sed -n 's/.*VERIFY_CAPS[[:space:]]*=[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$WORK/units/src_dec/kernel/glue.hpp" | head -n 1)
[ -n "$caps" ] || { echo "build.sh: no numeric VERIFY_CAPS in verify_layer_plane4/kernel/glue.hpp" >&2; exit 1; }
if [ $((caps & 4)) -eq 0 ]; then
    echo "build.sh: WARNING VERIFY_CAPS=$caps lacks bit 2 (PLANE4 = 4); expected 7" >&2
fi
rm -f "$OUT/verify_plane4.xclbin"
${XCLBINUTIL:-xclbinutil} --input "$WORK/dec/dec.xclbin" --key-value "USER:I2V8_CAPS:$caps" --skip-uuid-insertion \
    --output "$OUT/verify_plane4.xclbin" --quiet
check_switches "$OUT/inkling2_verify_plane4.switches"
echo "switches: INK2SW1, packet_arg=4; I2V8_CAPS=$caps"
ls -l "$OUT"
