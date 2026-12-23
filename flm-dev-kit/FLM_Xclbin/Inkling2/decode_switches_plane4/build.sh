#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The control-packet switches of the Inkling2 plane4 decode: the plane4 decode overlay
# (Inkling2/decode_layer_plane4, built with -DPLANE4_KV) and the lm_head matrix-vector engine
# (Inkling2/lm_head) built as aie2p-launchlib packages, and from them the warm switches
# cold_dec, dec_then_lmh, lmh_then_dec in one file (format: ../../../FLM_DLL/detail/inkling2_npu/inkling2_launch.hpp).
#
#   build.sh <out dir>        out/: inkling2_decode_plane4.switches, decode_plane4.xclbin (the decode build
#                             the switches are for)
#
# As ../decode_switches/build.sh: each app from a copy of its unit plus --aie-generate-txn, the toolchain on
# PATH. The plane4 dec unit gets -DPLANE4_KV (PLANE4_KARGS, set by this unit's Makefile) from `make kernel`.
# The work tree is this unit's own build/work: it never shares ../decode_switches/build.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$HERE/../.." && pwd)
LL=$(cd "$X/../aie2p-launchlib/launchlib" && pwd)
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
WORK=$HERE/build/work
FLAGS="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"
PLANE4_KARGS=${PLANE4_KARGS:--DPLANE4_KV}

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
    # the copied unit's Makefile usually defines -DPLANE4_KV itself (KERNEL_ARGS): pass it only when it does not
    if [ -n "$kargs" ] && grep -q -- "-DPLANE4_KV" "$unit/Makefile"; then kargs=; fi
    (cd "$unit" && make kernel ${kargs:+EXTRA_KARGS="$kargs"})
    mkdir -p "$out"
    (cd "$unit/iron" && python3 "$script" $args) > "$out/design.mlir"
    cp "$unit"/build/*/kernel/*.o "$out/" 2>/dev/null || cp "$unit"/build/kernel/*.o "$out/"
    (cd "$out" && aiecc.py $FLAGS $extra --aie-generate-xclbin --xclbin-name="$app.xclbin" \
        --aie-generate-txn --txn-name="${app}_txn.mlir" design.mlir)
    for f in "$out"/design.mlir.prj/main_core_*.elf; do ln -sf "$(basename "$f")" "$out/design.mlir.prj/${f##*/main_}"; done
}

# The switches header is INK2SW1, one "name packet_arg txn_bytes pkt_bytes" line per kernel; the
# host takes the packet buffer on XRT argument 3 + packet_arg, which is 4 for the dec,lmh package.
check_switches() {
    local f=$1
    [ "$(head -n 1 "$f")" = "INK2SW1" ] || { echo "build.sh: $f is not INK2SW1" >&2; exit 1; }
    awk 'NR == 1 { next } $0 == "END" { exit } NF != 4 || $2 != 4 { exit 1 }' "$f" ||
        { echo "build.sh: $f has a kernel line without packet_arg 4" >&2; exit 1; }
}

rm -rf "$WORK" && mkdir -p "$WORK"
build_one dec Inkling2/decode_layer_plane4 decode_aie.py "--alloc-scheme=basic-sequential" "" "$PLANE4_KARGS"
build_one lmh Inkling2/lm_head           lm_head_aie.py ""                              INKLING2

python3 "$LL/tools/make_package.py" -o "$WORK/pkg" dec="$WORK/dec" lmh="$WORK/lmh"

${CXX:-g++} -std=c++20 -O2 -Wall -I "$LL/include" -I "$X/../FLM_DLL/include" "$HERE/../switches/switch_files.cpp" -o "$WORK/switch_files"
"$WORK/switch_files" --package "$WORK/pkg" --out "$WORK" --apps dec,lmh
mv "$WORK/inkling2.switches" "$OUT/inkling2_decode_plane4.switches"
cp "$WORK/dec/dec.xclbin" "$OUT/decode_plane4.xclbin"
check_switches "$OUT/inkling2_decode_plane4.switches"
echo "switches: INK2SW1, packet_arg=4"
ls -l "$OUT"
