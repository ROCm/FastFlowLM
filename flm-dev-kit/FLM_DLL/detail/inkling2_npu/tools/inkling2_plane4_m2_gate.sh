#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# CPU-only M2 gate of the Inkling2 plane4 decode and verify layers (no NPU, no XRT).
#
#   1. compiles and runs inkling2_decode_layer_plane4_m2_test.cpp and
#      inkling2_verify_layer_plane4_m2_test.cpp (numerical models, metrics + M2 GATE lines);
#   2. runs check_routes.py of both layer units on their built MLIR, when present;
#   3. runs inkling2_plane4_elf_gate.py on both units' built ELFs (.text <= 16384,
#      stack + IRON buffers + .data + .bss <= 65536), when present;
#   4. runs inkling2_caps_test against the plane4 verify xclbin (expects 7) and the base
#      Inkling-2-Mini-NPU2 verify.xclbin (expects 3), when present.
# Missing build artifacts are skipped with a clear note; a failed check exits nonzero.
#
# Usage: inkling2_plane4_m2_gate.sh
# Environment: CXX, TMPDIR, M2_BUILD_DIR (keep the binaries there), XCLBINUTIL.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../../.." && pwd)
XCLBIN=$REPO/flm-dev-kit/FLM_Xclbin
INC=$REPO/flm-dev-kit/FLM_DLL/include
CXX=${CXX:-g++}
OUT=${M2_BUILD_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/inkling2_plane4_m2.XXXXXX")}
mkdir -p "$OUT"

FAILS=0
SKIPS=0
step() { printf '\n== %s ==\n' "$1"; }
failed() { echo "  FAILED: $1"; FAILS=$((FAILS + 1)); }

trap 'if [ "${KEEP_M2_BUILD:-0}" != 1 ] && [ -z "${M2_BUILD_DIR:-}" ]; then rm -rf "$OUT"; fi' EXIT

step "Build and run the decode plane4 M2 test"
if "$CXX" -O2 -std=c++20 -I"$INC" "$HERE/inkling2_decode_layer_plane4_m2_test.cpp" -o "$OUT/decode_m2"; then
    "$OUT/decode_m2" || failed "decode plane4 M2 test"
else
    failed "decode plane4 M2 test did not compile"
fi

step "Build and run the verify plane4 M2 test"
if "$CXX" -O2 -std=c++20 -I"$INC" "$HERE/inkling2_verify_layer_plane4_m2_test.cpp" -o "$OUT/verify_m2"; then
    "$OUT/verify_m2" || failed "verify plane4 M2 test"
else
    failed "verify plane4 M2 test did not compile"
fi

step "check_routes on the built MLIR (skipped without build outputs)"
for unit in "$XCLBIN/Inkling2/decode_layer_plane4" "$XCLBIN/Inkling2/verify_layer_plane4"; do
    name=$(basename "$unit")
    if [ ! -f "$unit/check_routes.py" ]; then
        echo "  SKIP $name: no check_routes.py"; SKIPS=$((SKIPS + 1)); continue
    fi
    found=0
    for mlir in "$unit"/build/mlir/*.mlir; do
        [ -f "$mlir" ] || continue
        base=$(basename "$mlir" .mlir)
        phys=$unit/build/bitstream/from_iron/$base.mlir.prj/input_physical.mlir
        if [ ! -f "$phys" ]; then
            echo "  SKIP $name/$base: no $phys"; SKIPS=$((SKIPS + 1)); continue
        fi
        found=1
        if python3 "$unit/check_routes.py" "$phys" "$mlir"; then
            echo "  check_routes $name/$base: PASS"
        else
            failed "check_routes $name/$base"
        fi
    done
    if [ "$found" -eq 0 ]; then
        echo "  SKIP $name: no built MLIR"; SKIPS=$((SKIPS + 1))
    fi
done

step "ELF .text and local-memory gate (skipped without build outputs)"
if python3 "$HERE/inkling2_plane4_elf_gate.py" "$XCLBIN/Inkling2/decode_layer_plane4" "$XCLBIN/Inkling2/verify_layer_plane4"; then
    echo "  ELF gate: PASS (or skipped)"
else
    failed "ELF gate"
fi

step "Caps: plane4 verify xclbin (7) and base verify.xclbin (3)"
CAPS=$OUT/inkling2_caps_test
if "$CXX" -O2 -std=c++20 -I"$INC" "$HERE/inkling2_caps_test.cpp" -o "$CAPS"; then
    ARGS=()
    VX=$XCLBIN/Inkling2/verify_switches_plane4/build/xclbins/verify_plane4.xclbin
    if [ -f "$VX" ]; then ARGS+=("$VX=7"); else echo "  SKIP $VX (not built)"; SKIPS=$((SKIPS + 1)); fi
    BX=$REPO/src/xclbins/Inkling-2-Mini-NPU2/verify.xclbin
    if [ -f "$BX" ]; then ARGS+=("$BX=3"); else echo "  SKIP $BX (not shipped here)"; SKIPS=$((SKIPS + 1)); fi
    if [ ${#ARGS[@]} -gt 0 ]; then
        "$CAPS" "${ARGS[@]}" || failed "inkling2_caps_test"
    else
        echo "  SKIP file caps checks: no xclbin available"; SKIPS=$((SKIPS + 1))
        "$CAPS" || failed "inkling2_caps_test"
    fi
else
    failed "inkling2_caps_test did not compile"
fi

printf '\n== Summary ==\n'
if [ "$FAILS" -eq 0 ]; then
    echo "M2 GATE: PASS (plane4 decode + verify, $SKIPS skipped step(s))"
    exit 0
fi
echo "M2 GATE: FAIL ($FAILS failed step(s), $SKIPS skipped)"
exit 1
