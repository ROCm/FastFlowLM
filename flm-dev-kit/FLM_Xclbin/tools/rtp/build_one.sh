#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
# Build one ported unit for one MODEL_TYPE, then verify its RTPs.
#   build_one.sh <unit-dir> <unit-path-for-rtp> [MODEL_TYPE]
# Writes a one-line result to stdout and a full log under logs/$BATCH/.
#
# Exit codes (a sweep must be able to tell these three apart):
#   0  BUILD_OK   - built, and verify_rtp.py said VERIFIED / NO-RTPS-EXPECTED /
#                   NO-ENGINE
#   1  BUILD_FAIL - make failed
#   3  RTP_FAIL   - built, but verify_rtp.py said MISMATCH / UNKNOWN, or could
#                   not run at all. The xclbin exists and may compute wrong
#                   numbers, so this is NOT a pass.
#   2  cannot enter the unit directory
UNIT_DIR="$1"
UNIT_PATH="$2"
MT="$3"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Logs and the kept-build record are working state, not something to commit,
# so they live outside the checkout. Point $FLM_RTP_WORK anywhere you like.
WORK="${FLM_RTP_WORK:-${TMPDIR:-/tmp}/flm-rtp-work}"
BATCH="${BATCH:-batch1}"
# Keep the machine usable. A full -j$(nproc) sweep drove load average to 55.
JOBS="${BUILD_JOBS:-12}"
TAG=$(echo "${UNIT_PATH}${MT:+_$MT}" | tr '/ ' '__')
mkdir -p "$WORK/logs/$BATCH"
LOG="$WORK/logs/$BATCH/$TAG.log"

# Inside the aie-build image the environment is already right and there is
# nothing to source. Elsewhere, point $FLM_AIE_ENV at the script that sets up
# mlir-aie and Peano (FLM_Xclbin/setup.sh, or your own).
if [ -n "${FLM_AIE_ENV:-}" ]; then
    # shellcheck disable=SC1090
    source "$FLM_AIE_ENV" >/dev/null 2>&1
fi
cd "$UNIT_DIR" || exit 2

# A unit with shared parent makefiles (no makefiles/ dir of its own) sets
# HOME_DIR to its parent, so its kernel .o files land in the PARENT's
# build/kernel. Wiping only the unit's build/ would reuse those stale objects -
# which may have been compiled by a different Peano. Wipe both.
rm -rf build
if [ ! -d makefiles ] && [ -d ../makefiles ]; then
    rm -rf ../build
fi
START=$(date +%s.%N)
if [ -n "$MT" ]; then
    make bitstream MODEL_TYPE="$MT" -j"$JOBS" > "$LOG" 2>&1
else
    make bitstream -j"$JOBS" > "$LOG" 2>&1
fi
RC=$?
END=$(date +%s.%N)
SECS=$(printf '%.1f' "$(echo "$END - $START" | bc)")

if [ $RC -ne 0 ]; then
    echo "BUILD_FAIL $UNIT_PATH ${MT:--} ${SECS}s rc=$RC log=$LOG"
    exit 1
fi

# verify_rtp.py merges EVERY input_with_addresses.mlir under --build-dir, and
# the oldest one wins. A unit whose build/ is MODEL_TYPE-scoped therefore gets
# checked against the wrong MODEL_TYPE once a second tree exists. Point it at
# the scoped directory when there is one.
VERIFY_DIR=build
if [ -n "$MT" ] && [ -d "build/$MT" ]; then
    VERIFY_DIR="build/$MT"
fi
VOUT=$(python3 -I "$HERE/verify_rtp.py" --unit "$UNIT_PATH" \
       ${MT:+--model-type "$MT"} ${VERIFY_MODEL:+--model "$VERIFY_MODEL"} \
       ${VERIFY_VARIANT:+--variant "$VERIFY_VARIANT"} --build-dir "$VERIFY_DIR" 2>&1)
VRC=$?
echo "$VOUT" >> "$LOG"
SUMMARY=$(echo "$VOUT" | tr '\n' ' ' | cut -c1-160)

# The build succeeding tells you nothing about the RTPs. verify_rtp.py exits
# 0 only for VERIFIED / NO-RTPS-EXPECTED / NO-ENGINE; 1 is MISMATCH, 3 is
# UNKNOWN, 2 is "could not run". Anything but 0 is a failed unit.
if [ "$VRC" -ne 0 ]; then
    echo "RTP_FAIL $UNIT_PATH ${MT:--} ${SECS}s rtp_rc=$VRC log=$LOG :: $SUMMARY"
    exit 3
fi

# ---------------------------------------------------------------- keeping
# Why this exists: `rm -rf build` at the top of this script deletes the
# PREVIOUS MODEL_TYPE's output. A sweep over several MODEL_TYPEs therefore
# used to leave only the last one on disk, while every one of them was
# recorded as a kept, verified build. 44 of 145 recorded builds were lost
# that way. See UPSTREAM_PORT.md in flm-dev-kit/FLM_Xclbin.
#
# So: copy the finished design somewhere `rm -rf build` cannot reach, one
# directory per MODEL_TYPE, and write down what was kept. The .switches apps
# rebuild their leaf units with `rm -rf build && make kernel`, which destroys
# a leaf's bitstream too; a copy outside build/ survives that as well.
KEEP_NAME="${MT:-_default}"
KEEP_DIR="$UNIT_DIR/artifacts/$KEEP_NAME"
rm -rf "$KEEP_DIR"
mkdir -p "$KEEP_DIR"
while IFS= read -r file; do
    cp -p "$file" "$KEEP_DIR/" 2>/dev/null
done < <(find "$VERIFY_DIR" \( -name 'input_with_addresses.mlir' -o -name '*.xclbin' \) -type f)
# Count what landed, not what was copied: two build directories hold the same
# xclbin under the same name, so copies and kept files are not the same number.
KEPT=$(find "$KEEP_DIR" -maxdepth 1 -type f | wc -l)

if [ "$KEPT" -eq 0 ]; then
    echo "RTP_FAIL $UNIT_PATH ${MT:--} ${SECS}s kept=0 log=$LOG :: the build "\
         "reported success but left no .xclbin or input_with_addresses.mlir "\
         "under $VERIFY_DIR, so there is nothing to keep and nothing to ship."
    exit 3
fi

# One line per kept build. check_artifacts.py reads this back and proves the
# artifact recorded is still the artifact on disk.
MANIFEST="$WORK/artifacts_manifest.tsv"
mkdir -p "$WORK"
if [ ! -f "$MANIFEST" ]; then
    printf 'unit\tmodel_type\tkept_dir\tfile\tsha256\twhen\tbatch\n' > "$MANIFEST"
fi
# Drop any earlier rows for this (unit, MODEL_TYPE): a rebuild replaces them.
python3 -I "$HERE/check_artifacts.py" --forget "$UNIT_PATH" \
        --model-type "${MT:-}" >/dev/null 2>&1 || true
for file in "$KEEP_DIR"/*; do
    [ -f "$file" ] || continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$UNIT_PATH" "${MT:--}" "$KEEP_DIR" "$(basename "$file")" \
        "$(sha256sum "$file" | cut -d" " -f1)" "$(date -Is)" "$BATCH" >> "$MANIFEST"
done

echo "BUILD_OK $UNIT_PATH ${MT:--} ${SECS}s rtp_rc=$VRC kept=$KEPT in $KEEP_DIR :: $SUMMARY"
exit 0
