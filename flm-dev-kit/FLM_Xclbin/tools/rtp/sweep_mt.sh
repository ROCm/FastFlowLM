#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
# Build one ported unit for a list of MODEL_TYPEs, one at a time.
#   sweep_mt.sh <unit-dir> <unit-path> <MT> [<MT> ...]
#
# Serial, because build_one.sh wipes build/ before every build.
#
# WHAT THIS SCRIPT GOT WRONG BEFORE, AND HOW IT IS STOPPED NOW
# ------------------------------------------------------------
# build_one.sh starts each build with `rm -rf build`, so each MODEL_TYPE
# deleted the one before it. Only the last one was left on disk, and this
# script still printed "ok=N" as if all N had been kept. 44 of the project's
# 145 recorded builds turned out to have no artifact of their own.
# See UPSTREAM_PORT.md in flm-dev-kit/FLM_Xclbin.
#
# build_one.sh now copies each finished design to <unit>/artifacts/<MT>/,
# which `rm -rf build` cannot reach, and records its sha256. This script ends
# by asking check_artifacts.py to prove that every MODEL_TYPE it called a
# success really has its own kept artifact. If one is missing, the sweep
# fails, however many builds reported BUILD_OK.
#
# Prints every per-build line, then a summary that keeps the outcomes apart.
# Exits non-zero if any build failed, any RTP check failed, or any success
# left nothing on disk.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UNIT_DIR="$1"; shift
UNIT_PATH="$1"; shift
OK=0
BUILD_FAILED=0
RTP_FAILED=0
FAIL_LIST=""
KEPT_LIST=()
for MT in "$@"; do
    "$HERE/build_one.sh" "$UNIT_DIR" "$UNIT_PATH" "$MT"
    case $? in
        0) OK=$((OK + 1)); KEPT_LIST+=(--expect "$MT") ;;
        3) RTP_FAILED=$((RTP_FAILED + 1)); FAIL_LIST="$FAIL_LIST rtp:$MT" ;;
        *) BUILD_FAILED=$((BUILD_FAILED + 1)); FAIL_LIST="$FAIL_LIST build:$MT" ;;
    esac
done

# The check this script used to be missing: is every success still on disk,
# in its own directory, with the bytes we recorded?
KEPT_RC=0
if [ ${#KEPT_LIST[@]} -gt 0 ]; then
    python3 -I "$HERE/check_artifacts.py" --unit "$UNIT_PATH" \
            "${KEPT_LIST[@]}" || KEPT_RC=$?
fi

echo "SWEEP $UNIT_PATH ok=$OK build_fail=$BUILD_FAILED rtp_fail=$RTP_FAILED kept_rc=$KEPT_RC${FAIL_LIST:+ failed:$FAIL_LIST}"
[ $((BUILD_FAILED + RTP_FAILED)) -eq 0 ] && [ "$KEPT_RC" -eq 0 ] || exit 1
exit 0
