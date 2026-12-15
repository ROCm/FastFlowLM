#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# run_all_tests.sh: `make -C <op> test PKG=<pkg>` for each preset package, one after another, with a summary table.

Q=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ALL_OPS=$("$Q/tools/op_dir.sh" --list) || exit 2
OPS=${OPS:-$ALL_OPS}
if [ "$1" = --list ]; then echo $OPS; exit 0; fi
LOGDIR=${LOGDIR:-/tmp/qwen_op_tests_$(date +%Y%m%d_%H%M%S)}
XRT_SMI=${XRT_SMI:-/opt/xilinx/xrt/bin/xrt-smi}
mkdir -p "$LOGDIR" || exit 2
SUM=$LOGDIR/summary.txt
: > "$SUM"; : > "$LOGDIR/time.txt"

if ! command -v aiecc >/dev/null 2>&1 && ! command -v aie-opt >/dev/null 2>&1; then
  echo "WARNING: aie-opt / aiecc not in PATH. Source the environment first (entry file section 1)." >&2
fi

bad=0
printf '%-22s %4s %6s %5s %5s %6s\n' pkg rc PASS FAIL err secs | tee -a "$SUM"
for op in $OPS; do
  if ! d=$("$Q/tools/op_dir.sh" "$op"); then
    printf '%-22s %s\n' "$op" "SKIP (unknown package)" | tee -a "$SUM"; bad=1; continue
  fi
  if ! timeout 30 "$XRT_SMI" examine -r aie-partitions > "$LOGDIR/smi_$op.txt" 2>&1; then
    printf '%-22s %s\n' "$op" "STOP: xrt-smi does not answer in 30 s" | tee -a "$SUM"
    exit 2
  fi
  t0=$(date +%s)
  make -C "$Q/$d" test PKG="$op" ARGS="$ARGS" > "$LOGDIR/$op.log" 2>&1
  rc=$?
  t1=$(date +%s)
  pass=$(grep -c "PASS" "$LOGDIR/$op.log")
  fail=$(grep "FAIL" "$LOGDIR/$op.log" | grep -vcE "(^|[^0-9])0 FAIL|FAIL=0")
  err=$(grep -cE "TIMEOUT|CRITICAL|rror:|what\(\)" "$LOGDIR/$op.log")
  printf '%-22s %4s %6s %5s %5s %6s\n' "$op" "$rc" "$pass" "$fail" "$err" "$((t1 - t0))" | tee -a "$SUM"
  grep -E "PASS|FAIL" "$LOGDIR/$op.log" | grep -E "[0-9] ?(us|ms)(/| )" | tr -s ' ' \
    | sed "s|^|TIME dir=$d pkg=$op \| |" >> "$LOGDIR/time.txt"
  if [ "$rc" != 0 ] || [ "$fail" != 0 ] || [ "$err" != 0 ]; then bad=1; fi
done
echo "logs: $LOGDIR   (summary: $SUM, times: $LOGDIR/time.txt)" | tee -a "$SUM"
if [ "$bad" = 0 ]; then echo "ALL OPS PASS" | tee -a "$SUM"; else echo "SOME OPS FAILED: read the logs" | tee -a "$SUM"; fi
exit $bad
