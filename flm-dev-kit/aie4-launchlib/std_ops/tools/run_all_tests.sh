#!/bin/bash
# run_all_tests.sh: `make -C <op>/<tag> test` for each package (variant folder, tools/op_dir.sh), one op after another, with a summary table.
#
# Needs the environment of the entry file (section 1): util-scripts/setup-mlir-environment.sh and
# mlir-aie/activate-env.sh, sourced in the same shell. It uses the NPU: run it when no other job uses the NPU.
#
#   tools/run_all_tests.sh                         all packages (one per variant.toml, sorted)
#   tools/run_all_tests.sh --list                  print the packages that a run would test, then stop (no NPU)
#   OPS="rms_add mvm" tools/run_all_tests.sh       some ops
#   ARGS="--L 1,8" tools/run_all_tests.sh          options for the test of every op (make ARGS=...)
#   LOGDIR=/some/dir tools/run_all_tests.sh        where the logs go (default: /tmp/qwen_op_tests_<date>_<time>)
#
# Per op the table has: rc of make, PASS lines, FAIL lines (the text "0 FAIL" is not counted),
# error lines (TIMEOUT, CRITICAL, "rror:", what()), seconds. The exit code is 0 only when every op has rc 0,
# no FAIL line and no error line. $LOGDIR/time.txt gets one TIME line for each timed PASS/FAIL line. A fault of the NPU stops the run (see HANDOVER.md section 6).
# Never kill a running test from outside: it can wedge the NPU. If xrt-smi does not answer, stop.

Q=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# ALL_OPS: every package of a variant.toml (tools/op_dir.sh --list), sorted by name. No op needs an order
# (each test loads its own xclbin) and no op is excluded. op_dir.sh stops when two variant.toml files give one name.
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
printf '%-20s %4s %6s %5s %5s %6s\n' op rc PASS FAIL err secs | tee -a "$SUM"
for op in $OPS; do
  if ! d=$("$Q/tools/op_dir.sh" "$op"); then
    printf '%-20s %s\n' "$op" "SKIP (no variant folder)" | tee -a "$SUM"; bad=1; continue
  fi
  if ! timeout 30 "$XRT_SMI" examine -r aie-partitions > "$LOGDIR/smi_$op.txt" 2>&1; then
    printf '%-20s %s\n' "$op" "STOP: xrt-smi does not answer in 30 s" | tee -a "$SUM"
    echo "Stop. Do not start more NPU jobs. See HANDOVER.md section 6 (wedged NPU)." >&2
    exit 2
  fi
  t0=$(date +%s)
  make -C "$Q/$d" test ARGS="$ARGS" > "$LOGDIR/$op.log" 2>&1
  rc=$?
  t1=$(date +%s)
  pass=$(grep -c "PASS" "$LOGDIR/$op.log")
  fail=$(grep "FAIL" "$LOGDIR/$op.log" | grep -vcE "(^|[^0-9])0 FAIL|FAIL=0")
  err=$(grep -cE "TIMEOUT|CRITICAL|rror:|what\(\)" "$LOGDIR/$op.log")
  printf '%-20s %4s %6s %5s %5s %6s\n' "$op" "$rc" "$pass" "$fail" "$err" "$((t1 - t0))" | tee -a "$SUM"
  # TIME lines (VARIANTS.md section 7): each PASS/FAIL line with a time, with the package and the tag in front.
  grep -E "PASS|FAIL" "$LOGDIR/$op.log" | grep -E "[0-9] ?(us|ms)(/| )" | tr -s ' ' \
    | sed "s|^|TIME op=${d%/*} tag=${d#*/} pkg=$op \| |" >> "$LOGDIR/time.txt"
  if [ "$rc" != 0 ] || [ "$fail" != 0 ] || [ "$err" != 0 ]; then bad=1; fi
done
echo "logs: $LOGDIR   (summary: $SUM, times: $LOGDIR/time.txt)" | tee -a "$SUM"
if [ "$bad" = 0 ]; then echo "ALL OPS PASS" | tee -a "$SUM"; else echo "SOME OPS FAILED: read the logs" | tee -a "$SUM"; fi
exit $bad
