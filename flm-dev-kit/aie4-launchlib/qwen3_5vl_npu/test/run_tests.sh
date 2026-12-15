#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# The engine's tests for one size (Linux): MODEL_DIR=<that size's folder> test/run_tests.sh 2b|4b [test ...]
# Tests: gen_short gen_long prefill100 prefill2100 state multiturn grow image wide small load (default: all).
# Logs in $OUT/<size>_<test>.log, one line a test in $OUT/<size>_summary.txt
# (OUT default: FLM_DLL/build/qwen3_5vl_npu/test_logs). One NPU job at a time.
E=$(cd "$(dirname "$0")/.." && pwd)
size=$1; shift
case $size in
  2b|4b) ;;
  *) echo "usage: MODEL_DIR=<model folder> $0 2b|4b [test ...]"; exit 2 ;;
esac
[ -n "$MODEL_DIR" ] || { echo "set MODEL_DIR to the Qwen3.5-${size^^} model folder"; exit 2; }
T=$E/test
OUT=${OUT:-$E/../build/qwen3_5vl_npu/test_logs}
mkdir -p "$OUT"
# The three test images (448 x 448, 320 x 576, 128 x 128) as pixel rows; make_image.py needs numpy and Pillow.
[ -f "$OUT/pixels.bin" ] || IOUT=$OUT/pixels python3 -I "$T/make_image.py" || exit 1
[ -f "$OUT/wide.bin" ] || IOUT=$OUT/wide IH=320 IW=576 python3 -I "$T/make_image.py" || exit 1
[ -f "$OUT/small.bin" ] || IOUT=$OUT/small IH=128 IW=128 python3 -I "$T/make_image.py" || exit 1
tests=${*:-gen_short gen_long prefill100 prefill2100 state multiturn grow image wide small load}
cd "$E" || exit 1
for t in $tests; do
  case $t in
    gen_short)   args=(FLM_TEST="gen --tokens 30" PROMPT_IDS=$T/short_ids.txt) ;;
    gen_long)    args=(FLM_TEST="gen --prompt 1000 --tokens 60" PROMPT_IDS=$T/long_ids.txt) ;;
    prefill100)  args=(FLM_TEST="prefill --prompt 100") ;;
    prefill2100) args=(FLM_TEST="prefill --prompt 2100") ;;
    state|multiturn|grow) args=(FLM_TEST="$t") ;;
    image)       args=(FLM_TEST="image --tokens 40" PROMPT_IDS=$T/image_ids.txt PIXELS=$OUT/pixels.bin GRID="28 28") ;;
    wide)        args=(FLM_TEST="image --tokens 40" PROMPT_IDS=$T/wide_ids.txt PIXELS=$OUT/wide.bin GRID="20 36") ;;
    small)       args=(FLM_TEST="image --tokens 30" PROMPT_IDS=$T/small_ids.txt PIXELS=$OUT/small.bin GRID="8 8") ;;
    load)        args=(PROMPT_IDS=$T/short_ids.txt) ;;
    *) echo "unknown test $t"; continue ;;
  esac
  target=flm_test; [ "$t" = load ] && target=load_test
  log=$OUT/${size}_$t.log
  timeout 900 make $target SIZE=$size MODEL_DIR="$MODEL_DIR" "${args[@]}" > "$log" 2>&1
  rc=$?
  verdict=$(grep -E "PASS|FAIL" "$log" | tail -1)
  echo "$(date +%H:%M:%S) $size $t rc=$rc ${verdict:-no verdict}" | tee -a "$OUT/${size}_summary.txt"
done
