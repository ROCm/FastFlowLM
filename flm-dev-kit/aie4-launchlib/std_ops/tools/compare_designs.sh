#!/bin/bash
# compare_designs.sh OP COMBO: run the test of each tag of OP that has a [[combo]] named COMBO and print
# the TIME lines side by side (VARIANTS.md sections 6 and 7). ROUNDS=3 runs the tags interleaved 3 times.
# ARGS adds test options for all tags (make ARGS=...). It uses the NPU: one NPU job at a time.
# The engine half of the keep rule is the eval bench of the engine (not in this script).
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
op=$1; combo=$2; ROUNDS=${ROUNDS:-1}
[ -n "$op" ] && [ -n "$combo" ] || { echo "usage: compare_designs.sh OP COMBO" >&2; exit 2; }
"$Q/tools/op_dir.sh" --list >/dev/null || exit 2
# One line per tag: tag<TAB>exe<TAB>test (empty fields allowed).
rows=$(python3 - "$Q" "$op" "$combo" <<'PY'
import sys, tomllib, glob, os
q, op, combo = sys.argv[1:]
seen = {}
for v in sorted(glob.glob(f"{q}/{op}/*/variant.toml")):
    t = tomllib.load(open(v, "rb"))
    for c in t.get("combo", []):
        if c["name"] == combo:
            key = (sorted(c["types"].items()), c["mode"])
            if seen.setdefault("k", key) != key:
                sys.exit(f"combo {combo}: (types, mode) differs between tags; not a like-for-like compare")
            print(f"{os.path.basename(os.path.dirname(v))}\t{c.get('exe', '')}\t{c.get('test', '')}")
PY
) || exit 2
[ -n "$rows" ] || { echo "compare_designs.sh: no tag of $op has combo $combo" >&2; exit 1; }
LOGDIR=${LOGDIR:-/tmp/compare_${op}_${combo}_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$LOGDIR"
bad=0
for r in $(seq "$ROUNDS"); do
  while IFS=$'\t' read -r -u3 tag exe tst; do
    log=$LOGDIR/${tag}_r$r.log
    make -C "$Q/$op/$tag" test ${exe:+"TESTS=$exe"} ARGS="$tst $ARGS" > "$log" 2>&1 < /dev/null || { echo "rc!=0: $log" >&2; bad=1; }
    grep -E "PASS|FAIL" "$log" | grep -E "[0-9] ?(us|ms)(/| )" | tr -s ' ' | sed "s|^|TIME op=$op tag=$tag combo=$combo exe=${exe:-all} round=$r \\| |" | tee -a "$LOGDIR/time.txt"
  done 3<<< "$rows"
done
echo "logs: $LOGDIR"
exit $bad
