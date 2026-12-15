#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# compare_designs.sh OP COMBO: run each design of OP whose combo matches COMBO, interleaved ROUNDS times.
Q=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
op=$1; combo=$2; ROUNDS=${ROUNDS:-1}
[ -n "$op" ] && [ -n "$combo" ] || { echo "usage: compare_designs.sh OP COMBO" >&2; exit 2; }
rows=$(python3 - "$Q" "$op" "$combo" <<'PY'
import os, sys, tomllib
q, op, combo = sys.argv[1:]
op_toml = os.path.join(q, op, "op.toml")
if not os.path.exists(op_toml):
    sys.exit(f"{op}: no op.toml")
data = tomllib.load(open(op_toml, "rb"))
presets = {pr["design"]: pk for pk, pr in data.get("presets", {}).items()}
seen = {}
for dname, d in data.get("designs", {}).items():
    for c in d.get("combo", []):
        if c["name"] == combo:
            key = (sorted(c["types"].items()), c["mode"])
            if seen.setdefault("k", key) != key:
                sys.exit(f"combo {combo}: (types, mode) differs between designs {seen['d']} and {dname}")
            seen["d"] = dname
            pkg = presets.get(dname, f"{op}_{dname}")
            print(f"{dname}\t{pkg}\t{c.get('exe', '')}\t{c.get('test', '')}")
PY
) || exit 2
[ -n "$rows" ] || { echo "compare_designs.sh: no design of $op has combo $combo" >&2; exit 1; }
LOGDIR=${LOGDIR:-/tmp/compare_${op}_${combo}_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$LOGDIR"
bad=0
for r in $(seq "$ROUNDS"); do
  while IFS=$'\t' read -r -u3 dname pkg exe tst; do
    log=$LOGDIR/${dname}_r$r.log
    make -C "$Q/$op" test PKG="$pkg" DESIGN="$dname" ${exe:+"TESTS=$exe"} ARGS="$tst $ARGS" > "$log" 2>&1 < /dev/null || { echo "rc!=0: $log" >&2; bad=1; }
    grep -E "PASS|FAIL" "$log" | grep -E "[0-9] ?(us|ms)(/| )" | tr -s ' ' | sed "s|^|TIME op=$op design=$dname pkg=$pkg combo=$combo round=$r \\| |" | tee -a "$LOGDIR/time.txt"
  done 3<<< "$rows"
done
echo "logs: $LOGDIR"
exit $bad
