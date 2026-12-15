#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# nd = 32 key blocks (2048 keys): time against the block count (slope = us a block), numerics at 2048 keys
P=${BENCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
N=${1:-r32}
cd $P
[ -f $P/out/$N/$N.elf ] || bash $P/build_row.sh $N 32 > $P/b_$N.log 2>&1 || { tail -30 $P/b_$N.log; echo BUILD FAILED; exit 1; }
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
run() { flock /tmp/iron_npu.lock timeout 100 $P/bench_row_host.exe $P/out/$N/$N.elf 32 "$@" 2>&1 | grep -a "mode\|ert\|rror"; }
for rep in 1 2 3; do
  for nb in 2 8 16 32; do run $nb 0; done
  for nb in 2 16 32; do run $nb 1; done
done
echo "== numerics: seed, q sigma"
for a in "6 2.5" "7 1.0" "8 4.0" "9 0.3"; do echo "seed/sq $a"; flock /tmp/iron_npu.lock timeout 100 $P/bench_row_host.exe $P/out/$N/$N.elf 32 32 0 $a 2>&1; done
echo GO DONE
