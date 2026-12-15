#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# first build of the leaves: scores of block 0 (mode 3), then a full pass of 2 and 4 key blocks
P=${BENCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
cd $P
bash $P/build_row.sh r4 4 > $P/b_r4.log 2>&1 || { tail -30 $P/b_r4.log; echo BUILD FAILED; exit 1; }
grep -a "attn_\|bench" $P/b_r4.log | head -20
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
for a in "2 3" "2 0" "4 0"; do
  echo "== r4 $a"
  flock /tmp/iron_npu.lock timeout 100 $P/bench_row_host.exe $P/out/r4/r4.elf 4 $a 2>&1
done
echo GO DONE
