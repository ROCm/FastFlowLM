#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# step 3: transposer (modes 4, 5: V^T tiles bit-exact) and the causal mask lanes of the bias image (t0 = last key of token 0)
P=${BENCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
N=r4b
cd $P
[ -f $P/out/$N/$N.elf ] && g++ -O2 -std=c++20 $P/bench_row_host.cpp -o $P/bench_row_host.exe -I/opt/xilinx/xrt/include -L/opt/xilinx/xrt/lib -lxrt_coreutil -pthread || bash $P/build_row.sh $N 4 > $P/b_$N.log 2>&1 || { tail -30 $P/b_$N.log; echo BUILD FAILED; exit 1; }
grep -a "attn_\|bench" $P/b_$N.log | head -20
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
for a in "2 4" "2 5" "2 0" "4 0" "4 0 5 2.5 200" "2 0 5 2.5 10" "4 0 5 2.5 100" "4 0 5 2.5 0" "4 0 6 1.0 249"; do
  echo "== $N $a"
  flock /tmp/iron_npu.lock timeout 100 $P/bench_row_host.exe $P/out/$N/$N.elf 4 $a 2>&1
done
echo GO DONE
