#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# accumulate test: q = 0 -> all scores 0 -> all P equal: out = mean of V; the error is only the fp32 accumulate / merge
P=${BENCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
N=r32
export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib
for nb in 2 8 32; do echo "q = 0, nb $nb"; flock /tmp/iron_npu.lock timeout 100 $P/bench_row_host.exe $P/out/$N/$N.elf 32 $nb 0 5 0.0 2>&1; done
echo GO DONE
