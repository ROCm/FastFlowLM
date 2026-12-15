#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# usage: build_bench.sh <name> <cols> <rows> <R> <S> [config.toml]
# A plain-XRT build of vision_attn_row (cols x rows cores, the design's own sequence for R rows, S tokens) in
# out/<name>/: <name>.elf and bench_host.exe. Run: flock /tmp/iron_npu.lock out/<name>/bench_host.exe out/<name>/<name>.elf R S [reps]
N=$1; COLS=$2; ROWS=$3; R=$4; S=$5; CFG=$6   # env.sh clears the positional parameters
source "${AIE_SETUP:-$HOME/setup.sh}" >/dev/null 2>&1
V=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
H=$(cd "$V/.." && pwd)
CFG=${CFG:-$V/config.toml}
LAUNCHLIB=$(realpath $H/../launchlib)
AIE4_INC=$(realpath $H/../include)
PEANO=$AIETOOLS_ROOT/lnx64.o/tools/peano
export PYTHONPATH=$H/common:$LAUNCHLIB/iron:$PYTHONPATH
D=$V/bench_row/out/$N; mkdir -p $D/gen; cd $D || exit 1
python3 $V/iron/vision_attn_row_design.py --config $CFG --cols $COLS --rows $ROWS --header gen/vision_attn_row_params.hpp || exit 1
python3 $V/iron/vision_attn_design.py --config $CFG --header gen/vision_attn_params.hpp || exit 1
$PEANO/bin/clang++ --target=aie4-none-unknown-elf -O2 -std=c++20 -fstack-size-section -Wno-unknown-attributes \
  -Wno-explicit-specialization-storage-class -I $AIETOOLS_ROOT/include -I$V/kernel -Igen $KFLAGS -c $V/kernel/vision_attn_row.cc -o vision_attn_row.o || exit 1
$PEANO/bin/llvm-size vision_attn_row.o
$PEANO/bin/llvm-objdump -d --no-show-raw-insn vision_attn_row.o > row.c.dis
python3 $V/iron/vision_attn_row_design.py --config $CFG --cols $COLS --rows $ROWS --plain $R,$S > $N.mlir.tmp && mv $N.mlir.tmp $N.mlir || exit 1
aie-opt --aie-create-pathfinder-flows $N.mlir -o routed.mlir || exit 1
if grep -nE "connect<(DMA|Core) : [0-9]+, Switch32|Switch32 : [0-9]+, (DMA|Core) :" routed.mlir; then echo "a data flow is on the 32-bit network"; exit 1; fi
aiecc --tmpdir=project --get-full-elf --peano $PEANO --dump-intermediates -j 8 --full-elf-name=$N.elf $N.mlir || exit 1
g++ -std=c++20 -O2 -march=native -fopenmp -Wno-attributes $V/bench_row/bench_host.cpp -o bench_host.exe -I$V/host -Igen -I$H/include \
  -I$LAUNCHLIB/include -I$AIE4_INC -I/opt/xilinx/xrt/include /opt/xilinx/xrt/lib/libaiebu.a -L/opt/xilinx/xrt/lib -luuid -lxrt_coreutil -lm || exit 1
echo "built $N"
