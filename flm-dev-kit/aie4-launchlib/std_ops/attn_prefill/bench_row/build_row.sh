#!/bin/bash
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# usage: build_row.sh <name> <nd> [gen_attn_asm.py args]   builds out/<name>/<name>.elf (one core, leaves of attn_prefill_row)
N=$1; ND=$2; shift; shift
GEN_ARGS=("$@")   # env.sh clears the positional parameters
source "${AIE_SETUP:-$HOME/setup.sh}" >/dev/null 2>&1
set -- "${GEN_ARGS[@]}"
P=${BENCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
D=$P/out/$N; mkdir -p $D; cd $D
PEANO=$AIETOOLS_ROOT/lnx64.o/tools/peano
export PEANO_BIN=$PEANO/bin
python3 $P/gen_attn_asm.py "$@" -o $D/attn_asm.s || exit 1
$PEANO/bin/clang++ --target=aie4-none-unknown-elf -O2 -std=c++20 -fstack-size-section -Wno-unknown-attributes \
  -Wno-explicit-specialization-storage-class -I $AIETOOLS_ROOT/include -c $P/bench_row.cc -o bench.c.o || exit 1
$PEANO/bin/clang++ --target=aie4-none-unknown-elf -c $D/attn_asm.s -o asm.o || exit 1
$PEANO/bin/ld.lld -r bench.c.o asm.o -o bench.o || exit 1
$PEANO/bin/llvm-size bench.o asm.o bench.c.o
python3 $P/bench_row_design.py --nd $ND > $N.mlir.tmp && mv $N.mlir.tmp $N.mlir || exit 1
aiecc --tmpdir=project --get-full-elf --peano $PEANO --dump-intermediates -j 4 --full-elf-name=$N.elf $N.mlir || exit 1
[ $P/bench_row_host.exe -nt $P/bench_row_host.cpp ] || g++ -O2 -std=c++20 $P/bench_row_host.cpp -o $P/bench_row_host.exe -I/opt/xilinx/xrt/include -L/opt/xilinx/xrt/lib -lxrt_coreutil -pthread || exit 1
echo "built $N"
