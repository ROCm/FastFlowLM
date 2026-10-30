##===- mm/Makefile -----------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# mm: y = x W^T with bf16 W (dequant's output), W held in the mem tiles, on all 12 cores.
#   make package    build/pkg/mm/: mm (x read once, for every column), mm_cols (x per column) and include/
#   make test       against dqmm (bit-exact) and the CPU, timed against dqmm (ARGS="..." passes options)
#   make host       only the test's host
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := mm
PROGRAMS := mm mm_cols
TEST_OPS := dequant dqmm
# both programs are one design (iron/mm_aie.py), x shared or not
mm_cols_DESIGN := mm_design.h
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# the kernel is dqmm's, bf16 W (dqmm/kernel/dqmm.cc)
KERNEL_ARGS := -I${HOME_DIR}/dqmm/kernel
