##===- mm/Makefile -----------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# mm: y = x W^T with bf16 W (dequant's output), W held in the mem tiles, on all 12 cores.
#   make package    build/pkg/mm/: mm (K 2048), mm_k4096, mm_glu, mm_k512 (x read once for every
#                   column), mm_cols, mm_glu_cols, mm_k512_cols (x per column) and include/
#   make test       against dqmm (bit-exact) and the CPU, timed against dqmm (ARGS="..." passes options)
#   make host       only the test's host
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := mm
PROGRAMS := mm mm_cols mm_k4096 mm_glu mm_glu_cols mm_k512 mm_k512_cols
TEST_OPS := dequant dqmm
# every program is one design (iron/mm_aie.py); <v>_cols has <v>'s knobs, x per column
mm_cols_DESIGN := mm_design.h
mm_glu_cols_DESIGN := mm_glu_design.h
mm_k512_cols_DESIGN := mm_k512_design.h
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# the kernel is dqmm's, bf16 W (dqmm/kernel/dqmm.cc)
KERNEL_ARGS := -I${HOME_DIR}/dqmm/kernel
