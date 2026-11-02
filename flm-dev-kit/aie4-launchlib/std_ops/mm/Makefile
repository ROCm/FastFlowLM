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
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# The kernel is the panel kernel of dqmm (dqmm/kernel/dqmm_panel.hpp), BF16W 1.
KERNEL_ARGS := -I${HOME_DIR}/dqmm/kernel
${KERNEL_OBJS}: $(wildcard ${HOME_DIR}/dqmm/kernel/*.hpp)
# The design takes the panel numbers from the dqmm design.
${GEN_HDRS} $(foreach p,${PROGRAMS},${OP_BLD}/$(p)/$(p).mlir): ${HOME_DIR}/dqmm/iron/dqmm_design.py
