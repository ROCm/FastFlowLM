##===- ops/dqmm/Makefile -----------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# dqmm: prefill's dequant matmul (Q4_K; bf16 for a|b) and the batched MoE's expert jobs.
#   make package    build/pkg/dqmm/: dqmm, dqmm_ab, dqmm_glu, dqmm_glu_m1, dqmm_k4096, dqmm_k512, dqmm_k512_m1 and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := dqmm
PROGRAMS := dqmm dqmm_ab dqmm_glu dqmm_glu_m1 dqmm_k4096 dqmm_k512 dqmm_k512_m1
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
