##===- dqmm/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# dqmm: prefill's dequant matmul (Q4_K; bf16 for a|b) and the batched MoE's expert jobs.
#   make package    build/pkg/dqmm/: dqmm (the run-time image, L1-fed: K, M tiles 1, 2, 4 and GLU are words of the call), dqmm_s (the run-time
#                   stream image: K, the group of 256 or 512 rows, GLU, N and L are words of the call), dqmm_k (the run-time image with
#                   streamed K: x goes through the mem tile in K parts, no limit on K), dqmm_ab (bf16 alpha | beta) and
#                   include/ (the op's header). In ../deprecated/dqmm (README): the static programs that the two images replaced.
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options to each test)
#   make host       only the tests' hosts
#   make trace      build/trace/<program>/studio.html (TRACE_PROGRAM=<p> KERNEL_SRCS=<kernel/p.cc>)
#   make dataflow   build/trace/<program>/dataflow.html: routes and locks of that build
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := dqmm
PROGRAMS := dqmm dqmm_ab dqmm_s dqmm_k
# make STAGE_D_AB=1: also the six old static stream programs dqmm_o* (the A/B timing and the bit-equality references of test_dqmm_s). Not in the
# product: copy the files from ../deprecated/dqmm/stage_d_ab/ first.
ifdef STAGE_D_AB
PROGRAMS += dqmm_o dqmm_o_l256 dqmm_o_k4096 dqmm_o_k512 dqmm_o_glu dqmm_o_glu_l256
endif
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
