##===- rms_gated/Makefile ----------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# rms_gated: y = rmsnorm(o) w silu(z) for each head, over L rows.
#   make package    build/pkg/rms_gated/: rms_gated and include/ (the op's headers)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
#   make package CONFIG=PATH OP_BLD=DIR   the same for other model numbers
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := rms_gated
PROGRAMS := rms_gated
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
