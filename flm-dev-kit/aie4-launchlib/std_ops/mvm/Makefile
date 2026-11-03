##===- mvm/Makefile ----------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# mvm: decode's Q4_K matrix-vector products (projections, lm_head), rms_add in front optional.
#   make package    build/pkg/mvm/: mvm, mvm_glu and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := mvm
PROGRAMS := mvm mvm_glu
# the tests also run these ops' programs
TEST_OPS := rms_add
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
