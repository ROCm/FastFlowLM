##===- ops/conv1d/Makefile ---------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# conv1d: the linear layers' causal conv1d (prefill).
#   make package    build/pkg/conv1d/: conv1d and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := conv1d
PROGRAMS := conv1d
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
