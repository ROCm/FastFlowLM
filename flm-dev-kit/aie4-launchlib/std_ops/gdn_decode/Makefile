##===- ops/gdn_decode/Makefile -----------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# gdn_decode: decode's gated DeltaNet: conv1d, a|b, the delta rule, the gated norm.
#   make package    build/pkg/gdn_decode/: gdn_decode and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := gdn_decode
PROGRAMS := gdn_decode
# the tests also run these ops' programs
TEST_OPS := conv1d
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
