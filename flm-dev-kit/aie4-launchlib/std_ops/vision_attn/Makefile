##===- ops/vision_attn/Makefile ----------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# vision_attn: the vision tower's attention.
#   make package    build/pkg/vision_attn/: vision_attn and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := vision_attn
PROGRAMS := vision_attn
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
