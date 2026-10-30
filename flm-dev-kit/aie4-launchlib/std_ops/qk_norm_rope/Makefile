##===- ops/qk_norm_rope/Makefile ---------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# qk_norm_rope: prefill's q / k norm and rope, K / V into the cache.
#   make package    build/pkg/qk_norm_rope/: qk_norm_rope and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := qk_norm_rope
PROGRAMS := qk_norm_rope
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
