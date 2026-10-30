##===- ops/attn_fused/Makefile -----------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# attn_fused: decode's full attention in one call: q/k norm, rope, K/V into the cache, attention, gate.
#   make package    build/pkg/attn_fused/: attn_fused and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := attn_fused
PROGRAMS := attn_fused
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
