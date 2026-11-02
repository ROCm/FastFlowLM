##===- attn_fused/Makefile ---------------------------------------------===##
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
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# The attention math is the one of attn (attn/kernel/attn_core.hpp).
KERNEL_ARGS := -I${HOME_DIR}/attn/kernel
${KERNEL_OBJS}: $(wildcard ${HOME_DIR}/attn/kernel/*.hpp)
