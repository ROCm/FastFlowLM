##===- vision_attn/Makefile --------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# vision_attn: the vision tower's attention.
#   make package    build/pkg/vision_attn/: vision_attn_row and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := vision_attn
PROGRAMS := vision_attn_row
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# vision_attn_row.cc includes its asm leaves (kernel/asm_row/attn_asm.s, made by kernel/asm_row/gen_attn_asm.py).
# They are not in kernel/asm/: op.mk links each kernel/asm/*.s into each kernel.
${OP_BLD}/kernel/vision_attn_row.o: ${OP_DIR}/kernel/asm_row/attn_asm.s
