##===- vision_attn/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
${OP_BLD}/kernel/vision_attn_row.o: ${OP_DIR}/kernel/asm_row/attn_asm.s
ALL_DESIGN_ASMS += ${OP_DIR}/kernel/asm_row/attn_asm.s
