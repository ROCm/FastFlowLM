##===- vision_attn/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
${OP_BLD}/kernel/vision_attn_row.o: ${OP_DIR}/kernel/asm_row/attn_asm.s ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
${OP_BLD}/kernel/vision_attn_fused_ck.o: ${OP_DIR}/kernel/vision_attn_fused_common.hpp ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
${OP_BLD}/kernel/vision_attn_fused_cv.o: ${OP_DIR}/kernel/vision_attn_fused_common.hpp ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
${OP_BLD}/kernel/vision_attn_fused_cn.o: ${OP_DIR}/kernel/vision_attn_fused_common.hpp ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
ALL_DESIGN_ASMS += ${OP_DIR}/kernel/asm_row/attn_asm.s ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
${OP_BLD}/kernel/vision_attn_ovlp_pack.o: ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
${OP_BLD}/kernel/vision_attn_ovlp_cn.o: ${OP_DIR}/kernel/vision_attn_fused_common.hpp ${OP_DIR}/kernel/asm_row/attn_asm_fast.s
