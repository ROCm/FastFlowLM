##===- attn_prefill/Makefile ----------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
##===----------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk

KERNEL_HDRS += ${OP_DIR}/kernel/asm_row/attn_asm.s ${OP_DIR}/kernel/asm_row/fin_asm.s \
               ${OP_DIR}/kernel/asm_mx/attn_asm.s ${OP_DIR}/kernel/asm_mx/attn_asm_s.s

${OP_BLD}/kernel/attn_prefill_row.o: ${OP_DIR}/kernel/asm_row/attn_asm.s ${OP_DIR}/kernel/asm_row/fin_asm.s
${OP_BLD}/kernel/attn_prefill_mx.o: ${OP_DIR}/kernel/asm_mx/attn_asm.s ${OP_DIR}/kernel/asm_row/fin_asm.s
${OP_BLD}/kernel/attn_prefill_mx_s.o: ${OP_DIR}/kernel/asm_mx/attn_asm_s.s ${OP_DIR}/kernel/asm_row/fin_asm.s
${OP_BLD}/kernel/attn_prefill_q8.o: ${OP_DIR}/kernel/asm_row/attn_asm.s ${OP_DIR}/kernel/asm_row/fin_asm.s
${OP_BLD}/kernel/attn_prefill_q8.o: KERNEL_ARGS += -Oz
