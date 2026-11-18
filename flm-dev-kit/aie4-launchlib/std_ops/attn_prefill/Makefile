##===- attn_prefill/Makefile -------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# attn_prefill: prefill's attention: L rows against the cache. The program is attn_prefill_row. The old program
# attn_prefill (16 q rows a core) is in ../deprecated/attn_prefill since 2026-11-12.
#   make package    build/pkg/attn_prefill/: attn_prefill_row and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
#   make trace      build/trace/attn_prefill_row/studio.html (+ summary.txt, funcs.txt): 256 @ 1000, column 0
#   make dataflow   build/trace/attn_prefill_row/dataflow.html: the routes and locks (no run)
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := attn_prefill
PROGRAMS := attn_prefill_row
TRACE_PROGRAM ?= attn_prefill_row
# the chain case of the test (qk_norm_rope -> attn_prefill_row) also runs the qk_norm_rope program: the chain has the
# default numbers, so only with the default config
ifeq ($(abspath $(or ${CONFIG},$(dir $(lastword $(MAKEFILE_LIST)))config.toml)),$(abspath $(dir $(lastword $(MAKEFILE_LIST)))config.toml))
TEST_OPS := qk_norm_rope
endif
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# attn_prefill_row.cc includes its asm leaves (kernel/asm_row/attn_asm.s, made by kernel/asm_row/gen_attn_asm.py). They are
# not in kernel/asm/: op.mk links each kernel/asm/*.s into each kernel.
${OP_BLD}/kernel/attn_prefill_row.o: ${OP_DIR}/kernel/asm_row/attn_asm.s ${OP_DIR}/kernel/asm_row/fin_asm.s
