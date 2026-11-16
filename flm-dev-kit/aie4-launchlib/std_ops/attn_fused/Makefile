##===- attn_fused/Makefile ---------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# attn_fused: decode's full attention in one call: (q/k norm), rope, K/V into the cache, attention, (gate).
#   make package     build/pkg/attn_fused/: attn_fused_s and include/ (the op's header)
#   make test        the test on the NPU against the CPU reference (ARGS="..." passes options)
#   make test_flags  make test for the 4 combinations of HAS_QK_NORM and HAS_GATE (flag_configs/*.toml);
#                    4 builds in build/flags/
#   make host        only the test's host
#   make trace       build/trace/attn_fused_s/studio.html (+ summary.txt, funcs.txt): the call at TRACE_POS, the 5 cores of kv head 0 (trace.toml)
#   make dataflow    build/trace/attn_fused_s/dataflow.html: the routes and locks (no run)
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := attn_fused
PROGRAMS := attn_fused_s
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# The attention math is the op's own (kernel/attn_core.hpp). No include path to another op.

# One config for each combination of the flags (config.toml is norm + gate). Each has its own build folder.
FLAG_CONFIGS := norm_gate norm_nogate nonorm_gate nonorm_nogate
test_flags:
	for f in ${FLAG_CONFIGS}; do \
		echo "=== $$f"; \
		$(MAKE) test CONFIG=${OP_DIR}/flag_configs/$$f.toml OP_BLD=${OP_DIR}/build/flags/$$f ARGS="${ARGS}" || exit 1; \
	done
.PHONY: test_flags
