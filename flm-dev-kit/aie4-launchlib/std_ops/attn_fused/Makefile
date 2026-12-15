##===- attn_fused/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
FLAG_CONFIGS := norm_gate norm_nogate nonorm_gate nonorm_nogate
test_flags:
	for f in ${FLAG_CONFIGS}; do \
		$(MAKE) test PKG=${PKG} DESIGN=${DESIGN} CONFIG=${OP_DIR}/flag_configs/$$f.toml OP_BLD=${OP_DIR}/build/${PKG}_flags/$$f ARGS="${ARGS}" || exit 1; \
	done
.PHONY: test_flags
