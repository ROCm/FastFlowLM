##===- rms_add/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk

test_io:
	$(MAKE) test PKG=rms_noh DESIGN=bf16 CONFIG=${OP_DIR}/io_configs/out_h_none.toml OP_BLD=${OP_DIR}/build/rms_noh ARGS="${ARGS}"
	$(MAKE) test PKG=rms_post_mx DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/r_mx36.toml OP_BLD=${OP_DIR}/build/rms_post_mx ARGS="${ARGS}"
	$(MAKE) test PKG=rms_noh_mx DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/out_h_none.toml OP_BLD=${OP_DIR}/build/rms_noh_mx ARGS="${ARGS}"
	$(MAKE) test PKG=rms_post_noh_mx DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/r_mx36_out_h_none.toml OP_BLD=${OP_DIR}/build/rms_post_noh_mx ARGS="${ARGS}"
.PHONY: test_io
