##===- rms_add/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk

test_io:
	$(MAKE) test PKG=rms_noh DESIGN=bf16 CONFIG=${OP_DIR}/io_configs/out_h_none.toml OP_BLD=${OP_DIR}/build/rms_noh ARGS="${ARGS}"
	$(MAKE) test PKG=mxint8_r_mx33 DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/r_mx33.toml OP_BLD=${OP_DIR}/build/mxint8_r_mx33 ARGS="${ARGS}"
	$(MAKE) test PKG=mxint8_no_h DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/out_h_none.toml OP_BLD=${OP_DIR}/build/mxint8_no_h ARGS="${ARGS}"
	$(MAKE) test PKG=mxint8_r_mx33_no_h DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/r_mx33_out_h_none.toml OP_BLD=${OP_DIR}/build/mxint8_r_mx33_no_h ARGS="${ARGS}"
	$(MAKE) test PKG=q8_1_r_q8_1 DESIGN=q8_1 CONFIG=${OP_DIR}/io_configs/r_q8_1.toml OP_BLD=${OP_DIR}/build/q8_1_r_q8_1 ARGS="${ARGS}"
	$(MAKE) test PKG=q8_1_no_h DESIGN=q8_1 CONFIG=${OP_DIR}/io_configs/out_h_none.toml OP_BLD=${OP_DIR}/build/q8_1_no_h ARGS="${ARGS}"
	$(MAKE) test PKG=q8_1_r_q8_1_no_h DESIGN=q8_1 CONFIG=${OP_DIR}/io_configs/r_q8_1_out_h_none.toml OP_BLD=${OP_DIR}/build/q8_1_r_q8_1_no_h ARGS="${ARGS}"
.PHONY: test_io

test_mhc:
	$(MAKE) test PKG=rms_g4_rnone DESIGN=bf16 CONFIG=${OP_DIR}/io_configs/g4_r_none.toml OP_BLD=${OP_DIR}/build/g4_rnone ARGS="${ARGS}"
	$(MAKE) test PKG=rms_g4_scale DESIGN=bf16 CONFIG=${OP_DIR}/io_configs/g4_scale.toml OP_BLD=${OP_DIR}/build/g4_scale ARGS="${ARGS}"
	$(MAKE) test PKG=rms_g4_scale_noh DESIGN=bf16 CONFIG=${OP_DIR}/io_configs/g4_scale_no_h.toml OP_BLD=${OP_DIR}/build/g4_scale_noh ARGS="${ARGS}"
	$(MAKE) test PKG=mx_g4_rnone DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/g4_r_none.toml OP_BLD=${OP_DIR}/build/mx_g4_rnone ARGS="${ARGS}"
	$(MAKE) test PKG=mx_g4_scale DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/g4_scale.toml OP_BLD=${OP_DIR}/build/mx_g4_scale ARGS="${ARGS}"
	$(MAKE) test PKG=mx_g4_scale_rmx DESIGN=mxint8 CONFIG=${OP_DIR}/io_configs/g4_scale_rmx33.toml OP_BLD=${OP_DIR}/build/mx_g4_scale_rmx ARGS="${ARGS}"
.PHONY: test_mhc
