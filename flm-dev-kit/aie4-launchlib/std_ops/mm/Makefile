##===- mm/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

TEST_INCLUDES = ${ENGINE_DIR}/engine
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
${OP_BLD}/trace_mm.exe:
	@echo "mm: make trace is not built for the run-time images; make dataflow works"; exit 1
