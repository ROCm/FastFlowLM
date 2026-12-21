#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
#
# Muse-Glimmer-1.5-30B decode lm_head: final RMS norm + the Q4_K lm_head GEMV on
# 32 cores (8 columns x 4 rows). Taken from Qwen3_5/lm_head_npu_bin's Q4_K build
# (same kernel and data movement), sized for D 6656 and a 202048-token vocabulary.

include makefiles/common.mk
MODEL_TYPE ?= MUSE_GLIMMER_30B
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE}
IRON_ARGS := ${MODEL_TYPE}

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

.PHONY: all kernel link bitstream clean clean_all instructions
all: ${XCLBIN_TARGETS}

clean_all:
	-@rm -rf build
	-@rm -rf log
	-@rm -rf trace*
	-@rm -rf routes

kernel: ${KERNEL_OBJS}

instructions: ${INSTS_TARGETS}

link: ${MLIR_TARGET}

bitstream: ${XCLBIN_TARGETS}

clean:
	-@rm -rf build
