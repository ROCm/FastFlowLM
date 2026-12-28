#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred
#
# Portions of this file consist of AI-generated content.
#
# EXAONE 3.5 prefill matmul: the 512 x 1024 round of dequant_mm_bfp16_acc16_512x1024 (SHARE build) reading the
# decode layers' Q8_0 weights in place (32 rows x 256 k blocks of 8704 B, kernel/dequant_mm_share.h).

include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS := -DACC16_SHARE=1 -DACC16_Q8_0=1
IRON_ARGS := SHARE_Q8_0
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables -mllvm --aie-force-postpipeliner
endif

ITERATION ?= 1

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

.PHONY: all kernel link bitstream clean clean_all instructions
all: ${XCLBIN_TARGET} ${INSTS_TARGET}

clean_all:
	-@rm -rf build
	-@rm -rf log

kernel: ${KERNEL_OBJS}

instructions: ${INSTS_TARGETS}

link: ${MLIR_TARGET}

bitstream: ${XCLBIN_TARGETS}

clean: clean_all
