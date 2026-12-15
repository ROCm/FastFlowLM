#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# parakeet_tdt TDT greedy loop on the array (dec_loop.xclbin: paths (a)/(b); dec_loop_e.xclbin: path E')

include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE}
IRON_ARGS := ${MODEL_TYPE}

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

# Host makefile (run.exe: the loop test)
include makefiles/host.mk

.PHONY: all kernel link bitstream host clean clean_all instructions
all: ${XCLBIN_TARGETS} ${HOST_C_TARGET}

clean_all:
	-@rm -rf build
	-@rm -rf *.exe

kernel: ${KERNEL_OBJS}

instructions: ${INSTS_TARGETS}

link: ${IRON_BOTH_MLIR_TARGET}

bitstream: ${XCLBIN_TARGETS}

host: ${HOST_C_TARGET}

clean:
	-@rm -rf build/host
	-@rm -rf ${HOST_C_TARGET}
