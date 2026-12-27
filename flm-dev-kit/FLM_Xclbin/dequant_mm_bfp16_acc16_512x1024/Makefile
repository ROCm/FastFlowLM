#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred

include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE}
IRON_ARGS := ${MODEL_TYPE}
# VISION: bf16 weights pre-packed by the host into bfp16 tiles, with a bias (no Q4_K dequantisation)
ifeq ($(MODEL_TYPE),VISION)
KERNEL_ARGS += -DACC16_WBFP=1
endif
# TEXT_W16: the VISION weights with the TEXT bfp16 x (act 5 GLU and x_hid chains)
ifeq ($(MODEL_TYPE),TEXT_W16)
KERNEL_ARGS += -DACC16_WBFP=1 -DACC16_XBFP=1
endif
# SHARE: the text build with each Q4_K block dequantised once per column (cores split n)
ifeq ($(MODEL_TYPE),SHARE)
KERNEL_ARGS += -DACC16_SHARE=1
# the act 6 history buffer takes the last free 768 B of each core's memory: no room for jump tables in .rodata
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables -mllvm --aie-force-postpipeliner
endif
endif
# SHARE_Q4_0: SHARE build for Q4_0 blocks (5120 B: bf16 scale[8][32], bf16 min[8][32], signed int4 q[2][256][8])
ifeq ($(MODEL_TYPE),SHARE_Q4_0)
KERNEL_ARGS += -DACC16_SHARE=1 -DACC16_Q4_0=1
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables -mllvm --aie-force-postpipeliner
endif
endif
# SHARE_Q4_1: SHARE build for Q4_1 blocks (5120 B: bf16 scale[8][32], bf16 min[8][32], unsigned uint4 q[2][256][8], GELU-GLU)
ifeq ($(MODEL_TYPE),SHARE_Q4_1)
KERNEL_ARGS += -DACC16_SHARE=1 -DACC16_Q4_0=1 -DACC16_Q4_1=1
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables -mllvm --aie-force-postpipeliner
endif
endif
ifeq ($(MODEL_TYPE),SHARE_Q4_1_GLU)
KERNEL_ARGS += -DACC16_SHARE=1 -DACC16_Q4_0=1 -DACC16_Q4_1=1
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables -mllvm --aie-force-postpipeliner
endif
endif
# SHARE_Q8_0: SHARE build for Qwen4 decode Q8_0 units (2 x 4736 B per core per k-slice: 16 rows x 256 k each)
ifeq ($(MODEL_TYPE),SHARE_Q8_0)
KERNEL_ARGS += -DACC16_SHARE=1 -DACC16_Q8_0=1
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables -mllvm --aie-force-postpipeliner
endif
endif

ITERATION ?= 1

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

# Host makefile
include makefiles/host.mk

.PHONY: run all kernel link bitstream host clean clean_all instructions
all: ${XCLBIN_TARGET} ${INSTS_TARGET} ${HOST_C_TARGET}

clean_all:
	-@rm -rf build 
	-@rm -rf log
	-@rm -rf *.exe
	-@rm -rf trace*
	-@rm -rf routes



kernel: ${KERNEL_OBJS}


instructions: ${INSTS_TARGETS}


link: ${MLIR_TARGET} 


bitstream: ${XCLBIN_TARGETS}


host: ${HOST_C_TARGET}


clean:
	-@rm -rf build/host
	-@rm -rf ${HOST_C_TARGET}


test: $(HOST_C_TARGET)
	export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib && ./$(HOST_C_TARGET)