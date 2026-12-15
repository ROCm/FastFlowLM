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
# TEXT_W16_GEGLU: TEXT_W16 with tanh GELU as the GLU gate activation (acts 3 / 5)
ifeq ($(MODEL_TYPE),TEXT_W16_GEGLU)
KERNEL_ARGS += -DACC16_WBFP=1 -DACC16_XBFP=1 -DACC16_GLU_GELU=1
IRON_ARGS := TEXT_W16
endif
# SHARE: the text build with each Q4_K block dequantised once per column (cores split n)
ifeq ($(MODEL_TYPE),SHARE)
KERNEL_ARGS += -DACC16_SHARE=1
# the act 6 history buffer takes the last free 768 B of each core's memory: no room for jump tables in .rodata
ifneq ($(ENABLE_CHESSCC),1)
KERNEL_ARGS += -fno-jump-tables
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