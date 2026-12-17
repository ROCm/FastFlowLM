#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred

include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

MODEL_TYPE ?= TEXT_W16_GEGLU
ifneq ($(MODEL_TYPE),TEXT_W16_GEGLU)
$(error mm_eg2 builds only MODEL_TYPE=TEXT_W16_GEGLU)
endif
# TEXT_W16_GEGLU: bfp16 weights pre-packed by the host, bfp16 x, tanh GELU as the GLU gate activation (acts 3 / 5);
# the IRON design is the TEXT_W16 one with x of core columns 4-7 from the odd memtiles (tall rounds)
KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE} -DACC16_WBFP=1 -DACC16_XBFP=1 -DACC16_GLU_GELU=1
IRON_ARGS := TEXT_W16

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