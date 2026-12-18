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

# Q1_W7=1 (default): the split build with one tile per block, scales rounded to 7 significant bits (prefill only).
# Q1_W7=0: exact two-tile weight split (kernel/q1_split.h); needs every scale to be a bf16 number.
# Q1_SPLIT=0: the scale-pass build (also turns Q1_W7 off). Switch in a clean tree (make clean_all): the build
# stamps do not see the flags.
ifeq ($(Q1_SPLIT),0)
Q1_W7 ?= 0
endif
Q1_W7 ?= 1
ifeq ($(Q1_W7),1)
override Q1_SPLIT := 1
KERNEL_ARGS += -DQ1_W7=1
endif
Q1_SPLIT ?= 1
ifeq ($(Q1_SPLIT),1)
KERNEL_ARGS += -DQ1_SPLIT=1
endif
export Q1_SPLIT Q1_W7

ITERATION ?= 1

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk


.PHONY: run all kernel link bitstream clean_all instructions
all: ${XCLBIN_TARGET} ${INSTS_TARGET}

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







route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json