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

# GLU=1: act 2 (SwiGLU to bfp16) on the cores, y out programmed by the host sequence (call_t::host_y_out)
GLU ?= 0
ifeq ($(GLU),1)
KERNEL_ARGS += -DGEMM_GLU=1
# the flat block loop (strip_pass_f) is ~80 bundles; the post-RA pipeliner gives up above II 60 by default
PEANO_KARGS := -mllvm -aie-postpipeliner-maxii=140
IRON_ARGS += --glu
endif
# GELUX=1 (with GLU=1): act 4, GELU to bfp16 in the next product's x layout (Qwen4/vision_switches)
GELUX ?= 0
ifeq ($(GELUX),1)
KERNEL_ARGS += -DGEMM_GELU_X=1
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


link: ${IRON_BOTH_MLIR_TARGET}


bitstream: ${XCLBIN_TARGETS}


host: ${HOST_C_TARGET}


clean:
	-@rm -rf build/host
	-@rm -rf ${HOST_C_TARGET}


test: $(HOST_C_TARGET)
	export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib && ./$(HOST_C_TARGET)

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json