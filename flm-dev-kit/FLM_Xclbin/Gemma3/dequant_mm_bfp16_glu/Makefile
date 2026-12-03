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
# MODEL_TYPE=<name>_STUB builds the data floor: same locks and DMA, no math (README "Stub build")
ifneq ($(filter %_STUB,$(MODEL_TYPE)),)
KERNEL_ARGS += -DKERNEL_STUB
endif
# MODEL_TYPE=<name>_M64[...] gives each core row 64 batch rows instead of 128: a pass is 256 rows, not 512 (README "256-row passes")
ifneq ($(findstring _M64,$(MODEL_TYPE)),)
KERNEL_ARGS += -DNPU_M_TILE_ROWS=64
endif
# MODEL_TYPE=<name>_M32[...]: 32 batch rows per core row, a pass is 128 rows (README "128-row passes")
ifneq ($(findstring _M32,$(MODEL_TYPE)),)
KERNEL_ARGS += -DNPU_M_TILE_ROWS=32
endif
IRON_ARGS := ${MODEL_TYPE}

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

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json