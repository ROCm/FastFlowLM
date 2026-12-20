#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
#
# Muse-Glimmer-1.5-30B verify lm_head: the Q4_K lm_head over 8 tokens on 32 cores,
# taken from Qwen3_5/lm_head8 and sized for D 6656 and a 202048-token vocabulary;
# reads the decode lm_head's weight buffer (../lm_head_npu_bin) as it is.

include makefiles/common.mk
MODEL_TYPE ?= MUSE_GLIMMER_30B_Q4K
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE}
IRON_ARGS := ${MODEL_TYPE}
# hidden size, vocabulary, and the K passes (kernel/qmm8.cc): 8 tokens' x does not fit in one core
LMH_ARGS := -DLMH_D=6656 -DLMH_VOCAB=202048 -DLMH_KPASS=3
KERNEL_ARGS += ${LMH_ARGS}

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

# Host makefile
include makefiles/host.mk
CXX_FLAGS += ${LMH_ARGS} -DLMH_MODEL_TYPE=\"${MODEL_TYPE}\"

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
	-@rm -rf build/run.exe
	-@rm -rf ${HOST_C_TARGET}



test: $(HOST_C_TARGET)
	export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib && ./$(HOST_C_TARGET) -m ${MODEL_TYPE}

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json
