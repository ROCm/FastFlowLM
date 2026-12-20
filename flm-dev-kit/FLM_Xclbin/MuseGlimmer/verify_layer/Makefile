#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred

include makefiles/common.mk
MODEL_TYPE ?= MUSE_GLIMMER_30B
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

# Query rows per forward pass. L=8 verifies a 7-token MTP draft plus the bonus
# token in one target pass. It is a compile-time constant everywhere -- buffer
# shapes, DMA sizes and lock counts are all baked at build time -- so this one
# knob feeds all three languages: IRON (env), the AIE kernels (-D), the host
# (-D). They cannot be set independently.
L_TOKENS ?= 8
export L_TOKENS

# Query rows the attention CUs score against each streamed KV chunk. The context
# is replayed L_TOKENS / ATTN_G times per pass instead of once per token, so the
# KV traffic drops by ATTN_G; the kv core holds one fp32 y accumulator per token
# of the group. Same three-language rule as L_TOKENS.
ATTN_G ?= 1
export ATTN_G

# Tokens per 8-row score mmul (iron/constants.py). Muse has 8 q heads per kv
# head, which already fills the 8-row mmul, so it is always 1 here.
ATTN_PACK ?= 1
export ATTN_PACK

# The fast Q4_K projection path: the mmul takes the group sums (Q4K_V2) and the
# proj tiles receive x regrouped [col / 8][token][8] (Q4K_XT). The IRON side of
# the regrouping keys off FLM_Q4K_XT, the kernel side off the defines; they must
# match. See kernels/q4_core.h.
FLM_Q4K_XT ?= 1
export FLM_Q4K_XT
ifeq ($(FLM_Q4K_XT),1)
KERNEL_PEANO_EXTRA ?= -DQ4K_V2 -DQ4K_XT
endif

# Debug lever for the a/b stage. The a/b kernel finishes with exp(a * softplus)
# and a tanh-based sigmoid, both approximated in bf16 (a 64-entry linear-approx
# LUT for softplus), which is a much coarser floor than the q8_0 mvm feeding
# them. Build with AB_SKIP_ACTIVATION=1 to make the kernel emit the raw mvm and
# see which of the two the error is in. The host half of this lever (--ab-raw,
# and the a/b report it scored) went with the stage-by-stage bench; bring it back
# from git history if the a/b stage ever needs re-bisecting.
AB_SKIP_ACTIVATION ?= 0

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE} -DL_TOKENS=${L_TOKENS} -DATTN_G=${ATTN_G} -DATTN_PACK=${ATTN_PACK} -DAB_SKIP_ACTIVATION=${AB_SKIP_ACTIVATION}
IRON_ARGS := ${MODEL_TYPE}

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
	export LD_LIBRARY_PATH=/opt/xilinx/xrt/lib && ./$(HOST_C_TARGET) -m ${MODEL_TYPE}

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json
