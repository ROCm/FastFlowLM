#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# Modified by Alfred

include makefiles/common.mk
MODEL_TYPE ?= BONSAI_8B

# This directory builds with Peano by default; ENABLE_CHESSCC=1 selects chess.
ENABLE_CHESSCC ?= 0
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

# Widest vector op the elementwise kernel helpers may emit (128/256/512).
# 256 keeps the tree off the 512-bit load/store/mac forms; set 512 to
# restore the full-register versions. aie::mmul shapes are unaffected.
FLM_VECTOR_BITS ?= 256

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE} -DFLM_VECTOR_BITS=${FLM_VECTOR_BITS}
IRON_ARGS := ${MODEL_TYPE}

# Timing experiment only (outputs are wrong): STUB=proj|attn|qk|kv|l|fv|all skips the core
# math but keeps every lock and DMA. See "Hy-MT2 copy" in README.md.
STUB ?=
# Probe builds. PROBE=rawx (accuracy only) makes the lm_head mode skip the final RMS norm, so the
# logits are the plain matvec W x (host/bench_decode.cpp --check-q1).
PROBE ?=
BUILD_NAME := ${MODEL_TYPE}$(if ${STUB},_stub_${STUB})$(if ${PROBE},_probe_${PROBE})
ifeq (${PROBE},rawx)
KERNEL_ARGS += -DDECODE_PROBE_RAW_LM_HEAD_X
endif
# Q1_0 only: 32 x 256 blocks per weight buffer (kernel QMM_X_PER_W, IRON col block 256 * Q1_XW)
Q1_XW ?= 1
export Q1_XW
ifeq (${MODEL_TYPE},BONSAI_8B)
KERNEL_ARGS += -DQMM_X_PER_W=${Q1_XW}
ifneq (${Q1_XW},1)
BUILD_NAME := ${BUILD_NAME}_xw${Q1_XW}
endif
endif
# K/V format of the attention cores: bfp16 (host-packed bfp16 chunks + the newest chunk
# bf16) or bf16 (plain bf16 K/V, the reference build for the bit-identical check).
KV ?= bfp16
export KV
ifeq (${KV},bf16)
KERNEL_ARGS += -DDECODE_KV_BF16
BUILD_NAME := ${BUILD_NAME}_kvbf16
endif
# Rounding of the attention cores' conversions: even (round to nearest even, the default) or
# floor (the hardware default, the old behaviour; for comparison only).
ATTN_ROUND ?= even
ifeq (${ATTN_ROUND},floor)
KERNEL_ARGS += -DDECODE_ATTN_ROUND_FLOOR
BUILD_NAME := ${BUILD_NAME}_attnfloor
endif
# Same for the glu, rope and rms_residual cores (round to nearest even by default). ELEM_FLOOR
# lists the cores that keep floor, e.g. ELEM_FLOOR="glu rope rms" = the old behaviour.
ELEM_FLOOR ?=
ifneq ($(filter glu,${ELEM_FLOOR}),)
KERNEL_ARGS += -DDECODE_GLU_ROUND_FLOOR
endif
ifneq ($(filter rope,${ELEM_FLOOR}),)
KERNEL_ARGS += -DDECODE_ROPE_ROUND_FLOOR
endif
ifneq ($(filter rms,${ELEM_FLOOR}),)
KERNEL_ARGS += -DDECODE_RMS_ROUND_FLOOR
endif
ifneq ($(strip ${ELEM_FLOOR}),)
elem_floor_empty :=
elem_floor_space := ${elem_floor_empty} ${elem_floor_empty}
BUILD_NAME := ${BUILD_NAME}_floor_$(subst ${elem_floor_space},_,$(strip ${ELEM_FLOOR}))
endif
# Timing only: PROBE=x3 runs the weight math three times per block (outputs wrong).
ifeq (${PROBE},x3)
KERNEL_ARGS += -DDECODE_PROBE_REPEAT=3
endif
ifneq ($(filter proj all,${STUB}),)
KERNEL_ARGS += -DDECODE_STUB_PROJ
endif
ifneq ($(filter attn all,${STUB}),)
KERNEL_ARGS += -DDECODE_STUB_ATTN
endif
ifeq (${STUB},qk)
KERNEL_ARGS += -DDECODE_STUB_QK
endif
ifeq (${STUB},kv)
KERNEL_ARGS += -DDECODE_STUB_KV
endif
ifeq (${STUB},l)
KERNEL_ARGS += -DDECODE_STUB_L
endif
ifeq (${STUB},fv)
KERNEL_ARGS += -DDECODE_STUB_FV
endif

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
	./$(HOST_C_TARGET) --xclbin build/${MODEL_TYPE}/xclbins/layer.xclbin

route: ${IRON_BOTH_MLIR_TARGET}
	mkdir -p routes
	aie-opt --aie-create-pathfinder-flows --aie-find-flows ${<} | aie-translate --aie-flows-to-json > ./routes/route.json
	python visualize.py -j ./routes/route.json
