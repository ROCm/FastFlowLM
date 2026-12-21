#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.

include makefiles/common.mk

DESIGN ?= check_layer
ENABLE_CHESSCC ?= 0
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
FLM_VECTOR_BITS ?= 256

ifeq ($(DESIGN),check_layer)
# 9-row check layer (the shipped design): MODEL = SWEEP_NEXT_EDIT_1_5B or SWEEP_NEXT_EDIT_0_5B
MODEL ?= SWEEP_NEXT_EDIT_1_5B
# CL_REPEAT > 1: the projection math runs that many times per block (timing only, wrong numbers)
CL_REPEAT ?= 1
# CL_ATTN = 1: attention for the 9 rows inside the layer; 0: o-proj input fed by the host (test only)
CL_ATTN ?= 1
# CL_ATTN_FAST = 1: attention operands converted to bfp16 once and reused (same math)
CL_ATTN_FAST ?= 0
# CL_ATTN_FAST_KV = 1: the kv core uses the convert-once path too (needs CL_ATTN_FAST >= 1; slower, kept for reference)
CL_ATTN_FAST_KV ?= 0
# CL_ATT_NB: K/V memtile slots (16 keys each)
CL_ATT_NB ?= 2
# CL_ATTN_C1 = 1: P.V skips the rescale of y when all 8 corrections of a lane group are exactly 1.0. NOT EXACT:
# the emulated fp32 multiply by 1.0 does not return every y unchanged (some 0.5B layer 9/11 and 1.5B rows differ), so 0
CL_ATTN_C1 ?= 0
# CL_ATTN_QKB: Q.K update batching. 1.5B: 2 = 4 lanes at once. 0.5B: 1 = corrections in one exp call, 2 = + 4 heads of a
# row together, 3 = + max as a pairwise tree, 4 = + exp part on the kv core
CL_ATTN_QKB ?= $(if $(filter SWEEP_NEXT_EDIT_0_5B,$(MODEL)),4,2)
# CL_ATT_DEDUP = 1: read K/V heads 0 and 2 only (the cache holds each real KV head twice) and broadcast each to 2 CUs
CL_ATT_DEDUP ?= 0
# CL_KV_SPLIT = 1: K/V write and read by cache region, linear BDs only (any MAX_L; 0 needs region stride
# MAX_L * DK / 4 words <= 2^20: MAX_L <= 8192 for the 1.5B, 16384 for the 0.5B)
CL_KV_SPLIT ?= 1
# CL_ATTN_PROF = 1: profiling build (core timer cycle counts in the first values of output row 0; outputs not exact)
CL_ATTN_PROF ?= 0
ATT_TAG := A$(if $(filter-out 0,$(CL_ATTN_FAST)),F$(CL_ATTN_FAST))$(if $(filter 1,$(CL_ATTN_FAST_KV)),K)$(if $(filter 1,$(CL_ATTN_C1)),C1)$(if $(filter-out 0,$(CL_ATTN_QKB)),B$(CL_ATTN_QKB))$(if $(filter 1,$(CL_ATT_DEDUP)),D)$(if $(filter 1,$(CL_KV_SPLIT)),S)$(if $(filter 1,$(CL_ATTN_PROF)),P)$(if $(filter-out 2,$(CL_ATT_NB)),_NB$(CL_ATT_NB))
# CL_TAG: build folder suffix; _E = the full-pass design (projection cores with the layer / LM head mode RTP)
CL_TAG ?= _E
MODEL_TYPE := CL$(if $(filter 1,$(CL_ATTN)),$(ATT_TAG))_$(MODEL)$(if $(filter-out 1,$(CL_REPEAT)),_X$(CL_REPEAT))$(CL_TAG)
KERNEL_GLOB := cl_*.cc
XCLBIN_NAME := check_layer.xclbin
KERNEL_ARGS := -DMODEL_TYPE=$(MODEL) -DFLM_VECTOR_BITS=${FLM_VECTOR_BITS} -DCL_ROWS=9 -DCL_REPEAT=$(CL_REPEAT) -DCL_ATTN_FAST=$(CL_ATTN_FAST) -DCL_ATTN_FAST_KV=$(CL_ATTN_FAST_KV) -DCL_ATTN_C1=$(CL_ATTN_C1) -DCL_ATTN_QKB=$(CL_ATTN_QKB) -DCL_ATTN_PROF=$(CL_ATTN_PROF)
IRON_ARGS :=
export CL_MODEL := $(MODEL)
export CL_ROWS := 9
export CL_ATTN
export CL_ATT_NB
export CL_ATT_DEDUP
export CL_KV_SPLIT
export CL_ATTN_QKB
else
# VARIANT: 0 = REF1 (decode's L=1 kernel), 1 = LOOP9 (L=1 code per row), 2 = SHARED9 (shared conversion)
VARIANT ?= 0
L ?= 1
K ?= 1536
ROWS_PER_PASS ?= 3
COMPUTE_REPEAT ?= 1
INNER_UNROLL ?= 1
PASS_SPLIT ?= 333
CONV_UNROLL ?= 4
W_SLOTS_A ?= 2
UNITS_PER_SLOT_A ?= 1
MODEL_TYPE := V$(VARIANT)_L$(L)_K$(K)_R$(ROWS_PER_PASS)_X$(COMPUTE_REPEAT)_I$(INNER_UNROLL)_P$(PASS_SPLIT)C$(CONV_UNROLL)_S$(W_SLOTS_A)U$(UNITS_PER_SLOT_A)_T$(STACK)
KERNEL_GLOB := qmm.cc
XCLBIN_NAME := proj.xclbin

KERNEL_ARGS := -DMODEL_TYPE=SWEEP_NEXT_EDIT_1_5B -DFLM_VECTOR_BITS=${FLM_VECTOR_BITS} \
	-DVARIANT=$(VARIANT) -DL_TOKENS=$(L) -DK_DIM=$(K) -DROWS_PER_PASS=$(ROWS_PER_PASS) -DCOMPUTE_REPEAT=$(COMPUTE_REPEAT) -DINNER_UNROLL=$(INNER_UNROLL) -DPASS_SPLIT=$(PASS_SPLIT) -DCONV_UNROLL=$(CONV_UNROLL)
IRON_ARGS :=
export CHK_L := $(L)
export CHK_K := $(K)
STACK ?= 8192
export CHK_STACK := $(STACK)
export CHK_W_SLOTS_A := $(W_SLOTS_A)
export CHK_UNITS_PER_SLOT_A := $(UNITS_PER_SLOT_A)
endif

include makefiles/kernel.mk
include makefiles/bitstream.mk
include makefiles/host.mk

.PHONY: all kernel bitstream host clean
all: bitstream host
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN_TARGETS}
host: ${HOST_C_TARGET}
clean:
	-@rm -rf build/host
	-@rm -rf ${HOST_C_TARGET}
