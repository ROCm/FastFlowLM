#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Modified by Alfred
# Portions of this file consist of AI-generated content.

include makefiles/common.mk
MODEL_TYPE ?= EXAONE_2_4B

# This directory builds with Peano by default; ENABLE_CHESSCC=1 selects chess.
ENABLE_CHESSCC ?= 0
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

# Widest vector op the elementwise kernel helpers may emit (128/256/512).
# 256 keeps the tree off the 512-bit load/store/mac forms; set 512 to
# restore the full-register versions. aie::mmul shapes are unaffected.
FLM_VECTOR_BITS ?= 256

KERNEL_ARGS := -DMODEL_TYPE=${MODEL_TYPE} -DFLM_VECTOR_BITS=${FLM_VECTOR_BITS}
IRON_ARGS := ${MODEL_TYPE}

# Kernel makefile
include makefiles/kernel.mk

# Bitstream makefile
include makefiles/bitstream.mk

.PHONY: all kernel bitstream clean clean_all
all: bitstream

kernel: ${KERNEL_OBJS}

bitstream: ${XCLBIN_TARGETS}

clean clean_all:
	-@rm -rf build log
