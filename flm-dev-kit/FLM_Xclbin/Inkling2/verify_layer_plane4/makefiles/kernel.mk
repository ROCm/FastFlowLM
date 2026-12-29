# common.mk
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# Created by Alfred

# Kernel stuff
KERNEL_O_DIR := build/$(MODEL_TYPE)/kernel
KERNEL_SRCS := $(wildcard ${HOME_DIR}/kernel/*.cc)
KERNEL_OBJS := $(patsubst ${HOME_DIR}/kernel/%.cc, ${KERNEL_O_DIR}/%.o, $(KERNEL_SRCS))
# Shared kernel headers (FLM_Xclbin/common/kernel): the geometry-parameterised
# TQ4 primitives the model's tq4_aie.h adapter includes.
KERNEL_COMMON_DIR := $(realpath ${HOME_DIR}/../../common/kernel)
KERNEL_INCLUDES := -I ${KERNEL_COMMON_DIR}
KERNEL_HEADERS := $(wildcard ${HOME_DIR}/kernel/*.h ${HOME_DIR}/kernel/*.hpp) $(wildcard ${KERNEL_COMMON_DIR}/*.h)

# Build kernels
ENABLE_CHESSCC ?= 0

${KERNEL_O_DIR}/%.o: ${HOME_DIR}/kernel/%.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} ${KERNEL_INCLUDES} -DNPU2 ${KERNEL_ARGS} ${EXTRA_KARGS} -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} ${KERNEL_INCLUDES} -DNPU2 ${KERNEL_ARGS} ${EXTRA_KARGS} -c $< -o ${@F}
endif