# common.mk
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Created by Alfred

# Kernel stuff
KERNEL_O_DIR := ${HOME_DIR}/build/kernel
KERNEL_SRCS := $(shell find ${HOME_DIR}/kernel -name '*.cc')
KERNEL_OBJS := $(patsubst ${HOME_DIR}/kernel/%.cc, ${KERNEL_O_DIR}/%.o, $(KERNEL_SRCS))
KERNEL_HEADERS := $(shell find ${HOME_DIR}/kernel -name '*.h')

# GateDeltaNet prefill core: 0 = per-token recurrence, 1 = chunked C=16 (hi/lo bf16, accurate),
# 2 = chunked C=16 (one bf16 pass, fast). See kernel/gdn_chunked.h.
GDN_CHUNK_MODE ?= 0
PEANOWRAP2P_FLAGS += -DGDN_CHUNK_MODE=${GDN_CHUNK_MODE}
ifneq (${GDN_CHUNK_MODE},0)
# the chunked core reuses its buffers in place as float and as bf16
PEANOWRAP2P_FLAGS += -fno-strict-aliasing
endif
GDN_QK_TILES ?= 0
PEANOWRAP2P_FLAGS += -DGDN_QK_TILES=${GDN_QK_TILES}
# extra kernel defines for experiments, e.g. KERNEL_PEANO_EXTRA="-DGDN_TRI_V2=0" (kill switches in kernel/gdn_chunked.h)
PEANOWRAP2P_FLAGS += ${KERNEL_PEANO_EXTRA}

# Build kernels
${KERNEL_O_DIR}/%.o: ${HOME_DIR}/kernel/%.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(DEVICE),npu1)
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2_FLAGS} -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DBIT_WIDTH=8 -c $< -o ${@F}
	${PEANO_INSTALL_DIR}/bin/llvm-objdump -d -g -S -s -t -T -x --full-contents $@ > ${@:.o=.s}
	${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DBIT_WIDTH=8  -S -fverbose-asm   -o ${@:.o=.asm} $<  
endif
else ifeq ($(DEVICE),npu2)
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} -DNPU2 -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DBIT_WIDTH=8 -c $< -o ${@F}
	${PEANO_INSTALL_DIR}/bin/llvm-objdump -d -g -S -s -t -T -x --full-contents $@ > ${@:.o=.s}
	${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DBIT_WIDTH=8  -S -fverbose-asm   -o ${@:.o=.asm} $<  
endif
else
	echo "Device type not supported"
endif
