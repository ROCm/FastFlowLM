# common.mk
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# Created by Alfred

# Kernel stuff
KERNEL_O_DIR := build/$(MODEL_TYPE)/kernels
KERNEL_SRCS := $(wildcard ${HOME_DIR}/kernels/*.cc)
KERNEL_OBJS := $(patsubst ${HOME_DIR}/kernels/%.cc, ${KERNEL_O_DIR}/%.o, $(KERNEL_SRCS))
KERNEL_HEADERS := $(wildcard ${HOME_DIR}/kernels/*.h)

# Build kernels
ENABLE_CHESSCC ?= 0

# Peano miscompiles the attention lock loops at -O2 (see ROCm/FastFlowLM PR#4);
# build the attention kernels at -O1. chess (ENABLE_CHESSCC=1) is unaffected.
${KERNEL_O_DIR}/attn_kv.o: KERNEL_PEANO_EXTRA := -O1
${KERNEL_O_DIR}/attn_qk.o: KERNEL_PEANO_EXTRA := -O1
${KERNEL_O_DIR}/swa_attn_kv.o: KERNEL_PEANO_EXTRA := -O1
${KERNEL_O_DIR}/swa_attn_qk.o: KERNEL_PEANO_EXTRA := -O1

# For attn_kvbfp under Peano, compile the lock-loop entrypoints at -O1 and the
# pure lock-free BFP16 matrix scorer / online-softmax math at -O2, then merge
# into a single relocatable object so inner scoring keeps full -O2 speed.
ifneq ($(ENABLE_CHESSCC),1)
${KERNEL_O_DIR}/attn_kvbfp.o: ${HOME_DIR}/kernels/attn_kvbfp.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -O1 -DKVBFP_PART_CTRL -DNPU2 ${KERNEL_ARGS} -c $< -o attn_kvbfp_ctrl.o
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -O2 -DKVBFP_PART_MATH -DNPU2 ${KERNEL_ARGS} -c $< -o attn_kvbfp_math.o
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/ld.lld -r attn_kvbfp_ctrl.o attn_kvbfp_math.o -o ${@F}
	rm -f ${@D}/attn_kvbfp_ctrl.o ${@D}/attn_kvbfp_math.o
endif

${KERNEL_O_DIR}/%.o: ${HOME_DIR}/kernels/%.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} ${KERNEL_PEANO_EXTRA} -DNPU2 ${KERNEL_ARGS} -c $< -o ${@F}
endif