# common.mk
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024, Advanced Micro Devices, Inc.
# Portions of this file consist of AI-generated content.
# Created by Alfred

# Kernel stuff
KERNEL_O_DIR := $(BUILD_DIR)/kernels
KERNEL_SRCS := $(wildcard ${HOME_DIR}/kernels/*.cc)
KERNEL_OBJS := $(patsubst ${HOME_DIR}/kernels/%.cc, ${KERNEL_O_DIR}/%.o, $(KERNEL_SRCS))
KERNEL_HEADERS := $(wildcard ${HOME_DIR}/kernels/*.h) $(wildcard ${HOME_DIR}/kernels/*.hpp) $(wildcard ${HOME_DIR}/models/*.h)

# The sliding-window attention cores run the same sources as the global ones,
# compiled for the other role: different GQA decomposition, different head dim,
# and a swa_-prefixed entry point. See kernels/attn_role.h.
SWA_KERNEL_OBJS := ${KERNEL_O_DIR}/swa_attn_qk.o ${KERNEL_O_DIR}/swa_attn_kv.o
KERNEL_OBJS += ${SWA_KERNEL_OBJS}

# Build kernels
# For attn_kvbfp under Peano, compile the lock-loop entrypoints at -O1 and the
# pure lock-free BFP16 matrix scorer / online-softmax math at -O2, then merge
# into a single relocatable object so inner scoring keeps full -O2 speed.
${KERNEL_O_DIR}/attn_kvbfp.o: ${HOME_DIR}/kernels/attn_kvbfp.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} -c $< -o ${@F}
else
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

${SWA_KERNEL_OBJS}: ${KERNEL_O_DIR}/swa_attn_%.o: ${HOME_DIR}/kernels/attn_%.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} -DATTN_ROLE=ATTN_ROLE_SWA -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} ${KERNEL_PEANO_EXTRA} -DNPU2 ${KERNEL_ARGS} -DATTN_ROLE=ATTN_ROLE_SWA -c $< -o ${@F}
endif
