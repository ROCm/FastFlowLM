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
KERNEL_HEADERS := $(wildcard ${HOME_DIR}/kernel/*.h ${HOME_DIR}/kernel/*.hpp)

# Build kernels
ENABLE_CHESSCC ?= 0

${KERNEL_O_DIR}/%.o: ${HOME_DIR}/kernel/%.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} ${EXTRA_KARGS} -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} ${EXTRA_KARGS} -c $< -o ${@F}
endif
# flags for decode_core.o only (CORE_KARGS=-Oz: program memory; -DNO_DEV_CTRL drops the device loop controllers)
CORE_KARGS ?= -Oz
${KERNEL_O_DIR}/decode_core.o: EXTRA_KARGS += ${CORE_KARGS}
# the 2-bit expert tiles (kernel/tiles2.cpp) at -O2 (T2_KARGS: unroll counts), merged into decode_core.o
T2_KARGS ?= -DT2_Q20_UNROLL=2 -DT2_IQ2_UNROLL=1
${KERNEL_O_DIR}/decode_core.o: ${HOME_DIR}/kernel/decode_core.cc ${HOME_DIR}/kernel/tiles2.cpp ${KERNEL_HEADERS}
	mkdir -p ${@D}
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} ${EXTRA_KARGS} -c $< -o decode_core_main.o
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 ${KERNEL_ARGS} -O2 ${T2_KARGS} -c ${HOME_DIR}/kernel/tiles2.cpp -o tiles2.o
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/ld.lld -r decode_core_main.o tiles2.o -o ${@F}
