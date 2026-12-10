# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

# Kernel stuff
KERNEL_O_DIR := build/$(MODEL_TYPE)/kernel
KERNEL_SRCS := $(wildcard ${HOME_DIR}/kernel/*.cc)
KERNEL_OBJS := $(patsubst ${HOME_DIR}/kernel/%.cc, ${KERNEL_O_DIR}/%.o, $(KERNEL_SRCS))
KERNEL_HEADERS := $(wildcard ${HOME_DIR}/kernel/*.h) ${EXTRA_KERNEL_DEPS}

# Build kernels
ENABLE_CHESSCC ?= 0

# Native BF16 mmul preserves full target precision; 32 cores keep all projections DDR-bound.
BFP_EMULATION := -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16

${KERNEL_O_DIR}/%.o: ${HOME_DIR}/kernel/%.cc ${KERNEL_HEADERS}
	mkdir -p ${@D}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper $(filter-out $(BFP_EMULATION),$(CHESSCCWRAP2P_FLAGS)) -DNPU2 ${KERNEL_ARGS} -c $< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ $(filter-out $(BFP_EMULATION),$(PEANOWRAP2P_FLAGS)) ${KERNEL_PEANO_EXTRA} -DNPU2 ${KERNEL_ARGS} -c $< -o ${@F}
endif
