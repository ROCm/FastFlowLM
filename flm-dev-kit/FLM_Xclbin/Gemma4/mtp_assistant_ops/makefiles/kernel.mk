# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

KERNEL_O_DIR := build/kernels
KERNEL_SRCS := $(wildcard $(HOME_DIR)/kernels/*.cc)
KERNEL_OBJS := $(patsubst $(HOME_DIR)/kernels/%.cc,$(KERNEL_O_DIR)/%.o,$(KERNEL_SRCS))
KERNEL_HEADERS := $(wildcard $(HOME_DIR)/kernels/*.h)

ENABLE_CHESSCC ?= 0

$(KERNEL_O_DIR)/%.o: $(HOME_DIR)/kernels/%.cc $(KERNEL_HEADERS)
	mkdir -p $(@D)
ifeq ($(ENABLE_CHESSCC),1)
	cd $(@D) && xchesscc_wrapper aie2p -O3 -DNPU2 $(KERNEL_ARGS) -c $< -o $(@F)
else
	cd $(@D) && $(PEANO_INSTALL_DIR)/bin/clang++ $(PEANOWRAP2P_FLAGS) \
		-DNPU2 $(KERNEL_ARGS) -c $< -o $(@F)
endif
