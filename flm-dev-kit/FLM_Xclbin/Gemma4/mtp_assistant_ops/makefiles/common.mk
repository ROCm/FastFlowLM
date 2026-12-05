# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

ifneq ($(filter -j,$(MAKEFLAGS)),)
else
    MAKEFLAGS += -j8
endif

AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)

WARNING_FLAGS = -Wno-parentheses -Wno-attributes -Wno-macro-redefined
PEANOWRAP2P_FLAGS = -O2 -v -std=c++20 --target=aie2p-none-unknown-elf \
                     $(WARNING_FLAGS) -DNDEBUG \
                     -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 \
                     -I $(AIEOPT_DIR)/include
