# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

ifneq ($(filter -j,$(MAKEFLAGS)),)
else
    MAKEFLAGS += -j8
endif

AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)

WARNING_FLAGS = -Wno-parentheses -Wno-attributes -Wno-macro-redefined
# Upstream mlir-aie port: aie_api's aie_adf.hpp pulls in <adf.h>, a Vitis-only
# header Peano does not have. Pre-tripping its include guard skips it.
# -ffunction-sections -fdata-sections -fstack-size-section let aiecc measure
# each core's stack itself (it now does this check internally).
NO_ADF_FLAGS = -D__AIE_API_AIE_ADF_HPP__
PEANO_SECTION_FLAGS = -ffunction-sections -fdata-sections -fstack-size-section
PEANOWRAP2P_FLAGS = -O2 -v -std=c++20 --target=aie2p-none-unknown-elf \
                     $(WARNING_FLAGS) -DNDEBUG \
                     -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 \
                     -I $(AIEOPT_DIR)/include \
                     ${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}
