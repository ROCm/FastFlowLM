# makefiles/common.mk -- tool paths and shared flags.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

ifeq ($(filter -j%,$(MAKEFLAGS)),)
    MAKEFLAGS += -j8
endif

ifeq ($(OS),Windows_NT)
include $(dir $(lastword $(MAKEFILE_LIST)))windows.mk
else
AIETOOLS_ROOT ?= $(error set AIETOOLS_ROOT (the aietools of AIE4, with Peano))
XRT_DIR      ?= /opt/xilinx/xrt
endif

LAUNCHLIB    := $(realpath ${HOME_DIR}/../../aie4-launchlib/launchlib)
AIE_NEXT_INC := $(realpath ${HOME_DIR}/../../FLM_DLL/include/aie_next)
ENGINE_DIR   := $(realpath ${HOME_DIR}/../../FLM_DLL/detail/aie_next/qwen3_6_moe_npu)

include ${HOME_DIR}/makefiles/variants.mk

# Host-wide NPU lock shared across std_ops and aie_next engines.
NPU_LOCK ?= flock /tmp/npu_hw.lock

ifneq ($(OS),Windows_NT)
PEANO       ?= ${AIETOOLS_ROOT}/lnx64.o/tools/peano
PEANO_FLAGS := --target=aie4-none-unknown-elf -O2 -std=c++20 -fstack-size-section \
               -Wno-unknown-attributes -Wno-explicit-specialization-storage-class -D__AIE_API_AIE_ADF_HPP__ \
               -I ${AIETOOLS_ROOT}/include -I ${HOME_DIR}/common/kernel
endif
WARNING_FLAGS := -Wno-parentheses -Wno-attributes -Wno-macro-redefined

.DELETE_ON_ERROR:
