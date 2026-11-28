# makefiles/common.mk -- tool paths and shared flags.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# 8 compile threads in all: an op runs one aiecc at a time (-j 8 inside),
# the kernel compiles and links in parallel.
ifeq ($(filter -j%,$(MAKEFLAGS)),)
    MAKEFLAGS += -j8
endif

ifeq ($(OS),Windows_NT)
# no AIE toolchain: the programs are prebuilt (makefiles/windows.mk)
include $(dir $(lastword $(MAKEFILE_LIST)))windows.mk
else
AIETOOLS_ROOT ?= $(error set AIETOOLS_ROOT (the aietools of AIE4, with Peano))
XRT_DIR      ?= /opt/xilinx/xrt
endif
# launchlib (aie4-launchlib/launchlib: headers, IRON side, packager); npu_utils, the program model the
# hosts use (FLM_DLL/include/aie_next, header only; the engine compiles against it too),
# with bind/arena (npu_utils/) and the Q4_K chunk format + q4nx reader (q4nx/)
LAUNCHLIB    := $(realpath ${HOME_DIR}/../../aie4-launchlib/launchlib)
AIE_NEXT_INC := $(realpath ${HOME_DIR}/../../FLM_DLL/include/aie_next)
# the engine, whose vision tower vision_mm's test_vision drives
ENGINE_DIR   := $(realpath ${HOME_DIR}/../../FLM_DLL/detail/aie_next/qwen3_6_moe_npu)


include ${HOME_DIR}/makefiles/variants.mk

# Every run on the NPU takes this lock: parallel runs wedge the NPU. Build steps do not take it.
NPU_LOCK ?= flock /tmp/iron_npu.lock

ifneq ($(OS),Windows_NT)
# Peano (llvm-aie) of aietools; not $PEANO_INSTALL_DIR (an older llvm-aie of the venv).
# No -g: full debug info crashes the scheduler and the aiecc link script rejects .debug_*.
PEANO       ?= ${AIETOOLS_ROOT}/lnx64.o/tools/peano
PEANO_FLAGS := --target=aie4-none-unknown-elf -O2 -std=c++20 -fstack-size-section \
               -Wno-unknown-attributes -Wno-explicit-specialization-storage-class \
               -I ${AIETOOLS_ROOT}/include
endif
WARNING_FLAGS := -Wno-parentheses -Wno-attributes -Wno-macro-redefined

.DELETE_ON_ERROR:
