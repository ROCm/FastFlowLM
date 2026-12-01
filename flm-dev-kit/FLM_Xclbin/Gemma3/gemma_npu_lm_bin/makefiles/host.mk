# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

# =============================================================================
# Llama NPU Library Makefile
# =============================================================================
#
# Created: 2024
#
# This Makefile is used to build the Llama NPU library components.
#
# Usage:
#   make        - Build all targets
#   make clean  - Remove all built files
#   make help   - Show this help message
#
# =============================================================================

# Check if it is in Windows Subsystem for Linux (WSL)
ifeq ($(shell uname -a | grep -i WSL),)
	WSL := 0
else
	WSL := 1
endif

ifeq ($(WSL), 0)
# Linux build environment
# Use g++-13 directly without CMake

BUILD_DIR := build
COMMON_DIR := ../../libraries/common

HOST_C_TARGET = run.exe

CXX := g++-13
CXX_FLAGS := -std=c++20 -fPIC -Wall
CXX_FLAGS += -DUSE_AVX2=1
CXX_FLAGS += -mavx2 -march=native -mfma -ffast-math
CXX_FLAGS += -I../../libraries/include
CXX_FLAGS += -I/opt/xilinx/xrt/include
CXX_FLAGS += -MMD -MP

# Flags for test executable
TEST_FLAGS := $(CXX_FLAGS)
LDFLAGS += -L../../libraries/build/lib
LDFLAGS += -Wl,-rpath,../../libraries/build/lib
LDFLAGS += -L/opt/xilinx/xrt/lib
LDFLAGS += -Wl,-rpath,/opt/xilinx/xrt/lib
LDFLAGS +=  -lq4_npu_eXpress -lqwen_npu -lllama_npu -lgemma_npu -lnpu_utils

LDFLAGS += -lxrt_coreutil
LDFLAGS += -lboost_program_options -lboost_filesystem

LDFLAGS += -L../../libraries/build/tokenizer/lib
LDFLAGS += -ltokenizers_cpp -ltokenizers_c -l sentencepiece

SOURCES = $(wildcard host/*.cpp)
TEST_SOURCES += $(SOURCES)
TEST_SOURCES += $(COMMON_DIR)/modules/sampler.cpp
TEST_SOURCES += $(COMMON_DIR)/tokenizer/tokenizer.cpp

$(HOST_C_TARGET): $(BUILD_DIR)/$(HOST_C_TARGET)
	cp $(BUILD_DIR)/$(HOST_C_TARGET) ./


$(BUILD_DIR)/$(HOST_C_TARGET): $(TEST_SOURCES)
	$(CXX) $(TEST_FLAGS) -o $@ $^ $(LDFLAGS)



.PHONY: all clean test directories


else

# WSL build environment
# Use CMake to invoke the Visual Studio
PWSH := powershell.exe

BUILD_DIR := ../build/qwen_npu

TARGET = $(BUILD_DIR)/qwen_npu.so

endif

# Standalone lm_head test (host/test_lm_head.cpp), built like the gemma_npu engine:
# it compiles FLM_DLL's gemma_npu_sequence.cpp and the q4nx reader directly.

FLM_DLL_DIR := $(realpath ${HOME_DIR}/../../../FLM_DLL)
FLM_SRC_LIB_DIR := $(realpath ${HOME_DIR}/../../../../src/lib/xrt)
include ${FLM_DLL_DIR}/flags.mk

TEST_O_DIR := build/test
TEST_TARGET := ${TEST_O_DIR}/test_lm_head
TEST_CXX := g++-13
TEST_FLAGS := -std=c++23 -O2 -fopenmp $(FLM_MARCH) -mavx512bf16 -DVERBOSE=0
TEST_FLAGS += -I${FLM_DLL_DIR}/include -I${FLM_DLL_DIR}/detail/q4nx -I${FLM_DLL_DIR}/detail/gemma_npu
TEST_FLAGS += -I$(XRT_ROOT)/include
TEST_SRCS := ${HOME_DIR}/host/test_lm_head.cpp ${FLM_DLL_DIR}/detail/gemma_npu/gemma_npu_sequence.cpp
TEST_SRCS += $(wildcard ${FLM_DLL_DIR}/detail/q4nx/*.cpp)
TEST_LDFLAGS := -L$(XRT_ROOT)/lib -lxrt_coreutil ${FLM_SRC_LIB_DIR}/libaiebu.a -fopenmp

${TEST_TARGET}: ${TEST_SRCS}
	mkdir -p ${@D}
	${TEST_CXX} ${TEST_FLAGS} -o $@ ${TEST_SRCS} ${TEST_LDFLAGS}

test_lm_head: ${TEST_TARGET}

# Layer timing (host/test_layer_time.cpp)
LAYER_TIME_TARGET := ${TEST_O_DIR}/test_layer_time
LAYER_TIME_SRCS := ${HOME_DIR}/host/test_layer_time.cpp ${FLM_DLL_DIR}/detail/gemma_npu/gemma_npu_sequence.cpp
LAYER_TIME_SRCS += $(wildcard ${FLM_DLL_DIR}/detail/q4nx/*.cpp)

${LAYER_TIME_TARGET}: ${LAYER_TIME_SRCS} ${FLM_DLL_DIR}/detail/gemma_npu/gemma_bfp16_pack.hpp
	mkdir -p ${@D}
	${TEST_CXX} ${TEST_FLAGS} -o $@ ${LAYER_TIME_SRCS} ${TEST_LDFLAGS}

test_layer_time: ${LAYER_TIME_TARGET}
