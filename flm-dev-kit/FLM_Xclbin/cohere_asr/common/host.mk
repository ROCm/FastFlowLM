# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The test host of a cohere_asr kernel unit: host/*.cpp -> run.exe. Included by the unit's Makefile.
#   make host                                              g++-13, XRT in /opt/xilinx/xrt
#   make host CXX="g++ -include climits" XRT_ROOT=/usr     a newer g++ (npu_cmd.hpp needs <climits>), a distro XRT

HOST_C_TARGET := run.exe
FLM_XCLBIN_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
HOST_COMMON_DIR := $(FLM_XCLBIN_DIR)/host_common
CXX := g++-13
XRT_ROOT ?= /opt/xilinx/xrt
XRT_INC ?= $(if $(filter /usr,$(XRT_ROOT)),/usr/include/xrt,$(XRT_ROOT)/include)
CXX_FLAGS := -std=c++20 -fPIC -Wall -O2
CXX_FLAGS += -DUSE_AVX2=1
CXX_FLAGS += -mavx2 -march=native -mfma -ffast-math -fopenmp
CXX_FLAGS += -Ihost -I$(FLM_XCLBIN_DIR)/cohere_asr/common
CXX_FLAGS += -I$(HOST_COMMON_DIR)
CXX_FLAGS += -I$(XRT_INC)
CXX_FLAGS += -MMD -MP

LDFLAGS += -L$(XRT_ROOT)/lib
LDFLAGS += -lxrt_coreutil $(FLM_XCLBIN_DIR)/../../src/lib/xrt/libaiebu.a
LDFLAGS += -lboost_program_options -lboost_filesystem -fopenmp

HOST_SOURCES := $(shell find host -name '*.cpp')
HOST_OBJECTS := $(HOST_SOURCES:%.cpp=build/%.o)
HOST_DEPENDS := $(HOST_OBJECTS:.o=.d)

$(HOST_C_TARGET): build/$(HOST_C_TARGET)
	cp build/$(HOST_C_TARGET) ./

build/$(HOST_C_TARGET): $(HOST_OBJECTS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) $^ -o $@ $(LDFLAGS)

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

-include $(HOST_DEPENDS)
