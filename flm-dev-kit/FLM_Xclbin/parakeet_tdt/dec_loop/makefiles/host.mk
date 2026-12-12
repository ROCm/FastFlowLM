# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The loop test host: host/*.cpp + the engine's decoders (FLM_DLL/detail/parakeet_tdt_npu) -> run.exe.
#   make host                     g++-13, XRT in /opt/xilinx/xrt
#   make host XRT_ROOT=/usr       a distro XRT

HOST_C_TARGET := run.exe
FLM_XCLBIN_DIR := $(abspath $(HOME_DIR)/../..)
FLM_DLL_DIR := $(abspath $(FLM_XCLBIN_DIR)/../FLM_DLL)
ENGINE_DIR := $(FLM_DLL_DIR)/detail/parakeet_tdt_npu
CXX := g++-13
XRT_ROOT ?= /opt/xilinx/xrt
XRT_INC ?= $(if $(filter /usr,$(XRT_ROOT)),/usr/include/xrt,$(XRT_ROOT)/include)
CXX_FLAGS := -std=c++20 -fPIC -Wall -O2 -include climits
CXX_FLAGS += -mavx512f -mavx512vl -mavx512bw -mavx512dq -mavx512bf16 -mfma -fopenmp
CXX_FLAGS += -Ihost -I$(FLM_DLL_DIR)/include -I$(ENGINE_DIR) -I$(ENGINE_DIR)/test
CXX_FLAGS += -I$(XRT_INC)
CXX_FLAGS += -MMD -MP

LDFLAGS += -L$(XRT_ROOT)/lib
LDFLAGS += -lxrt_coreutil $(FLM_XCLBIN_DIR)/../../src/lib/xrt/libaiebu.a
LDFLAGS += -fopenmp

HOST_SOURCES := $(shell find host -name '*.cpp')
ENGINE_SOURCES := decoder/parakeet_tdt_decoder.cpp audio/parakeet_tdt_gemm.cpp npu/parakeet_tdt_dec_npu.cpp
HOST_OBJECTS := $(HOST_SOURCES:%.cpp=build/%.o) $(ENGINE_SOURCES:%.cpp=build/engine/%.o)
HOST_DEPENDS := $(HOST_OBJECTS:.o=.d)

$(HOST_C_TARGET): build/$(HOST_C_TARGET)
	cp build/$(HOST_C_TARGET) ./

build/$(HOST_C_TARGET): $(HOST_OBJECTS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) $^ -o $@ $(LDFLAGS)

build/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

build/engine/%.o: $(ENGINE_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -O3 -c $< -o $@

-include $(HOST_DEPENDS)
