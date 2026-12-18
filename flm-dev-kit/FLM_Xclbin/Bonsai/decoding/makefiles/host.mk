# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

# Host for this folder: host/bench_decode.cpp (probe sequences in host/probe_sequence.hpp),
# built against the FLM_DLL headers only.

HOST_C_TARGET := bench_decode.exe
FLM_DLL_DIR := ../../../FLM_DLL

CXX := g++-13
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += -mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -march=native
CXX_FLAGS += -I$(FLM_DLL_DIR)/include -I$(FLM_DLL_DIR)/detail/bonsai_npu -I$(FLM_DLL_DIR)/detail/hunyuan_npu -Ihost
CXX_FLAGS += -I/opt/xilinx/xrt/include
CXX_FLAGS += -MMD -MP -DDEBUG_LEVEL=0 -DVERBOSE=0

LDFLAGS := -L/opt/xilinx/xrt/lib -Wl,-rpath,/opt/xilinx/xrt/lib
LDFLAGS += -lxrt_coreutil $(FLM_DLL_DIR)/../../src/lib/xrt/libaiebu.a
LDFLAGS += -lboost_program_options -lboost_filesystem -fopenmp

HOST_OBJECTS := build/host/bench_decode.o

$(HOST_C_TARGET): $(HOST_OBJECTS)
	$(CXX) $(CXX_FLAGS) $^ -o $@ $(LDFLAGS)

build/host/bench_decode.o: host/bench_decode.cpp host/probe_sequence.hpp host/layer_check.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

-include $(HOST_OBJECTS:.o=.d)
