# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

HOST_COMMON_DIR := ../../host_common
CXX := g++-13
CXX_FLAGS := -std=c++20 -O2 -fPIC -Wall -Wno-sign-compare -Wno-unused-variable -march=native -fopenmp
CXX_FLAGS += -Ihost -Ibuild/kernel -I$(HOST_COMMON_DIR) -I/opt/xilinx/xrt/include -MMD -MP
LDFLAGS := -L/opt/xilinx/xrt/lib -L$(HOST_COMMON_DIR) -lxrt_coreutil $(HOST_COMMON_DIR)/../../../src/lib/xrt/libaiebu.a
LDFLAGS += -fopenmp

.PHONY: host
host: run.exe

run.exe: build/host/test_moe.o
	$(CXX) $(CXX_FLAGS) $^ -o $@ $(LDFLAGS)

build/host/test_moe.o: host/test_moe.cpp $(LAYOUT_H) $(wildcard host/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

-include build/host/test_moe.d
