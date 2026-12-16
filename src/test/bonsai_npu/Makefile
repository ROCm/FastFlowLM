# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# bonsai_run: engine-level harness for bonsai_npu (token ids in, logits / timings out).
# Build FLM_DLL/detail/q4nx and FLM_DLL/detail/bonsai_npu first (make in each).
#
#   make        - build ../../build/test/bonsai_npu/bonsai_run
#   make clean

FLM_DLL := ../../../flm-dev-kit/FLM_DLL
BUILD_DIR := ../../build/test/bonsai_npu
FLM_LIB := $(abspath $(FLM_DLL)/build/lib)
XRT_PREFIX ?= /opt/xilinx/xrt

CXX := g++-13
CXX_FLAGS := -std=c++20 -O2 -Wall -fopenmp -march=native
CXX_FLAGS += -I$(FLM_DLL)/include -I$(XRT_PREFIX)/include
LDFLAGS := -L$(FLM_LIB) -lbonsai_npu -lq4_npu_eXpress -Wl,-rpath,$(FLM_LIB)
LDFLAGS += -L$(XRT_PREFIX)/lib -Wl,-rpath,$(XRT_PREFIX)/lib -lxrt_coreutil

all: $(BUILD_DIR)/bonsai_run

$(BUILD_DIR)/bonsai_run: bonsai_run.cpp $(FLM_LIB)/libbonsai_npu.so
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -o $@ bonsai_run.cpp $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
