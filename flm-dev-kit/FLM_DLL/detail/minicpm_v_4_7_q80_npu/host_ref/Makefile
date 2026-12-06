# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

# Host-side scoring harness for libminicpm_v_4_7_q80_npu.so. See README.md.
#
#   make            build run_engine, run_vision_e2e and run_batch against ../../../build/lib/libminicpm_v_4_7_q80_npu.so
#   make clean
#
# Lives in its own directory because the engine Makefile compiles every *.cpp in
# detail/minicpm_v_4_7_q80_npu/ into the .so.

CXX := g++-13
LIB := ../../../build/lib
BUILD := ../../../build/minicpm_v_4_7_q80_npu/host_ref
DEBUG_LEVEL ?= 1

include ../../../flags.mk
CXX_FLAGS := -std=c++20 -O2 -fopenmp $(FLM_MARCH)
CXX_FLAGS += -I../../../include -I../../q4nx -I$(XRT_ROOT)/include
CXX_FLAGS += -DDEBUG_LEVEL=$(DEBUG_LEVEL) -DVERBOSE=0
LDFLAGS := -L$(LIB) -Wl,-rpath,$(abspath $(LIB)) -lminicpm_v_4_7_q80_npu -lq4_npu_eXpress
LDFLAGS += -L$(XRT_ROOT)/lib -lxrt_coreutil -fopenmp

all: $(BUILD)/run_engine $(BUILD)/run_vision_e2e $(BUILD)/run_batch

$(BUILD)/run_engine: run_engine.cpp
	mkdir -p $(BUILD)
	$(CXX) $(CXX_FLAGS) -o $@ $< $(LDFLAGS)

# Reads vision_ref.safetensors through the tower's own header-only reader.
$(BUILD)/run_vision_e2e: run_vision_e2e.cpp
	mkdir -p $(BUILD)
	$(CXX) $(CXX_FLAGS) -I.. -o $@ $< $(LDFLAGS)

# The batch table (flm_batch_api.h) against the serial path, logits hash per prompt and step.
$(BUILD)/run_batch: run_batch.cpp
	mkdir -p $(BUILD)
	$(CXX) $(CXX_FLAGS) -o $@ $< $(LDFLAGS) ../../../../../src/lib/xrt/libaiebu.a

clean:
	rm -rf $(BUILD)

.PHONY: all clean
