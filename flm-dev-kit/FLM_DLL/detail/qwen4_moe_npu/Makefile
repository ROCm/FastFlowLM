# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# Qwen4 MoE NPU Library Makefile
# =============================================================================
#
# Usage:
#   make        - Build libqwen4_moe_npu.so and copy to ../../build/lib
#   make test   - Build and run test_qwen4_ops unit & end-to-end tests
#   make clean  - Remove all built files
#
# =============================================================================

ifeq ($(shell uname -a | grep -i WSL),)
	WSL := 0
else
	WSL := 1
endif

BUILD_DIR := ../../build/qwen4_moe_npu
LIB_DIR := $(BUILD_DIR)/lib
BIN_DIR := $(BUILD_DIR)/bin
FINAL_LIB_DIR := ../../build/lib

ifeq ($(WSL), 0)

COMMON_LIB_DIR := ../../build/common/lib

DEBUG_LEVEL ?= 0

TARGET = $(LIB_DIR)/libqwen4_moe_npu.so
TEST_BIN = $(BIN_DIR)/test_qwen4_ops
QUANT_BIN = $(BIN_DIR)/qwen4_q4nx_quantizer

CXX ?= g++
include ../../flags.mk
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += $(FLM_MARCH)
HAS_AVX512BF16 := $(shell $(CXX) -mavx512bf16 -x c++ -E /dev/null >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(HAS_AVX512BF16),1)
CXX_FLAGS += -mavx512bf16
endif
HAS_AVX512VNNI := $(shell $(CXX) -mavx512vnni -x c++ -E /dev/null >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(HAS_AVX512VNNI),1)
CXX_FLAGS += -mavx512vnni
endif
CXX_FLAGS += -fmax-errors=5
CXX_FLAGS += -I../../include
CXX_FLAGS += -I../q4nx
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
CXX_FLAGS += $(HRX_INC)
else
CXX_FLAGS += -I$(XRT_ROOT)/include
endif
CXX_FLAGS += -MMD -MP -DDEBUG_LEVEL=$(DEBUG_LEVEL)

LIB_FLAGS := -shared
LIB_FLAGS += $(CXX_FLAGS)
# Bind internal function calls to this .so's own definitions at link time
# while keeping typeinfo/vtables interposable across the .so boundary.
LIB_FLAGS += -Wl,-Bsymbolic-functions

ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_RPATH)
else
LDFLAGS += -L$(XRT_ROOT)/lib
endif

LDFLAGS += -fopenmp
LDFLAGS += -L../../../../src/lib/xrt
LDFLAGS += -L../../build/lib
ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_LIBS)
else
LDFLAGS += -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
endif

LOCAL_SOURCES = qwen4_moe_npu.cpp qwen4_moe_npu_sequence.cpp qwen4_moe_speculate.cpp
LOCAL_OBJS = $(patsubst %.cpp,$(LIB_DIR)/%.o,$(LOCAL_SOURCES))
OBJS = $(LOCAL_OBJS)
DEPS := $(OBJS:.o=.d)

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(LIB_DIR)/%.o: %.cpp
	$(CXX) $(CXX_FLAGS) -c -o $@ $<

$(TARGET): $(OBJS)
	$(CXX) $(LIB_FLAGS) -o $@ $^ $(LDFLAGS)

$(TEST_BIN): test_qwen4_ops.cpp all
	$(CXX) $(CXX_FLAGS) -o $@ test_qwen4_ops.cpp \
		-L$(FINAL_LIB_DIR) -lqwen4_moe_npu -lq4_npu_eXpress $(LDFLAGS) \
		-Wl,-rpath,'$$ORIGIN/../../lib' -Wl,-rpath,$(abspath $(FINAL_LIB_DIR))

$(QUANT_BIN): qwen4_q4nx_quantizer.cpp qwen4_moe_vnni.hpp qwen4_avx512_kernels.hpp directories
	$(CXX) $(CXX_FLAGS) -o $@ qwen4_q4nx_quantizer.cpp -fopenmp

quantizer: $(QUANT_BIN)

test: $(TEST_BIN)
	LD_LIBRARY_PATH=$(abspath $(FINAL_LIB_DIR)):$$LD_LIBRARY_PATH $(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
.PHONY: all clean test quantizer directories

else

PWSH := powershell.exe
HRX_CMAKE_ARGS :=
ifeq ($(FLM_USE_HRX),1)
HRX_CMAKE_ARGS := -DFLM_USE_HRX=ON
endif

BUILD_DIR := ../../build/qwen4_moe_npu
TARGET = $(BUILD_DIR)/qwen4_moe_npu.dll

all: directories $(TARGET)

directories:
	mkdir -p $(BUILD_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): directories
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../detail/qwen4_moe_npu $(HRX_CMAKE_ARGS)"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target qwen4_moe_npu --parallel 4"

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean directories

endif
