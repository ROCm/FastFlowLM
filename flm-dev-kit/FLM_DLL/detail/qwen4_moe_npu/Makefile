# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# Qwen4-35B-A3B NPU Library Makefile
# =============================================================================
#
# Usage:
#   make         - Build libqwen4_moe_npu.so (copied to ../../build/lib)
#   make harness - Build the host-model harness (bin/q4m_run)
#   make clean   - Remove all built files
#
# The engine compiles its own host model (qwen4_moe_host.cpp); no shared host
# compute modules are linked.
# =============================================================================

# Check if it is in Windows Subsystem for Linux (WSL)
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
# Linux build environment
# Use g++-13 directly without CMake

DEBUG_LEVEL ?= 0
VERBOSE ?= 0

TARGET = $(LIB_DIR)/libqwen4_moe_npu.so
QUANT_BIN = $(BIN_DIR)/qwen4_q4nx_quantizer

ifeq ($(origin CXX),default)
CXX := g++-13
endif
include ../../flags.mk
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += $(FLM_MARCH) -ffast-math
HAS_AVX512VNNI := $(shell $(CXX) -mavx512vnni -x c++ -E /dev/null >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(HAS_AVX512VNNI),1)
CXX_FLAGS += -mavx512vnni
endif
ifneq ($(findstring clang,$(CXX)),clang)
CXX_FLAGS += -fmax-errors=1
endif
CXX_FLAGS += -I../../include
CXX_FLAGS += -I../q4nx
CXX_FLAGS += -I../../../aie2p-launchlib/launchlib/include
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
CXX_FLAGS += $(HRX_INC)
else
CXX_FLAGS += -I$(XRT_ROOT)/include
endif
CXX_FLAGS += -MMD -MP -DDEBUG_LEVEL=$(DEBUG_LEVEL) -DVERBOSE=$(VERBOSE)

# Flags for shared library
LIB_FLAGS := -shared
LIB_FLAGS += $(CXX_FLAGS)
# Each engine .so compiles its own copy of the shared runtime (npu_sequence,
# npu_app_manager, weight_desc_t, bytes/buffer, ...) and exports it with default
# visibility. flm links every engine at once, so ELF interposition makes all
# references -- including calls from inside this .so -- bind to whichever engine
# comes first in DT_NEEDED, silently running another model's implementation.
# -Bsymbolic-functions binds our internal function calls to our own definitions
# at link time. Functions only: typeinfo/vtables stay interposable so
# dynamic_cast across the .so boundary keeps working.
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
# Link the aiebu that matches ../../include/aiebu by path. With -laiebu, an
# XRT installed in $(XRT_ROOT)/lib (searched first) supplies its own
# libaiebu.a, whose assembler prints a "Header version ..." banner to stdout
# on every _setup_kernel().
LDFLAGS += -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
endif

# Each source compiles to a flattened object in LIB_DIR so dependency (.d)
# files are emitted next to the objects and -include picks up header changes.
LOCAL_SOURCES = $(wildcard *.cpp)
VISION_SOURCES = $(wildcard ../vision_common/*.cpp)
SPEC_SOURCES = $(wildcard speculate/*.cpp)
OBJS = $(patsubst %.cpp,$(LIB_DIR)/%.o,$(LOCAL_SOURCES))
OBJS += $(patsubst %.cpp,$(LIB_DIR)/vision_%.o,$(notdir $(VISION_SOURCES)))
OBJS += $(patsubst %.cpp,$(LIB_DIR)/spec_%.o,$(notdir $(SPEC_SOURCES)))
DEPS := $(OBJS:.o=.d)

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(LIB_DIR)/%.o: %.cpp
	$(CXX) $(CXX_FLAGS) -c -o $@ $<

$(LIB_DIR)/vision_%.o: ../vision_common/%.cpp
	$(CXX) $(CXX_FLAGS) -c -o $@ $<

$(LIB_DIR)/spec_%.o: speculate/%.cpp
	$(CXX) $(CXX_FLAGS) -c -o $@ $<

$(TARGET): $(OBJS)
	$(CXX) $(LIB_FLAGS) -o $@ $^ $(LDFLAGS)

# tools/q4m_run.cpp drives the host model (no engine library); --npu <decode.xclbin> runs the decode products on the NPU,
# --prefill <overlay.xclbin> a pass's products
harness: directories
	$(CXX) $(CXX_FLAGS) -o $(BIN_DIR)/q4m_run tools/q4m_run.cpp qwen4_moe_host.cpp qwen4_moe_forward.cpp \
		qwen4_moe_decode.cpp qwen4_moe_prefill.cpp qwen4_moe_verify.cpp qwen4_moe_res16.cpp qwen4_moe_attn_npu.cpp \
		qwen4_moe_gdn_npu.cpp qwen4_moe_gpu_attention.cpp qwen4_moe_gpu_moe.cpp qwen4_moe_pool.cpp speculate/dflash2_draft.cpp $(LDFLAGS)

# tools/qwen4_q4nx_quantizer.cpp converts a GGUF or safetensors checkpoint to model.q4nx (no engine library)
quantizer: directories
	$(CXX) $(filter-out -MMD -MP -fPIC -ffast-math,$(CXX_FLAGS)) -I. -o $(QUANT_BIN) tools/qwen4_q4nx_quantizer.cpp

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
.PHONY: all clean directories harness quantizer

else

# WSL build environment
# Use CMake to invoke the Visual Studio
PWSH := powershell.exe
HRX_CMAKE_ARGS :=
ifeq ($(FLM_USE_HRX),1)
HRX_CMAKE_ARGS := -DFLM_USE_HRX=ON
endif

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
