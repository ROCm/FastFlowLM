# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# d1-omni NPU library (libd1o_npu.so / d1o_npu.dll)
# =============================================================================
#
# Usage:
#   make        - build the library (copied to ../../build/lib)
#   make rig    - also build tools/d1o_engine_run (replays golden rows on the NPU)
#   make clean  - remove the build folder
#
# =============================================================================

# Check if it is in Windows Subsystem for Linux (WSL)
ifeq ($(shell uname -a | grep -i WSL),)
	WSL := 0
else
	WSL := 1
endif

BUILD_DIR := ../../build/d1o_npu
FINAL_LIB_DIR := ../../build/lib
LIB_DIR := $(BUILD_DIR)/lib
BIN_DIR := $(BUILD_DIR)/bin
ifeq ($(WSL), 0)

TARGET = $(LIB_DIR)/libd1o_npu.so

CXX := g++-13
include ../../flags.mk
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += $(FLM_MARCH) -mavx512bf16 -ffast-math
CXX_FLAGS += -fmax-errors=1
CXX_FLAGS += -I../../include
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
CXX_FLAGS += $(HRX_INC)
else
CXX_FLAGS += -I$(XRT_ROOT)/include
endif

LIB_FLAGS := -shared
LIB_FLAGS += $(CXX_FLAGS)
# flm links every engine at once and each carries its own copy of the shared runtime; bind our calls to our own
# definitions (see ../lfm3_npu/Makefile).
LIB_FLAGS += -Wl,-Bsymbolic-functions

ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_RPATH)
else
LDFLAGS += -L$(XRT_ROOT)/lib
endif
LDFLAGS += -Wl,-rpath,'$$ORIGIN:$$ORIGIN/../lib'
LDFLAGS += -fopenmp
LDFLAGS += -L../../../../src/lib/xrt
ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_LIBS)
else
LDFLAGS += -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
endif

SOURCES = $(wildcard *.cpp)
HEADERS = $(wildcard *.hpp) ../../include/models/d1o/d1o_npu.hpp

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): $(SOURCES) $(HEADERS) | directories
	$(CXX) $(LIB_FLAGS) -o $@ $(SOURCES) $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

# Golden replay (tools/d1o_engine_run.cpp): scores recorded question rows on the NPU and writes the logits.
rig: all
	$(CXX) $(CXX_FLAGS) -o $(BIN_DIR)/d1o_engine_run tools/d1o_engine_run.cpp \
		-L$(LIB_DIR) -ld1o_npu $(LDFLAGS) -Wl,-rpath,'$$ORIGIN/../lib'

.PHONY: all clean directories rig

else

# WSL build environment: CMake drives Visual Studio
PWSH := powershell.exe
HRX_CMAKE_ARGS :=
ifeq ($(FLM_USE_HRX),1)
HRX_CMAKE_ARGS := -DFLM_USE_HRX=ON
endif

TARGET = $(BUILD_DIR)/d1o_npu.dll

all: directories $(TARGET)

directories:
	mkdir -p $(BUILD_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): directories
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../detail/d1o_npu $(HRX_CMAKE_ARGS)"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target d1o_npu --parallel 4"

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean directories

endif
