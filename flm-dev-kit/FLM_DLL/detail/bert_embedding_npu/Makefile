# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# bert_embedding_npu Library Makefile
# =============================================================================

ifeq ($(shell uname -a | grep -i WSL),)
	WSL := 0
else
	WSL := 1
endif

BUILD_DIR := ../../build/bert_embedding_npu
LIB_DIR := $(BUILD_DIR)/lib
BIN_DIR := $(BUILD_DIR)/bin
FINAL_LIB_DIR := ../../build/lib
ifeq ($(WSL), 0)

COMMON_LIB_DIR := ../../build/common/lib

TARGET = $(LIB_DIR)/libbert_embedding_npu.so

CXX := g++-13
include ../../flags.mk
CXX_FLAGS := -std=c++23 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += $(FLM_MARCH) -ffast-math
CXX_FLAGS += -fmax-errors=1
CXX_FLAGS += -I../../include
CXX_FLAGS += -I../q4nx
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
CXX_FLAGS += $(HRX_INC)
else
CXX_FLAGS += -I$(XRT_ROOT)/include
endif
CXX_FLAGS += -MMD -MP

LIB_FLAGS := -shared
LIB_FLAGS += $(CXX_FLAGS)
LIB_FLAGS += -Wl,-Bsymbolic-functions
LIB_FLAGS += -DVERBOSE=0

ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_RPATH)
else
LDFLAGS += -L$(XRT_ROOT)/lib
endif

LDFLAGS += -fopenmp
LDFLAGS += -L../../../../src/lib/xrt
ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_LIBS)
else
LDFLAGS += -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
endif

SOURCES = $(wildcard *.cpp)
HEADERS = $(wildcard *.hpp)

DEPS := $(SOURCES:.cpp=.d)

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CXX) $(LIB_FLAGS) -o $@ $(SOURCES) $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
.PHONY: all clean directories

else

PWSH := powershell.exe
HRX_CMAKE_ARGS :=
ifeq ($(FLM_USE_HRX),1)
HRX_CMAKE_ARGS := -DFLM_USE_HRX=ON
endif

BUILD_DIR := ../../build/bert_embedding_npu
TARGET = $(BUILD_DIR)/bert_embedding_npu.dll

all: directories $(TARGET)

directories:
	mkdir -p $(BUILD_DIR)
	mkdir -p $(BIN_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): directories
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../detail/bert_embedding_npu $(HRX_CMAKE_ARGS)"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target bert_embedding_npu --parallel 4"

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean directories

endif
