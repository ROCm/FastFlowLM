# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# Bonsai NPU test Makefile
# =============================================================================
#
# Usage:
#   make            - Build the test
#   make test       - Build and run bonsai:8b (prompt, prompt-cache follow-up, fresh prompt)
#   make bonsai_run - Build the engine-level harness (token ids in, logits / timings out;
#                     see bonsai_run.cpp), against the dev kit's FLM_DLL/build/lib
#   make clean      - Remove all built files
#
# =============================================================================
-include ../common.mk

LENGTH ?= 256

SOURCES += test.cpp
SOURCES += ../../common/AutoModel/automodel.cpp
SOURCES += $(CHAT_SOURCES)
SOURCES += ../../common/AutoModel/model_backend.cpp
SOURCES += ../../common/AutoModel/modeling_bonsai.cpp
SOURCES += ../../common/prefix_slot_cache.cpp
SOURCES += ../../common/tokenizer/tokenizer.cpp
SOURCES += ../../common/modules/sampler.cpp

HEADERS += ../../include/models/bonsai/flm/aie2p/bonsai_npu.hpp
HEADERS += ../../include/AutoModel/modeling_bonsai.hpp


ifeq ($(WSL), 0)

LDFLAGS += -lbonsai_npu
LDFLAGS += -lwebp

CPP_SOURCES := $(filter %.cpp,$(SOURCES))
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(CPP_SOURCES:.cpp=.o)))
DEPS := $(OBJECTS:.o=.d)
VPATH := $(sort $(dir $(CPP_SOURCES)))

all: $(BUILD_DIR)/test_bonsai_npu

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/test_bonsai_npu: $(OBJECTS)
	$(CXX) $(CXX_FLAGS) -o $@ $^ $(LDFLAGS) $(DEPENDENCY_LDFLAGS)

FLM_DLL := ../../../flm-dev-kit/FLM_DLL
FLM_LIB ?= $(abspath $(FLM_DLL)/build/lib)
XRT_PREFIX ?= /opt/xilinx/xrt
RUN_FLAGS := -std=c++20 -O2 -Wall -fopenmp -march=native -I$(FLM_DLL)/include -I$(XRT_PREFIX)/include
RUN_LDFLAGS := -L$(FLM_LIB) -lbonsai_npu -lq4_npu_eXpress -Wl,-rpath,$(FLM_LIB)
RUN_LDFLAGS += -L$(XRT_PREFIX)/lib -Wl,-rpath,$(XRT_PREFIX)/lib -lxrt_coreutil

bonsai_run: $(BUILD_DIR)/bonsai_run

$(BUILD_DIR)/bonsai_run: bonsai_run.cpp | $(BUILD_DIR)
	$(CXX) $(RUN_FLAGS) -o $@ bonsai_run.cpp $(RUN_LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

test: $(BUILD_DIR)/test_bonsai_npu
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ./test_bonsai_npu --model bonsai:8b --Length $(LENGTH)

-include $(DEPS)
.PHONY: all clean test bonsai_run

else

# WSL build environment
# Use CMake to invoke the Visual Studio
PWSH := powershell.exe

all: directories test

directories:
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_bonsai_npu.exe: $(SOURCES)
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../../test/bonsai_npu"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target test_bonsai_npu"

clean:
	rm -rf $(BUILD_DIR)


test: directories $(BUILD_DIR)/test_bonsai_npu.exe
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ${PWSH} -Command "\$$env:PATH = '..\..\..\lib;' + \$$env:PATH; .\test_bonsai_npu.exe -m bonsai:8b -l $(LENGTH)"

.PHONY: all clean test directories

endif
