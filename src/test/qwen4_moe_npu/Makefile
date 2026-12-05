# =============================================================================
# Qwen4 MoE NPU test Makefile
# =============================================================================
#
# Usage:
#   make        - Build the test
#   make test   - Build and run qwen4-moe:35b-a3b (prompt, prompt-cache follow-up,
#                 fresh prompt with thinking)
#   make clean  - Remove all built files
#
# =============================================================================
-include ../common.mk

LENGTH ?= 256

SOURCES += test.cpp
SOURCES += ../../common/AutoModel/automodel.cpp
SOURCES += $(CHAT_SOURCES)
SOURCES += ../../common/AutoModel/model_backend.cpp
SOURCES += ../../common/AutoModel/modeling_qwen4_moe.cpp
SOURCES += ../../common/tokenizer/tokenizer.cpp
SOURCES += ../../common/modules/sampler.cpp

HEADERS += ../../include/models/qwen4_moe/flm/aie2p/qwen4_moe_npu.hpp
HEADERS += ../../include/AutoModel/modeling_qwen4_moe.hpp


ifeq ($(WSL), 0)

LDFLAGS += -lqwen4_moe_npu

CPP_SOURCES := $(filter %.cpp,$(SOURCES))
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(CPP_SOURCES:.cpp=.o)))
DEPS := $(OBJECTS:.o=.d)
VPATH := $(sort $(dir $(CPP_SOURCES)))

all: $(BUILD_DIR)/test_qwen4_moe_npu

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/test_qwen4_moe_npu: $(OBJECTS)
	$(CXX) $(CXX_FLAGS) -o $@ $^ $(LDFLAGS) $(DEPENDENCY_LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

test: $(BUILD_DIR)/test_qwen4_moe_npu
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ./test_qwen4_moe_npu --model qwen4-moe:35b-a3b --Length $(LENGTH)

-include $(DEPS)
.PHONY: all clean test

else

# WSL build environment
# Use CMake to invoke Visual Studio
PWSH := powershell.exe

all: directories test

host: $(BUILD_DIR)/test_qwen4_moe_npu.exe

directories:
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_qwen4_moe_npu.exe: $(SOURCES)
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../../test/qwen4_moe_npu"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target test_qwen4_moe_npu_target"

clean:
	rm -rf $(BUILD_DIR)

test: directories $(BUILD_DIR)/test_qwen4_moe_npu.exe
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ${PWSH} -Command "\$$env:PATH = '..\..\..\lib;' + \$$env:PATH; .\test_qwen4_moe_npu.exe -m qwen4-moe:35b-a3b -l $(LENGTH) -p 0"

.PHONY: all clean test host directories

endif
