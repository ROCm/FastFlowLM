# =============================================================================
# Sweep Next-Edit NPU test Makefile
# =============================================================================
#
# Usage:
#   make        - Build the test
#   make test   - Build and run the model card example on $(MODEL), default sweep-next-edit:1.5b
#                 (raw prompt, the same text as a message with the prompt cache, fresh context);
#                 make test MODEL=sweep-next-edit:0.5b for the 0.5B
#   make clean  - Remove all built files
#
# =============================================================================
-include ../common.mk

MODEL ?= sweep-next-edit:1.5b

SOURCES += test.cpp
SOURCES += ../../common/AutoModel/automodel.cpp
SOURCES += $(CHAT_SOURCES)
SOURCES += ../../common/AutoModel/model_backend.cpp
SOURCES += ../../common/AutoModel/modeling_sweep_next_edit.cpp
SOURCES += ../../common/prefix_slot_cache.cpp
SOURCES += ../../common/tokenizer/tokenizer.cpp
SOURCES += ../../common/modules/sampler.cpp

HEADERS += ../../include/models/sweep_next_edit/flm/aie2p/sweep_next_edit_npu.hpp
HEADERS += ../../include/AutoModel/modeling_sweep_next_edit.hpp


ifeq ($(WSL), 0)

LDFLAGS += -lsweep_next_edit_npu
LDFLAGS += -lwebp

CPP_SOURCES := $(filter %.cpp,$(SOURCES))
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(CPP_SOURCES:.cpp=.o)))
DEPS := $(OBJECTS:.o=.d)
VPATH := $(sort $(dir $(CPP_SOURCES)))

all: $(BUILD_DIR)/test_sweep_next_edit

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/test_sweep_next_edit: $(OBJECTS)
	$(CXX) $(CXX_FLAGS) -o $@ $^ $(LDFLAGS) $(DEPENDENCY_LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

test: $(BUILD_DIR)/test_sweep_next_edit
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ./test_sweep_next_edit --model $(MODEL)

-include $(DEPS)
.PHONY: all clean test

else

# WSL build environment
# Use CMake to invoke the Visual Studio
PWSH := powershell.exe

all: directories test

directories:
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_sweep_next_edit.exe: $(SOURCES)
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../../test/sweep_next_edit"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target test_sweep_next_edit"

clean:
	rm -rf $(BUILD_DIR)


test: directories $(BUILD_DIR)/test_sweep_next_edit.exe
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ${PWSH} -Command "\$$env:PATH = '..\..\..\lib;' + \$$env:PATH; .\test_sweep_next_edit.exe -m $(MODEL)"

.PHONY: all clean test directories

endif
