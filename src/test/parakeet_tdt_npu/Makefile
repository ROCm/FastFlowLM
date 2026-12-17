# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# Parakeet-TDT test Makefile
# =============================================================================
#
# Usage:
#   make        - Build the test
#   make test   - Build and run parakeet-tdt-v2:0.6b on a FLEURS clip: text, segments and word times, a repeat
#                 (AUDIO=<file> REFERENCE="<text>" pick another clip; HOST=1 runs without the NPU;
#                 MODEL_TAG=parakeet-tdt-v3:0.6b runs v3)
#   make clean  - Remove all built files
#
# The audio decoders come from the main build (../../build/audio-codecs) when the system has no Opus / Vorbis headers.
# =============================================================================
-include ../common.mk

AUDIO ?=
REFERENCE ?=
HOST ?= 0
MODEL_TAG ?=

SOURCES += test.cpp
SOURCES += ../../common/parakeet_tdt/modeling_parakeet_tdt.cpp
SOURCES += ../../common/audio/audio_reader.cpp
SOURCES += ../../common/audio/audio_decoder.cpp
SOURCES += ../../common/audio/audio_resampler.cpp

ifeq ($(WSL), 0)
# Linux build environment
# Use g++-13 directly without CMake

AUDIO_CODECS ?= ../../build/audio-codecs
ifneq ($(wildcard $(AUDIO_CODECS)/include/opus),)
CXX_FLAGS += -I$(AUDIO_CODECS)/include
LDFLAGS += -L$(AUDIO_CODECS)/lib
endif

LDFLAGS += -lparakeet_tdt_npu
LDFLAGS += -lvorbisfile -lvorbis -logg -lopus

CPP_SOURCES := $(filter %.cpp,$(SOURCES))
OBJECTS := $(addprefix $(BUILD_DIR)/,$(notdir $(CPP_SOURCES:.cpp=.o)))
DEPS := $(OBJECTS:.o=.d)
VPATH := $(sort $(dir $(CPP_SOURCES)))

TEST_ARGS := -H $(HOST)
ifneq ($(AUDIO),)
TEST_ARGS += -a $(abspath $(AUDIO))
endif
ifneq ($(REFERENCE),)
TEST_ARGS += -r "$(REFERENCE)"
endif
ifneq ($(MODEL_TAG),)
TEST_ARGS += -m $(MODEL_TAG)
endif

all: $(BUILD_DIR)/test_parakeet_tdt_npu

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

$(BUILD_DIR)/test_parakeet_tdt_npu: $(OBJECTS)
	$(CXX) $(CXX_FLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

test: $(BUILD_DIR)/test_parakeet_tdt_npu
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ./test_parakeet_tdt_npu $(TEST_ARGS)

-include $(DEPS)
.PHONY: all clean test

else

# WSL build environment
# Use CMake to invoke the Visual Studio
PWSH := powershell.exe

all: directories test

directories:
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/test_parakeet_tdt_npu.exe: $(SOURCES)
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../../test/parakeet_tdt_npu"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target test_parakeet_tdt_npu_target"

clean:
	rm -rf $(BUILD_DIR)

test: directories $(BUILD_DIR)/test_parakeet_tdt_npu.exe
	cp ../../model_list.json $(BUILD_DIR)/model_list.json
	cd $(BUILD_DIR) && ${PWSH} -Command "\$$env:PATH = '..\..\..\lib;' + \$$env:PATH; .\test_parakeet_tdt_npu.exe"

.PHONY: all clean test directories

endif
