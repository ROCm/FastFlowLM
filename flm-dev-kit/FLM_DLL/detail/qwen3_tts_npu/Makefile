# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# Qwen3-TTS NPU Library Makefile
#
#   make        - Build libqwen3_tts_npu.so
#   make clean  - Remove all built files
#
# The package, prompt, samplers, the frame loop, the host talker and code predictor, the codec decoder on the CPU, and the
# talker on the NPU (its prompt prefill compiles qwen3_asr_npu's prefill code and links the shared mha unit).
# =============================================================================

# Check if it is in Windows Subsystem for Linux (WSL)
ifeq ($(shell uname -a | grep -i WSL),)
	WSL := 0
else
	WSL := 1
endif

BUILD_DIR := ../../build/qwen3_tts_npu
LIB_DIR := $(BUILD_DIR)/lib
FINAL_LIB_DIR := ../../build/lib
ifeq ($(WSL), 0)
# Linux build environment
# Use g++-13 directly without CMake

TARGET = $(LIB_DIR)/libqwen3_tts_npu.so

CXX := g++-13
include ../../flags.mk
# No -ffast-math: the host path is compared against PyTorch's float32, and its results must not depend on the thread count.
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += $(FLM_MARCH)
CXX_FLAGS += -fmax-errors=1
CXX_FLAGS += -I../../include -I.
CXX_FLAGS += -include climits
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
CXX_FLAGS += $(HRX_INC)
else
CXX_FLAGS += -I$(XRT_ROOT)/include
endif
CXX_FLAGS += -MMD -MP

# Flags for shared library
LIB_FLAGS := -shared
LIB_FLAGS += $(CXX_FLAGS)
# Each engine .so compiles its own copy of the shared runtime (npu_sequence,
# npu_app_manager, weight_desc_t, bytes/buffer, gen_mha_main, simd_*, ...) and
# exports it with default visibility. flm links every engine at once, so ELF
# interposition makes all references -- including calls from inside this .so --
# bind to whichever engine comes first in DT_NEEDED, silently running another
# model's implementation. -Bsymbolic-functions binds our internal function calls
# to our own definitions at link time. Functions only: typeinfo/vtables stay
# interposable so dynamic_cast across the .so boundary keeps working.
LIB_FLAGS += -Wl,-Bsymbolic-functions

ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_RPATH)
else
LDFLAGS += -L$(XRT_ROOT)/lib
endif

LDFLAGS += -fopenmp
LDFLAGS += -L../../build/lib -lmha
ifeq ($(FLM_USE_HRX),1)
LDFLAGS += $(HRX_LIBS)
else
# Link the aiebu that matches ../../include/aiebu by path. With -laiebu, an
# XRT installed in $(XRT_ROOT)/lib (searched first) supplies its own
# libaiebu.a, whose assembler prints a "Header version ..." banner to stdout
# on every _setup_kernel().
LDFLAGS += -lxrt_coreutil ../../../../src/lib/xrt/libaiebu.a
endif

# One object per source under $(OBJ_DIR), each with its .d (-MMD -MP), so a header
# change rebuilds what includes it.
OBJ_DIR := $(BUILD_DIR)/obj

SOURCES := qwen3_tts_npu.cpp qwen3_tts_sampler.cpp codec/qwen3_tts_codec.cpp codec/qwen3_tts_conv.cpp \
           cpu/qwen3_tts_cpu_math.cpp cpu/qwen3_tts_cpu_stack.cpp cpu/qwen3_tts_cpu_parts.cpp \
           clone/qwen3_tts_clone_ops.cpp clone/qwen3_tts_speaker_encoder.cpp clone/qwen3_tts_codec_encoder.cpp \
           npu/qwen3_tts_npu_talker.cpp npu/qwen3_tts_npu_cp.cpp ../qwen3_asr_npu/prefill/qwen3_asr_prefill_npu.cpp
OBJECTS := $(patsubst ../%,shared/%,$(SOURCES:%.cpp=%.o))
OBJECTS := $(OBJECTS:%=$(OBJ_DIR)/%)
DEPS := $(OBJECTS:.o=.d)

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR)
	mkdir -p $(LIB_DIR)

$(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

# The prefill shared with qwen3_asr_npu is built hidden: its methods are virtual, and -Bsymbolic-functions does not
# cover vtables, so in flm the calls went to libqwen3_asr_npu.so's -ffast-math copy and changed the audio.
$(OBJ_DIR)/shared/%.o: ../%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXX_FLAGS) -fvisibility=hidden -c $< -o $@

$(TARGET): $(OBJECTS)
	@mkdir -p $(@D)
	$(CXX) $(LIB_FLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)
.PHONY: all clean directories

else

# WSL build environment
# Use CMake to invoke the Visual Studio
PWSH := powershell.exe
HRX_CMAKE_ARGS :=
ifeq ($(FLM_USE_HRX),1)
HRX_CMAKE_ARGS := -DFLM_USE_HRX=ON
endif

TARGET = $(BUILD_DIR)/qwen3_tts_npu.dll

all: directories $(TARGET)

directories:
	mkdir -p $(BUILD_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): directories
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../detail/qwen3_tts_npu $(HRX_CMAKE_ARGS)"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target qwen3_tts_npu --parallel 4"

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean directories

endif
