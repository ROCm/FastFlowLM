# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# =============================================================================
# Cohere Transcribe NPU Library Makefile
#
#   make        - Build libcohere_asr_npu.so
#   make clean  - Remove all built files
#
# The engine's kernels are one aie2p-launchlib package, cohere_enc.xclbin + cohere_enc.switches
# (FLM_Xclbin/cohere_asr/encoder_switches); audio_gemm.xclbin (FLM_Xclbin/bfp16_gemm) runs the encoder's products
# when the package cannot be used. The engine links none of the shared units. The standalone tests are in test/.
# =============================================================================

# Check if it is in Windows Subsystem for Linux (WSL)
ifeq ($(shell uname -a | grep -i WSL),)
	WSL := 0
else
	WSL := 1
endif

BUILD_DIR := ../../build/cohere_asr_npu
LIB_DIR := $(BUILD_DIR)/lib
FINAL_LIB_DIR := ../../build/lib
ifeq ($(WSL), 0)
# Linux build environment
# Use g++-13 directly without CMake

TARGET = $(LIB_DIR)/libcohere_asr_npu.so

CXX := g++-13
include ../../flags.mk
# No -ffast-math: the host aligner's fixed-point placement and the NPU aligner agree bit for bit, and the host reference
# paths are compared against PyTorch's float32.
CXX_FLAGS := -std=c++20 -fPIC -Wall -O3 -fopenmp
CXX_FLAGS += $(FLM_MARCH) -mavx512bf16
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

SOURCES := cohere_asr_npu.cpp \
	audio/cohere_asr_encoder.cpp audio/cohere_asr_mel.cpp \
	decoder/cohere_asr_decoder.cpp decoder/cohere_asr_tokenizer.cpp \
	align/cohere_asr_align_heads.cpp align/cohere_asr_aligner.cpp \
	npu/cohere_asr_gemm_npu.cpp npu/cohere_asr_chain.cpp npu/cohere_asr_align_npu.cpp npu/cohere_asr_dec_chain.cpp
OBJECTS := $(SOURCES:%.cpp=$(OBJ_DIR)/%.o)
DEPS := $(OBJECTS:.o=.d)

all: directories $(TARGET)
	cp $(TARGET) $(FINAL_LIB_DIR)

directories:
	mkdir -p $(FINAL_LIB_DIR)
	mkdir -p $(LIB_DIR)

$(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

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

TARGET = $(BUILD_DIR)/cohere_asr_npu.dll

all: directories $(TARGET)

directories:
	mkdir -p $(BUILD_DIR)
	mkdir -p $(LIB_DIR)

$(TARGET): directories
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake ../../detail/cohere_asr_npu $(HRX_CMAKE_ARGS)"
	cd $(BUILD_DIR) && $(PWSH) -Command "cmake --build . --config Release --target cohere_asr_npu --parallel 4"

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean directories

endif
