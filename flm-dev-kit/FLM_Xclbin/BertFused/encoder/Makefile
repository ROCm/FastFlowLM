# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

MODEL_TYPE ?= BERT_384_256
BUILD_DIR := build/$(MODEL_TYPE)

PEANO_BIN := /opt/peano/llvm-aie/bin
CXX := $(PEANO_BIN)/clang++
LD := $(PEANO_BIN)/ld.lld
MLIR_AIE_INC := /opt/mlir-aie/install/include

COMMON_FLAGS := -std=c++20 --target=aie2p-none-unknown-elf \
	-Wno-parentheses -Wno-attributes -Wno-macro-redefined -DNDEBUG \
	-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 \
	-I$(MLIR_AIE_INC) -Ikernels -DNPU2

ifeq ($(MODEL_TYPE),BERT_384_256)
	XCLBIN_NAME := bert_384_256
	MATH_SRCS := kernels/bf_pre.cc kernels/bf_step.cc kernels/bf_out.cc
	VARIANT_DEF := -DBERT_VARIANT_384_256
else ifeq ($(MODEL_TYPE),BERT_384_512)
	XCLBIN_NAME := bert_384_512
	MATH_SRCS := kernels/bs_load.cc kernels/bs_step.cc kernels/bs_out.cc
	VARIANT_DEF := -DBERT_VARIANT_384_512
else ifeq ($(MODEL_TYPE),BERT_768_128)
	XCLBIN_NAME := bert_768_128
	MATH_SRCS := kernels/bw_pre.cc kernels/bw_step.cc kernels/bw_out.cc
	VARIANT_DEF := -DBERT_VARIANT_768_128 -DBW_D=768 -DBW_HEADS=12 -DBW_ROPE=0 -DBW_GATE=0
else ifeq ($(MODEL_TYPE),BERT_768_512)
	XCLBIN_NAME := bert_768_512
	MATH_SRCS := kernels/bws_load.cc kernels/bws_step.cc kernels/bws_out.cc
	VARIANT_DEF := -DBERT_VARIANT_768_512 -DBW_D=768 -DBW_HEADS=12 -DBW_SLOTS=4 -DBW_ROPE=0 -DBW_GATE=0
else
	$(error Unsupported MODEL_TYPE: $(MODEL_TYPE))
endif

KERN_DIR := $(BUILD_DIR)/kernels
MLIR_FILE := $(BUILD_DIR)/mlir/$(XCLBIN_NAME).mlir
FROM_IRON := $(BUILD_DIR)/bitstream/from_iron
XCLBIN_OUT := $(BUILD_DIR)/xclbins/$(XCLBIN_NAME).xclbin
RTP_OUT := $(BUILD_DIR)/xclbins/rtp_addresses.txt

MATH_OBJS := $(patsubst kernels/%.cc,$(KERN_DIR)/%.o,$(MATH_SRCS))
CTRL_OBJ := $(KERN_DIR)/core_main.o
MERGED_OBJ := $(KERN_DIR)/$(XCLBIN_NAME).o

.PHONY: all bitstream kernel link clean clean_all

all: bitstream

bitstream: $(XCLBIN_OUT) $(RTP_OUT)

kernel: $(MERGED_OBJ)

link: $(MLIR_FILE)

$(KERN_DIR)/%.o: kernels/%.cc kernels/aie_kernel_utils.h kernels/vecmath.h kernels/gelu_lut.h kernels/bert_fused.h kernels/bert_wide.h
	@mkdir -p $(KERN_DIR)
	$(CXX) -O2 $(COMMON_FLAGS) $(VARIANT_DEF) -c $< -o $@

$(CTRL_OBJ): kernels/core_main.cc kernels/aie_kernel_utils.h kernels/gelu_lut.h
	@mkdir -p $(KERN_DIR)
	$(CXX) -O1 $(COMMON_FLAGS) $(VARIANT_DEF) -c $< -o $@

$(MERGED_OBJ): $(CTRL_OBJ) $(MATH_OBJS)
	$(LD) -r -o $@ $^

$(MLIR_FILE): iron/bert_fused_aie.py
	@mkdir -p $(BUILD_DIR)/mlir
	python3 iron/bert_fused_aie.py $(MODEL_TYPE) > $@

$(XCLBIN_OUT): $(MLIR_FILE) $(MERGED_OBJ)
	@mkdir -p $(FROM_IRON) $(BUILD_DIR)/xclbins
	cp $(MERGED_OBJ) $(FROM_IRON)/
	cd $(FROM_IRON) && aiecc.py --alloc-scheme=basic-sequential --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge \
		--aie-generate-xclbin --xclbin-name=$(XCLBIN_NAME).xclbin ../../mlir/$(XCLBIN_NAME).mlir
	cp $(FROM_IRON)/$(XCLBIN_NAME).xclbin $@

$(RTP_OUT): $(XCLBIN_OUT)
	cat $(FROM_IRON)/*/input_with_addresses.mlir | grep "%RTP" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee $@

clean:
	rm -rf $(BUILD_DIR)

clean_all:
	rm -rf build
