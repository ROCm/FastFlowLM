# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Ternary Bonsai 2.5 27B causal flash attention (head_dim=256, T=256, 24 Q / 4 KV heads).

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)
PEANO_INSTALL_DIR ?= /opt/peano

PEANO_CXX := $(PEANO_INSTALL_DIR)/bin/clang++
PEANO_FLAGS := -O2 -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -Wno-parentheses -Wno-attributes -Wno-macro-redefined -Wno-deprecated-declarations -I $(AIEOPT_DIR)/include -I $(HOME_DIR)/kernels

AIECC_XCLBIN_FLAGS := --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --dynamic-objFifos --alloc-scheme=basic-sequential
AIECC_INSTS_FLAGS := --no-compile-host --no-xchesscc --no-xbridge --no-compile --no-link --dynamic-objFifos --alloc-scheme=basic-sequential

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/kernels
MLIR_DIR := $(BUILD_DIR)/mlir
XCLBIN_DIR := $(BUILD_DIR)/xclbins

KERNEL_OBJ := $(OBJ_DIR)/attn_fa256.o

TIERS := 256 512 768 1024 1280 1536 1792 2048 2304 2560 2816 3072 3328 3584 3840 4096 6144 8192 12288 16384 24576 32768 49152 65536
INSTS_BINS := $(foreach t,$(TIERS),$(BUILD_DIR)/insts/t$(t)/insts.bin)

.PHONY: all kernel bitstream clean_all
all: bitstream
kernel: $(KERNEL_OBJ)

$(KERNEL_OBJ): $(HOME_DIR)/kernels/attn_fa256.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(PEANO_FLAGS) -c $< -o $@

define TIER_RULE
$(MLIR_DIR)/t$(1).mlir: $(HOME_DIR)/iron/prefill_attn_aie.py
	mkdir -p $$(@D)
	python3 $$< $(1) 262144 > $$@

$(BUILD_DIR)/insts/t$(1)/insts.bin: $(MLIR_DIR)/t$(1).mlir $(KERNEL_OBJ)
	mkdir -p $$(@D)
	cp $(KERNEL_OBJ) $$(@D)/
	cd $$(@D) && aiecc.py $(AIECC_INSTS_FLAGS) --aie-generate-npu-insts --npu-insts-name=insts.bin ../../mlir/t$(1).mlir
endef

$(foreach t,$(TIERS),$(eval $(call TIER_RULE,$(t))))

$(XCLBIN_DIR)/prefill_attn.xclbin: $(MLIR_DIR)/t1024.mlir $(KERNEL_OBJ)
	mkdir -p $(BUILD_DIR)/bitstream $(XCLBIN_DIR)
	cp $(KERNEL_OBJ) $(BUILD_DIR)/bitstream/
	cd $(BUILD_DIR)/bitstream && aiecc.py $(AIECC_XCLBIN_FLAGS) --aie-generate-xclbin --xclbin-name=prefill_attn.xclbin ../mlir/t1024.mlir
	cp $(BUILD_DIR)/bitstream/prefill_attn.xclbin $@

$(XCLBIN_DIR)/bonsai27b_prefill_attn_seq.hpp: $(INSTS_BINS) $(HOME_DIR)/tools/gen_seq_hdr.py
	mkdir -p $(@D)
	python3 $(HOME_DIR)/tools/gen_seq_hdr.py -o $@ $(foreach t,$(TIERS),$(t)=$(BUILD_DIR)/insts/t$(t)/insts.bin)

bitstream: $(XCLBIN_DIR)/prefill_attn.xclbin $(XCLBIN_DIR)/bonsai27b_prefill_attn_seq.hpp

clean_all:
	-@rm -rf $(BUILD_DIR)
