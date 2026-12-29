# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Ternary Bonsai 2.5 27B block-prefill GEMM (2-bit t2 weights x bfp16ebs8 activations, T=256).

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)
PEANO_INSTALL_DIR ?= /opt/peano

PEANO_CXX := $(PEANO_INSTALL_DIR)/bin/clang++
PEANO_LD := $(PEANO_INSTALL_DIR)/bin/ld.lld
PEANO_FLAGS := -O2 -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -Wno-parentheses -Wno-attributes -Wno-macro-redefined -I $(AIEOPT_DIR)/include -I $(HOME_DIR)/kernels

AIECC_XCLBIN_FLAGS := --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --dynamic-objFifos --alloc-scheme=basic-sequential
AIECC_INSTS_FLAGS := --no-compile-host --no-xchesscc --no-xbridge --no-compile --no-link --dynamic-objFifos --alloc-scheme=basic-sequential

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/kernels
MLIR_DIR := $(BUILD_DIR)/mlir
XCLBIN_DIR := $(BUILD_DIR)/xclbins

KERNEL_OBJS := $(OBJ_DIR)/gemm_t2_dequant.o $(OBJ_DIR)/gemm_bfp_mm.o
LINKED_OBJ := $(OBJ_DIR)/prefill_mm_kernels.o

# 6 shapes matching compact Bonsai-2.5-27B layer pool / consts offsets:
#   ug:       N=34816, K=5120,  W_OFF=0          (up|gate in pool)
#   down:     N=5120,  K=17408, W_OFF=47349760   (down in pool)
#   qkvz_ab:  N=17152, K=5120,  W_OFF=71024640   (qkv|z|t2ab in linear pool)
#   qkvg:     N=14336, K=5120,  W_OFF=71024640   (q|k|v|gate in full pool)
#   ssm_out:  N=5120,  K=6144,  W_OFF=1421312    (ssm_out in linear consts)
#   attn_o:   N=5120,  K=6144,  W_OFF=90521600   (o_proj in full pool)
SHAPES := ug down qkvz_ab qkvg ssm_out attn_o

ug_ARGS      := 34816 5120  0        98877440
down_ARGS    := 5120  17408 47349760 98877440
qkvz_ab_ARGS := 17152 5120  71024640 94351360
qkvg_ARGS    := 14336 5120  71024640 98877440
ssm_out_ARGS := 5120  6144  1421312  9777152
attn_o_ARGS  := 5120  6144  90521600 98877440

INSTS_BINS := $(foreach s,$(SHAPES),$(BUILD_DIR)/insts/$(s)/insts.bin)

.PHONY: all kernel bitstream clean_all
all: bitstream
kernel: $(LINKED_OBJ)

$(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc $(HOME_DIR)/kernels/gemm_t2_dequant.h
	mkdir -p $(@D)
	$(PEANO_CXX) $(PEANO_FLAGS) -c $< -o $@

$(LINKED_OBJ): $(KERNEL_OBJS)
	$(PEANO_LD) -r $(KERNEL_OBJS) -o $@

define SHAPE_RULE
$(MLIR_DIR)/$(1).mlir: $(HOME_DIR)/iron/prefill_mm_aie.py
	mkdir -p $$(@D)
	python3 $$< $($(1)_ARGS) > $$@

$(BUILD_DIR)/insts/$(1)/insts.bin: $(MLIR_DIR)/$(1).mlir $(LINKED_OBJ)
	mkdir -p $$(@D)
	cp $(LINKED_OBJ) $$(@D)/
	cd $$(@D) && aiecc.py $(AIECC_INSTS_FLAGS) --aie-generate-npu-insts --npu-insts-name=insts.bin ../../mlir/$(1).mlir
endef

$(foreach s,$(SHAPES),$(eval $(call SHAPE_RULE,$(s))))

$(XCLBIN_DIR)/prefill_mm.xclbin: $(MLIR_DIR)/attn_o.mlir $(LINKED_OBJ)
	mkdir -p $(BUILD_DIR)/bitstream $(XCLBIN_DIR)
	cp $(LINKED_OBJ) $(BUILD_DIR)/bitstream/
	cd $(BUILD_DIR)/bitstream && aiecc.py $(AIECC_XCLBIN_FLAGS) --aie-generate-xclbin --xclbin-name=prefill_mm.xclbin ../mlir/attn_o.mlir
	cp $(BUILD_DIR)/bitstream/prefill_mm.xclbin $@

$(XCLBIN_DIR)/bonsai27b_prefill_mm_seq.hpp: $(INSTS_BINS) $(HOME_DIR)/tools/gen_seq_hdr.py
	mkdir -p $(@D)
	python3 $(HOME_DIR)/tools/gen_seq_hdr.py -o $@ $(foreach s,$(SHAPES),$(s)=$(BUILD_DIR)/insts/$(s)/insts.bin)

bitstream: $(XCLBIN_DIR)/prefill_mm.xclbin $(XCLBIN_DIR)/bonsai27b_prefill_mm_seq.hpp

clean_all:
	-@rm -rf $(BUILD_DIR)
