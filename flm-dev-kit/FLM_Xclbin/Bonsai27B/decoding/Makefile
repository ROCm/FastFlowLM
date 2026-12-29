# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Ternary Bonsai 2.5 27B single-context whole-layer decode + rotated ternary LM head.

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)
PEANO_INSTALL_DIR ?= /opt/peano

PEANO_CXX := $(PEANO_INSTALL_DIR)/bin/clang++
PEANO_LD := $(PEANO_INSTALL_DIR)/bin/ld.lld
PEANO_BASE := -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -Wno-parentheses -Wno-attributes -Wno-macro-redefined -I $(AIEOPT_DIR)/include -I $(HOME_DIR)/kernels

# Per-group compile flags matching 16 KB program-memory budget
MAIN_OS := $(PEANO_BASE) -Os
MAIN_OZ := $(PEANO_BASE) -Oz
MAIN_DN := $(PEANO_BASE) -Os -DDNX_ROWS=4 -DDNX_ROW_UPDATE=1
MAIN_DN_OZ := $(PEANO_BASE) -Oz -DDNX_ROWS=4 -DDNX_ROW_UPDATE=1
LN_FLAGS := $(PEANO_BASE) -O2 -DLN_N=5120 -DLN_EPS=1e-06f
GLUE_FLAGS := $(PEANO_BASE) -Oz -DDNGLUE_NHEAD=48
GLUE_CONV_FLAGS := $(PEANO_BASE) -Os -DVECMATH_COMPACT -DDNGLUE_NHEAD=48
POST_FLAGS := $(PEANO_BASE) -O2
ATTN_FLAGS := $(PEANO_BASE) -O2 \
	-DATTN_NH=24 -DATTN_KVH=4 -DATTN_HD=256 -DATTN_ROT=64 -DATTN_GATE=1 \
	-DATTN_VEXP=1 -DATTN_NHL=2 -DATTN_RB=4 -DATTN_INTFP=1 -DATTN_TREE=0 \
	-DATTN_KVS=2 -DATTN_KVB_ALIGN=1 -DATTN_KVS_BLOCK_ONLY=1 \
	-DATTN_G5=1 -DATTN_G5_JT=1 -DATTN_KVH_MUL=1 -DATTN_EXP32=1 \
	-DATTN_HI_ONLY=1 -DATTN_EXPA=3

AIECC_XCLBIN_FLAGS := --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge --no-unified --dynamic-objFifos --alloc-scheme=basic-sequential
AIECC_INSTS_FLAGS := --no-compile-host --no-xchesscc --no-xbridge --no-compile --no-link --dynamic-objFifos --alloc-scheme=basic-sequential

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/kernels
MLIR_DIR := $(BUILD_DIR)/mlir
XCLBIN_DIR := $(BUILD_DIR)/xclbins

MAIN_OBJS := \
	$(OBJ_DIR)/gemv_t2_gy.o \
	$(OBJ_DIR)/gemv_t2_gms.o \
	$(OBJ_DIR)/dense_act.o \
	$(OBJ_DIR)/dense_prep.o \
	$(OBJ_DIR)/dense_prep_f32.o \
	$(OBJ_DIR)/dnx_vcopy.o \
	$(OBJ_DIR)/dnx_pass1.o \
	$(OBJ_DIR)/dnx_delta.o \
	$(OBJ_DIR)/dnx_row.o \
	$(OBJ_DIR)/dnx_ofin.o

LN_OBJS := $(OBJ_DIR)/ln_nr.o $(OBJ_DIR)/ln_add2.o $(OBJ_DIR)/ln_add3.o
HPREP_OBJS := $(OBJ_DIR)/dense_hblk.o $(OBJ_DIR)/dense_hout.o
POST_OBJS := $(OBJ_DIR)/post.o $(OBJ_DIR)/post_copy.o
GLUE_OBJS := $(OBJ_DIR)/glue_ab_w.o $(OBJ_DIR)/glue_small.o $(OBJ_DIR)/glue_conv.o $(OBJ_DIR)/glue_emit.o $(OBJ_DIR)/glue_copy_e.o
ATTN_OBJS := \
	$(OBJ_DIR)/attn_meta.o \
	$(OBJ_DIR)/attn_q.o \
	$(OBJ_DIR)/attn_k.o \
	$(OBJ_DIR)/attn_v.o \
	$(OBJ_DIR)/attn_init.o \
	$(OBJ_DIR)/attn_step_new.o \
	$(OBJ_DIR)/attn_stepw.o \
	$(OBJ_DIR)/attn_tailw.o \
	$(OBJ_DIR)/attn_fin.o

LINKED_OBJS := \
	$(OBJ_DIR)/main_kernels.o \
	$(OBJ_DIR)/ln_kernels.o \
	$(OBJ_DIR)/hprep_kernels.o \
	$(OBJ_DIR)/post_kernels.o \
	$(OBJ_DIR)/glue_kernels.o \
	$(OBJ_DIR)/attn_kernels.o

.PHONY: all kernel bitstream clean_all
all: bitstream
kernel: $(LINKED_OBJS)

# Main core TUs
$(OBJ_DIR)/gemv_t2_gy.o $(OBJ_DIR)/gemv_t2_gms.o: $(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(MAIN_OS) -c $< -o $@

$(OBJ_DIR)/dense_act.o: $(HOME_DIR)/kernels/dense_act.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(MAIN_OS) -DVECMATH_COMPACT -c $< -o $@

$(OBJ_DIR)/dense_prep.o $(OBJ_DIR)/dense_prep_f32.o: $(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(MAIN_OZ) -c $< -o $@

$(OBJ_DIR)/dnx_pass1.o $(OBJ_DIR)/dnx_ofin.o: $(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(MAIN_DN_OZ) -c $< -o $@

$(OBJ_DIR)/dnx_vcopy.o $(OBJ_DIR)/dnx_delta.o $(OBJ_DIR)/dnx_row.o: $(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(MAIN_DN) -c $< -o $@

# Norm helper TUs
$(OBJ_DIR)/ln_%.o: $(HOME_DIR)/kernels/ln_%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(LN_FLAGS) -c $< -o $@

# HPREP helper TUs
$(OBJ_DIR)/dense_hblk.o $(OBJ_DIR)/dense_hout.o: $(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(MAIN_OZ) -c $< -o $@

# Post helper TUs
$(OBJ_DIR)/post.o $(OBJ_DIR)/post_copy.o: $(OBJ_DIR)/%.o: $(HOME_DIR)/kernels/%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(POST_FLAGS) -c $< -o $@

# Glue helper TUs (glue_conv uses -Os -DVECMATH_COMPACT to avoid Peano -Oz vexpN register clobber)
$(OBJ_DIR)/glue_conv.o: $(HOME_DIR)/kernels/glue_conv.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(GLUE_CONV_FLAGS) -c $< -o $@

$(OBJ_DIR)/glue_%.o: $(HOME_DIR)/kernels/glue_%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(GLUE_FLAGS) -c $< -o $@

# Attention helper TUs
$(OBJ_DIR)/attn_%.o: $(HOME_DIR)/kernels/attn_%.cc
	mkdir -p $(@D)
	$(PEANO_CXX) $(ATTN_FLAGS) -c $< -o $@

# Relocatable per-group archives
$(OBJ_DIR)/main_kernels.o: $(MAIN_OBJS)
	$(PEANO_LD) -r $(MAIN_OBJS) -o $@

$(OBJ_DIR)/ln_kernels.o: $(LN_OBJS)
	$(PEANO_LD) -r $(LN_OBJS) -o $@

$(OBJ_DIR)/hprep_kernels.o: $(HPREP_OBJS)
	$(PEANO_LD) -r $(HPREP_OBJS) -o $@

$(OBJ_DIR)/post_kernels.o: $(POST_OBJS)
	$(PEANO_LD) -r $(POST_OBJS) -o $@

$(OBJ_DIR)/glue_kernels.o: $(GLUE_OBJS)
	$(PEANO_LD) -r $(GLUE_OBJS) -o $@

$(OBJ_DIR)/attn_kernels.o: $(ATTN_OBJS)
	$(PEANO_LD) -r $(ATTN_OBJS) -o $@

# MLIR generation for parts 0 (lx), 1 (ax), 2 (lm)
$(MLIR_DIR)/lx.mlir: $(HOME_DIR)/iron/layer_aie.py
	mkdir -p $(@D)
	python3 $< 0 > $@

$(MLIR_DIR)/ax.mlir: $(HOME_DIR)/iron/layer_aie.py
	mkdir -p $(@D)
	python3 $< 1 > $@

$(MLIR_DIR)/lm.mlir: $(HOME_DIR)/iron/layer_aie.py
	mkdir -p $(@D)
	python3 $< 2 > $@

# XCLBIN from part 0 (all parts share identical array graph, workers, and FIFOs)
$(XCLBIN_DIR)/layer.xclbin: $(MLIR_DIR)/lx.mlir $(LINKED_OBJS)
	mkdir -p $(BUILD_DIR)/bitstream $(XCLBIN_DIR)
	cp $(LINKED_OBJS) $(BUILD_DIR)/bitstream/
	cd $(BUILD_DIR)/bitstream && aiecc.py $(AIECC_XCLBIN_FLAGS) --aie-generate-xclbin --xclbin-name=layer.xclbin ../mlir/lx.mlir
	cp $(BUILD_DIR)/bitstream/layer.xclbin $@

# Per-part instruction streams
define PART_RULE
$(BUILD_DIR)/insts/$(1)/insts.bin: $(MLIR_DIR)/$(1).mlir $(LINKED_OBJS)
	mkdir -p $$(@D)
	cp $(LINKED_OBJS) $$(@D)/
	cd $$(@D) && aiecc.py $(AIECC_INSTS_FLAGS) --aie-generate-npu-insts --npu-insts-name=insts.bin ../../mlir/$(1).mlir
endef

$(foreach p,lx ax lm,$(eval $(call PART_RULE,$(p))))

$(XCLBIN_DIR)/bonsai27b_decode_seq.hpp: $(BUILD_DIR)/insts/lx/insts.bin $(BUILD_DIR)/insts/ax/insts.bin $(BUILD_DIR)/insts/lm/insts.bin $(HOME_DIR)/tools/gen_seq_hdr.py
	mkdir -p $(@D)
	python3 $(HOME_DIR)/tools/gen_seq_hdr.py -o $@ \
		lx=$(BUILD_DIR)/insts/lx/insts.bin \
		ax=$(BUILD_DIR)/insts/ax/insts.bin \
		lm=$(BUILD_DIR)/insts/lm/insts.bin

bitstream: $(XCLBIN_DIR)/layer.xclbin $(XCLBIN_DIR)/bonsai27b_decode_seq.hpp

clean_all:
	-@rm -rf $(BUILD_DIR)
