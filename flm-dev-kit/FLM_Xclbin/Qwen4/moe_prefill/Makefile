# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Dedicated 16-channel Q4_K routed MoE prefill kernel for Qwen4-35B-A3B.
#
#   make kernel     build/kernel/moe_e.o build/kernel/moe_o.o
#   make bitstream  build/xclbins/q4m_moe.xclbin
#   make host       run.exe

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
ENABLE_CHESSCC ?= 0
export ENABLE_CHESSCC
AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)

WARNING_FLAGS = -Wno-parentheses -Wno-attributes -Wno-macro-redefined
PEANOWRAP2P_FLAGS = -O2 -std=c++20 --target=aie2p-none-unknown-elf $(WARNING_FLAGS) -DNDEBUG \
	-fno-jump-tables -mllvm --aie-force-postpipeliner \
	-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -I $(AIEOPT_DIR)/include
KERNEL_INCLUDES = -DNPU2 -I. -I$(HOME_DIR)/kernel -I$(HOME_DIR)/build/kernel

AIECC_FLAGS := --no-compile-host --no-xchesscc --no-xbridge

LAYOUT_H := build/kernel/moe_layout.h
KERNEL_OBJS := build/kernel/moe_e.o build/kernel/moe_o.o
KERNEL_SRCS := $(wildcard kernel/*.h kernel/*.hpp kernel/*.cc)
IRON_SRC := $(wildcard iron/*.py)
XCLBIN := build/xclbins/q4m_moe.xclbin

.PHONY: all kernel bitstream host clean_all
all: $(XCLBIN)
kernel: $(KERNEL_OBJS)
bitstream: $(XCLBIN)
host: run.exe

$(LAYOUT_H): iron/layout.py
	mkdir -p $(@D)
	python3 $< > $@

build/kernel/%.o: kernel/%.cc $(KERNEL_SRCS) $(LAYOUT_H)
	mkdir -p $(@D)
	cd $(@D) && $(PEANO_INSTALL_DIR)/bin/clang++ $(PEANOWRAP2P_FLAGS) $(KERNEL_INCLUDES) -c $(HOME_DIR)/$< -o $(@F)

build/mlir/moe.mlir: $(IRON_SRC)
	mkdir -p $(@D)
	cd iron && python3 moe_aie.py > $(HOME_DIR)/$@

build/xclbin_work/q4m_moe.xclbin: build/mlir/moe.mlir $(KERNEL_OBJS)
	mkdir -p $(@D)
	cp $(KERNEL_OBJS) $(@D)
	cd $(@D) && aiecc.py $(AIECC_FLAGS) --aie-generate-cdo --aie-generate-xclbin \
		--xclbin-name=$(@F) --aie-generate-txn --txn-name=moe_txn.mlir ../mlir/moe.mlir > aiecc.log 2>&1
	@python3 tools/check_stack.py $(PEANO_INSTALL_DIR)/bin/llvm-objdump 4096 build/xclbin_work/moe.mlir.prj/*.elf
	@python3 -c 'import re, sys; sys.path.insert(0, "iron"); import layout; txt = open("build/xclbin_work/moe.mlir.prj/input_with_addresses.mlir").read(); ms = re.findall(r"address = (\d+) : i32, (?:mem_bank = \d+ : i32, )?sym_name = \"ct_rtp_\d+_\d+\"", txt); assert len(ms) == layout.COLS * layout.ROWS and all(int(a) == layout.RTP_ADDR for a in ms), f"ct_rtp address mismatch: got {set(ms)}, expected {layout.RTP_ADDR} (count={len(ms)})"; print(f"ct_rtp verified: {len(ms)} cores @ {layout.RTP_ADDR}")'

$(XCLBIN): build/xclbin_work/q4m_moe.xclbin
	mkdir -p $(@D)
	cp $< $@

HOST_COMMON_DIR := ../../host_common
CXX := g++-13
CXX_FLAGS := -std=c++20 -O2 -fPIC -Wall -Wno-sign-compare -Wno-unused-variable -march=native -fopenmp
CXX_FLAGS += -Ihost -Ibuild/kernel -I$(HOST_COMMON_DIR) -I/opt/xilinx/xrt/include -MMD -MP
LDFLAGS := -L/opt/xilinx/xrt/lib -L$(HOST_COMMON_DIR) -lxrt_coreutil $(HOST_COMMON_DIR)/../../../src/lib/xrt/libaiebu.a
LDFLAGS += -fopenmp

run.exe: build/host/test_moe.o
	$(CXX) $(CXX_FLAGS) $^ -o $@ $(LDFLAGS)

build/host/test_moe.o: host/test_moe.cpp $(LAYOUT_H) $(wildcard host/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

-include build/host/test_moe.d

clean_all:
	-rm -rf build run.exe
