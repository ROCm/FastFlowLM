# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Gemma4-26B-A4B prefill overlay: bfp16 dequant_mm (runtime m, fused GLU) + attention (sliding, global) in one xclbin (see iron/overlay_aie.py).
#
#   make            kernel objects, base xclbin, txn dumps of both ops, op table, run.exe
#   make bitstream  build/xclbins/overlay.xclbin
#   make regs       host/op_configs.hpp (each op's configuration, from aiecc --get-txn)
#   make host       run.exe
#
# Needs the kernel env (AIETOOLS_ROOT, mlir-aie, PEANO_INSTALL_DIR). Peano by default;
# ENABLE_CHESSCC=1 builds the same design with chess. Run make clean_all when switching.

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
ENABLE_CHESSCC ?= 0
export ENABLE_CHESSCC
AIETOOLS_DIR ?= $(or $(AIETOOLS_ROOT),$(patsubst %/bin/,%,$(dir $(shell command -v xchesscc 2>/dev/null))))
# Expanded only inside the Chess recipes, so it fires only for ENABLE_CHESSCC=1.
AIETOOLS_CHECK = $(if $(strip $(AIETOOLS_DIR)),,$(error ENABLE_CHESSCC=1 needs Vitis AIE Essentials: set AIETOOLS_ROOT (or AIETOOLS_DIR), or put xchesscc on PATH))
AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)

WARNING_FLAGS = -Wno-parentheses -Wno-attributes -Wno-macro-redefined
CHESSCCWRAP2P_FLAGS = aie2p $(AIETOOLS_CHECK)-I ${AIETOOLS_DIR}/include -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16
# Upstream mlir-aie port: aie_api's aie_adf.hpp pulls in <adf.h>, a Vitis-only
# header Peano does not have. Pre-tripping its include guard skips it.
# -ffunction-sections -fdata-sections -fstack-size-section let aiecc measure
# each core's stack itself (it now does this check internally).
NO_ADF_FLAGS = -D__AIE_API_AIE_ADF_HPP__
PEANO_SECTION_FLAGS = -ffunction-sections -fdata-sections -fstack-size-section
PEANOWRAP2P_FLAGS = -O2 -std=c++20 --target=aie2p-none-unknown-elf ${WARNING_FLAGS} -DNDEBUG \
	-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -I ${AIEOPT_DIR}/include \
	${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}
KERNEL_INCLUDES = -DNPU2 $(EXTRA_KFLAGS) -I. -I${HOME_DIR}/kernel -I${HOME_DIR}/kernel/dq -I${HOME_DIR}/kernel/attn

# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo all
# simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by
# default, and both the RTP check below and tools/extract_txn2.py read it.
AIECC_FLAGS := --no-progress --get-input-with-addresses
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
endif

LAYOUT_H := build/kernel/overlay_layout.h
KERNEL_OBJS := build/kernel/fused_e.o build/kernel/fused_o.o
KERNEL_SRCS := $(wildcard kernel/*.h kernel/*.cc kernel/dq/* kernel/attn/*)
IRON_SRC := $(wildcard iron/*.py)
XCLBIN := build/xclbins/overlay.xclbin
REGS := host/op_configs.hpp
# Upstream aiecc writes this beside the xclbin, not inside <design>.mlir.prj/.
BASE_ADDR := build/base/input_with_addresses.mlir

.PHONY: all kernel bitstream regs host clean_all
all: ${XCLBIN} ${REGS} run.exe
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN}
regs: ${REGS}
host: run.exe

${LAYOUT_H}: iron/layout.py
	mkdir -p ${@D}
	python3 $< > $@

build/kernel/%.o: kernel/%.cc ${KERNEL_SRCS} ${LAYOUT_H}
ifeq ($(ENABLE_CHESSCC),1)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} ${KERNEL_INCLUDES} -c ${HOME_DIR}/$< -o ${@F}
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} ${KERNEL_INCLUDES} -c ${HOME_DIR}/$< -o ${@F}
endif

.PRECIOUS: build/mlir/%.mlir
build/mlir/%.mlir: ${IRON_SRC}
	mkdir -p ${@D}
	cd iron && python3 overlay_aie.py $* > ${HOME_DIR}/$@

# the xclbin that runs: core programs + arenas, no routes or chains
build/base/overlay.xclbin: build/mlir/base.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-xclbin \
		--xclbin-name=${@F} ../mlir/base.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }
	@# the host writes every core's RTP block at STACK + CT_ARENA_BYTES
	@python3 -c "import re,sys; sys.path.insert(0,'iron'); import layout; \
	want=str(layout.STACK + layout.CT_ARENA_BYTES); \
	a=set(re.findall(r'\{address = ([0-9]+) : i32[^}]*sym_name = \"rtp_', open('${BASE_ADDR}').read())); \
	assert a == {want}, f'RTP blocks at {a}, host expects {want}'; print('RTP block address OK:', want)"
# 3 KB of the 4 KB stack: dequant_mm's first XB x buffer takes its top 1 KB (XB_X_BELOW)
ifneq ($(ENABLE_CHESSCC),1)
	@# Upstream mlir-aie puts each core ELF one level deeper, in
	@# <design>.mlir.prj/elfs_main_core_<col>_<row>/, beside a throw-away
	@# probeElfs_* that it builds only to measure stack and static data size.
	@# The elfs_ prefix picks the real ones; check_stack.py fails when the glob
	@# matches nothing, so this cannot become a check that checks nothing.
	@python3 tools/check_stack.py ${PEANO_INSTALL_DIR}/bin/llvm-objdump 3072 build/base/base.mlir.prj/elfs_*/elfs_*.elf
endif
${BASE_ADDR}: build/base/overlay.xclbin

${XCLBIN}: build/base/overlay.xclbin
	mkdir -p ${@D}
	cp $< $@

# each op's load-time configuration as register writes
build/%/txn.mlir: build/mlir/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-txn --txn-name=txn.mlir ../mlir/$*.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }

${REGS}: tools/extract_txn2.py tools/check_memtile_bds.py build/dq/txn.mlir build/attn/txn.mlir build/attn_g/txn.mlir \
		${BASE_ADDR}
	python3 tools/extract_txn2.py --base ${BASE_ADDR} \
		--op dq=build/dq/txn.mlir --op attn=build/attn/txn.mlir --op attn_g=build/attn_g/txn.mlir -o $@.tmp
	python3 tools/check_memtile_bds.py $@.tmp
	mv $@.tmp $@

# ---- host ---------------------------------------------------------------------
HOST_COMMON_DIR := ../../host_common
CXX := g++-13
CXX_FLAGS := -std=c++20 -O2 -fPIC -Wall -Wno-sign-compare -Wno-unused-variable -march=native -fopenmp
CXX_FLAGS += -Ihost -I$(HOST_COMMON_DIR) -I../../dequant_mm_bfp16_rtm2_glu_512x512x512/host -I/opt/xilinx/xrt/include -MMD -MP
LDFLAGS := -L/opt/xilinx/xrt/lib -L$(HOST_COMMON_DIR) -lxrt_coreutil $(HOST_COMMON_DIR)/../../../src/lib/xrt/libaiebu.a
LDFLAGS += -lboost_program_options -lboost_filesystem -fopenmp

run.exe: build/host/host.o
	$(CXX) $(CXX_FLAGS) $^ -o $@ $(LDFLAGS)

build/host/host.o: host/host.cpp ${REGS} $(wildcard host/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXX_FLAGS) -c $< -o $@

-include build/host/host.d

clean_all:
	-rm -rf build run.exe ${REGS}
