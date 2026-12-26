# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# Bonsai-8B prefill overlay: the prefill matmul and the prefill attention in one xclbin. See README.md.
#
#   make            standalone designs, layout, base xclbin, switch tables
#   make bitstream  build/xclbins/prefill_overlay.xclbin (what CI builds) + check_engine
#   make regs       host/op_configs.hpp (each op's configuration as register writes)
#   make engine     copy the host headers (and the generated bonsai_prefill_seq.hpp) into FLM_DLL/detail/bonsai_npu
#
# Peano only. Needs the AIE environment (see ../README.md).

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
AIEOPT_DIR ?= $(shell realpath $(dir $(shell which aie-opt))/..)
# Upstream mlir-aie port: aie_api's aie_adf.hpp pulls in <adf.h>, a Vitis-only
# header Peano does not have. Pre-tripping its include guard skips it.
# -ffunction-sections -fdata-sections -fstack-size-section let aiecc measure
# each core's stack itself (it now does this check internally).
NO_ADF_FLAGS = -D__AIE_API_AIE_ADF_HPP__
PEANO_SECTION_FLAGS = -ffunction-sections -fdata-sections -fstack-size-section
PEANOWRAP2P_FLAGS = -O2 -std=c++20 --target=aie2p-none-unknown-elf -Wno-parentheses -Wno-attributes \
	-Wno-macro-redefined -DNDEBUG -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -I ${AIEOPT_DIR}/include \
	${NO_ADF_FLAGS} ${PEANO_SECTION_FLAGS}
# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo /
# --alloc-scheme=basic-sequential all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by
# default, and tools/gen_layout.py, check_arena.py and extract_txn2.py read it.
AIECC_FLAGS := --no-progress --get-input-with-addresses
# The base design puts two ops on one core (kernel/fused.cc), and they never
# run at the same time: the dispatcher takes one branch per go lock, and both
# ops use all 32 cores. So the core has two stack budgets, and one `stack_size`
# cannot say that. It holds the matmul's 4096 B, which also anchors the
# matmul's x_0 at 0x1000; the attention is allowed to run up to 6144 B, into
# the part of x_0 no attention run uses (see README.md).
# aiecc measures the deepest path over the whole core program. That is the
# attention's 4416 B, so it stops the build. tools/check_stack.py does the
# right check instead, on every build: each op's deepest call chain against
# its own budget. Do not copy this flag to a unit with one op per core.
BASE_AIECC_FLAGS := ${AIECC_FLAGS} --no-measure-stack-size
# the matmul build flags (../prefill_mm, same defaults): its IRON script reads Q1_SPLIT from the environment
ifeq ($(Q1_SPLIT),0)
Q1_W7 ?= 0
endif
Q1_W7 ?= 1
ifeq ($(Q1_W7),1)
override Q1_SPLIT := 1
endif
Q1_SPLIT ?= 1
export Q1_SPLIT Q1_W7

MM_DIR := ${HOME_DIR}/../prefill_mm
ATTN_DIR := ${HOME_DIR}/../prefill_attn
ATTN_BUILD := ${ATTN_DIR}/build/bonsai
# Upstream aiecc writes input_with_addresses.mlir beside the xclbin, not inside
# <design>.mlir.prj/.
MM_ADDR := ${MM_DIR}/build/bitstream/from_iron/input_with_addresses.mlir
ATTN_ADDR := ${ATTN_BUILD}/bitstream/from_iron/input_with_addresses.mlir

LAYOUT := build/layout.json
LAYOUT_H := build/kernel/overlay_layout.h
KERNEL_OBJS := build/kernel/fused_e.o build/kernel/fused_o.o
KERNEL_SRCS := kernel/fused.cc $(wildcard ${MM_DIR}/kernel/*) $(wildcard ${ATTN_DIR}/kernel/*)
BASE_PRJ := build/base/base.mlir.prj
BASE_ADDR := build/base/input_with_addresses.mlir
XCLBIN := build/xclbins/prefill_overlay.xclbin
REGS := host/op_configs.hpp
OBJDUMP := ${PEANO_INSTALL_DIR}/bin/llvm-objdump

.PHONY: all standalone kernel bitstream regs engine check_engine clean_all
all: ${XCLBIN} ${REGS}
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN} check_engine
regs: ${REGS}

# the two standalone designs: their buffer addresses and the attention's configuration are the overlay's
standalone:
	$(MAKE) -C ${MM_DIR} bitstream
	$(MAKE) -C ${ATTN_DIR} bitstream
${MM_ADDR}:
	$(MAKE) -C ${MM_DIR} bitstream
${ATTN_ADDR}:
	$(MAKE) -C ${ATTN_DIR} bitstream

${LAYOUT} ${LAYOUT_H} host/overlay_layout.hpp: tools/gen_layout.py ${MM_ADDR} ${ATTN_ADDR}
	python3 tools/gen_layout.py ${MM_ADDR} ${ATTN_ADDR}

# fused_e.o: matmul even core (rows 2, 4) + attention; fused_o.o: odd core (rows 3, 5) + attention
build/kernel/fused_e.o: ${KERNEL_SRCS} ${LAYOUT_H}
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 -DQ1_SPLIT=${Q1_SPLIT} -DQ1_W7=${Q1_W7} -DOVL_EVEN=1 -I. \
		-c ${HOME_DIR}/kernel/fused.cc -o fused_e.o
build/kernel/fused_o.o: ${KERNEL_SRCS} ${LAYOUT_H}
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 -DQ1_SPLIT=${Q1_SPLIT} -DQ1_W7=${Q1_W7} -DOVL_EVEN=0 -I. \
		-c ${HOME_DIR}/kernel/fused.cc -o fused_o.o

build/mlir/base.mlir: iron/overlay_aie.py ${LAYOUT} $(wildcard ${MM_DIR}/iron/*.py)
	mkdir -p ${@D}
	python3 iron/overlay_aie.py ${LAYOUT} > $@

build/base/prefill_overlay.xclbin: build/mlir/base.mlir ${KERNEL_OBJS}
	rm -rf ${@D} && mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${BASE_AIECC_FLAGS} --get-xclbin \
		--xclbin-name=${@F} ../mlir/base.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }
	@# Upstream mlir-aie puts each core ELF one level deeper, in
	@# <design>.mlir.prj/elfs_main_core_<col>_<row>/, beside a throw-away
	@# probeElfs_* that it builds only to measure stack and static data size.
	@# The elfs_ prefix picks the real ones; check_stack.py and check_arena.py
	@# fail when they get no ELF, so this cannot become a check that checks nothing.
	python3 tools/check_arena.py ${BASE_ADDR} ${LAYOUT} ${BASE_PRJ}
	python3 tools/check_stack.py ${OBJDUMP} ${LAYOUT} ${BASE_PRJ}/elfs_*/elfs_*.elf
	@${PEANO_INSTALL_DIR}/bin/llvm-size ${BASE_PRJ}/elfs_main_core_0_2/elfs_main_core_0_2.elf \
		${BASE_PRJ}/elfs_main_core_0_3/elfs_main_core_0_3.elf | \
		awk 'NR > 1 && $$1 > 16384 { print "error: " $$6 " program " $$1 " B > 16384 B"; bad = 1 } \
		     NR > 1 { print "program memory " $$1 " B of 16384 B (" $$6 ")" } END { exit bad }'

${XCLBIN}: build/base/prefill_overlay.xclbin
	mkdir -p ${@D}
	cp $< $@

# each op's load-time configuration, as register writes: the matmul's is the base design's own
build/txn_mm/txn.mlir: build/mlir/base.mlir ${KERNEL_OBJS}
	rm -rf ${@D} && mkdir -p ${@D}
	cp build/mlir/base.mlir ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${BASE_AIECC_FLAGS} --get-txn --txn-name=txn.mlir base.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }
build/txn_attn/txn.mlir: ${ATTN_ADDR}
	rm -rf ${@D} && mkdir -p ${@D}
	cp ${ATTN_BUILD}/mlir/attn.mlir ${ATTN_BUILD}/kernel/attn.o ${@D}
	cd ${@D} && aiecc --no-progress --get-txn --txn-name=txn.mlir \
		attn.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }

${REGS}: tools/extract_txn2.py build/txn_mm/txn.mlir build/txn_attn/txn.mlir
	python3 tools/extract_txn2.py --ns bonsai_pf_overlay --base ${BASE_ADDR} \
		--op mm=build/txn_mm/txn.mlir --op attn=build/txn_attn/txn.mlir -o $@

# the engine keeps its own copies (FLM_DLL builds without this folder)
ENGINE_DIR := ${HOME_DIR}/../../../FLM_DLL/detail/bonsai_npu
ENGINE_SEQ := build/bonsai_prefill_seq.hpp
${ENGINE_SEQ}: tools/gen_engine_seq.py ${MM_DIR}/host/seq_gen.hpp ${ATTN_DIR}/host/seq_gen.hpp
	mkdir -p ${@D}
	python3 tools/gen_engine_seq.py ${MM_DIR}/host/seq_gen.hpp ${ATTN_DIR}/host/seq_gen.hpp $@
engine: ${REGS} ${ENGINE_SEQ} host/prefill_overlay.hpp host/overlay_layout.hpp
	cp ${ENGINE_SEQ} ${ENGINE_DIR}/bonsai_prefill_seq.hpp
	cp ${REGS} ${ENGINE_DIR}/bonsai_pf_overlay_configs.hpp
	cp host/overlay_layout.hpp ${ENGINE_DIR}/bonsai_pf_overlay_layout.hpp
	sed 's#"op_configs.hpp"#"bonsai_pf_overlay_configs.hpp"#; s#"overlay_layout.hpp"#"bonsai_pf_overlay_layout.hpp"#' \
		host/prefill_overlay.hpp > ${ENGINE_DIR}/bonsai_pf_overlay.hpp

# CI runs only `make bitstream`: fail if this build's tables differ from the engine's copies
check_engine: ${REGS} ${ENGINE_SEQ} host/overlay_layout.hpp
	cmp ${ENGINE_SEQ} ${ENGINE_DIR}/bonsai_prefill_seq.hpp
	cmp ${REGS} ${ENGINE_DIR}/bonsai_pf_overlay_configs.hpp
	cmp host/overlay_layout.hpp ${ENGINE_DIR}/bonsai_pf_overlay_layout.hpp

clean_all:
	-rm -rf build
