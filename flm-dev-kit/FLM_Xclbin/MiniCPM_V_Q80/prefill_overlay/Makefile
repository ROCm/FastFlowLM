# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# MiniCPM-V-4.7 q80 prefill overlay: the prefill bfp16 matmul and the prefill attention in one xclbin. See README.md.
#
#   make            base xclbin + switch tables
#   make bitstream  build/xclbins/prefill_overlay.xclbin (what CI builds)
#   make regs       host/op_configs.hpp (each op's configuration, from the standalone designs)
#   make pm         program size of an even and an odd core (limit 16384)
#   make engine     copy the host headers into FLM_DLL/detail/minicpm_v_4_7_q80_npu
#
# Peano only. Needs the AIE environment (see ../README.md, "Peano").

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
# --no-compile-host / --no-xchesscc / --no-xbridge / --get-xclbin /
# all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by
# default, and tools/gen_layout.py, check_arena.py and extract_txn2.py read it.
AIECC_FLAGS := --no-progress --get-input-with-addresses

MM_DIR := ${HOME_DIR}/../bfp16_mm
ATTN_DIR := ${HOME_DIR}/../gated_attention_prefill_chunked
MM_BUILD := ${MM_DIR}/build/OVL
ATTN_BUILD := ${ATTN_DIR}/build/final
MM_ADDR := ${MM_BUILD}/bitstream/from_iron/input_with_addresses.mlir
ATTN_ADDR := ${ATTN_BUILD}/bitstream/from_iron/input_with_addresses.mlir

LAYOUT := build/layout.json
LAYOUT_H := build/kernel/overlay_layout.h
KERNEL_OBJS := build/kernel/fused_e.o build/kernel/fused_o.o
KERNEL_SRCS := kernel/fused.cc $(wildcard ${MM_DIR}/kernel/*) $(wildcard ${ATTN_DIR}/kernel/*)
XCLBIN := build/xclbins/prefill_overlay.xclbin
REGS := host/op_configs.hpp

.PHONY: all standalone kernel bitstream regs pm engine check_engine clean_all
all: ${XCLBIN} ${REGS}
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN} check_engine
regs: ${REGS}

# the two standalone designs: their buffer addresses and their configuration are the overlay's
standalone:
	$(MAKE) -C ${MM_DIR} MODEL_TYPE=OVL bitstream
	$(MAKE) -C ${ATTN_DIR} bitstream
${MM_ADDR} ${ATTN_ADDR}: standalone

${LAYOUT} ${LAYOUT_H} host/overlay_layout.hpp: tools/gen_layout.py ${MM_ADDR} ${ATTN_ADDR}
	python3 tools/gen_layout.py ${MM_ADDR} ${ATTN_ADDR}

# fused_e.o: matmul even core (rows 2, 4) + attention; fused_o.o: odd core (rows 3, 5) + attention
build/kernel/fused_e.o: ${KERNEL_SRCS} ${LAYOUT_H}
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 -DOVL_EVEN=1 -I. \
		-c ${HOME_DIR}/kernel/fused.cc -o fused_e.o
build/kernel/fused_o.o: ${KERNEL_SRCS} ${LAYOUT_H}
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang++ ${PEANOWRAP2P_FLAGS} -DNPU2 -DOVL_EVEN=0 -I. \
		-c ${HOME_DIR}/kernel/fused.cc -o fused_o.o

build/mlir/%.mlir: iron/overlay_aie.py ${LAYOUT}
	mkdir -p ${@D}
	python3 iron/overlay_aie.py $* ${LAYOUT} > $@

# every core's arena must start right after the stack, where the standalone designs' buffers start
build/base/prefill_overlay.xclbin: build/mlir/base.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-xclbin \
		--xclbin-name=${@F} ../mlir/base.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }
	python3 tools/check_arena.py build/base/input_with_addresses.mlir ${LAYOUT} build/base/base.mlir.prj

${XCLBIN}: build/base/prefill_overlay.xclbin
	mkdir -p ${@D}
	cp $< $@

# each op's load-time configuration, as register writes, from its standalone design
build/txn_mm/txn.mlir: ${MM_ADDR}
	rm -rf ${@D} && mkdir -p ${@D}
	cp ${MM_BUILD}/mlir/gemm.mlir ${MM_BUILD}/kernel/gemm_e.o ${MM_BUILD}/kernel/gemm_o.o ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-txn --txn-name=txn.mlir \
		gemm.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }
build/txn_attn/txn.mlir: ${ATTN_ADDR}
	rm -rf ${@D} && mkdir -p ${@D}
	cp ${ATTN_BUILD}/mlir/attn.mlir ${ATTN_BUILD}/kernel/attn.o ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-txn --txn-name=txn.mlir attn.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }

${REGS}: tools/extract_txn2.py build/txn_mm/txn.mlir build/txn_attn/txn.mlir build/base/prefill_overlay.xclbin
	python3 tools/extract_txn2.py --ns mcv_q80_pf_overlay --base build/base/input_with_addresses.mlir \
		--op mm=build/txn_mm/txn.mlir --op attn=build/txn_attn/txn.mlir -o $@

pm: build/mlir/pm.mlir ${KERNEL_OBJS}
	rm -rf build/pm && mkdir -p build/pm
	cp ${KERNEL_OBJS} build/pm
	-cd build/pm && aiecc ${AIECC_FLAGS} --get-xclbin --xclbin-name=pm.xclbin ../mlir/pm.mlir > aiecc.log 2>&1 || { cat aiecc.log; exit 1; }
	@${PEANO_INSTALL_DIR}/bin/llvm-size build/pm/pm.mlir.prj/elfs_main_core_0_2/elfs_main_core_0_2.elf build/pm/pm.mlir.prj/elfs_main_core_0_3/elfs_main_core_0_3.elf

# the engine keeps its own copies (FLM_DLL builds without this folder)
ENGINE_DIR := ${HOME_DIR}/../../../FLM_DLL/detail/minicpm_v_4_7_q80_npu
engine: ${REGS} host/prefill_overlay.hpp host/overlay_layout.hpp
	cp ${REGS} ${ENGINE_DIR}/minicpm_v_q80_pf_overlay_configs.hpp
	cp host/overlay_layout.hpp ${ENGINE_DIR}/minicpm_v_q80_pf_overlay_layout.hpp
	sed 's#"op_configs.hpp"#"minicpm_v_q80_pf_overlay_configs.hpp"#; s#"overlay_layout.hpp"#"minicpm_v_q80_pf_overlay_layout.hpp"#' \
		host/prefill_overlay.hpp > ${ENGINE_DIR}/minicpm_v_q80_pf_overlay.hpp

# CI runs only `make bitstream`: fail if this build's tables differ from the engine's copies
check_engine: ${REGS} host/overlay_layout.hpp
	cmp ${REGS} ${ENGINE_DIR}/minicpm_v_q80_pf_overlay_configs.hpp
	cmp host/overlay_layout.hpp ${ENGINE_DIR}/minicpm_v_q80_pf_overlay_layout.hpp

clean_all:
	-rm -rf build
