# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

# MLIR stuff

MLIR_O_DIR := build/$(MODEL_TYPE)/mlir
BITSTREAM_O_DIR := build/$(MODEL_TYPE)/bitstream


IRON_BOTH_SRC := $(wildcard ${HOME_DIR}/iron/*_aie.py)
IRON_OTHER_SRC := $(wildcard ${HOME_DIR}/iron/*.py)
IRON_BOTH_MLIR_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${MLIR_O_DIR}/%.mlir, ${IRON_BOTH_SRC})
IRON_BOTH_XCLBIN_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${BITSTREAM_O_DIR}/from_iron/%.xclbin, ${IRON_BOTH_SRC})
IRON_BOTH_INSTS_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${BITSTREAM_O_DIR}/from_iron/%.txt, ${IRON_BOTH_SRC})

.PRECIOUS: ${IRON_BOTH_MLIR_TARGET} 

# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo /
# --alloc-scheme=basic-sequential all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by default.
AIECC_FLAGS := --no-progress --get-input-with-addresses
ENABLE_CHESSCC ?= 0
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
endif
# iron generate mlir
${MLIR_O_DIR}/%.mlir: ${HOME_DIR}/iron/%_aie.py ${IRON_OTHER_SRC}
	mkdir -p ${@D}
	python3 $< ${IRON_ARGS} > $@

# Build xclbin
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-xclbin \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cp ${@} build/$(MODEL_TYPE)/xclbins/
	@# the test host's seq_gen.hpp and the engine's qwen3_asr_prefill_seq.hpp hard-code these
	@# Upstream aiecc writes input_with_addresses.mlir beside the xclbin, not in
	@# <design>.mlir.prj/. The old glob matched nothing and the pipeline still
	@# exited 0, so the [ -s ] guard turns "found nothing" into a failure.
	grep -E "%(K_div_k|rtp_act)_" ${@D}/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | sort | tee build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt
	@[ -s build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt ] || { echo "error: no K_div_k / rtp_act buffers found in ${@D}/input_with_addresses.mlir"; exit 1; }

${BITSTREAM_O_DIR}/from_iron/%.txt: ${MLIR_O_DIR}/%.mlir
	mkdir -p ${@D}
	cd ${@D} && aiecc -n ${AIECC_FLAGS} --get-npu-insts \
		--npu-insts-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	mkdir -p build/$(MODEL_TYPE)/insts
	cp ${@} build/$(MODEL_TYPE)/insts/

INSTS_TARGETS += ${IRON_BOTH_INSTS_TARGET}
XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET} 
