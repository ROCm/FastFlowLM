# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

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
# --get-input-with-addresses is needed: the file is no longer written by
# default, and the rtp scrape below reads it.
AIECC_FLAGS := --no-progress --get-input-with-addresses
ENABLE_CHESSCC ?= 0
ifeq ($(ENABLE_CHESSCC),1)
$(error dec_loop is Peano only)
endif
# iron generate mlir
${MLIR_O_DIR}/%.mlir: ${HOME_DIR}/iron/%_aie.py ${IRON_OTHER_SRC}
	mkdir -p ${@D}
	ENABLE_CHESSCC=$(ENABLE_CHESSCC) python3 $< ${IRON_ARGS} > $@

# Build xclbin (each design in its own folder: aiecc writes the core ELFs into its working folder)
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}/$*
	cp ${KERNEL_OBJS} ${@D}/$*
	cd ${@D}/$* && aiecc ${AIECC_FLAGS} --get-xclbin \
		--xclbin-name=$*.xclbin ../../../mlir/$*.mlir
	cp ${@D}/$*/$*.xclbin $@
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cp ${@} build/$(MODEL_TYPE)/xclbins/
	@# RTP buffers (none in this design; kept for the rtp lock check)
	@# Upstream aiecc writes input_with_addresses.mlir into its output
	@# directory, which is this design's own folder, not one level down in
	@# <design>.mlir.prj/. Each design already builds in its own folder, so the
	@# three designs cannot overwrite each other's copy under make -j.
	cat ${@D}/$*/input_with_addresses.mlir | grep "%rtp_" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | sort > build/$(MODEL_TYPE)/xclbins/rtp_addresses_$*.txt
	@# One `make bitstream` builds all three designs into one build directory,
	@# so verify_rtp.py cannot be pointed at the directory: it would find three
	@# files that disagree about the same buffer name and stop. Check each
	@# design against its own file instead, as it is built.
	@python3 -I ${HOME_DIR}/../../tools/rtp/verify_rtp.py \
	    --unit parakeet_tdt/dec_loop --model-type $(MODEL_TYPE) \
	    --mlir ${@D}/$*/input_with_addresses.mlir

${BITSTREAM_O_DIR}/from_iron/%.txt: ${MLIR_O_DIR}/%.mlir
	mkdir -p ${@D}/$*
	cd ${@D}/$* && aiecc -n ${AIECC_FLAGS} --get-npu-insts \
		--npu-insts-name=$*.txt ../../../mlir/$*.mlir
	cp ${@D}/$*/$*.txt $@
	mkdir -p build/$(MODEL_TYPE)/insts
	cp ${@} build/$(MODEL_TYPE)/insts/

INSTS_TARGETS += ${IRON_BOTH_INSTS_TARGET}
XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET}
