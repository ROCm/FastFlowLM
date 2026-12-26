# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

# MLIR stuff

MLIR_O_DIR := build/$(MODEL_TYPE)/mlir
BITSTREAM_O_DIR := build/$(MODEL_TYPE)/bitstream


IRON_BOTH_SRC := $(wildcard ${HOME_DIR}/iron/*_aie.py)
IRON_OTHER_SRC := $(wildcard ${HOME_DIR}/iron/*.py)
IRON_OTHER_SRC += $(wildcard ${HOME_DIR}/iron/models/*.py)
IRON_BOTH_MLIR_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${MLIR_O_DIR}/%.mlir, ${IRON_BOTH_SRC})
IRON_BOTH_XCLBIN_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${BITSTREAM_O_DIR}/from_iron/%.xclbin, ${IRON_BOTH_SRC})

.PRECIOUS: ${IRON_BOTH_MLIR_TARGET} 

# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo /
# --alloc-scheme=basic-sequential all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by default.
AIECC_FLAGS := --no-progress --get-input-with-addresses
# ENABLE_CHESSCC is set by the top-level Makefile (Peano by default).
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
endif
# iron generate mlir
${MLIR_O_DIR}/%.mlir: ${HOME_DIR}/iron/%_aie.py ${IRON_OTHER_SRC}
	mkdir -p ${@D}
	ENABLE_CHESSCC=$(ENABLE_CHESSCC) python3 $< ${IRON_ARGS} > $@

# Build xclbin
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-xclbin \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cp ${@} build/$(MODEL_TYPE)/xclbins/layer.xclbin
	@# Upstream aiecc writes input_with_addresses.mlir beside the xclbin, not
	@# one level down in <design>.mlir.prj/. The `[ -s ]` guard turns "the
	@# scrape matched nothing" into a failure: this file is what the lock
	@# check compares against, so an empty one would pass while checking
	@# nothing.
	cat ${@D}/input_with_addresses.mlir | grep "%RTP" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt
	@[ -s build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt ] || { echo "error: no RTP buffers scraped from ${@D}/input_with_addresses.mlir"; exit 1; }
	@# The kernels reach into these buffers with 512-bit vector ops, which aie_api
	@# requires to be 64-byte aligned on AIE2P -- and the hardware truncates a
	@# misaligned access down to the boundary below instead of faulting, so a
	@# buffer that drifts off 64 bytes corrupts data with no diagnostic at all.
	@# Fail here rather than in the logits.  See kernels/aie_array_layout.h.
	@# gdl_rms_state (iron/rms_residual.py) holds two int32 flags that are only
	@# accessed as scalars, so it is exempt.
	@grep -hoE 'address = [0-9]+ : i32.*sym_name = "[^"]+"' ${@D}/input_with_addresses.mlir \
	  | sed -E 's/address = ([0-9]+).*sym_name = "([^"]+)"/\1 \2/' \
	  | awk '$$2 != "gdl_rms_state" && $$1 % 64 != 0 { printf "error: buffer %s at address %s is not 64-byte aligned\n", $$2, $$1; bad = 1 } \
	         END { if (bad) exit 1 }' 
ifneq ($(ENABLE_CHESSCC),1)
	@# Upstream mlir-aie puts each core ELF one level deeper, in
	@# <design>.mlir.prj/elfs_main_core_<col>_<row>/, and leaves a second set of
	@# throw-away probeElfs_* beside them that it builds only to measure stack
	@# and static data size. Every buffer in a probe ELF sits at address 0, so
	@# the old */*.elf glob would both miss the real ELFs and feed this check
	@# nonsense. Name the elfs_ directories instead. Upstream aiecc now runs a
	@# stack check of its own, from the call graph; this one is a second,
	@# independent bound (the sum of the SP adjustments in the linked ELF), so
	@# it is kept. A glob that matches nothing still fails the build loudly.
	@${HOME_DIR}/makefiles/check_peano_stack.sh ${@D}/*.mlir.prj/elfs_*/*.elf
endif

XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET} 
