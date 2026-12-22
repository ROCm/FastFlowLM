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

AIECC_FLAGS := --aie-generate-cdo --no-compile-host
ENABLE_CHESSCC ?= 0
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
else
AIECC_FLAGS += --no-xchesscc --no-xbridge
endif
# iron generate mlir
${MLIR_O_DIR}/%.mlir: ${HOME_DIR}/iron/%_aie.py ${IRON_OTHER_SRC}
	mkdir -p ${@D}
	ENABLE_CHESSCC=$(ENABLE_CHESSCC) python3 $< ${IRON_ARGS} > $@

# Build xclbin
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc.py ${AIECC_FLAGS} --aie-generate-xclbin \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	@# aiecc may pair packet flows on shared arbiters differently from build to
	@# build, and some pairings deadlock the layer: insist on the validated one,
	@# and drop the xclbin otherwise so a rerun cannot take it as up to date.
	@# ARBITER_WRITE=1 records the current pairing as the golden (do this only
	@# for a build that then passes on the NPU). See check_packet_arbiters.py.
	@if [ "$(ARBITER_WRITE)" = "1" ]; then \
	  python3 ${HOME_DIR}/makefiles/check_packet_arbiters.py ${@D}/$(notdir $<).prj/input_physical.mlir \
	    --write ${HOME_DIR}/makefiles/packet_arbiters_$(MODEL_TYPE).txt || { rm -f $@; exit 1; }; \
	elif [ ! -f ${HOME_DIR}/makefiles/packet_arbiters_$(MODEL_TYPE).txt ]; then \
	  echo "error: no makefiles/packet_arbiters_$(MODEL_TYPE).txt; build with ARBITER_WRITE=1, then validate on the NPU"; \
	  rm -f $@; exit 1; \
	else \
	  python3 ${HOME_DIR}/makefiles/check_packet_arbiters.py ${@D}/$(notdir $<).prj/input_physical.mlir \
	    ${HOME_DIR}/makefiles/packet_arbiters_$(MODEL_TYPE).txt || { rm -f $@; exit 1; }; \
	fi
	@# 512-bit vector loads/stores need 64-byte aligned buffers on AIE2P, and a
	@# misaligned access is silently truncated, so fail the build instead.
	@grep -hoE 'address = [0-9]+ : i32.*sym_name = "[^"]+"' ${@D}/*/input_with_addresses.mlir \
	  | sed -E 's/address = ([0-9]+).*sym_name = "([^"]+)"/\1 \2/' \
	  | awk '$$2 !~ /^RTP_/ && $$1 % 64 != 0 { printf "error: buffer %s at address %s is not 64-byte aligned\n", $$2, $$1; bad = 1 } \
	         END { if (bad) { exit 1 } }' || { rm -f $@; exit 1; }
ifneq ($(ENABLE_CHESSCC),1)
	@${HOME_DIR}/makefiles/check_peano_stack.sh ${@D}/*/*.elf
endif
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cp ${@} build/$(MODEL_TYPE)/xclbins/
	cat ${@D}/*/input_with_addresses.mlir | grep "%RTP" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt

XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET} 
