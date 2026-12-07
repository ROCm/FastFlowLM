# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

# MLIR stuff

MLIR_O_DIR := build/$(MODEL_TYPE)/mlir
BITSTREAM_O_DIR := build/$(MODEL_TYPE)/bitstream
RTP_EXPECTED := $(HOME_DIR)/rtp_expected/verify_$(MODEL_TYPE).txt


IRON_BOTH_SRC := $(wildcard ${HOME_DIR}/iron/*_aie.py)
IRON_OTHER_SRC := $(wildcard ${HOME_DIR}/iron/*.py) ${EXTRA_IRON_DEPS}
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
	python3 $< ${IRON_ARGS} > $@

# Build xclbin
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS} $(RTP_EXPECTED)
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc.py ${AIECC_FLAGS} --aie-generate-xclbin \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	mkdir -p build/$(MODEL_TYPE)/xclbins
	grep "%RTP" ${@D}/$*.mlir.prj/input_with_addresses.mlir | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt
	@sort build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt | diff -u $(RTP_EXPECTED) - || \
		{ rm -f $@ build/$(MODEL_TYPE)/xclbins/verify.xclbin; exit 1; }
	cp ${@} build/$(MODEL_TYPE)/xclbins/verify.xclbin

XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET}
