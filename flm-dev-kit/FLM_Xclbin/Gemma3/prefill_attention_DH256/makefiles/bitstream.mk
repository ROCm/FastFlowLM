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
${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc.py ${AIECC_FLAGS} --aie-generate-xclbin \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	mkdir -p build/$(MODEL_TYPE)/xclbins
	cat ${@D}/*/input_with_addresses.mlir | grep -E "%(L_begin|L_end|window_size)_attn_core_" | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | sort > build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt
	@awk '{ n++; want = ($$1 ~ /^L_begin/) ? 61568 : (($$1 ~ /^L_end/) ? 11904 : 61600); \
	        if ($$2 != want) { printf "error: %s is at %s, FLM_DLL mha_d256_q2 expects %s\n", $$1, $$2, want; bad = 1 } } \
	      END { if (n == 0) { print "error: no RTP buffers found"; bad = 1 } exit bad }' build/$(MODEL_TYPE)/xclbins/rtp_addresses.txt
ifneq ($(ENABLE_CHESSCC),1)
	@for e in ${@D}/*/core_*.elf; do \
	  s=$$(${PEANO_INSTALL_DIR}/bin/llvm-size -A $$e | awk '$$1 == ".text" { print $$2 }'); \
	  echo "program $$(basename $$e) $$s bytes"; \
	  if [ "$$s" -gt 16384 ]; then echo "error: $$e program is over 16384 bytes"; exit 1; fi; \
	done
endif
	cp ${@} build/$(MODEL_TYPE)/xclbins/

${BITSTREAM_O_DIR}/from_iron/%.txt: ${MLIR_O_DIR}/%.mlir
	mkdir -p ${@D}
	cd ${@D} && aiecc.py -n ${AIECC_FLAGS} --aie-generate-npu-insts \
		--npu-insts-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	mkdir -p build/$(MODEL_TYPE)/insts
	cp ${@} build/$(MODEL_TYPE)/insts/

INSTS_TARGETS += ${IRON_BOTH_INSTS_TARGET}
XCLBIN_TARGETS += ${IRON_BOTH_XCLBIN_TARGET} 
