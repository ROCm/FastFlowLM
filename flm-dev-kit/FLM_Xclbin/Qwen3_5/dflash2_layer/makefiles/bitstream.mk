# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

MLIR_O_DIR := build/mlir
BITSTREAM_O_DIR := build/bitstream

IRON_SRC := $(wildcard ${HOME_DIR}/iron/*_aie.py)
IRON_OTHER_SRC := $(wildcard ${HOME_DIR}/iron/*.py)
IRON_MLIR_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${MLIR_O_DIR}/%.mlir, ${IRON_SRC})
IRON_XCLBIN_TARGET := $(patsubst ${HOME_DIR}/iron/%_aie.py, ${BITSTREAM_O_DIR}/from_iron/%.xclbin, ${IRON_SRC})

.PRECIOUS: ${IRON_MLIR_TARGET}

# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo /
# --alloc-scheme=basic-sequential all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by default,
# and input_physical.mlir (which check_routes.py reads) needs the generic form
# --get=input_physical.mlir. Both land beside the xclbin, not in <design>.mlir.prj/.
AIECC_FLAGS := --no-progress --get-input-with-addresses

${MLIR_O_DIR}/%.mlir: ${HOME_DIR}/iron/%_aie.py ${IRON_OTHER_SRC}
	mkdir -p ${@D}
	python3 $< > $@

${BITSTREAM_O_DIR}/from_iron/%.xclbin: ${MLIR_O_DIR}/%.mlir ${KERNEL_OBJS}
	mkdir -p ${@D}
	cp ${KERNEL_OBJS} ${@D}
	cd ${@D} && aiecc ${AIECC_FLAGS} --get-xclbin --get=input_physical.mlir \
		--xclbin-name=${@F} $(<:${MLIR_O_DIR}/%=../../mlir/%)
	python3 ${HOME_DIR}/check_routes.py ${@D}/input_physical.mlir $<
	mkdir -p build/xclbins
	cp ${@} build/xclbins/

XCLBIN_TARGETS += ${IRON_XCLBIN_TARGET}
