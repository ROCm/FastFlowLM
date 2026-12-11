# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

MLIR_O_DIR := build/mlir
BITSTREAM_O_DIR := build/bitstream
XCLBIN_DIR := build/xclbins

IRON_SRCS := $(wildcard $(HOME_DIR)/iron/*_aie.py)
IRON_DEPS := $(wildcard $(HOME_DIR)/iron/*.py)
MLIR_TARGETS := $(patsubst $(HOME_DIR)/iron/%_aie.py,$(MLIR_O_DIR)/%.mlir,$(IRON_SRCS))
XCLBIN_TARGETS := $(patsubst $(HOME_DIR)/iron/%_aie.py,$(BITSTREAM_O_DIR)/%.xclbin,$(IRON_SRCS))
EXPORT_TARGETS := $(XCLBIN_DIR)/mtp_projection.xclbin
ADDRESSED_MLIR := $(BITSTREAM_O_DIR)/mtp_projection.mlir.prj/input_with_addresses.mlir

.PRECIOUS: $(MLIR_TARGETS)

AIECC_FLAGS := --aie-generate-cdo --no-compile-host
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
else
AIECC_FLAGS += --no-xchesscc --no-xbridge
endif

$(MLIR_O_DIR)/%.mlir: $(HOME_DIR)/iron/%_aie.py $(IRON_DEPS)
	mkdir -p $(@D)
	python3 $< $(IRON_ARGS) > $@

$(XCLBIN_TARGETS) &: $(MLIR_TARGETS) $(KERNEL_OBJS)
	mkdir -p $(BITSTREAM_O_DIR)
	cp $(KERNEL_OBJS) $(BITSTREAM_O_DIR)
	cd $(BITSTREAM_O_DIR) && aiecc.py $(AIECC_FLAGS) --aie-generate-xclbin \
		--xclbin-name=mtp_projection.xclbin ../mlir/mtp_projection.mlir
	mkdir -p $(XCLBIN_DIR)
	cp $(BITSTREAM_O_DIR)/mtp_projection.xclbin $(XCLBIN_DIR)/mtp_projection.xclbin
	grep "%RTP" $(ADDRESSED_MLIR) | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee $(XCLBIN_DIR)/mtp_projection_rtp_addresses.txt

$(EXPORT_TARGETS): $(XCLBIN_TARGETS)
