# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

MLIR_O_DIR := build/mlir
BITSTREAM_O_DIR := build/bitstream
XCLBIN_DIR := build/xclbins

IRON_SRCS := $(wildcard $(HOME_DIR)/iron/*_aie.py)
IRON_DEPS := $(wildcard $(HOME_DIR)/iron/*.py)
MLIR_TARGETS := $(patsubst $(HOME_DIR)/iron/%_aie.py,$(MLIR_O_DIR)/%.mlir,$(IRON_SRCS))
XCLBIN_TARGETS := $(patsubst $(HOME_DIR)/iron/%_aie.py,$(BITSTREAM_O_DIR)/%.xclbin,$(IRON_SRCS))
EXPORT_TARGETS := $(XCLBIN_DIR)/mtp_projection.xclbin
# Upstream aiecc leaves input_with_addresses.mlir in the output
# directory (where aiecc runs), not inside <design>.mlir.prj/.
ADDRESSED_MLIR := $(BITSTREAM_O_DIR)/input_with_addresses.mlir

.PRECIOUS: $(MLIR_TARGETS)

# Upstream mlir-aie: aiecc is a C++ binary named `aiecc` (no .py).
# Output selectors are --get-<thing>. Host building is opt-in, Peano is the
# default compiler and linker, and --alloc-scheme is gone, so
# --no-compile-host / --no-xchesscc / --no-xbridge / --aie-generate-cdo /
# --alloc-scheme=basic-sequential all simply disappear.
# --get-input-with-addresses is needed: the file is no longer written by default.
AIECC_FLAGS := --no-progress --get-input-with-addresses
ifeq ($(ENABLE_CHESSCC),1)
AIECC_FLAGS += --xchesscc --xbridge
endif

$(MLIR_O_DIR)/%.mlir: $(HOME_DIR)/iron/%_aie.py $(IRON_DEPS)
	mkdir -p $(@D)
	python3 $< $(IRON_ARGS) > $@

$(XCLBIN_TARGETS) &: $(MLIR_TARGETS) $(KERNEL_OBJS)
	mkdir -p $(BITSTREAM_O_DIR)
	cp $(KERNEL_OBJS) $(BITSTREAM_O_DIR)
	cd $(BITSTREAM_O_DIR) && aiecc $(AIECC_FLAGS) --get-xclbin \
		--xclbin-name=mtp_projection.xclbin ../mlir/mtp_projection.mlir
	mkdir -p $(XCLBIN_DIR)
	cp $(BITSTREAM_O_DIR)/mtp_projection.xclbin $(XCLBIN_DIR)/mtp_projection.xclbin
	grep "%RTP" $(ADDRESSED_MLIR) | grep "aie.buffer" | awk '{print $$1, $$6}' | sed 's/%//g' | tee $(XCLBIN_DIR)/mtp_projection_rtp_addresses.txt

$(EXPORT_TARGETS): $(XCLBIN_TARGETS)
