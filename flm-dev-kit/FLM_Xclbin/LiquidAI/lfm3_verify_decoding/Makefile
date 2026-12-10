# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
.DEFAULT_GOAL := all
include makefiles/common.mk

MODEL_TYPE ?= LFM3_1_7B
KERNEL_ARGS := -DMODEL_TYPE=$(MODEL_TYPE)
IRON_ARGS := $(MODEL_TYPE)

include makefiles/kernel.mk
include makefiles/bitstream.mk
include makefiles/host.mk

.PHONY: all kernel link bitstream clean
all: bitstream
kernel: $(KERNEL_OBJS)
link: $(IRON_BOTH_MLIR_TARGET)
bitstream: $(XCLBIN_TARGETS)
clean:
	$(RM) -r build
