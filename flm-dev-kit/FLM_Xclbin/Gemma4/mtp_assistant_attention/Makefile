# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
#
# Gemma4 Assistant four-head attention kernel over the frozen target KV.

include makefiles/common.mk

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
KERNEL_ARGS :=
IRON_ARGS :=

include makefiles/kernel.mk
include makefiles/bitstream.mk

.PHONY: all kernel link bitstream clean clean_all

all: bitstream

kernel: $(KERNEL_OBJS)

link: $(MLIR_TARGETS)

bitstream: $(EXPORT_TARGETS)

clean clean_all:
	-@rm -rf build log routes
