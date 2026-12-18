# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Qwen3.5-4B / -9B DFlash2 drafter overlay (dflash2.xclbin of Qwen3.5-<n>B-DFlash2-NPU2; built as
# build/xclbins/verify.xclbin): Inkling-2-Mini's drafter overlay with the drafter's head dim in the context attention
# (OP_ATTN; ATTN_HD=256 the 4B, ATTN_HD=128 the 9B). make [ATTN_HD=128] kernel | bitstream | host

ATTN_HD ?= 256
KERNEL_ARGS += -DATTN_HD=${ATTN_HD}
include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

include makefiles/kernel.mk
include makefiles/bitstream.mk
include makefiles/host.mk
CXX_FLAGS += -DATTN_HD=${ATTN_HD}

.PHONY: all kernel bitstream host clean clean_all
all: bitstream host
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN_TARGETS}
host: ${HOST_C_TARGET}

clean:
	-@rm -rf build/host ${HOST_C_TARGET}

clean_all:
	-@rm -rf build *.exe
