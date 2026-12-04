# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Qwen3.5-4B DFlash2 drafter overlay (dflash2.xclbin of Qwen3.5-4B-DFlash2-NPU2; built as build/xclbins/verify.xclbin):
# Inkling-2-Mini's drafter overlay with head-dim 256 context attention (OP_ATTN, ATTN_HD=256). make kernel | bitstream | host

KERNEL_ARGS += -DATTN_HD=256
include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

include makefiles/kernel.mk
include makefiles/bitstream.mk
include makefiles/host.mk
CXX_FLAGS += -DATTN_HD=256

.PHONY: all kernel bitstream host clean clean_all
all: bitstream host
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN_TARGETS}
host: ${HOST_C_TARGET}

clean:
	-@rm -rf build/host ${HOST_C_TARGET}

clean_all:
	-@rm -rf build *.exe
