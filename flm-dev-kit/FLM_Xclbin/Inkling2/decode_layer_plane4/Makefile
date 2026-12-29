# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# Inkling-2-Mini decode overlay, plane4 KV variant. make kernel | bitstream | host
#
# -DPLANE4_KV selects the packed plane4 KV path of kernel/glue.hpp (OP_ATTN's
# packing, self-attention and cache loop) and pulls in kernel/tq4_aie.h.

include makefiles/common.mk
HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

KERNEL_ARGS := -DPLANE4_KV

include makefiles/kernel.mk
include makefiles/bitstream.mk
include makefiles/host.mk

.PHONY: all kernel bitstream host clean clean_all
all: bitstream host
kernel: ${KERNEL_OBJS}
bitstream: ${XCLBIN_TARGETS}
host: ${HOST_C_TARGET}

clean:
	-@rm -rf build/host ${HOST_C_TARGET}

clean_all:
	-@rm -rf build *.exe
