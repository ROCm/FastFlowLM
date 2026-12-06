##===- gdn_prefill/Makefile ---------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
##===---------------------------------------------------------------------===##

include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk

# gdn_prefill_q8 links 8 hand-scheduled asm leaves; build C++ wrapper for size to fit 16 KB PM.
%/kernel/gdn_prefill_q8.o: KERNEL_ARGS += -Oz
