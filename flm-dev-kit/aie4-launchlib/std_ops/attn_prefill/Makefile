##===- attn_prefill/Makefile -------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# attn_prefill: prefill's attention: L rows against the cache.
#   make package    build/pkg/attn_prefill/: attn_prefill and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := attn_prefill
PROGRAMS := attn_prefill
# the tests also run these ops' programs: the chain of the test has the
# default numbers, so only with the default config
ifeq ($(abspath $(or ${CONFIG},$(dir $(lastword $(MAKEFILE_LIST)))config.toml)),$(abspath $(dir $(lastword $(MAKEFILE_LIST)))config.toml))
TEST_OPS := qk_norm_rope attn
endif
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
# the shared attention math (attn/kernel/attn_core.hpp)
KERNEL_ARGS := -I${HOME_DIR}/attn/kernel
${KERNEL_OBJS}: $(wildcard ${HOME_DIR}/attn/kernel/*.hpp)
