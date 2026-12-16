# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The op packages of qwen3_6_moe_npu: which ones `make ops` builds, and how.
# The Makefile includes this file after it sets ROOT and OPS_BUILD.
#
# CI caches the op packages by this file, config/ and the op sources
# (.github/workflows/devkit-aie4.yml), not by the Makefile. So put here only
# what changes the op packages; image folder names and the engine library
# stay in the Makefile.

# The op list is config/*.toml: one op package each.
KERNEL_ROOT := $(ROOT)/std_ops
AIE_SETUP ?= $(HOME)/setup.sh

# The only target that compiles the ops (AIE toolchain; one op at a time). AIECC_J sets
# aiecc's threads (std_ops/makefiles/op.mk, default 8); keep the machine at 8 compile
# threads or fewer. config/<pkg>.toml: make -C <op> cached_package with CONFIG=that
# file and OP_BLD=$(OPS_BUILD)/<pkg> (a package built before from the same sources,
# config and toolchain comes from the op's cache).
ops:
ifeq ($(OS),Windows_NT)
	@echo "ops: the AIE toolchain is Linux only (see ../MLIR_AIE_SETUP.md)"; exit 1
else
	@test -f $(AIE_SETUP) || { echo "ops: no AIE toolchain at AIE_SETUP=$(AIE_SETUP) (see ../MLIR_AIE_SETUP.md)"; exit 1; }
	bash -c 'source $(AIE_SETUP) >/dev/null && export MAKEFLAGS= && \
		for config in config/*.toml; do pkg=$$(basename $$config .toml); \
			d=$$($(KERNEL_ROOT)/tools/op_dir.sh $$pkg) || exit 1; \
			make -C $(KERNEL_ROOT)/$$d cached_package PKG=$$pkg CONFIG=$(abspath config)/$$pkg.toml OP_BLD=$(OPS_BUILD)/$$pkg || exit 1; \
		done'
	@touch $(OPS_STAMP)
endif
