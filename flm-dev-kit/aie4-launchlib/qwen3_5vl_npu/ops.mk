# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# The op packages of qwen3_5vl_npu: which ones `make ops` builds, and how.
# The Makefile includes this file after it sets ROOT and OPS_BUILD.
#
# CI caches the op packages by this file, config/ and the op sources
# (.github/workflows/devkit-aie4.yml), not by the Makefile. So put here only
# what changes the op packages; image folder names and the engine library
# stay in the Makefile.

# the sizes this engine serves; config/<size> holds each size's text ops
SIZES := 2b 4b
KERNEL_ROOT := $(ROOT)/std_ops
AIE_SETUP ?= $(HOME)/setup.sh
# the op sets `make ops` builds: config/<set>/*.toml
CONFIG_SETS ?= common $(SIZES)

# The only target that compiles the ops (AIE toolchain; at most 8 compile threads on the
# machine, one op at a time). config/<set>/<op>.toml: make -C <op> cached_package with
# CONFIG=that file and OP_BLD=$(OPS_BUILD)/<set>/<op> (a package built before from the
# same sources, config and toolchain comes from the op's cache).
ops:
ifeq ($(OS),Windows_NT)
	@echo "ops: the AIE toolchain is Linux only (see ../MLIR_AIE_SETUP.md)"; exit 1
else
	@test -f $(AIE_SETUP) || { echo "ops: no AIE toolchain at AIE_SETUP=$(AIE_SETUP) (see ../MLIR_AIE_SETUP.md)"; exit 1; }
	bash -c 'source $(AIE_SETUP) >/dev/null && export MAKEFLAGS= && \
		for set in $(CONFIG_SETS); do for config in config/$$set/*.toml; do op=$$(basename $$config .toml); \
			d=$$($(KERNEL_ROOT)/tools/op_dir.sh $$op) || exit 1; \
			make -C $(KERNEL_ROOT)/$$d cached_package PKG=$$op CONFIG=$(abspath config)/$$set/$$op.toml OP_BLD=$(OPS_BUILD)/$$set/$$op || exit 1; \
		done; done'
	@touch $(OPS_STAMP)
endif
