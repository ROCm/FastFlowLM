##===- Makefile - std_ops library -----------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

HOME_DIR := $(patsubst %/,%,$(dir $(realpath $(firstword $(MAKEFILE_LIST)))))
ifeq ($(OS),Windows_NT)
include ${HOME_DIR}/makefiles/windows.mk
endif
include ${HOME_DIR}/makefiles/variants.mk
OPS := $(sort ${VARIANT_PKGS})
.DEFAULT_GOAL := all

all: packages hosts
SKIP_OPS ?=
packages:
	for op in $(filter-out ${SKIP_OPS},${OPS}); do $(MAKE) -C $(call op_dir,$$op) package PKG=$$op || exit 1; done
hosts:
	for op in ${OPS}; do $(MAKE) -C $(call op_dir,$$op) host PKG=$$op || exit 1; done
${OPS}:
	$(MAKE) -C $(call op_dir,$@) package PKG=$@
$(addprefix test_,${OPS}):
	$(MAKE) -C $(call op_dir,$(patsubst test_%,%,$@)) test PKG=$(patsubst test_%,%,$@) ARGS="${ARGS}"
tests:
	for op in ${OPS}; do $(MAKE) -C $(call op_dir,$$op) test PKG=$$op ARGS="${ARGS}" || exit 1; done
clean:
	rm -rf $(foreach d,${VARIANT_DIRS},${d}/build) ${HOME_DIR}/build

.PHONY: all packages hosts tests clean ${OPS} $(addprefix test_,${OPS})
