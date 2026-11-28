##===- Makefile - Qwen3.6-35B-A3B on the launch library ------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Every op is a folder here (kernel/, iron/, host/; its build in <op>/build/):
# its programs own the whole array while they run, its package
# <op>/build/pkg/<op>/ carries them and the op's header (metadata classes +
# seq_gen). A token or a prefill chunk is a runlist of them, the programs
# switched through the two PM banks (npu_utils).
#
#   make                every op's package (one op at a time) and its tests' hosts
#   make packages       every op's package (SKIP_OPS="a b": not these ops)
#   make dqmm           one op's package (= make -C dqmm package)
#   make test_dqmm      one op's tests on the NPU against the CPU (ARGS="..." for options)
#   make clean          every op's build/ and build/
#
# Everything but the hosts needs `source ~/setup.sh` first.
#
# Windows (GNU make from PowerShell after `. C:\dev\flm-devenv.ps1`): no AIE
# toolchain, so the kernels and images are not built. The programs are the
# engine's prebuilt packages, FLM_DLL/detail/aie_next/qwen3_6_moe_npu/pkg
# (PREBUILT_PKG; makefiles/windows.mk); the same targets then
#   make                every op's tests' hosts (MSVC), against those packages' headers
#   make packages       check every op's programs are in the prebuilt packages
#   make test_dqmm      one op's tests on the NPU against the CPU (ARGS="..." for options)
#   make tests          every op's tests, one op after another
#   make clean
##===---------------------------------------------------------------------===##

HOME_DIR := $(patsubst %/,%,$(dir $(realpath $(firstword $(MAKEFILE_LIST)))))
ifeq ($(OS),Windows_NT)
include ${HOME_DIR}/makefiles/windows.mk
endif
include ${HOME_DIR}/makefiles/variants.mk
# OPS: the package names, one for each variant folder <op>/<tag>/
OPS := $(sort ${VARIANT_PKGS})
.DEFAULT_GOAL := all

all: packages hosts
# one op after another: an op's aiecc runs take the machine's 8 threads
SKIP_OPS ?=
packages:
	for d in $(foreach op,$(filter-out ${SKIP_OPS},${OPS}),$(call op_dir,$(op))); do $(MAKE) -C $$d package || exit 1; done
hosts:
	for d in $(foreach op,${OPS},$(call op_dir,$(op))); do $(MAKE) -C $$d host || exit 1; done
${OPS}:
	$(MAKE) -C $(call op_dir,$@) package
$(addprefix test_,${OPS}):
	$(MAKE) -C $(call op_dir,$(patsubst test_%,%,$@)) test ARGS="${ARGS}"
tests:
	for d in $(foreach op,${OPS},$(call op_dir,$(op))); do $(MAKE) -C $$d test ARGS="${ARGS}" || exit 1; done
clean:
	rm -rf $(foreach d,${VARIANT_DIRS},${d}/build) ${HOME_DIR}/build

.PHONY: all packages hosts tests clean ${OPS} $(addprefix test_,${OPS})
