##===- Makefile - Qwen3.6-35B-A3B on the launch library ------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Every op is a folder of ops/ (kernel/, iron/, host/): its programs own the
# whole array while they run, its package build/pkg/<op>/ carries them and the
# op's header (metadata classes + seq_gen). A token or a prefill chunk is a
# runlist of them, the programs switched through the two PM banks (npu_utils).
#
#   make                every op's package (one op at a time) and its tests' hosts
#   make packages       every op's package
#   make dqmm           one op's package (= make -C ops/dqmm package)
#   make test_dqmm      one op's tests on the NPU against the CPU (ARGS="..." for options)
#   make clean
#
# Everything but the hosts needs `source ~/setup.sh` first.
##===---------------------------------------------------------------------===##

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
OPS := $(sort $(notdir $(patsubst %/,%,$(dir $(wildcard ${HOME_DIR}/ops/*/Makefile)))))
.DEFAULT_GOAL := all

all: packages hosts
# one op after another: an op's aiecc runs take the machine's 8 threads
packages:
	for op in ${OPS}; do $(MAKE) -C ops/$$op package || exit 1; done
hosts:
	for op in ${OPS}; do $(MAKE) -C ops/$$op host || exit 1; done
${OPS}:
	$(MAKE) -C ops/$@ package
$(addprefix test_,${OPS}):
	$(MAKE) -C ops/$(patsubst test_%,%,$@) test ARGS="${ARGS}"
clean:
	rm -rf ${HOME_DIR}/build

.PHONY: all packages hosts clean ${OPS} $(addprefix test_,${OPS})
