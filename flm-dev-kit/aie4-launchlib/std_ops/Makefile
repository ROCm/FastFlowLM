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
#   make route          every op's <op>/build/route/routes.html, and build/routes.html:
#                       every program's routing on one page (common/route_viz)
#   make clean          every op's build/ and build/
#
# Everything but the hosts needs `source ~/setup.sh` first.
##===---------------------------------------------------------------------===##

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
OPS := $(sort $(notdir $(patsubst %/,%,$(dir $(wildcard ${HOME_DIR}/*/Makefile)))))
.DEFAULT_GOAL := all

all: packages hosts
# one op after another: an op's aiecc runs take the machine's 8 threads
SKIP_OPS ?=
packages:
	for op in $(filter-out ${SKIP_OPS},${OPS}); do $(MAKE) -C $$op package || exit 1; done
hosts:
	for op in ${OPS}; do $(MAKE) -C $$op host || exit 1; done
${OPS}:
	$(MAKE) -C $@ package
$(addprefix test_,${OPS}):
	$(MAKE) -C $(patsubst test_%,%,$@) test ARGS="${ARGS}"
route routes:
	for op in ${OPS}; do $(MAKE) -C $$op route || exit 1; done
	mkdir -p build
	python3 ${HOME_DIR}/../common/route_viz/route_viz.py $(foreach op,${OPS},${op}/build/route/images) \
		-o build/routes.html --mlir-json build/routes_mlir.json $(if $(wildcard route_tags.json),--tags route_tags.json)
clean:
	rm -rf $(foreach op,${OPS},${HOME_DIR}/${op}/build) ${HOME_DIR}/build

.PHONY: all packages hosts route routes clean ${OPS} $(addprefix test_,${OPS})
