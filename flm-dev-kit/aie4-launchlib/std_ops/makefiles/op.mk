# makefiles/op.mk -- one op folder (<op>/): its programs' package, its tests, all built in <op>/build/.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# An op's Makefile sets OP, PROGRAMS (its array programs, iron/<program>_design.py
# each) and, if its tests run other ops too, TEST_OPS (their packages are built
# in their own folders for `make test` and linked into this op's package root;
# HEADER_OPS: only their headers); then includes this file.
#
#   make package   iron/<program>_design.py -> build/gen/<program>_params.hpp
#                  kernel/*.cc -> build/kernel/*.o (Peano, one object a file)
#                  iron/<program>_design.py -> build/<program>/<program>.mlir
#                  aiecc (one at a time) -> build/<program>/<program>.elf
#                  make_package.py -> build/pkg/<op>/<program>/ (cores at both PM banks)
#                  host/<op>_seq.hpp + build/gen/*_params.hpp -> build/pkg/<op>/include/
#   make cached_package  the package from the op's cache (build/cache/<key>/) when one
#                  was built from the same sources, config values and toolchain, else
#                  built from scratch and stored there; make test uses it
#   make host      host/test_*.cpp -> build/test_*.exe
#   make test      package (and TEST_OPS' packages) and host, then every test on
#                  the NPU against the CPU reference: make test ARGS="--L 64"
#   make trace     build/trace/<program>/studio.html: the program with the trace on
#                  (<op>/trace.toml, NPU_Visualization), run twice
#                  by host/trace_<op>.cpp
#   make dataflow  build/trace/<program>/dataflow.html: the routes and locks of
#                  that build (it builds the program if needed; no run)
#   make clean
#
# build/pkg/<op>/ is the op's package: its programs and the header a host
# compiles against (the op's metadata classes and seq_gen). An app names a
# program as "<op>/<program>" under a package root: the tests' is build/pkg/,
# where each TEST_OPS op is a link to <test_op>/build/pkg/<test_op>.
#
# iron/<program>_design.py is self-contained. It reads the model numbers from
# a config (TOML) and is the only place of all the other numbers:
#   python3 iron/<program>_design.py --config C            -> <program>.mlir
#   python3 iron/<program>_design.py --config C --header H -> <program>_params.hpp
# CONFIG (default <op>/config.toml) is copied to ${OP_BLD}/config.toml when its
# content changes; then the design, the header, the kernels and the package
# are made again. The header is ${OP_BLD}/gen/<program>_params.hpp: read-only
# (mode 0444), not in git. The kernel, the host and the package include/ use it.
# OP_BLD (default <op>/build) lets one op folder build for more configs:
#   make package CONFIG=/abs/model/rms_add.toml OP_BLD=/abs/out/rms_add
# Give absolute paths (make -C changes the directory).
#
# Windows (makefiles/windows.mk): no AIE toolchain. package checks the op's
# programs in the prebuilt package root PREBUILT_PKG (the engine's pkg/), host
# builds the tests with MSVC against its headers (the generated *_params.hpp
# among them), and test runs them on it:
#   make test ARGS="--L 64"    (PowerShell, after `. C:\dev\flm-devenv.ps1`)

OP_DIR   := $(realpath $(dir $(firstword $(MAKEFILE_LIST))))
HOME_DIR := $(realpath $(dir $(lastword $(MAKEFILE_LIST)))/..)
include ${HOME_DIR}/makefiles/common.mk
ifneq (${OP},$(call pkg_of,${OP_DIR}))
$(error ${OP_DIR}: OP is ${OP}, but the folder gives the package name $(call pkg_of,${OP_DIR}) (makefiles/variants.mk))
endif
.DEFAULT_GOAL := package

OP_BLD ?= ${OP_DIR}/build
CONFIG ?= ${OP_DIR}/config.toml
# The ops a test runs or includes (TEST_OPS, HEADER_OPS): with the op's own
# config, their own defaults; with another config, the file of the same name
# beside it and a build folder beside OP_BLD (an engine's config/ and ops/).
ifeq ($(abspath ${CONFIG}),$(abspath ${OP_DIR}/config.toml))
other_config = $(call op_dir,$(1))/config.toml
other_bld = $(call op_dir,$(1))/build
else
other_config = $(dir $(abspath ${CONFIG}))$(1).toml
other_bld = $(dir $(abspath ${OP_BLD}))$(1)
endif
PKG_DIR := ${OP_BLD}/pkg
OP_PKG  := ${PKG_DIR}/${OP}

# AIECC_J: aiecc compile threads (8 in all: the programs' aiecc runs go one at a time).
# AIECC_PAR=1: the programs' aiecc runs go at the same time (AIECC_J threads each, `make -jN` runs N jobs): a full
# build of 23 dqmm programs took 2 m with `make -j12 AIECC_PAR=1 AIECC_J=3` on 20 CPUs, 4 to 5 m one at a time.
AIECC_J ?= 8
AIECC_FLAGS := --get-full-elf --peano ${PEANO} --dump-intermediates -j ${AIECC_J}
KERNEL_CC    = ${PEANO}/bin/clang++ ${PEANO_FLAGS}

KERNEL_SRCS := $(wildcard ${OP_DIR}/kernel/*.cc)
KERNEL_HDRS := $(wildcard ${OP_DIR}/kernel/*.h ${OP_DIR}/kernel/*.hpp)
KERNEL_OBJS := $(patsubst ${OP_DIR}/kernel/%.cc,${OP_BLD}/kernel/%.o,${KERNEL_SRCS})
# hand asm leaves (kernel/asm/*.s, written by kernel/asm/gen_*.py): linked into each kernel object
KERNEL_ASMS := $(wildcard ${OP_DIR}/kernel/asm/*.s)
KERNEL_AS    = ${PEANO}/bin/clang++ --target=aie4-none-unknown-elf
# the designs and their generated headers
DESIGN_PYS  := $(wildcard ${OP_DIR}/iron/*_design.py)
GEN_DIR     := ${OP_BLD}/gen
GEN_HDRS    := $(patsubst ${OP_DIR}/iron/%_design.py,${GEN_DIR}/%_params.hpp,${DESIGN_PYS})
OP_HEADERS  := ${OP_DIR}/host/${OP}_seq.hpp ${GEN_HDRS}
OP_CONFIG   := ${OP_BLD}/config.toml
DESIGN_PATH := ${HOME_DIR}/common:${LAUNCHLIB}/iron
# a design can import an other design of the op (dqmm_glu_design.py imports dqmm_design.py)
DESIGN_DEPS := ${OP_CONFIG} ${DESIGN_PYS} ${HOME_DIR}/common/placed.py ${HOME_DIR}/common/act_codes.py ${LAUNCHLIB}/iron/launch_routes.py

# a copy of CONFIG, touched only when its content changes
${OP_BLD}/config.toml: FORCE
	@test -f ${CONFIG} || { echo "${OP}: no config ${CONFIG}"; exit 1; }
	@mkdir -p $(@D)
	@cmp -s ${CONFIG} $@ || { echo "${OP}: config ${CONFIG}"; cp ${CONFIG} $@; }
FORCE:

${GEN_DIR}/%_params.hpp: ${OP_DIR}/iron/%_design.py ${DESIGN_DEPS}
	mkdir -p $(@D)
	PYTHONPATH=${DESIGN_PATH}:$${PYTHONPATH} python3 $< --config ${OP_CONFIG} --header $@

gen: ${GEN_HDRS}

${OP_BLD}/kernel/%.o: ${OP_DIR}/kernel/%.cc ${KERNEL_HDRS} ${GEN_HDRS} ${KERNEL_ASMS}
	mkdir -p $(@D)
ifeq (${KERNEL_ASMS},)
	cd $(@D) && ${KERNEL_CC} -I${OP_DIR}/kernel -I${GEN_DIR} ${KERNEL_ARGS} -c $(abspath $<) -o $(@F)
else
	cd $(@D) && ${KERNEL_CC} -I${OP_DIR}/kernel -I${GEN_DIR} ${KERNEL_ARGS} -c $(abspath $<) -o $*.c.o
	cd $(@D) && $(foreach s,${KERNEL_ASMS},${KERNEL_AS} -c ${s} -o $*.$(notdir ${s:.s=.o}) &&) \
	  ${PEANO}/bin/ld.lld -r $*.c.o $(foreach s,${KERNEL_ASMS},$*.$(notdir ${s:.s=.o})) -o $(@F)
endif

# $(call program_rules,PROGRAM,ELF_BEFORE): ELF_BEFORE, the program before it, builds first
define program_rules
${OP_BLD}/$(1)/$(1).mlir: ${OP_DIR}/iron/$(1)_design.py ${DESIGN_DEPS}
	mkdir -p $$(@D)
	PYTHONPATH=${DESIGN_PATH}:$$$${PYTHONPATH} python3 $$< --config ${OP_CONFIG} > $$@.tmp && mv $$@.tmp $$@

${OP_BLD}/$(1)/$(1).elf: ${OP_BLD}/$(1)/$(1).mlir ${KERNEL_OBJS} | $(2)
	@# Route first (seconds): a data flow on the 32-bit network moves 4 B/cycle
	@# instead of 64 (mem tile / shim switch connectivity, AIE4 spec Fig. 6-7, 7-3).
	aie-opt --aie-create-pathfinder-flows $$< -o $$(@D)/routed.mlir
	python3 ${HOME_DIR}/tools/check_route32.py $$< $$(@D)/routed.mlir
	cp ${KERNEL_OBJS} $$(@D)/
	cd $$(@D) && aiecc $${AIECC_VERBOSE} --tmpdir=project $${AIECC_FLAGS} --full-elf-name=$$(@F) $$(<F)

${OP_PKG}/$(1)/manifest.txt: ${OP_BLD}/$(1)/$(1).elf ${LAUNCHLIB}/tools/make_package.py
	rm -rf ${OP_PKG}/$(1)
	python3 ${LAUNCHLIB}/tools/make_package.py -j 4 -o ${OP_PKG} --work ${OP_BLD}/work $(1)=${OP_BLD}/$(1)
endef
ifneq ($(OS),Windows_NT)
ELF_BEFORE :=
$(foreach p,${PROGRAMS},$(eval $(call program_rules,$(p),$(ELF_BEFORE)))$(if $(filter 1,${AIECC_PAR}),,$(eval ELF_BEFORE := ${OP_BLD}/$(p)/$(p).elf)))
endif

${OP_BLD}/include.stamp: ${OP_HEADERS} ${OP_CONFIG}
	rm -rf ${OP_PKG}/include
	mkdir -p ${OP_PKG}/include
	cp ${OP_HEADERS} ${OP_PKG}/include/
	cp ${OP_CONFIG} ${OP_PKG}/config.toml
	@touch $@

TESTS := $(patsubst ${OP_DIR}/host/%.cpp,%,$(wildcard ${OP_DIR}/host/test_*.cpp))
# DEFAULT_CONFIG_TESTS (the op's Makefile): tests that need the shape of the op's own config.toml; another CONFIG skips them
ifneq ($(abspath ${CONFIG}),$(abspath ${OP_DIR}/config.toml))
TESTS := $(filter-out ${DEFAULT_CONFIG_TESTS},${TESTS})
endif
include ${HOME_DIR}/makefiles/host.mk

clean:
	rm -rf ${OP_BLD}

ifeq ($(OS),Windows_NT)
# the generated headers come with the prebuilt package (PREBUILT_PKG/<op>/include)
host: $(foreach t,${TESTS},${OP_BLD}/$(t).exe)
# $(call check_pkg,OP,PROGRAMS): the op's programs and header in PREBUILT_PKG
define check_pkg
	@test -n "${PREBUILT_PKG}" || { echo "PREBUILT_PKG: no prebuilt package root (FLM_DLL/detail/aie_next/qwen3_6_moe_npu/pkg)"; exit 1; }
	@for p in $(2) include; do test -e ${PREBUILT_PKG}/$(1)/$$p || \
		{ echo "$(1)/$$p: not in ${PREBUILT_PKG}; the kernels and images cannot be built on Windows: rebuild it on Linux (the engine's make copy)"; exit 1; }; done
	@echo "$(1): prebuilt in ${PREBUILT_PKG}/$(1)"
endef
package:
	$(call check_pkg,${OP},${PROGRAMS})
package_%:
	$(call check_pkg,$*,$(shell sed -n 's/^PROGRAMS *:= *//p' $(call op_dir,$*)/Makefile))
test: package $(foreach o,${TEST_OPS},package_$(o)) host
	for t in ${TESTS}; do ${OP_BLD}/$$t.exe --package ${PREBUILT_PKG} ${ARGS} || exit 1; done

.PHONY: package host test clean
else
package: $(foreach p,${PROGRAMS},${OP_PKG}/$(p)/manifest.txt) ${OP_BLD}/include.stamp
host: gen $(foreach t,${TESTS},${OP_BLD}/$(t).exe)
# host after the package: a cache miss rebuilds the generated headers host compiles against
test: cached_package $(foreach o,${TEST_OPS},package_$(o))
	$(MAKE) host
	for t in ${TESTS}; do \
		LD_LIBRARY_PATH=${XRT_DIR}/lib ${NPU_LOCK} ${OP_BLD}/$$t.exe --package ${PKG_DIR} ${ARGS} || exit 1; done
package_%:
	$(MAKE) -C $(call op_dir,$*) cached_package CONFIG=$(call other_config,$*) OP_BLD=$(call other_bld,$*)
	mkdir -p ${PKG_DIR}
	ln -sfn $(call other_bld,$*)/pkg/$* ${PKG_DIR}/$*

.PHONY: package host test clean gen FORCE cached_package

# make cached_package: the package from PKG_CACHE/<key>/ when one was built from the
# same inputs, else a clean package build (then stored there). Any OP_BLD of the op
# shares it: the kernel stage's test builds, each engine's make copy. The key hashes
# what the package is made from: the op's Makefile, kernel/, iron/, host/<op>_seq.hpp,
# std_ops common/, makefiles/, the route check, launchlib's iron/ and tools/ (packager),
# the config's values (not its comments: a hit takes this config.toml into the
# package, as a build would), PROGRAMS, KERNEL_ARGS, and the toolchain (Peano, aiecc,
# aie-opt, the aie python package, the aie_api headers: path, size, mtime).
# <key>/inputs.txt is that list. A miss builds from scratch, not by timestamps: a
# changed input that is not a make dependency (toolchain, common/, launchlib) must
# not leave stale programs under a new key. Header and programs move together.
PKG_CACHE ?= ${OP_DIR}/build/cache
cached_package:
	@test -n "$$(command -v aiecc)" || { echo "${OP}: no aiecc on PATH (source ~/setup.sh)"; exit 1; }
	@test -f ${CONFIG} || { echo "${OP}: no config ${CONFIG}"; exit 1; }
	@mkdir -p ${PKG_CACHE} ${OP_BLD} && in=${OP_BLD}/pkg_inputs.txt && \
	( cd ${OP_DIR} && find Makefile host/${OP}_seq.hpp kernel iron -type f ! -path '*__pycache__*' | LC_ALL=C sort | xargs sha256sum && \
	  cd ${HOME_DIR} && sha256sum common/*.py makefiles/*.mk tools/check_route32.py && \
	  cd ${LAUNCHLIB} && sha256sum iron/*.py tools/*.py && \
	  python3 -c 'import sys,tomllib,json; print("config", json.dumps(tomllib.load(open(sys.argv[1], "rb")), sort_keys=True))' ${CONFIG} && \
	  echo "PROGRAMS ${PROGRAMS}" && echo "KERNEL_ARGS ${KERNEL_ARGS}" && \
	  stat -L -c '%n %s %Y' ${PEANO}/bin/clang++ ${PEANO}/bin/ld.lld $$(command -v aiecc aie-opt) && \
	  find ${AIETOOLS_ROOT}/include $$(dirname $$(command -v aiecc))/../python/aie -type f ! -path '*__pycache__*' -printf '%p %s %T@\n' | LC_ALL=C sort ) > $$in && \
	key=$$(sha256sum < $$in | cut -c1-16) && c=${PKG_CACHE}/$$key && \
	if test -d $$c/${OP}; then \
		echo "${OP}: package cache hit $$c"; \
		rm -rf ${OP_PKG} && mkdir -p ${PKG_DIR} && cp -r $$c/${OP} ${PKG_DIR}/ && cp ${CONFIG} ${OP_PKG}/config.toml; \
	else \
		echo "${OP}: package cache miss $$key, building"; \
		rm -rf ${GEN_DIR} ${OP_BLD}/kernel ${OP_BLD}/work ${OP_BLD}/include.stamp ${OP_PKG} $(foreach p,${PROGRAMS},${OP_BLD}/$(p)) && \
		$(MAKE) package && t=$$(mktemp -d ${PKG_CACHE}/tmp.XXXXXX) && cp -r ${OP_PKG} $$t/ && cp $$in $$t/inputs.txt && \
		{ mv -T $$t $$c 2>/dev/null || rm -rf $$t; }; \
	fi

# make trace: TRACE_PROGRAM with the trace on, built by aiecc in build/trace/<program>/
# (makefiles/trace_op.mk), run by host/trace_<op>.cpp; the page is studio.html there.
# NPU_Visualization: a copy of the NPU_Visualization repo, synced by hand.
NPU_VIZ := $(realpath ${HOME_DIR}/../../NPU_Visualization)
TRACE_PROGRAM ?= $(firstword ${PROGRAMS})
${OP_BLD}/trace_%.exe: HOST_CXX_FLAGS += -I${NPU_VIZ}/design/targets/aie4/host
trace trace_view: ${OP_BLD}/trace_${OP}.exe
# dataflow: the routes of the last build in build/trace/<program>/ (no run, no host)
trace trace_view dataflow: gen
	mkdir -p ${OP_BLD}/trace/${TRACE_PROGRAM}
	$(MAKE) -C ${OP_BLD}/trace/${TRACE_PROGRAM} -f ${HOME_DIR}/makefiles/trace_op.mk $@ \
		PROGRAM=${TRACE_PROGRAM} OP_DIR=${OP_DIR} OP_CONFIG=${OP_CONFIG} GEN_DIR=${GEN_DIR} \
		DESIGN_PATH=${DESIGN_PATH} TRACE_HOST=${OP_BLD}/trace_${OP}.exe NPU_VIZ=${NPU_VIZ}
.PHONY: trace trace_view dataflow
endif
