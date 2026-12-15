# makefiles/op.mk -- build & test one op instance/preset in <op>/.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

OP_DIR   := $(realpath $(dir $(firstword $(MAKEFILE_LIST))))
HOME_DIR := $(realpath $(dir $(lastword $(MAKEFILE_LIST)))/..)
include ${HOME_DIR}/makefiles/common.mk

HAS_OP_TOML := $(wildcard ${OP_DIR}/op.toml)
ifneq (${HAS_OP_TOML},)
$(eval $(subst @@,${_STD_OPS_NL},$(shell python3 ${HOME_DIR}/tools/resolve_op.py --eval-mk ${OP_DIR} --pkg "${PKG}" --design "${DESIGN}" --config "${CONFIG}" --sep "@@")))
CONFIG ?= ${DEFAULT_CONFIG}
OP_BLD ?= ${OP_DIR}/build/${PKG}
IS_DEFAULT_CONFIG := $(if $(filter $(abspath ${CONFIG}),$(abspath ${DEFAULT_CONFIG})),1,)
else
PKG ?= ${OP}
ifneq (${OP},$(call pkg_of,${OP_DIR}))
$(error ${OP_DIR}: OP is ${OP}, but the folder gives the package name $(call pkg_of,${OP_DIR}))
endif
DEFAULT_CONFIG := ${OP_DIR}/config.toml
CONFIG ?= ${DEFAULT_CONFIG}
OP_BLD ?= ${OP_DIR}/build
DESIGN_SEQ ?= host/${OP}_seq.hpp
TRACE_HOST_STEM ?= trace_${OP}
TRACE_TOML_REL ?= trace.toml
IS_DEFAULT_CONFIG := $(if $(filter $(abspath ${CONFIG}),$(abspath ${DEFAULT_CONFIG})),1,)
endif

.DEFAULT_GOAL := package

ifneq (${IS_DEFAULT_CONFIG},)
other_config = $(call pkg_default_cfg,$(1))
other_bld    = $(call pkg_default_bld,$(1))
else
other_config = $(dir $(abspath ${CONFIG}))$(1).toml
other_bld    = $(dir $(abspath ${OP_BLD}))$(1)
endif

PKG_DIR := ${OP_BLD}/pkg
OP_PKG  := ${PKG_DIR}/${OP}

AIECC_J ?= 8
AIECC_FLAGS := --get-full-elf --peano ${PEANO} --dump-intermediates -j ${AIECC_J}
FIRST_PROG   = $(firstword ${PROGRAMS})
KERNEL_CC    = ${PEANO}/bin/clang++ ${PEANO_FLAGS} ${IO_CFLAGS} -DOP_PARAMS_HDR=\"${FIRST_PROG}_params.hpp\" -DOP_PARAMS_NS=${FIRST_PROG}
KERNEL_AS    = ${PEANO}/bin/clang++ --target=aie4-none-unknown-elf

ifneq (${HAS_OP_TOML},)
KERNEL_SRCS := $(foreach k,${DESIGN_KERNELS},${OP_DIR}/kernel/$(k).cc)
DESIGN_PYS  := $(foreach p,${PROGRAMS},${OP_DIR}/iron/$(p)_design.py)
else
KERNEL_SRCS := $(wildcard ${OP_DIR}/kernel/*.cc)
DESIGN_PYS  := $(wildcard ${OP_DIR}/iron/*_design.py)
endif

KERNEL_HDRS := $(wildcard ${OP_DIR}/kernel/*.h ${OP_DIR}/kernel/*.hpp ${HOME_DIR}/common/kernel/*.hpp)
KERNEL_OBJS := $(patsubst ${OP_DIR}/kernel/%.cc,${OP_BLD}/kernel/%.o,${KERNEL_SRCS})
KERNEL_ASMS ?= $(if ${HAS_OP_TOML},,$(wildcard ${OP_DIR}/kernel/asm/*.s))
asms_for = $(or ${ASMS_$(1)},${KERNEL_ASMS})
ALL_DESIGN_ASMS := $(sort ${KERNEL_ASMS} $(foreach k,${DESIGN_KERNELS},${ASMS_$(k)}))

GEN_DIR     := ${OP_BLD}/gen
GEN_HDRS    := $(patsubst ${OP_DIR}/iron/%_design.py,${GEN_DIR}/%_params.hpp,${DESIGN_PYS})
SEQ_SRC     := ${OP_DIR}/${DESIGN_SEQ}
OP_HEADERS  := ${SEQ_SRC} ${GEN_HDRS}
OP_CONFIG   := ${OP_BLD}/config.toml
DESIGN_PATH := ${HOME_DIR}/common:${LAUNCHLIB}/iron:${OP_DIR}/iron
SHARED_IRON := $(wildcard ${OP_DIR}/iron/*.py)
DESIGN_DEPS := ${OP_CONFIG} ${SHARED_IRON} ${HOME_DIR}/common/placed.py ${HOME_DIR}/common/formats.py \
               ${HOME_DIR}/common/act_codes.py ${LAUNCHLIB}/iron/launch_routes.py \
               $(if ${HAS_OP_TOML},${OP_DIR}/op.toml,)

${OP_BLD}/config.toml: FORCE
	@test -f ${CONFIG} || { echo "${OP}: no config ${CONFIG}"; exit 1; }
	@mkdir -p $(@D)
	@cmp -s ${CONFIG} $@ || { echo "${OP}: config ${CONFIG}"; cp ${CONFIG} $@; }
FORCE:

${GEN_DIR}/%_params.hpp: ${OP_DIR}/iron/%_design.py ${DESIGN_DEPS}
	mkdir -p $(@D)
	STD_OPS_PKG=${PKG} PYTHONPATH=${DESIGN_PATH}:$${PYTHONPATH} python3 $< --config ${OP_CONFIG} --header $@

gen: ${GEN_HDRS}

${OP_BLD}/kernel/%.o: ${OP_DIR}/kernel/%.cc ${KERNEL_HDRS} ${GEN_HDRS} ${ALL_DESIGN_ASMS}
	mkdir -p $(@D)
	@if [ -z "$(strip $(call asms_for,$*))" ]; then \
		cd $(@D) && ${KERNEL_CC} -I${OP_DIR}/kernel -I${GEN_DIR} ${KERNEL_ARGS} -c $(abspath $<) -o $(@F); \
	else \
		cd $(@D) && ${KERNEL_CC} -I${OP_DIR}/kernel -I${GEN_DIR} ${KERNEL_ARGS} -c $(abspath $<) -o $*.c.o && \
		for s in $(call asms_for,$*); do \
			b=$$(basename $$s .s); \
			${KERNEL_AS} -c $$s -o $*.$$b.o || exit 1; \
		done && \
		${PEANO}/bin/ld.lld -r $*.c.o $$(for s in $(call asms_for,$*); do echo $*.$$(basename $$s .s).o; done) -o $(@F); \
	fi

define program_rules
${OP_BLD}/$(1)/$(1).mlir: ${OP_DIR}/iron/$(1)_design.py ${DESIGN_DEPS}
	mkdir -p $$(@D)
	STD_OPS_PKG=${PKG} PYTHONPATH=${DESIGN_PATH}:$$$${PYTHONPATH} python3 $$< --config ${OP_CONFIG} > $$@.tmp && mv $$@.tmp $$@

${OP_BLD}/$(1)/$(1).elf: ${OP_BLD}/$(1)/$(1).mlir ${KERNEL_OBJS} | $(2)
	aie-opt --aie-create-pathfinder-flows $$< -o $$(@D)/routed.mlir
	python3 ${HOME_DIR}/tools/check_route32.py $$< $$(@D)/routed.mlir
	cp ${KERNEL_OBJS} $$(@D)/
	cd $$(@D) && aiecc $${AIECC_VERBOSE} --tmpdir=project $${AIECC_FLAGS} --full-elf-name=$$(@F) $$(<F)
	cd $$(@D) && test -f project/cdo_main/main_aie_cdo_init.bin || (mkdir -p project/cdo_main && aie-translate --aie-generate-cdo --work-dir-path=project/cdo_main project/physical_with_elfs.mlir)

${OP_PKG}/$(1)/manifest.txt: ${OP_BLD}/$(1)/$(1).elf ${LAUNCHLIB}/tools/make_package.py
	rm -rf ${OP_PKG}/$(1)
	python3 ${LAUNCHLIB}/tools/make_package.py -j 4 -o ${OP_PKG} --work ${OP_BLD}/work $(1)=${OP_BLD}/$(1)
endef
ifneq ($(OS),Windows_NT)
ELF_BEFORE :=
$(foreach p,${PROGRAMS},$(eval $(call program_rules,$(p),$(ELF_BEFORE)))$(if $(filter 1,${AIECC_PAR}),,$(eval ELF_BEFORE := ${OP_BLD}/$(p)/$(p).elf)))
endif

${OP_BLD}/include.stamp: ${OP_HEADERS} ${OP_CONFIG} ${HOME_DIR}/tools/emit_pkg_headers.py
	rm -rf ${OP_PKG}/include
	mkdir -p ${OP_PKG}/include
	python3 ${HOME_DIR}/tools/emit_pkg_headers.py --pkg ${PKG} --seq-src ${SEQ_SRC} --out-dir ${OP_PKG}/include \
		$(if ${INSTANCE_NS},--instance-ns ${INSTANCE_NS},) ${GEN_HDRS}
	cp ${OP_CONFIG} ${OP_PKG}/config.toml
	@touch $@

ifneq (${HAS_OP_TOML},)
TESTS ?= ${DESIGN_TESTS}
else
TESTS ?= $(patsubst ${OP_DIR}/host/%.cpp,%,$(wildcard ${OP_DIR}/host/test_*.cpp))
endif
ifeq (${IS_DEFAULT_CONFIG},)
TESTS := $(filter-out ${DEFAULT_CONFIG_TESTS},${TESTS})
endif
include ${HOME_DIR}/makefiles/host.mk

clean:
	rm -rf ${OP_BLD}

clean_all:
	rm -rf ${OP_DIR}/build

ifeq ($(OS),Windows_NT)
host: $(foreach t,${TESTS},${OP_BLD}/$(t).exe)
define check_pkg
	@test -n "${PREBUILT_PKG}" || { echo "PREBUILT_PKG: no prebuilt package root"; exit 1; }
	@for p in $(2) include; do test -e ${PREBUILT_PKG}/$(1)/$$p || \
		{ echo "$(1)/$$p: not in ${PREBUILT_PKG}"; exit 1; }; done
endef
package:
	$(call check_pkg,${OP},${PROGRAMS})
package_%:
	$(call check_pkg,$*,$(shell python3 -c 'import subprocess,sys; print("")'))
test: package $(foreach o,${TEST_OPS},package_$(o)) host
	for t in ${TESTS}; do ${OP_BLD}/$$t.exe --package ${PREBUILT_PKG} ${ARGS} || exit 1; done
.PHONY: package host test clean clean_all
else
package: $(foreach p,${PROGRAMS},${OP_PKG}/$(p)/manifest.txt) ${OP_BLD}/include.stamp
host: gen $(foreach t,${TESTS},${OP_BLD}/$(t).exe)
test: cached_package $(foreach o,${TEST_OPS},package_$(o))
	$(MAKE) host PKG=${PKG} DESIGN="${DESIGN}" CONFIG=${CONFIG} OP_BLD=${OP_BLD}
	for t in ${TESTS}; do \
		LD_LIBRARY_PATH=${XRT_DIR}/lib ${NPU_LOCK} ${OP_BLD}/$$t.exe --package ${PKG_DIR} ${ARGS} || exit 1; done
package_%:
	$(MAKE) -C $(call op_dir,$*) cached_package PKG=$* DESIGN= CONFIG=$(call other_config,$*) OP_BLD=$(call other_bld,$*)
	mkdir -p ${PKG_DIR}
	ln -sfn $(call other_bld,$*)/pkg/$* ${PKG_DIR}/$*

ifneq (${ALL_PRESETS},)
all_packages:
	for p in ${ALL_PRESETS}; do $(MAKE) cached_package PKG=$$p || exit 1; done
all_tests:
	for p in ${ALL_PRESETS}; do $(MAKE) test PKG=$$p ARGS="${ARGS}" || exit 1; done
.PHONY: all_packages all_tests
endif

.PHONY: package host test clean clean_all gen FORCE cached_package

PKG_CACHE ?= ${OP_DIR}/build/cache
cached_package:
	@test -n "$$(command -v aiecc)" || { echo "${OP}: no aiecc on PATH (source ~/setup.sh)"; exit 1; }
	@test -f ${CONFIG} || { echo "${OP}: no config ${CONFIG}"; exit 1; }
	@mkdir -p ${PKG_CACHE} ${OP_BLD} && in=${OP_BLD}/pkg_inputs.txt && \
	( sha256sum ${OP_DIR}/Makefile ${SEQ_SRC} ${KERNEL_SRCS} ${KERNEL_HDRS} ${ALL_DESIGN_ASMS} ${DESIGN_PYS} ${SHARED_IRON} $(if ${HAS_OP_TOML},${OP_DIR}/op.toml,) && \
	  cd ${HOME_DIR} && sha256sum common/*.py common/host/*.hpp common/kernel/*.hpp makefiles/*.mk tools/check_route32.py tools/resolve_op.py tools/emit_pkg_headers.py && \
	  cd ${LAUNCHLIB} && sha256sum iron/*.py tools/*.py && \
	  python3 -c 'import sys,tomllib,json; print("config", json.dumps(tomllib.load(open(sys.argv[1], "rb")), sort_keys=True))' ${CONFIG} && \
	  echo "PKG ${PKG} DESIGN ${DESIGN} INSTANCE_NS ${INSTANCE_NS}" && \
	  echo "PROGRAMS ${PROGRAMS}" && echo "KERNEL_ARGS ${KERNEL_ARGS} ${IO_CFLAGS}" && \
	  stat -L -c '%n %s %Y' ${PEANO}/bin/clang++ ${PEANO}/bin/ld.lld $$(command -v aiecc aie-opt) && \
	  find ${AIETOOLS_ROOT}/include $$(dirname $$(command -v aiecc))/../python/aie -type f ! -path '*__pycache__*' -printf '%p %s %T@\n' | LC_ALL=C sort ) > $$in && \
	key=$$(sha256sum < $$in | cut -c1-16) && c=${PKG_CACHE}/$$key && \
	if test -d $$c/${OP}; then \
		echo "${OP}: package cache hit $$c"; \
		rm -rf ${OP_PKG} && mkdir -p ${PKG_DIR} && cp -r $$c/${OP} ${PKG_DIR}/ && cp ${CONFIG} ${OP_PKG}/config.toml; \
	else \
		echo "${OP}: package cache miss $$key, building"; \
		rm -rf ${GEN_DIR} ${OP_BLD}/kernel ${OP_BLD}/work ${OP_BLD}/include.stamp ${OP_PKG} $(foreach p,${PROGRAMS},${OP_BLD}/$(p)) && \
		$(MAKE) package PKG=${PKG} DESIGN="${DESIGN}" CONFIG=${CONFIG} OP_BLD=${OP_BLD} && \
		t=$$(mktemp -d ${PKG_CACHE}/tmp.XXXXXX) && cp -r ${OP_PKG} $$t/ && cp $$in $$t/inputs.txt && \
		{ mv -T $$t $$c 2>/dev/null || rm -rf $$t; }; \
	fi

# trace targets need NPU_Visualization (not in the dev kit): make trace NPU_VIZ=<its folder>
NPU_VIZ ?=
TRACE_PROGRAM ?= $(firstword ${PROGRAMS})
${OP_BLD}/trace_%.exe: HOST_CXX_FLAGS += -I${NPU_VIZ}/design/targets/aie4/host
trace trace_view: ${OP_BLD}/${TRACE_HOST_STEM}.exe
trace trace_view dataflow: gen
	mkdir -p ${OP_BLD}/trace/${TRACE_PROGRAM}
	$(MAKE) -C ${OP_BLD}/trace/${TRACE_PROGRAM} -f ${HOME_DIR}/makefiles/trace_op.mk $@ \
		PROGRAM=${TRACE_PROGRAM} OP_DIR=${OP_DIR} OP_CONFIG=${OP_CONFIG} GEN_DIR=${GEN_DIR} \
		DESIGN_PATH=${DESIGN_PATH} TRACE_HOST=${OP_BLD}/${TRACE_HOST_STEM}.exe NPU_VIZ=${NPU_VIZ} \
		TRACE_TOML=${OP_DIR}/${TRACE_TOML_REL} KERNEL_SRCS="${KERNEL_SRCS}" \
		KERNEL_ASMS="${ALL_DESIGN_ASMS}" IO_CFLAGS="${IO_CFLAGS}" PKG=${PKG}
.PHONY: trace trace_view dataflow
endif
