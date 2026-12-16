# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# qwen3_5vl_npu for aie4 (npu3), on the launch library's two PM banks. Linux and Windows.
# One library serves Qwen3.5-2B and -4B (SIZES): qwen3_5vl_size.cpp is compiled once
# a size, in its own namespace, against that size's op headers; the constructor picks
# the size from config.json.
#
#   make copy       Linux + AIE toolchain: build the op packages of CONFIG_SETS
#                   (default: common and every size) into $(OPS_BUILD), then put each
#                   size's programs into FastFlowLM's src/xclbins/images/$(IMAGES_<size>),
#                   and the aie4 headers into its src/include (make headers)
#   make all        the engine library (host C++ and XRT only). Needs the op headers
#                   of `make copy` in $(OPS_BUILD); on Windows copy that folder from Linux
#                   or pass OPS_BUILD=<folder>
#   make install    all, then the library into FastFlowLM's src/lib/xrt, the
#                   programs into src/xclbins/images and the headers into src/include
#   make headers    ../include (npu_utils/aie4, q4nx/aie4, models/qwen3_5vl/flm/aie4)
#                   into FastFlowLM's src/include, at the same paths; check_headers
#                   only compares them (../tools/sync_include.py)
#   make flm_test   Linux: test/test_flm (the library as FLM drives it), FLM_TEST="gen|prefill|state|grow|multiturn|image"
#   make load_test  Linux: test/test_load (loaded as flm loads it, after the aie2p library)
#
# Nothing compiled is committed, here or in FastFlowLM (its .gitignore): the packages
# get the library and images from CI (.github/workflows/devkit-aie4.yml, which runs
# `make ops`, `make images` and `make all` / CMakeLists.txt).
# An op package is its programs (<op>/<program>/) and include/ (<op>_seq.hpp and the
# generated <program>_params.hpp). A header that does not match its programs hangs the
# NPU or returns NaN, so the engine is always built against the headers of the same
# `make copy` that made the images.
#
# config/<set>/<op>.toml holds an op's numbers; the op itself is ../std_ops/<op>.
# pkg sets: common (ops both sizes run at the same numbers: mm, vision attention),
# 2b and 4b (the text ops).
#
# Windows: GNU make from PowerShell after `. C:\dev\flm-devenv.ps1` (MSVC), with Git's
# sh for the recipes; or CMakeLists.txt. Dependencies under C:/dev: XRT's headers,
# xrt_coreutil.lib (xrtNPUfromDLL). launchlib writes the ELF itself (no aiebu).

# FastFlowLM's names for this engine (flm looks for these). The images names keep
# -dev04 for now (model_list's npu3 "name", the model folder, is Qwen3.5-<size>-NPU3).
LIB_NAME := qwen3_5vl_npu_aie4
IMAGES_2b := Qwen3.5-2B-dev04
IMAGES_4b := Qwen3.5-4B-dev04

SIZES := 2b 4b
# QWEN3_5VL_SIZE for qwen3_5vl_spec.hpp
SIZE_NUMBER_2b := 2
SIZE_NUMBER_4b := 4
# the size the tests run (MODEL_DIR's)
SIZE ?= 2b

# aie4-launchlib/, flm-dev-kit/FLM_DLL/, the FastFlowLM checkout
ROOT := ..
FLM_DLL := $(ROOT)/../FLM_DLL
FLM_REPO ?= $(abspath $(ROOT)/../..)
KERNEL_ROOT := $(ROOT)/std_ops
LAUNCHLIB := $(ROOT)/launchlib

BUILD_DIR := $(ROOT)/build/qwen3_5vl_npu
FINAL_LIB_DIR := $(ROOT)/build/lib
OPS_BUILD ?= $(abspath $(BUILD_DIR))/ops
FLM_IMAGES := $(FLM_REPO)/src/xclbins/images

AIE_SETUP ?= $(HOME)/setup.sh
FLM_CXX ?= g++
MODEL_DIR ?= $(HOME)/models/$(IMAGES_$(SIZE))
FLM_TEST ?= gen
CONFIG_SETS ?= common $(SIZES)

ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif

ifeq ($(OS),Windows_NT)
# Git's tools last: its link and find must not shadow MSVC's link and System32's find.
GIT_USR_BIN ?= C:/PROGRA~1/Git/usr/bin
export PATH := $(PATH);$(GIT_USR_BIN)
SHELL := $(GIT_USR_BIN)/sh.exe
FIND := /usr/bin/find
else
FIND := find
endif

# the aie4 headers sit in aie4/ folders (npu_utils/aie4, q4nx/aie4), the same
# paths as in FastFlowLM's src/include, so they never clash with FLM_DLL/include
ENGINE_INC := -I$(ROOT)/include -I$(LAUNCHLIB)/include -I$(FLM_DLL)/include -I$(FLM_DLL)/detail/q4nx -I. -Iengine

# a set's op packages, as `make copy` built them
pkg_dirs = $(wildcard $(OPS_BUILD)/$(1)/*/pkg/*)
# a size's op headers: the shared packages and its own
pkg_inc = $(foreach d,$(call pkg_dirs,common) $(call pkg_dirs,$(1)),-I$(d)/include)

ifeq ($(OS),Windows_NT)
OBJ := obj
TARGET := $(BUILD_DIR)/$(LIB_NAME).dll
FINAL_TARGET := $(FINAL_LIB_DIR)/$(LIB_NAME).dll
XRT_INCLUDE ?= C:/dev/XRT/src/runtime_src/core/include
XRT_LIB_DIR ?= C:/dev/xrtNPUfromDLL

# dash options: Git's sh would rewrite /X arguments as paths. Static CRT (-MT) like
# FLM's other engine DLLs.
CXX_FLAGS := -nologo -std:c++20 -EHsc -O2 -MT -bigobj -Zc:__cplusplus -permissive- -openmp:experimental
CXX_FLAGS += -arch:AVX512 -W3 -wd4849 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_WARNINGS
CXX_FLAGS += -DDISABLE_ABI_CHECK=1 -D_ENABLE_EXTENDED_ALIGNED_STORAGE -D__WINDOWS__
CXX_FLAGS += -I$(XRT_INCLUDE) $(ENGINE_INC)
COMPILE = cl $(CXX_FLAGS) -c -Fo$@
LEAK_GREP = grep -a -o -iE '$(LEAK_PATTERN)|:[\\/]Users[\\/]' $<
else
OBJ := o
TARGET := $(BUILD_DIR)/lib$(LIB_NAME).so
FINAL_TARGET := $(FINAL_LIB_DIR)/lib$(LIB_NAME).so
# FLM_MARCH (the AVX-512 set every FLM engine builds with, never -march=native,
# so a library built on a CI runner runs on any Ryzen AI host) and XRT_ROOT
# (/opt/xilinx/xrt, else the distribution's /usr)
include $(FLM_DLL)/flags.mk
XRT_DIR ?= $(XRT_ROOT)
# libq4_npu_eXpress.so: FLM_DLL's q4nx unit (make -C ../../FLM_DLL/detail/q4nx),
# or the one FastFlowLM ships (Q4NX_LIB_DIR=<FastFlowLM>/src/lib/xrt)
Q4NX_LIB_DIR ?= $(FLM_DLL)/build/lib

CXX := $(FLM_CXX)
CXX_FLAGS := -std=c++20 -fPIC -O2 $(FLM_MARCH) -fopenmp -Wall -Wno-deprecated-declarations
CXX_FLAGS += -I$(XRT_DIR)/include $(ENGINE_INC)
CXX_FLAGS += -ffile-prefix-map=$(FLM_REPO)/=
COMPILE = $(CXX) $(CXX_FLAGS) -c -o $@
LD_XRT := -L$(XRT_DIR)/lib -luuid -lxrt_coreutil -lm -fopenmp
LEAK_GREP = strings -a $< | grep -iE '$(LEAK_PATTERN)'
endif

HDRS := $(wildcard *.hpp engine/*.hpp) \
        $(wildcard $(ROOT)/include/models/qwen3_5vl/flm/aie4/*.hpp) \
        $(shell $(FIND) $(LAUNCHLIB)/include/launch $(ROOT)/include/npu_utils/aie4 $(ROOT)/include/q4nx/aie4 -name "*.hpp")

# build paths that must never appear in a shipped binary
LEAK_PATTERN := /home/|/scratch/

OPS_STAMP := $(OPS_BUILD)/.stamp
IMAGE_STAMPS := $(foreach s,$(SIZES),$(FINAL_LIB_DIR)/images/$(IMAGES_$(s))/.stamp)
OBJS := $(BUILD_DIR)/qwen3_5vl_npu.$(OBJ) $(foreach s,$(SIZES),$(BUILD_DIR)/qwen3_5vl_$(s).$(OBJ))

.DEFAULT_GOAL := all
all: $(FINAL_TARGET)

# the op headers come from `make copy`; say so instead of a missing-header error
$(OPS_STAMP):
	@echo "no op packages in $(OPS_BUILD): run 'make copy' (Linux, AIE toolchain) first,"
	@echo "or pass OPS_BUILD=<the ops folder of a Linux build>"
	@exit 1

$(BUILD_DIR)/qwen3_5vl_npu.$(OBJ): qwen3_5vl_npu.cpp $(HDRS)
	mkdir -p $(@D)
	$(COMPILE) $<

# Per size: qwen3_5vl_size.cpp in namespace qwen3_5vl_<size> against that size's op
# headers, and (for the tests) its programs beside the library.
define size_rules
$(BUILD_DIR)/qwen3_5vl_$(1).$(OBJ): qwen3_5vl_size.cpp $(HDRS) $(OPS_STAMP)
	mkdir -p $$(@D)
	$$(COMPILE) -DQWEN3_5VL_SIZE=$(SIZE_NUMBER_$(1)) -DQWEN3_5VL_NAMESPACE=qwen3_5vl_$(1) $$(call pkg_inc,$(1)) $$<

$(FINAL_LIB_DIR)/images/$(IMAGES_$(1))/.stamp: $(OPS_STAMP)
	rm -rf $$(@D) && mkdir -p $$(@D)
	cp -r $$(call pkg_dirs,common) $$(call pkg_dirs,$(1)) $$(@D)/
	rm -rf $$(@D)/*/include
	@touch $$@
endef
$(foreach s,$(SIZES),$(eval $(call size_rules,$(s))))

ifeq ($(OS),Windows_NT)
# exports.map's set: qwen3_5vl_state_api, flm_engine_create and qwen3_5vl_npu's functions, not Impl's
# (nor the deleting destructors, which link warns about exporting)
$(BUILD_DIR)/qwen3_5vl_npu.def: $(BUILD_DIR)/qwen3_5vl_npu.obj
	{ echo EXPORTS; dumpbin -nologo -symbols $< | grep -E 'SECT[0-9A-F]+ +notype \(\) +External' \
		| sed -E 's/.*\| ([^ ]+).*/\1/' | grep -E '^qwen3_5vl_state_api$$|^flm_engine_create$$|qwen3_5vl_npu@@' \
		| grep -vE 'Impl@qwen3_5vl_npu@@|^\?\?_G'; } > $@

$(TARGET): $(OBJS) $(BUILD_DIR)/qwen3_5vl_npu.def
	link -nologo -DLL -OUT:$@ -DEF:$(BUILD_DIR)/qwen3_5vl_npu.def $(OBJS) $(XRT_LIB_DIR)/xrt_coreutil.lib
	touch $@
else
# -Bsymbolic, not just -functions: flm has the aie2p engine of the same class loaded
# already, and its vtable must not stand in for this library's
$(TARGET): $(OBJS) exports.map
	$(CXX) $(CXX_FLAGS) -shared -s -o $@ $(OBJS) -Wl,--version-script=exports.map -Wl,-Bsymbolic \
		-Wl,--no-undefined $(LD_XRT) -L$(Q4NX_LIB_DIR) -lq4_npu_eXpress
endif

$(FINAL_TARGET): $(TARGET)
	@if $(LEAK_GREP); then echo "leakcheck: $< names a build path"; exit 1; fi
	mkdir -p $(@D)
	cp $< $@
ifeq ($(OS),Windows_NT)
	cp $(<:.dll=.lib) $(@:.dll=.lib)
endif

# -- into FastFlowLM -------------------------------------------------------------------
# images: each size's programs (common + its own, without the headers) into
# src/xclbins/images/<IMAGES_size>, the folder the engine looks for
images: $(OPS_STAMP)
	mkdir -p $(FLM_IMAGES)
	for size in $(SIZES); do \
		case $$size in 2b) name=$(IMAGES_2b) ;; 4b) name=$(IMAGES_4b) ;; esac; \
		rm -rf $(FLM_IMAGES)/$$name && mkdir -p $(FLM_IMAGES)/$$name || exit 1; \
		for d in $(OPS_BUILD)/common/*/pkg/* $(OPS_BUILD)/$$size/*/pkg/*; do \
			cp -r $$d $(FLM_IMAGES)/$$name/ || exit 1; \
		done; \
		rm -rf $(FLM_IMAGES)/$$name/*/include; \
		echo "images: $(FLM_IMAGES)/$$name"; \
	done

install: all images headers
	mkdir -p $(FLM_REPO)/src/lib/xrt
	cp $(FINAL_TARGET) $(FLM_REPO)/src/lib/xrt/
ifeq ($(OS),Windows_NT)
	cp $(FINAL_TARGET:.dll=.lib) $(FLM_REPO)/src/lib/xrt/
endif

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

# headers: FastFlowLM carries the aie4 headers too, at the same paths under src/include
headers:
	$(PYTHON) $(ROOT)/tools/sync_include.py --write --flm-repo $(FLM_REPO)

check_headers:
	$(PYTHON) $(ROOT)/tools/sync_include.py --flm-repo $(FLM_REPO)

copy: ops
	$(MAKE) images headers

# -- tests (Linux, not shipped) ----------------------------------------------------------
# The programs are found beside the library (build/lib/images/<the size's name>).
TEST_FLAGS := $(filter-out -fPIC,$(CXX_FLAGS)) -Itest
RUN := LD_LIBRARY_PATH=$(XRT_DIR)/lib:$(Q4NX_LIB_DIR)

$(BUILD_DIR)/test_flm: test/test_flm.cpp $(FINAL_TARGET)
	$(CXX) $(TEST_FLAGS) -o $@ $< -L$(FINAL_LIB_DIR) -l$(LIB_NAME) -L$(Q4NX_LIB_DIR) -lq4_npu_eXpress \
		-L$(XRT_DIR)/lib -lxrt_coreutil -fopenmp -Wl,-rpath,$(abspath $(FINAL_LIB_DIR)) -Wl,-rpath,$(abspath $(Q4NX_LIB_DIR))

flm_test: $(BUILD_DIR)/test_flm $(IMAGE_STAMPS)
	MODEL_DIR=$(MODEL_DIR) $(RUN) $< $(FLM_TEST)

# the library as flm loads it: the family's aie2p library first (global), then this one (local)
AIE2P_LIB ?= $(FLM_REPO)/src/lib/xrt/libqwen3_5vl_npu.so
$(BUILD_DIR)/test_load: test/test_load.cpp $(FINAL_TARGET)
	$(CXX) $(TEST_FLAGS) -o $@ $< -L$(Q4NX_LIB_DIR) -lq4_npu_eXpress -L$(XRT_DIR)/lib -lxrt_coreutil -ldl -fopenmp \
		-Wl,-rpath,$(abspath $(Q4NX_LIB_DIR))

load_test: $(BUILD_DIR)/test_load $(IMAGE_STAMPS)
	MODEL_DIR=$(MODEL_DIR) LD_LIBRARY_PATH=$(XRT_DIR)/lib:$(Q4NX_LIB_DIR):$(dir $(AIE2P_LIB)) $< \
		$(AIE2P_LIB) $(abspath $(FINAL_TARGET))

clean:
	rm -rf $(BUILD_DIR)/*.$(OBJ) $(BUILD_DIR)/*.def $(TARGET) $(FINAL_TARGET) $(FINAL_LIB_DIR)/images

# also the op packages (a rebuild needs the AIE toolchain)
distclean:
	rm -rf $(BUILD_DIR) $(FINAL_LIB_DIR)

.PHONY: all images headers check_headers install ops copy flm_test load_test clean distclean
