# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.
#
# qwen3_6_moe_npu for aie4 (npu3): Qwen3.6-35B-A3B (text + vision) on the launch
# library's two PM banks. Linux and Windows. The same targets as ../qwen3_5vl_npu.
#
#   make ops        Linux + AIE toolchain: build the op package of each config/<op>.toml
#                   into $(OPS_BUILD) (the only target that compiles ops)
#   make images     the programs of $(OPS_BUILD) into FLM_IMAGES/$(IMAGES)
#                   (default: FastFlowLM's src/xclbins/images)
#   make copy       ops, then images and headers
#   make all        the engine library (host C++ and XRT only). Needs the op headers
#                   of `make ops` in $(OPS_BUILD); on Windows copy that folder from Linux
#                   or pass OPS_BUILD=<folder>
#   make install    all, then the library into FastFlowLM's src/lib/xrt, the
#                   programs into src/xclbins/images and the headers into src/include
#   make headers    ../include into FastFlowLM's src/include, at the same paths;
#                   check_headers only compares them (../tools/sync_include.py)
#   make flm_test   Linux: test/test_flm (the library as FLM drives it),
#                   FLM_TEST="gen|state|grow|vlm|registers"
#
# Nothing compiled is committed, here or in FastFlowLM (its .gitignore).
# An op package is its programs (<op>/<program>/) and include/ (<op>_seq.hpp and the
# generated <program>_params.hpp). A header that does not match its programs hangs the
# NPU or returns NaN, so the engine is always built against the headers of the same
# `make ops` that made the images.
#
# config/<pkg>.toml holds an op's numbers; the op itself is ../std_ops/<op>
# (../std_ops/tools/op_dir.sh <pkg>: mm_dot is a design of mm, mvm_dot of mvm).
#
# Windows: GNU make from PowerShell after `. C:\dev\flm-devenv.ps1` (MSVC), with Git's
# sh for the recipes; or CMakeLists.txt. Dependencies under C:/dev: XRT's headers,
# xrt_coreutil.lib (xrtNPUfromDLL). launchlib writes the ELF itself (no aiebu).

# FastFlowLM's names for this engine (flm looks for these). The images name keeps
# -dev04 for now: it equals engine_ops.hpp's kImagesName (model_list's npu3 "name",
# the model folder, is Qwen3.6-35B-A3B-NPU3).
LIB_NAME := qwen3_6_moe_npu_aie4
IMAGES := Qwen3.6-35B-A3B-dev04

# aie4-launchlib/, flm-dev-kit/FLM_DLL/, the FastFlowLM checkout
ROOT := ..
FLM_DLL := $(ROOT)/../FLM_DLL
FLM_REPO ?= $(abspath $(ROOT)/../..)
KERNEL_ROOT := $(ROOT)/std_ops
LAUNCHLIB := $(ROOT)/launchlib

BUILD_DIR := $(ROOT)/build/qwen3_6_moe_npu
FINAL_LIB_DIR := $(ROOT)/build/lib
OPS_BUILD ?= $(abspath $(BUILD_DIR))/ops
FLM_IMAGES := $(FLM_REPO)/src/xclbins/images

AIE_SETUP ?= $(HOME)/setup.sh
FLM_CXX ?= g++
MODEL_DIR ?= $(HOME)/models/$(IMAGES)
FLM_TEST ?= gen
# the prompt of FLM_TEST=gen (test/tok.py enc "<text>" <file> makes another)
PROMPT_IDS ?= test/short_ids.txt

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

# the op packages, as `make ops` built them, and their headers
PKG_DIRS = $(wildcard $(OPS_BUILD)/*/pkg/*)
PKG_INC = $(foreach d,$(PKG_DIRS),-I$(d)/include)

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
        $(wildcard $(ROOT)/include/models/qwen3_6_moe/flm/aie4/*) \
        $(shell $(FIND) $(LAUNCHLIB)/include/launch $(ROOT)/include/npu_utils/aie4 $(ROOT)/include/q4nx/aie4 -name "*.hpp")

# build paths that must never appear in a shipped binary
LEAK_PATTERN := /home/|/scratch/

OPS_STAMP := $(OPS_BUILD)/.stamp
IMAGE_STAMP := $(FINAL_LIB_DIR)/images/$(IMAGES)/.stamp
OBJS := $(BUILD_DIR)/qwen3_6_moe_npu.$(OBJ)

.DEFAULT_GOAL := all
all: $(FINAL_TARGET)

# the op headers come from `make ops`; say so instead of a missing-header error
$(OPS_STAMP):
	@echo "no op packages in $(OPS_BUILD): run 'make ops' (Linux, AIE toolchain) first,"
	@echo "or pass OPS_BUILD=<the ops folder of a Linux build>"
	@exit 1

$(BUILD_DIR)/qwen3_6_moe_npu.$(OBJ): qwen3_6_moe_npu.cpp $(HDRS) $(OPS_STAMP)
	mkdir -p $(@D)
	$(COMPILE) $(PKG_INC) $<

# the programs beside the library, for the tests
$(IMAGE_STAMP): $(OPS_STAMP)
	rm -rf $(@D) && mkdir -p $(@D)
	cp -r $(PKG_DIRS) $(@D)/
	rm -rf $(@D)/*/include
	@touch $@

ifeq ($(OS),Windows_NT)
# exports.map's set: the two tables, flm_engine_create and qwen3_6_moe_npu's functions,
# not Impl's (nor the deleting destructors, which link warns about exporting)
$(BUILD_DIR)/qwen3_6_moe_npu.def: $(BUILD_DIR)/qwen3_6_moe_npu.obj
	{ echo EXPORTS; dumpbin -nologo -symbols $< | grep -E 'SECT[0-9A-F]+ +notype \(\) +External' \
		| sed -E 's/.*\| ([^ ]+).*/\1/' \
		| grep -E '^qwen3_6_moe_state_api$$|^qwen3_6_moe_register_api$$|^flm_engine_create$$|qwen3_6_moe_npu@@' \
		| grep -vE 'Impl@qwen3_6_moe_npu@@|^\?\?_G'; } > $@

$(TARGET): $(OBJS) $(BUILD_DIR)/qwen3_6_moe_npu.def
	link -nologo -DLL -OUT:$@ -DEF:$(BUILD_DIR)/qwen3_6_moe_npu.def $(OBJS) $(XRT_LIB_DIR)/xrt_coreutil.lib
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
# images: the programs of every op package (without the headers) into
# FLM_IMAGES/$(IMAGES), the folder the engine looks for
images: $(OPS_STAMP)
	rm -rf $(FLM_IMAGES)/$(IMAGES) && mkdir -p $(FLM_IMAGES)/$(IMAGES)
	for d in $(OPS_BUILD)/*/pkg/*; do \
		cp -r $$d $(FLM_IMAGES)/$(IMAGES)/ || exit 1; \
	done
	rm -rf $(FLM_IMAGES)/$(IMAGES)/*/include
	@echo "images: $(FLM_IMAGES)/$(IMAGES)"

install: all images headers
	mkdir -p $(FLM_REPO)/src/lib/xrt
	cp $(FINAL_TARGET) $(FLM_REPO)/src/lib/xrt/
ifeq ($(OS),Windows_NT)
	cp $(FINAL_TARGET:.dll=.lib) $(FLM_REPO)/src/lib/xrt/
endif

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

# headers: FastFlowLM carries the aie4 headers too, at the same paths under src/include
headers:
	$(PYTHON) $(ROOT)/tools/sync_include.py --write --flm-repo $(FLM_REPO)

check_headers:
	$(PYTHON) $(ROOT)/tools/sync_include.py --flm-repo $(FLM_REPO)

copy: ops
	$(MAKE) images headers

# -- tests (Linux, not shipped) ----------------------------------------------------------
# The programs are found beside the library (build/lib/images/$(IMAGES)).
TEST_FLAGS := $(filter-out -fPIC,$(CXX_FLAGS)) -Itest
RUN := LD_LIBRARY_PATH=$(XRT_DIR)/lib:$(Q4NX_LIB_DIR)

$(BUILD_DIR)/test_flm: test/test_flm.cpp $(FINAL_TARGET)
	$(CXX) $(TEST_FLAGS) -o $@ $< -L$(FINAL_LIB_DIR) -l$(LIB_NAME) -L$(Q4NX_LIB_DIR) -lq4_npu_eXpress \
		-L$(XRT_DIR)/lib -lxrt_coreutil -fopenmp -Wl,-rpath,$(abspath $(FINAL_LIB_DIR)) -Wl,-rpath,$(abspath $(Q4NX_LIB_DIR))

flm_test: $(BUILD_DIR)/test_flm $(IMAGE_STAMP)
	MODEL_DIR=$(MODEL_DIR) PROMPT_IDS=$(abspath $(PROMPT_IDS)) $(RUN) $< $(FLM_TEST)

clean:
	rm -rf $(BUILD_DIR)/*.$(OBJ) $(BUILD_DIR)/*.def $(TARGET) $(FINAL_TARGET) $(FINAL_LIB_DIR)/images/$(IMAGES)

# also the op packages (a rebuild needs the AIE toolchain)
distclean:
	rm -rf $(BUILD_DIR) $(FINAL_TARGET)

.PHONY: all images headers check_headers install ops copy flm_test clean distclean
