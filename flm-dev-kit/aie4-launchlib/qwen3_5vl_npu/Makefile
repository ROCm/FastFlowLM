# qwen3_5vl_npu for aie_next, on the launch library's two PM banks. Linux and Windows.
# One library serves Qwen3.5-2B and -4B (SIZES): qwen3_5vl_size.cpp is compiled once
# a size, in its own namespace, against pkg/common + pkg/<size>; the constructor picks
# the size from config.json.
#
#   make all        the engine .so (host C++, XRT and libaiebu only; no AIE toolchain)
#                   and each size's programs (pkg/common + pkg/<size>) ->
#                   build/aie_next/lib/images/$(IMAGES_<size>), beside the .so
#                   Windows: qwen3_5vl_npu_aie_next.dll + .lib, see "Windows" below
#   make install    all, then the .so into FastFlowLM's src/lib/xrt and each size's
#                   programs into its src/xclbins/images/$(IMAGES_<size>)
#   make flm_test   test/test_flm (the .so as FLM drives it), then a run: FLM_TEST="gen|prefill|state|grow|multiturn|image"
#   make load_test  test/test_load: the .so loaded as flm loads it (after the aie2p library), state table
#   make copy       developers: rebuild the op packages of CONFIG_SETS (default: common and
#                   every size) with the AIE toolchain, then refresh pkg/<set>/ from them;
#                   commit pkg/ after. config/<set>/<op>.toml holds an op's numbers
#                   (empty: a std op, built from FLM_Xclbin_AIE4/std_ops); the op is
#                   built in $(BUILD_DIR)/ops/<set>/<op>.
#
# Every op is a package pkg/<set>/<op>/: its programs (<op>/<program>/) and
# include/ (the op's <op>_seq.hpp: metadata classes + seq_gen, and its
# generated <program>_params.hpp), which the host compiles against. A header
# that does not match its programs hangs the NPU or returns NaN: they move
# together, only through `make copy`. pkg/common: the ops both sizes run at the
# same numbers (the std ops, the vision tower's); pkg/2b, pkg/4b: the text ops.
#
# Windows: GNU make from PowerShell after `. C:\dev\flm-devenv.ps1` (MSVC), with
# Git's sh for the recipes. Dependencies under C:/dev: XRT's headers, xrt_coreutil.lib
# (xrtNPUfromDLL), and aiebu built as a static lib (`make aiebu`). Only the library
# targets (all, install, aiebu, clean); the tests are Linux only.

NPU_PLATFORM ?= aie_next
# not the aie2p engine's name: one flm links that one and loads this one on aie_next silicon
LIB_NAME := qwen3_5vl_npu_aie_next
SIZES := 2b 4b
# each size's programs' folder under images/, FLM's model folder name (qwen3_5vl_spec.hpp's images_name)
IMAGES_2b := Qwen3.5-2B-NPU2-dev04
IMAGES_4b := Qwen3.5-4B-NPU2-dev04
# QWEN3_5VL_SIZE for qwen3_5vl_spec.hpp
SIZE_NUMBER_2b := 2
SIZE_NUMBER_4b := 4
# the size the tests run (MODEL_DIR's)
SIZE ?= 2b
FLM_CXX ?= g++
KERNEL_ROOT ?= $(ROOT)/../FLM_Xclbin_AIE4/qwen3_6_moe_launch
# the shared ops (q4k_dequant, gemm, ...): an op found here wins over KERNEL_ROOT
STD_ROOT ?= $(ROOT)/../FLM_Xclbin_AIE4/std_ops
AIE_SETUP ?= $(HOME)/setup.sh
FLM_REPO ?= $(ROOT)/../../FastFlowLM
MODEL_DIR ?= $(HOME)/models/$(IMAGES_$(SIZE))
FLM_TEST ?= gen

ifeq ($(OS),Windows_NT)
# Git's tools last: its link and find must not shadow MSVC's link and System32's find.
GIT_USR_BIN ?= C:/PROGRA~1/Git/usr/bin
export PATH := $(PATH);$(GIT_USR_BIN)
SHELL := $(GIT_USR_BIN)/sh.exe
FIND := /usr/bin/find
else
FIND := find
endif

include ../../../platform.mk
ifneq ($(NPU_PLATFORM),aie_next)
$(error this unit builds for aie_next only: make NPU_PLATFORM=aie_next)
endif

ROOT := ../../..
BUILD_DIR := $(ROOT)/build$(PLATFORM_BUILD)/qwen3_5vl_npu
FINAL_LIB_DIR := $(ROOT)/build$(PLATFORM_BUILD)/lib
# a size's op headers: the shared packages and its own
pkg_inc = $(foreach d,$(wildcard pkg/common/*/include pkg/$(1)/*/include),-I$(d))

ifeq ($(OS),Windows_NT)
OBJ := obj
TARGET := $(BUILD_DIR)/$(LIB_NAME).dll
FINAL_TARGET := $(FINAL_LIB_DIR)/$(LIB_NAME).dll
XRT_INCLUDE ?= C:/dev/XRT/src/runtime_src/core/include
XRT_LIB_DIR ?= C:/dev/xrtNPUfromDLL
AIEBU_DIR ?= C:/dev/aiebu
AIEBU_LIB := $(AIEBU_DIR)/build/WNinja/src/cpp/aiebu_static.lib
BOOST_DIR ?= C:/dev/boost_1_88_0

# dash options: Git's sh would rewrite /X arguments as paths. Static CRT (-MT) like
# aiebu_static.lib and FLM's other engine DLLs.
CXX_FLAGS := -nologo -std:c++20 -EHsc -O2 -MT -bigobj -Zc:__cplusplus -permissive- -openmp:experimental
CXX_FLAGS += -arch:AVX512 -W3 -wd4849 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_WARNINGS
CXX_FLAGS += -DDISABLE_ABI_CHECK=1 -D_ENABLE_EXTENDED_ALIGNED_STORAGE -D__WINDOWS__
# aiebu first: include/aiebu is an older copy
CXX_FLAGS += -I$(AIEBU_DIR)/src/cpp/include -I$(XRT_INCLUDE) $(PLATFORM_FLAGS) -I$(ROOT)/../aie4-launchlib/launchlib/include
CXX_FLAGS += -I$(ROOT)/include -I$(ROOT)/detail/q4nx -I. -Iengine
COMPILE = cl $(CXX_FLAGS) -c -Fo$@
OBJ_DEPS := $(AIEBU_LIB)
LEAK_GREP = grep -a -o -iE '$(LEAK_PATTERN)|:[\\/]Users[\\/]' $<
else
OBJ := o
TARGET := $(BUILD_DIR)/lib$(LIB_NAME).so
FINAL_TARGET := $(FINAL_LIB_DIR)/lib$(LIB_NAME).so
XRT_DIR ?= /opt/xilinx/xrt

CXX := $(FLM_CXX)
CXX_FLAGS := -std=c++20 -fPIC -O2 -march=native -fopenmp -Wall -Wno-deprecated-declarations
# XRT first: its aiebu headers match the libaiebu.a linked (include/aiebu is an older copy)
CXX_FLAGS += -I$(XRT_DIR)/include $(PLATFORM_FLAGS) -I$(ROOT)/../aie4-launchlib/launchlib/include -I$(ROOT)/include -I$(ROOT)/detail/q4nx
CXX_FLAGS += -I. -Iengine
CXX_FLAGS += -ffile-prefix-map=$(abspath $(ROOT)/..)/=
COMPILE = $(CXX) $(CXX_FLAGS) -c -o $@
OBJ_DEPS :=
LD_XRT := $(XRT_DIR)/lib/libaiebu.a -L$(XRT_DIR)/lib -luuid -lxrt_coreutil -lm -fopenmp
LEAK_GREP = strings -a $< | grep -iE '$(LEAK_PATTERN)'
endif
HDRS := $(wildcard *.hpp engine/*.hpp pkg/*/*/include/*.hpp pkg/*/*/include/*.h) \
        $(wildcard $(ROOT)/include/models/qwen3_5vl/aie_next/*.hpp) \
        $(shell $(FIND) $(ROOT)/../aie4-launchlib/launchlib/include/launch $(ROOT)/include/aie_next/npu_utils $(ROOT)/include/aie_next/q4nx -name "*.hpp")

# words that must never appear in a shipped binary (aiebu, linked in, names its own targets)
LEAK_PATTERN := aie4|/home/|<scratch>/

IMAGE_STAMPS := $(foreach s,$(SIZES),$(FINAL_LIB_DIR)/images/$(IMAGES_$(s))/.stamp)
OBJS := $(BUILD_DIR)/qwen3_5vl_npu.$(OBJ) $(foreach s,$(SIZES),$(BUILD_DIR)/qwen3_5vl_$(s).$(OBJ))

.DEFAULT_GOAL := all
all: $(FINAL_TARGET) $(IMAGE_STAMPS)

$(BUILD_DIR)/qwen3_5vl_npu.$(OBJ): qwen3_5vl_npu.cpp $(HDRS) $(OBJ_DEPS)
	mkdir -p $(@D)
	$(COMPILE) $<

# per size: its programs (pkg/common and pkg/<size>, without the headers), and
# qwen3_5vl_size.cpp in namespace qwen3_5vl_<size> against those headers
define size_rules
$(FINAL_LIB_DIR)/images/$(IMAGES_$(1))/.stamp: $(shell $(FIND) pkg/common pkg/$(1) -type f 2>/dev/null)
	rm -rf $$(@D) && mkdir -p $$(@D)
	cp -r pkg/common/* pkg/$(1)/* $$(@D)/
	rm -rf $$(@D)/*/include
	@touch $$@

$(BUILD_DIR)/qwen3_5vl_$(1).$(OBJ): qwen3_5vl_size.cpp $(HDRS) $(OBJ_DEPS)
	mkdir -p $$(@D)
	$$(COMPILE) -DQWEN3_5VL_SIZE=$(SIZE_NUMBER_$(1)) -DQWEN3_5VL_NAMESPACE=qwen3_5vl_$(1) $(call pkg_inc,$(1)) $$<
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
	link -nologo -DLL -OUT:$@ -DEF:$(BUILD_DIR)/qwen3_5vl_npu.def $(OBJS) $(AIEBU_LIB) $(XRT_LIB_DIR)/xrt_coreutil.lib

# aiebu (github.com/Xilinx/aiebu) as a static lib, -MT, at the commit Linux links (XRT's libaiebu.a)
AIEBU_COMMIT ?= e82e28cb
AIEBU_STAMP := $(AIEBU_DIR)/build/WNinja/aiebu-commit-$(AIEBU_COMMIT).stamp
aiebu: $(AIEBU_STAMP)
$(AIEBU_LIB): $(AIEBU_STAMP)
$(AIEBU_STAMP):
	@test -f $(AIEBU_DIR)/CMakeLists.txt || { echo "aiebu: git clone --recursive https://github.com/Xilinx/aiebu.git $(AIEBU_DIR)"; exit 1; }
	git -C $(AIEBU_DIR) cat-file -e "$(AIEBU_COMMIT)^{commit}" 2>/dev/null || git -C $(AIEBU_DIR) fetch -q origin
	git -C $(AIEBU_DIR) checkout -q --detach $(AIEBU_COMMIT)
	git -C $(AIEBU_DIR) submodule update -q --init --recursive
	rm -f $(AIEBU_DIR)/build/WNinja/aiebu-commit-*.stamp
	cmake -S $(AIEBU_DIR) -B $(AIEBU_DIR)/build/WNinja -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl \
		-DCMAKE_CXX_COMPILER=cl -DBoost_DIR=$(BOOST_DIR)/stage/lib/cmake/Boost-1.88.0 -DAIEBU_BUILD_TESTS=OFF
	cmake --build $(AIEBU_DIR)/build/WNinja --target aiebu_static
	touch $@
else
# -Bsymbolic, not just -functions: flm has the aie2p engine of the same class loaded
# already, and its vtable must not stand in for this library's
$(TARGET): $(OBJS) exports.map
	$(CXX) $(CXX_FLAGS) -shared -s -o $@ $(OBJS) -Wl,--version-script=exports.map -Wl,-Bsymbolic \
		-Wl,--no-undefined $(LD_XRT) -L$(FINAL_LIB_DIR) -lq4_npu_eXpress
endif

$(FINAL_TARGET): $(TARGET)
	@if $(LEAK_GREP); then echo "leakcheck: $< names a build path"; exit 1; fi
	mkdir -p $(@D)
	cp $< $@
ifeq ($(OS),Windows_NT)
	cp $(<:.dll=.lib) $(@:.dll=.lib)
endif

install: all
	mkdir -p $(FLM_REPO)/src/lib/xrt
	cp $(FINAL_TARGET) $(FLM_REPO)/src/lib/xrt/
ifeq ($(OS),Windows_NT)
	cp $(FINAL_TARGET:.dll=.lib) $(FLM_REPO)/src/lib/xrt/
endif
	mkdir -p $(FLM_REPO)/src/xclbins/images
	for name in $(foreach s,$(SIZES),$(IMAGES_$(s))); do \
		rm -rf $(FLM_REPO)/src/xclbins/images/$$name && \
		cp -r $(FINAL_LIB_DIR)/images/$$name $(FLM_REPO)/src/xclbins/images/ && \
		rm -f $(FLM_REPO)/src/xclbins/images/$$name/.stamp || exit 1; \
	done

# -- tests (not shipped) ------------------------------------------------------------
# The programs are found beside the .so (build/.../lib/images/<the size's name>).
TEST_FLAGS := $(filter-out -fPIC,$(CXX_FLAGS)) -Itest
RUN := LD_LIBRARY_PATH=$(XRT_DIR)/lib

$(BUILD_DIR)/test_flm: test/test_flm.cpp $(FINAL_TARGET)
	$(CXX) $(TEST_FLAGS) -o $@ $< -L$(FINAL_LIB_DIR) -l$(LIB_NAME) -lq4_npu_eXpress \
		-L$(XRT_DIR)/lib -lxrt_coreutil -fopenmp -Wl,-rpath,$(abspath $(FINAL_LIB_DIR))

flm_test: $(BUILD_DIR)/test_flm $(IMAGE_STAMPS)
	MODEL_DIR=$(MODEL_DIR) $(RUN) $< $(FLM_TEST)

# the .so as flm loads it: the family's aie2p library first (global), then this one (local)
AIE2P_LIB ?= $(FLM_REPO)/src/lib/xrt/libqwen3_5vl_npu.so
$(BUILD_DIR)/test_load: test/test_load.cpp $(FINAL_TARGET)
	$(CXX) $(TEST_FLAGS) -o $@ $< -L$(FINAL_LIB_DIR) -lq4_npu_eXpress -L$(XRT_DIR)/lib -lxrt_coreutil -ldl -fopenmp \
		-Wl,-rpath,$(abspath $(FINAL_LIB_DIR))

load_test: $(BUILD_DIR)/test_load $(IMAGE_STAMPS)
	MODEL_DIR=$(MODEL_DIR) LD_LIBRARY_PATH=$(XRT_DIR)/lib:$(dir $(AIE2P_LIB)) $< \
		$(AIE2P_LIB) $(abspath $(FINAL_TARGET))

# The only target that compiles the ops (with the AIE toolchain; at most 8 compile
# threads on the machine in total, one op at a time). config/<set>/<op>.toml: make -C
# <op> package with CONFIG=that file and OP_BLD=$(BUILD_DIR)/ops/<set>/<op>; then
# pkg/<set>/ takes the packages as they are. Only the sets in CONFIG_SETS are rebuilt.
CONFIG_SETS ?= common $(SIZES)
OPS_BUILD := $(abspath $(BUILD_DIR))/ops
copy:
	@test -f $(AIE_SETUP) || { echo "copy: no AIE toolchain at AIE_SETUP=$(AIE_SETUP)"; exit 1; }
	bash -c 'source $(AIE_SETUP) >/dev/null && export MAKEFLAGS= && \
		for set in $(CONFIG_SETS); do for config in config/$$set/*.toml; do op=$$(basename $$config .toml); \
			tree=$(KERNEL_ROOT); test -d $(STD_ROOT)/$$op && tree=$(STD_ROOT); \
			make -C $$tree/$$op package CONFIG=$(abspath config)/$$set/$$op.toml OP_BLD=$(OPS_BUILD)/$$set/$$op || exit 1; \
		done; done'
	for set in $(CONFIG_SETS); do rm -rf pkg/$$set && mkdir -p pkg/$$set && \
		for config in config/$$set/*.toml; do op=$$(basename $$config .toml); \
			cp -r $(OPS_BUILD)/$$set/$$op/pkg/$$op pkg/$$set/ || exit 1; done; \
	done

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all install flm_test load_test copy clean aiebu
