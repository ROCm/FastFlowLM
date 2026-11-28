# makefiles/host.mk -- an op's tests: host/test_*.cpp -> build/test_*.exe.
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

OTHER_HOST_OPS := ${TEST_OPS} ${HEADER_OPS}

ifeq ($(OS),Windows_NT)
HOST_HEADERS ?= pkg
HOST_CXX_FLAGS := -nologo -std:c++20 -EHsc -O2 -MT -bigobj -Zc:__cplusplus -Zc:preprocessor -permissive-
HOST_CXX_FLAGS += -openmp:llvm -openmp:experimental -FIprocess.h
HOST_CXX_FLAGS += -arch:AVX512 -W3 -wd4849 -wd4244 -wd4267 -wd4305 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_WARNINGS
HOST_CXX_FLAGS += -DDISABLE_ABI_CHECK=1 -D_ENABLE_EXTENDED_ALIGNED_STORAGE -D__WINDOWS__
ifneq (${HOST_HEADERS},src)
HOST_CXX_FLAGS += -I${PREBUILT_PKG}/${OP}/include $(foreach o,${OTHER_HOST_OPS},-I${PREBUILT_PKG}/$(o)/include)
endif
HOST_CXX_FLAGS += -I${OP_DIR}/host -I${OP_DIR}/kernel $(foreach o,${OTHER_HOST_OPS},-I$(call op_dir,$(o))/host -I$(call op_dir,$(o))/kernel)
ifeq (${HOST_HEADERS},src)
HOST_CXX_FLAGS += -I${PREBUILT_PKG}/${OP}/include $(foreach o,${OTHER_HOST_OPS},-I${PREBUILT_PKG}/$(o)/include)
endif
HOST_CXX_FLAGS += -I${HOME_DIR}/include -I${HOME_DIR}/common -I${HOME_DIR}/common/host $(foreach d,${TEST_INCLUDES},-I$(d))
HOST_CXX_FLAGS += -I${LAUNCHLIB}/include -I${AIE_NEXT_INC} -I${XRT_INCLUDE}
HOST_CXX_FLAGS += -I${AIE_NEXT_INC}/..
HOST_LD_FLAGS := ${XRT_LIB_DIR}/xrt_coreutil.lib
HOST_PKG_HDRS := $(wildcard ${PREBUILT_PKG}/${OP}/include/*) $(foreach o,${OTHER_HOST_OPS},$(wildcard ${PREBUILT_PKG}/$(o)/include/*))
FIND := /usr/bin/find
else
HOST_CXX ?= g++
HOST_CXX_FLAGS := -std=c++20 -O2 -march=native -Wall ${WARNING_FLAGS} -fopenmp
HOST_CXX_FLAGS += -I${OP_DIR}/host -I${OP_DIR}/kernel $(foreach o,${OTHER_HOST_OPS},-I$(call op_dir,$(o))/host -I$(call op_dir,$(o))/kernel)
HOST_CXX_FLAGS += -I${GEN_DIR} $(foreach o,${TEST_OPS} ${HEADER_OPS},-I$(call other_bld,$(o))/gen)
HOST_CXX_FLAGS += -I${HOME_DIR}/include -I${HOME_DIR}/common -I${HOME_DIR}/common/host $(foreach d,${TEST_INCLUDES},-I$(d))
HOST_CXX_FLAGS += -I${LAUNCHLIB}/include -I${AIE_NEXT_INC} -I${XRT_DIR}/include
HOST_LD_FLAGS := -L${XRT_DIR}/lib -luuid -lxrt_coreutil -lm -fopenmp
HOST_PKG_HDRS :=
FIND := find
endif

HOST_HDRS := $(wildcard ${HOME_DIR}/include/*.hpp ${HOME_DIR}/common/*.hpp ${HOME_DIR}/common/host/*.hpp) ${HOST_PKG_HDRS} \
             $(wildcard ${OP_DIR}/host/*.hpp ${OP_DIR}/kernel/*.h ${OP_DIR}/kernel/*.hpp) $(foreach o,${OTHER_HOST_OPS},$(wildcard $(call op_dir,$(o))/host/*.hpp $(call op_dir,$(o))/kernel/*.h $(call op_dir,$(o))/kernel/*.hpp)) \
             $(foreach d,${TEST_INCLUDES},$(wildcard $(d)/*.hpp)) \
             $(shell ${FIND} ${LAUNCHLIB}/include/launch ${AIE_NEXT_INC}/npu_utils ${AIE_NEXT_INC}/q4nx -name '*.hpp')

ifeq ($(OS),Windows_NT)
${OP_BLD}/cpu_ref.obj: ${HOME_DIR}/include/cpu_ref.cpp ${HOME_DIR}/include/cpu_ref.hpp
	mkdir -p ${@D}
	cl ${HOST_CXX_FLAGS} -c -Fo$@ $<

${OP_BLD}/src/%.cpp: ${OP_DIR}/host/%.cpp
	mkdir -p ${@D}
	cp $< $@

${OP_BLD}/%.exe: ${OP_BLD}/src/%.cpp ${OP_BLD}/cpu_ref.obj ${HOST_HDRS} | ${OP_BLD}/libomp140.x86_64.dll
	mkdir -p ${@D}
	cl ${HOST_CXX_FLAGS} -Fo${OP_BLD}/$*.obj -Fe$@ $< ${OP_BLD}/cpu_ref.obj -link ${HOST_LD_FLAGS}

${OP_BLD}/libomp140.x86_64.dll:
	@test -n "${LIBOMP_DLL}" || { echo "libomp140.x86_64.dll not found"; exit 1; }
	mkdir -p ${@D}
	cp "${LIBOMP_DLL}" $@
else
${OP_BLD}/cpu_ref.o: ${HOME_DIR}/include/cpu_ref.cpp ${HOME_DIR}/include/cpu_ref.hpp
	mkdir -p ${@D}
	${HOST_CXX} ${HOST_CXX_FLAGS} -c $< -o $@

GEN_OTHER := $(foreach o,${TEST_OPS} ${HEADER_OPS},gen_$(o))
ifneq (${GEN_OTHER},)
${GEN_OTHER}: gen_%:
	$(MAKE) -C $(call op_dir,$*) gen PKG=$* DESIGN= CONFIG=$(call other_config,$*) OP_BLD=$(call other_bld,$*)
.PHONY: ${GEN_OTHER}
endif

${OP_BLD}/%.exe: ${OP_DIR}/host/%.cpp ${OP_BLD}/cpu_ref.o ${HOST_HDRS} ${GEN_HDRS} | ${GEN_OTHER}
	mkdir -p ${@D}
	${HOST_CXX} ${HOST_CXX_FLAGS} $< ${OP_BLD}/cpu_ref.o -o $@ ${HOST_LD_FLAGS}
endif
