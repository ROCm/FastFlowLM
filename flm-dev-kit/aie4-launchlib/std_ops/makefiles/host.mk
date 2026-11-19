# makefiles/host.mk -- an op's tests: host/test_*.cpp -> build/test_*.exe (XRT, npu_utils, cpux).
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# A test includes its op's host/<op>_seq.hpp and gen/<program>_params.hpp, those of
# TEST_OPS (ops it runs too) and HEADER_OPS (ops whose host helpers it only
# calls), the CPU reference (include/cpu_ref.hpp, cpux) and TEST_INCLUDES.
# Windows: MSVC, and those headers from the prebuilt packages first
# (PREBUILT_PKG/<op>/include/, makefiles/windows.mk), as the images were built.

HOST_OPS := ${OP} ${TEST_OPS} ${HEADER_OPS}

ifeq ($(OS),Windows_NT)
# HOST_HEADERS=src: the sources' headers instead of the packages' (as on Linux), for
# a test grown past the prebuilt package's API; it still runs the prebuilt images
HOST_HEADERS ?= pkg
# dash options: Git's sh would rewrite /X arguments as paths. Static CRT (-MT) like
# aiebu_static.lib. -openmp:llvm for collapse, :experimental for simd; process.h for getpid.
HOST_CXX_FLAGS := -nologo -std:c++20 -EHsc -O2 -MT -bigobj -Zc:__cplusplus -Zc:preprocessor -permissive-
HOST_CXX_FLAGS += -openmp:llvm -openmp:experimental -FIprocess.h
HOST_CXX_FLAGS += -arch:AVX512 -W3 -wd4849 -wd4244 -wd4267 -wd4305 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_WARNINGS
HOST_CXX_FLAGS += -DDISABLE_ABI_CHECK=1 -D_ENABLE_EXTENDED_ALIGNED_STORAGE -D__WINDOWS__
ifneq (${HOST_HEADERS},src)
HOST_CXX_FLAGS += $(foreach o,${HOST_OPS},-I${PREBUILT_PKG}/$(o)/include)
endif
HOST_CXX_FLAGS += $(foreach o,${HOST_OPS},-I${HOME_DIR}/$(o)/host -I${HOME_DIR}/$(o)/kernel)
ifeq (${HOST_HEADERS},src)
# the generated *_params.hpp: only the package has them on Windows (the designs do not run here)
HOST_CXX_FLAGS += $(foreach o,${HOST_OPS},-I${PREBUILT_PKG}/$(o)/include)
endif
HOST_CXX_FLAGS += -I${HOME_DIR}/include $(foreach d,${TEST_INCLUDES},-I$(d))
# aiebu first: XRT's include/ may carry an older copy; FLM_DLL/include last, for
# nlohmann/json (a system header on Linux), behind include/aie_next
HOST_CXX_FLAGS += -I${AIEBU_DIR}/src/cpp/include -I${LAUNCHLIB}/include -I${AIE_NEXT_INC} -I${XRT_INCLUDE}
HOST_CXX_FLAGS += -I${AIE_NEXT_INC}/..
HOST_LD_FLAGS := ${AIEBU_LIB} ${XRT_LIB_DIR}/xrt_coreutil.lib
HOST_PKG_HDRS := $(foreach o,${HOST_OPS},$(wildcard ${PREBUILT_PKG}/$(o)/include/*))
FIND := /usr/bin/find
else
HOST_CXX ?= g++
HOST_CXX_FLAGS := -std=c++20 -O2 -march=native -Wall ${WARNING_FLAGS} -fopenmp
HOST_CXX_FLAGS += $(foreach o,${HOST_OPS},-I${HOME_DIR}/$(o)/host -I${HOME_DIR}/$(o)/kernel)
# the generated headers: this op's in ${GEN_DIR}, the other ops' in their gen (other_bld)
HOST_CXX_FLAGS += -I${GEN_DIR} $(foreach o,${TEST_OPS} ${HEADER_OPS},-I$(call other_bld,$(o))/gen)
HOST_CXX_FLAGS += -I${HOME_DIR}/include $(foreach d,${TEST_INCLUDES},-I$(d))
HOST_CXX_FLAGS += -I${LAUNCHLIB}/include -I${AIE_NEXT_INC} -I${XRT_DIR}/include
# libaiebu.a: the control ELF of launch/cert/elf.hpp
HOST_LD_FLAGS := ${XRT_DIR}/lib/libaiebu.a -L${XRT_DIR}/lib -luuid -lxrt_coreutil -lm -fopenmp
HOST_PKG_HDRS :=
FIND := find
endif

HOST_HDRS := $(wildcard ${HOME_DIR}/include/*.hpp) ${HOST_PKG_HDRS} \
             $(foreach o,${HOST_OPS},$(wildcard ${HOME_DIR}/$(o)/host/*.hpp ${HOME_DIR}/$(o)/kernel/*.h ${HOME_DIR}/$(o)/kernel/*.hpp)) \
             $(foreach d,${TEST_INCLUDES},$(wildcard $(d)/*.hpp)) \
             $(shell ${FIND} ${LAUNCHLIB}/include/launch ${AIE_NEXT_INC}/npu_utils ${AIE_NEXT_INC}/q4nx -name '*.hpp')

ifeq ($(OS),Windows_NT)
# the CPU reference, once an op
${OP_BLD}/cpu_ref.obj: ${HOME_DIR}/include/cpu_ref.cpp ${HOME_DIR}/include/cpu_ref.hpp
	mkdir -p ${@D}
	cl ${HOST_CXX_FLAGS} -c -Fo$@ $<

# compiled from a copy in build/src/: a quoted include looks in the includer's
# folder first, and host/ holds the sources' <op>_seq.hpp, not the package's
${OP_BLD}/src/%.cpp: ${OP_DIR}/host/%.cpp
	mkdir -p ${@D}
	cp $< $@

${OP_BLD}/%.exe: ${OP_BLD}/src/%.cpp ${OP_BLD}/cpu_ref.obj ${HOST_HDRS} ${AIEBU_LIB} | ${OP_BLD}/libomp140.x86_64.dll
	mkdir -p ${@D}
	cl ${HOST_CXX_FLAGS} -Fo${OP_BLD}/$*.obj -Fe$@ $< ${OP_BLD}/cpu_ref.obj -link ${HOST_LD_FLAGS}

${OP_BLD}/libomp140.x86_64.dll:
	@test -n "${LIBOMP_DLL}" || { echo "libomp140.x86_64.dll not found under VS's debug_nonredist: set LIBOMP_DLL"; exit 1; }
	mkdir -p ${@D}
	cp "${LIBOMP_DLL}" $@
else
# the CPU reference, once an op
${OP_BLD}/cpu_ref.o: ${HOME_DIR}/include/cpu_ref.cpp ${HOME_DIR}/include/cpu_ref.hpp
	mkdir -p ${@D}
	${HOST_CXX} ${HOST_CXX_FLAGS} -c $< -o $@

# the generated headers (gen/*_params.hpp) of the other ops, made in their folders.
# A static pattern rule: make searches no implicit (gen_%) rule for a .PHONY target.
GEN_OTHER := $(foreach o,${TEST_OPS} ${HEADER_OPS},gen_$(o))
ifneq (${GEN_OTHER},)
${GEN_OTHER}: gen_%:
	$(MAKE) -C ${HOME_DIR}/$* gen CONFIG=$(call other_config,$*) OP_BLD=$(call other_bld,$*)
.PHONY: ${GEN_OTHER}
endif

${OP_BLD}/%.exe: ${OP_DIR}/host/%.cpp ${OP_BLD}/cpu_ref.o ${HOST_HDRS} ${GEN_HDRS} | ${GEN_OTHER}
	mkdir -p ${@D}
	${HOST_CXX} ${HOST_CXX_FLAGS} $< ${OP_BLD}/cpu_ref.o -o $@ ${HOST_LD_FLAGS}
endif
