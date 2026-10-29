##===- Makefile - Qwen3.6-35B-A3B on the launch library ------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Every op is an app that owns the whole array (or at least two columns)
# while it runs; a token or a prefill chunk is a runlist of them, the
# programs switched through the two PM banks (launchlib, npu_apps).
#
#   make                every app and its package (build/pkg), the test hosts
#   make mvm            one app (kernels, aiecc, package)
#   make test_mvm       test/test_mvm.cpp -> build/test_mvm.exe
#   make run_mvm ARGS=  run it on the NPU (under flock NPU_LOCK)
#   make clean
#
# Everything needs `source ~/setup.sh` first.
##===---------------------------------------------------------------------===##

HOME_DIR := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
include makefiles/common.mk
.DEFAULT_GOAL := all

# every apps/NAME/ with an iron/NAME_aie.py
APPS := $(patsubst %/,%,$(notdir $(patsubst %/iron/,%,$(dir $(wildcard ${HOME_DIR}/apps/*/iron/*_aie.py)))))
BUILD_DIR := ${HOME_DIR}/build
PKG_DIR   := ${BUILD_DIR}/pkg

include makefiles/app.mk
$(foreach a,${APPS},$(eval $(call app_rules,$(a))))
include makefiles/host.mk

TESTS := $(patsubst ${HOME_DIR}/test/%.cpp,%,$(wildcard ${HOME_DIR}/test/test_*.cpp))
$(foreach t,${TESTS},$(eval $(t): ${BUILD_DIR}/$(t).exe))
$(foreach t,${TESTS},$(eval run_$(patsubst test_%,%,$(t)): ${BUILD_DIR}/$(t).exe ; \
	LD_LIBRARY_PATH=${XRT_DIR}/lib flock ${NPU_LOCK} $$< --package ${PKG_DIR} $${ARGS}))

.PHONY: all clean ${TESTS}
all: ${APPS} $(foreach t,${TESTS},${BUILD_DIR}/$(t).exe)

clean:
	rm -rf ${BUILD_DIR}
