##===- ops/rms/Makefile ------------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# rms: prefill's rms_add and gated norm over L rows.
#   make package    build/pkg/rms/: rms and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := rms
PROGRAMS := rms
include $(dir $(lastword $(MAKEFILE_LIST)))../../makefiles/op.mk
