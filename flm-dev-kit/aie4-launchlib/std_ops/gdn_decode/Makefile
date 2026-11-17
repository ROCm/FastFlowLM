##===- gdn_decode/Makefile ----------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# gdn_decode: decode's gated DeltaNet, one v head (+ its q, k head, shared with the
# other core of the pair) a core at a time: conv1d, a|b, the delta rule, the gated norm.
#   make package    build/pkg/gdn_decode/: gdn_decode and include/ (the params header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
#   make trace      build/trace/gdn_decode/studio.html (the program with the trace on)
#   make dataflow   build/trace/gdn_decode/dataflow.html (the routes and locks, no run)
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := gdn_decode
PROGRAMS := gdn_decode
# the tests also run these ops' programs (mvm: test_gdn_then_mvm, the TLAST regression test)
TEST_OPS := conv1d mvm
# test_gdn_then_mvm (the TLAST regression test) has the 35B's shape only
DEFAULT_CONFIG_TESTS := test_gdn_then_mvm
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
