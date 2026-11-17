##===- gdn_prefill/Makefile --------------------------------------------===##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# gdn_prefill: prefill's gated delta rule, one program for every L (chunks of 32 tokens on the MMAC).
#   The token-serial program that served L < 16 is in ../deprecated/gdn_prefill (2026-11-12).
#   make package    build/pkg/gdn_prefill/: gdn_prefill and include/ (the op's header)
#   make test       the tests on the NPU against the CPU reference (ARGS="..." passes options)
#   make host       only the tests' hosts
#   make trace      build/trace/gdn_prefill/: studio.html, summary.txt, funcs.txt (one call of TRACE_L tokens)
#   make dataflow   build/trace/gdn_prefill/dataflow.html (no run)
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===---------------------------------------------------------------------===##

OP := gdn_prefill
PROGRAMS := gdn_prefill
# the test packs a|b weights with gdn_decode::pack_ab_w (host only)
HEADER_OPS := gdn_decode
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk
