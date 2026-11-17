##===- mm/Makefile -----------------------------------------------------------##
#
# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# The op mm: y = act(x W^T + b) with bf16 W, on all 12 cores. L (the rows of x), K, N, the bias and the activation are
# numbers of each call (host/mm_seq.hpp makes the sequence at run time). One op for the LLM projections and the vision
# tower. Images (iron/mm_design.py PROGRAMS, one iron/<image>_design.py each; the digit is the largest y group):
#   mm     4 cores a column; the split of a call (1 pass, 2 passes or half-panel W) is chosen at run time
#   mm_t8  1 core a column (short L)          mm_h6  2 cores
#   mm_glu GLU: y = act(gate) up, 4 cores, y half as wide
#   mm_k, mm_glu_k  streamed K (no K limit, own weight pack): plan() takes them only for a K above X_K
# The 26 static programs that this op replaced (2026-11-13) are in ../deprecated/mm_static; the images mm_s8, mm_m6, mm_b4,
# mm_b6 that the image mm replaced (2026-11-16) are in ../deprecated/mm_images_2026-11-16.
#
#   make package    build/pkg/mm/<image>/ and build/pkg/mm/include/
#   make host       build/test_mm.exe (every image against the CPU, run-time shapes) and build/test_vision.exe
#                   (the engine's vision tower, engine/qwen3_6_moe_vision.hpp)
#   make test       package + host + both tests on the NPU: make test ARGS="..." gives options to each (test_mm.cpp has them)
#   make dataflow   build/trace/<image>/dataflow.html: routes and locks of the array (TRACE_PROGRAM=<image>; no run)
#   make trace      not built for the run-time images (the array has no static sequence): NOTES.md section 6
# Needs `source ~/setup.sh` for package (makefiles/op.mk has the steps).
##===------------------------------------------------------------------------===##

OP := mm
PROGRAMS := mm_t8 mm_h6 mm mm_glu mm_k mm_glu_k
# make dataflow: the array of the 4-core image (TRACE_PROGRAM=<image> for another)
TRACE_PROGRAM ?= mm
# test_vision runs the engine's tower: it calls this op and vision_attn
TEST_OPS := vision_attn
# test_vision runs the Qwen3.6 vision tower (its engine module): the shape of the default configs only
DEFAULT_CONFIG_TESTS := test_vision
TEST_INCLUDES = ${ENGINE_DIR}/engine
include $(dir $(lastword $(MAKEFILE_LIST)))../makefiles/op.mk

# make trace needs a static runtime sequence of one call; the images have none (the host makes the sequence)
${OP_BLD}/trace_mm.exe:
	@echo "mm: make trace is not built for the run-time images (NOTES.md section 6). make dataflow works; the traced static programs are in ../deprecated/mm_static"; exit 1
