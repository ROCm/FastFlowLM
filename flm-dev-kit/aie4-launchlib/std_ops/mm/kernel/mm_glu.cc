//===- mm_glu.cc - the kernel of mm_glu and mm_glu_cols ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel is dqmm_panel.hpp (BF16W 1); the numbers are in mm_glu_params.hpp.
//
//===----------------------------------------------------------------------===//

#include "mm_glu_params.hpp"
namespace params = mm_glu;
#include "dqmm_panel.hpp"
