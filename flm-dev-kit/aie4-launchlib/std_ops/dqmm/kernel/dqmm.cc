//===- dqmm.cc - the run-time image of dqmm (K, M tiles, GLU by the call) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel is dqmm_panel_dyn.hpp; the numbers are in dqmm_params.hpp.
//
//===----------------------------------------------------------------------===//

#define DQMM_DYN 1
#include "dqmm_params.hpp"
namespace params = dqmm;
#include "dqmm_panel_dyn.hpp"
