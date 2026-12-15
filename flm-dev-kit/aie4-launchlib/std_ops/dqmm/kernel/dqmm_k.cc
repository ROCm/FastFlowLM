//===- dqmm_k.cc - the run-time image dqmm_k (streamed K: no limit on K) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel is dqmm_panel_k.hpp; the numbers are in dqmm_k_params.hpp.
//
//===----------------------------------------------------------------------===//

#define DQMM_DYN 1
#include "dqmm_k_params.hpp"
namespace params = dqmm_k;
#include "dqmm_panel_k.hpp"
