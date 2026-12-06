//===- mvm_q8w_glu.cc - the mvm_q8w_glu program of mvm (design q8w) ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel is mvm_core.hpp with Q8_0 W; the numbers are in mvm_q8w_glu_params.hpp.
//
//===----------------------------------------------------------------------===//

#define MVM_W_Q8 1
#include "mvm_q8w_glu_params.hpp"
namespace params = mvm_q8w_glu;
#include "mvm_core.hpp"
