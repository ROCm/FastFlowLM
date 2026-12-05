//===- mvm_bf16w_glu.cc - the mvm_bf16w_glu program of mvm (design bf16w) ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel is mvm_core.hpp with bf16 W; the numbers are in mvm_bf16w_glu_params.hpp.
//
//===----------------------------------------------------------------------===//

#define MVM_W_BF16 1
#include "mvm_bf16w_glu_params.hpp"
namespace params = mvm_bf16w_glu;
#include "mvm_core.hpp"
