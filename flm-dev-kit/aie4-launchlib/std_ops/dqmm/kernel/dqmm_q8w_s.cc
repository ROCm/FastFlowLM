//===- dqmm_q8w_s.cc - the stream image of design q8w (kernel/dqmm_stream.hpp, Q8_0 W) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel of dqmm_s.cc with the Q8_0 chunk dequant (dqmm_q8_dequant.hpp). The numbers are in dqmm_q8w_s_params.hpp.
//
//===----------------------------------------------------------------------===//

#define DQMM_DEQUANT_HDR "dqmm_q8_dequant.hpp"
#include "dqmm_q8w_s_params.hpp"
namespace params = dqmm_q8w_s;
#include "dqmm_stream.hpp"
