//===- dqmm_q8w.cc - the use-once image of design q8w (Q8_0 W; K, M tiles, GLU by the call) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The kernel of dqmm.cc (dqmm_panel_dyn.hpp) with the Q8_0 chunk dequant (dqmm_q8_dequant.hpp). The numbers are in
// dqmm_q8w_params.hpp.
//
//===----------------------------------------------------------------------===//

#define DQMM_DYN 1
#define DQMM_DEQUANT_HDR "dqmm_q8_dequant.hpp"
#include "dqmm_q8w_params.hpp"
namespace params = dqmm_q8w;
#include "dqmm_panel_dyn.hpp"
