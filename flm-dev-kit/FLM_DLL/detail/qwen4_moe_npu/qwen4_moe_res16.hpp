// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_res16.hpp
/// \brief the bf16 residual of a long pass (Q4M_RES16, default on; 0: off, the fp32 residual): a pass of MIN_T tokens or
///        more on the prefill backend keeps the residual streams as bf16 [T][HCD], rounded after every update. The
///        mixers' sweeps over it are memory bound (2K prefill: 32 MB instead of 64 MB, read and written about 160 times).
/// \note  Its own translation unit: code added to qwen4_moe_forward.cpp moves the compiler's inlining there and with it
///        the fp32 path's results (-ffast-math), which must stay bit for bit
#pragma once

#include <functional>

#include "qwen4_moe_host.hpp"

namespace q4m::res16 {

constexpr int MIN_T = 64;

/// \brief Q4M_RES16 (read once)
bool on();

/// \brief res16[T][HCD] = res rounded to bf16
void narrow(u16* res16, const float* res, int T);
/// \brief res[T][HCD] = res16 as fp32
void widen(float* res, const u16* res16, int T);
/// \brief hc_combine of the bf16 residual: res_s += 2 sigmoid(inj_s) out, every stream s, rounded
void combine(u16* res, const float* out, const float* inj, int T);
/// \brief hc_mix's lean path (the backend's bfp16 or bf16 x) on the bf16 residual: x[T][D] = the mixed stream, inj[T][HC]
///        = the scatter logits (none for the head mixer); cout, cinj: combine(res, cout, cinj) first, row by row in the
///        norm sweep; lap(part) after the norm sweep, the products and the mix
void hc_mix(const hc_mixer& m, u16* res, int T, float* x, float* inj, int il, bool ffn, mm_backend* mm, const float* cout,
            const float* cinj, const std::function<void(const char*)>& lap);

}  // namespace q4m::res16
