// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_res16.hpp
/// \brief the bf16 residual of a long pass (Q4M_RES16, default on; 0: off, the fp32 residual): a pass of min_t() tokens or
///        more on the prefill backend keeps the residual streams as bf16 [T][HCD], rounded after every update. The
///        mixers' sweeps over it are memory bound (2K prefill: 32 MB instead of 64 MB, read and written about 160 times).
/// \note  Its own translation unit: code added to qwen4_moe_forward.cpp moves the compiler's inlining there and with it
///        the fp32 path's results (-ffast-math), which must stay bit for bit
#pragma once

#include <functional>
#include <vector>

#include "qwen4_moe_host.hpp"

namespace q4m::res16 {

/// \brief Q4M_RES16 (read once)
bool on();
/// \brief the shortest pass on the bf16 residual (Q4M_RES16_MIN, default 64; read once)
int min_t();

/// \brief res16[T][HCD] = res rounded to bf16
void narrow(u16* res16, const float* res, int T);
/// \brief res[T][HCD] = res16 as fp32
void widen(float* res, const u16* res16, int T);
/// \brief hc_combine of the bf16 residual: res_s += 2 sigmoid(inj_s) out, every stream s, rounded
void combine(u16* res, const float* out, const float* inj, int T);
/// \brief hc_mix's lean path (the backend's bfp16 or bf16 x) on the bf16 residual: x[T][D] = the mixed stream, inj[T][HC]
///        = the scatter logits (none for the head mixer); cout, cinj: combine(res, cout, cinj) first, row by row in the
///        norm sweep; lap(part) after the norm sweep, the products and the mix. done, rinv_done: tokens [0, done) swept
///        by hc_norm_ahead() already (with the same cout and cinj), their norms in *rinv_done
void hc_mix(const hc_mixer& m, u16* res, int T, float* x, float* inj, int il, bool ffn, mm_backend* mm, const float* cout,
            const float* cinj, const std::function<void(const char*)>& lap, int done = 0, std::vector<float>* rinv_done = nullptr);
/// \brief hc_mix()'s norm sweep of tokens [0, t1) ahead of the call (t1 a multiple of 16), e.g. while the NPU makes the
///        rest of cout. Only on the hcT path with streaming stores (Q4M_HCT_NT): false, nothing done, otherwise
bool hc_norm_ahead(const hc_mixer& m, u16* res, int T, mm_backend* mm, const float* cout, const float* cinj, int t1,
                   std::vector<float>& rinv);

}  // namespace q4m::res16
