//===- attn_core_x.hpp - the tails of the attention of attn_fused -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The merge of two partials, the sigmoid of the gate and the gated output, with several independent
// chains in flight (a loop with one chain a trip is latency-bound: 14 cycles for 2 vector ops).
// The one-chain forms went out on 2026-11-12 (deprecated/attn (removed in 01b1d046a, git history) has them). Include attn_core.hpp first.
//
//===----------------------------------------------------------------------===//

#pragma once

namespace attn_core {

/// y, m, l (a partial) merged with the partial `py`: the larger max wins. Each side is scaled by
/// 2^(its max - new max). An empty side (m = NEG_INF, l = 0, y = 0) adds nothing. The fp32 adds of the AIE4
/// lose approximately 2^-12 each, with a bias. Thus the kernels sum SUB blocks into a partial, then merge the
/// partials here. y_in and y are the same buffer. Per row of y, the d tiles in one trip (8 chains in flight).
static __attribute__((noinline)) void merge_partial_x(const float *__restrict y_in, float *__restrict y, float *m,
                                                      float *l, const float *__restrict py) {
    alignas(aie::vector_decl_align) float a[GROUP];
    alignas(aie::vector_decl_align) float b[GROUP];
    const aie::vector<float, GROUP> m0 = aie::load_v<GROUP>(m), m1 = aie::load_v<GROUP>(py + Y_M);
    const aie::vector<float, GROUP> mx = aie::max(m0, m1);
    const aie::vector<float, GROUP> av = aie::exp2<float>(aie::sub(m0, mx));
    const aie::vector<float, GROUP> bv = aie::exp2<float>(aie::sub(m1, mx));
    aie::store_v(a, av);
    aie::store_v(b, bv);
    aie::store_v(m, mx);
    aie::accum<accfloat, GROUP> L = aie::mul(aie::load_v<GROUP>(l), av);
    L = aie::mac(L, aie::load_v<GROUP>(py + Y_L), bv);
    aie::store_v(l, L.to_vector<float>());
    // y [d tile][row][64]: for row r, the 4 d tiles of 2 halves (32 floats) are 8 independent chains.
#pragma clang loop min_iteration_count(GROUP)
    for (int r = 0; r < GROUP; r++) {
        const float ar = a[r], br = b[r];
#pragma unroll
        for (int h = 0; h < 2 * (HEAD_DIM / 64); h++) {
            const int at = ((h >> 1) * GROUP + r) * 64 + (h & 1) * 32;
            aie::accum<accfloat, 32> T = aie::mul(aie::load_v<32>(y_in + at), ar);
            T = aie::mac(T, aie::load_v<32>(py + at), br);
            aie::store_v(y + at, T.to_vector<float>());
        }
    }
}

/// g = sigmoid(g), 32 values a trip, 4 independent chains in a trip:
///   sigmoid(x) = 1 / (1 + 2^(-x log2 e))
/// -log2(e) is two bf16 halves (hi + lo): x hi + x lo in fp32 is almost exactly x log2(e). The exponent stops
/// at 64: past 2^64, sigmoid is 0.
static inline __attribute__((always_inline)) void gate_sigmoid_x(const bf16 *__restrict g_in, bf16 *__restrict g) {
    constexpr int WAYS = 4;
    static_assert((GROUP * HEAD_DIM / 32) % WAYS == 0);
    const bf16 nl2e_hi = bf16(-1.4453125f);
    const bf16 nl2e_lo = bf16(-1.4426950408889634f + 1.4453125f);
#pragma clang loop min_iteration_count(GROUP * HEAD_DIM / 32 / WAYS)
    for (int i = 0; i < GROUP * HEAD_DIM / 32; i += WAYS) {
#pragma unroll
        for (int u = 0; u < WAYS; u++) {
            aie::vector<bf16, 32> G = aie::load_v<32>(g_in + (i + u) * 32);
            aie::accum<accfloat, 32> Z = aie::mul(G, nl2e_hi);
            Z = aie::mac(Z, G, nl2e_lo);
            aie::vector<float, 32> E = aie::exp2<float>(aie::min(Z.to_vector<float>(), 64.0f));
            aie::accum<accfloat, 32> SIG;
            SIG.from_vector(recip(aie::add(E, 1.0f)));
            aie::store_v(g + (i + u) * 32, SIG.to_vector<bf16>());
        }
    }
}

/// sigmoid(gate) in place.
static __attribute__((noinline)) void sigmoid_gate_x(bf16 *g) { gate_sigmoid_x(g, g); }

/// out = y / l * g, over g (g has sigmoid(gate)). The lanes of y in d tile T are in the order of attn_fv():
/// lane 2 t is d = 128 (T / 2) + 32 (T % 2) + t, lane 2 t + 1 is that d + 64. interleave_unzip splits them.
/// Per d tile the 8 rows are 8 independent chains.
static __attribute__((noinline)) void gate_out_x(bf16 *g, const float *y, const float *l) {
    alignas(aie::vector_decl_align) float inv_l[GROUP];
    aie::store_v(inv_l, recip(aie::load_v<GROUP>(l)));
#pragma clang loop unroll(disable)
    for (int dt = 0; dt < HEAD_DIM / 64; dt++) {
#pragma unroll
        for (int r = 0; r < GROUP; r++) {
            aie::vector<float, 64> Y = aie::load_v<64>(y + (dt * GROUP + r) * 64);
            auto [Y_lo, Y_hi] = aie::interleave_unzip(Y.extract<32>(0), Y.extract<32>(1), 1);
            bf16 *__restrict pG = g + r * HEAD_DIM + 128 * (dt >> 1) + 32 * (dt & 1);
            const float il = inv_l[r];
            aie::accum<accfloat, 32> SIG0, SIG1;
            SIG0.from_vector(aie::load_v<32>(pG));
            SIG1.from_vector(aie::load_v<32>(pG + 64));
            aie::accum<accfloat, 32> OUT0 = aie::mul(aie::mul(Y_lo, il).to_vector<float>(), SIG0.to_vector<float>());
            aie::accum<accfloat, 32> OUT1 = aie::mul(aie::mul(Y_hi, il).to_vector<float>(), SIG1.to_vector<float>());
            aie::store_v(pG, OUT0.to_vector<bf16>());
            aie::store_v(pG + 64, OUT1.to_vector<bf16>());
        }
    }
}

/// out = y / l, over o (no gate; o is free). The same loop as gate_out_x without the gate factor.
static __attribute__((noinline)) void scale_out_x(bf16 *o, const float *y, const float *l) {
    alignas(aie::vector_decl_align) float inv_l[GROUP];
    aie::store_v(inv_l, recip(aie::load_v<GROUP>(l)));
#pragma clang loop unroll(disable)
    for (int dt = 0; dt < HEAD_DIM / 64; dt++) {
#pragma unroll
        for (int r = 0; r < GROUP; r++) {
            aie::vector<float, 64> Y = aie::load_v<64>(y + (dt * GROUP + r) * 64);
            auto [Y_lo, Y_hi] = aie::interleave_unzip(Y.extract<32>(0), Y.extract<32>(1), 1);
            bf16 *__restrict pO = o + r * HEAD_DIM + 128 * (dt >> 1) + 32 * (dt & 1);
            const float il = inv_l[r];
            aie::accum<accfloat, 32> OUT0 = aie::mul(Y_lo, il);
            aie::accum<accfloat, 32> OUT1 = aie::mul(Y_hi, il);
            aie::store_v(pO, OUT0.to_vector<bf16>());
            aie::store_v(pO + 64, OUT1.to_vector<bf16>());
        }
    }
}

} // namespace attn_core
