// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
/// \file cpu_ref.hpp
/// \brief The CPU side of the aie4 Qwen3.6 engine: every op the NPU runs,
///        with the kernels' numerics (bf16 rounding points, the dequant's own
///        rounding), plus the parts that stay on the CPU (router, prefill's
///        alpha/beta, lm_head). The NPU path is checked against these.
/// \note Activations are raw bf16 bits (uint16_t) throughout.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace cpux {

// -- bf16 ------------------------------------------------------------------------
inline float from_bf16(uint16_t bf16) {
    uint32_t bits = (uint32_t)bf16 << 16;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}
/// round to nearest even; NaN stays NaN
inline uint16_t to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x40);
    bits += 0x7fffu + ((bits >> 16) & 1);
    return (uint16_t)(bits >> 16);
}
inline float round_to_bf16(float value) { return from_bf16(to_bf16(value)); }
inline bool finite_f32(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return (bits & 0x7f800000u) != 0x7f800000u;
}

/// Test data: put(i, v) for i < n, v ~ N(0, 1). OpenMP over 64 Ki blocks, one generator per block:
/// the values depend on (n, seed) only, not on the thread count.
template <class Put> void normal_fill(size_t n, uint64_t seed, Put put) {
    const int64_t blocks = (int64_t)((n + 65535) >> 16);
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < blocks; ++b) {
        std::mt19937_64 gen(seed * 0x9E3779B97F4A7C15ull + (uint64_t)b);
        std::normal_distribution<float> nd(0, 1);
        const size_t end = std::min(n, ((size_t)b + 1) << 16);
        for (size_t i = (size_t)b << 16; i < end; ++i) put(i, nd(gen));
    }
}

// -- projections -------------------------------------------------------------------
/// One kernel pair (two q4 row blocks, one K chunk) -> w[64 n][256 k], the
/// dequant kernel's rounding: a = bf16(S s), c = bf16(M m), w = bf16((128+q) a + (c - 128 a)).
void dequant_pair(const uint8_t *pair, float *weights);

/// y[L][rows] = bf16(x[L][K] W^T), W in Q4_K chunks ([rows/64][K/256]), with
/// dequant_mm's rounding.
void q4_matmul(const uint8_t *weights, int rows, int K, const uint16_t *x, int L, uint16_t *y);
/// y[rows] = W x for W in decode's Q4_K chunks ([rows/64][K/256],
/// q4k_params::dequant), fp64 sums.
void q4k_mvm(const uint8_t *weights, int rows, int K, const uint16_t *x, uint16_t *y);

/// One expert FFN (moe kernel numerics) over `rows` rows of x [rows][2048], the expert as
/// its 192 Q4_K chunks; y[rows][2048] =
/// bf16(bf16(down(h)) * row_scales[r]), h = bf16(bf16(silu(gate)) up).
void expert_ffn(const uint8_t *stream, const uint16_t *x, int rows, const float *row_scales, uint16_t *y);

/// x[L][K] (bf16) times w[K][N] (f32, k-major) -> y[L][N] fp32
void matmul_kn(const uint16_t *x, const float *weights, int L, int K, int N, float *y);

// -- norms -----------------------------------------------------------------------
/// h = bf16(x + residual_in) (residual_in may be null: h = x); y = bf16(h * norm_weight / rms(h)).
/// h may be null.
void rms_add(const uint16_t *x, const uint16_t *residual_in, const uint16_t *norm_weight, int L, uint16_t *y,
             uint16_t *h);

/// y = bf16(rmsnorm_128(o) norm_weight silu(z)) per 128-wide v head. o, z, y: [L][4096]
void gated_norm(const uint16_t *o, const uint16_t *z, const uint16_t *norm_weight, int L, uint16_t *y);

// -- linear attention ---------------------------------------------------------------
/// y = bf16(silu(conv)) over [state; x] (state: 3 rows, updated in place).
void conv1d_silu(const uint16_t *x, const uint16_t *conv_weights, int L, uint16_t *state, uint16_t *y);

/// alpha[L][32] = bf16(x W_alpha), beta likewise, W [2048 k][32] bf16 (q4nx's
/// ssm_alpha_proj, ssm_beta_proj): fp32 sums in k order, as the gdn core.
void alpha_beta(const uint16_t *x, const uint16_t *alpha_w, const uint16_t *beta_w, int L, float *alpha, float *beta);

/// per token and v head: decay, beta, 1/decay (gdn pack_ab semantics) -> ab[L][32][3]
void decay_beta(const float *alpha, const float *beta, const float *A, const float *dt_bias, int L, float *ab);

/// The gated delta rule, the core's arithmetic (gdn_ref kernel = true): q, k
/// L2-normed and rounded to bf16, q scaled by bf16(1/sqrt(128)); fp32 state
/// S[32][128][128] in place; o[L][4096] bf16. `scaled` holds the decay as a
/// per-call scale (prefill dispatches do; decode does not).
void gdn_recurrence(const uint16_t *qkv, const float *ab, int L, bool scaled, float *S, uint16_t *o);

// -- full attention -------------------------------------------------------------------
/// qkv rows [L][9216] -> q [L][16][256] and k [L][2][256], RMSNorm (weights as
/// stored) then rotate-half rope on dims 0..63 at positions pos[l].
void qk_norm_rope(const uint16_t *qkv, const uint16_t *q_norm, const uint16_t *k_norm, const int *pos, int L,
                  uint16_t *q, uint16_t *k);

/// out[L][16][256] = softmax(q k^T / 16, causal) v * sigmoid(gate); token t is at
/// cache row offset + t. gate rows have stride gate_row_stride. k, v caches [rows][512].
void attention(const uint16_t *q, const uint16_t *gate, int gate_row_stride, const uint16_t *k_cache,
               const uint16_t *v_cache, int L, int offset, uint16_t *out);

// -- MoE routing ----------------------------------------------------------------------
struct routing {
    std::vector<int> ids;       // [L][8]
    std::vector<float> weight;  // [L][8], bf16 values
    std::vector<float> shared;  // [L], sigmoid(shared_expert_gate . x), bf16 value
};
routing route(const uint16_t *x, int L, const float *router, const float *shared_expert_gate);

}  // namespace cpux
