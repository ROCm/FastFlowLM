/// \file hipep_recurrent.hpp
/// \brief Recurrent regions of the Qwen4 text decoder.
#pragma once

#include "models/qwen4/adaptive/hipep_split.hpp"

#include <numbers>
#include <stdexcept>

namespace flm::qwen4::adaptive {

/// QKV and Z are consecutive complete row ranges of the same Q4_K matrix.
/// Bind them directly; do not re-pack or transpose the V or Z heads.
inline constexpr size_t gdn_z_offset = 8192 * (2048 / 256) * 144;

/// Shared read-only gamma. RMS(x, eps / D) / sqrt(D) is the required L2
/// normalization, with epsilon inside the square root. D = 128.
inline constexpr auto gdn_l2_scale = [] {
    std::array<float, 128> gamma{};
    gamma.fill(std::numbers::sqrt2_v<float> / 16);
    return gamma;
}();

namespace detail {
inline void check_gdn_rows(int64_t rows) {
    if (rows < 1 || rows > 2048) throw std::invalid_argument("invalid Qwen4 GDN rows");
}

inline auto history(const char* name, int width, int height, int heads) {
    auto t = tensor(name, width, height, heads);
    t.role = HIPEP_BACKEND_ROLE_KV_CACHE;
    t.flags = 0;
    return t;
}

inline auto delta(int64_t rows, int q, int k, int v, int decay, int beta, int previous) {
    // No donation: keep the prior state live until the step succeeds.
    auto result = tensor("attention_and_state", 4096, rows + 128, 1, "GATED_DELTA_NET", q, k, v);
    result.src[3] = decay;
    result.src[4] = beta;
    result.src[5] = previous;
    result.exported = 1;
    result.flags |= 2;
    return result;
}
} // namespace detail

/// Offsets in the two separate exported buffers. The suffixes are raw
/// convolution history and one terminal [32,128,128] delta state respectively.
inline size_t gdn_conv_state_offset(int64_t rows) {
    detail::check_gdn_rows(rows);
    return static_cast<size_t>(rows) * 8192 * sizeof(float);
}

inline size_t gdn_state_offset(int64_t rows) {
    detail::check_gdn_rows(rows);
    return static_cast<size_t>(rows) * 4096 * sizeof(float);
}

/// Isolated recurrence for qualification: normalized Q/K, log decay and
/// sigmoid beta. The block below uses the same node with these computed.
inline auto lower_gdn(int64_t rows) {
    detail::check_gdn_rows(rows);
    using detail::tensor;
    return std::array{tensor("query", 128, 16, rows), tensor("key", 128, 16, rows),
                      tensor("value", 128, 32, rows), tensor("log_decay", 1, 32, rows),
                      tensor("beta", 1, 32, rows), detail::history("previous", 128, 128, 32),
                      detail::delta(rows, 0, 1, 2, 3, 4, 5)};
}

/// Input is the mixed activation. Tap 3 reads the current raw projection;
/// only the first T output rows receive SiLU. History is oldest first.
inline auto lower_gdn_conv(int64_t rows) {
    detail::check_gdn_rows(rows);
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 6> g{};
    g[0] = detail::packed_weight<12>("attn_qkv", 2048, 8192);
    g[1] = tensor("x", 2048, rows, 1);
    g[2] = tensor("qkv", 8192, rows, 1, "MUL_MAT", 0, 1);
    g[3] = detail::weight("ssm_conv1d", 4, 8192);
    g[4] = detail::history("prior_qkv", 8192, 3, 1);
    g[5] = tensor("conv_and_history", 8192, rows + 3, 1, "HIPEP_CAUSAL_CONV_SILU", 2, 3, 4);
    g[5].op_params[0] = 1; // dilation
    g[5].exported = 1;
    g[5].flags |= 2;
    return g;
}

/// Bind only the T activated rows, not the three history rows. Keep the
/// native tiled value order: head h reads Q/K head h % 16.
inline auto lower_gdn_update(int64_t rows) {
    detail::check_gdn_rows(rows);
    using detail::tensor;
    using detail::reshape;
    std::array<hipep_backend_tensor_desc, 33> g{};
    g[0] = tensor("conv", 8192, rows, 1);
    // Materialize each pitched slice once before a dense reshape.
    const auto slice = [&](int i, const char* name, int src, int start, int width, int heads) {
        g[i] = detail::channels(g, name, src, width, start);
        g[i + 1] = tensor("dense", width, rows, 1, "SCALE", i);
        g[i + 1].op_params[0] = std::bit_cast<int32_t>(1.0f);
        g[i + 2] = reshape(g, "heads", i + 1, width / heads, heads, rows);
    };
    slice(1, "q", 0, 0, 2048, 16);
    g[4] = tensor("q_rms", 128, 16, rows, "RMS_NORM", 3);
    g[4].op_params[0] = std::bit_cast<int32_t>(1e-6f / 128);
    g[5] = detail::weight("gdn_l2_scale", 128, 1);
    g[6] = tensor("query", 128, 16, rows, "MUL", 4, 5);
    slice(7, "k", 0, 2048, 2048, 16);
    g[10] = tensor("k_rms", 128, 16, rows, "RMS_NORM", 9);
    g[10].op_params[0] = g[4].op_params[0];
    g[11] = tensor("key", 128, 16, rows, "MUL", 10, 5);
    slice(12, "v", 0, 4096, 4096, 32);

    g[15] = detail::packed_weight<8>("ssm_beta_alpha", 2048, 64);
    g[16] = tensor("x", 2048, rows, 1);
    g[17] = tensor("beta_alpha", 64, rows, 1, "MUL_MAT", 15, 16);
    slice(18, "beta_logits", 17, 0, 32, 1);
    g[21] = tensor("ones", 32, 1, rows);
    g[22] = detail::gated_sum("sigmoid_beta", 32, rows, 21, 20, 1.0f);
    g[23] = reshape(g, "beta", 22, 1, 32, rows);
    g[24] = detail::channels(g, "alpha", 17, 32, 32);
    g[25] = detail::weight("ssm_dt_bias", 32, 1);
    g[26] = tensor("biased_alpha", 32, rows, 1, "ADD", 24, 25);
    g[27] = tensor("dt", 32, rows, 1, "HIPEP_SOFTPLUS", 26);
    // The stored multiplier is already transformed; do not apply -exp again.
    g[28] = detail::weight("ssm_a", 32, 1);
    g[29] = tensor("decay", 32, rows, 1, "MUL", 27, 28);
    g[30] = reshape(g, "log_decay", 29, 1, 32, rows);
    g[31] = detail::history("previous", 128, 128, 32);
    g[32] = detail::delta(rows, 6, 11, 14, 30, 23, 31);
    return g;
}

/// Bind the original mixed input, the last 4096 Q4_K rows at gdn_z_offset
/// and the prefix of the recurrence result. Gate with sigmoid(Z), not SiLU.
inline auto lower_gdn_output(int64_t rows) {
    detail::check_gdn_rows(rows);
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 12> g{};
    g[0] = detail::packed_weight<12>("attn_z", 2048, 4096);
    g[1] = tensor("x", 2048, rows, 1);
    g[2] = tensor("z", 4096, rows, 1, "MUL_MAT", 0, 1);
    g[3] = detail::reshape(g, "gate", 2, 4096, 1, rows);
    g[4] = tensor("attended", 128, 32, rows);
    g[5] = tensor("rms", 128, 32, rows, "RMS_NORM", 4);
    g[5].op_params[0] = std::bit_cast<int32_t>(1e-6f);
    g[6] = detail::weight("ssm_norm", 128, 1);
    g[7] = tensor("normalized", 128, 32, rows, "MUL", 5, 6);
    g[8] = detail::reshape(g, "features", 7, 4096, 1, rows);
    g[9] = detail::gated_sum("gated", 4096, rows, 8, 3, 1.0f);
    g[10] = detail::packed_weight<14>("ssm_out", 4096, 2048);
    g[11] = tensor("output", 2048, rows, 1, "MUL_MAT", 10, 9);
    g[11].exported = 1;
    g[11].flags |= 2;
    return g;
}

} // namespace flm::qwen4::adaptive
