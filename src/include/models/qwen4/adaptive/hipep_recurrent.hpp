/// \file hipep_recurrent.hpp
/// \brief Recurrent regions of the Qwen4 text decoder.
#pragma once

#include "models/qwen4/adaptive/hipep_split.hpp"

#include <stdexcept>

namespace flm::qwen4::adaptive {

/// Byte offset of this chunk's single terminal [32,128,128] state in
/// the exported buffer. Never count tokens from earlier chunks here.
inline size_t gdn_state_offset(int64_t rows) {
    if (rows < 1 || rows > 2048) throw std::invalid_argument("invalid Qwen4 GDN rows");
    return static_cast<size_t>(rows) * 4096 * sizeof(float);
}

/// One sequence. Q and K have already had L2 normalization; supply
/// ssm_a * softplus(alpha + dt_bias) and sigmoid(beta), not raw logits.
/// Preserve tiled V order: value head h reads Q/K head h % 16.
inline auto lower_gdn(int64_t rows) {
    using detail::tensor;
    const auto token_bytes = gdn_state_offset(rows);
    std::array<hipep_backend_tensor_desc, 7> g{};
    g[0] = tensor("query", 128, 16, rows);
    g[1] = tensor("key", 128, 16, rows);
    g[2] = tensor("value", 128, 32, rows);
    g[3] = tensor("log_decay", 1, 32, rows);
    g[4] = tensor("beta", 1, 32, rows);
    g[5] = tensor("previous", 128, 128, 32);
    g[5].role = HIPEP_BACKEND_ROLE_KV_CACHE;
    g[5].flags = 0;
    // No donation: keep the prior state live until the step succeeds.
    auto& result = g[6];
    result = tensor("attention_and_state", 4096, rows + 128, 1, "GATED_DELTA_NET", 0, 1, 2);
    result.src[3] = 3;
    result.src[4] = 4;
    result.src[5] = 5;
    result.exported = 1;
    result.flags |= 2;
    if (token_bytes + g[5].nb[3] != result.nb[3]) throw std::logic_error("invalid GDN state layout");
    return g;
}

} // namespace flm::qwen4::adaptive
