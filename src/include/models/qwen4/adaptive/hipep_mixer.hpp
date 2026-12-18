/// \file hipep_mixer.hpp
/// \brief Four-stream Qwen4 hyper-connections and last-token readout.
#pragma once

#include "models/qwen4/adaptive/hipep_split.hpp"
#include "models/qwen4/adaptive/vocabulary.hpp"

#include <stdexcept>

namespace flm::qwen4::adaptive {
namespace detail {

/// The head has no injection channels and uses Q8_0 instead of Q6_K for up.
template<bool Head>
inline auto mixer(int64_t rows) {
    constexpr int rank = 256;
    constexpr int channels_out = Head ? rank : rank + 4;
    std::array<hipep_backend_tensor_desc, Head ? 17 : 18> g{};
    g[0] = tensor("residual", 2048, 4, rows);
    g[1] = tensor("stream_rms", 2048, 4, rows, "RMS_NORM", 0);
    g[1].op_params[0] = std::bit_cast<int32_t>(1e-6f);
    // Normalize each stream separately. The packed gamma already includes +1.
    g[2] = weight("hc_norm", 2048, 4);
    g[3] = tensor("normalized", 2048, 4, rows, "MUL", 1, 2);
    g[4] = reshape(g, "flat", 3, 8192, rows, 1);
    g[5] = packed_weight<8>(Head ? "hc_down" : "hc_down_inject", 8192, channels_out);
    g[6] = tensor("projected", channels_out, rows, 1, "MUL_MAT", 5, 4);
    g[7] = reshape(g, "one_stream", 6, channels_out, 1, rows);
    g[8] = tensor("scaled", channels_out, 1, rows, "SCALE", 7);
    g[8].op_params[0] = std::bit_cast<int32_t>(0.25f);
    // Slice *after* SiLU. Feeding a strided view to both operands would
    // materialize it twice. Injection still takes the pre-SiLU tail of 8.
    g[9] = gated_sum("silu", channels_out, rows, 8, 8, 1.0f);
    g[10] = channels(g, "low_rank", 9, rank, 0);
    g[11] = packed_weight<Head ? 8 : 14>("hc_up", rank, 8192);
    g[12] = tensor("gate", 8192, rows, 1, "MUL_MAT", 11, 10);
    g[13] = reshape(g, "by_stream", 12, 2048, 4, rows);
    g[14] = gated_sum("mixed", 2048, rows, 3, 13, 0.25f);
    return g;
}

} // namespace detail

/// Before attention or FFN. Bind a read-only all-ones input (4 floats per
/// token); the second output is already 2*sigmoid(inject/4), not raw logits.
inline auto lower_hc_mix(int64_t rows) {
    if (rows < 1 || rows > 2048) throw std::invalid_argument("invalid Qwen4 mixer rows");
    auto g = detail::mixer<false>(rows);
    g[15] = detail::channels(g, "inject", 8, 4, 256);
    g[16] = detail::tensor("ones", 4, 1, rows);
    g[17] = detail::gated_sum("post", 4, rows, 16, 15, 2.0f);
    for (int i : {14, 17}) {
        g[i].exported = 1;
        g[i].flags |= 2;
    }
    return g;
}

/// Out of place: residual[t,c,d] + block[t,d] * post[t,c].
inline auto lower_hc_combine(int64_t rows) {
    if (rows < 1 || rows > 2048) throw std::invalid_argument("invalid Qwen4 combine rows");
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 4> g{};
    g[0] = tensor("block", 2048, rows, 1);
    g[1] = tensor("residual", 2048, 4, rows);
    g[2] = tensor("post", 4, rows, 1);
    g[3] = tensor("updated", 2048, 4, rows, "DSV4_HC_POST", 0, 1, 2);
    g[3].exported = 1;
    g[3].flags |= 2;
    return g;
}

/// Only the last consumed token feeds the head, including during prefill.
inline auto lower_output_head() {
    auto g = detail::mixer<true>(1);
    g[15] = detail::packed_weight<13>("output", 2048, kStoredRows);
    g[16] = detail::tensor("logits", kStoredRows, 1, 1, "MUL_MAT", 15, 14);
    g[16].exported = 1;
    g[16].flags |= 2;
    return g;
}

} // namespace flm::qwen4::adaptive
