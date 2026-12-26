/// \file hipep_ple.hpp
/// \brief Layer 1 n-gram injection before the attention mixer.
#pragma once

#include "models/qwen4/adaptive/hipep_split.hpp"

#include <stdexcept>

namespace flm::qwen4::adaptive {

/// Load-time widening tiles. IndexKey is the half-size BF16 K projection of one
/// indexer; its Q projection is exactly two Projection tiles.
enum class PleTile { Projection, Taps, IndexKey };

/// Source bytes of one tile.
inline constexpr uint64_t widen_bytes(PleTile kind) {
    return kind == PleTile::Taps ? 65536 : kind == PleTile::IndexKey ? 524288 : 1048576;
}

/// Prepare once, not per token. Bind 32 key tiles and 8 value tiles in row
/// order, with at most 1 MiB of source live per projection tile. The taps
/// graph widens 4 adjacent F16 taps per channel, without a transpose.
inline auto lower_ple_prepare(PleTile kind) {
    if (kind != PleTile::Projection && kind != PleTile::Taps && kind != PleTile::IndexKey)
        throw std::invalid_argument("invalid Qwen4 PLE weight");
    const bool taps = kind == PleTile::Taps;
    auto src = detail::weight("tile", taps ? 4 : 2048, taps ? 8192 : kind == PleTile::IndexKey ? 128 : 256);
    src = detail::dense(src, taps ? 1 : 30, 2); // GGUF F16 or BF16
    auto out = detail::tensor("widened", src.ne[0], src.ne[1], 1, "HIPEP_WIDEN_F32", 0);
    out.exported = 1;
    out.flags |= 2;
    return std::array{src, out};
}

/// Both the start of the normalized plane and, in the next export, the
/// start of the new nine-row history. They belong to different allocations.
inline size_t ple_plane_bytes(int64_t rows) {
    if (rows < 1 || rows > 2048) throw std::invalid_argument("invalid Qwen4 PLE rows");
    return static_cast<size_t>(rows) * 8192 * sizeof(float);
}

/// Bind 16 decoded IQ4_NL rows of 128 values per token, in hash-head order.
/// The value is shared; the query and all three gamma vectors are per stream.
inline auto lower_ple_gate(int64_t rows) {
    ple_plane_bytes(rows);
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 11> g{};
    g[0] = detail::weight("ple_key", 2048, 8192);
    g[1] = tensor("ple_embedding", 2048, rows, 1);
    g[2] = tensor("flat_key", 8192, rows, 1, "MUL_MAT", 0, 1);
    g[3] = detail::reshape(g, "key", 2, 2048, 4, rows);
    g[4] = detail::weight("ple_value", 2048, 2048);
    g[5] = tensor("value", 2048, rows, 1, "MUL_MAT", 4, 1);
    g[6] = tensor("residual", 2048, 4, rows);
    g[7] = detail::weight("ple_norm_key", 2048, 4);
    g[8] = detail::weight("ple_norm_query", 2048, 4);
    g[9] = detail::weight("ple_norm_conv", 2048, 4);
    auto& out = g[10];
    out = tensor("gated_and_normalized", 2048, 4, rows, "HIPEP_ENGRAM_GATE", 3, 6, 5);
    out.src[3] = 7;
    out.src[4] = 8;
    out.src[5] = 9;
    out.op_params[0] = std::bit_cast<int32_t>(1e-6f);
    out.ne[3] = 2;
    out.exported = 1;
    out.flags |= 2;
    return g;
}

/// Only the normalized second plane enters the convolution. Retain its
/// last nine input rows, oldest first; the activated prefix is not history.
inline auto lower_ple_conv(int64_t rows) {
    ple_plane_bytes(rows);
    return std::array{detail::tensor("normalized", 8192, rows, 1),
                      detail::weight("ple_conv1d", 4, 8192),
                      detail::history("previous", 8192, 9, 1),
                      detail::causal_silu<3>("silu_and_history", rows, 0, 1, 2)};
}

/// Only the first plane of each export participates. A single flat extent
/// is sufficient for the two pointwise sums; preserve their grouping.
inline auto lower_ple_join(int64_t rows) {
    const auto n = static_cast<int64_t>(ple_plane_bytes(rows) / sizeof(float));
    using detail::tensor;
    auto out = tensor("updated", n, 1, 1, "ADD", 3, 2);
    out.exported = 1;
    out.flags |= 2;
    return std::array{tensor("gated", n, 1, 1), tensor("silu", n, 1, 1),
                      tensor("injection", n, 1, 1, "ADD", 0, 1), tensor("residual", n, 1, 1), out};
}

} // namespace flm::qwen4::adaptive
