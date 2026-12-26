/// \file hipep_indexer.hpp
/// \brief The learned sparse-attention indexer of one full-attention layer.
/// Keys: project, pool four raw keys, normalize, rotate at the pool's first
/// position. Query: project, score completed pools, keep 512, mask the tokens.
#pragma once

#include "models/qwen4/adaptive/execution.hpp"
#include "models/qwen4/adaptive/hipep_ir.hpp"

#include <bit>

namespace flm::qwen4::adaptive {

inline constexpr int index_width = 128, index_heads = 4;

/// Raw keys of one tile, written after the carried ones. Reads no state.
inline auto lower_index_keys(int64_t rows) {
    if (rows < 1 || rows > int64_t(TextPlans::max_rows)) throw std::invalid_argument("invalid Qwen4 index rows");
    std::array<hipep_backend_tensor_desc, 3> g{};
    g[0] = detail::weight("indexer.k_proj", 2048, index_width);
    g[1] = detail::tensor("x", 2048, rows, 1);
    g[2] = detail::tensor("raw_keys", index_width, rows, 1, "MUL_MAT", 0, 1);
    g[2].exported = 1;
    g[2].flags |= 2;
    return g;
}

/// Mean of each four raw keys in position order, then one RMS norm and the
/// rotation at the pool's first position: never average normalized or rotated
/// keys. The shape is one of a few fixed ones; a pool past the completed ones is
/// junk which the pool mask hides and a later tile rewrites.
inline auto lower_index_pools(int64_t pools = index_pools_per_tile(1)) {
    if (pools < 1 || pools > int64_t(index_pools_per_tile(TextPlans::max_rows)))
        throw std::invalid_argument("invalid Qwen4 index pools");
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 15> g{};
    // [key, member, pool]: HIP EP lowers a view only as a unit-step slice, so
    // every view stride has to be one of its source's strides.
    g[0] = tensor("staged_keys", index_width, 4, pools);
    for (int i = 0; i < 4; ++i) { // the i-th key of every pool
        auto& v = g[1 + i] = tensor("pool_member", index_width, pools, 1, "VIEW", 0);
        v.view_src = 0;
        v.view_offs = i * g[0].nb[1];
        v.nb[1] = g[0].nb[2];
        v.nb[2] = v.nb[3] = g[0].nb[3];
    }
    g[5] = tensor("sum2", index_width, pools, 1, "ADD", 1, 2);
    g[6] = tensor("sum3", index_width, pools, 1, "ADD", 5, 3);
    g[7] = tensor("sum4", index_width, pools, 1, "ADD", 6, 4);
    g[8] = tensor("mean", index_width, pools, 1, "SCALE", 7);
    g[8].op_params[0] = std::bit_cast<int32_t>(0.25f);
    g[9] = detail::reshape(g, "by_pool", 8, index_width, 1, pools);
    g[10] = tensor("pool_rms", index_width, 1, pools, "RMS_NORM", 9);
    g[10].op_params[0] = std::bit_cast<int32_t>(1e-6f);
    g[11] = detail::weight("indexer.k_norm", index_width, 1);
    g[12] = tensor("pool_norm", index_width, 1, pools, "MUL", 10, 11);
    g[13] = tensor("pool_positions", pools, 1, 1);
    g[13].type = 26; // I32
    g[14] = detail::text_rope("pools", 1, pools, 12, 13, index_width);
    g[14].exported = 1;
    g[14].flags |= 2;
    return g;
}

/// score(q, pool) = sum over 4 heads of max(0, q_h . pool) / sqrt(128), with the
/// pool mask added (-inf hides a pool not complete at that query). TOP_K keeps
/// 512 (the lower pool wins an exact tie). TOP_K_MASK drops -inf picks, expands
/// a pool to its four tokens, adds the incomplete tail and keeps them in place:
/// the result is the attention's additive mask, in chronological key order.
inline auto lower_index_select(int64_t rows, int64_t capacity) {
    if (rows < 1 || rows > int64_t(TextPlans::max_rows) || !needs_indexer(capacity) || !valid_context(capacity))
        throw std::invalid_argument("invalid Qwen4 index selection");
    using detail::reshape;
    using detail::tensor;
    const auto pools = capacity / 4;
    std::array<hipep_backend_tensor_desc, 18> g{};
    g[0] = detail::weight("indexer.q_proj", 2048, index_heads * index_width);
    g[1] = tensor("x", 2048, rows, 1);
    g[2] = tensor("query", index_heads * index_width, rows, 1, "MUL_MAT", 0, 1);
    g[3] = reshape(g, "query_heads", 2, index_width, index_heads, rows);
    g[4] = tensor("query_rms", index_width, index_heads, rows, "RMS_NORM", 3);
    g[4].op_params[0] = std::bit_cast<int32_t>(1e-6f);
    g[5] = detail::weight("indexer.q_norm", index_width, 1);
    g[6] = tensor("query_norm", index_width, index_heads, rows, "MUL", 4, 5);
    g[7] = tensor("positions", rows, 1, 1);
    g[7].type = 26; // I32
    g[8] = detail::text_rope("rotated_query", index_heads, rows, 6, 7, index_width);
    g[9] = tensor("pools", index_width, 1, pools);
    g[10] = tensor("head_scales", index_heads, rows, 1);
    g[11] = detail::dense(tensor("visible_pools", pools, rows, 1), 1, 2);
    g[12] = tensor("scores", pools, rows, 1, "LIGHTNING_INDEXER", 8, 9, 10);
    g[12].src[3] = 11;
    g[13] = tensor("picks", detail::kept_pools, rows, 1, "TOP_K", 12);
    g[13].type = 26; // I32
    // All zeros: causality comes from the pool mask and the tail, not from here.
    g[14] = detail::dense(tensor("unhidden", capacity, 1, 1), 1, 2);
    g[15] = tensor("pool_tokens", 4, pools, 1);
    g[15].type = 26; // I32
    g[16] = tensor("tail", 3, rows, 1);
    g[16].type = 26; // I32
    g[17] = detail::dense(tensor("selected_mask", capacity, rows, 1, "TOP_K_MASK", 14, 13, 12), 1, 2);
    g[17].src[3] = 15;
    g[17].src[4] = 16;
    g[17].exported = 1;
    g[17].flags |= 2;
    return g;
}

} // namespace flm::qwen4::adaptive
