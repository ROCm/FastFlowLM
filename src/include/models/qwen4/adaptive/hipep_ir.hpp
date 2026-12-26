/// \file hipep_ir.hpp
/// \brief Lower FLM's Qwen4 regions to HIP EP metadata without opening HIP.
#pragma once

#include "models/qwen4/adaptive/attention.hpp"
#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "models/qwen4/adaptive/routed_ir.hpp"
#include "models/qwen4/adaptive/hipep_split.hpp"

namespace flm::qwen4::adaptive {

namespace detail {
inline auto softmax(const char* name, int64_t width, int64_t rows, int source) {
    auto t = tensor(name, width, rows, 1, "SOFT_MAX", source);
    t.op_params[0] = std::bit_cast<int32_t>(1.0f);
    return t;
}

inline auto text_rope(const char* name, int64_t heads, int64_t rows, int source, int positions,
                      int64_t width = 256) {
    auto t = tensor(name, width, heads, rows, "ROPE", source, positions);
    t.op_params[1] = 64; // rotate pairs (i, i + 32); leave the other 192 features alone
    t.op_params[2] = 2;  // NEOX
    t.op_params[4] = 1048576; // original model context, not the admitted window
    t.op_params[5] = std::bit_cast<int32_t>(1e7f);
    t.op_params[6] = t.op_params[8] = std::bit_cast<int32_t>(1.0f);
    return t;
}
} // namespace detail

/// Bind one tile's packed rows as one table of fixed size, so that tiles of any
/// width share dynamic code. Each token writes [4,2048] into its first mixer
/// input; PLE writes [16,128] into its separate gate input.
inline auto lower_iq4_tile(int64_t width, int64_t table_rows, int64_t rows) {
    if ((width != 2048 && width != 128) || table_rows < 1 || rows < 1)
        throw std::invalid_argument("invalid Qwen4 IQ4_NL table");
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 3> graph{};
    auto& table = graph[0];
    table = detail::weight("iq4_nl_table", width, table_rows);
    table.type = 20; // IQ4_NL
    table.nb[0] = 18;
    table.nb[1] = width / 32 * 18;
    table.nb[2] = table.nb[3] = table.nb[1] * table_rows;
    graph[1] = tensor("row_ids", rows, 1, 1);
    graph[1].type = 26; // I32
    graph[2] = tensor("values", width, rows, 1, "GET_ROWS", 0, 1);
    graph[2].exported = 1;
    graph[2].flags |= 2;
    return graph;
}

/// From the normalized attention input to the projected, gated result (no
/// residual). The caller owns two distinct, initially zeroed F16 caches of
/// `capacity` rows and the additive mask: dense causal within 2K, the
/// indexer's kept pools and tail past it.
inline auto lower_attention(int64_t rows, int64_t capacity = attention_capacity) {
    if (rows <= 0 || rows > attention_capacity || capacity < attention_capacity ||
        capacity > static_cast<int64_t>(indexed_capacity_limit))
        throw std::invalid_argument("invalid Qwen4 attention rows");
    using detail::reshape;
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 39> g{};
    constexpr auto epsilon = std::bit_cast<int32_t>(1e-6f);
    // The packed projection holds [Q_h, gate_h] per head, not all Q first.
    g[0] = detail::packed_weight<8>("attn_q", 2048, 8192);
    g[1] = tensor("x", 2048, rows, 1);
    g[2] = tensor("q_gate", 8192, rows, 1, "MUL_MAT", 0, 1);
    g[3] = reshape(g, "by_head", 2, 512, 16, rows);
    g[4] = detail::channels(g, "query", 3, 256, 0);
    g[5] = tensor("query_rms", 256, 16, rows, "RMS_NORM", 4);
    g[5].op_params[0] = epsilon;
    g[6] = detail::weight("attn_q_norm", 256, 1);
    g[7] = tensor("query_norm", 256, 16, rows, "MUL", 5, 6);
    g[8] = tensor("positions", rows, 1, 1);
    g[8].type = 26; // I32
    g[9] = detail::text_rope("rotated_q", 16, rows, 7, 8);
    g[10] = detail::packed_weight<8>("attn_k", 2048, 512);
    g[11] = tensor("key", 512, rows, 1, "MUL_MAT", 10, 1);
    g[12] = reshape(g, "key_heads", 11, 256, 2, rows);
    g[13] = tensor("key_rms", 256, 2, rows, "RMS_NORM", 12);
    g[13].op_params[0] = epsilon;
    g[14] = detail::weight("attn_k_norm", 256, 1);
    g[15] = tensor("key_norm", 256, 2, rows, "MUL", 13, 14);
    g[16] = detail::text_rope("rotated_k", 2, rows, 15, 8);
    g[17] = reshape(g, "key_rows", 16, 512, rows, 1);
    g[18] = detail::dense(tensor("cache_rows", rows, 1, 1), 27, 8); // I64
    const auto write = [&](int cache, const char* name, int updates) {
        auto& storage = g[cache];
        storage = detail::dense(tensor(name, 512, capacity, 1), 1, 2);
        storage.role = HIPEP_BACKEND_ROLE_KV_CACHE;
        storage.flags = 0;
        auto& result = g[cache + 1];
        result = detail::dense(tensor("written", 512, capacity, 1, "SET_ROWS", updates, 18, cache), 1, 2);
        result.view_src = cache;
        // EP stages an unexported result aside before considering donation.
        result.exported = 1;
        result.flags |= 2;
    };
    write(19, "cache_k", 17);
    g[21] = detail::packed_weight<8>("attn_v", 2048, 512);
    g[22] = tensor("value_rows", 512, rows, 1, "MUL_MAT", 21, 1);
    write(23, "cache_v", 22);
    g[25] = reshape(g, "updated_k", 20, 256, 2, capacity);
    g[26] = reshape(g, "updated_v", 24, 256, 2, capacity);

    const auto permute = [&](const char* name, int src) {
        const auto& from = g[src];
        auto t = tensor(name, from.ne[0], from.ne[2], from.ne[1], "PERMUTE", src);
        t.type = from.type;
        t.view_src = from.view_src < 0 ? src : from.view_src;
        constexpr int axes[]{0, 2, 1, 3};
        for (int i = 0; i < 4; ++i) {
            t.op_params[i] = axes[i];
            t.nb[i] = from.nb[axes[i]];
        }
        return t;
    };
    g[27] = permute("q", 9);
    g[28] = permute("k", 25);
    g[29] = permute("v", 26);
    g[30] = detail::dense(tensor("causal_mask", capacity, rows, 1), 1, 2);
    g[31] = tensor("attended", 256, 16, rows, "FLASH_ATTN_EXT", 27, 28, 29);
    g[31].src[3] = 30;
    g[31].op_params[0] = std::bit_cast<int32_t>(1.0f / 16);
    g[31].op_params[3] = 10; // request F32 precision

    // Keep tokens separate from heads for shape inference. A strided view
    // cannot be reshaped directly: SCALE(1,0) requests a dense value. EP
    // folds the arithmetic and retains the pitched gate extraction.
    g[32] = reshape(g, "head_values", 31, 4096, 1, rows);
    g[33] = detail::channels(g, "gate", 3, 256, 256);
    g[34] = tensor("dense_gate", 256, 16, rows, "SCALE", 33);
    g[34].op_params[0] = std::bit_cast<int32_t>(1.0f);
    g[35] = reshape(g, "head_gates", 34, 4096, 1, rows);
    // A feature-gated reduction of one stream is x * sigmoid(g), not SwiGLU.
    g[36] = detail::gated_sum("gated", 4096, rows, 32, 35, 1.0f);
    g[37] = detail::packed_weight<8>("attn_output", 4096, 2048);
    g[38] = tensor("attention", 2048, rows, 1, "MUL_MAT", 37, 36);
    g[38].exported = 1;
    g[38].flags |= 2;
    return g;
}

/// Cut at the nonresident routing decision. Export the same indices used to
/// gather the probabilities, not the entire 256-way distribution. The pinned
/// lowering selects largest first; the consumer must preserve that order.
inline auto lower_router(int64_t rows) {
    if (rows <= 0 || rows > 2048) throw std::invalid_argument("invalid Qwen4 router rows");
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 10> graph{};
    graph[0] = detail::weight("router", 2048, 256);
    graph[1] = tensor("x", 2048, rows, 1);
    graph[2] = tensor("logits", 256, rows, 1, "MUL_MAT", 0, 1);
    graph[3] = detail::softmax("probabilities", 256, rows, 2);
    graph[4] = tensor("expert_ids", 8, rows, 1, "TOP_K", 3);
    graph[4].type = 26; // I32
    graph[5] = tensor("by_token", 1, 256, rows, "RESHAPE", 3);
    graph[5].view_src = 3;
    graph[6] = tensor("selected", 1, 8, rows, "GET_ROWS", 5, 4);
    graph[7] = tensor("by_expert", 8, rows, 1, "RESHAPE", 6);
    graph[7].view_src = 6;
    graph[8] = tensor("selected_sum", 1, rows, 1, "SUM_ROWS", 7);
    graph[9] = tensor("coefficients", 8, rows, 1, "DIV", 7, 8);
    for (const auto i : {4, 9}) {
        graph[i].exported = 1;
        graph[i].flags |= 2;
    }
    return graph;
}

/// Compute R + sigmoid(w.x) * down(SwiGLU(gate(x), up(x))). No residual
/// here. R and x are the ordered routed sum and the original FFN input.
inline auto lower_shared_join(int64_t rows) {
    if (rows <= 0 || rows > 2048) throw std::invalid_argument("invalid Qwen4 shared rows");
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 16> graph{};
    graph[0] = detail::packed_weight<13>("shared_gate", 2048, 512);
    graph[1] = tensor("x", 2048, rows, 1);
    graph[2] = tensor("gate_product", 512, rows, 1, "MUL_MAT", 0, 1);
    graph[3] = detail::packed_weight<13>("shared_up", 2048, 512);
    graph[4] = tensor("up_product", 512, rows, 1, "MUL_MAT", 3, 1);
    graph[5] = tensor("hidden", 512, rows, 1, "GLU", 2, 4);
    graph[5].op_params[0] = 2; // unswapped SwiGLU
    graph[6] = detail::packed_weight<13>("shared_down", 512, 2048);
    graph[7] = tensor("shared", 2048, rows, 1, "MUL_MAT", 6, 5);
    graph[8] = detail::weight("shared_gate_inp", 2048, 1);
    graph[9] = tensor("gate_logit", 1, rows, 1, "MUL_MAT", 8, 1);
    // The split ABI lacks a unary sigmoid. softmax([s, 0])[0] gives
    // sigmoid(s) without dividing by s or reading a gate back to the CPU.
    graph[10] = tensor("gate_pair", 2, rows, 1, "PAD", 9);
    graph[10].op_params[1] = 1; // one zero after s, never before
    graph[11] = detail::softmax("gate_probs", 2, rows, 10);
    graph[12] = detail::channels(graph, "gate_value", 11, 1, 0);
    graph[13] = tensor("gated_shared", 2048, rows, 1, "MUL", 7, 12);
    graph[14] = tensor("routed_sum", 2048, rows, 1);
    graph[15] = tensor("ffn", 2048, rows, 1, "ADD", 14, 13);
    graph[15].exported = 1;
    graph[15].flags |= 2;
    return graph;
}

/// A split computes R only, not the shared expert, its scalar gate or the residual.
/// Number leaves at first use, sources before consumers, as required by HIP EP.
namespace detail {
inline auto routed_graph(const Weights& weights, int slots, int64_t rows) {
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 26> graph{};
    auto weight = [&](const char* name, size_t projection) {
        const auto& w = weights[projection];
        auto t = tensor(name, w.ne[0], w.ne[1], slots);
        t.flags = 0;
        t.role = HIPEP_BACKEND_ROLE_WEIGHT;
        t.type = w.type;
        t.nb[2] = w.bytes / kExpertsPerLayer; // one packed expert
        t.nb[1] = t.nb[2] / w.ne[1];
        t.nb[0] = t.nb[1] / (w.ne[0] / 256); // one IQ block, not one scalar
        t.nb[3] = t.nb[2] * slots;
        return t;
    };

    graph[0] = weight("gate", 0);
    graph[1] = tensor("x", 2048, 1, rows);
    graph[2] = tensor("slot_ids", 8, rows, 1);
    graph[2].type = 26; // I32
    graph[3] = tensor("gate_product", 512, 8, rows, "MUL_MAT_ID", 0, 1, 2);
    graph[4] = weight("up", 1);
    graph[5] = tensor("up_product", 512, 8, rows, "MUL_MAT_ID", 4, 1, 2);
    graph[6] = tensor("hidden", 512, 8, rows, "GLU", 3, 5);
    graph[6].op_params[0] = 2; // unswapped SwiGLU
    graph[7] = weight("down", 2);
    graph[8] = tensor("down_product", 2048, 8, rows, "MUL_MAT_ID", 7, 6, 2);
    graph[9] = tensor("coefficients", 1, 8, rows);
    graph[10] = tensor("weighted", 2048, 8, rows, "MUL", 8, 9);

    // A route slice retains the full token stride. Left-associate in router
    // order, not slot order, even when the compiler does not fuse the sum.
    for (int route = 0; route < 8; ++route) {
        auto& t = graph[11 + route];
        t = tensor("route", 2048, rows, 1, "VIEW", 10);
        t.view_src = 10;
        t.view_offs = route * graph[10].nb[1];
        t.nb[1] = graph[10].nb[2];
        t.nb[2] = t.nb[3] = graph[10].nb[3];
    }
    int sum = 11;
    for (int i = 1; i < 8; ++i) {
        graph[18 + i] = tensor("routed_sum", 2048, rows, 1, "ADD", sum, 11 + i);
        sum = 18 + i;
    }
    graph.back().exported = 1;
    graph.back().flags |= 2; // OUTPUT
    return graph;
}
} // namespace detail

inline auto lower_routed(const RoutedRegion& region) {
    return detail::routed_graph(region.weights(), region.slots(), static_cast<int64_t>(region.ids().size() / 8));
}

/// Prepare a code shape before any router decision. Never specialize by expert ID.
inline auto lower_routed(Layout layout, int layer, int64_t rows) {
    if (rows <= 0 || rows > 2048) throw std::invalid_argument("invalid Qwen4 routed rows");
    const auto weights = routed_weights(layer);
    return detail::routed_graph(weights, RoutedPlanes(layout, layer, weights).slots, rows);
}

} // namespace flm::qwen4::adaptive
