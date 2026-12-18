/// \file hipep_ir.hpp
/// \brief Lower FLM's selected rows and routed region to HIP EP metadata without opening HIP.
#pragma once

#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "models/qwen4/adaptive/routed_ir.hpp"
#include <hipep_backend.h>

#include <algorithm>
#include <bit>
#include <iterator>

namespace flm::qwen4::adaptive {

static_assert(HIPEP_BACKEND_ABI_VERSION == 6, "recheck HIP EP split ABI and operator parameters");

namespace detail {
inline hipep_backend_tensor_desc tensor(const char* name, int64_t x, int64_t y, int64_t z,
                                        const char* op = nullptr, int a = -1, int b = -1, int c = -1) {
    hipep_backend_tensor_desc t{};
    t.name = name;
    t.op = op ? op : "NONE";
    t.role = static_cast<uint8_t>(op ? HIPEP_BACKEND_ROLE_NODE : HIPEP_BACKEND_ROLE_INPUT);
    t.in_split = op != nullptr;
    t.flags = op ? 16 : 1; // COMPUTE or INPUT
    t.ne[0] = x;
    t.ne[1] = y;
    t.ne[2] = z;
    t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    for (int d = 1; d < 4; ++d) t.nb[d] = t.nb[d - 1] * t.ne[d - 1];
    t.view_src = -1;
    std::fill(std::begin(t.src), std::end(t.src), -1);
    t.src[0] = a;
    t.src[1] = b;
    t.src[2] = c;
    return t;
}
} // namespace detail

/// Bind a fixed-size packed table and local I32 IDs. Repeated rows change only
/// the inputs, never the graph signature. The kernel produces one F32 row per ID.
inline auto lower_iq4_window(const Iq4Window& window) {
    using detail::tensor;
    const auto rows = static_cast<int64_t>(window.indices().size());
    std::array<hipep_backend_tensor_desc, 3> graph{};
    auto& table = graph[0];
    table = tensor("iq4_nl_table", window.width(), rows, 1);
    table.role = HIPEP_BACKEND_ROLE_WEIGHT;
    table.flags = 0;
    table.type = 20; // IQ4_NL
    table.nb[0] = 18;
    table.nb[1] = window.reads().front().bytes;
    table.nb[2] = table.nb[3] = table.nb[1] * rows;
    graph[1] = tensor("row_ids", rows, 1, 1);
    graph[1].type = 26; // I32
    graph[2] = tensor("values", window.width(), rows, 1, "GET_ROWS", 0, 1);
    graph[2].exported = 1;
    graph[2].flags |= 2;
    return graph;
}

/// Cut at the nonresident routing decision. Export the same indices used to
/// gather the probabilities, not the entire 256-way distribution. The pinned
/// lowering selects largest first; the consumer must preserve that order.
inline auto lower_router(int64_t rows) {
    if (rows <= 0 || rows > 2048) throw std::invalid_argument("invalid Qwen4 router rows");
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 10> graph{};
    graph[0] = tensor("router", 2048, 256, 1);
    graph[0].role = HIPEP_BACKEND_ROLE_WEIGHT;
    graph[0].flags = 0;
    graph[1] = tensor("x", 2048, rows, 1);
    graph[2] = tensor("logits", 256, rows, 1, "MUL_MAT", 0, 1);
    graph[3] = tensor("probabilities", 256, rows, 1, "SOFT_MAX", 2);
    graph[3].op_params[0] = std::bit_cast<int32_t>(1.0f);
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

/// A split computes R only, not the shared expert, its scalar gate or the residual.
/// Number leaves at first use, sources before consumers, as required by HIP EP.
inline auto lower_routed(const RoutedRegion& region) {
    using detail::tensor;
    std::array<hipep_backend_tensor_desc, 26> graph{};
    const auto rows = static_cast<int64_t>(region.ids().size() / 8);
    auto weight = [&](const char* name, size_t projection) {
        const auto& w = region.weights()[projection];
        auto t = tensor(name, w.ne[0], w.ne[1], region.slots());
        t.flags = 0;
        t.role = HIPEP_BACKEND_ROLE_WEIGHT;
        t.type = w.type;
        t.nb[2] = w.bytes / 256; // one packed expert
        t.nb[1] = t.nb[2] / w.ne[1];
        t.nb[0] = t.nb[1] / (w.ne[0] / 256); // one IQ block, not one scalar
        t.nb[3] = t.nb[2] * region.slots();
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

/// Non-owning C view; 10000 denotes the 1.0 operation-parameter encoding.
template<size_t N>
hipep_backend_split_desc describe_split(const std::array<hipep_backend_tensor_desc, N>& graph) {
    return {HIPEP_BACKEND_ABI_VERSION, sizeof(hipep_backend_tensor_desc), 10000, 0, graph.data(), graph.size()};
}
template<size_t N>
hipep_backend_split_desc describe_split(const std::array<hipep_backend_tensor_desc, N>&&) = delete;

} // namespace flm::qwen4::adaptive
