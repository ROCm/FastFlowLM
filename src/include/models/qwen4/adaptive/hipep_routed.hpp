/// \file hipep_routed.hpp
/// \brief Lower the FLM routed region to HIP EP split metadata, without opening HIP.
#pragma once

#include "models/qwen4/adaptive/routed_ir.hpp"
#include <hipep_backend.h>

#include <algorithm>
#include <iterator>

namespace flm::qwen4::adaptive {

static_assert(HIPEP_BACKEND_ABI_VERSION == 6, "recheck HIP EP split ABI and operator parameters");
using RoutedTensors = std::array<hipep_backend_tensor_desc, 26>;

/// A split computes R only, not the shared expert, its scalar gate or the residual.
/// Number leaves at first use, sources before consumers, as required by HIP EP.
inline RoutedTensors lower_routed(const RoutedRegion& region) {
    RoutedTensors graph{};
    const auto rows = static_cast<int64_t>(region.ids().size() / 8);
    auto tensor = [&](int index, const char* name, int64_t x, int64_t y, int64_t z,
                      const char* op = nullptr, int a = -1, int b = -1, int c = -1) -> auto& {
        auto& t = graph[index];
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
    };
    auto weight = [&](int index, const char* name, size_t projection) {
        const auto& w = region.weights()[projection];
        auto& t = tensor(index, name, w.ne[0], w.ne[1], region.slots());
        t.flags = 0;
        t.role = HIPEP_BACKEND_ROLE_WEIGHT;
        t.type = w.type;
        t.nb[2] = w.bytes / 256; // one packed expert
        t.nb[1] = t.nb[2] / w.ne[1];
        t.nb[0] = t.nb[1] / (w.ne[0] / 256); // one IQ block, not one scalar
        t.nb[3] = t.nb[2] * region.slots();
    };

    weight(0, "gate", 0);
    tensor(1, "x", 2048, 1, rows);
    tensor(2, "slot_ids", 8, rows, 1).type = 26; // I32
    tensor(3, "gate_product", 512, 8, rows, "MUL_MAT_ID", 0, 1, 2);
    weight(4, "up", 1);
    tensor(5, "up_product", 512, 8, rows, "MUL_MAT_ID", 4, 1, 2);
    tensor(6, "hidden", 512, 8, rows, "GLU", 3, 5).op_params[0] = 2; // unswapped SwiGLU
    weight(7, "down", 2);
    tensor(8, "down_product", 2048, 8, rows, "MUL_MAT_ID", 7, 6, 2);
    tensor(9, "coefficients", 1, 8, rows);
    tensor(10, "weighted", 2048, 8, rows, "MUL", 8, 9);

    // A route slice retains the full token stride. Left-associate in router
    // order, not slot order, even when the compiler does not fuse the sum.
    for (int route = 0; route < 8; ++route) {
        auto& t = tensor(11 + route, "route", 2048, rows, 1, "VIEW", 10);
        t.view_src = 10;
        t.view_offs = route * graph[10].nb[1];
        t.nb[1] = graph[10].nb[2];
        t.nb[2] = t.nb[3] = graph[10].nb[3];
    }
    int sum = 11;
    for (int i = 1; i < 8; ++i) {
        tensor(18 + i, "routed_sum", 2048, rows, 1, "ADD", sum, 11 + i);
        sum = 18 + i;
    }
    graph.back().exported = 1;
    graph.back().flags |= 2; // OUTPUT
    return graph;
}

/// Non-owning C view; 10000 denotes the 1.0 operation-parameter encoding.
inline hipep_backend_split_desc describe_routed(const RoutedTensors& graph) {
    return {HIPEP_BACKEND_ABI_VERSION, sizeof(hipep_backend_tensor_desc), 10000, 0, graph.data(), graph.size()};
}
hipep_backend_split_desc describe_routed(const RoutedTensors&&) = delete;

} // namespace flm::qwen4::adaptive
