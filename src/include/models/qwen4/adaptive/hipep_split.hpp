/// \file hipep_split.hpp
/// \brief Shared descriptor builders for FLM-owned Qwen4 HIP EP regions.
#pragma once

#include <hipep_backend.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace flm::qwen4::adaptive {

static_assert(HIPEP_BACKEND_ABI_VERSION == 6, "recheck HIP EP split ABI and operator parameters");

namespace detail {
inline auto dense(hipep_backend_tensor_desc t, int type, uint64_t bytes) {
    t.type = type;
    t.nb[0] = bytes;
    for (int d = 1; d < 4; ++d) t.nb[d] = t.nb[d - 1] * t.ne[d - 1];
    return t;
}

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
    t.view_src = -1;
    std::fill(std::begin(t.src), std::end(t.src), -1);
    t.src[0] = a;
    t.src[1] = b;
    t.src[2] = c;
    return dense(t, 0, sizeof(float));
}

inline auto weight(const char* name, int64_t x, int64_t y) {
    auto t = tensor(name, x, y, 1);
    t.role = HIPEP_BACKEND_ROLE_WEIGHT;
    t.flags = 0;
    return t;
}

inline auto history(const char* name, int width, int height, int heads) {
    auto t = tensor(name, width, height, heads);
    t.role = HIPEP_BACKEND_ROLE_KV_CACHE;
    t.flags = 0;
    return t;
}

/// Four depthwise taps, channels last. The suffix holds the most recent
/// 3*dilation input rows (including untouched past rows for short chunks).
template<int Dilation>
inline auto causal_silu(const char* name, int64_t rows, int x, int taps, int past) {
    static_assert(Dilation == 1 || Dilation == 3);
    auto t = tensor(name, 8192, rows + 3 * Dilation, 1, "HIPEP_CAUSAL_CONV_SILU", x, taps, past);
    t.op_params[0] = Dilation;
    t.exported = 1;
    t.flags |= 2;
    return t;
}

inline auto reshape(const auto& g, const char* name, int src, int64_t x, int64_t y, int64_t z) {
    auto t = dense(tensor(name, x, y, z, "RESHAPE", src), g[src].type, g[src].nb[0]);
    t.view_src = g[src].view_src < 0 ? src : g[src].view_src;
    return t;
}

/// Contiguous channels cut from each row of a dense F32 activation.
inline auto channels(const auto& g, const char* name, int src, int64_t width, uint64_t start) {
    auto t = tensor(name, width, g[src].ne[1], g[src].ne[2], "VIEW", src);
    t.view_src = g[src].view_src < 0 ? src : g[src].view_src;
    t.view_offs = start * sizeof(float);
    for (int d = 1; d < 4; ++d) t.nb[d] = g[src].nb[d];
    return t;
}

/// The blocked weights are never dense scalar rows. Types 8, 12, 13 and 14
/// are the split ABI codes for Q8_0, Q4_K, Q5_K and Q6_K, not kernel formats.
template<int Type>
inline auto packed_weight(const char* name, int64_t width, int64_t height) {
    static_assert(Type == 8 || Type == 12 || Type == 13 || Type == 14);
    constexpr int block = Type == 8 ? 32 : 256;
    constexpr int bytes = Type == 8 ? 34 : Type == 12 ? 144 : Type == 13 ? 176 : 210;
    auto t = weight(name, width, height);
    t.type = Type;
    t.nb[0] = bytes;
    t.nb[1] = bytes * (width / block);
    t.nb[2] = t.nb[3] = t.nb[1] * height;
    return t;
}

/// Sum x*sigmoid(gate) over streams at each feature, then apply scale.
inline auto gated_sum(const char* name, int64_t width, int64_t rows, int x, int gate, float scale) {
    auto t = tensor(name, width, rows, 1, "DSV4_HC_PRE", x, gate);
    t.op_params[0] = std::bit_cast<int32_t>(scale);
    t.op_params[1] = 1;
    return t;
}
} // namespace detail

/// Non-owning C view; 10000 denotes the 1.0 operation-parameter encoding.
template<size_t N>
hipep_backend_split_desc describe_split(const std::array<hipep_backend_tensor_desc, N>& graph) {
    return {HIPEP_BACKEND_ABI_VERSION, sizeof(hipep_backend_tensor_desc), 10000, 0, graph.data(), graph.size()};
}
template<size_t N>
hipep_backend_split_desc describe_split(const std::array<hipep_backend_tensor_desc, N>&&) = delete;

} // namespace flm::qwen4::adaptive
