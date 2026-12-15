// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_util.hpp
/// \brief Helpers shared by the d1-omni-600M trunk, vision tower and audio encoder: bf16 conversion, a safetensors
///        reader, the norms and the attention call layout.
#pragma once
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "d1o_attn.hpp"

namespace d1o {

using clk = std::chrono::steady_clock;
inline double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

inline float from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t to_bf16(float f) {   // round to nearest even (no NaN reaches here)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

/// the tensors of one .safetensors file, read on demand
class st_file {
public:
    explicit st_file(const std::filesystem::path& path) : f_(path, std::ios::binary) {
        uint64_t n = 0;
        if (!f_.read((char*)&n, 8)) throw std::runtime_error("d1o: cannot read " + path.string());
        std::string hdr(n, '\0');
        f_.read(hdr.data(), (std::streamsize)n);
        hdr_ = nlohmann::json::parse(hdr);
        base_ = 8 + n;
    }
    bool has(const std::string& name) const { return hdr_.contains(name); }
    /// the tensor's elements, checked against its dtype and shape
    template <class T>
    std::vector<T> read(const std::string& name, const char* dtype, std::vector<int64_t> shape) {
        if (!has(name)) throw std::runtime_error("d1o: missing tensor " + name);
        const auto& t = hdr_[name];
        if (t["dtype"] != dtype || t["shape"].get<std::vector<int64_t>>() != shape)
            throw std::runtime_error("d1o: unexpected dtype or shape of " + name);
        const auto off = t["data_offsets"].get<std::vector<uint64_t>>();
        std::vector<T> v((off[1] - off[0]) / sizeof(T));
        f_.seekg((std::streamoff)(base_ + off[0]));
        if (!f_.read((char*)v.data(), (std::streamsize)(off[1] - off[0]))) throw std::runtime_error("d1o: short read of " + name);
        return v;
    }

private:
    std::ifstream f_;
    nlohmann::json hdr_;
    uint64_t base_ = 0;
};

inline void rmsnorm(const float* x, const float* w, float eps, float* y, int n) {
    float ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float r = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) y[i] = w[i] * (x[i] * r);
}

inline void layernorm(const float* x, const float* w, const float* b, float eps, float* y, int n) {
    float mean = 0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    float var = 0;
    for (int i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    const float r = 1.0f / std::sqrt(var / n + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * r * w[i] + b[i];
}

/// sequences of one attention call, laid out back to back (each padded to the kernel's 512 rows)
struct attn_layout {
    std::vector<d1o_attn::seq_t> seqs;
    int q_rows = d1o_attn::Q_ROW0, kv_rows = 0;
    /// \return the sequence's first Q row and first K/V row
    std::pair<int, int> add(int L, int S) {
        const std::pair<int, int> at{q_rows, kv_rows};
        if (L > 0) seqs.push_back({L, S, q_rows, kv_rows});
        q_rows += d1o_attn::pad(L);
        kv_rows += d1o_attn::pad(S);
        return at;
    }
};

/// zeroes the padding rows of the layout's sequences (rows of d1o_attn::D bf16): masked keys still reach the output
/// through P V when not finite
inline void zero_pads(d1o_attn& attn, const attn_layout& lay) {
    constexpr size_t D = d1o_attn::D;
    for (const auto& s : lay.seqs) {
        const size_t qp = d1o_attn::pad(s.L) - s.L, kp = d1o_attn::pad(s.S) - s.S;
        std::memset(attn.q() + (size_t)(s.q_row + s.L) * D, 0, qp * D * 2);
        std::memset(attn.k() + (size_t)(s.kv_row + s.S) * D, 0, kp * D * 2);
        std::memset(attn.v() + (size_t)(s.kv_row + s.S) * D, 0, kp * D * 2);
    }
}

}  // namespace d1o
