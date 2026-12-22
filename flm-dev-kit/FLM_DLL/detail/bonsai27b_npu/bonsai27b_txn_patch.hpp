// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai27b_txn_patch.hpp
/// \brief Per-token TXN stream patcher (`attnpos`) and RoPE position-record table builder for Bonsai 2.5 27B.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bonsai27b {

constexpr uint64_t kKvRowBytes = 4096;
constexpr uint64_t kPtabRowBytes = 2048;
constexpr uint64_t kActPtabOff = 393216;  // 0x60000: ptab base offset inside act_bo (arg 4)
constexpr uint64_t kKvSliceRows = 4;  // RB = 4 rows per KV-slice element

inline size_t txn_op_len(uint32_t op) {
    switch (op) {
        case 0: return 6;
        case 1: return 12;
        case 3: return 7;
        case 0x80: return 4;
        case 0x81: return 12;
        default: return 1;
    }
}

struct AttnPatch {
    size_t word = 0;
    uint8_t kind = 0;  // 0=window BD length, 1=new-row drain offset, 2=ptab offset, 3=window fill offset
    uint32_t flags = 0;
    uint64_t base = 0;
    uint64_t row_words = 0;
};

inline std::vector<AttnPatch> parse_attn_patches(const uint32_t* w, size_t n) {
    std::vector<AttnPatch> out;
    size_t bd_write = 0;
    bool have_bd = false;
    for (size_t i = 4; i < n; i += txn_op_len(w[i])) {
        if (w[i] == 1) {
            bd_write = i;
            have_bd = true;
        }
        if (w[i] != 0x81 || i + 11 >= n) continue;
        const uint32_t reg = w[i + 6];
        const uint32_t arg = w[i + 8];
        const uint64_t off = w[i + 10] & 0x7fffffffu;
        const uint32_t flags = w[i + 10] & 0x80000000u;
        if (arg == 3 && off < kKvRowBytes) {
            if (!have_bd || bd_write + 4 >= n || w[bd_write + 2] + 4 != reg) {
                throw std::runtime_error("bonsai27b: missing BD blockwrite before KV window fill");
            }
            const uint64_t len = w[bd_write + 4];
            if (!len || (len % kKvSliceRows) != 0) {
                throw std::runtime_error("bonsai27b: unexpected KV window fill length " + std::to_string(len));
            }
            out.push_back({bd_write + 4, 0, 0, 0, len / kKvSliceRows});
            out.push_back({i + 10, 3, flags, off, 0});
        } else if (arg == 3 && off == kKvRowBytes) {
            out.push_back({i + 10, 1, flags, 0, 0});
        } else if (arg == 3) {
            throw std::runtime_error("bonsai27b: unexpected KV transfer offset " + std::to_string(off));
        } else if (arg == 4 && off == kActPtabOff + kPtabRowBytes) {
            out.push_back({i + 10, 2, flags, 0, 0});
        }
    }
    size_t cnt[4] = {0, 0, 0, 0};
    for (const auto& p : out) cnt[p.kind]++;
    if (cnt[0] != 2 || cnt[3] != 2 || cnt[1] != 1 || cnt[2] != 1) {
        throw std::runtime_error(
            "bonsai27b: unexpected attnpos patch counts (" + std::to_string(cnt[0]) + "," +
            std::to_string(cnt[1]) + "," + std::to_string(cnt[2]) + "," + std::to_string(cnt[3]) + ")");
    }
    return out;
}

inline void patch_attn_pos(uint32_t* words, const std::vector<AttnPatch>& table, uint64_t pos) {
    const uint64_t nf = pos ? pos : 1;
    const uint64_t padded = kKvSliceRows * ((nf + kKvSliceRows - 1) / kKvSliceRows);
    for (const auto& p : table) {
        uint64_t v = 0;
        switch (p.kind) {
            case 0: v = padded * p.row_words; break;
            case 1: v = pos * kKvRowBytes; break;
            case 2: v = kActPtabOff + pos * kPtabRowBytes; break;
            case 3: v = p.base; break;
        }
        words[p.word] = static_cast<uint32_t>(v) | p.flags;
    }
}

/// Build the full-attention position record table: row p holds
///   [i32 valid=p @0 | i32 nf=max(p,1) @4 | cos f32[32] @512 | sin f32[32] @640].
inline void build_ptab(uint8_t* dst, size_t max_rows, size_t rot_dim, double rope_theta) {
    const size_t half = rot_dim / 2;
    std::memset(dst, 0, max_rows * kPtabRowBytes);
    std::vector<double> inv_freq(half);
    for (size_t i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(rope_theta, -static_cast<double>(2 * i) / static_cast<double>(rot_dim));
    }
    for (size_t p = 0; p < max_rows; ++p) {
        uint8_t* row = dst + p * kPtabRowBytes;
        const int32_t hdr[2] = {static_cast<int32_t>(p), static_cast<int32_t>(p ? p : 1)};
        std::memcpy(row, hdr, sizeof(hdr));
        float* c = reinterpret_cast<float*>(row + 512);
        float* s = reinterpret_cast<float*>(row + 512 + 4 * half);
        for (size_t i = 0; i < half; ++i) {
            const double ang = static_cast<double>(p) * inv_freq[i];
            c[i] = static_cast<float>(std::cos(ang));
            s[i] = static_cast<float>(std::sin(ang));
        }
    }
}

}  // namespace bonsai27b
