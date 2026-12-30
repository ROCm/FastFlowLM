// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_tq4.hpp
/// \brief Thin Qwen4 adapter over the shared TQ4 host codec (`tq4/tq4.hpp`,
///        `tq4/tq4_plane4.hpp`): geometry, flags, KV-layer indexing and row
///        unpacking helpers.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

#include "qwen4_moe_host.hpp"
#include "tq4/tq4.hpp"
#include "tq4/tq4_plane4.hpp"

namespace q4m::tq4 {

/// Qwen4 full-attention layers are `il % 4 == 3` (`N_ATTN = 10`).
inline constexpr int ATTN_INTERVAL = 4;

/// Snapshot provenance tags (same ABI values as hybrid_engine_state).
inline constexpr uint32_t kKvRowsBf16 = 0x42463136u;
inline constexpr uint32_t kKvSourceSlot = 0x56340000u;
inline constexpr uint32_t kKvSourcePlane4 = 0x50340000u;

/// Qwen4 plane4 geometry: 2 KV heads, 2 heads per column -> one column,
/// 4224 B chunks, 264 B/key/plane and 528 B/key for K+V.
using plane4_layout = ::flm::tq4::plane4_layout<DH, NKV>;

static_assert(plane4_layout::NUM_COLS == 1,
              "qwen4 plane4: expected one column");
static_assert(plane4_layout::CHUNK_BYTES == 4224,
              "qwen4 plane4: expected 4224 B chunks");
static_assert(plane4_layout::KEY_BYTES == 264,
              "qwen4 plane4: expected 264 B/key/plane");
static_assert(plane4_layout::LAYER_KEY_BYTES == 528,
              "qwen4 plane4: expected 528 B/key for K+V");

/// \brief number of 16-key plane4 groups that cover rows [from, length)
inline size_t plane4_chunk_count(int length, int from) {
    if (length <= from || length <= 0) return 0;
    const size_t f = from > 0 ? (size_t)from : 0;
    return ((size_t)length + plane4_layout::CHUNK_KEYS - 1) /
               plane4_layout::CHUNK_KEYS -
           f / plane4_layout::CHUNK_KEYS;
}

/// \brief `0..9` for the ten full-attention layers, `-1` for GDN layers.
inline int kv_layer_idx(int il) {
    return ::flm::tq4::kv_layer_idx(il, ATTN_INTERVAL);
}

inline bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] && e[0] != '0';
}

/// \brief FLM_TQ4=1 enables the TQ4 path (off by default).
inline bool enabled() {
    static const bool on = [] { return env_flag("FLM_TQ4"); }();
    return on;
}

/// \brief FLM_TQ4_PLANE4=1 request without requiring FLM_TQ4.
inline bool plane4_requested() {
    static const bool on = [] { return env_flag("FLM_TQ4_PLANE4"); }();
    return on;
}

/// \brief Plane4 KV cache needs both FLM_TQ4=1 and FLM_TQ4_PLANE4=1.
inline bool plane4() {
    static const bool on = [] { return enabled() && plane4_requested(); }();
    return on;
}

/// \brief unpack one K row (bf16-rounded) of the plane4 buffer into `row[KVD]`.
/// Writes raw bf16 bits directly (no float scratch row and conversion loop).
inline void unpack_row_k_bf16(const plane4_layout& lay, const uint8_t* bo,
                              int t, uint16_t* row) {
    for (int h = 0; h < lay.HEADS; ++h) {
        ::flm::tq4::unpack_row4_bf16<DH>(
            bo + lay.k_code_at(t, h),
            ::flm::tq4::load_rms16(bo + lay.k_rms_at(t, h)),
            ::flm::tq4::CB, row + (size_t)h * DH);
    }
}

/// \brief unpack one V row (bf16-rounded) of the plane4 buffer into `row[KVD]`.
inline void unpack_row_v_bf16(const plane4_layout& lay, const uint8_t* bo,
                              int t, uint16_t* row) {
    for (int h = 0; h < lay.HEADS; ++h) {
        ::flm::tq4::unpack_row4_bf16<DH>(
            bo + lay.v_code_at(t, h),
            ::flm::tq4::load_rms16(bo + lay.v_rms_at(t, h)),
            ::flm::tq4::CB, row + (size_t)h * DH);
    }
}

}  // namespace q4m::tq4
