// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_tq4.hpp
/// \brief Thin Inkling-2 adapter over the shared TQ4 host codec
///        (`tq4/tq4.hpp`, `tq4/tq4_plane4.hpp`): the 128x8 plane4 geometry,
///        opt-in flags and the device carrier constants shared by the host,
///        prefill, fused decode and verify paths.
///
/// Geometry: head_dim 128, 8 KV heads, 2 heads per packed column -> 4 columns,
/// 2176-B chunks, 8704-B groups, 544 B/key/plane and 1088 B/key for K+V.
/// The decode and verify kernels stream one 4736-B carrier per 16 keys of a
/// column: [K chunk 2176 B][V chunk 2176 B][384 B pad].  A device slot has four
/// such column regions, each preceded by the two heads' REC0-byte metadata
/// blocks (2 * 47360 B), so the two heads of a column share the packed data.
#pragma once

#include <cstdint>
#include <cstdlib>

#include "tq4/tq4.hpp"
#include "tq4/tq4_plane4.hpp"

namespace inkling2_tq4 {

inline constexpr int DH = 128;
inline constexpr int NKV = 8;

using plane4_layout = ::flm::tq4::plane4_layout<DH, NKV, 16, 2>;

static_assert(plane4_layout::NUM_COLS == 4, "inkling2 plane4: expected 4 columns");
static_assert(plane4_layout::CHUNK_BYTES == 2176, "inkling2 plane4: expected 2176-B chunks");
static_assert(plane4_layout::GROUP_BYTES == 8704, "inkling2 plane4: expected 8704-B groups");
static_assert(plane4_layout::KEY_BYTES == 544, "inkling2 plane4: expected 544 B/key/plane");
static_assert(plane4_layout::LAYER_KEY_BYTES == 1088, "inkling2 plane4: expected 1088 B/key for K+V");
static_assert(plane4_layout::CHUNK_CODE_BYTES == 2048 && plane4_layout::CHUNK_RMS_BYTES == 128,
              "inkling2 plane4: expected 2048 B codes + 128 B rms per column chunk");

/// Device stream carrier per 16-key group of one packed column.
inline constexpr size_t P4_KEYS = 16;
inline constexpr size_t P4_CHUNK_BYTES = plane4_layout::CHUNK_BYTES;
inline constexpr size_t P4_CARRIER_PAD = 384;
inline constexpr size_t P4_CARRIER_BYTES = 2 * P4_CHUNK_BYTES + P4_CARRIER_PAD;
static_assert(P4_CARRIER_BYTES == 4736, "inkling2 plane4: carrier must be 4736 B");

/// Per-KV-head metadata block of the decode/verify stream (static block,
/// rel_bias, conv ring; legacy 10-unit stride of the Inkling2 kernels).
inline constexpr size_t P4_REC0 = 10 * 4736;
/// Metadata of the two KV heads sharing one packed column.
inline constexpr size_t P4_META_SLOT = 2 * P4_REC0;

inline bool env_flag(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] && e[0] != '0';
}

/// \brief FLM_TQ4=1 enables the TQ4 path (off by default).
inline bool enabled() {
    static const bool on = [] { return env_flag("FLM_TQ4"); }();
    return on;
}

/// \brief FLM_TQ4_PLANE4=1 requests plane4 without requiring FLM_TQ4.
inline bool plane4_requested() {
    static const bool on = [] { return env_flag("FLM_TQ4_PLANE4"); }();
    return on;
}

/// \brief Plane4 KV cache needs both FLM_TQ4=1 and FLM_TQ4_PLANE4=1.
inline bool plane4() {
    static const bool on = [] { return enabled() && plane4_requested(); }();
    return on;
}

/// \brief Host row-decode SIMD label for the shared codec.
inline const char* plane4_simd_name() {
    static const auto name = ::flm::tq4::plane4_simd_name(DH);
    return name.c_str();
}

}  // namespace inkling2_tq4
