// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kv_bfp16.hpp
/// \brief K and V as the attention ops read them: bfp16 tiles of 16 keys, packed on the host in the
///        order the cores consume them (kernel/attn/attn_kernel.h _attn_qk / _attn_fv), so the shim,
///        memtile and core DMAs move them unchanged.
/// \note bfp16 block: one shared exponent byte e and 8 int8 mantissas q, value q x 2^(e - 133).
///       An 8 x 8 tile is 8 blocks (one per row), 72 bytes.
///       K tile (16 keys x dh): tiles [d8][k8 0, 1], a block = one key's 8 dims.
///       V tile (16 keys x dh): V^T tiles [d8 pair][k8 0, 1][d8 of the pair], a block = one dim's 8 keys.
///       Buffer: K tiles head-major, [kv_heads][kv_rows / 16] tiles; V the same at v_base.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

/// \brief bf16 units per key row of a K or V tile (dh x 9 / 8 bytes)
inline constexpr uint32_t kv_bfp16_row(uint32_t dh) { return dh * 9 / 16; }

/// \brief bytes of one head's kv_rows keys of K (or V)
inline constexpr size_t kv_bfp16_bytes(uint32_t kv_rows, uint32_t dh) { return (size_t)kv_rows * dh / 8 * 9; }

/// \brief byte offset, in the K tile of 16 keys, of the block of key k (0 .. 15) and dims 8 i .. 8 i + 7
inline size_t kv_k_block(int k, int i) { return (size_t)(i * 2 + k / 8) * 72 + (k % 8) * 9; }
/// \brief byte offset, in the V tile of 16 keys, of the block of dim c and keys 8 kb .. 8 kb + 7
inline size_t kv_v_block(int c, int kb) {
    const int j = c / 8;
    return (size_t)(j / 2 * 4 + kb * 2 + j % 2) * 72 + (c % 8) * 9;
}

/// \brief 8 floats -> one bfp16 block: round to nearest even, saturating; a block whose largest
///        exponent is below 6 is zero
inline void kv_pack_block(const float* p, uint8_t* blk) {
    int e = 0;
    for (int i = 0; i < 8; i++) {
        uint32_t u;
        std::memcpy(&u, &p[i], 4);
        e = std::max(e, (int)((u >> 23) & 0xFF));
    }
    if (e < 6) {
        std::memset(blk, 0, 9);
        return;
    }
    blk[0] = (uint8_t)e;
    for (int i = 0; i < 8; i++)
        blk[1 + i] = (uint8_t)(int8_t)std::clamp(std::nearbyint(std::ldexp(p[i], 133 - e)), -128.0f, 127.0f);
}

/// \brief the K and V tiles of 16 keys from k / v rows of dh floats (row stride ld)
inline void kv_pack_tile(uint8_t* kt, uint8_t* vt, const float* k, const float* v, size_t ld, int dh) {
    for (int r = 0; r < 16; r++)
        for (int i = 0; i < dh / 8; i++) kv_pack_block(k + r * ld + i * 8, kt + kv_k_block(r, i));
    float col[8];
    for (int c = 0; c < dh; c++)
        for (int kb = 0; kb < 2; kb++) {
            for (int r = 0; r < 8; r++) col[r] = v[(kb * 8 + r) * ld + c];
            kv_pack_block(col, vt + kv_v_block(c, kb));
        }
}
