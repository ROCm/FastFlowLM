// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "typedef.hpp"

// Host packing of q, K and V^T into the bfp16 tiles the kernel reads. A bfp16 block is an exponent byte E and 8 signed
// 8-bit mantissas m (value m * 2^(E - 133)); a tile is 8 blocks (72 B), a tile pair is 16 rows.
//   q    [head][L / 16][DH / 8][2][72]      a block = 8 dh of one query row (q times q_scale, from fp32)
//   K    [kv head][MAX_L / 16][DH / 8][2][72]  a block = 8 dh of one key
//   V^T  [kv head][MAX_L / 128][chunk 0..7][pair][key tile 0..7][V00 V01 V10 V11][72]  a block = 8 keys of one dh
namespace prefill_attn_pack {

inline uint32_t f32_bits(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    return b;
}

inline int32_t shift_round(int32_t s, int sh, bool rne) {
    int32_t q = s >> sh;
    if (!rne) return q;
    const int64_t rest = (int64_t)s - ((int64_t)q << sh);
    const int64_t half = (int64_t)1 << (sh - 1);
    if (rest > half || (rest == half && (q & 1))) q++;
    return q;
}

// rne: round to nearest even; when the largest value rounds up to 128 the block exponent goes up by one instead of
// clipping to 127. floor: the AIE2P truncation (what the old packers do).
inline void encode_block(uint8_t* out, const float (&v)[8], bool rne) {
    uint32_t bits[8];
    int ex[8];
    int mx = 0;
    for (int i = 0; i < 8; i++) {
        bits[i] = f32_bits(v[i]);
        ex[i] = (bits[i] >> 23) & 0xFF;
        mx = std::max(mx, ex[i]);
    }
    int32_t s[8];
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)((bits[i] & 0x7FFFFF) | (ex[i] ? 0x800000 : 0));
        s[i] = (bits[i] >> 31) ? -mag : mag;
    }
    for (int bump = 0; bump < 2; bump++) {
        const int e = mx + bump;
        int8_t q[8];
        bool fits = true;
        for (int i = 0; i < 8; i++) {
            const int sh = std::min(17 + e - ex[i], 31);
            const int32_t r = shift_round(s[i], sh, rne);
            if (r > 127 || r < -128) fits = false;
            q[i] = (int8_t)std::clamp(r, -128, 127);
        }
        if (fits || bump == 1) {
            out[0] = (uint8_t)e;
            memcpy(out + 1, q, 8);
            return;
        }
    }
}

inline size_t row_bytes(int DH) { return (size_t)DH * 9 / 8; }

// offset of the block of row r (query or key), dh block kb, inside one head's [rows / 16][DH / 8][2][72]
inline size_t row_block_offset(int r, int kb, int DH) {
    return (((size_t)(r / 16) * (DH / 8) + kb) * 2 + (r % 16) / 8) * 72 + (r % 8) * 9;
}

// offset of the block of dh column d, keys t .. t + 7 (t % 8 == 0), inside one head's V^T
inline size_t vt_block_offset(int t, int d, int DH) {
    const int blocks_per_chunk = DH / 64;
    const int pairs = blocks_per_chunk / 2;
    const int jb = d / 8;
    const size_t tile = (size_t)(t / 128) * (16 * DH / 8)
                      + (size_t)(jb / blocks_per_chunk) * (32 * pairs)
                      + (size_t)((jb % blocks_per_chunk) / 2) * 32
                      + (size_t)((t % 128) / 16) * 4
                      + (size_t)(jb % 2) * 2
                      + (size_t)((t % 16) / 8);
    return tile * 72 + (d % 8) * 9;
}

// q: [L][heads * DH] bf16 -> q tiles of q * q_scale (q_scale = log2(e) / sqrt(DH); one rounding, from fp32)
inline void pack_q(uint8_t* out, const bf16* q, int L, int heads, int DH, float q_scale, bool rne) {
    const size_t rb = row_bytes(DH);
    #pragma omp parallel for
    for (int h = 0; h < heads; h++) {
        for (int r = 0; r < L; r++) {
            const bf16* src = q + (size_t)r * heads * DH + (size_t)h * DH;
            for (int kb = 0; kb < DH / 8; kb++) {
                float v[8];
                for (int i = 0; i < 8; i++) v[i] = (float)src[kb * 8 + i] * q_scale;
                encode_block(out + (size_t)h * L * rb + row_block_offset(r, kb, DH), v, rne);
            }
        }
    }
}

// K: [MAX_L][kv_heads * DH] bf16 -> K tiles, keys [t0, t1)
inline void pack_k(uint8_t* out, const bf16* k, int kv_heads, int DH, int MAX_L, int t0, int t1, bool rne) {
    const size_t rb = row_bytes(DH);
    #pragma omp parallel for
    for (int h = 0; h < kv_heads; h++) {
        for (int t = t0; t < t1; t++) {
            const bf16* src = k + (size_t)t * kv_heads * DH + (size_t)h * DH;
            for (int kb = 0; kb < DH / 8; kb++) {
                float v[8];
                for (int i = 0; i < 8; i++) v[i] = (float)src[kb * 8 + i];
                encode_block(out + (size_t)h * MAX_L * rb + row_block_offset(t, kb, DH), v, rne);
            }
        }
    }
}

// V: [MAX_L][kv_heads * DH] bf16 -> chunk-major V^T tiles, keys [t0, t1) (multiples of 8)
inline void pack_vt(uint8_t* out, const bf16* v, int kv_heads, int DH, int MAX_L, int t0, int t1, bool rne) {
    const size_t rb = row_bytes(DH);
    const size_t stride = (size_t)kv_heads * DH;
    #pragma omp parallel for
    for (int h = 0; h < kv_heads; h++) {
        for (int t = t0; t < t1; t += 8) {
            for (int d = 0; d < DH; d++) {
                float x[8];
                for (int i = 0; i < 8; i++) x[i] = (float)v[(size_t)(t + i) * stride + (size_t)h * DH + d];
                encode_block(out + (size_t)h * MAX_L * rb + vt_block_offset(t, d, DH), x, rne);
            }
        }
    }
}

// The decode cache's bfp16 copy (FLM_DLL/detail/bonsai_npu, _update_bfp16_layer), with RNE: kv heads in two columns of
// kv_heads / 2, per column [MAX_L / 16 chunks][head][2304 B]; out = [K col 0][K col 1][V col 0][V col 1]. A K tile pair is
// the prefill K layout; a V^T chunk is [DH / 8 dh blocks][2 key blocks][72 B], blocks of 8 keys.
inline void pack_kv_decode(uint8_t* out, const bf16* k, const bf16* v, int kv_heads, int DH, int MAX_L, bool rne) {
    const int hpc = kv_heads / 2;
    const size_t chunk_bytes = (size_t)hpc * DH * 18;
    const size_t col_bytes = (size_t)(MAX_L / 16) * chunk_bytes;
    const size_t stride = (size_t)kv_heads * DH;
    #pragma omp parallel for
    for (int h = 0; h < kv_heads; h++) {
        for (int t = 0; t < MAX_L; t++) {
            const size_t tile = (h / hpc) * col_bytes + (size_t)(t / 16) * chunk_bytes + (size_t)(h % hpc) * DH * 18;
            const bf16* src = k + (size_t)t * stride + (size_t)h * DH;
            for (int kb = 0; kb < DH / 8; kb++) {
                float x[8];
                for (int i = 0; i < 8; i++) x[i] = (float)src[kb * 8 + i];
                encode_block(out + tile + row_block_offset(t % 16, kb, DH), x, rne);
            }
            if (t % 8 == 0) {
                for (int d = 0; d < DH; d++) {
                    float y[8];
                    for (int i = 0; i < 8; i++) y[i] = (float)v[(size_t)(t + i) * stride + (size_t)h * DH + d];
                    encode_block(out + 2 * col_bytes + tile + ((size_t)(d / 8) * 2 + (t % 16) / 8) * 72 + (d % 8) * 9, y, rne);
                }
            }
        }
    }
}

}  // namespace prefill_attn_pack
