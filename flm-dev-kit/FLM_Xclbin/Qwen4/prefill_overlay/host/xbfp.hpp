// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// x of the dqx op: bf16 rows converted on the host into the bfp16 A tiles the cores multiply
// (bfp16ebs8: a block is one row's 8 consecutive k, 1 shared exponent byte + 8 int8 mantissas).
// The conversion is the one the dq op's cores do (to_v64bfp16ebs8, round to nearest even), bit for bit:
// denormals flush to zero; the exponent byte is the block's largest biased exponent e; mantissa
// q = RNE(v 2^(133 - e)); if any q rounds up to +128 the exponent is e + 1 instead (then |q| <= 127, -128 allowed).
//
// Layout of a job's x (argument 1 at dq_job::xb_off): [Din / 512 k tiles][NB 16-row blocks][64 k8][16 rows][9 B],
// i.e. a 16-row block of a k tile is 9216 B, 4 chunks of 2304 B (128 k) that a core takes as they are.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace overlay {

constexpr uint32_t XB_ROW8 = 9;                    //!< bytes of one row's 8 k
constexpr uint32_t XB_K8 = 16 * XB_ROW8;           //!< 16 rows at one k8
constexpr uint32_t XB_BLOCK = 64 * XB_K8;          //!< 16 rows x 512 k: 9216 B

inline size_t xbfp_bytes(uint32_t Din, uint32_t NB) { return (size_t)(Din / 512) * NB * XB_BLOCK; }

/// @brief one row's 8 bf16 (bits) -> 9 bytes
inline void xbfp_block8(const uint16_t* x, uint8_t* o) {
    uint32_t mx = 0;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = (x[i] >> 7) & 0xFF;
        if (e > mx) mx = e;
    }
    // |v| 2^(133 - mx) = (128 + m) 2^(e - mx - 1): a right shift by d = mx - e + 1 >= 1, rounded to nearest even
    auto mag = [&](int i, uint32_t m) -> uint32_t {
        const uint32_t e = (x[i] >> 7) & 0xFF;
        if (e == 0) return 0;
        const uint32_t a = 128 | (x[i] & 0x7F), d = m - e + 1;
        if (d > 9) return 0;
        const uint32_t q = a >> d, rem = a & ((1u << d) - 1), half = 1u << (d - 1);
        return q + (rem > half || (rem == half && (q & 1)));
    };
    uint32_t q[8];
    bool over = false;
    for (int i = 0; i < 8; i++) {
        q[i] = mag(i, mx);
        over |= q[i] == 128 && !(x[i] & 0x8000);
    }
    if (over) {
        mx++;
        for (int i = 0; i < 8; i++) q[i] = mag(i, mx);
    }
    o[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) o[1 + i] = (uint8_t)((x[i] & 0x8000) ? (0u - q[i]) : q[i]);
}

/// @brief x [rows][ld] (bf16 bits, Din columns) -> the dqx layout of NB 16-row blocks; rows past `rows` are zero
inline void xbfp_pack(const uint16_t* x, uint32_t rows, size_t ld, uint32_t Din, uint32_t NB, uint8_t* out) {
    const uint32_t KT = Din / 512;
#pragma omp parallel for collapse(2) schedule(static)
    for (uint32_t b = 0; b < NB; b++)
        for (uint32_t kt = 0; kt < KT; kt++) {
            uint8_t* blk = out + ((size_t)kt * NB + b) * XB_BLOCK;
            for (uint32_t r = 0; r < 16; r++) {
                const uint32_t row = 16 * b + r;
                if (row >= rows) {
                    for (uint32_t k8 = 0; k8 < 64; k8++) std::memset(blk + k8 * XB_K8 + r * XB_ROW8, 0, XB_ROW8);
                    continue;
                }
                const uint16_t* xr = x + (size_t)row * ld + (size_t)kt * 512;
                for (uint32_t k8 = 0; k8 < 64; k8++) xbfp_block8(xr + 8 * k8, blk + k8 * XB_K8 + r * XB_ROW8);
            }
        }
}

} // namespace overlay
