// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file pack_x.hpp
/// \brief bf16 activations -> the bfp16 tiles the prefill_mm cores read, in consumption order.
#ifndef __PACK_X_HPP__
#define __PACK_X_HPP__
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pack_x {

/// 8 bf16 (bit patterns, stride apart) -> one 9 B block, exactly as the core's own bf16 -> bfp16 conversion under
/// conv_even (checked bit for bit through the kernel's outputs): the shared exponent is the largest exponent field
/// of the 8; each value's signed 24-bit mantissa is shifted right by (17 + exponent - its exponent), capped at 31,
/// and rounded to nearest even; if a value then needs 128, the block takes the next exponent and is rounded again
/// from the inputs (it does not saturate). A value is mantissa x 2^(exponent - 133).
inline void encode_block(uint8_t* out, const uint16_t* v, size_t stride = 1) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i * stride] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    for (int bump = 0; bump < 2; bump++) {
        const int me = mx + bump;
        bool over = false;
        for (int i = 0; i < 8; i++) {
            const uint16_t b = v[i * stride];
            int32_t mag = (int32_t)(((uint32_t)b & 0x7Fu) << 16);
            if (ex[i]) mag |= 0x800000;
            const int32_t s = (b & 0x8000u) ? -mag : mag;
            int sh = 17 + me - ex[i]; if (sh > 31) sh = 31;
            int64_t q = (int64_t)s >> sh;
            const int64_t rem = (int64_t)s - q * ((int64_t)1 << sh), half = (int64_t)1 << (sh - 1);
            if (rem > half || (rem == half && (q & 1))) q++;
            if (q > 127) over = true;
            out[1 + i] = (uint8_t)(int8_t)q;
        }
        out[0] = (uint8_t)me;
        if (!over) break;
    }
}

/// value of a block entry (for references): mantissa x 2^(exp - 133)
inline double block_value(const uint8_t* blk, int i) {
    return (double)(int8_t)blk[1 + i] * __builtin_ldexp(1.0, (int)blk[0] - 133);
}

inline size_t bytes(size_t rows, size_t Din) { return rows * Din / 8 * 9; }

/// rows (a multiple of m) x Din bf16 (row pitch ld) -> regions of m rows, each
///     [k step of 512][k slice of 256 (2)][m16 group (m / 16)][128 k chunk (2)][k8 (16)][row half (2)][row (8)][9 B]
/// so the core pops an m16 group's 4608 bytes front to back and every DMA is linear.
inline void pack(uint8_t* dst, const uint16_t* x, size_t rows, size_t Din, size_t ld, size_t m) {
    const size_t ksteps = Din / 512, groups = m / 16;
    #pragma omp parallel for schedule(static)
    for (size_t r0 = 0; r0 < rows; r0 += 16) {
        const size_t region = r0 / m, i = (r0 % m) / 16;
        uint8_t* base = dst + bytes(region * m, Din);
        for (size_t ks = 0; ks < ksteps; ks++)
            for (size_t j = 0; j < 2; j++)
                for (size_t v = 0; v < 2; v++)
                    for (size_t kt = 0; kt < 16; kt++) {
                        const size_t k = 512 * ks + 256 * j + 128 * v + 8 * kt;
                        uint8_t* t = base + ((((ks * 2 + j) * groups + i) * 2 + v) * 16 + kt) * 144;
                        for (size_t rr = 0; rr < 16; rr++)
                            encode_block(t + rr * 9, x + (r0 + rr) * ld + k);
                    }
    }
}

}  // namespace pack_x

#endif
