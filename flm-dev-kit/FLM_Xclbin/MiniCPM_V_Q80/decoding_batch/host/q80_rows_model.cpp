// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "q80_rows_model.hpp"
#include <cmath>
#include <cstring>

namespace q80_model {

float bf16_bits_to_float(uint16_t bits) {
    uint32_t word = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

uint16_t float_to_bf16_rne(float value) {
    uint32_t word;
    memcpy(&word, &value, sizeof(word));
    if ((word & 0x7f800000u) == 0x7f800000u && (word & 0x007fffffu) != 0) {
        return (uint16_t)((word >> 16) | 0x40);
    }
    uint32_t lsb = (word >> 16) & 1u;
    word += 0x7fffu + lsb;
    return (uint16_t)(word >> 16);
}

static float round_bf16(float value) {
    return bf16_bits_to_float(float_to_bf16_rne(value));
}

static float mac(float acc, float a, float b) {
    return std::fmaf(a, b, acc);
}

static float limb_finish(float c, float group_sum, float scale) {
    const float l0 = round_bf16(group_sum);
    const float rest = mac(group_sum, -l0, 1.0f);
    const float l1 = round_bf16(rest);
    c = mac(c, scale, l1);
    c = mac(c, scale, l0);
    return c;
}

static const uint16_t* chunk_scales(const uint8_t* chunk) {
    return reinterpret_cast<const uint16_t*>(chunk);
}

static const int8_t* chunk_values(const uint8_t* chunk) {
    return reinterpret_cast<const int8_t*>(chunk + ROW_BLOCK * (COL_BLOCK / GROUP) * sizeof(uint16_t));
}

void chunk_one_row(const uint8_t* chunk, const uint16_t* x, float* c) {
    const uint16_t* scales = chunk_scales(chunk);
    const int8_t* q = chunk_values(chunk);
    for (int group = 0; group < COL_BLOCK / GROUP; group++) {
        float sum[ROW_BLOCK] = {};
        for (int t = 0; t < GROUP; t++) {
            const int col = group * GROUP + t;
            const float xv = bf16_bits_to_float(x[col]);
            for (int i = 0; i < ROW_BLOCK; i++) {
                const float w = round_bf16((float)q[col * ROW_BLOCK + i]);
                sum[i] = mac(sum[i], w, xv);
            }
        }
        for (int i = 0; i < ROW_BLOCK; i++) {
            const float scale = bf16_bits_to_float(scales[group * ROW_BLOCK + i]);
            c[i] = limb_finish(c[i], sum[i], scale);
        }
    }
}

void chunk_rows(const uint8_t* chunk, const uint16_t* const* xs, float* c, int rows) {
    const uint16_t* scales = chunk_scales(chunk);
    const int8_t* q = chunk_values(chunk);
    float w_bf16[GROUP * ROW_BLOCK];
    for (int group = 0; group < COL_BLOCK / GROUP; group++) {
        for (int t = 0; t < GROUP; t++) {
            for (int i = 0; i < ROW_BLOCK; i++) {
                const int col = group * GROUP + t;
                w_bf16[t * ROW_BLOCK + i] = round_bf16((float)q[col * ROW_BLOCK + i]);
            }
        }
        for (int r = 0; r < rows; r++) {
            float sum[ROW_BLOCK] = {};
            for (int t = 0; t < GROUP; t++) {
                const float xv = bf16_bits_to_float(xs[r][group * GROUP + t]);
                for (int i = 0; i < ROW_BLOCK; i++) {
                    sum[i] = mac(sum[i], w_bf16[t * ROW_BLOCK + i], xv);
                }
            }
            float* c_row = c + r * ROW_BLOCK;
            for (int i = 0; i < ROW_BLOCK; i++) {
                const float scale = bf16_bits_to_float(scales[group * ROW_BLOCK + i]);
                c_row[i] = limb_finish(c_row[i], sum[i], scale);
            }
        }
    }
}

void matvec_one_row(const uint8_t* chunks, int row_blocks, int cols, const uint16_t* x, uint16_t* y) {
    const int col_blocks = cols / COL_BLOCK;
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < row_blocks; p++) {
        float c[ROW_BLOCK] = {};
        for (int qb = 0; qb < col_blocks; qb++) {
            chunk_one_row(chunks + ((size_t)p * col_blocks + qb) * CHUNK_BYTES, x + qb * COL_BLOCK, c);
        }
        for (int i = 0; i < ROW_BLOCK; i++) {
            y[p * ROW_BLOCK + i] = float_to_bf16_rne(c[i]);
        }
    }
}

void matvec_rows(const uint8_t* chunks, int row_blocks, int cols, const uint16_t* const* xs, uint16_t* const* ys, int rows) {
    const int col_blocks = cols / COL_BLOCK;
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < row_blocks; p++) {
        std::vector<float> c((size_t)rows * ROW_BLOCK, 0.0f);
        std::vector<const uint16_t*> x_at(rows);
        for (int qb = 0; qb < col_blocks; qb++) {
            for (int r = 0; r < rows; r++) {
                x_at[r] = xs[r] + qb * COL_BLOCK;
            }
            chunk_rows(chunks + ((size_t)p * col_blocks + qb) * CHUNK_BYTES, x_at.data(), c.data(), rows);
        }
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < ROW_BLOCK; i++) {
                ys[r][p * ROW_BLOCK + i] = float_to_bf16_rne(c[(size_t)r * ROW_BLOCK + i]);
            }
        }
    }
}

}  // namespace q80_model
