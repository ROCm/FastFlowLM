// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file q80_rows_model.hpp
/// \brief x86 model of the projection cores' Q8_0 math (kernels/q8_core.h), bit for bit: one row, and many rows at once
/// \note See README.md in this folder (decoding_batch).
#pragma once
#include <cstdint>
#include <vector>

namespace q80_model {

constexpr int ROW_BLOCK = 32;
constexpr int COL_BLOCK = 256;
constexpr int GROUP = 32;
constexpr int CHUNK_BYTES = 8704;

float bf16_bits_to_float(uint16_t bits);
uint16_t float_to_bf16_rne(float value);

/// c[0..31] += one Q8_0 chunk times x (256 bf16), in _Q80_x_bf16's order: convert inside the column loop, sums kept
void chunk_one_row(const uint8_t* chunk, const uint16_t* x, float* c);

/// c[r * 32 + i] += one Q8_0 chunk times xs[r], in _Q80_rows_any's order: per group, convert once, then every row
void chunk_rows(const uint8_t* chunk, const uint16_t* const* xs, float* c, int rows);

/// y (rows_out bf16) = W x for a matrix stored as raw q4nx Q8_0 chunks (row_block * col_blocks + col_block), one row
void matvec_one_row(const uint8_t* chunks, int row_blocks, int cols, const uint16_t* x, uint16_t* y);

/// the same for `rows` x vectors through chunk_rows (ys[r] gets row r's output)
void matvec_rows(const uint8_t* chunks, int row_blocks, int cols, const uint16_t* const* xs, uint16_t* const* ys, int rows);

}  // namespace q80_model
