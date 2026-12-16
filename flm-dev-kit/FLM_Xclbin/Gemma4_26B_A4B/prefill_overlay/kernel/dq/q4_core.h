// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __Q4_CORE_H__
#define __Q4_CORE_H__
#include "aie_kernel_utils.h"
#include "common.hpp"

/// bf16 has an 8 bit exponent and a 7 bit mantissa, so the [128, 256) binade has
/// an ulp of exactly 1: the bit pattern 0x4300 | v *is* the number 128 + v, for
/// every v in [0, 15].  A uint4 -> bf16 conversion is therefore just byte
/// placement -- unpack the nibbles to bytes and zip 0x43 in as the high byte --
/// instead of aie::to_float's convert chain through the accumulator files.  The
/// weights come out biased by 128, which the caller pays back for free.
static constexpr uint8 Q4_BIASED_EXP_BYTE = 0x43;
static constexpr int   NIBBLE_BIAS        = 128;

template <unsigned N>
static inline __attribute__((always_inline)) aie::vector<bf16, N> _q4_biased_bf16(
    aie::vector<uint8, N> nibble_bytes,
    aie::vector<uint8, N> bias_bytes
) {
    // little endian: low byte is the nibble, high byte the 0x43 exponent field
    return aie::vector_cast<bf16>(
        aie::concat(aie::interleave_zip(nibble_bytes, bias_bytes, 1)));
}

/// @brief Dequantize one *relaid* Q4_K weight block into bfp16 mmul B tiles (transposed, ready to multiply).
///
/// Format (see FLM_Q4NX_Converter/quant.md): a super-block is 256 weights of one
/// row -- here exactly one block row -- split into 8 groups of GGML_GROUP_SIZE.
/// Per group it stores a uint8 scale s' and a uint8 min m'; per super-block a
/// bf16 S' and a bf16 M'. The converter stores M' already negated, so the
/// dequantized weight is
///
///     w = S' s'_j q  +  M' m'_j
///
/// The prefill reads the decode weight buffers in place (no second copy), and
/// the engine relays every projection block for its decode kernel
/// (`q4k_relayout_for_mmul`, FLM_DLL/detail/gemma4_moe_npu/gemma4_moe_npu_def.hpp):
///
///     qs      [k step 16][t 2][16 columns][CORE_ROWS / 2 bytes]  column = 16 k + c
///     scales  [h 2][t 2][a 4][CORE_ROWS]                          group  = 4 h + a
///     mins, S, M                                                  not moved
///
/// with t selecting rows CORE_ROWS t .. CORE_ROWS t + CORE_ROWS - 1: exactly one
/// core's share of the block, so core `row` reads only its own t and a single
/// 512 bit load is MM_BLK columns x CORE_ROWS rows, both of the core's n blocks.
///
/// The output is what ../../../dequant_mm_bfp16_rtm2_glu_512x512x512/kernel/q4_core.h
/// (_Q4_K_bfp16, the plain-order reader) writes, tile for tile and with the same
/// rounding chain (bf16 round, 8x8 transpose, bfp16 conversion):
/// region[kt * 2 + (0: rows row..row+7, 1: rows row+8..row+15)], each the 8 n x 8 k
/// block transposed (n major), the operand layout of mac_8x8_8x8T.
///
/// @param w_region    bfp16 output tiles of this core's n pair
/// @param qw_buffer   the packed block, relaid
/// @param row         first row this core owns (0 or CORE_ROWS); it writes CORE_ROWS of them
void _Q4_K_bfp16_relaid(
    bfp16ebs8* w_region,
    uint8* qw_buffer,
    int row
) {
    static constexpr int GROUPS_PER_ROW   = QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE;
    static constexpr int SCALES_BYTES     = QXNX_ROW_BLOCK_SIZE * GROUPS_PER_ROW;
    static constexpr int MINS_BYTES       = SCALES_BYTES;
    static constexpr int QS_BYTES         = QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE / 2;

    // the row pair splits the block in half, so a core owns this many rows
    static constexpr int CORE_ROWS        = QXNX_ROW_BLOCK_SIZE / 2;
    // aie::mmul<8, 8, 8> B tile: 8 k rows x 8 n columns, n fastest
    static constexpr int MM_BLK           = 8;
    static constexpr int LANES            = MM_BLK * MM_BLK;
    // one 512 bit load is 128 nibbles = MM_BLK columns of one core's CORE_ROWS
    static constexpr int NIBBLES_PER_LOAD = 128;
    // a relaid qs chunk: COLS_PER_CHUNK columns of one t, CORE_ROWS rows each
    static constexpr int CHUNK_COL_BYTES  = CORE_ROWS / 2;
    static constexpr int COLS_PER_CHUNK   = 16;
    static constexpr int CHUNK_BYTES      = COLS_PER_CHUNK * CHUNK_COL_BYTES;
    static constexpr int LOADS_PER_CHUNK  = COLS_PER_CHUNK / MM_BLK;
    static constexpr int CHUNKS_PER_GROUP = GGML_GROUP_SIZE / COLS_PER_CHUNK;

    // a block is exactly one super-block, so there is one S'/M' per row
    static_assert(QXNX_COL_BLOCK_SIZE == 256);
    static_assert(PARALLEL_ROWS == QXNX_ROW_BLOCK_SIZE);
    // one load must be whole columns of this core's half, and a whole tile pair
    static_assert(NIBBLES_PER_LOAD == MM_BLK * CORE_ROWS);
    static_assert(CORE_ROWS == 2 * MM_BLK);
    static_assert(LOADS_PER_CHUNK == 2);
    static_assert(CHUNKS_PER_GROUP == 2);

    uint8* it_min   = qw_buffer + SCALES_BYTES;
    bf16*  p_S      = (bf16*)(qw_buffer + SCALES_BYTES + MINS_BYTES + QS_BYTES);
    bf16*  p_M      = p_S + QXNX_ROW_BLOCK_SIZE;

    // this core's half of the block: t = 0 reads rows 0..CORE_ROWS-1, t = 1 the
    // rest.  Our chunks are every other one, so the walk below steps over the
    // partner core's chunk after each of ours.
    const int t = row / CORE_ROWS;
    uint8* it_scale = qw_buffer + t * (CORE_ROWS * GROUPS_PER_ROW / 2);
    uint4* it_quant = (uint4*)(qw_buffer + SCALES_BYTES + MINS_BYTES + t * CHUNK_BYTES);

    aie::vector<bf16, CORE_ROWS> a_S = aie::load_v<CORE_ROWS>(p_S + row);
    aie::vector<bf16, CORE_ROWS> a_M = aie::load_v<CORE_ROWS>(p_M + row);

    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(w_region);

    const aie::vector<uint8, LANES> bias_bytes =
        aie::broadcast<uint8, LANES>(Q4_BIASED_EXP_BYTE);

    // One aligned load = MM_BLK columns x CORE_ROWS rows, column major.  A
    // single unzip of MM_BLK-element groups splits it by row into this core's
    // two n blocks, each a [k % 8][n % 8] tile (the plain reader's lo / hi).
    // The unzip is an element permutation, so run it in the byte domain and
    // widen to bf16 only at the end.
    auto load_tile_pair = [&]() {
        aie::vector<uint4, NIBBLES_PER_LOAD> q_raw = aie::load_v<NIBBLES_PER_LOAD>(it_quant);
        it_quant += NIBBLES_PER_LOAD / 2; // uint4* steps two nibbles

        aie::vector<uint8, NIBBLES_PER_LOAD> q_bytes = aie::unpack(q_raw);
        auto blks = aie::interleave_unzip(q_bytes.template extract<LANES>(0),
                                          q_bytes.template extract<LANES>(1),
                                          MM_BLK);
        return std::make_pair(_q4_biased_bf16(aie::transpose(blks.first, MM_BLK, MM_BLK),  bias_bytes),
                              _q4_biased_bf16(aie::transpose(blks.second, MM_BLK, MM_BLK), bias_bytes));
    };

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(GROUPS_PER_ROW, GROUPS_PER_ROW)
    for (int sub_chunk = 0; sub_chunk < GROUPS_PER_ROW; sub_chunk++) {
        // group g = 4 h + a sits at [h][t][a], and this core's t is fixed, so
        // h = g / 4 steps by (2 halves x 4 x CORE_ROWS) and a = g % 4 by CORE_ROWS
        const int h = sub_chunk / 4, a = sub_chunk % 4;
        const int scale_off = (h * 2 * 4 + a) * CORE_ROWS;
        // uint8 -> bf16 is exact for every value up to 255
        aie::accum<accfloat, CORE_ROWS> s_acc;
        s_acc.from_vector(aie::to_float(
            aie::load_v<CORE_ROWS>(it_scale + scale_off), 0));
        // the mins were not relaid: still [group][row], plain
        aie::accum<accfloat, CORE_ROWS> m_acc;
        m_acc.from_vector(aie::to_float(
            aie::load_v<CORE_ROWS>(it_min + sub_chunk * QXNX_ROW_BLOCK_SIZE + row), 0));

        // the effective per-group scale and min: S' s'_j and M' m'_j
        aie::vector<bf16, CORE_ROWS> a_scales =
            aie::mul(s_acc.template to_vector<bf16>(), a_S).template to_vector<bf16>();
        aie::vector<bf16, CORE_ROWS> a_mins =
            aie::mul(m_acc.template to_vector<bf16>(), a_M).template to_vector<bf16>();

        // lane n of a tile is row (row + n % 8), so each half of the metadata is
        // splatted MM_BLK times across the tile
        auto splat_rows = [](aie::vector<bf16, CORE_ROWS> v) {
            aie::vector<bf16, 2 * CORE_ROWS> v32 = aie::concat(v, v);
            aie::vector<bf16, LANES> v64 = aie::concat(v32, v32);
            auto p = aie::interleave_unzip(v64, v64, MM_BLK);
            // n-major tiles: lane 8 n + k carries row n
            return std::make_pair(aie::transpose(p.first, MM_BLK, MM_BLK), aie::transpose(p.second, MM_BLK, MM_BLK));
        };
        auto scale_vec = splat_rows(a_scales);

        auto min = splat_rows(a_mins);
        aie::accum<accfloat, LANES> base_lo;
        aie::accum<accfloat, LANES> base_hi;
        base_lo.from_vector(min.first);
        base_hi.from_vector(min.second);
        // the MAC operand is 128 + q, so every lane carries an extra
        // 128 S' s'_j; subtract it once per group, out of the tile loop.  Both
        // operands are bf16 exact and 128 is a power of two, so this is exact.
        base_lo = aie::msc(base_lo, scale_vec.first,  bfloat16(NIBBLE_BIAS));
        base_hi = aie::msc(base_hi, scale_vec.second, bfloat16(NIBBLE_BIAS));
        const aie::vector<bf16, LANES>& scale_lo = scale_vec.first;
        const aie::vector<bf16, LANES>& scale_hi = scale_vec.second;

        auto emit = [&](const aie::accum<accfloat, LANES>& base, aie::vector<bf16, LANES> q,
                        const aie::vector<bf16, LANES>& scale) {
            // w = S' s'_j (128 + q) + (M' m'_j - 128 S' s'_j), to bf16, transposed, to bfp16
            aie::vector<bf16, LANES> w = aie::mac(base, q, scale).template to_vector<bf16>();
            w_out << ::to_v64bfp16ebs8(aie::accum<accfloat, LANES>(w));
        };

        // both chunks of the group, unrolled: columns 0..7 / 8..15 of each chunk, per k block
        // the low n block, then the high one; after each chunk step over the partner core's
        // chunk of the same 16 columns (a uint4* unit is two nibbles, so one unit is one byte)
        auto qa = load_tile_pair();
        auto qb = load_tile_pair();
        it_quant += CHUNK_BYTES;
        auto qc = load_tile_pair();
        auto qd = load_tile_pair();
        it_quant += CHUNK_BYTES;
        emit(base_lo, qa.first,  scale_lo);
        emit(base_hi, qa.second, scale_hi);
        emit(base_lo, qb.first,  scale_lo);
        emit(base_hi, qb.second, scale_hi);
        emit(base_lo, qc.first,  scale_lo);
        emit(base_hi, qc.second, scale_hi);
        emit(base_lo, qd.first,  scale_lo);
        emit(base_hi, qd.second, scale_hi);
    } // end of sub_chunk
}

#endif // __Q4_CORE_H__
