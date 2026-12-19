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
/// The output is the layout ../../../dequant_mm_bfp16_rtm2_glu_512x512x512/kernel/q4_core.h
/// (_Q4_K_bfp16, the plain-order reader) writes, tile for tile:
/// region[kt * 2 + (0: rows row..row+7, 1: rows row+8..row+15)], each the 8 n x 8 k
/// block transposed (n major), the operand layout of mac_8x8_8x8T. With DQ_RT 1 (default)
/// the fp32 weight goes straight to bfp16 (one rounding); DQ_RT 0 rounds to bf16 first, as
/// the plain reader does (bit-identical tiles, ~8 % slower expert blocks).
///
/// Two loops: per group the effective scale / min are splatted to n-major tiles in
/// `scratch`, then one 512 bit load (a tile pair) per iteration, which software-pipelines
/// (~12 bundles per tile pair, bounded by the shuffle slot).
///
/// @param w_region    bfp16 output tiles of this core's n pair
/// @param qw_buffer   the packed block, relaid
/// @param row         first row this core owns (0 or CORE_ROWS); it writes CORE_ROWS of them
/// @param scratch     Q4_META_BYTES of 64 byte aligned scratch (per group: the row-splatted scale
///                    and min tiles); the caller passes its x conversion buffer, idle until barrier A
#ifndef DQ_RT
#define DQ_RT 1
#endif
static constexpr int Q4_META_BYTES = 8 * 4 * 64 * 2;
// Kept out of line. Inlined, its spilled vectors land on dequant_mm's own frame
// and the deepest call chain of the overlay (dequant_mm -> glu_out, the GELU
// epilogue) needs 3392 B. Only 3072 B of the 4 KB stack are usable, because the
// first XB x buffer takes the top 1 KB (XB_X_BELOW). Out of line the frame is
// its own, that chain needs 2880 B, and this function's own code is unchanged.
// One call per weight tile, which is hundreds of cycles of work.
__attribute__((noinline))
void _Q4_K_bfp16_relaid(
    bfp16ebs8* __restrict w_region,
    uint8* __restrict qw_buffer,
    int row,
    bf16* __restrict scratch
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

    const aie::vector<bf16, CORE_ROWS> a_S = aie::load_v<CORE_ROWS>(p_S + row);
    const aie::vector<bf16, CORE_ROWS> a_M = aie::load_v<CORE_ROWS>(p_M + row);

    // per group: scale lo, scale hi, min lo, min hi tiles (LANES bf16 each)
    static constexpr int META_ELEMS = 4 * LANES;
    static_assert(GROUPS_PER_ROW * META_ELEMS * 2 == Q4_META_BYTES);

    // lane 8 n + k of a tile is row (row + n), n < 8 for lo, n >= 8 for hi: repeat every
    // element MM_BLK times by zip doubling (1, 2, 4 element chunks)
    auto splat_rows = [](aie::vector<bf16, CORE_ROWS> v) {
        auto a = aie::interleave_zip(v, v, 1);
        aie::vector<bf16, 2 * CORE_ROWS> v2 = aie::concat(a.first, a.second);
        auto b = aie::interleave_zip(v2, v2, 2);
        aie::vector<bf16, LANES> v4 = aie::concat(b.first, b.second);
        return aie::interleave_zip(v4, v4, 4);
    };

    // phase 1: the effective per-group scale and min, S' s'_j and M' m'_j, splatted
    bf16* pm = scratch;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(GROUPS_PER_ROW, GROUPS_PER_ROW)
    for (int g = 0; g < GROUPS_PER_ROW; g++) {
        // group g = 4 h + a sits at [h][t][a], and this core's t is fixed, so
        // h = g / 4 steps by (2 halves x 4 x CORE_ROWS) and a = g % 4 by CORE_ROWS
        const int h = g / 4, a = g % 4;
        const int scale_off = (h * 2 * 4 + a) * CORE_ROWS;
        // uint8 -> bf16 is exact for every value up to 255
        aie::accum<accfloat, CORE_ROWS> s_acc;
        s_acc.from_vector(aie::to_float(aie::load_v<CORE_ROWS>(it_scale + scale_off), 0));
        // the mins were not relaid: still [group][row], plain
        aie::accum<accfloat, CORE_ROWS> m_acc;
        m_acc.from_vector(aie::to_float(aie::load_v<CORE_ROWS>(it_min + g * QXNX_ROW_BLOCK_SIZE + row), 0));
        aie::vector<bf16, CORE_ROWS> a_scales = aie::mul(s_acc.template to_vector<bf16>(), a_S).template to_vector<bf16>();
        aie::vector<bf16, CORE_ROWS> a_mins = aie::mul(m_acc.template to_vector<bf16>(), a_M).template to_vector<bf16>();
        auto sv = splat_rows(a_scales);
        auto mv = splat_rows(a_mins);
        aie::store_v(pm, sv.first);  pm += LANES;
        aie::store_v(pm, sv.second); pm += LANES;
        aie::store_v(pm, mv.first);  pm += LANES;
        aie::store_v(pm, mv.second); pm += LANES;
    }

    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(w_region);
    const aie::vector<uint8, LANES> bias_bytes = aie::broadcast<uint8, LANES>(Q4_BIASED_EXP_BYTE);
    auto emit = [&](const aie::accum<accfloat, LANES>& base, aie::vector<bf16, LANES> q,
                    aie::vector<bf16, LANES> scale) {
        // w = S' s'_j (128 + q) + (M' m'_j - 128 S' s'_j), n-major tile, to bfp16
#if DQ_RT == 0
        aie::vector<bf16, LANES> w = aie::mac(base, q, scale).template to_vector<bf16>();
        w_out << ::to_v64bfp16ebs8(aie::accum<accfloat, LANES>(w));
#else
        w_out << ::to_v64bfp16ebs8(aie::mac(base, q, scale));
#endif
    };

    // phase 2: one tile pair (one 512 bit load = MM_BLK columns x CORE_ROWS rows) per iteration.
    // Pair p: group p / 4, chunk (p / 2) % 2, load p % 2; after each of our chunks step over the
    // partner core's chunk of the same 16 columns (a uint4* unit is two nibbles: one unit, one byte).
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(4 * GROUPS_PER_ROW, 4 * GROUPS_PER_ROW)
    for (int p = 0; p < 4 * GROUPS_PER_ROW; p++) {
        const bf16* m = scratch + (p >> 2) * META_ELEMS;
        aie::vector<uint4, NIBBLES_PER_LOAD> q_raw = aie::load_v<NIBBLES_PER_LOAD>(it_quant);
        it_quant += NIBBLES_PER_LOAD / 2 + (p & 1) * CHUNK_BYTES;
        // column major [c 8][r 16]: transpose each 4 column half to [r 16][c 4], then zip
        // 4 byte runs -> [r][c 8], rows 0..7 (lo) and 8..15 (hi)
        aie::vector<uint8, NIBBLES_PER_LOAD> q_bytes = aie::unpack(q_raw);
        auto z = aie::interleave_zip(aie::transpose(q_bytes.template extract<LANES>(0), 4, 2 * MM_BLK),
                                     aie::transpose(q_bytes.template extract<LANES>(1), 4, 2 * MM_BLK), 4);
        aie::vector<bf16, LANES> s_lo = aie::load_v<LANES>(m);
        aie::vector<bf16, LANES> s_hi = aie::load_v<LANES>(m + LANES);
        aie::accum<accfloat, LANES> b_lo, b_hi;
        b_lo.from_vector(aie::load_v<LANES>(m + 2 * LANES));
        b_hi.from_vector(aie::load_v<LANES>(m + 3 * LANES));
        // the MAC operand is 128 + q, so every lane carries an extra 128 S' s'_j: subtract it
        // (both operands bf16 exact, 128 a power of two)
        b_lo = aie::msc(b_lo, s_lo, bfloat16(NIBBLE_BIAS));
        b_hi = aie::msc(b_hi, s_hi, bfloat16(NIBBLE_BIAS));
        emit(b_lo, _q4_biased_bf16(z.first, bias_bytes), s_lo);
        emit(b_hi, _q4_biased_bf16(z.second, bias_bytes), s_hi);
    }
}

#endif // __Q4_CORE_H__
