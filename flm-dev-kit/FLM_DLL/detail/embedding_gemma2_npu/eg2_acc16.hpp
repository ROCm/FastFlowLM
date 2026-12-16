// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file eg2_acc16.hpp
/// \brief host side of the embedding_gemma2 matmul (FLM_Xclbin/Embedding_Gemma2/mm_eg2, MODEL_TYPE
///        TEXT_W16_GEGLU: the engine's copy of the w16 part of its host/seq_gen.hpp, keep in sync): bfp16 weight
///        tiles retiled once at load from the package's bfp16 blocks, the x operand in bfp16 from DDR, bf16 partial
///        sums between 256-k slices.
///          arg 0: y  bf16 [rows][pitch] (or, act 5, the hidden channels as the next mm's x: x_bytes; act 6, y as x)
///          arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8),
///                    see pack_group
///          arg 2: w  w16 layout (retile_w16)
///        A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
///        columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
#include <cassert>
#include <cstdint>
#include <algorithm>
#include <array>
#include <cstring>
#include <immintrin.h>
#include <utility>
#include <vector>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"

namespace eg2_acc16 {

// RTP addresses (build/TEXT_W16_GEGLU/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 2 tanh GELU (bf16), 5 GEGLU -> bfp16 x, 6 none -> bfp16 x,
                                                 // 7 clamp-silu-clamp -> bfp16 x (bounds: the 4 floats after act)

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;

/// one more round per row block in a single BD set (the weights and y step per repeat; off: EG2_NO_GROUP=1)
inline bool group_rounds = true;
// weights resident over the row blocks of a body where they fit the ring (n outer); off: the A/B baseline
inline bool resident_rounds = true;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

/// 16 consecutive bf16 values -> two bfp16 blocks (9 B each) at d0 and d1. Per 8 values the largest biased exponent
/// e, mantissas round(v x 2^(133 - e)) saturated to int8 (round to nearest even); a block with e < 6 is zero.
/// Bit-exact with the unit's acc16::pack_block.
inline void pack16(const uint16_t* src, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min = _mm512_set1_epi32(6), e_mask = _mm512_set1_epi32(0xFF), bias = _mm512_set1_epi32(260);
    const __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)src)), 16);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    // the largest exponent of each 8 lanes
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(u), scale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    alignas(16) uint8_t m[16];
    _mm_store_si128((__m128i*)m, _mm512_maskz_cvtsepi32_epi8(live, q));
    alignas(64) uint32_t ev[16];
    _mm512_store_si512(ev, _mm512_maskz_mov_epi32(live, e));
    d0[0] = (uint8_t)ev[0];
    memcpy(d0 + 1, m, 8);
    d1[0] = (uint8_t)ev[8];
    memcpy(d1 + 1, m + 8, 8);
}

/// 8 rows of x (bf16 bits, row r at x + r * stride) -> their x_bytes(8, Din) bytes of the x operand (Din % 16 == 0)
inline void pack_group(uint8_t* dst, const uint16_t* x, size_t stride, uint32_t Din) {
    const uint32_t kt_n = Din / 8;
    for (uint32_t r = 0; r < 8; r++) {
        const uint16_t* src = x + r * stride;
        uint8_t* d = dst + r * 9;
        for (uint32_t kt = 0; kt < kt_n; kt += 2, src += 16, d += 2 * TILE_BYTES) pack16(src, d, d + TILE_BYTES);
    }
}

/// the inverse of pack_group: x_bytes(8, Din) bytes of x (as act 6 writes y) -> 8 rows of bf16 bits, row r at
/// x + r * stride. Exact (an entry q x 2^(e - 133) has at most 8 significant bits); blocks with e < 7 read as zero.
inline void unpack_group(uint16_t* x, size_t stride, const uint8_t* src, uint32_t Din) {
    const __m512i six = _mm512_set1_epi32(6);
    for (uint32_t r = 0; r < 8; r++) {
        uint16_t* d = x + r * stride;
        const uint8_t* s = src + r * 9;
        for (uint32_t kt = 0; kt < Din / 8; kt += 2, s += 2 * TILE_BYTES, d += 16) {
            uint64_t q0, q1;
            memcpy(&q0, s + 1, 8);
            memcpy(&q1, s + TILE_BYTES + 1, 8);
            const __m512 q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_set_epi64x((long long)q1, (long long)q0)));
            const __m512i e = _mm512_mask_set1_epi32(_mm512_set1_epi32(s[0]), 0xFF00, s[TILE_BYTES]);
            // 2^(e - 133) as fp32 bits: biased exponent e - 6
            const __m512 scale = _mm512_castsi512_ps(_mm512_maskz_slli_epi32(_mm512_cmpgt_epi32_mask(e, six), _mm512_sub_epi32(e, six), 23));
            const __m512i v = _mm512_srli_epi32(_mm512_castps_si512(_mm512_mul_ps(q, scale)), 16);
            _mm256_storeu_si256((__m256i*)d, _mm512_cvtepi32_epi16(v));
        }
    }
}

/// the value of one bfp16 block entry (e, q): q x 2^(e - 133)
inline float block_value(const uint8_t* blk, uint32_t i) {
    if (blk[0] == 0) return 0.0f;
    return (float)(int8_t)blk[1 + i] * std::ldexp(1.0f, (int)blk[0] - 133);
}

// Per 128 output columns p and 256 k slice s, two k halves of W16_HALF_BYTES: the 4 half regions of the cores' w
// (block b = columns 128 p + 32 b ..: [kt 16][n8 4] tiles of 8 weight rows x 8 k, one bfp16 block per row) followed
// by the 128 bf16 biases of the columns (zero here).
static constexpr uint32_t W16_HALF_BYTES = 4 * 16 * 4 * TILE_BYTES + 128 * 2;   // 18688
inline size_t w16_bytes(uint32_t Din, uint32_t Dout) { return (size_t)Dout / 128 * (Din / K_SLICE) * 2 * W16_HALF_BYTES; }
/// byte offset of output column `col` (a multiple of 128) in a w16 weight of Din
inline size_t w16_col_offset(uint32_t Din, uint32_t col) { return (size_t)col / 128 * (Din / K_SLICE) * 2 * W16_HALF_BYTES; }

/// src(row): the package's bfp16 blocks of weight row `row` ([Din / 8][9]: the block of k 8 i .. at 9 i; nullptr: a
/// zero row) -> dst of w16_bytes(Din, Dout). The package's blocks are the kernel's, so this only moves them.
template <typename S>
inline void retile_w16(uint8_t* dst, S&& src, uint32_t Din, uint32_t Dout) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    // one flat loop over (p, s) with a signed index: MSVC's /openmp is OpenMP 2.0 (no collapse, C3016)
    const int ps_count = (int)(Dout / 128 * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        for (uint32_t kh = 0; kh < 2; kh++) {
            uint8_t* h = dst + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES;
            for (uint32_t b = 0; b < 4; b++)
                for (uint32_t j = 0; j < 4; j++)
                    for (uint32_t r = 0; r < 8; r++) {
                        const uint8_t* row = src(128 * p + 32 * b + 8 * j + r);
                        for (uint32_t kt = 0; kt < 16; kt++) {
                            uint8_t* d = h + ((b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9;
                            if (row) memcpy(d, row + (size_t)(K_SLICE * s + 128 * kh + 8 * kt) / 8 * 9, 9);
                            else memset(d, 0, 9);
                        }
                    }
            memset(h + 4 * 16 * 4 * TILE_BYTES, 0, 128 * sizeof(uint16_t));
        }
    }
}

/// the 9 B block of weight row `row`, k block k / 8, in a w16 weight of Din (the layout retile_w16 writes)
inline uint8_t* w16_block(uint8_t* w, uint32_t Din, uint32_t row, uint32_t k) {
    const uint32_t slices = Din / K_SLICE, p = row / 128, b = row % 128 / 32, j = row % 32 / 8, r = row % 8;
    const uint32_t s = k / K_SLICE, kh = k % K_SLICE / 128, kt = k % 128 / 8;
    return w + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES + ((b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9;
}

/// weight row `row` of a w16 weight of Din from Din bf16 values (Din % 16 == 0), packed as pack_group packs x
inline void pack_w16_row(uint8_t* w, uint32_t Din, uint32_t row, const uint16_t* src) {
    for (uint32_t k = 0; k < Din; k += 16) pack16(src + k, w16_block(w, Din, row, k), w16_block(w, Din, row, k + 8));
}

/// zero the bias regions of a w16 weight of Din x Dout (pack_w16_row writes only the blocks)
inline void zero_w16_bias(uint8_t* w, uint32_t Din, uint32_t Dout) {
    const size_t halves = (size_t)Dout / 128 * (Din / K_SLICE) * 2;
    for (size_t h = 0; h < halves; h++) memset(w + h * W16_HALF_BYTES + 4 * 16 * 4 * TILE_BYTES, 0, 128 * sizeof(uint16_t));
}

/// GEGLU weights (act 5): packed row r of the [up 512 | gate 512] slabs the kernel expects, as the unit's
/// acc16_pack_w16_glu reorders them: 128-row group 8 s + c holds up channels 512 s + 64 c .. then gate channels
/// 512 s + 64 c .. (the 64 hidden channels of core column c of slab s). Returns (is_gate, channel).
inline std::pair<bool, uint32_t> glu_row(uint32_t r) {
    const uint32_t g = r / 128, s = g / 8, c = g % 8, i = r % 128;
    return {i >= 64, 512 * s + 64 * c + i % 64};
}

// ---- memtile y out (MM2S1): the sequence writes its BDs (the design has none; the unit's check_y_out.py) ----
// Each memtile joins the y of its 4 cores in two buffers of 64 rows x 512 columns bf16 (buffer b: rows 64 b .. of
// the core row's 128), each filled by the 4 y in channels (one credit each on lock y_cons[b]). Per round the y
// out task sends buffer 0 then 1 (BDs MT_YOUT_BD, chained) and gives the 4 credits back to y_prod[b].
//   bf16 y: each buffer whole, row by row.
//   act 5: the kernel left the 576 B of bfp16 x of each m8 group (8 tiles: 64 hidden channels) as 4 rows x 144 B
//   at the start of its 256 B in rows 8 g .. 8 g + 3; per group the 4 cores' 576 B go out in turn: 32 tiles of
//   one m8 group, a run of the [rows / 8][H / 8][72 B] x layout.
//   act 6: the same with all 16 tiles (1152 B) of each m8 group, as 8 rows x 144 B in rows 8 g .. 8 g + 7.
static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20;
static constexpr uint32_t MT_OWN_WORDS = 0x80000 / 4, MT_OWN_LOCK = 64;   // a memtile's own memory / locks in its BDs
static constexpr uint32_t MT_Y_ADDR[2] = {0, 65536};                     // the unit's pinned y_0 / y_1
static constexpr uint32_t MT_Y_PROD[2] = {5, 6}, MT_Y_CONS[2] = {7, 8};
static constexpr uint32_t MT_YOUT_BD[2] = {46, 47}, MT_MM2S1_QUEUE = 0xA063C;
static constexpr uint32_t MT_Y_ROW_WORDS = 256, MT_Y_BUF_WORDS = 64 * MT_Y_ROW_WORDS;
static constexpr uint32_t MAX_QUEUE_REPEAT = 256;   // the start queue's repeat field: 8 bits

inline uint32_t mt_lock_word(uint32_t acq_id, int acq_ge, uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16) | (1u << 15) |
           ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_dim(uint32_t wrap, uint32_t stride) { return (wrap << 17) | (stride - 1); }
inline uint32_t mt_iter(uint32_t wrap, uint32_t stride) { return ((wrap - 1) << 17) | (stride - 1); }

// ---- memtile weights (S2MM 5 in, MM2S 2 / 3 out: the sequence writes their BDs too) ----
// Each memtile keeps a ring of MT_W_SLOTS k slices (one slice: the 2 k halves of a core column's 128 rows; the even
// core rows take half 0, the odd half 1) at MT_W_ADDR. Lock free (one credit a slot) -> e -> o: the load BD takes
// a free slot and gives it to e, the even rows' BD reads half 0 and passes it to o, the odd rows' BD reads half 1
// and frees the slot. The three BDs step one slot per run (iteration). Rounds run in one of two modes:
//   ring: every round loads its weights from DDR again (one load, e and o run per k slice);
//   resident: the weights of a set of rounds fit the ring (<= MT_W_SLOTS slices) and load once from slot 0 (the
//   ring BDs written again); the later rounds read them again through two lock-free BDs (MT_WE_BD[1] /
//   MT_WO_BD[1]). Every round before a resident set, and the replays before a load, are done first, so nothing
//   loads over weights that are still to be read.
static constexpr uint32_t MT_W_SLOTS = 8, MT_W_ADDR = 131072;           // iron/dequant_mm_aie.py w_slots
static constexpr uint32_t MT_W_FREE = 10, MT_W_E = 11, MT_W_O = 12;
static constexpr uint32_t MT_WLOAD_BD = 45, MT_WE_BD[2] = {22, 23}, MT_WO_BD[2] = {43, 44};
static constexpr uint32_t MT_S2MM5_QUEUE = 0xA062C, MT_MM2S2_QUEUE = 0xA0644, MT_MM2S3_QUEUE = 0xA064C;
static constexpr uint32_t MT_BD_VALID = 1u << 31;

/// rows a multiple of 512, Din of 256, Dout (weight rows) of 1024, or of 512 (alone or >= 1536) when not GEGLU;
/// offsets in bytes (w, x) / elements (y); y_pitch = y row pitch in elements (0: Dout)
///   act 0 none: y[:, n] = x . w[n]; act 2: tanh GELU of that, in bf16
///   act 5 GEGLU, y = the Dout / 2 hidden channels gelu_tanh(gate) * up as bfp16 x, x_bytes(rows, Dout / 2) bytes
///   at byte 2 y_offset (y_pitch unused): the next mm reads it as plain x
///   act 6: act 0's y as bfp16 x of y_pitch channels, x_bytes(rows, y_pitch) bytes at byte 2 y_offset (y_pitch and the
///   column offsets multiples of 8)
///   act 7: as act 6, of clamp(silu(clamp(y, bounds[0], bounds[1])), bounds[2], bounds[3]) (bf16 values as floats)
///   x_din: the Din x was packed with (0: Din): x_offset then picks a k window of it (x_bytes(0, k0) = k0 / 8 * 72)
/// Dout % 1024 == 512 runs the first 512 columns in tall rounds: core columns c and c + 4 take the same weights
/// and the rows of two row blocks (x of core columns 4-7 from the odd memtiles); an odd last row block runs on
/// both halves (the same values written twice).
/// mm_begin / mm_body ... / mm_end: several matmuls of one Din and act in one sequence (the rounds keep alternating
/// their BD sets across the bodies); gen_mm is one of them. mm_next between two bodies changes Din / act: it waits for
/// the outputs of the bodies so far (every core has read the old RTPs: K_div_k once the first weights of a round are
/// in, act after its last k slice), then writes the new ones before the next body's weights go out. The bodies' y, x
/// and w are run arguments (mm_args, of the 5 the kernel takes), so a body can read what an earlier one wrote.
struct mm_args { uint32_t y = 0, x = 1, w = 2; };
inline void ring_params(npu_sequence* seq);

inline void mm_params(npu_sequence* seq, const uint32_t Din, const int act, const float* bounds = nullptr) {
    assert(act != 7 || bounds);
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, Din / K_SLICE);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
            if (act == 7)
                for (uint32_t i = 0; i < 4; i++) {
                    uint32_t u;
                    std::memcpy(&u, bounds + i, 4);
                    seq->rtp_write(get_tile(row, col), ACT_ADDR + 4 + 4 * i, u);
                }
        }
    for (uint32_t b = 0; b < 2; b++) {
        const uint32_t base = (MT_OWN_WORDS + MT_Y_ADDR[b] / 4) | (b == 0 ? (MT_YOUT_BD[1] << 20) | (1u << 19) : 0);
        const uint32_t lock = mt_lock_word(MT_Y_CONS[b], 4, MT_Y_PROD[b], 4);
        // act 5: [group 8][core 4][row 4][36 words], act 6: [group 8][core 4][row 8][36 words]
        using bd_words = std::array<uint32_t, 8>;
        const uint32_t bfp_rows = act == 5 ? 4 : 8;
        const bd_words bd = act >= 5 ? bd_words{8 * 4 * bfp_rows * 36, base, mt_dim(36, 1), mt_dim(bfp_rows, MT_Y_ROW_WORDS),
                                                mt_dim(4, 64), 8 * MT_Y_ROW_WORDS - 1, 0, lock}
                                     : bd_words{MT_Y_BUF_WORDS, base, 0, 0, 0, 0, 0, lock};
        for (uint32_t col = 0; col < 8; col++)
            for (uint32_t w = 0; w < 8; w++)
                seq->rtp_write(get_tile(1, col), MT_BD_BASE + MT_BD_STRIDE * MT_YOUT_BD[b] + 4 * w, bd[w]);
    }
    ring_params(seq);
}

// the ring's load / e / o BDs: one slice (half) a run, the next slot on the next run (written: slot 0 next)
inline void ring_params(npu_sequence* seq) {
    const uint32_t slice_words = 2 * W16_HALF_BYTES / 4, half_words = slice_words / 2;
    const uint32_t w_base = MT_OWN_WORDS + MT_W_ADDR / 4, iter = mt_iter(MT_W_SLOTS, slice_words);
    const std::array<std::pair<uint32_t, std::array<uint32_t, 8>>, 3> ring = {{
        {MT_WLOAD_BD, {slice_words, w_base, 0, 0, 0, 0, iter, mt_lock_word(MT_W_FREE, 1, MT_W_E, 1)}},
        {MT_WE_BD[0], {half_words, w_base, 0, 0, 0, 0, iter, mt_lock_word(MT_W_E, 1, MT_W_O, 1)}},
        {MT_WO_BD[0], {half_words, w_base + half_words, 0, 0, 0, 0, iter, mt_lock_word(MT_W_O, 1, MT_W_FREE, 1)}},
    }};
    for (const auto& [id, bd] : ring)
        for (uint32_t col = 0; col < 8; col++)
            for (uint32_t w = 0; w < 8; w++)
                seq->rtp_write(get_tile(1, col), MT_BD_BASE + MT_BD_STRIDE * id + 4 * w, bd[w]);
}

inline void mm_begin(npu_sequence* seq, const uint32_t Din, const int act, const float* bounds = nullptr) {
    seq->clear_cmds();
    mm_params(seq, Din, act, bounds);
}

inline void mm_next(npu_sequence* seq, uint32_t& round, const uint32_t Din, const int act, const float* bounds = nullptr) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    if (round > 0)
        for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    round = 0;   // every BD is free again: the next body waits for no earlier round
    mm_params(seq, Din, act, bounds);
}

// `seq` with every run of single register writes to consecutive addresses of one block (a memtile's BDs, a shim BD
// or a core's data memory) turned into one block write: the same registers, values and order. The NPU spends about
// 55 ns per instruction, so each memtile BD written this way costs one instruction instead of 8. Runs shorter than
// 3 words stay single writes (HRX rejects shorter block writes).
inline void merge_writes(npu_sequence* seq) {
    static constexpr size_t WRITE_WORDS = 6, MIN_RUN = 3;
    // the block a register belongs to (tile bits included), or 0 if writes to it stay single
    auto block = [](uint32_t a) -> uint32_t {
        const uint32_t off = a & 0xFFFFF, tile = a & ~0xFFFFFu, row = (a >> 20) & 0x1F;
        if (off >= MT_BD_BASE && off < MT_BD_BASE + 48 * MT_BD_STRIDE) return tile | MT_BD_BASE | 1;   // all 48 BDs
        if (off >= 0x1D000 && off < 0x1D200) return tile | (off & ~0x1Fu) | 1;
        if (row >= 2 && off < 0x10000) return tile | 2;   // core data memory (RTPs)
        return 0;
    };
    auto [w, n] = seq->dump();
    std::vector<uint32_t> out(w, w + 4);
    out.reserve(n);
    uint32_t count = 0;
    size_t i = 4;
    while (i < n) {
        const uint32_t op = w[i];
        if (op != XAIE_IO_WRITE) {
            const size_t len = op == XAIE_IO_BLOCKWRITE ? w[i + 3] / 4 : op == XAIE_IO_MASKWRITE ? 7 : op == XAIE_IO_PREEMPT ? 1 : w[i + 1] / 4;
            out.insert(out.end(), w + i, w + i + len);
            i += len;
            count++;
            continue;
        }
        const uint32_t b = block(w[i + 2]);
        size_t j = i + WRITE_WORDS;
        while (b && j < n && w[j] == XAIE_IO_WRITE && w[j + 2] == w[j - WRITE_WORDS + 2] + 4 && block(w[j + 2]) == b) j += WRITE_WORDS;
        const size_t run = (j - i) / WRITE_WORDS;
        if (run < MIN_RUN) {
            out.insert(out.end(), w + i, w + j);
            count += (uint32_t)run;
        } else {
            out.insert(out.end(), {XAIE_IO_BLOCKWRITE, 0, w[i + 2], (uint32_t)(4 + run) * 4});
            for (size_t k = i; k < j; k += WRITE_WORDS) out.push_back(w[k + 4]);
            count++;
        }
        i = j;
    }
    out[2] = count;
    out[3] = (uint32_t)out.size() * 4;
    seq->from_vector(out);
}

inline void mm_end(npu_sequence* seq) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    merge_writes(seq);
}

inline void mm_body(npu_sequence* seq, uint32_t& round, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                    const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                    uint32_t y_pitch = 0, const uint32_t x_din = 0, const mm_args a = {}) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = act == 5, half = Dout % ROUND_N == 512;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && (act == 0 || act == 2 || act == 5 || act == 6 || act == 7));
    assert(Dout % ROUND_N == 0 || (half && !glu));
    assert(x_din == 0 || (x_din >= Din && x_din % 16 == 0));
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % (act >= 6 ? 8 : 2) == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t slice_words = 2 * W16_HALF_BYTES / 4;   // 9344 = 16 x 584
    // the bodies before this one are done (an earlier body's resident weights may still be read)
    if (round > 0)
        for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    round = 0;
    const uint32_t x_row8_words = (x_din ? x_din : Din) / 8 * TILE_BYTES / 4;
    const uint32_t h_row8_words = Dout / 2 / 8 * TILE_BYTES / 4;   // act 5: one m8 group of the output x
    const uint32_t y_row8_words = y_pitch / 8 * TILE_BYTES / 4;    // act 6

    // one round: per column c the weights of core column c (the 128-row group of pair `pair(c)`) and the y of
    // memtile c (rows 128 (c % 4) .. of row block rm_lo for c < 4, rm_hi above, 512 columns from `col(c)`);
    // reps > 1 (grouped): the n rounds of one row block in one BD set (x repeats; weights and y step one round per
    // repeat); load: the weights from DDR into the ring, else the resident ones again
    bool replayed = false;
    auto drain = [&] {
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round = 0;
        replayed = false;
    };
    auto emit = [&](uint32_t rm_lo, uint32_t rm_hi, auto pair, auto col, uint32_t reps, bool load) {
        if (load && replayed) drain();
        replayed = !load;
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        assert(reps <= MAX_QUEUE_REPEAT && reps * slices <= MAX_QUEUE_REPEAT);
        for (uint32_t c = 0; c < 8; c++) seq->rtp_write(get_tile(1, c), MT_MM2S1_QUEUE, ((reps - 1) << 16) | MT_YOUT_BD[0]);
        // the weights: loaded (one slot per k slice of each repeat) or read again from the ring
        for (uint32_t c = 0; c < 8; c++) {
            if (load) {
                const uint32_t runs = (reps * slices - 1) << 16;
                seq->rtp_write(get_tile(1, c), MT_S2MM5_QUEUE, runs | MT_WLOAD_BD);
                seq->rtp_write(get_tile(1, c), MT_MM2S2_QUEUE, runs | MT_WE_BD[0]);
                seq->rtp_write(get_tile(1, c), MT_MM2S3_QUEUE, runs | MT_WO_BD[0]);
            } else {
                seq->rtp_write(get_tile(1, c), MT_MM2S2_QUEUE, MT_WE_BD[1]);
                seq->rtp_write(get_tile(1, c), MT_MM2S3_QUEUE, MT_WO_BD[1]);
            }
        }
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t rm = c < 4 ? rm_lo : rm_hi;
            const uint32_t p = pair(c), group = glu ? 8 * (p / 16) + p % 16 : p / 2;
            const uint32_t w_word = (uint32_t)(w_offset / 4) + group * slices * slice_words;
            if (load)
                seq->npu_dma_memcpy_nd(4, a.w, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {reps, slices, 16, slice_words / 16}, {8 * slices * slice_words, slice_words, slice_words / 16, 1},
                    -1, 0, false, aggressive_cache);
            if (act == 5) {
                // the 16 m8 groups of rows 128 (4 rm + c % 4) .., 32 tiles each from channel col(c) / 2; a repeat
                // is 512 channels on
                const uint32_t y_word = (uint32_t)(y_offset / 2) + (64 * rm + 16 * (c % 4)) * h_row8_words + col(c) / 16 * (TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, a.y, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {reps, 1, 16, 32 * TILE_BYTES / 4}, {64 * TILE_BYTES / 4, 0, h_row8_words, 1}, -1, 0, true);
            } else if (act >= 6) {
                // the 16 m8 groups of rows 128 (4 rm + c % 4) .., 64 tiles each from channel col(c), as two runs of 32
                // (a wrap is at most 1023 words); a repeat is ROUND_N channels on
                const uint32_t y_word = (uint32_t)(y_offset / 2) + (64 * rm + 16 * (c % 4)) * y_row8_words + col(c) / 8 * (TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, a.y, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {reps, 16, 2, 32 * TILE_BYTES / 4},
                    {ROUND_N / 8 * TILE_BYTES / 4, y_row8_words, 32 * TILE_BYTES / 4, 1}, -1, 0, true);
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
                seq->npu_dma_memcpy_nd(2, a.y, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {reps, 1, 128, 512}, {ROUND_N, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 8; i++) {
            // core row i / 2 from shim i (even: its columns 0-3, odd: 4-7): 16 row groups of 8 x [k slice][group][32 tiles]
            const uint32_t rm = i % 2 ? rm_hi : rm_lo;
            const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 16 * (i / 2)) * x_row8_words;
            seq->npu_dma_memcpy_nd(4, a.x, MM2S, IT[i], x_bd, it_channel_0,
                {0, 0, 0, x_word}, {reps, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };
    // the next rounds' weights (chunks k slices) resident: the ring from slot 0, the replay BDs over the chunks
    auto make_resident = [&](uint32_t chunks) {
        assert(chunks <= MT_W_SLOTS);
        drain();
        ring_params(seq);
        const uint32_t half_words = slice_words / 2, w_base = MT_OWN_WORDS + MT_W_ADDR / 4;
        for (uint32_t h = 0; h < 2; h++) {
            const std::array<uint32_t, 8> bd = {chunks * half_words, w_base + h * half_words, mt_dim(half_words / 8, 1),
                                                mt_dim(8, half_words / 8), mt_dim(chunks, slice_words), 0, 0, MT_BD_VALID};
            for (uint32_t c = 0; c < 8; c++)
                for (uint32_t w = 0; w < 8; w++)
                    seq->rtp_write(get_tile(1, c), MT_BD_BASE + MT_BD_STRIDE * (h ? MT_WO_BD[1] : MT_WE_BD[1]) + 4 * w, bd[w]);
        }
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    if (half) {
        // tall rounds (one weight set): resident over two or more
        const bool res = resident_rounds && slices <= MT_W_SLOTS && rounds_m > 2;
        if (res) make_resident(slices);
        for (uint32_t rm = 0; rm < rounds_m; rm += 2)
            emit(rm, std::min(rm + 1, rounds_m - 1), [](uint32_t c) { return 2 * (c % 4); }, [](uint32_t) { return 0u; },
                 1, !res || rm == 0);
    }
    if (rounds_n == 0) return;
    // more than one row block and every k slice of a round in the ring: n outer, the weights of gn n rounds load
    // once (grouped: one BD set for them per row block) and stay for every row block
    if (resident_rounds && group_rounds && rounds_m > 1 && slices <= MT_W_SLOTS) {
        const uint32_t gn = std::min(rounds_n, MT_W_SLOTS / slices);
        assert(8ull * slices * slice_words < (1u << 20));
        for (uint32_t n0 = 0; n0 < rounds_n; n0 += gn) {
            const uint32_t g = std::min(gn, rounds_n - n0);
            make_resident(g * slices);
            for (uint32_t rm = 0; rm < rounds_m; rm++) {
                if (glu)
                    emit(rm, rm, [&](uint32_t c) { return 16 * n0 + c; }, [&](uint32_t c) { return ROUND_N * n0 + 512 * (c / 4); },
                         g, rm == 0);
                else
                    emit(rm, rm, [&](uint32_t c) { return pair0 + 16 * n0 + 2 * c; },
                         [&](uint32_t c) { return col0 + ROUND_N * n0 + 512 * (c / 4); }, g, rm == 0);
            }
        }
        return;
    }
    // the weights' repeat stride is a 20-bit BD step; the k slices of a round set are one memtile queue push
    const bool grouped = group_rounds && rounds_n > 1 && rounds_n < 64 && 8ull * slices * slice_words < (1u << 20) &&
                         rounds_n * slices <= MAX_QUEUE_REPEAT;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (grouped) {
            if (glu)
                emit(rm, rm, [](uint32_t c) { return c; }, [](uint32_t c) { return 512 * (c / 4); }, rounds_n, true);
            else
                emit(rm, rm, [&](uint32_t c) { return pair0 + 2 * c; }, [&](uint32_t c) { return col0 + 512 * (c / 4); }, rounds_n,
                     true);
            continue;
        }
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu)
                emit(rm, rm, [&](uint32_t c) { return 16 * rn + c; }, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); }, 1,
                     true);
            else
                emit(rm, rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; },
                     [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); }, 1, true);
        }
    }
}

inline void gen_mm(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                   const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                   uint32_t y_pitch = 0, const float* bounds = nullptr) {
    uint32_t round = 0;
    mm_begin(seq, Din, act, bounds);
    mm_body(seq, round, rows, Din, Dout, w_offset, y_offset, act, x_offset, y_pitch);
    mm_end(seq);
}

}  // namespace eg2_acc16
