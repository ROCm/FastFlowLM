// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file lfm2_acc16.hpp
/// \brief Building blocks of the prefill matmuls on mm_acc16s.xclbin
///        (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, SHARE): the control sequence, the bfp16
///        x operand, the Q4_1 -> Q4_K weight conversion and the host thread pool.
///
///   args   y  bf16 [rows][Dout], or for the GLU (act 5) the next matmul's x (hid_bytes)
///          x  bfp16, per 8 rows x 8 columns one 72-byte tile (per row: exponent byte + 8 int8)
///          w  Q4_K blocks of 32 rows x 256 columns, in `pairs` of two row blocks
///
/// \note pack16u and gen_mm follow muse_glimmer_acc16.hpp, copied under this engine's namespace
///       (engines share no inline code, see -Wl,-Bsymbolic-functions).
#pragma once
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#include <immintrin.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

namespace lfm2_acc16 {

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------
static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t BLOCK_ROWS = 32, PAIR_ROWS = 64;
static constexpr size_t Q41_BLOCK_BYTES = 5120;   // bf16 scales[256], bf16 mins[256], 2 planes of nibbles
static constexpr size_t Q4K_BLOCK_BYTES = 4736;   // u8 s[256], u8 m[256], nibbles, bf16 S[32], bf16 M[32]
static constexpr uint32_t TILE_BYTES = 72;

// GLU output as the next x: 72 KB per (256 rows, 256-channel slice), then one scratch tail
static constexpr uint32_t HID_REGION_BYTES = 72 * 1024;
static constexpr uint32_t HID_SCRATCH_WORDS = 184 * 4 * 32;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }
inline size_t hid_bytes(size_t rows, uint32_t channels) {
    return rows / 256 * (channels / K_SLICE) * HID_REGION_BYTES + HID_SCRATCH_WORDS * 4;
}
/// bytes of a rows x cols weight matrix in Q4_K
inline size_t q4k_bytes(size_t rows, size_t cols) { return rows / BLOCK_ROWS * (cols / K_SLICE) * Q4K_BLOCK_BYTES; }

// ---------------------------------------------------------------------------
// Host threads
// ---------------------------------------------------------------------------
/// threads of the host steps: the whole machine (FLM_PREFILL_THREADS overrides)
inline int prefill_threads() {
    static const int count = [] {
        int n = (int)std::thread::hardware_concurrency();
        if (const char* env = std::getenv("FLM_PREFILL_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = v;
        }
        return n < 1 ? 1 : n;
    }();
    return count;
}

/// \brief Threads that sleep between jobs.
/// \note Not OpenMP: its spinning team would starve the threads that feed the NPU, and the Windows
///       build has no OpenMP.
class host_pool {
public:
    explicit host_pool(int threads) : T(std::max(1, threads)) {
        for (int t = 1; t < T; t++) workers.emplace_back([this, t] { _work(t); });
    }
    ~host_pool() {
        stop.store(true);
        generation.fetch_add(1, std::memory_order_release);
        generation.notify_all();
        for (std::thread& w : workers) w.join();
    }
    host_pool(const host_pool&) = delete;
    host_pool& operator=(const host_pool&) = delete;

    /// \brief f(begin, end) over [0, n) in equal contiguous parts; returns when all are done
    /// \note f must not call run().
    template <typename F>
    void run(int64_t n, F&& f) {
        using Fn = std::remove_reference_t<F>;
        if (n <= 0) return;
        if (T == 1 || n == 1) {
            f((int64_t)0, n);
            return;
        }
        std::lock_guard<std::mutex> lock(busy);
        job = [](void* ctx, int64_t b, int64_t e) { (*static_cast<Fn*>(ctx))(b, e); };
        job_ctx = (void*)std::addressof(f);
        job_n = n;
        pending.store(T - 1, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_release);
        generation.notify_all();
        _part(0);
        for (int left; (left = pending.load(std::memory_order_acquire)) != 0;) {
            pending.wait(left, std::memory_order_acquire);
        }
    }

private:
    void _part(int p) const {
        const int64_t b = job_n * p / T, e = job_n * (p + 1) / T;
        if (b < e) job(job_ctx, b, e);
    }
    void _work(int t) {
        uint32_t seen = 0;
        for (;;) {
            generation.wait(seen, std::memory_order_acquire);
            seen = generation.load(std::memory_order_acquire);
            if (stop.load()) return;
            _part(t);
            if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) pending.notify_one();
        }
    }

    const int T;
    std::vector<std::thread> workers;
    std::atomic<uint32_t> generation{0};
    std::atomic<int> pending{0};
    std::atomic<bool> stop{false};
    std::mutex busy;
    void (*job)(void*, int64_t, int64_t) = nullptr;
    void* job_ctx = nullptr;
    int64_t job_n = 0;
};

/// made on first use; one prefill runs at a time, so one pool serves it
inline host_pool& prefill_pool() {
    static host_pool pool(prefill_threads());
    return pool;
}

// ---------------------------------------------------------------------------
// The bfp16 x operand
// ---------------------------------------------------------------------------
/// 16 bf16 values as fp32 bit patterns (low halves zero)
inline __m512i bf16_bits(const bf16* src) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    return _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16);
}

/// fp32 values cut to bf16, the way the engine's bf16 helpers do it
inline __m512i truncate_to_bf16(__m512 v) {
    return _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32((int)0xFFFF0000));
}

/// Two bfp16 blocks of 9 bytes from 16 values: per 8 values the largest exponent e and the
/// mantissas round(v * 2^(133 - e)); a block with e < 6 is zero.
inline void pack16u(__m512i u, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min = _mm512_set1_epi32(6), e_mask = _mm512_set1_epi32(0xFF), bias = _mm512_set1_epi32(260);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(u), scale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i mantissas = _mm512_maskz_cvtsepi32_epi8(live, q);
    const __m512i exponents = _mm512_maskz_mov_epi32(live, e);
    const uint64_t m0 = (uint64_t)_mm_cvtsi128_si64(mantissas);
    const uint64_t m1 = (uint64_t)_mm_extract_epi64(mantissas, 1);
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(exponents));
    std::memcpy(d0 + 1, &m0, 8);
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(exponents, 2));
    std::memcpy(d1 + 1, &m1, 8);
}

/// where row l starts in an x operand of Din columns
inline uint8_t* x_row(uint8_t* x, size_t l, uint32_t Din) {
    return x + (l / 8) * x_bytes(8, Din) + (l % 8) * 9;
}

/// values 16 j .. 16 j + 15 of the row that starts at `row`
inline void pack_at(uint8_t* row, size_t j, __m512i bits) {
    uint8_t* d0 = row + j * 2 * TILE_BYTES;
    pack16u(bits, d0, d0 + TILE_BYTES);
}

/// a whole bf16 row (n a multiple of 16)
inline void pack_row(uint8_t* row, const bf16* src, size_t n) {
    for (size_t j = 0; j < n / 16; j++) pack_at(row, j, bf16_bits(src + j * 16));
}

// ---------------------------------------------------------------------------
// Q4_1 -> Q4_K
// ---------------------------------------------------------------------------
/// \brief One 32 x 256 block. The Q4_1 weight d * q (q signed, no min) becomes
///        S * s * u - 8 S * m with a power-of-two S per row, so the kernel's bf16 steps are exact.
///        m < s marks a negative d (m == s a positive one): layer.xclbin gets q back from it.
/// \return false (nothing written) if the block has a min, which Q4_K cannot take from here
inline bool repack_block(const uint8_t* src, uint8_t* dst) {
    uint16_t scales[256], mins[256];
    std::memcpy(scales, src, sizeof(scales));
    std::memcpy(mins, src + sizeof(scales), sizeof(mins));
    for (int i = 0; i < 256; i++) {
        if (mins[i] & 0x7FFF) return false;
    }
    auto value = [](uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); };

    uint8_t* s_out = dst;
    uint8_t* m_out = dst + 256;
    uint16_t* S_out = reinterpret_cast<uint16_t*>(dst + 512 + 4096);
    uint16_t* M_out = S_out + BLOCK_ROWS;
    for (int r = 0; r < 32; r++) {
        float top = 0.0f;
        for (int g = 0; g < 8; g++) top = std::max(top, std::fabs(value(scales[g * 32 + r])));
        const float S = std::ldexp(1.0f, (top > 0.0f ? std::ilogb(top) : 0) - 7);
        for (int g = 0; g < 8; g++) {
            const float d = value(scales[g * 32 + r]);
            const float s = std::min(std::nearbyint(std::fabs(d) / S), 255.0f);
            float m = s;
            if (d < 0.0f && s > 0.0f) m = std::min(std::nearbyint(7.0f * std::fabs(d) / (8.0f * S)), s - 1.0f);
            s_out[g * 32 + r] = (uint8_t)s;
            m_out[g * 32 + r] = (uint8_t)m;
        }
        S_out[r] = (uint16_t)(std::bit_cast<uint32_t>(S) >> 16);
        M_out[r] = (uint16_t)(std::bit_cast<uint32_t>(-8.0f * S) >> 16);
    }

    // signed q to unsigned u: q + 8 for a positive scale, 7 - q for a negative one (an XOR of the nibble)
    const uint8_t* plane0 = src + 1024;
    const uint8_t* plane1 = plane0 + 256 * 8;
    uint8_t* q_out = dst + 512;
    for (int g = 0; g < 8; g++) {
        uint8_t flip[16];
        for (int k = 0; k < 16; k++) {
            const uint8_t even = (scales[g * 32 + 2 * k] & 0x8000) ? 0x7 : 0x8;
            const uint8_t odd = (scales[g * 32 + 2 * k + 1] & 0x8000) ? 0x7 : 0x8;
            flip[k] = (uint8_t)(even | (odd << 4));
        }
        const __m128i mask = _mm_loadu_si128(reinterpret_cast<const __m128i*>(flip));
        for (int c = g * 32; c < g * 32 + 32; c++) {
            const __m128i column = _mm_unpacklo_epi64(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(plane0 + c * 8)),
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(plane1 + c * 8)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_out + c * 16), _mm_xor_si128(column, mask));
        }
    }
    return true;
}

/// \brief One block of a true Q4_1 tensor (w = scale * u + min with scale >= 0 >= min): the
///        nibbles stay, scale and -min become 8 bit with a power-of-two S and -M per row.
/// \return false if a group has a negative scale or a positive min
inline bool requantize_block(const uint8_t* src, uint8_t* dst) {
    uint16_t scales[256], mins[256];
    std::memcpy(scales, src, sizeof(scales));
    std::memcpy(mins, src + sizeof(scales), sizeof(mins));
    auto value = [](uint16_t b) { return std::bit_cast<float>((uint32_t)b << 16); };
    auto step = [](float top) { return std::ldexp(1.0f, (top > 0.0f ? std::ilogb(top) : 0) - 7); };
    auto bits = [](float v) { return (uint16_t)(std::bit_cast<uint32_t>(v) >> 16); };

    uint8_t* s_out = dst;
    uint8_t* m_out = dst + 256;
    uint16_t* S_out = reinterpret_cast<uint16_t*>(dst + 512 + 4096);
    uint16_t* M_out = S_out + BLOCK_ROWS;
    for (int r = 0; r < 32; r++) {
        float top_s = 0.0f, top_m = 0.0f;
        for (int g = 0; g < 8; g++) {
            const float scale = value(scales[g * 32 + r]), low = value(mins[g * 32 + r]);
            if (!(scale >= 0.0f && low <= 0.0f)) return false;
            top_s = std::max(top_s, scale);
            top_m = std::max(top_m, -low);
        }
        const float S = step(top_s), M = step(top_m);
        for (int g = 0; g < 8; g++) {
            s_out[g * 32 + r] = (uint8_t)std::min(std::nearbyint(value(scales[g * 32 + r]) / S), 255.0f);
            m_out[g * 32 + r] = (uint8_t)std::min(std::nearbyint(-value(mins[g * 32 + r]) / M), 255.0f);
        }
        S_out[r] = bits(S);
        M_out[r] = bits(-M);
    }

    const uint8_t* plane0 = src + 1024;
    const uint8_t* plane1 = plane0 + 256 * 8;
    uint8_t* q_out = dst + 512;
    for (int c = 0; c < 256; c++) {
        std::memcpy(q_out + c * 16, plane0 + c * 8, 8);
        std::memcpy(q_out + c * 16 + 8, plane1 + c * 8, 8);
    }
    return true;
}

/// \brief Converts `blocks` Q4_1 blocks to Q4_K, in the same order, with `convert` on each.
/// \return false if `convert` refused a block
inline bool to_q4k(const uint8_t* src, uint8_t* dst, size_t blocks, bool (*convert)(const uint8_t*, uint8_t*)) {
    std::atomic<bool> ok{true};
    prefill_pool().run((int64_t)blocks, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; b++) {
            if (!convert(src + b * Q41_BLOCK_BYTES, dst + b * Q4K_BLOCK_BYTES)) ok = false;
        }
    });
    return ok;
}

// ---------------------------------------------------------------------------
// Control sequence
// ---------------------------------------------------------------------------
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // RTP: k slices of the run
static constexpr uint32_t ACT_ADDR     = 5440;   // RTP: 0 none, 5 GLU into a bfp16 x

/// \brief y = x w for `rows` (a multiple of 512) rows.
/// \param w_offset byte offset of the matrix in the weight buffer
/// \param act 0, or 5: silu(x gate) * (x up), w holding 512-row slabs [up | gate]; Dout counts both
/// \param x_hid x is the output of an act 5 run over the same rows
/// \note A round is 512 rows x 1024 columns: core (row r, column c) computes rows 128 r .. x columns
///       128 c .., memtile c returns rows 256 (c % 2) .. x 256 columns.
inline void gen_mm(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout, size_t w_offset,
                   int act, bool x_hid = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const uint32_t slices = Din / K_SLICE;                  // at most 63 (a shim BD's iteration count)
    const bool glu = act == 5;
    const uint32_t block_words = Q4K_BLOCK_BYTES / 4;
    const uint32_t pair_words = 2 * block_words;            // two interleaved row blocks, one k slice
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;
    const uint32_t region_words = HID_REGION_BYTES / 4;
    const uint32_t scratch_word = (rows / 256) * (Dout / 512) * region_words;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++) {
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }
    }

    uint32_t round = 0;
    auto emit_round = [&](uint32_t rm, uint32_t rn) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset);
        const npu_bd_id w_bd = npu_bd_id(2 + bd_offset), scratch_bd = npu_bd_id(5 + bd_offset);

        for (uint32_t c = 0; c < 8; c++) {
            // weights of core column c: two row pairs, `pair_step` apart
            uint32_t pair = 16 * rn + 2 * c, pair_step = 1;
            if (glu) {
                const uint32_t h = 8 * rn + c;                // hidden channels 64 h ..
                pair = 16 * (h / 8) + h % 8;                  // the up pair; the gate pair is 8 further
                pair_step = 8;
            }
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4},
                {pair_words, pair_step * pair_all_k, pair_words / 4, 1}, -1, 0, false, aggressive_cache);

            // output of memtile c
            const uint32_t a = c / 2;
            const uint32_t ycol = ROUND_N * rn + 512 * (a / 2) + 256 * (a % 2);
            if (glu) {
                const uint32_t region = (2 * rm + c % 2) * (Dout / 512) + ycol / 512;
                const uint32_t y_word = region * region_words + (a % 2) * (region_words / 2);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, HID_REGION_BYTES / 32, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], scratch_bd, it_channel_0,
                    {0, 0, 0, scratch_word}, {1, 1, 1, HID_SCRATCH_WORDS}, {0, 0, 0, 1}, -1, 0, true);
            } else {
                const uint32_t y_row = ROUND_M * rm + 256 * (c % 2);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_row * Dout + ycol}, {1, 1, 256, 256}, {0, 0, Dout, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: 128 rows of x
            if (x_hid) {
                const uint32_t x_word = (2 * rm + i / 2) * slices * region_words + (i % 2) * (region_words / 2);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 32, 4, 4 * TILE_BYTES / 4},
                    {region_words, 4 * TILE_BYTES / 4, HID_REGION_BYTES / 32, 1});
            } else {
                const uint32_t x_word = (64 * rm + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4},
                    {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0) {
            for (uint32_t c = 0; c < 8; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                if (glu) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        }
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    if (rounds_m > 1 && rounds_n > 1) {
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            for (uint32_t rm = 0; rm < rounds_m; rm++) emit_round(rm, rn);
        }
    } else {
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            for (uint32_t rn = 0; rn < rounds_n; rn++) emit_round(rm, rn);
        }
    }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (glu) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace lfm2_acc16
