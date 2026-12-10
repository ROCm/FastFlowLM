// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_verify.cpp
/// \brief DSpark 8-row target verification, tap bookkeeping and the 8-row output head.
#include "../lfm3_npu_detail.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <immintrin.h>
#include <map>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <tuple>
#include <vector>

using namespace lfm3_dspark;

namespace {

constexpr int kVocabBlock = 32, kTilesPerColumn = 4, kColumns = 8;
constexpr int kRowsPerColumn = kVocabBlock * kTilesPerColumn, kRowsPerRound = kRowsPerColumn * kColumns;
constexpr int kOutputPerColumn = kRowsPerColumn * kBlockSize;
constexpr int kKBlocks = kHidden / lfm3_cpu::QB_COLS;
constexpr int kWWordsPerColumn = kTilesPerColumn * kKBlocks * lfm3_cpu::QB_BYTES / sizeof(bf16);
constexpr int kRounds = kVocab / kRowsPerRound;
constexpr std::array<npu_tiles, kColumns> kShimTiles{IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

constexpr int kVerifyCoresPerCol = 4, kProjectionCores = kColumns * kVerifyCoresPerCol;
constexpr int kProjectionRows = kProjectionCores * lfm3_cpu::QB_ROWS;
constexpr int kProjectionIntermediate = 7680;
constexpr uint32_t kProjectionShape = 61504; // LiquidAI/lfm3_verify_decoding/rtp_expected
constexpr uint32_t kProjectionLock = 0x1F060; // lock 6 value register (0x1F000 + 6 * 0x10)
constexpr int kConvHistory = 6, kConvTaps = kConvHistory + 1;
constexpr int kKVHeads = 4, kHeadDim = 128, kGroupHeads = 4, kKVWidth = kKVHeads * kHeadDim;
constexpr int kMaxVerifyThreads = 8;

bool profile_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("FLM_DSPARK_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

int verify_threads() {
#ifdef _OPENMP
    return std::max(1, std::min(omp_get_max_threads(), kMaxVerifyThreads));
#else
    return 1;
#endif
}

void wait_short(flm_rt::run& run, const char* label) {
#if !defined(FLM_USE_HRX)
    // Short NPU projections finish in 0.1-1.0 ms; polling briefly avoids OS interrupt wake-up overhead.
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const auto st = run.state();
        if (st == ERT_CMD_STATE_COMPLETED) return;
        if (st != ERT_CMD_STATE_NEW && st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_RUNNING &&
            st != ERT_CMD_STATE_SUBMITTED)
            break;
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(20)) break;
        _mm_pause();
    }
#endif
    flm::npu::wait_for_completion(run, label);
}

inline __m512 load_bf16_16(const uint16_t* p) {
    const __m512i u = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    return _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
}

inline void store_bf16_16(uint16_t* dst, __m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff),
        _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)));
    const __m256i h = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u, bias), 16));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), h);
}

inline __m512 round_bf16_16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff),
        _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)));
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(u, bias), _mm512_set1_epi32(static_cast<int>(0xffff0000u))));
}

// Match lfm3_cpu::rms_norm_vec exactly: bf16(bf16(x * inv_rms) * w).
void rms_norm_avx(uint16_t* dst, const uint16_t* x, const uint16_t* w, int n, float eps) {
    __m512 ss = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 v = load_bf16_16(x + i);
        ss = _mm512_fmadd_ps(v, v, ss);
    }
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / static_cast<float>(n) + eps));
    for (int i = 0; i < n; i += 16) {
        const __m512 normed = round_bf16_16(_mm512_mul_ps(load_bf16_16(x + i), inv));
        store_bf16_16(dst + i, _mm512_mul_ps(normed, load_bf16_16(w + i)));
    }
}

// Fused post-norm + residual add into `res`, optionally followed by the next block's RMSNorm into `next_out`.
void post_norm_residual_avx(const uint16_t* in, const uint16_t* post_w, uint16_t* res,
                            const uint16_t* next_w, uint16_t* next_out, float eps) {
    for (int t = 0; t < kBlockSize; ++t) {
        const uint16_t* x = in + static_cast<size_t>(t) * kHidden;
        uint16_t* r = res + static_cast<size_t>(t) * kHidden;
        __m512 ss = _mm512_setzero_ps();
        for (int i = 0; i < kHidden; i += 16) {
            const __m512 v = load_bf16_16(x + i);
            ss = _mm512_fmadd_ps(v, v, ss);
        }
        const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / static_cast<float>(kHidden) + eps));
        __m512 next_ss = _mm512_setzero_ps();
        for (int i = 0; i < kHidden; i += 16) {
            const __m512 normed = round_bf16_16(_mm512_mul_ps(load_bf16_16(x + i), inv));
            const __m512 scaled = round_bf16_16(_mm512_mul_ps(normed, load_bf16_16(post_w + i)));
            const __m512 sum = _mm512_add_ps(load_bf16_16(r + i), scaled);
            store_bf16_16(r + i, sum);
            if (next_out) {
                const __m512 rb = round_bf16_16(sum);
                next_ss = _mm512_fmadd_ps(rb, rb, next_ss);
            }
        }
        if (next_out) {
            uint16_t* out = next_out + static_cast<size_t>(t) * kHidden;
            const __m512 inv2 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(next_ss) / static_cast<float>(kHidden) + eps));
            for (int i = 0; i < kHidden; i += 16) {
                const __m512 normed = round_bf16_16(_mm512_mul_ps(load_bf16_16(r + i), inv2));
                store_bf16_16(out + i, _mm512_mul_ps(normed, load_bf16_16(next_w + i)));
            }
        }
    }
}

void conv_l8_avx(const uint16_t* bcx, const uint16_t* past, const uint16_t* taps,
                 uint16_t* output, uint16_t* candidate) {
    // bcx is [8][3 * kHidden] (b | c | x2); taps is [kConvTaps][kHidden] (oldest first).
    for (int t = 0; t < kBlockSize; ++t) {
        const uint16_t* b = bcx + static_cast<size_t>(t) * 3 * kHidden;
        const uint16_t* c = b + kHidden;
        const uint16_t* x2 = b + 2 * kHidden;
        uint16_t* bx_t = candidate + static_cast<size_t>(t) * kHidden;
        uint16_t* y_t = output + static_cast<size_t>(t) * kHidden;
        for (int d = 0; d < kHidden; d += 16) {
            const __m512 bx_new = round_bf16_16(_mm512_mul_ps(load_bf16_16(b + d), load_bf16_16(x2 + d)));
            store_bf16_16(bx_t + d, bx_new);
            __m512 acc = _mm512_mul_ps(load_bf16_16(taps + static_cast<size_t>(kConvHistory) * kHidden + d), bx_new);
            for (int k = kConvHistory - 1; k >= 0; --k) {
                const int r = t + k;
                const uint16_t* old = r < kConvHistory
                    ? past + static_cast<size_t>(r) * kHidden
                    : candidate + static_cast<size_t>(r - kConvHistory) * kHidden;
                acc = _mm512_fmadd_ps(load_bf16_16(taps + static_cast<size_t>(k) * kHidden + d), load_bf16_16(old + d), acc);
            }
            store_bf16_16(y_t + d, _mm512_mul_ps(round_bf16_16(acc), load_bf16_16(c + d)));
        }
    }
}

inline float dot_bf16_128(const uint16_t* a, const uint16_t* b) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    for (int d = 0; d < kHeadDim; d += 32) {
        s0 = _mm512_fmadd_ps(load_bf16_16(a + d), load_bf16_16(b + d), s0);
        s1 = _mm512_fmadd_ps(load_bf16_16(a + d + 16), load_bf16_16(b + d + 16), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

void attention_l8_avx(const lfm3_desc& desc, uint16_t* cache, uint32_t max_l,
                      const uint16_t* qkv, const uint16_t* x_normed, const uint16_t* gate_w,
                      const uint16_t* q_norm, const uint16_t* k_norm, const float* cos_tab, const float* sin_tab,
                      int pos, int window, uint16_t* output, std::vector<float>& score_scratch) {
    constexpr int qkv_width = kHidden + 2 * kKVWidth;
    constexpr int half = kHeadDim / 2;
    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr int kStackScores = 256 + kBlockSize;

    alignas(64) uint16_t q_buf[kBlockSize * kHidden];
    float gates[kBlockSize * kKVHeads * kGroupHeads];
    for (int t = 0; t < kBlockSize; ++t) {
        const uint16_t* x_t = x_normed + static_cast<size_t>(t) * kHidden;
        for (int h = 0; h < kKVHeads * kGroupHeads; ++h) {
            const uint16_t* gw = gate_w + static_cast<size_t>(h) * kHidden;
            __m512 acc = _mm512_setzero_ps();
            for (int d = 0; d < kHidden; d += 16) acc = _mm512_fmadd_ps(load_bf16_16(gw + d), load_bf16_16(x_t + d), acc);
            gates[t * kKVHeads * kGroupHeads + h] =
                lfm3_cpu::bf2f(lfm3_cpu::f2bf(lfm3_cpu::sigmoidf(lfm3_cpu::bf2f(lfm3_cpu::f2bf(_mm512_reduce_add_ps(acc))))));
        }
        const uint16_t* src = qkv + static_cast<size_t>(t) * qkv_width;
        const float* cs = cos_tab + static_cast<size_t>(t) * half;
        const float* sn = sin_tab + static_cast<size_t>(t) * half;
        for (int h = 0; h < kKVHeads * kGroupHeads; ++h) {
            uint16_t* qh = q_buf + static_cast<size_t>(t) * kHidden + static_cast<size_t>(h) * kHeadDim;
            rms_norm_avx(qh, src + static_cast<size_t>(h) * kHeadDim, q_norm, kHeadDim, desc.eps);
            lfm3_cpu::rope_head(qh, cs, sn, kHeadDim);
        }
        for (int kh = 0; kh < kKVHeads; ++kh) {
            uint16_t* kd = cache + desc.kv_index(false, kh, pos + t, 0, max_l);
            uint16_t* vd = cache + desc.kv_index(true, kh, pos + t, 0, max_l);
            rms_norm_avx(kd, src + kHidden + static_cast<size_t>(kh) * kHeadDim, k_norm, kHeadDim, desc.eps);
            lfm3_cpu::rope_head(kd, cs, sn, kHeadDim);
            std::memcpy(vd, src + kHidden + kKVWidth + static_cast<size_t>(kh) * kHeadDim, kHeadDim * sizeof(uint16_t));
        }
    }

    const int nthreads = verify_threads();
    const int max_span = window ? std::min(pos + kBlockSize, window) : (pos + kBlockSize);
    // Align per-thread slices to 64 bytes to avoid false sharing across threads.
    const size_t score_stride = (static_cast<size_t>(max_span) + 15u) & ~size_t(15u);
    if (max_span > kStackScores && score_scratch.size() < static_cast<size_t>(nthreads) * score_stride)
        score_scratch.resize(static_cast<size_t>(nthreads) * score_stride);

#pragma omp parallel num_threads(nthreads)
    {
        alignas(64) std::array<float, kStackScores> stack_scores;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        float* scores = max_span <= kStackScores
            ? stack_scores.data()
            : score_scratch.data() + static_cast<size_t>(tid) * score_stride;

#pragma omp for schedule(static)
        for (int idx = 0; idx < kBlockSize * kKVHeads * kGroupHeads; ++idx) {
            const int t = idx / (kKVHeads * kGroupHeads);
            const int h = idx % (kKVHeads * kGroupHeads);
            const int kh = h / kGroupHeads;
            const int end = pos + t + 1;
            const int first = window ? std::max(0, end - window) : 0;
            const int span = end - first;
            const uint16_t* q = q_buf + static_cast<size_t>(t) * kHidden + static_cast<size_t>(h) * kHeadDim;
            const uint16_t* k_base = cache + desc.kv_index(false, kh, first, 0, max_l);
            const uint16_t* v_base = cache + desc.kv_index(true, kh, first, 0, max_l);
            const size_t kv_stride = static_cast<size_t>(kKVWidth / 2);

            float max_s = -INFINITY;
            for (int j = 0; j < span; ++j) {
                const float s = scale * dot_bf16_128(q, k_base + static_cast<size_t>(j) * kv_stride);
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum = 0.0f;
            for (int j = 0; j < span; ++j) {
                const float e = std::exp(scores[j] - max_s);
                scores[j] = e;
                sum += e;
            }
            const float inv_g = gates[idx] / sum;
            __m512 o[8];
            for (int k = 0; k < 8; ++k) o[k] = _mm512_setzero_ps();
            for (int j = 0; j < span; ++j) {
                const __m512 w = _mm512_set1_ps(scores[j]);
                const uint16_t* vj = v_base + static_cast<size_t>(j) * kv_stride;
                for (int k = 0; k < 8; ++k) o[k] = _mm512_fmadd_ps(w, load_bf16_16(vj + k * 16), o[k]);
            }
            const __m512 g = _mm512_set1_ps(inv_g);
            uint16_t* dst = output + static_cast<size_t>(t) * kHidden + static_cast<size_t>(h) * kHeadDim;
            for (int k = 0; k < 8; ++k) store_bf16_16(dst + k * 16, _mm512_mul_ps(o[k], g));
        }
    }
}

void gen_projection_sequence(npu_sequence& seq, size_t offset, int cols, int rows) {
    const uint32_t blocks = static_cast<uint32_t>(cols / lfm3_cpu::QB_COLS);
    const uint32_t rounds = static_cast<uint32_t>(rows / kProjectionRows);
    constexpr uint32_t block_words = lfm3_cpu::QB_BYTES / sizeof(bf16);
    const uint32_t row_words = block_words * blocks;
    const uint32_t round_output_words = static_cast<uint32_t>(kVerifyCoresPerCol * lfm3_cpu::QB_ROWS * kBlockSize);
    const uint32_t x_words = static_cast<uint32_t>(cols) * kBlockSize;
    for (uint32_t col = 0; col < kColumns; ++col) {
        for (int row = 0; row < kVerifyCoresPerCol; ++row) {
            const auto tile = get_tile(row + 2, static_cast<int>(col));
            seq.rtp_write(tile, kProjectionShape, blocks);
            seq.rtp_write(tile, kProjectionShape + sizeof(uint32_t), rounds);
            seq.rtp_write(tile, kProjectionLock, 1);
        }
    }
    // Issue up to 4 rounds per wave (ShimDMA task queue depth = 4), reading two vblocks=2 pairs per column in place.
    constexpr uint32_t kMaxWaveRounds = 4;
    for (uint32_t r0 = 0; r0 < rounds; r0 += kMaxWaveRounds) {
        const uint32_t wr = std::min(kMaxWaveRounds, rounds - r0);
        for (uint32_t col = 0; col < kColumns; ++col) {
            seq.npu_dma_memcpy_nd(sizeof(bf16), 0, S2MM, kShimTiles[col], bd_1, it_channel_0,
                {0, 0, 0, (col * rounds + r0) * round_output_words}, {1, 1, 1, wr * round_output_words},
                {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
            for (uint32_t rr = 0; rr < wr; ++rr) {
                const uint32_t r = r0 + rr;
                const uint32_t begin = static_cast<uint32_t>(offset / sizeof(bf16) +
                    (static_cast<size_t>(r) * kProjectionCores + static_cast<size_t>(col) * kVerifyCoresPerCol) * row_words);
                seq.npu_dma_memcpy_nd(sizeof(bf16), 1, MM2S, kShimTiles[col], static_cast<npu_bd_id>(bd_2 + rr),
                    it_channel_1, {0, 0, 0, begin}, {blocks, 2, 5, 1024}, {2 * block_words, 2 * row_words, 1024, 1},
                    -1, 0, false, aggressive_cache);
            }
        }
        seq.npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, kShimTiles[3], bd_0, it_channel_0,
            {0, 0, 0, 0}, {wr, 1, x_words / 1024, 1024}, {0, 0, 1024, 1}, -1, 0, false, aggressive_cache);
        for (auto tile : kShimTiles) seq.npu_dma_wait(tile, S2MM, it_channel_0);
    }
    seq.cmds2seq();
}

void gen_lm8_sequence(npu_sequence& seq) {
    seq.npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, kShimTiles[0], bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, kHidden * (kBlockSize + 1)}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
    static_assert(kVocab % kRowsPerRound == 0);
    // Each column streams all rounds through the memtile's ping/pong buffers and emits one token.
    constexpr uint32_t output_words = kRounds * kOutputPerColumn;
    constexpr uint32_t weight_words = kRounds * kWWordsPerColumn;
    for (uint32_t col = 0; col < kColumns; ++col) {
        const auto tile = kShimTiles[col];
        seq.npu_dma_memcpy_nd(sizeof(bf16), 0, S2MM, tile, bd_1, it_channel_0,
            {0, 0, 0, col * output_words}, {1, 1, 1, output_words}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
        seq.npu_dma_memcpy_nd(sizeof(bf16), 1, MM2S, tile, bd_2, it_channel_1,
            {0, 0, 0, col * weight_words}, {1, 1, 1, weight_words}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
    }
    for (auto tile : kShimTiles) seq.npu_dma_wait(tile, S2MM, it_channel_0);
    seq.cmds2seq();
}

}  // namespace

struct block_verifier::Impl {
    explicit Impl(npu_app_manager& mgr)
        : manager(mgr),
          x(mgr.create_bo_buffer<bf16>(static_cast<size_t>(kBlockSize) * kProjectionIntermediate)),
          y(mgr.create_bo_buffer<bf16>(static_cast<size_t>(kBlockSize) * 2 * kProjectionIntermediate)) {
        for (int u = 0; u < 65536; ++u) silu[u] = lfm3_cpu::siluf(lfm3_cpu::bf2f(static_cast<uint16_t>(u)));
    }

    using shape = std::tuple<size_t, int, int>;

    flm_rt::run& get_run(buffer<u8>& weights, size_t weight_offset, int cols, int rows) {
        const auto key = shape{weight_offset, cols, rows};
        auto run = runs.find({key, &weights});
        if (run != runs.end()) return run->second;
        auto app = apps.find(key);
        if (app == apps.end()) {
            app = apps.emplace(key, manager.create_app()).first;
            gen_projection_sequence(*app->second.seq(), weight_offset, cols, rows);
        }
        return runs.emplace(std::make_pair(key, &weights), app->second.create_run(y, weights, x)).first->second;
    }

    void pack_x(const uint16_t* input, int cols) {
        auto* dst = lfm3_cpu::u16p(x.data());
        for (int col = 0; col < cols; col += 8)
            for (int t = 0; t < kBlockSize; ++t)
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(col) * kBlockSize + t * 8),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + static_cast<size_t>(t) * cols + col)));
    }

    void unpack_y(uint16_t* output, int rows) const {
        const int rounds = rows / kProjectionRows;
        const auto* src = lfm3_cpu::u16p(y.data());
        for (int col = 0; col < kColumns; ++col) {
            for (int r = 0; r < rounds; ++r) {
                for (int rc = 0; rc < kVerifyCoresPerCol; ++rc) {
                    const int core = col * kVerifyCoresPerCol + rc;
                    const size_t src_base = ((static_cast<size_t>(col) * rounds + r) * kVerifyCoresPerCol + rc) * kBlockSize * lfm3_cpu::QB_ROWS;
                    const size_t dst_col = (static_cast<size_t>(r) * kProjectionCores + core) * lfm3_cpu::QB_ROWS;
                    for (int t = 0; t < kBlockSize; ++t) {
                        const __m512i v = _mm512_loadu_si512(src + src_base + static_cast<size_t>(t) * lfm3_cpu::QB_ROWS);
                        _mm512_storeu_si512(output + static_cast<size_t>(t) * rows + dst_col, v);
                    }
                }
            }
        }
    }

    npu_app_manager& manager;
    buffer<bf16> x, y;
    std::map<shape, npu_app> apps;
    std::map<std::pair<shape, const buffer<u8>*>, flm_rt::run> runs;
    std::array<float, 65536> silu;
};

block_verifier::block_verifier(npu_xclbin_manager& manager, const std::string& xclbin)
    : impl_(std::make_unique<Impl>(*manager.register_xclbin(xclbin))) {}

block_verifier::~block_verifier() = default;

void block_verifier::run(buffer<u8>& weights, size_t weight_offset, int cols, int rows, const uint16_t* input, uint16_t* output) {
    auto& s = *impl_;
    auto& run = s.get_run(weights, weight_offset, cols, rows);
    s.pack_x(input, cols);
    s.x.sync_range_to_device_exact(0, static_cast<size_t>(kBlockSize) * cols * sizeof(bf16));
    run.start();
    wait_short(run, "lfm3 verify projection");
    s.y.sync_range_from_device_exact(0, static_cast<size_t>(rows) * kBlockSize * sizeof(bf16));
    s.unpack_y(output, rows);
}

void block_verifier::run_ffn_glu_down(buffer<u8>& weights, size_t upgate_offset, size_t down_offset,
                                      const uint16_t* input, uint16_t* output) {
    auto& s = *impl_;
    constexpr int upgate_rows = 2 * kProjectionIntermediate;
    constexpr int rounds = upgate_rows / kProjectionRows;
    auto& up_run = s.get_run(weights, upgate_offset, kHidden, upgate_rows);
    s.pack_x(input, kHidden);
    s.x.sync_range_to_device_exact(0, static_cast<size_t>(kBlockSize) * kHidden * sizeof(bf16));
    up_run.start();
    wait_short(up_run, "lfm3 verify up_gate");
    s.y.sync_range_from_device_exact(0, static_cast<size_t>(upgate_rows) * kBlockSize * sizeof(bf16));

    // Columns 0..3 hold each 512-row up slice and columns 4..7 hold its paired gate slice.
    // Fuse SwiGLU directly from s.y into packed s.x ([col/8][t][8]) for down_proj.
    const auto* y = lfm3_cpu::u16p(s.y.data());
    auto* x = lfm3_cpu::u16p(s.x.data());
    const float* silu = s.silu.data();
    for (int r = 0; r < rounds; ++r) {
        for (int c = 0; c < kColumns / 2; ++c) {
            for (int rc = 0; rc < kVerifyCoresPerCol; ++rc) {
                const uint16_t* up_blk = y + ((static_cast<size_t>(c) * rounds + r) * kVerifyCoresPerCol + rc) * kBlockSize * lfm3_cpu::QB_ROWS;
                const uint16_t* gate_blk = y + ((static_cast<size_t>(c + kColumns / 2) * rounds + r) * kVerifyCoresPerCol + rc) * kBlockSize * lfm3_cpu::QB_ROWS;
                const size_t d0 = static_cast<size_t>(r) * lfm3_desc::UP_GATE_SLICE_ROWS +
                                  (static_cast<size_t>(c) * kVerifyCoresPerCol + rc) * lfm3_cpu::QB_ROWS;
                for (int t = 0; t < kBlockSize; ++t) {
                    const uint16_t* u = up_blk + static_cast<size_t>(t) * lfm3_cpu::QB_ROWS;
                    const uint16_t* g = gate_blk + static_cast<size_t>(t) * lfm3_cpu::QB_ROWS;
                    alignas(64) uint16_t out32[32];
                    for (int half = 0; half < 2; ++half) {
                        alignas(64) float sg[16];
                        for (int j = 0; j < 16; ++j) sg[j] = silu[g[half * 16 + j]];
                        store_bf16_16(out32 + half * 16, _mm512_mul_ps(_mm512_load_ps(sg), load_bf16_16(u + half * 16)));
                    }
                    for (int q = 0; q < 4; ++q) {
                        const __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(out32 + q * 8));
                        _mm_storeu_si128(reinterpret_cast<__m128i*>(x + (d0 + static_cast<size_t>(q) * 8) * kBlockSize + t * 8), chunk);
                    }
                }
            }
        }
    }

    auto& down_run = s.get_run(weights, down_offset, kProjectionIntermediate, kHidden);
    s.x.sync_range_to_device_exact(0, static_cast<size_t>(kBlockSize) * kProjectionIntermediate * sizeof(bf16));
    down_run.start();
    wait_short(down_run, "lfm3 verify down_proj");
    s.y.sync_range_from_device_exact(0, static_cast<size_t>(kHidden) * kBlockSize * sizeof(bf16));
    s.unpack_y(output, kHidden);
}

output_head::output_head(npu_xclbin_manager& npu, const std::string& xclbin, const uint8_t* weights, const bf16* norm)
    : app_(npu.register_xclbin(xclbin)->create_app()),
      x_(app_.create_bo_buffer<bf16>(static_cast<size_t>(kHidden) * (kBlockSize + 1))),
      y_(app_.create_bo_buffer<bf16>(static_cast<size_t>(kVocab) * kBlockSize)),
      weights_(app_.create_bo_buffer<uint8_t>(static_cast<size_t>(kVocab / kVocabBlock) * kKBlocks * lfm3_cpu::QB_BYTES)) {
    // The memtile distributes four consecutive row blocks per K block. Nibbles stay unsigned Q4_1.
    size_t ix = 0;
    for (int col = 0; col < kColumns; ++col) {
        for (int round = 0; round < kRounds; ++round) {
            const int rb = (round * kColumns + col) * kTilesPerColumn;
            for (int cb = 0; cb < kKBlocks; ++cb)
                for (int r = 0; r < kTilesPerColumn; ++r, ++ix)
                    std::memcpy(weights_.data() + ix * lfm3_cpu::QB_BYTES,
                        weights + (static_cast<size_t>(rb + r) * kKBlocks + cb) * lfm3_cpu::QB_BYTES, lfm3_cpu::QB_BYTES);
        }
    }
    weights_.sync_to_device();
    std::memcpy(x_.data() + static_cast<size_t>(kHidden) * kBlockSize, norm, static_cast<size_t>(kHidden) * sizeof(bf16));
    x_.sync_to_device();
    gen_lm8_sequence(*app_.seq());
    run_ = app_.create_run(y_, weights_, x_);
}

void output_head::run_raw(const bf16* hidden) {
    auto* dst = lfm3_cpu::u16p(x_.data());
    const auto* src = lfm3_cpu::u16p(hidden);
    for (int col = 0; col < kHidden; col += 8)
        for (int t = 0; t < kBlockSize; ++t)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + static_cast<size_t>(col) * kBlockSize + t * 8),
                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + static_cast<size_t>(t) * kHidden + col)));
    x_.sync_range_to_device_exact(0, static_cast<size_t>(kHidden) * kBlockSize * sizeof(bf16));
    run_.start();
    wait_short(run_, "lfm3 lm_head_8");
    y_.sync_from_device();
}

void output_head::unpack_rows(bf16* dst, int rows) const {
    for (int col = 0; col < kColumns; ++col) {
        for (int round = 0; round < kRounds; ++round) {
            const int rb = (round * kColumns + col) * kTilesPerColumn;
            const int src = (col * kRounds + round) * kTilesPerColumn;
            for (int r = 0; r < kTilesPerColumn; ++r)
                for (int t = 0; t < rows; ++t) {
                    const __m512i v = _mm512_loadu_si512(y_.data() + (static_cast<size_t>(src + r) * kBlockSize + t) * kVocabBlock);
                    _mm512_storeu_si512(dst + static_cast<size_t>(t) * kVocab + static_cast<size_t>(rb + r) * kVocabBlock, v);
                }
        }
    }
}

buffer<bf16> output_head::run(const bf16* hidden, int rows) {
    run_raw(hidden);
    buffer<bf16> logits(static_cast<size_t>(kVocab) * rows);
    unpack_rows(logits.data(), rows);
    return logits;
}

bf16* output_head::run_unpacked(const bf16* hidden, int rows) {
    run_raw(hidden);
    if (unpacked_.size() == 0) unpacked_ = buffer<bf16>(static_cast<size_t>(kVocab) * kBlockSize);
    unpack_rows(unpacked_.data(), rows);
    return unpacked_.data();
}

void output_head::argmax(const bf16* hidden, int rows, std::array<int, kBlockSize>& out) {
    run_raw(hidden);
    std::array<float, kBlockSize> best_val;
    __m512 best_vec[kBlockSize];
    best_val.fill(-INFINITY);
    for (int t = 0; t < kBlockSize; ++t) best_vec[t] = _mm512_set1_ps(-INFINITY);
    out.fill(0);
    const auto* y = lfm3_cpu::u16p(y_.data());
    for (int col = 0; col < kColumns; ++col) {
        for (int round = 0; round < kRounds; ++round) {
            const int rb = (round * kColumns + col) * kTilesPerColumn;
            const int src = (col * kRounds + round) * kTilesPerColumn;
            for (int r = 0; r < kTilesPerColumn; ++r) {
                const int id_base = (rb + r) * kVocabBlock;
                const uint16_t* blk = y + static_cast<size_t>(src + r) * kBlockSize * kVocabBlock;
                for (int t = 0; t < rows; ++t) {
                    const uint16_t* p = blk + static_cast<size_t>(t) * kVocabBlock;
                    const __m512 v0 = load_bf16_16(p);
                    const __m512 v1 = load_bf16_16(p + 16);
                    if (_mm512_cmp_ps_mask(_mm512_max_ps(v0, v1), best_vec[t], _CMP_GE_OQ)) {
                        alignas(64) float tmp[kVocabBlock];
                        _mm512_store_ps(tmp, v0);
                        _mm512_store_ps(tmp + 16, v1);
                        for (int j = 0; j < kVocabBlock; ++j) {
                            const int id = id_base + j;
                            if (tmp[j] > best_val[t] || (tmp[j] == best_val[t] && id < out[t])) {
                                best_val[t] = tmp[j];
                                out[t] = id;
                            }
                        }
                        best_vec[t] = _mm512_set1_ps(best_val[t]);
                    }
                }
            }
        }
    }
}

speculation::speculation(const std::string& package_dir) : draft(package_dir) {
    if (const char* value = std::getenv("FLM_DSPARK_K")) {
        char* end;
        const long k = std::strtol(value, &end, 10);
        if (end != value && !*end) max_draft = static_cast<int>(std::clamp(k, 1L, static_cast<long>(kMaxDraft)));
    }
    if (const char* value = std::getenv("FLM_DSPARK_CONF")) {
        char* end;
        const float conf = std::strtof(value, &end);
        if (end != value && !*end && std::isfinite(conf)) min_confidence = std::clamp(conf, 0.0f, 1.0f);
    }
}

speculation::~speculation() = default;

void lfm3_npu::Impl::load_dspark(const std::string& package_dir) {
    if (const char* value = std::getenv("FLM_DISABLE_SPECULATION"); value && std::strcmp(value, "1") == 0) return;
    if (!weights_loaded || ctx != 0 || desc.D != kHidden || desc.vocab_size != kVocab ||
        desc.num_hidden_layers <= static_cast<uint32_t>(kTapLayers.back()))
        throw std::runtime_error("lfm3 DSpark: expected an empty LFM3-1.7B target context");
    auto next = std::make_unique<speculation>(package_dir);
    const char* mode = std::getenv("LFM3_SPEC");
    const bool host = mode && std::strcmp(mode, "host") == 0;
    const bool require_npu = mode && std::strcmp(mode, "npu") == 0;
    const auto dir = std::filesystem::path(config.exec_path) / "xclbins" / config.model_name;
    const auto overlay = dir / "dspark.xclbin";
    std::error_code ec;
    if (!host && npu && std::filesystem::exists(overlay, ec)) {
        next->draft.load_npu(*npu, overlay.string());
        header_print("FLM", "lfm3 DSpark: NPU draft projections");
    } else if (require_npu) {
        throw std::runtime_error("lfm3 DSpark: NPU draft requires " + overlay.string());
    }
    ec.clear();
    const auto lm8 = dir / "lm_head_8.xclbin";
    if (npu && std::filesystem::exists(lm8, ec))
        next->lm8 = std::make_unique<output_head>(*npu, lm8.string(), lm_head.base, final_norm.data());
    const char* verify_env = std::getenv("FLM_DSPARK_VERIFY");
    const bool disable_v8 = verify_env && std::strcmp(verify_env, "1") == 0;
    const bool require_v8 = verify_env && std::strcmp(verify_env, "8") == 0;
    ec.clear();
    const auto kernel = dir / "verify.xclbin";
    const bool compat = next->lm8 && decode_npu && desc.intermediate_size == kProjectionIntermediate &&
        desc.DH == kHeadDim && desc.num_heads == kKVHeads * kGroupHeads && desc.num_kv_heads == kKVHeads &&
        desc.conv_kernel == kConvTaps;
    if (!disable_v8 && compat && std::filesystem::exists(kernel, ec)) {
        next->verify = std::make_unique<block_verifier>(*npu, kernel.string());
        header_print("FLM", "lfm3 DSpark: 8-row NPU verify overlay");
    } else if (require_v8) {
        throw std::runtime_error("lfm3 DSpark: block verification requires matching verify.xclbin and lm_head_8.xclbin");
    }
    spec = std::move(next);
}

buffer<bf16> lfm3_npu::Impl::run_lm_head_8(const buffer<bf16>& hidden, bool on_npu) {
    if (!weights_loaded || desc.D != kHidden || desc.vocab_size != kVocab ||
        hidden.size() != static_cast<size_t>(kBlockSize) * kHidden)
        throw std::runtime_error("lfm3: lm_head_8 requires 8 hidden rows from an LFM3-1.7B target");
    if (on_npu) {
        if (!spec || !spec->lm8) throw std::runtime_error("lfm3: lm_head_8.xclbin is not loaded");
        return spec->lm8->run(hidden.data());
    }
    buffer<bf16> normalized(hidden.size());
    for (int t = 0; t < kBlockSize; ++t) {
        rms_norm_avx(lfm3_cpu::u16p(normalized.data()) + static_cast<size_t>(t) * kHidden,
                     lfm3_cpu::u16p(hidden.data()) + static_cast<size_t>(t) * kHidden,
                     lfm3_cpu::u16p(final_norm.data()), kHidden, desc.eps);
    }
    buffer<bf16> logits(static_cast<size_t>(kVocab) * kBlockSize);
    lfm3_cpu::matmul(lfm3_cpu::u16p(logits.data()), kVocab, lm_head, lfm3_cpu::u16p(normalized.data()), kHidden, kBlockSize);
    return logits;
}

bool lfm3_npu::Impl::can_verify_block() const {
    return spec && spec->verify && static_cast<uint32_t>(ctx + kBlockSize) <= MAX_L && ctx + kBlockSize <= kMaxContext;
}

struct lfm3_dspark::verify_workspace {
    static constexpr int n = kBlockSize, qkv = kHidden + 2 * kKVWidth, half = kHeadDim / 2;
    alignas(64) std::array<uint16_t, static_cast<size_t>(n) * kHidden> normed, mixed;
    alignas(64) std::array<uint16_t, static_cast<size_t>(3) * n * kHidden> band;
    std::array<std::array<float, static_cast<size_t>(n) * half>, 2> cos_tab, sin_tab;
    std::array<bool, 2> rope_ready{};
    std::vector<float> attn_scores; ///< Reused per-thread attention score scratch when span > 264.
};

void lfm3_npu::Impl::verify_embeddings(const int* ids, int rows, uint16_t* x) const {
    for (int t = 0; t < kBlockSize; ++t) {
        const int id = ids[std::min(t, rows - 1)];
        if (id < 0 || static_cast<uint32_t>(id) >= desc.vocab_size)
            throw std::runtime_error("lfm3 verify: token id out of range");
        std::memcpy(x + static_cast<size_t>(t) * kHidden,
                    lfm3_cpu::u16p(embedding.w.data()) + static_cast<size_t>(id) * kHidden,
                    static_cast<size_t>(kHidden) * sizeof(uint16_t));
    }
}

void lfm3_npu::Impl::verify_target_layer(uint32_t li, uint16_t* x, verify_workspace& work) {
    using namespace lfm3_cpu;
    constexpr int n = verify_workspace::n, qkv = verify_workspace::qkv, half = verify_workspace::half;
    auto& overlay = *spec->verify;
    auto& w = layers[li];
    for (int t = 0; t < n; ++t)
        rms_norm_avx(work.normed.data() + static_cast<size_t>(t) * kHidden,
                     x + static_cast<size_t>(t) * kHidden, u16p(w.operator_norm.data()), kHidden, desc.eps);
    if (w.is_attn()) {
        overlay.run(w.proj, desc.q_off(), kHidden, qkv, work.normed.data(), work.band.data());
        const int kind_idx = w.kind == lfm3_block_kind::sliding_attention ? 1 : 0;
        if (!work.rope_ready[kind_idx]) {
            for (int t = 0; t < n; ++t)
                desc.rope_cos_sin(w.kind, ctx + t,
                    work.cos_tab[kind_idx].data() + static_cast<size_t>(t) * half,
                    work.sin_tab[kind_idx].data() + static_cast<size_t>(t) * half);
            work.rope_ready[kind_idx] = true;
        }
        attention_l8_avx(desc, u16p(kv_cache[li].data()), MAX_L, work.band.data(), work.normed.data(),
            u16p(w.gate_proj.data()), u16p(w.q_norm.data()), u16p(w.k_norm.data()),
            work.cos_tab[kind_idx].data(), work.sin_tab[kind_idx].data(), ctx,
            kind_idx ? static_cast<int>(desc.sliding_window) : 0, work.mixed.data(), work.attn_scores);
    } else {
        overlay.run(w.proj, desc.slot0_off(), kHidden, 3 * kHidden, work.normed.data(), work.band.data());
        const size_t ci = static_cast<size_t>(conv_index[li]);
        conv_l8_avx(work.band.data(), u16p(conv_hist[ci].data()), u16p(d_taps[li].data()),
                    work.mixed.data(), spec->conv_candidate.data() + ci * n * kHidden);
    }
    overlay.run(w.proj, desc.slot1_off(), kHidden, kHidden, work.mixed.data(), work.band.data());
    post_norm_residual_avx(work.band.data(), u16p(w.post_operator_norm.data()), x,
                           u16p(w.ffn_norm.data()), work.normed.data(), desc.eps);
    overlay.run_ffn_glu_down(w.proj, desc.upgate_off(), desc.down_off(), work.normed.data(), work.mixed.data());
    post_norm_residual_avx(work.mixed.data(), u16p(w.post_ffn_norm.data()), x, nullptr, nullptr, desc.eps);
}

void lfm3_npu::Impl::verify_target_hidden(const int* ids, int rows, uint16_t* x) {
    verify_embeddings(ids, rows, x);
    ensure_conv_host();
    kv_to_host();
    auto& s = *spec;
    s.conv_candidate.resize(static_cast<size_t>(desc.num_conv_layers()) * kBlockSize * kHidden);
    if (!s.workspace) s.workspace = std::make_unique<verify_workspace>();
    auto& work = *s.workspace;
    work.rope_ready = {false, false};
    s.capture_verify_taps = begin_dspark_taps(kBlockSize);
    const auto* dump_dir = decode_dump_dir();
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t li = 0; li < desc.num_hidden_layers; ++li) {
        verify_target_layer(li, x, work);
        if (s.capture_verify_taps) {
            const int slot = dspark_tap_slot(li);
            if (slot >= 0) record_dspark_tap(slot, x, kBlockSize);
        }
        if (dump_dir) dump_decode_layer(dump_dir, li, x, rows);
    }
    if (profile_enabled()) {
        std::fprintf(stderr, "lfm3 chain8: %.3f ms at %d\n",
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), ctx);
    }
}

buffer<bf16> lfm3_npu::Impl::verify_target_block(const int* ids, int rows) {
    buffer<bf16> hidden(static_cast<size_t>(kBlockSize) * kHidden);
    try {
        verify_target_hidden(ids, rows, lfm3_cpu::u16p(hidden.data()));
        return spec->lm8->run(hidden.data());
    } catch (...) {
        finish_verify_target(0);
        throw;
    }
}

void lfm3_npu::Impl::verify8_hammer(const int* ids, int count) {
    if (!can_verify_block() || count <= 0)
        throw std::runtime_error("lfm3 verify: hammer8 needs the overlay and space for eight tokens");
    using rows = std::array<uint16_t, static_cast<size_t>(kBlockSize) * kHidden>;
    rows input;
    verify_embeddings(ids, kBlockSize, input.data());
    ensure_conv_host();
    kv_to_host();
    spec->conv_candidate.resize(static_cast<size_t>(desc.num_conv_layers()) * kBlockSize * kHidden);
    if (!spec->workspace) spec->workspace = std::make_unique<verify_workspace>();
    auto& work = *spec->workspace;
    work.rope_ready = {false, false};
    std::vector<uint32_t> selected;
    for (auto kind : {lfm3_block_kind::conv, lfm3_block_kind::full_attention, lfm3_block_kind::sliding_attention}) {
        const auto layer = std::find(desc.kinds.begin(), desc.kinds.end(), kind);
        if (layer != desc.kinds.end()) selected.push_back(static_cast<uint32_t>(layer - desc.kinds.begin()));
    }
    std::vector<rows> reference(selected.size(), input);
    try {
        for (size_t i = 0; i < selected.size(); ++i) verify_target_layer(selected[i], reference[i].data(), work);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < count; ++i) {
            rows actual = input;
            const size_t slot = static_cast<size_t>(i) % selected.size();
            verify_target_layer(selected[slot], actual.data(), work);
            if (actual != reference[slot])
                throw std::runtime_error("lfm3 verify: hammer8 mismatch on dispatch " + std::to_string(i + 1));
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::printf("hammer8: %d bit-identical layer runs across %zu layers, %.3f ms/layer\n",
                    count, selected.size(), ms / count);
    } catch (...) {
        finish_verify_target(0);
        throw;
    }
    finish_verify_target(0);
}

void lfm3_npu::Impl::finish_verify_target(int keep) {
    using lfm3_cpu::u16p;
    for (uint32_t li = 0; li < desc.num_hidden_layers; ++li) {
        if (layers[li].is_attn()) {
            if (keep == kBlockSize) continue;
            auto* kv = u16p(kv_cache[li].data());
            for (bool value : {false, true})
                for (uint32_t band : {0u, desc.num_kv_heads / 2})
                    std::fill_n(kv + desc.kv_index(value, band, ctx + keep, 0, MAX_L),
                                static_cast<size_t>(kBlockSize - keep) * (desc.DK / 2), uint16_t{0});
        } else if (keep > 0) {
            const size_t ci = static_cast<size_t>(conv_index[li]);
            auto* prev = u16p(conv_hist[ci].data());
            const auto* next = spec->conv_candidate.data() + ci * kBlockSize * kHidden;
            // Each row at offset keep + row in [history | candidate] becomes the next history.
            for (int row = 0; row < kConvHistory; ++row) {
                const int source = keep + row;
                const auto* bx = source < kConvHistory
                    ? prev + static_cast<size_t>(source) * kHidden
                    : next + static_cast<size_t>(source - kConvHistory) * kHidden;
                std::memcpy(prev + static_cast<size_t>(row) * kHidden, bx, static_cast<size_t>(kHidden) * sizeof(uint16_t));
            }
        }
    }
    ctx += keep;
    if (spec->capture_verify_taps) spec->tap_length = ctx;
    spec->capture_verify_taps = false;
    note_context();
}

buffer<bf16> lfm3_npu::Impl::verify8_forward(const int* ids, int rows) {
    if (!can_verify_block() || rows < 1 || rows > kBlockSize)
        throw std::runtime_error("lfm3 verify: unavailable overlay or insufficient context space for eight rows");
    auto logits = verify_target_block(ids, rows);
    finish_verify_target(rows);
    return logits;
}

bool lfm3_npu::Impl::begin_dspark_taps(int rows) {
    if (!spec || rows > kMaxContext - ctx) return false;
    rewind_dspark_taps(ctx);
    if (spec->tap_length != ctx) return false;
    spec->taps.resize(static_cast<size_t>(ctx + rows) * kTapWidth);
    return true;
}

int lfm3_npu::Impl::dspark_tap_slot(int layer) {
    const auto slot = std::find(kTapLayers.begin(), kTapLayers.end(), layer);
    return slot == kTapLayers.end() ? -1 : static_cast<int>(slot - kTapLayers.begin());
}

void lfm3_npu::Impl::record_dspark_tap(int slot, const uint16_t* values, int rows) {
    uint16_t* dst = spec->taps.data() + static_cast<size_t>(ctx) * kTapWidth + static_cast<size_t>(slot) * kHidden;
    for (int i = 0; i < rows; ++i)
        std::copy_n(values + static_cast<size_t>(i) * kHidden, kHidden, dst + static_cast<size_t>(i) * kTapWidth);
}

void lfm3_npu::Impl::rewind_dspark_taps(int length) {
    if (!spec) return;
    if (length <= 0 || length < spec->tap_length) {
        spec->single_remaining = 0;
        spec->low_cycles = 0;
        spec->plain_sum_ms = 0;
        spec->plain_samples = 0;
        spec->cycle_ms = 0;
        spec->accepted_rows = 0;
        spec->last_prime_us = 0;
        if (length <= 0) spec->plain_ms = 0;
    }
    if (length >= spec->tap_length) return;
    spec->tap_length = std::max(length, 0);
    // Projected SWA rows may have been overwritten by the ring. The saved taps can rebuild them.
    if (spec->draft.context_length() > spec->tap_length) spec->draft.reset();
}

void lfm3_npu::Impl::save_dspark_taps(hybrid_engine_state& state) const {
    auto* saved = dynamic_cast<saved_state*>(&state);
    if (!saved) return;
    saved->taps.clear();
    if (!spec || state.context_length > spec->tap_length) return;
    const auto first = spec->taps.begin() + static_cast<size_t>(state.kv_from) * kTapWidth;
    const auto last = spec->taps.begin() + static_cast<size_t>(state.context_length) * kTapWidth;
    saved->taps.assign(first, last);
}

void lfm3_npu::Impl::restore_dspark_taps(const hybrid_engine_state& state) {
    if (!spec) return;
    rewind_dspark_taps(state.kv_from);
    spec->single_remaining = 0;
    spec->low_cycles = 0;
    spec->plain_sum_ms = 0;
    spec->plain_samples = 0;
    spec->cycle_ms = 0;
    spec->accepted_rows = 0;
    spec->last_prime_us = 0;
    auto note_tap_gap = [&]() {
        if (state.context_length > 0 && state.context_length <= kMaxContext &&
            spec->tap_length < state.context_length && !spec->tap_gap_logged) {
            spec->tap_gap_logged = true;
            header_print("FLM", "lfm3 DSpark: restored state is missing draft taps; using single-token decode until context rewinds");
        }
    };
    const auto* saved = dynamic_cast<const saved_state*>(&state);
    if (!saved || spec->tap_length != state.kv_from || state.context_length > kMaxContext) {
        note_tap_gap();
        return;
    }
    const size_t rows = static_cast<size_t>(state.context_length - state.kv_from);
    if (saved->taps.size() != rows * kTapWidth) {
        note_tap_gap();
        return;
    }
    spec->taps.resize(static_cast<size_t>(state.context_length) * kTapWidth);
    std::copy(saved->taps.begin(), saved->taps.end(), spec->taps.begin() + static_cast<size_t>(state.kv_from) * kTapWidth);
    spec->tap_length = state.context_length;
}

std::vector<int> lfm3_npu::Impl::speculate(int anchor, int max_tokens, std::span<const int> stop_tokens,
                                          const std::function<int(int, buffer<bf16>&)>& choose) {
    if (spec) spec->last_prime_us = 0;
    auto is_stop = [&](int token) {
        return std::find(stop_tokens.begin(), stop_tokens.end(), token) != stop_tokens.end();
    };
    if (max_tokens <= 0 || is_stop(anchor) || static_cast<uint32_t>(ctx) >= MAX_L) return {};
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= desc.vocab_size)
        throw std::runtime_error("lfm3_npu: token id out of range");

    const int limit = std::min(max_tokens, static_cast<int>(MAX_L - ctx));
    std::array<int, kMaxDraft> proposed;
    int count = 0;
    using clock = std::chrono::steady_clock;
    const bool measure = profile_enabled() && spec;
    const auto start = measure ? clock::now() : clock::time_point{};
    auto extended = start;
    if (spec && weights_loaded && ctx == spec->tap_length && ctx < kMaxContext && limit > 1) {
        const int first = spec->draft.context_length();
        const int missing = ctx - first;
        if (missing > 0) {
            const auto t_ext = (missing > kBlockSize) ? clock::now() : clock::time_point{};
            spec->draft.extend(spec->taps.data() + static_cast<size_t>(first) * kTapWidth, missing);
            if (missing > kBlockSize) {
                spec->last_prime_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - t_ext).count());
            }
        }
        if (measure) extended = clock::now();
        count = spec->draft.draft(anchor, lfm3_cpu::u16p(embedding.w.data()), std::min(spec->max_draft, limit - 1),
                                 spec->min_confidence, proposed.data());
    }
    const auto drafted = measure ? clock::now() : clock::time_point{};

    std::vector<int> out;
    out.reserve(count + 1);
    auto greedy = [&](const bf16* logits) {
        return static_cast<int>(std::max_element(logits, logits + desc.vocab_size,
            [](bf16 lhs, bf16 rhs) { return static_cast<float>(lhs) < static_cast<float>(rhs); }) - logits);
    };
    auto accept = [&](int row, int token) {
        out.push_back(token);
        return row != count && token == proposed[row] && !is_stop(token);
    };
    // Stay on the verify overlay even when count == 0 (e.g. confidence skip) to avoid a full KV host<->device sync.
    if (can_verify_block()) {
        std::array<int, kBlockSize> inputs;
        inputs[0] = anchor;
        std::copy_n(proposed.begin(), count, inputs.begin() + 1);
        alignas(64) std::array<bf16, static_cast<size_t>(kBlockSize) * kHidden> hidden;
        try {
            verify_target_hidden(inputs.data(), count + 1, lfm3_cpu::u16p(hidden.data()));
            if (choose) {
                bf16* logits = spec->lm8->run_unpacked(hidden.data(), count + 1);
                for (int i = 0; i <= count; ++i) {
                    buffer<bf16> row(logits + static_cast<size_t>(i) * desc.vocab_size, desc.vocab_size);
                    if (!accept(i, choose(i, row))) break;
                }
            } else {
                std::array<int, kBlockSize> greedy_ids;
                spec->lm8->argmax(hidden.data(), count + 1, greedy_ids);
                for (int i = 0; i <= count; ++i)
                    if (!accept(i, greedy_ids[i])) break;
            }
        } catch (...) {
            finish_verify_target(0);
            throw;
        }
        finish_verify_target(static_cast<int>(out.size()));
    } else {
        for (int i = 0; i <= count; ++i) {
            auto logits = forward(anchor);
            anchor = choose ? choose(i, logits) : greedy(logits.data());
            if (!accept(i, anchor)) break;
        }
    }
    if (measure) {
        const auto ms = [](clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::fprintf(stderr, "lfm3 DSpark: proposed %d, committed %zu, extend %.2f ms, draft %.2f ms, verify %.2f ms\n",
                     count, out.size(), ms(extended - start), ms(drafted - extended), ms(clock::now() - drafted));
    }
    return out;
}

void lfm3_npu::load_dspark(const std::string& package_dir) { _impl->load_dspark(package_dir); }
bool lfm3_npu::supports_speculation() const { return _impl->spec && _impl->spec->verify; }
uint64_t lfm3_npu::last_speculation_prime_us() const { return _impl->spec ? _impl->spec->last_prime_us : 0; }
std::vector<int> lfm3_npu::speculate(int anchor, int max_tokens, std::span<const int> stop_tokens,
                                     const std::function<int(int, buffer<bf16>&)>& choose) {
    if (!_impl->can_verify_block() || max_tokens <= 1) return {};
    auto& spec = *_impl->spec;
    if (_impl->ctx != spec.tap_length || spec.single_remaining != 0) return {};
    // A cold draft prefix requires projecting every missing tap row. Bound that
    // work by the remaining reply budget before starting a verification cycle.
    const int missing_taps = _impl->ctx - spec.draft.context_length();
    if (missing_taps > static_cast<int64_t>(max_tokens) * kBlockSize) return {};

    const auto start = std::chrono::steady_clock::now();
    auto tokens = _impl->speculate(anchor, max_tokens, stop_tokens, choose);
    if (max_tokens >= kBlockSize && !tokens.empty()) {
        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const double ms = std::max(0.0, total_ms - static_cast<double>(spec.last_prime_us) * 1e-3);
        constexpr double alpha = 0.2;
        const double weight = spec.cycle_ms == 0 ? 1.0 : alpha;
        spec.cycle_ms += weight * (ms - spec.cycle_ms);
        spec.accepted_rows += weight * (static_cast<double>(tokens.size()) - spec.accepted_rows);
        // Back off only after sustained low acceptance so isolated rejections do not thrash KV sync.
        const bool below_plain = spec.plain_ms > 0
            ? (spec.accepted_rows * spec.plain_ms < 0.95 * spec.cycle_ms)
            : (spec.accepted_rows < 1.8);
        if (below_plain && ++spec.low_cycles >= 3) {
            spec.single_remaining = 48;
            spec.plain_sum_ms = 0;
            spec.plain_samples = 0;
            spec.cycle_ms = 0;
            spec.accepted_rows = 0;
            spec.low_cycles = 0;
        } else if (!below_plain) {
            spec.low_cycles = 0;
        }
    }
    return tokens;
}
buffer<bf16> lfm3_npu::run_lm_head_8(const buffer<bf16>& hidden, bool on_npu) { return _impl->run_lm_head_8(hidden, on_npu); }
buffer<bf16> lfm3_npu::verify8_forward(const int* ids, int rows) { return _impl->verify8_forward(ids, rows); }
void lfm3_npu::verify8_hammer(const int* ids, int count) { _impl->verify8_hammer(ids, count); }
std::vector<int> lfm3_npu::speculate_greedy(int anchor, int max_tokens, int eos_token_id) {
    return _impl->speculate(anchor, max_tokens, std::span<const int>(&eos_token_id, 1), {});
}
