// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_ops.hpp
/// \brief The two heavy prefill operations of Gemma 4 MoE on the host: dequant_mm and
///        attention (sliding window or global, GQA, scale 1.0)
/// \note The weights are read in place from the decode proj buffers, the cached K/V in
///       place from the decode KV cache. The small per-row steps (norms, RoPE, GLU,
///       router, residual) are in gemma4_moe_cpu_functions.hpp.
#pragma once
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "typedef.hpp"
#include "utils/avx512_util.hpp"

namespace gemma4_moe_cpu {

/// \brief threads for the host prefill: the whole machine. Override with FLM_PREFILL_THREADS.
inline int prefill_threads() {
    static const int nt = [] {
#ifdef _OPENMP
        int n = omp_get_max_threads();
#else
        int n = 1;
#endif
        if (const char* env = std::getenv("FLM_PREFILL_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = v;
        }
        return n < 1 ? 1 : n;
    }();
    return nt;
}

/// \brief threads for the host steps between NPU runs, which sleep when idle
/// \note Not OpenMP: libgomp's default team keeps spinning for a while after each
///       region, and here every region is followed by an NPU run: the spinning
///       cores starve the threads that feed the NPU (the batch writer, the run
///       thread, the driver), so the host steps around the runs slow down too
///       (2K prefill 2867 ms with OMP_WAIT_POLICY=passive, 3571 with the default).
///       The policy is read at process start, before this library loads, so it
///       cannot be set from here; this pool sleeps instead.
class host_pool {
public:
    explicit host_pool(int threads) : T(std::max(1, threads)) {
        for (int t = 1; t < T; t++) workers.emplace_back([this, t] { _work(t); });
    }
    ~host_pool() {
        stop.store(true);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        for (std::thread& w : workers) w.join();
    }
    host_pool(const host_pool&) = delete;
    host_pool& operator=(const host_pool&) = delete;
    int threads() const { return T; }

    /// \brief f(begin, end, part) over [0, n) in threads() contiguous parts (part 0
    ///        on the caller), like an OpenMP static schedule; returns when all are done
    /// \note One job at a time: callers on other threads wait; f must not call run().
    template <typename F>
    void run(int64_t n, F&& f) {
        if (n <= 0) return;
        if (T == 1 || n == 1) {
            f((int64_t)0, n, 0);
            return;
        }
        std::lock_guard<std::mutex> lock(busy);
        _run_locked(n, f);
    }

    /// \brief run(), unless another thread's job has the pool: then nothing (false)
    template <typename F>
    bool try_run(int64_t n, F&& f) {
        std::unique_lock<std::mutex> lock(busy, std::try_to_lock);
        if (!lock.owns_lock()) return false;
        if (n > 0) _run_locked(n, f);
        return true;
    }

    /// \brief f(i) for i in [0, n), handed out `chunk` at a time to whichever thread
    ///        is free (an OpenMP dynamic schedule)
    template <typename F>
    void run_dynamic(int64_t n, int64_t chunk, F&& f) {
        std::atomic<int64_t> next{0};
        run(T, [&](int64_t, int64_t, int part) {
            for (int64_t b; (b = next.fetch_add(chunk, std::memory_order_relaxed)) < n;)
                for (int64_t i = b; i < std::min(n, b + chunk); i++) f(i, part);
        });
    }

private:
    template <typename F>
    void _run_locked(int64_t n, F& f) {
        using Fn = std::remove_reference_t<F>;
        job_fn = [](void* ctx, int64_t b, int64_t e, int p) { (*static_cast<Fn*>(ctx))(b, e, p); };
        job_ctx = (void*)std::addressof(f);
        job_n = n;
        pending.store(T - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        _part(0);
        for (int left; (left = pending.load(std::memory_order_acquire)) != 0;) pending.wait(left, std::memory_order_acquire);
    }
    void _part(int p) const {
        const int64_t b = job_n * p / T, e = job_n * (p + 1) / T;
        if (b < e) job_fn(job_ctx, b, e, p);
    }
    void _work(int t) {
        uint32_t seen = 0;
        for (;;) {
            gen.wait(seen, std::memory_order_acquire);
            seen = gen.load(std::memory_order_acquire);
            if (stop.load()) return;
            _part(t);
            if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) pending.notify_one();
        }
    }

    const int T;
    std::vector<std::thread> workers;
    std::atomic<uint32_t> gen{0};
    std::atomic<int> pending{0};
    std::atomic<bool> stop{false};
    std::mutex busy;
    // the job of generation gen; every worker takes part, so none is read while written
    void (*job_fn)(void*, int64_t, int64_t, int) = nullptr;
    void* job_ctx = nullptr;
    int64_t job_n = 0;
};

/// \brief the prefill's pool, prefill_threads() wide, made on first use
/// \note One prefill runs at a time (the engine's lock), so one pool serves them all.
inline host_pool& prefill_pool() {
    static host_pool pool(prefill_threads());
    return pool;
}

/// \brief f(i) for every i in [begin, end), on the prefill pool (static parts)
template <typename F>
inline void for_rows(int begin, int end, F&& f) {
    prefill_pool().run((int64_t)end - begin, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; i++) f(begin + (int)i);
    });
}

/// \brief b's bytes [offset, offset + bytes) to the device (to_device) or from it, as
///        page-aligned parts on the prefill pool; `one` is the plain single call
/// \note The NPU is not cache coherent: on XRT a sync is the driver's loop over the
///       range's cache lines, on the calling thread, ~0.5 ms for a 2K prompt's q|k|v
///       between two NPU runs. Parts of one buffer can sync side by side (the driver
///       locks the buffer only to pin it). If another thread has the pool (the dense
///       MLP's runs go on while the router uses it), the single call instead of a wait.
///       HRX keeps the single call: its flush is a record the dispatch acts on.
template <typename Buf, typename One>
inline void sync_parallel(Buf& b, bool to_device, size_t offset, size_t bytes, One&& one) {
#if !defined(FLM_USE_HRX)
    constexpr size_t PART_MIN = (size_t)1 << 20, PAGE = 4096;
    const int64_t parts = std::min<int64_t>(prefill_pool().threads(), (int64_t)(bytes / PART_MIN));
    if (parts > 1) {
        auto edge = [&](int64_t p) {
            return p == 0 ? offset : p == parts ? offset + bytes : (offset + (size_t)(bytes * p / parts)) & ~(PAGE - 1);
        };
        const bool done = prefill_pool().try_run(parts, [&](int64_t p0, int64_t p1, int) {
            for (int64_t p = p0; p < p1; p++) {
                const size_t lo = edge(p), hi = edge(p + 1);
                if (to_device) b.sync_range_to_device_exact(lo, hi - lo);
                else b.sync_range_from_device_exact(lo, hi - lo);
            }
        });
        if (done) return;
    }
#else
    (void)b; (void)to_device; (void)offset; (void)bytes;
#endif
    one();
}

// =============================================================================
// Q4_K blocks
// =============================================================================
// One block = 32 rows x 256 columns, 4736 bytes, as in model.q4nx:
//   uint8 s8  [8 groups][32 rows]   per-group scale
//   uint8 m8  [8 groups][32 rows]   per-group min
//   uint4 q   [256 cols][16 bytes]  byte b of a column = rows 2b (low nibble), 2b + 1 (high)
//   bf16  S   [32 rows]             super-block scale
//   bf16  M   [32 rows]             super-block min, stored negated
//   w[r][c] = S[r] * s8[g][r] * q[r][c] + M[r] * m8[g][r],   g = c / 32
constexpr int Q4K_ROWS = 32;
constexpr int Q4K_COLS = 256;
constexpr int Q4K_GROUPS = 8;
constexpr size_t Q4K_BLOCK = 4736;
constexpr size_t Q4K_S8 = 0, Q4K_M8 = 256, Q4K_QS = 512, Q4K_S = 4608, Q4K_M = 4672;

/// \brief undo gemma4_moe_detail::q4k_relayout_for_mmul (the decode proj kernel's
///        int8-mmul order) back into the plain q4nx order above
/// \note relaid qs:     [k step 16][half t 2][16 columns][8 B], column = 16k + c
///       relaid scales: [h 2][t 2][a 4][16 rows], group = 4h + a, row = 16t + i
///       mins, S, M were not moved
inline void q4k_unrelayout(u8* plain, const u8* relaid) {
    memcpy(plain + Q4K_M8, relaid + Q4K_M8, Q4K_QS - Q4K_M8);
    memcpy(plain + Q4K_S, relaid + Q4K_S, Q4K_BLOCK - Q4K_S);
    for (int k = 0; k < 16; k++)
        for (int t = 0; t < 2; t++)
            for (int c = 0; c < 16; c++)
                memcpy(plain + Q4K_QS + (k * 16 + c) * 16 + t * 8,
                       relaid + Q4K_QS + (k * 2 + t) * 128 + c * 8, 8);
    for (int h = 0; h < 2; h++)
        for (int t = 0; t < 2; t++)
            for (int a = 0; a < 4; a++)
                memcpy(plain + Q4K_S8 + (4 * h + a) * 32 + 16 * t,
                       relaid + Q4K_S8 + ((h * 2 + t) * 4 + a) * 16, 16);
}

/// \brief one plain block into a fp32 tile: tile[r * ld + col0 + c]
inline void q4k_decode_block(float* tile, int ld, int col0, const u8* blk) {
    const u8* s8 = blk + Q4K_S8;
    const u8* m8 = blk + Q4K_M8;
    const u8* qs = blk + Q4K_QS;
    const bf16* S = reinterpret_cast<const bf16*>(blk + Q4K_S);
    const bf16* M = reinterpret_cast<const bf16*>(blk + Q4K_M);
    for (int r = 0; r < Q4K_ROWS; r++) {
        float* row = tile + (size_t)r * ld + col0;
        const float S_r = (float)S[r], M_r = (float)M[r];
        const int byte = r / 2, shift = (r & 1) * 4;
        for (int g = 0; g < Q4K_GROUPS; g++) {
            const float scale = S_r * (float)s8[g * Q4K_ROWS + r];
            const float min = M_r * (float)m8[g * Q4K_ROWS + r];
            for (int c = g * 32; c < g * 32 + 32; c++) {
                const int q = (qs[c * 16 + byte] >> shift) & 0x0F;
                row[c] = scale * (float)q + min;
            }
        }
    }
}

// =============================================================================
// Where a weight's blocks are in the decode proj buffer
// =============================================================================
/// \brief one weight matrix [N rows][K cols] inside a layer's proj buffer, as
///        gemma4_moe_desc::load_layer_weights laid it out. Every block is relaid.
struct q4k_matrix {
    enum kind_t {
        pairs,             // reorder_cpy(..., 2): row blocks in pairs, interleaved block by block
        expert_channels,   // one routed expert's [channel 0 | channel 1] streams (reorder_cpy(..., 4) + split)
    };
    const u8* base = nullptr;   // pairs: the matrix; expert_channels: the expert's start
    int K = 0, N = 0;           // columns (input), rows (output)
    kind_t kind = pairs;
    size_t channel_bytes = 0;   // expert_channels: one channel stream
    size_t part_offset = 0;     // expert_channels: where this matrix starts in each stream

    int blocks_per_row() const { return K / Q4K_COLS; }
    int row_blocks() const { return N / Q4K_ROWS; }

    /// \brief the block of row block rb (rows 32 rb ..), column block cb
    const u8* block(int rb, int cb) const {
        const size_t bpr = (size_t)blocks_per_row();
        if (kind == pairs) {
            // [pair rb / 2][cb][rb % 2]
            return base + (((size_t)(rb / 2) * bpr + cb) * 2 + rb % 2) * Q4K_BLOCK;
        }
        // groups of 4 row blocks, [group rb / 4][cb][rb % 4]; of each 4, the first
        // 2 went to channel 0 and the last 2 to channel 1
        const size_t group = (size_t)(rb / 4) * bpr + cb;
        const int i = rb % 4;
        return base + (size_t)(i / 2) * channel_bytes + part_offset + (group * 2 + i % 2) * Q4K_BLOCK;
    }

    /// \brief rows 32 rb .. 32 rb + 31, all K columns, as fp32: tile[r * K + col]
    void dequant_row_block(float* tile, int rb) const {
        alignas(64) u8 plain[Q4K_BLOCK];
        for (int cb = 0; cb < blocks_per_row(); cb++) {
            q4k_unrelayout(plain, block(rb, cb));
            q4k_decode_block(tile, K, cb * Q4K_COLS, plain);
        }
    }
};

// =============================================================================
// dequant_mm: y[L][N] = x[L][K] W^T
// =============================================================================
/// \brief y[l][r0 .. r0 + 31] = x[l] . tile[r], for one 32-row tile and all L rows
/// \note 4 rows of x by 4 rows of the tile at a time. A tail of fewer than 4 x rows
///       points the missing ones at the last real row and does not store them.
inline void mm_tile(bf16* y, int ldy, const float* tile, const float* xf, int L, int K) {
    for (int l = 0; l < L; l += 4) {
        const float* xr[4];
        for (int i = 0; i < 4; i++) xr[i] = xf + (size_t)std::min(l + i, L - 1) * K;
        for (int r = 0; r < Q4K_ROWS; r += 4) {
            __m512 acc[4][4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] = _mm512_setzero_ps();
            const float* wr = tile + (size_t)r * K;
            for (int k = 0; k < K; k += 16) {
                const __m512 w0 = _mm512_loadu_ps(wr + k);
                const __m512 w1 = _mm512_loadu_ps(wr + K + k);
                const __m512 w2 = _mm512_loadu_ps(wr + 2 * (size_t)K + k);
                const __m512 w3 = _mm512_loadu_ps(wr + 3 * (size_t)K + k);
                for (int i = 0; i < 4; i++) {
                    const __m512 xv = _mm512_loadu_ps(xr[i] + k);
                    acc[i][0] = _mm512_fmadd_ps(xv, w0, acc[i][0]);
                    acc[i][1] = _mm512_fmadd_ps(xv, w1, acc[i][1]);
                    acc[i][2] = _mm512_fmadd_ps(xv, w2, acc[i][2]);
                    acc[i][3] = _mm512_fmadd_ps(xv, w3, acc[i][3]);
                }
            }
            for (int i = 0; i < 4 && l + i < L; i++)
                for (int j = 0; j < 4; j++)
                    y[(size_t)(l + i) * ldy + r + j] = (bf16)_mm512_reduce_add_ps(acc[i][j]);
        }
    }
}

/// \brief y[L][N] = x[L][K] W^T, W read in place from the decode buffer
/// \note Each 32-row block of W is dequantized once and used for all L rows. fp32
///       inside, bf16 out.
inline void dequant_mm(bf16* y, const q4k_matrix& w, const bf16* x, int L) {
    if (L <= 0) return;
    const int K = w.K, N = w.N;
    assert(K % Q4K_COLS == 0 && N % Q4K_ROWS == 0);

    std::vector<float> xf((size_t)L * K);
    for_rows(0, L, [&](int l) {
        for (int k = 0; k < K; k += 16) {
            _mm512_storeu_ps(xf.data() + (size_t)l * K + k, load_bfloat16_to_m512(x + (size_t)l * K + k));
        }
    });

    std::atomic<int> next{0};
    const int row_blocks = w.row_blocks();
    prefill_pool().run(prefill_pool().threads(), [&](int64_t, int64_t, int) {
        std::vector<float> tile((size_t)Q4K_ROWS * K);
        for (int rb; (rb = next.fetch_add(1, std::memory_order_relaxed)) < row_blocks;) {
            w.dequant_row_block(tile.data(), rb);
            mm_tile(y + (size_t)rb * Q4K_ROWS, N, tile.data(), xf.data(), L, K);
        }
    });
}

// =============================================================================
// attention
// =============================================================================
/// \brief where the keys / values of one layer are: this chunk's rows, or the decode
///        cache for the positions before it
/// \note The decode cache is [K rows][V rows], a row = all KV heads x DH. A sliding
///       layer keeps a ring (row = position % rows), a global layer one row per position.
///       The chunk's rows are read from `k_new` / `v_new` rather than the cache, so the
///       ring can be written after the attention: writing it first would overwrite the
///       keys the chunk's early queries still need.
struct kv_source {
    const bf16* cache_k = nullptr;
    const bf16* cache_v = nullptr;
    int cache_rows = 0;
    bool ring = false;
    const bf16* k_new = nullptr;    // [L][row], position pos0 + l
    const bf16* v_new = nullptr;
    int row = 0;                    // num_kv_heads * DH
    int pos0 = 0;

    const bf16* k(int pos, int head, int DH) const {
        if (pos >= pos0) return k_new + (size_t)(pos - pos0) * row + (size_t)head * DH;
        return cache_k + (size_t)(ring ? pos % cache_rows : pos) * row + (size_t)head * DH;
    }
    const bf16* v(int pos, int head, int DH) const {
        if (pos >= pos0) return v_new + (size_t)(pos - pos0) * row + (size_t)head * DH;
        return cache_v + (size_t)(ring ? pos % cache_rows : pos) * row + (size_t)head * DH;
    }
};

/// \brief out[l] = softmax(q[l] K^T) V for every q head (scale 1.0: q and k are normed)
/// \param out  [L][num_heads * DH] bf16, q-head order
/// \param q    [L] rows of num_heads * DH, row stride q_stride (normed and roped)
/// \param window 0: causal over every earlier position; else keys pos > q_pos - window
/// \param blk  nullptr, or one entry per chunk row: the image block the row is in (-1:
///             none). A row in a block also sees the rest of its block (sliding layers).
///             A block never spans two chunks.
/// \note q head h reads KV head h / (num_heads / num_kv_heads). fp32 scores and softmax.
inline void attention(bf16* out, const bf16* q, int q_stride, const kv_source& kv, int L, int pos0,
                      int num_heads, int num_kv_heads, int DH, int window, const int* blk) {
    const int group = num_heads / num_kv_heads;
    // the last chunk row of each row's image block
    std::vector<int> last_row(L);
    for (int l = L - 1; l >= 0; l--) {
        last_row[l] = (blk && blk[l] >= 0 && l + 1 < L && blk[l + 1] == blk[l]) ? last_row[l + 1] : l;
    }
    std::vector<int> first_row(L);
    for (int l = 0; l < L; l++) {
        first_row[l] = (blk && blk[l] >= 0 && l > 0 && blk[l - 1] == blk[l]) ? first_row[l - 1] : l;
    }

    // (l, head) pairs handed out 4 at a time: the rows' windows differ in length
    std::atomic<int> next{0};
    const int pairs = L * num_heads;
    prefill_pool().run(prefill_pool().threads(), [&](int64_t, int64_t, int) {
        std::vector<float> scores;
        std::vector<float> acc(DH);
        for (int lh0; (lh0 = next.fetch_add(4, std::memory_order_relaxed)) < pairs;)
        for (int lh = lh0; lh < std::min(pairs, lh0 + 4); lh++) {
            const int l = lh / num_heads, h = lh % num_heads;
            const int hk = h / group;
            const int qpos = pos0 + l;
            int first = window > 0 ? std::max(0, qpos - window + 1) : 0;
            int last = qpos;
            if (window > 0 && blk) {
                first = std::min(first, pos0 + first_row[l]);
                last = pos0 + last_row[l];
            }
            const int n = last - first + 1;
            if ((int)scores.size() < n) scores.resize(n);
            const bf16* qh = q + (size_t)l * q_stride + (size_t)h * DH;

            float m = -INFINITY;
            for (int j = 0; j < n; j++) {
                const bf16* kj = kv.k(first + j, hk, DH);
                __m512 s = _mm512_setzero_ps();
                for (int d = 0; d < DH; d += 16)
                    s = _mm512_fmadd_ps(load_bfloat16_to_m512(qh + d), load_bfloat16_to_m512(kj + d), s);
                scores[j] = _mm512_reduce_add_ps(s);
                m = std::max(m, scores[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < n; j++) {
                scores[j] = std::exp(scores[j] - m);
                sum += scores[j];
            }
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int j = 0; j < n; j++) {
                const bf16* vj = kv.v(first + j, hk, DH);
                const __m512 p = _mm512_set1_ps(scores[j]);
                for (int d = 0; d < DH; d += 16)
                    _mm512_storeu_ps(acc.data() + d, _mm512_fmadd_ps(p, load_bfloat16_to_m512(vj + d),
                                                                      _mm512_loadu_ps(acc.data() + d)));
            }
            bf16* o = out + (size_t)l * num_heads * DH + (size_t)h * DH;
            const float inv = 1.0f / sum;
            for (int d = 0; d < DH; d++) o[d] = (bf16)(acc[d] * inv);
        }
    });
}

}  // namespace gemma4_moe_cpu
