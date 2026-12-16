// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen4_moe_vision_gemm.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "qwen4_moe_vision_gemm_seq.hpp"
#include "qwen4_moe_vision_simd.hpp"

namespace seqg = q4m_vgemm_seq;
namespace simd = q4m_vsimd;

namespace {

constexpr float LO_SCALE = 256.f;   // the rest of A is scaled up so the bias the cores add to it costs no precision

inline uint16_t f32_to_bf16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// K padded to the kernel's chunk: 128, or 512 when the weights stream (more than KC_SINGLE chunks)
int pad_k(int K) {
    const int k = (K + 127) / 128 * 128;
    return k / 128 > (int)seqg::KC_SINGLE ? (K + 511) / 512 * 512 : k;
}

/// rows x and y in perm's order -> gx, gy: scalar loads, each index read once for both rows (about half what vgatherdps
/// costs on these cores)
inline void permute2(const float* x, const float* y, const int32_t* perm, int K, float* gx, float* gy) {
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        const int32_t* p = perm + k;
        const int i0 = p[0], i1 = p[1], i2 = p[2], i3 = p[3], i4 = p[4], i5 = p[5], i6 = p[6], i7 = p[7];
        _mm256_storeu_ps(gx + k, _mm256_setr_ps(x[i0], x[i1], x[i2], x[i3], x[i4], x[i5], x[i6], x[i7]));
        _mm256_storeu_ps(gy + k, _mm256_setr_ps(y[i0], y[i1], y[i2], y[i3], y[i4], y[i5], y[i6], y[i7]));
    }
    for (; k < K; k++) {
        gx[k] = x[perm[k]];
        gy[k] = y[perm[k]];
    }
}

/// rows [r0, r0 + rows) of A -> x: block (row / 16, kc), then [16 k tiles][2 row halves][8 rows][9 B]; the last block's rows past
/// rows and the k past K are 0. lo (optional): the same for the rest of A, scaled by LO_SCALE. perm: A's channel order (empty: as
/// is). tmp: 32 K floats per thread. A task packs a 16-row block: its bytes are written by one thread, a whole kc at a time.
/// dup (an exact weight's): chunk kc < dup is also written at kc + dup. Blocks skip_rb (>= 0) are left as they are; rows
/// zero_r (>= 0, of [0, rows)) are packed as zero rows, A not read (pack_pair writes them later). wt: hi in the w layout
/// instead, A's rows as its columns (block (rb, kc) where make_xt reads it from; the biases are not written)
void pack_x(uint8_t* hi, uint8_t* lo, const q4m_vgemm::rows_fn& A, int K, const std::vector<int32_t>& perm, int r0, int rows, int KC,
            float* tmp, int dup, std::array<int, 2> skip_rb = {-1, -1}, std::array<int, 2> zero_r = {-1, -1}, bool wt = false) {
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    auto at_of = [KC, wt](int rb, int kc) -> size_t {
        if (!wt) return ((size_t)rb * KC + kc) * BLOCK;
        const size_t half = ((((size_t)rb / 64 * seqg::COLUMNS + rb / 8 % 8) * KC + kc) * 2 + rb / 4 % 2) * seqg::W_HALF_WORDS;
        return (half + (size_t)(rb % 4) * seqg::X_BLOCK_WORDS) * 4;
    };
#pragma omp parallel for num_threads(simd::threads()) schedule(dynamic)
    for (int rb = 0; rb < (rows + 15) / 16; rb++) {
        if (rb == skip_rb[0] || rb == skip_rb[1]) continue;
        float* t = tmp + (size_t)omp_get_thread_num() * 32 * K;
        const float* a[16];
        for (int i = 0; i < 16; i += 2) {
            bool zero = true;
            for (int j = i; j < i + 2; j++) {
                if (rb * 16 + j >= rows || rb * 16 + j == zero_r[0] || rb * 16 + j == zero_r[1]) {   // a zero row: encodes to zero bytes
                    a[j] = t + (size_t)j * K;
                    std::memset(t + (size_t)j * K, 0, (size_t)K * 4);
                    continue;
                }
                a[j] = A(r0 + rb * 16 + j, t + (size_t)j * K);
                zero = false;
            }
            if (!perm.empty() && !zero) {   // the pair in perm's order, in the second half of tmp
                float* g = t + (size_t)(16 + i) * K;
                permute2(a[i], a[i + 1], perm.data(), K, g, g + K);
                a[i] = g;
                a[i + 1] = g + K;
            }
        }
        alignas(64) uint8_t bh[BLOCK], bl[BLOCK];
        for (int kc = 0; kc < KC; kc++) {
            if (dup && kc >= dup && kc < 2 * dup) continue;   // the copy of chunk kc - dup, written with it
            if (128 * kc + 128 > K) {   // k tiles past K stay zero bytes
                std::memset(bh, 0, BLOCK);
                std::memset(bl, 0, BLOCK);
            }
            for (int kt = 0; kt < 16 && 128 * kc + 8 * kt < K; kt++) {   // K is a multiple of 16 (add_weight): the rest is padding
                const int k = 128 * kc + 8 * kt;
                for (int i = 0; i < 16; i += 2) {   // rows i, i + 1: one 18 B run of the tile
                    const int at = kt * 144 + (i / 8) * 72 + (i % 8) * 9;
                    const __m512 v = simd::load_pair(a[i] + k, a[i + 1] + k);
                    if (lo)
                        simd::encode_pair<false>(bl + at, simd::encode_pair<true>(bh + at, v, LO_SCALE));
                    else
                        simd::encode_pair<false>(bh + at, v);
                }
            }
            simd::stream_copy(hi + at_of(rb, kc), bh, BLOCK);
            if (lo) simd::stream_copy(lo + ((size_t)rb * KC + kc) * BLOCK, bl, BLOCK);
            if (dup && kc < dup) {
                simd::stream_copy(hi + ((size_t)rb * KC + kc + dup) * BLOCK, bh, BLOCK);
                if (lo) simd::stream_copy(lo + ((size_t)rb * KC + kc + dup) * BLOCK, bl, BLOCK);
            }
        }
        _mm_sfence();
    }
}

/// pack_x of only the row pair holding row r (of [0, rows)): rows r & ~1 and its pair, in place in their block (each row's
/// 9 B of a k tile are its own, a pair's 18 B one run), on this thread. Returns the block's byte offset.
size_t pack_pair(uint8_t* hi, uint8_t* lo, const q4m_vgemm::rows_fn& A, int K, const std::vector<int32_t>& perm, int r0, int rows, int r,
                 int KC, float* tmp, int dup) {
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    const int p = r & ~1, rb = p / 16, i = p % 16;
    const float* a[2];
    for (int j = 0; j < 2; j++) {
        float* t = tmp + (size_t)j * K;
        if (p + j >= rows) {
            std::memset(t, 0, (size_t)K * 4);
            a[j] = t;
            continue;
        }
        a[j] = A(r0 + p + j, t);
    }
    if (!perm.empty()) {
        float* g = tmp + (size_t)2 * K;
        permute2(a[0], a[1], perm.data(), K, g, g + K);
        a[0] = g;
        a[1] = g + K;
    }
    const size_t at0 = (size_t)rb * KC * BLOCK;
    for (int kc = 0; kc < KC; kc++) {
        if (dup && kc >= dup && kc < 2 * dup) continue;
        for (int kt = 0; kt < 16 && 128 * kc + 8 * kt < K; kt++) {
            const int k = 128 * kc + 8 * kt;
            const size_t at = at0 + (size_t)kc * BLOCK + kt * 144 + (i / 8) * 72 + (i % 8) * 9;
            const __m512 v = simd::load_pair(a[0] + k, a[1] + k);
            for (int c = 0; c < (dup && kc < dup ? 2 : 1); c++) {
                const size_t o = at + (size_t)c * dup * BLOCK;
                if (lo)
                    simd::encode_pair<false>(lo + o, simd::encode_pair<true>(hi + o, v, LO_SCALE));
                else
                    simd::encode_pair<false>(hi + o, v);
            }
        }
    }
    return at0;
}

/// C[token][ch] += y[ch][token] + bias[ch] (a transposed product: y rows the w.N channels, ldy tokens each), tokens [0, rows)
/// of C (row pitch ldc): 16 x 16 tiles through a transpose
void add_t(const uint16_t* y, size_t ldy, int N, const float* bias, int rows, float* C, int ldc) {
#pragma omp parallel for num_threads(simd::threads())
    for (int t0 = 0; t0 < rows; t0 += 16) {
        alignas(64) float tile[16][16];
        const __m512i idx = _mm512_setr_epi32(0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240);
        const int nt = std::min(16, rows - t0);
        for (int c0 = 0; c0 < N; c0 += 16) {
            for (int i = 0; i < 16; i++) _mm512_store_ps(tile[i], simd::load_bf16(y + (size_t)(c0 + i) * ldy + t0));
            const __m512 b = _mm512_loadu_ps(bias + c0);
            for (int j = 0; j < nt; j++) {
                float* out = C + (size_t)(t0 + j) * ldc + c0;
                const __m512 v = _mm512_i32gather_ps(idx, &tile[0][j], 4);
                _mm512_storeu_ps(out, _mm512_add_ps(_mm512_add_ps(v, b), _mm512_loadu_ps(out)));
            }
        }
    }
}

/// packed column n -> its weight row (nullptr: a padding column) and bias. The row: bf16 [K], or for pack_w<true> already
/// in bfp16, K / 8 blocks of 9 B (in perm order)
using col_fn = std::function<const void*(int n, float* bias)>;

/// W -> chunk (nb, column, kc, half) = [4 jp][16 k tiles][2][8 columns][9 B], then the half's 64 bf16 biases.
/// perm: column k of the chunk is channel perm[k] of the row. ENCODED: the rows are bfp16 already; their blocks are copied.
template <bool ENCODED>
void pack_w(uint8_t* dst, const col_fn& col, const std::vector<int32_t>& perm, int K, int n_pad, int k_pad) {
    const int KC = k_pad / 128;
    const size_t half_bytes = seqg::W_HALF_WORDS * 4;
#pragma omp parallel for num_threads(simd::threads())
    for (int n = 0; n < n_pad; n++) {
        const int nb = n / 1024, c = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4, j = (n / 8) % 2, c8 = n % 8;
        float bias = 0.f;
        const void* row = col(n, &bias);
        const uint16_t b = row ? f32_to_bf16(bias) : 0;
        for (int kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + c) * KC + kc) * 2 + h) * half_bytes;
            for (int kt = 0; kt < 16; kt++) {
                uint8_t* o = chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9;
                const int k0 = kc * 128 + kt * 8;
                if constexpr (ENCODED) {   // K is a multiple of 16: a block is all in or all padding
                    if (row && k0 < K)
                        std::memcpy(o, (const uint8_t*)row + (size_t)k0 / 8 * 9, 9);
                    else
                        std::memset(o, 0, 9);   // what encode_block makes of 8 zeros
                } else {
                    const uint16_t* r = (const uint16_t*)row;
                    uint16_t v[8] = {};
                    if (r)
                        for (int i = 0; i < 8; i++) {
                            const int k = k0 + i;
                            if (k < K) v[i] = r[perm.empty() ? k : perm[k]];
                        }
                    seqg::encode_block(o, v);
                }
            }
            std::memcpy(chunk + 9216 + 2 * (n % 64), &b, 2);
        }
    }
}

/// A ranged sync is one thread flushing cache lines (~65 GB/s): the MBs of x, y and x2 around each product added up to
/// ~17 ms of a 2K pass's lane host steps. Split into page-aligned slices over the lane's threads.
/// The team is always the thread's full one, even for fewer slices: libgomp ends the pool threads a smaller team leaves
/// out and starts them again for the next full one (the unpack right after), which cost a 4 s clip ~30 ms.
template <class F>
void sync_par(size_t bytes, F f) {
    constexpr size_t SLICE = 256 << 10, PAGE = 4096;
    static const bool serial = std::getenv("Q4MV_SYNC_SERIAL") != nullptr;   // (A/B)
    const int n = serial ? 1 : (int)std::min<size_t>((size_t)simd::threads(), (bytes + SLICE - 1) / SLICE);
    if (n <= 1) {
        if (bytes) f(0, bytes);
        return;
    }
    const size_t per = ((bytes + n - 1) / n + PAGE - 1) / PAGE * PAGE;
#pragma omp parallel for num_threads(simd::threads())
    for (int i = 0; i < n; ++i) {
        const size_t at = (size_t)i * per, end = std::min(bytes, at + per);
        if (at < end) f(at, end - at);
    }
}

/// Before every product: the bytes it writes (y, or x2 for kernel act 2) out of the host cache. Without it the NPU's
/// writes to a few lines are sometimes lost: after the product (and its from-device sync, and another one 1 ms later) the
/// host still reads the previous values there. First seen on the first line of y (unfused FFN, about 1 product of 100),
/// then, with that line flushed, as image requests whose scores changed run to run (8 of 540 requests, a different one
/// each run). Flushing the whole output range first stops both; flushing x, a delay or a later re-sync do not.
/// (the d1-omni attention keeps its output off offset 0 for the same reason: Q_ROW0.)
template <class B>
void flush_out(B& b, size_t bytes) {
    sync_par(bytes, [&](size_t at, size_t n) { b.sync_range_to_device_exact(at, n); });
}
template <class B>
void to_dev(B& b, size_t bytes) {
    sync_par(bytes, [&](size_t at, size_t n) { b.sync_range_to_device_exact(at, n); });
}
template <class B>
void from_dev(B& b, size_t bytes) {
    sync_par(bytes, [&](size_t at, size_t n) { b.sync_range_from_device_exact(at, n); });
}

}  // namespace

q4m_vgemm::q4m_vgemm(npu_app_manager* mgr, std::mutex* npu_lock)
    : mgr_(mgr), io_app_(mgr->create_app()), mu_(npu_lock ? *npu_lock : own_mu_) {
    if (const char* e = std::getenv("Q4MV_HOST_GLU")) npu_glu_ = std::atoi(e) == 0;
    if (const char* e = std::getenv("Q4MV_CHAIN")) chain_ = std::atoi(e) != 0;
    if (const char* e = std::getenv("Q4MV_CONV_PAIR")) conv_pair_ = std::atoi(e) != 0;
}

int q4m_vgemm::add_weight(const uint16_t* W, int N, int K, const float* bias, const int32_t* perm, bool exact_a) {
    return add(W, false, N, K, bias, perm, exact_a);
}

int q4m_vgemm::add_weight_bfp16(const uint8_t* W, int N, int K, const float* bias, const int32_t* perm, bool exact_a) {
    return add(W, true, N, K, bias, perm, exact_a);
}

int q4m_vgemm::add(const void* W, bool encoded, int N, int K, const float* bias, const int32_t* perm, bool exact_a) {
    if (N % 16 || K % 16) throw std::runtime_error("q4m_vgemm: N and K must be multiples of 16");
    auto w = std::make_unique<weight_t>();
    w->N = N;
    w->K = K;
    w->n_pad = (N + 1023) / 1024 * 1024;
    w->k_pad = pad_k(K);
    w->exact_a = exact_a;
    if (perm) w->perm.assign(perm, perm + K);
    w->bias.assign(N, 0.f);
    if (bias)
        for (int n = 0; n < N; n++) w->bias[n] = bf16_to_f32(f32_to_bf16(bias[n]));
    if (128 * (size_t)w->n_pad > (1u << 20)) throw std::runtime_error("q4m_vgemm: N above 8192");
    w->w = io_app_.create_bo_buffer<u8>(seqg::w_bytes(w->n_pad, w->k_pad));
    const size_t pitch = encoded ? (size_t)K / 8 * 9 : (size_t)K * 2;   // bytes per row of W
    const col_fn col = [&](int n, float* b) -> const void* {
        if (n >= N) return nullptr;
        *b = bias ? bias[n] : 0.f;
        return (const uint8_t*)W + (size_t)n * pitch;
    };
    if (encoded)
        pack_w<true>(w->w.data(), col, {}, K, w->n_pad, w->k_pad);
    else
        pack_w<false>(w->w.data(), col, w->perm, K, w->n_pad, w->k_pad);
    w->w.sync_to_device();
    weights_.push_back(std::move(w));
    return (int)weights_.size() - 1;
}

int q4m_vgemm::add_exact_weight(const float* W, int N, int K, const float* bias, bool exact_a) {
    if (K % 128) throw std::runtime_error("q4m_vgemm: an exact weight's K must be a multiple of 128");
    // each row as 2K bf16: bf16(W), whose blocks of 8 pack_w encodes as here, then bf16(W - that encoded value)
    std::vector<uint16_t> W2((size_t)N * 2 * K);
#pragma omp parallel for num_threads(simd::threads())
    for (int n = 0; n < N; n++)
        for (int k0 = 0; k0 < K; k0 += 8) {
            const float* w = W + (size_t)n * K + k0;
            uint16_t* hi = W2.data() + (size_t)n * 2 * K + k0;
            uint8_t blk[9];
            for (int i = 0; i < 8; i++) hi[i] = f32_to_bf16(w[i]);
            seqg::encode_block(blk, hi);
            for (int i = 0; i < 8; i++) hi[K + i] = f32_to_bf16(w[i] - std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 133));
        }
    return add_exact(W2.data(), false, N, K, bias, exact_a);
}

int q4m_vgemm::add_exact_weight_bfp16(const uint8_t* W, int N, int K, const float* bias, bool exact_a) {
    if (K % 128) throw std::runtime_error("q4m_vgemm: an exact weight's K must be a multiple of 128");
    return add_exact(W, true, N, K, bias, exact_a);
}

int q4m_vgemm::add_exact(const void* W, bool encoded, int N, int K, const float* bias, bool exact_a) {
    const int id = add(W, encoded, N, 2 * K, bias, nullptr, exact_a);
    weights_[id]->K = K;
    weights_[id]->dup = K / 128;
    return id;
}

int q4m_vgemm::add_swiglu(const uint16_t* W1, const uint16_t* W3, int n0, int n1, int K, const int32_t* perm, bool exact_a) {
    return add_glu(W1, W3, false, n0, n1, K, perm, exact_a);
}

int q4m_vgemm::add_swiglu_bfp16(const uint8_t* W1, const uint8_t* W3, int n0, int n1, int K, const int32_t* perm, bool exact_a) {
    return add_glu(W1, W3, true, n0, n1, K, perm, exact_a);
}

int q4m_vgemm::add_glu(const void* W1, const void* W3, bool encoded, int n0, int n1, int K, const int32_t* perm, bool exact_a) {
    if ((n1 - n0) % 16 || K % 16) throw std::runtime_error("q4m_vgemm: hidden columns and K must be multiples of 16");
    auto w = std::make_unique<weight_t>();
    const int nb = (n1 - n0 + 511) / 512;
    w->N = n1 - n0;   // the hidden columns it returns
    w->K = K;
    w->n_pad = nb * 1024;
    w->k_pad = pad_k(K);
    w->exact_a = exact_a;
    w->swiglu = true;
    if (perm) w->perm.assign(perm, perm + K);
    w->bias.assign(w->n_pad, 0.f);
    // the bf16 y row pitch caps N at 8192; run_ffn with SwiGLU on the cores writes packed x instead (any N)
    if (128 * (size_t)w->n_pad > (1u << 20) && !npu_glu_) throw std::runtime_error("q4m_vgemm: N above 8192");
    w->w = io_app_.create_bo_buffer<u8>(seqg::w_bytes(w->n_pad, w->k_pad));
    const size_t pitch = encoded ? (size_t)K / 8 * 9 : (size_t)K * 2;   // bytes per row of W1 and W3
    const col_fn col = [&](int n, float* b) -> const void* {
        *b = 0.f;
        const int hid = n0 + n / 128 * 64 + n % 64;   // 128 columns: 64 gate columns, then the same 64 up columns
        if (hid >= n1) return nullptr;
        return (const uint8_t*)(n % 128 < 64 ? W1 : W3) + (size_t)hid * pitch;
    };
    if (encoded)
        pack_w<true>(w->w.data(), col, {}, K, w->n_pad, w->k_pad);
    else
        pack_w<false>(w->w.data(), col, w->perm, K, w->n_pad, w->k_pad);
    w->w.sync_to_device();
    weights_.push_back(std::move(w));
    return (int)weights_.size() - 1;
}

/// W as the x of a product: a 16-column block of w (one jp of a half chunk) holds the same bytes as a 16-row block of x
/// (each 9-byte block is 8 k of one row / column), so W^T's x is w's blocks reordered. Its rows (W's columns) in whole rounds.
void q4m_vgemm::make_xt(weight_t& w) {
    const uint32_t KC = w.k_pad / 128, rows = (w.N + 255) / 256 * 256;
    buffer<u8> xt = io_app_.create_bo_buffer<u8>(seqg::x_bytes(rows, w.k_pad));
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
#pragma omp parallel for num_threads(simd::threads())
    for (int rb = 0; rb < (int)rows / 16; rb++)
        for (uint32_t kc = 0; kc < KC; kc++) {
            const size_t half = ((((size_t)rb / 64 * seqg::COLUMNS + rb / 8 % 8) * KC + kc) * 2 + rb / 4 % 2) * seqg::W_HALF_WORDS;
            std::memcpy(xt.data() + ((size_t)rb * KC + kc) * BLOCK, w.w.data() + (half + (size_t)(rb % 4) * seqg::X_BLOCK_WORDS) * 4, BLOCK);
        }
    xt.sync_to_device();
    w.xt = std::move(xt);
}

namespace {
template <class S>   // q4m_vgemm::shape_t
seqg::call_t call_of(const S& s) {
    const auto& [rounds, kc, nb, act, ldx, y_elems, x_words, xp, w_words] = s;
    seqg::call_t call{rounds, kc, nb, nb * seqg::BLOCK_COLS, act};
    call.ldx = ldx;
    call.y_elems = y_elems;
    call.x_words = x_words;
    call.xp = xp;
    call.w_words = w_words;
    return call;
}
}  // namespace

npu_app& q4m_vgemm::app_for(const shape_t& s) {
    auto it = apps_.find(s);
    if (it != apps_.end()) return *it->second;
    auto app = std::make_unique<npu_app>(mgr_->create_app());
    seqg::gen_gemm(app->seq(), call_of(s));
    return *apps_.emplace(s, std::move(app)).first->second;
}

npu_app& q4m_vgemm::chain_for(const shape_t& s1, const shape_t& s2) {
    auto it = chains_.find({s1, s2});
    if (it != chains_.end()) return *it->second;
    auto app = std::make_unique<npu_app>(mgr_->create_app());
    if (std::get<3>(s1) == 3)
        seqg::gen_pair(app->seq(), call_of(s1), call_of(s2));
    else
        seqg::gen_chain(app->seq(), call_of(s1), call_of(s2));
    return *chains_.emplace(std::make_pair(s1, s2), std::move(app)).first->second;
}

template <class... B>
void q4m_vgemm::call(const shape_t& s, B&... bufs) {
    if (!lane_) {
        app_for(s)(bufs...);
        return;
    }
    std::unique_lock<std::mutex> lock(mu_);
    npu_app& app = app_for(s);
    auto run = app.create_run(bufs...);
    run.start();
    lock.unlock();
    flush_idle(io_[lane_]);
    flm::npu::wait_for_completion(run, "q4m_vgemm lane call");
}

template <class... B>
void q4m_vgemm::call_chain(const shape_t& s1, const shape_t& s2, B&... bufs) {
    if (!lane_) {
        chain_for(s1, s2)(bufs...);
        return;
    }
    std::unique_lock<std::mutex> lock(mu_);
    auto run = chain_for(s1, s2).create_run(bufs...);
    run.start();
    lock.unlock();
    flush_idle(io_[lane_]);
    flm::npu::wait_for_completion(run, "q4m_vgemm lane chain");
}

void q4m_vgemm::grow(io_t& io, size_t x_bytes, size_t y_elems, int k) {
    std::unique_lock<std::mutex> lock(mu_, std::defer_lock);   // a lane: buffers are made under the NPU lock too
    if (lane_ && (io.x.size() < x_bytes || io.y.size() < y_elems)) lock.lock();
    if (io.x.size() < x_bytes) io.x = io_app_.create_bo_buffer<u8>(x_bytes);
    if (io.y.size() < y_elems) {
        if (io.pending.y == io.y.data() && io.pending.y) {   // pending rows on the old Y: to a copy first
            io.pending_rows.assign(io.pending.y, io.pending.y + io.pending.elems);
            io.pending.y = io.pending_rows.data();
        }
        io.y = io_app_.create_bo_buffer<u16>(y_elems);
        io.y.sync_to_device();   // only the NPU writes y: no zero-fill left in the host cache to land over its output later
        io.y_hot = 0;
    }
    const size_t t = (size_t)simd::threads() * 32 * k;
    if (io.tmp.size() < t) io.tmp.resize(t);
}

void q4m_vgemm::swap_y(io_t& io) {
    static const bool two = [] {
        const char* e = std::getenv("Q4MV_Y2");
        return !(e && e[0] == '0');
    }();
    if (!lane_ || !two) return;
    std::swap(io.y, io.y2);
    std::swap(io.y_hot, io.y2_hot);
}

void q4m_vgemm::out_y(io_t& io, size_t bytes) {
    if (lane_ && !io.y_hot) return;   // (io.y_hot is exact for a lane: its from_y reads are the host's only ones)
    flush_out(io.y, bytes);
    if (bytes >= io.y_hot) io.y_hot = 0;
}

void q4m_vgemm::from_y(io_t& io, size_t bytes) {
    from_dev(io.y, bytes);
    // (to the page: a prefetcher may take the lines after the read ones, not past the page)
    io.y_hot = std::min(std::max(io.y_hot, (bytes + 4095) / 4096 * 4096), io.y.size() * sizeof(u16));
}

void q4m_vgemm::flush_idle(io_t& io) {
    if (io.y2_free) {
        io.y2_free = false;
        flush_out(io.y2, io.y2_hot);
        io.y2_hot = 0;
    }
}

void q4m_vgemm::out_x2(io_t& io, size_t bytes) {
    if (!lane_) flush_out(io.x2, bytes);
}

/// y of packed columns [n, n + 16): bf16, plus the rest of A's product (its bias taken off) when exact_a (inline: the row
/// loops call it per 16 columns)
Q4MV_FORCEINLINE __m512 q4m_vgemm::y_at(const weight_t& w, const uint16_t* yh, const uint16_t* yl, int n) {
    __m512 v = simd::load_bf16(yh + n);
    if (w.exact_a)
        v = simd::round_bf16(_mm512_fmadd_ps(_mm512_sub_ps(simd::load_bf16(yl + n), _mm512_loadu_ps(w.bias.data() + n)), _mm512_set1_ps(1.f / LO_SCALE), v));
    return v;
}

void q4m_vgemm::unpack(const io_t& io, const weight_t& w, const out_t& o, int m0, int rows, size_t lo_elems) {
    const __m512 zero = _mm512_setzero_ps();
#pragma omp parallel for num_threads(simd::threads())
    for (int r = 0; r < rows; r++) {
        const uint16_t* yh = io.y.data() + (size_t)r * w.n_pad;
        const uint16_t* yl = yh + lo_elems;
        float* out = o.C + (size_t)(m0 + r) * o.ldc;
        auto y = [&](int n) { return y_at(w, yh, yl, n); };
        if (o.e == epi::raw) {
            o.raw(m0 + r, yh);
            continue;
        }
        if (w.swiglu) {
            for (int h = 0; h < w.N; h += 16) {
                const int n = h / 64 * 128 + h % 64;
                _mm512_storeu_ps(out + h, _mm512_mul_ps(simd::silu(y(n)), y(n + 64)));
            }
            continue;
        }
        for (int n = 0; n < w.N; n += 16) {
            __m512 v = y(n);
            if (o.e == epi::add || o.e == epi::add_later) v = _mm512_add_ps(v, _mm512_loadu_ps(out + n));
            if (o.e == epi::relu) v = _mm512_max_ps(v, zero);
            if (o.e == epi::gelu_tanh) v = simd::gelu_tanh(v);
            if (o.e == epi::gelu_erf) v = simd::gelu_erf(v);
            if (o.e == epi::silu) v = simd::silu(v);
            _mm512_storeu_ps(out + n, v);
        }
    }
}

void q4m_vgemm::add_pending(const pending_t* p, int r, float* c) const {
    const weight_t& w = *weights_[p->weight];
    const uint16_t* yh = p->y + (size_t)r * p->ld;
    if (!w.exact_a) {
        for (int n = 0; n < w.N; n += 16) _mm512_storeu_ps(c + n, _mm512_add_ps(simd::load_bf16(yh + n), _mm512_loadu_ps(c + n)));
        return;
    }
    for (int n = 0; n < w.N; n += 16) _mm512_storeu_ps(c + n, _mm512_add_ps(y_at(w, yh, yh + p->lo, n), _mm512_loadu_ps(c + n)));
}

void q4m_vgemm::run(const rows_fn& A, int M, std::initializer_list<out_t> outs, std::array<int, 2> late, const std::function<void()>& before_late,
                   int late_from) {
    if (!outs.size() || M <= 0) return;
    std::unique_lock<std::mutex> lock(mu_, std::defer_lock);
    if (!lane_) lock.lock();
    io_t& io = io_[lane_];
    const weight_t& w0 = *weights_.at(outs.begin()->weight);
    for (const out_t& o : outs) {
        const weight_t& w = *weights_.at(o.weight);
        if (w.K != w0.K || w.perm != w0.perm || w.exact_a != w0.exact_a || w.dup != w0.dup)
            throw std::runtime_error("q4m_vgemm: outputs differ in K, perm, exact_a or exactness");
        if (w.swiglu != (o.e == epi::swiglu)) throw std::runtime_error("q4m_vgemm: epi::swiglu goes with add_swiglu weights only");
        if (o.e == epi::raw && (w.exact_a || !o.raw)) throw std::runtime_error("q4m_vgemm: epi::raw takes a sink and a weight without exact_a");
        if (o.e == epi::keep && (w.exact_a || outs.size() > 1)) throw std::runtime_error("q4m_vgemm: epi::keep takes one output, without exact_a");
        if (o.e == epi::add_later && outs.size() > 1) throw std::runtime_error("q4m_vgemm: epi::add_later takes one output");
        if (128 * (size_t)w.n_pad > (1u << 20)) throw std::runtime_error("q4m_vgemm: run takes weights of N up to 8192");
    }
    const uint32_t KC = w0.k_pad / 128;
    const bool stream = KC > seqg::KC_SINGLE;
    // exact_a: A's rest goes as more rows of the same call (right after A's rows, from a 16-row boundary), so the weights are
    // read once for both
    const int parts = w0.exact_a ? 2 : 1;
    const int cap = (int)(stream ? std::min(seqg::MAX_ROUNDS, seqg::MAX_QUEUE_REPEAT / KC) : seqg::MAX_ROUNDS) * 256 / parts;
    const int calls = (M + cap - 1) / cap;
    const int per = ((M + calls - 1) / calls + 15) / 16 * 16;   // rows of A per call, spread evenly
    if (late_from >= 0 && (late_from % 16 || late_from >= M || calls > 1 || parts > 1 || late[0] >= 0 || late[1] >= 0 || outs.size() > 1))
        throw std::runtime_error("q4m_vgemm: late_from takes a 16-row boundary of one call's rows, one output, no late rows or exact_a");
    static const bool prof = std::getenv("Q4MV_GEMM_PROF") != nullptr;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    swap_y(io);
    // one epi::add output transposed, y^T = W A^T: W (its rows in rounds of 256) the resident x, A's rows (tokens) streamed as
    // the w, when that pads less than A in rounds by W in 1024-column blocks (Q4MV_O_T=0: never)
    static const bool o_t = [] {
        const char* e = std::getenv("Q4MV_O_T");
        return !(e && e[0] == '0');
    }();
    if (o_t && parts == 1 && calls == 1 && outs.size() == 1 && outs.begin()->e == epi::add && late[0] < 0 && late[1] < 0 && late_from < 0 &&
        !w0.dup && w0.perm.empty() && KC <= seqg::KC_SINGLE) {
        weight_t& w = *weights_[outs.begin()->weight];
        const int rows16 = (M + 15) / 16 * 16;
        const uint32_t rt = (w.N + 255) / 256, nbt = (rows16 + 1023) / 1024;
        const size_t ldy = (size_t)nbt * 1024, ye = (size_t)rt * 256 * ldy;
        if (ldy <= 8192 && ye * 10 < (size_t)(rows16 + 255) / 256 * 256 * w.n_pad * 9) {
            const size_t wt_bytes = (size_t)nbt * seqg::COLUMNS * KC * seqg::W_CHUNK_WORDS * 4;
            grow(io, 0, ye, w.K);
            {
                std::unique_lock<std::mutex> lock2(mu_, std::defer_lock);
                if (lane_) lock2.lock();
                if (!w.xt.size()) make_xt(w);
                if (io.at.size() < wt_bytes || io.at_nb != nbt || io.at_kc != KC) {   // (another layout: biases where blocks were)
                    if (io.at.size() < wt_bytes) io.at = io_app_.create_bo_buffer<u8>(wt_bytes);
                    std::memset(io.at.data(), 0, io.at.size());
                    io.at.sync_to_device();
                    io.at_nb = nbt;
                    io.at_kc = KC;
                }
            }
            const auto t0 = clk::now();
            pack_x(io.at.data(), nullptr, A, w.K, w.perm, 0, M, KC, io.tmp.data(), 0, {-1, -1}, {-1, -1}, true);
            io.pending = {};
            to_dev(io.at, wt_bytes);
            free_y2(io);
            out_y(io, ye * sizeof(u16));
            const auto t1 = clk::now();
            call(shape_t{rt, KC, nbt, 0, 0, 0, 0, 0, 0}, io.y, w.xt, io.at);
            const auto t2 = clk::now();
            from_y(io, ye * sizeof(u16));
            const out_t& o = *outs.begin();
            add_t(io.y.data(), ldy, w.N, w.bias.data(), M, o.C, o.ldc);
            if (prof)
                std::fprintf(stderr, "[q4m_vgemm] T M %d K %d N %d R %d nb %u: pack %.2f npu %.2f add %.2f ms\n", M, w.K, w.N, (int)rt, nbt,
                             ms(t1 - t0), ms(t2 - t1), ms(clk::now() - t2));
            return;
        }
    }
    for (int m0 = 0; m0 < M; m0 += per) {
        const int rows = std::min(per, M - m0), rows16 = (rows + 15) / 16 * 16, R = (parts * rows16 + 255) / 256;
        const size_t xb = seqg::x_bytes(rows16, w0.k_pad), xr = seqg::x_bytes(R * 256, w0.k_pad);
        size_t n_max = 0;
        for (const out_t& o : outs) n_max = std::max<size_t>(n_max, weights_[o.weight]->n_pad);
        grow(io, xr, (size_t)R * 256 * n_max, w0.K);
        const auto t0 = clk::now();
        uint8_t* lo = w0.exact_a ? io.x.data() + xb : nullptr;
        std::array<int, 2> late_rb;
        for (int i = 0; i < 2; ++i) late_rb[i] = late[i] >= m0 && late[i] < m0 + rows ? (late[i] - m0) / 16 : -1;
        if (late_rb[1] == late_rb[0]) late_rb[1] = -1;
        const size_t x_late = late_from >= 0 ? (size_t)late_from / 16 * KC * seqg::X_BLOCK_WORDS * 4 : 0;   // (bytes)
        // late rows with one output: x and the output's flush go before before_late's wait, then only the late blocks
        // (Q4MV_LATE_PRE=0: all after it); without lo, only the late rows' pairs (the rest of their blocks goes before the
        // wait too; Q4MV_LATE_PAIR=0: the blocks)
        static const bool late_pre = [] {
            const char* e = std::getenv("Q4MV_LATE_PRE");
            return !(e && e[0] == '0');
        }();
        static const bool late_pair = [] {
            const char* e = std::getenv("Q4MV_LATE_PAIR");
            return !(e && e[0] == '0');
        }();
        const bool pre = late_pre && (late_rb[0] >= 0 || late_rb[1] >= 0) && outs.size() == 1;
        const bool pair = pre && late_pair && !lo;
        std::array<int, 2> late_r = {-1, -1};   // (pair: the late rows, of [0, rows))
        if (pair)
            for (int i = 0; i < 2; ++i) late_r[i] = late_rb[i] >= 0 ? late[i] - m0 : -1;
        if (late_from >= 0) {   // the rows before late_from and the output's flush first
            pack_x(io.x.data(), nullptr, A, w0.K, w0.perm, 0, late_from, KC, io.tmp.data(), w0.dup);
            to_dev(io.x, x_late);
            out_y(io, (size_t)rows16 * weights_[outs.begin()->weight]->n_pad * sizeof(u16));
            if (before_late) before_late();
            pack_x(io.x.data() + x_late, nullptr, A, w0.K, w0.perm, late_from, rows - late_from, KC, io.tmp.data(), w0.dup);
        } else if (pair)
            pack_x(io.x.data(), lo, A, w0.K, w0.perm, m0, rows, KC, io.tmp.data(), w0.dup, {-1, -1}, late_r);
        else
            pack_x(io.x.data(), lo, A, w0.K, w0.perm, m0, rows, KC, io.tmp.data(), w0.dup, late_rb);
        const size_t y_bytes = (size_t)parts * rows16 * weights_[outs.begin()->weight]->n_pad * sizeof(u16);
        if (pre) {
            std::memset(io.x.data() + parts * xb, 0, xr - parts * xb);
            to_dev(io.x, xr);
            out_y(io, y_bytes);
        }
        if (late_rb[0] >= 0 || late_rb[1] >= 0) {   // the late rows' 16-row blocks, once before_late allows them
            // y rows A may read for them (pending, kept, conv c: all in io.y), as pitch / offset pairs
            const std::array<std::pair<size_t, size_t>, 5> reads = {{{(size_t)weights_[outs.begin()->weight]->n_pad, 0},
                                                                     {io.pending.ld, 0},
                                                                     {io.pending.ld, io.pending.lo},
                                                                     {io.kept.ld, 0},
                                                                     {io.conv.ldc, 0}}};
            if (before_late) before_late();
            for (int r : late_r) {
                if (r < 0) continue;
                const size_t at = pack_pair(io.x.data(), nullptr, A, w0.K, w0.perm, m0, rows, r, KC, io.tmp.data(), w0.dup);
                _mm_sfence();
                io.x.sync_range_to_device_exact(at, (size_t)KC * seqg::X_BLOCK_WORDS * 4);
                for (const auto& [ld, off] : reads) {   // (as below, the pair's 2 rows)
                    if (!ld) continue;
                    const size_t a = (off + (size_t)(r & ~1) * ld) * sizeof(u16), e = std::min(y_bytes, a + 2 * ld * sizeof(u16));
                    if (a < e) io.y.sync_range_to_device_exact(a, e - a);
                }
            }
            for (int rb : late_rb) {
                if (rb < 0 || pair) continue;
                const size_t at = (size_t)rb * KC * seqg::X_BLOCK_WORDS * 4, blk = (size_t)KC * seqg::X_BLOCK_WORDS * 4;
                pack_x(io.x.data() + at, lo ? lo + at : nullptr, A, w0.K, w0.perm, m0 + 16 * rb, std::min(16, rows - 16 * rb), KC,
                       io.tmp.data(), w0.dup);
                if (!pre) continue;
                io.x.sync_range_to_device_exact(at, blk);
                if (lo) io.x.sync_range_to_device_exact(xb + at, blk);
                // the pack read these y lines back into the cache after the flush: out again before the NPU writes y
                for (const auto& [ld, off] : reads) {
                    if (!ld) continue;
                    const size_t a = (off + (size_t)16 * rb * ld) * sizeof(u16), e = std::min(y_bytes, a + 16 * ld * sizeof(u16));
                    if (a < e) io.y.sync_range_to_device_exact(a, e - a);
                }
            }
        }
        io.pending = {};   // (A read whatever was pending)
        const auto t0s = clk::now();
        if (!pre) {
            std::memset(io.x.data() + parts * xb, 0, xr - parts * xb);
            sync_par(xr - x_late, [&](size_t at, size_t n) { io.x.sync_range_to_device_exact(x_late + at, n); });   // (to_dev after x_late)
        }
        if (m0 + per >= M) free_y2(io);   // (A read the last of the other Y)
        const auto t1 = clk::now();
        for (const out_t& o : outs) {
            weight_t& w = *weights_[o.weight];
            const auto t2 = clk::now();
            const size_t ye = (size_t)rows16 * w.n_pad;
            if (late_from < 0 && !pre) out_y(io, parts * ye * sizeof(u16));
            call(shape_t{(uint32_t)R, KC, (uint32_t)(w.n_pad / 1024), 0, 0, 0, 0, 0, 0}, io.y, io.x, w.w);
            const auto t3 = clk::now();
            from_y(io, parts * ye * sizeof(u16));
            const auto t3s = clk::now();
            if (o.e == epi::keep) {
                io.kept = {io.y.data(), (size_t)w.n_pad};
                if (per < M) {   // the next call reuses Y: these rows go to a copy
                    io.kept_rows.resize((size_t)M * w.n_pad);
                    std::memcpy(io.kept_rows.data() + (size_t)m0 * w.n_pad, io.y.data(), (size_t)rows * w.n_pad * sizeof(u16));
                    io.kept.y = io.kept_rows.data();
                }
            } else if (o.e == epi::add_later && per >= M)
                io.pending = {io.y.data(), (size_t)w.n_pad, ye, parts * ye, o.weight};
            else
                unpack(io, w, o, m0, rows, ye);
            if (prof)
                std::fprintf(stderr, "[q4m_vgemm] M %d K %d N %d R %d x%d: pack %.2f npu %.2f unpack %.2f ms (sync in %.2f out %.2f)\n", rows,
                             w.K, w.N, R, parts, ms(t1 - t0), ms(t3 - t2), ms(clk::now() - t3), ms(t1 - t0s), ms(t3s - t3));
        }
    }
}

void q4m_vgemm::run_conv(const rows_fn& A, int M, int bu, int c, const std::function<void(const conv_t&)>& early, std::array<int, 2> early_rows) {
    if (M <= 0) return;
    std::unique_lock<std::mutex> lock(mu_, std::defer_lock);
    if (!lane_) lock.lock();
    io_t& io = io_[lane_];
    weight_t &g = *weights_.at(bu), &w = *weights_.at(c);
    if (!g.swiglu || w.swiglu || g.exact_a || w.exact_a || g.dup || w.dup || g.K != w.K || g.perm != w.perm || g.N != w.N || g.N % 512)
        throw std::runtime_error("q4m_vgemm: run_conv takes an add_swiglu and an add_weight of one K, perm and N (a multiple of 512), no exact_a");
    const uint32_t KC = g.k_pad / 128, KC2 = g.N / 128;
    const int cap = (int)(KC > seqg::KC_SINGLE ? std::min(seqg::MAX_ROUNDS, seqg::MAX_QUEUE_REPEAT / KC) : seqg::MAX_ROUNDS) * 256;
    const int calls = (M + cap - 1) / cap;
    const int per = ((M + calls - 1) / calls + 15) / 16 * 16;
    static const bool prof = std::getenv("Q4MV_GEMM_PROF") != nullptr;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    swap_y(io);
    for (int m0 = 0; m0 < M; m0 += per) {
        const int rows = std::min(per, M - m0), rows16 = (rows + 15) / 16 * 16, R = (rows16 + 255) / 256;
        const size_t xb = seqg::x_bytes(rows16, g.k_pad), xr = seqg::x_bytes(R * 256, g.k_pad);
        const size_t bb = seqg::x_bytes(rows16, g.N), br = seqg::x_bytes(R * 256, g.N);   // b x: KC2 chunks per 16-row block
        grow(io, xr, (size_t)R * 256 * w.n_pad, g.K);
        if (io.bx.size() < br) {
            std::unique_lock<std::mutex> lock2(mu_, std::defer_lock);
            if (lane_) lock2.lock();
            io.bx = io_app_.create_bo_buffer<u8>(br);
            io.bx.sync_to_device();   // only the NPU writes it: no zero-fill left in the host cache to land later
        }
        const auto t0 = clk::now();
        pack_x(io.x.data(), nullptr, A, g.K, g.perm, m0, rows, KC, io.tmp.data(), 0);
        io.pending = {};
        std::memset(io.x.data() + xb, 0, xr - xb);
        to_dev(io.x, xr);
        if (m0 + per >= M) free_y2(io);
        const size_t ye = (size_t)rows16 * w.n_pad;
        const auto t1 = clk::now();
        flush_out(io.bx, br);
        out_y(io, ye * sizeof(u16));
        call_chain(shape_t{(uint32_t)R, KC, (uint32_t)(g.n_pad / 1024), 3, KC2 * seqg::X_BLOCK_WORDS, 0, 0, 0, 0},
                   shape_t{(uint32_t)R, KC, (uint32_t)(w.n_pad / 1024), 0, 0, 0, 0, 0, 0}, io.y, io.x, g.w, io.bx, w.w);
        const auto t2 = clk::now();
        if (early && per >= M) {   // the blocks of early_rows first, then early (before the bulk of bx and y)
            for (int r : early_rows)
                if (r >= 0 && r < M) io.bx.sync_range_from_device_exact(seqg::x_bytes(r / 16 * 16, g.N), seqg::x_bytes(16, g.N));
            early(conv_t{io.bx.data(), KC2, nullptr, 0});
        }
        from_dev(io.bx, bb);
        from_y(io, ye * sizeof(u16));
        io.conv = {io.bx.data(), KC2, io.y.data(), (size_t)w.n_pad};
        if (per < M) {   // the next call reuses bx and Y: these rows go to copies
            io.conv_bx.resize(seqg::x_bytes((M + 15) / 16 * 16, g.N));
            io.conv_c.resize((size_t)M * w.n_pad);
            std::memcpy(io.conv_bx.data() + seqg::x_bytes(m0, g.N), io.bx.data(), bb);
            std::memcpy(io.conv_c.data() + (size_t)m0 * w.n_pad, io.y.data(), (size_t)rows * w.n_pad * sizeof(u16));
            io.conv = {io.conv_bx.data(), KC2, io.conv_c.data(), (size_t)w.n_pad};
        }
        if (prof)
            std::fprintf(stderr, "[q4m_vgemm] conv M %d K %d N %d R %d: pack %.2f npu %.2f sync out %.2f ms\n", rows, g.K, g.N, R, ms(t1 - t0),
                         ms(t2 - t1), ms(clk::now() - t2));
    }
}

void q4m_vgemm::bx_row(const conv_t& v, int r, float* out) {
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    const uint8_t* row = v.bx + (size_t)(r / 16) * v.kc * BLOCK + (r % 16 / 8) * 72 + (r % 8) * 9;
    for (uint32_t kc = 0; kc < v.kc; ++kc)
        for (int kt = 0; kt < 16; kt += 2) {   // k tiles kt, kt + 1: 16 channels
            const uint8_t* b = row + kc * BLOCK + kt * 144;
            _mm512_storeu_ps(out + 128 * kc + 8 * kt, simd::decode2(b, b + 144));
        }
}

void q4m_vgemm::pack_hidden(const io_t& io, uint8_t* x, const weight_t& w, epi act, int rows, size_t lo_elems, int KC, int kc0,
                            const x_parts* xp) {
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    const __m512 zero = _mm512_setzero_ps();
    // where 16-row block rb's hidden chunk c (of all KC) goes
    auto at = [&](int rb, int c) -> uint8_t* {
        if (!xp || xp->n <= 1) return x + ((size_t)rb * KC + c) * BLOCK;
        int p = 0;
        while (c >= xp->kc[p + 1]) p++;
        return x + xp->off[p] + ((size_t)rb * (xp->kc[p + 1] - xp->kc[p]) + c - xp->kc[p]) * BLOCK;
    };
#pragma omp parallel for num_threads(simd::threads()) schedule(dynamic)
    for (int rb = 0; rb < (rows + 15) / 16; rb++) {
        alignas(64) uint8_t b[BLOCK];
        alignas(64) float a[16][128] = {};   // the 16 rows' hidden of one kc (rows past `rows` stay 0)
        for (int kc = 0; kc < w.N / 128; kc++) {
            for (int i = 0; i < 16 && rb * 16 + i < rows; i++) {
                const uint16_t* yh = io.y.data() + (size_t)(rb * 16 + i) * w.n_pad;
                for (int kt = 0; kt < 16; kt += 2) {   // hidden [hid, hid + 16): what unpack would store, then pack_x's encode
                    const int hid = 128 * kc + 8 * kt;
                    __m512 v;
                    if (w.swiglu) {
                        const int n = hid / 64 * 128 + hid % 64;
                        v = _mm512_mul_ps(simd::silu(y_at(w, yh, yh + lo_elems, n)), y_at(w, yh, yh + lo_elems, n + 64));
                    } else {
                        v = y_at(w, yh, yh + lo_elems, hid);
                        if (act == epi::relu) v = _mm512_max_ps(v, zero);
                        if (act == epi::gelu_tanh) v = simd::gelu_tanh(v);
                        if (act == epi::gelu_erf) v = simd::gelu_erf(v);
                        if (act == epi::silu) v = simd::silu(v);
                    }
                    _mm512_store_ps(a[i] + 8 * kt, v);
                }
            }
            for (int kt = 0; kt < 16; kt++)   // pack_x's encode of the 16 rows (rows past `rows` hold 0)
                for (int i = 0; i < 16; i += 2)
                    simd::encode_pair<false>(b + kt * 144 + (i / 8) * 72 + (i % 8) * 9, simd::load_pair(a[i] + 8 * kt, a[i + 1] + 8 * kt));
            std::memcpy(at(rb, kc0 + kc), b, BLOCK);
        }
    }
}

void q4m_vgemm::run_ffn(const rows_fn& A, int M, int ffn0, int ffn1, int w2, float* C, int ldc, bool later) {
    if (M <= 0) return;
    std::unique_lock<std::mutex> lock(mu_, std::defer_lock);
    if (!lane_) lock.lock();
    std::vector<weight_t*> g = {weights_.at(ffn0).get()};
    if (ffn1 >= 0) g.push_back(weights_.at(ffn1).get());
    weight_t& d = *weights_.at(w2);
    int hidden = 0;
    for (const weight_t* w : g) {
        if (!w->swiglu || w->K != g[0]->K || w->perm != g[0]->perm || w->exact_a != g[0]->exact_a)
            throw std::runtime_error("q4m_vgemm: run_ffn takes add_swiglu weights that share K, perm and exact_a");
        if (w->N % 128) hidden = -1;
        if (hidden >= 0) hidden += w->N;
    }
    if (d.swiglu || d.exact_a || !d.perm.empty() || d.K != hidden)
        throw std::runtime_error("q4m_vgemm: run_ffn's w2 reads the hidden columns in order, 128 at a time, without exact_a");
    run_fused(A, M, g, epi::swiglu, {&d}, C, ldc, later ? w2 : -1);
}

void q4m_vgemm::run_mlp(const rows_fn& A, int M, int w1, epi act, int w2, float* C, int ldc) {
    run_mlp(A, M, w1, act, std::vector<int>{w2}, C, ldc);
}

void q4m_vgemm::run_mlp(const rows_fn& A, int M, int w1, epi act, const std::vector<int>& w2, float* C, int ldc) {
    if (M <= 0) return;
    std::unique_lock<std::mutex> lock(mu_, std::defer_lock);
    if (!lane_) lock.lock();
    const std::vector<weight_t*> g = {weights_.at(w1).get()};
    if (g[0]->swiglu || (act != epi::relu && act != epi::gelu_tanh && act != epi::gelu_erf && act != epi::silu && act != epi::store))
        throw std::runtime_error("q4m_vgemm: run_mlp takes an add_weight and an elementwise activation");
    if (w2.empty() || w2.size() > 4) throw std::runtime_error("q4m_vgemm: run_mlp takes 1 to 4 w2 parts");
    std::vector<weight_t*> d;
    int k = 0;
    for (int id : w2) {
        weight_t* p = weights_.at(id).get();
        // (parts: K unpadded, so each part's x is exactly its hidden chunks)
        if (p->swiglu || p->exact_a || !p->perm.empty() || p->N != weights_.at(w2[0])->N || (w2.size() > 1 && (p->dup || p->k_pad != p->K)))
            throw std::runtime_error("q4m_vgemm: run_mlp's w2 parts read the hidden columns in order, 128 at a time, without exact_a");
        k += p->K;
        d.push_back(p);
    }
    if (k != g[0]->N || g[0]->N % 128)
        throw std::runtime_error("q4m_vgemm: run_mlp's w2 reads the hidden columns in order, 128 at a time, without exact_a");
    run_fused(A, M, g, act, d, C, ldc, -1);
}

void q4m_vgemm::run_fused(const rows_fn& A, int M, const std::vector<weight_t*>& g, epi act, const std::vector<weight_t*>& ds, float* C,
                          int ldc, int later) {
    weight_t& d = *ds[0];
    uint32_t KC2 = 0, KC2max = 0;   // w2's whole K, its largest part's
    for (const weight_t* p : ds) {
        KC2 += p->k_pad / 128;
        KC2max = std::max<uint32_t>(KC2max, p->k_pad / 128);
    }
    const uint32_t KC1 = g[0]->k_pad / 128;
    const int parts = g[0]->exact_a ? 2 : 1;
    auto cap_of = [](uint32_t KC, int parts) {
        return (int)(KC > seqg::KC_SINGLE ? std::min(seqg::MAX_ROUNDS, seqg::MAX_QUEUE_REPEAT / KC) : seqg::MAX_ROUNDS) * 256 / parts;
    };
    // SwiGLU on the cores (act 2): each gate / up product writes its hidden chunks, in bfp16, straight into w2's A
    bool on_npu = npu_glu_ && act == epi::swiglu && parts == 1 && !d.dup && ds.size() == 1;
    int hidden_chunks = 0;
    for (const weight_t* w : g) {
        on_npu = on_npu && w->N % 512 == 0;
        hidden_chunks += w->N / 128;
    }
    on_npu = on_npu && hidden_chunks == (int)KC2;
    // GELU on the cores (act 4): w1's product writes all its n_pad / 128 chunks (the padding ones GELU(0) = 0) as one x of
    // that pitch, and each w2 part reads its chunks of it in place (Q4MV_HOST_GELU=1: the host)
    static const bool host_gelu = [] {
        const char* e = std::getenv("Q4MV_HOST_GELU");
        return e && e[0] == '1';
    }();
    bool gelu_x = !host_gelu && act == epi::gelu_tanh && g.size() == 1 && parts == 1 && hidden_chunks == (int)KC2;
    for (const weight_t* p : ds) gelu_x = gelu_x && !p->dup && p->k_pad == p->K;
    const uint32_t xpg = gelu_x ? g[0]->n_pad / 128 * seqg::X_BLOCK_WORDS : 0;   // x2's 16-row block pitch (words)
    for (const weight_t* w : g)
        if (!on_npu && 128 * (size_t)w->n_pad > (1u << 20))
            throw std::runtime_error("q4m_vgemm: a gate+up weight above 8192 columns needs SwiGLU on the cores");
    // spread rows evenly over the calls a cap allows
    auto per_of = [](int rows, int cap) {
        const int calls = (rows + cap - 1) / cap;
        return ((rows + calls - 1) / calls + 15) / 16 * 16;
    };
    // with the hidden on the NPU, w2 reads it in place at a row offset: gate / up take as many rows as their resident panel
    // allows (weights read once), and only w2 (its K streams the panel per round) splits into its own calls
    const int per = per_of(M, on_npu || gelu_x ? cap_of(KC1, 1) : std::min(cap_of(KC1, parts), cap_of(KC2max, 1)));
    static const bool prof = std::getenv("Q4MV_GEMM_PROF") != nullptr;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration t) { return std::chrono::duration<double, std::milli>(t).count(); };
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    io_t& io = io_[lane_];
    swap_y(io);
    for (int m0 = 0; m0 < M; m0 += per) {
        const int rows = std::min(per, M - m0), rows16 = (rows + 15) / 16 * 16;
        const int per2 = on_npu ? per_of(rows, cap_of(KC2, 1)) : gelu_x ? per_of(rows, cap_of(KC2max, 1)) : rows16;
        const int R1 = (parts * rows16 + 255) / 256;
        const size_t xb = seqg::x_bytes(rows16, g[0]->k_pad), xr = seqg::x_bytes(R1 * 256, g[0]->k_pad);
        // w2's x: its last call reads whole rounds from that call's first row
        const int last2 = (rows16 - 1) / per2 * per2;
        const int rows2 = std::max(R1 * 256, last2 + (rows16 - last2 + 255) / 256 * 256);   // x2's rows
        const size_t xb2 = seqg::x_bytes(rows16, KC2 * 128);
        const size_t xr2 = gelu_x ? (size_t)rows2 / 16 * xpg * 4 : seqg::x_bytes(rows2, KC2 * 128);
        x_parts xp;   // w2's parts: one x each, rows2 rows
        xp.n = (int)ds.size();
        for (int p = 0; p < xp.n; p++) {
            xp.kc[p + 1] = xp.kc[p] + ds[p]->k_pad / 128;
            xp.off[p] = seqg::x_bytes(rows2, xp.kc[p] * 128);
        }
        int n_max = d.n_pad;
        for (const weight_t* w : g) n_max = std::max(n_max, w->n_pad);
        grow(io, xr, (size_t)std::max(R1, (per2 + 255) / 256) * 256 * n_max, g[0]->K);
        if (io.x2.size() < xr2) {
            std::unique_lock<std::mutex> lock2(mu_, std::defer_lock);
            if (lane_) lock2.lock();
            io.x2 = io_app_.create_bo_buffer<u8>(xr2);
            io.x2.sync_to_device();   // the NPU path never writes it on the host: no zero-fill left in the cache to land later
        }
        const auto t0 = clk::now();
        pack_x(io.x.data(), g[0]->exact_a ? io.x.data() + xb : nullptr, A, g[0]->K, g[0]->perm, m0, rows, KC1, io.tmp.data(), g[0]->dup);
        io.pending = {};
        std::memset(io.x.data() + parts * xb, 0, xr - parts * xb);
        to_dev(io.x, xr);
        if (m0 + per >= M) free_y2(io);
        double npu = 0, host = ms(clk::now() - t0);
        int kc0 = 0;
        if (on_npu && chain_ && g.size() == 1 && per2 >= rows) {   // gate+up, then w2 on its hidden: one run
            const int n16 = rows16;
            const auto t1 = clk::now();
            out_x2(io, xr2);
            out_y(io, (size_t)n16 * d.n_pad * sizeof(u16));
            call_chain(shape_t{(uint32_t)R1, KC1, (uint32_t)(g[0]->n_pad / 1024), 2, KC2 * seqg::X_BLOCK_WORDS, 0, 0, 0, 0},
                       shape_t{(uint32_t)((n16 + 255) / 256), KC2, (uint32_t)(d.n_pad / 1024), 0, 0, 0, 0, 0, 0},
                       io.y, io.x, g[0]->w, io.x2, d.w);
            const auto t2 = clk::now();
            from_y(io, (size_t)n16 * d.n_pad * sizeof(u16));
            if (later >= 0 && per >= M)
                io.pending = {io.y.data(), (size_t)d.n_pad, 0, (size_t)n16 * d.n_pad, later};
            else
                unpack(io, d, out_t{-1, C, ldc, epi::add}, m0, rows, (size_t)n16 * d.n_pad);
            npu += ms(t2 - t1);
            host += ms(clk::now() - t2);
            if (prof)
                std::fprintf(stderr, "[q4m_vgemm] ffn (npu chain) M %d K %d H %d R %d/%d: host %.2f npu %.2f ms\n", rows, g[0]->K, d.K, R1,
                             (n16 + 255) / 256, host, npu);
            continue;
        }
        // w2 transposed, y^T = W2 hidden^T: the hidden (tokens) streams as w2's w, W2 (out channels, rounds of 256) is the
        // resident x; GELU (act 5) writes the hidden straight in that w layout, one ldx-chunk part per w2 part
        // (Q4MV_FC2_T=0: w2 on the hidden as x)
        static const bool fc2_t = [] {
            const char* e = std::getenv("Q4MV_FC2_T");
            return !(e && e[0] == '0');
        }();
        const uint32_t kct = ds[0]->k_pad / 128, nbt = (R1 * 256 + 1023) / 1024;
        bool t_mode = gelu_x && fc2_t && later < 0 && nbt * 1024 <= 8192;
        for (const weight_t* p : ds) t_mode = t_mode && p->k_pad / 128 == kct && (p->N + 255) / 256 * 256 * (size_t)nbt * 1024 <= io.y.size();
        if (t_mode) {
            const size_t part_words = (size_t)nbt * seqg::COLUMNS * kct * seqg::W_CHUNK_WORDS;
            const size_t ht_bytes = (g[0]->n_pad / 128 + kct - 1) / kct * part_words * 4;
            {
                std::unique_lock<std::mutex> lock2(mu_, std::defer_lock);
                if (lane_) lock2.lock();
                for (weight_t* p : ds)
                    if (!p->xt.size()) make_xt(*p);
                if (io.ht.size() < ht_bytes || io.ht_nb != nbt) {
                    if (io.ht.size() < ht_bytes) io.ht = io_app_.create_bo_buffer<u8>(ht_bytes);
                    std::memset(io.ht.data(), 0, io.ht.size());
                    io.ht.sync_to_device();
                    io.ht_nb = nbt;
                }
            }
            const auto t1 = clk::now();
            if (!lane_) flush_out(io.ht, ht_bytes);
            call(shape_t{(uint32_t)R1, KC1, (uint32_t)(g[0]->n_pad / 1024), 5, kct, 0, 0, 0, 0}, io.ht, io.x, g[0]->w);
            npu += ms(clk::now() - t1);
            const size_t ldy = (size_t)nbt * 1024;
            for (int p = 0; p < xp.n; p++) {
                weight_t& dp = *ds[p];
                const uint32_t rt = (dp.N + 255) / 256;
                const size_t ye = (size_t)rt * 256 * ldy;
                const auto t4 = clk::now();
                out_y(io, ye * sizeof(u16));
                call(shape_t{rt, kct, nbt, 0, 0, 0, 0, 0, p * part_words}, io.y, dp.xt, io.ht);
                const auto t5 = clk::now();
                from_y(io, ye * sizeof(u16));
                add_t(io.y.data(), ldy, dp.N, dp.bias.data(), rows, C + (size_t)m0 * ldc, ldc);
                npu += ms(t5 - t4);
                host += ms(clk::now() - t5);
                if (prof) std::fprintf(stderr, "[q4m_vgemm] fc2 T part %d: npu %.2f ms\n", p, ms(t5 - t4));
            }
            if (prof)
                std::fprintf(stderr, "[q4m_vgemm] ffn (fc2 T) M %d K %d H %d R %d/%d: host %.2f npu %.2f ms\n", rows, g[0]->K, d.K, R1,
                             (int)nbt, host, npu);
            continue;
        }
        if (gelu_x) {
            const auto t1 = clk::now();
            out_x2(io, xr2);
            call(shape_t{(uint32_t)R1, KC1, (uint32_t)(g[0]->n_pad / 1024), 4, xpg, 0, 0, 0, 0}, io.x2, io.x, g[0]->w);
            npu += ms(clk::now() - t1);
        } else if (on_npu) {
            const auto t1 = clk::now();
            out_x2(io, xr2);   // (the host does not touch x2 between these calls)
            for (weight_t* w : g) {   // hidden chunk kc0 starts kc0 blocks into each 16-row block row of KC2 blocks
                call(shape_t{(uint32_t)R1, KC1, (uint32_t)(w->n_pad / 1024), 2, KC2 * seqg::X_BLOCK_WORDS,
                             (size_t)2 * kc0 * seqg::X_BLOCK_WORDS, 0, 0, 0},
                     io.x2, io.x, w->w);
                kc0 += w->N / 128;
            }
            npu += ms(clk::now() - t1);
        } else {
            for (weight_t* w : g) {   // act(w A) -> w2's A, hidden chunks [kc0, kc0 + N / 128)
                const auto t1 = clk::now();
                const size_t ye = (size_t)rows16 * w->n_pad;
                out_y(io, parts * ye * sizeof(u16));
                call(shape_t{(uint32_t)R1, KC1, (uint32_t)(w->n_pad / 1024), 0, 0, 0, 0, 0, 0}, io.y, io.x, w->w);
                const auto t2 = clk::now();
                from_y(io, parts * ye * sizeof(u16));
                pack_hidden(io, io.x2.data(), *w, act, rows, ye, (int)KC2, kc0, &xp);
                kc0 += w->N / 128;
                npu += ms(t2 - t1);
                host += ms(clk::now() - t2);
            }
            const auto t3 = clk::now();
            if (xp.n > 1) {   // each part's rows past `rows16`
                for (int p = 0; p < xp.n; p++) {
                    const uint32_t k = (xp.kc[p + 1] - xp.kc[p]) * 128;
                    std::memset(io.x2.data() + xp.off[p] + seqg::x_bytes(rows16, k), 0, seqg::x_bytes(rows2 - rows16, k));
                }
                to_dev(io.x2, xr2);
                host += ms(clk::now() - t3);
            } else {
                if (d.dup)   // an exact w2: the hidden chunks again, right after them
                    for (int rb = 0; rb < rows16 / 16; rb++) {
                        uint8_t* x = io.x2.data() + (size_t)rb * KC2 * BLOCK;
                        std::memcpy(x + (size_t)kc0 * BLOCK, x, (size_t)kc0 * BLOCK);
                    }
                const int filled = d.dup ? 2 * kc0 : kc0;
                if (filled < (int)KC2)   // w2's K padding (none at the d1o sizes)
                    for (int rb = 0; rb < rows16 / 16; rb++)
                        std::memset(io.x2.data() + ((size_t)rb * KC2 + filled) * BLOCK, 0, (KC2 - filled) * BLOCK);
                std::memset(io.x2.data() + xb2, 0, xr2 - xb2);
                to_dev(io.x2, xr2);
                host += ms(clk::now() - t3);
            }
        }
        for (int r0 = 0; r0 < rows; r0 += per2)   // w2 from hidden row r0 (one call unless the NPU made the hidden)
            for (int p = 0; p < xp.n; p++) {   // each part of w2's K, added on its own
                weight_t& dp = *ds[p];
                const uint32_t kcp = xp.kc[p + 1] - xp.kc[p];
                const int n2 = std::min(per2, rows - r0), n16 = (n2 + 15) / 16 * 16;
                const auto t4 = clk::now();
                out_y(io, (size_t)n16 * dp.n_pad * sizeof(u16));
                // (gelu_x: one x of all the hidden chunks, read at its pitch)
                const size_t xw = gelu_x ? (size_t)r0 / 16 * xpg + (size_t)xp.kc[p] * seqg::X_BLOCK_WORDS
                                         : xp.off[p] / 4 + (size_t)r0 / 16 * kcp * seqg::X_BLOCK_WORDS;
                call(shape_t{(uint32_t)((n16 + 255) / 256), kcp, (uint32_t)(dp.n_pad / 1024), 0, 0, 0, xw, gelu_x ? xpg : 0, 0},
                     io.y, io.x2, dp.w);
                const auto t5 = clk::now();
                from_y(io, (size_t)n16 * dp.n_pad * sizeof(u16));
                if (later >= 0 && per >= M && n2 == rows && xp.n == 1)   // the one w2 call: left pending
                    io.pending = {io.y.data(), (size_t)dp.n_pad, 0, (size_t)n16 * dp.n_pad, later};
                else
                    unpack(io, dp, out_t{-1, C, ldc, epi::add}, m0 + r0, n2, (size_t)n16 * dp.n_pad);
                npu += ms(t5 - t4);
                host += ms(clk::now() - t5);
            }
        if (prof)
            std::fprintf(stderr, "[q4m_vgemm] ffn%s M %d K %d H %d R %d/%d: host %.2f npu %.2f ms\n", on_npu ? " (npu glu)" : "", rows, g[0]->K, d.K, R1,
                         (per2 + 255) / 256, host, npu);
    }
}
