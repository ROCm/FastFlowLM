// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "d1o_gemm.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "d1o_gemm_seq.hpp"
#include "d1o_simd.hpp"

namespace seqg = d1o_gemm_seq;
namespace simd = d1o_simd;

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

/// two bfp16 blocks from 16 floats (rounded to bf16 first), the same integer steps as seqg::encode_block, one block per 8 lanes.
/// rest (optional): (bf16(a) - its bfp16 value) * LO_SCALE
inline void encode2(uint8_t* o0, uint8_t* o1, const float* a, float* rest) {
    const __m512i one = _mm512_set1_epi32(1);
    __m512i u = _mm512_castps_si512(_mm512_loadu_ps(a));
    u = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), one))), 16);
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(u, 7), _mm512_set1_epi32(0xFF));
    // max exponent of each 8 lanes: three butterfly steps (swap 1, 2, 4 apart)
    const __m512i x1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i x2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i x4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512i mx = _mm512_max_epi32(ex, _mm512_permutexvar_epi32(x1, ex));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x2, mx));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x4, mx));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __m512i s = _mm512_mask_sub_epi32(mag, _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x8000)), _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(s, sh);
    const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    q = _mm512_min_epi32(_mm512_mask_add_epi32(q, up, q, one), _mm512_set1_epi32(127));
    alignas(16) uint8_t qb[16], eb[16];
    _mm_store_si128((__m128i*)qb, _mm512_cvtepi32_epi8(q));
    _mm_store_si128((__m128i*)eb, _mm512_cvtepi32_epi8(mx));
    o0[0] = eb[0];
    std::memcpy(o0 + 1, qb, 8);
    o1[0] = eb[8];
    std::memcpy(o1 + 1, qb + 8, 8);
    if (rest) {   // block value = q * 2^(mx - 133); blocks under 2^-120 decode to 0 (their rest is then the whole value)
        const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(mx, _mm512_set1_epi32(6)), _mm512_setzero_si512()), 23));
        const __m512 val = _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale);
        const __m512 a_bf = _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
        _mm512_storeu_ps(rest, _mm512_mul_ps(_mm512_sub_ps(a_bf, val), _mm512_set1_ps(LO_SCALE)));
    }
}

/// K padded to the kernel's chunk: 128, or 512 when the weights stream (more than KC_SINGLE chunks)
int pad_k(int K) {
    const int k = (K + 127) / 128 * 128;
    return k / 128 > (int)seqg::KC_SINGLE ? (K + 511) / 512 * 512 : k;
}

/// rows [r0, r0 + rows) of A -> x: block (row / 16, kc), then [16 k tiles][2 row halves][8 rows][9 B]; the last block's rows past
/// rows and the k past K are 0. lo (optional): the same for the rest of A, scaled by LO_SCALE. perm: A's channel order (empty: as
/// is). tmp: 32 K floats per thread. A task packs a 16-row block: its bytes are written by one thread, a whole kc at a time.
/// dup (an exact weight's): chunk kc < dup is also written at kc + dup.
void pack_x(uint8_t* hi, uint8_t* lo, const d1o_gemm::rows_fn& A, int K, const std::vector<int32_t>& perm, int r0, int rows, int KC,
            float* tmp, int dup) {
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
#pragma omp parallel for num_threads(simd::threads()) schedule(dynamic)
    for (int rb = 0; rb < (rows + 15) / 16; rb++) {
        float* t = tmp + (size_t)omp_get_thread_num() * 32 * K;
        const float* a[16];
        const bool full = rb * 16 + 16 <= rows;
        for (int i = 0; i < 16; i++) {
            a[i] = nullptr;
            if (rb * 16 + i >= rows) continue;
            a[i] = A(r0 + rb * 16 + i, t + (size_t)i * K);
            if (!perm.empty()) {   // gather into the second half of tmp
                float* g = t + (size_t)(16 + i) * K;
                int k = 0;
                for (; k + 16 <= K; k += 16)
                    _mm512_storeu_ps(g + k, _mm512_i32gather_ps(_mm512_loadu_si512(perm.data() + k), a[i], 4));
                for (; k < K; k++) g[k] = a[i][perm[k]];
                a[i] = g;
            }
        }
        alignas(64) uint8_t bh[BLOCK], bl[BLOCK];
        for (int kc = 0; kc < KC; kc++) {
            if (dup && kc >= dup && kc < 2 * dup) continue;   // the copy of chunk kc - dup, written with it
            if (!full || 128 * kc + 128 > K) {   // a zero block is all zero bytes
                std::memset(bh, 0, BLOCK);
                std::memset(bl, 0, BLOCK);
            }
            for (int i = 0; i < 16; i++) {
                if (!a[i]) continue;
                uint8_t* h = bh + (i / 8) * 72 + (i % 8) * 9;
                uint8_t* l = bl + (i / 8) * 72 + (i % 8) * 9;
                for (int kt = 0; kt < 16; kt += 2) {
                    const int k = 128 * kc + 8 * kt;
                    if (k + 16 > K) break;   // K is a multiple of 16 (add_weight): the rest is padding
                    float rest[16] = {};   // (read only when lo; zeroed for -Wmaybe-uninitialized)
                    encode2(h + kt * 144, h + (kt + 1) * 144, a[i] + k, lo ? rest : nullptr);
                    if (lo) encode2(l + kt * 144, l + (kt + 1) * 144, rest, nullptr);
                }
            }
            std::memcpy(hi + ((size_t)rb * KC + kc) * BLOCK, bh, BLOCK);
            if (lo) std::memcpy(lo + ((size_t)rb * KC + kc) * BLOCK, bl, BLOCK);
            if (dup && kc < dup) {
                std::memcpy(hi + ((size_t)rb * KC + kc + dup) * BLOCK, bh, BLOCK);
                if (lo) std::memcpy(lo + ((size_t)rb * KC + kc + dup) * BLOCK, bl, BLOCK);
            }
        }
    }
}

/// packed column n -> its bf16 weight row (nullptr: a padding column) and bias
using col_fn = std::function<const uint16_t*(int n, float* bias)>;

/// W -> chunk (nb, column, kc, half) = [4 jp][16 k tiles][2][8 columns][9 B], then the half's 64 bf16 biases.
/// perm: column k of the chunk is channel perm[k] of the row.
void pack_w(uint8_t* dst, const col_fn& col, const std::vector<int32_t>& perm, int K, int n_pad, int k_pad) {
    const int KC = k_pad / 128;
    const size_t half_bytes = seqg::W_HALF_WORDS * 4;
#pragma omp parallel for num_threads(simd::threads())
    for (int n = 0; n < n_pad; n++) {
        const int nb = n / 1024, c = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4, j = (n / 8) % 2, c8 = n % 8;
        float bias = 0.f;
        const uint16_t* row = col(n, &bias);
        const uint16_t b = row ? f32_to_bf16(bias) : 0;
        for (int kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + c) * KC + kc) * 2 + h) * half_bytes;
            for (int kt = 0; kt < 16; kt++) {
                uint16_t v[8] = {};
                if (row)
                    for (int i = 0; i < 8; i++) {
                        const int k = kc * 128 + kt * 8 + i;
                        if (k < K) v[i] = row[perm.empty() ? k : perm[k]];
                    }
                seqg::encode_block(chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9, v);
            }
            std::memcpy(chunk + 9216 + 2 * (n % 64), &b, 2);
        }
    }
}

/// Before every product into y: y's first page out of the host cache. Without it the NPU's write of the first line of y is
/// sometimes lost: after the product (and its from-device sync, and another one 1 ms later) the host still reads the
/// previous product's values there. Seen on the unfused FFN path in about 1 product of 100 (K 1024, N 1024 ones), each time
/// a different layer, so the scores changed run to run. Flushing that line before the product fixes it; flushing x,
/// a delay or a later re-sync do not. (d1o_attn keeps its output off offset 0 for the same reason: Q_ROW0.)
template <class B>
void flush_head(B& y) {
    y.sync_range_to_device_exact(0, 4096);
}

}  // namespace

d1o_gemm::d1o_gemm(npu_app_manager* mgr, std::mutex* npu_lock)
    : mgr_(mgr), io_app_(mgr->create_app()), mu_(npu_lock ? *npu_lock : own_mu_) {
    if (const char* e = std::getenv("D1O_HOST_GLU")) npu_glu_ = std::atoi(e) == 0;
}

int d1o_gemm::add_weight(const uint16_t* W, int N, int K, const float* bias, const int32_t* perm, bool exact_a) {
    if (N % 16 || K % 16) throw std::runtime_error("d1o_gemm: N and K must be multiples of 16");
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
    if (128 * (size_t)w->n_pad > (1u << 20)) throw std::runtime_error("d1o_gemm: N above 8192");
    w->w = io_app_.create_bo_buffer<u8>(seqg::w_bytes(w->n_pad, w->k_pad));
    pack_w(w->w.data(), [&](int n, float* b) -> const uint16_t* {
        if (n >= N) return nullptr;
        *b = bias ? bias[n] : 0.f;
        return W + (size_t)n * K;
    }, w->perm, K, w->n_pad, w->k_pad);
    w->w.sync_to_device();
    weights_.push_back(std::move(w));
    return (int)weights_.size() - 1;
}

int d1o_gemm::add_exact_weight(const float* W, int N, int K, const float* bias, bool exact_a) {
    if (K % 128) throw std::runtime_error("d1o_gemm: an exact weight's K must be a multiple of 128");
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
    const int id = add_weight(W2.data(), N, 2 * K, bias, nullptr, exact_a);
    weights_[id]->K = K;
    weights_[id]->dup = K / 128;
    return id;
}

int d1o_gemm::add_swiglu(const uint16_t* W1, const uint16_t* W3, int n0, int n1, int K, const int32_t* perm, bool exact_a) {
    if ((n1 - n0) % 16 || K % 16) throw std::runtime_error("d1o_gemm: hidden columns and K must be multiples of 16");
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
    if (128 * (size_t)w->n_pad > (1u << 20)) throw std::runtime_error("d1o_gemm: N above 8192");
    w->w = io_app_.create_bo_buffer<u8>(seqg::w_bytes(w->n_pad, w->k_pad));
    pack_w(w->w.data(), [&](int n, float* b) -> const uint16_t* {
        *b = 0.f;
        const int hid = n0 + n / 128 * 64 + n % 64;   // 128 columns: 64 gate columns, then the same 64 up columns
        if (hid >= n1) return nullptr;
        return (n % 128 < 64 ? W1 : W3) + (size_t)hid * K;
    }, w->perm, K, w->n_pad, w->k_pad);
    w->w.sync_to_device();
    weights_.push_back(std::move(w));
    return (int)weights_.size() - 1;
}

npu_app& d1o_gemm::app_for(uint32_t rounds, uint32_t kc, uint32_t nb, uint32_t act, uint32_t ldx, size_t y_elems) {
    const shape_t s{rounds, kc, nb, act, ldx, y_elems};
    auto it = apps_.find(s);
    if (it != apps_.end()) return *it->second;
    auto app = std::make_unique<npu_app>(mgr_->create_app());
    seqg::call_t call{rounds, kc, nb, nb * seqg::BLOCK_COLS, act};
    call.ldx = ldx;
    call.y_elems = y_elems;
    seqg::gen_gemm(app->seq(), call);
    return *apps_.emplace(s, std::move(app)).first->second;
}

void d1o_gemm::grow(size_t x_bytes, size_t y_elems, int k) {
    if (x_.size() < x_bytes) x_ = io_app_.create_bo_buffer<u8>(x_bytes);
    if (y_.size() < y_elems) y_ = io_app_.create_bo_buffer<u16>(y_elems);
    const size_t t = (size_t)simd::threads() * 32 * k;
    if (tmp_.size() < t) tmp_.resize(t);
}

/// y of packed columns [n, n + 16): bf16, plus the rest of A's product (its bias taken off) when exact_a
__m512 d1o_gemm::y_at(const weight_t& w, const uint16_t* yh, const uint16_t* yl, int n) {
    __m512 v = simd::load_bf16(yh + n);
    if (w.exact_a)
        v = simd::round_bf16(_mm512_fmadd_ps(_mm512_sub_ps(simd::load_bf16(yl + n), _mm512_loadu_ps(w.bias.data() + n)), _mm512_set1_ps(1.f / LO_SCALE), v));
    return v;
}

void d1o_gemm::unpack(const weight_t& w, const out_t& o, int m0, int rows, size_t lo_elems) {
    const __m512 zero = _mm512_setzero_ps();
#pragma omp parallel for num_threads(simd::threads())
    for (int r = 0; r < rows; r++) {
        const uint16_t* yh = y_.data() + (size_t)r * w.n_pad;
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
            if (o.e == epi::add) v = _mm512_add_ps(v, _mm512_loadu_ps(out + n));
            if (o.e == epi::relu) v = _mm512_max_ps(v, zero);
            if (o.e == epi::gelu_tanh) v = simd::gelu_tanh(v);
            if (o.e == epi::gelu_erf) v = simd::gelu_erf(v);
            if (o.e == epi::silu) v = simd::silu(v);
            _mm512_storeu_ps(out + n, v);
        }
    }
}

void d1o_gemm::run(const rows_fn& A, int M, std::initializer_list<out_t> outs) {
    if (!outs.size() || M <= 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    const weight_t& w0 = *weights_.at(outs.begin()->weight);
    for (const out_t& o : outs) {
        const weight_t& w = *weights_.at(o.weight);
        if (w.K != w0.K || w.perm != w0.perm || w.exact_a != w0.exact_a || w.dup != w0.dup)
            throw std::runtime_error("d1o_gemm: outputs differ in K, perm, exact_a or exactness");
        if (w.swiglu != (o.e == epi::swiglu)) throw std::runtime_error("d1o_gemm: epi::swiglu goes with add_swiglu weights only");
        if (o.e == epi::raw && (w.exact_a || !o.raw)) throw std::runtime_error("d1o_gemm: epi::raw takes a sink and a weight without exact_a");
    }
    const uint32_t KC = w0.k_pad / 128;
    const bool stream = KC > seqg::KC_SINGLE;
    // exact_a: A's rest goes as more rows of the same call (right after A's rows, from a 16-row boundary), so the weights are
    // read once for both
    const int parts = w0.exact_a ? 2 : 1;
    const int cap = (int)(stream ? std::min(seqg::MAX_ROUNDS, seqg::MAX_QUEUE_REPEAT / KC) : seqg::MAX_ROUNDS) * 256 / parts;
    const int calls = (M + cap - 1) / cap;
    const int per = ((M + calls - 1) / calls + 15) / 16 * 16;   // rows of A per call, spread evenly
    static const bool prof = std::getenv("D1O_GEMM_PROF") != nullptr;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    for (int m0 = 0; m0 < M; m0 += per) {
        const int rows = std::min(per, M - m0), rows16 = (rows + 15) / 16 * 16, R = (parts * rows16 + 255) / 256;
        const size_t xb = seqg::x_bytes(rows16, w0.k_pad), xr = seqg::x_bytes(R * 256, w0.k_pad);
        size_t n_max = 0;
        for (const out_t& o : outs) n_max = std::max<size_t>(n_max, weights_[o.weight]->n_pad);
        grow(xr, (size_t)R * 256 * n_max, w0.K);
        const auto t0 = clk::now();
        pack_x(x_.data(), w0.exact_a ? x_.data() + xb : nullptr, A, w0.K, w0.perm, m0, rows, KC, tmp_.data(), w0.dup);
        std::memset(x_.data() + parts * xb, 0, xr - parts * xb);
        const auto t0s = clk::now();
        x_.sync_to_device_bytes(xr);
        const auto t1 = clk::now();
        for (const out_t& o : outs) {
            weight_t& w = *weights_[o.weight];
            const auto t2 = clk::now();
            flush_head(y_);
            app_for((uint32_t)R, KC, (uint32_t)(w.n_pad / 1024))(y_, x_, w.w);
            const auto t3 = clk::now();
            const size_t ye = (size_t)rows16 * w.n_pad;
            y_.sync_from_device_bytes(parts * ye * sizeof(u16));
            const auto t3s = clk::now();
            unpack(w, o, m0, rows, ye);
            if (prof)
                std::fprintf(stderr, "[d1o_gemm] M %d K %d N %d R %d x%d: pack %.2f npu %.2f unpack %.2f ms (sync in %.2f out %.2f)\n", rows,
                             w.K, w.N, R, parts, ms(t1 - t0), ms(t3 - t2), ms(clk::now() - t3), ms(t1 - t0s), ms(t3s - t3));
        }
    }
}

void d1o_gemm::pack_hidden(uint8_t* x, const weight_t& w, epi act, int rows, size_t lo_elems, int KC, int kc0) {
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    const __m512 zero = _mm512_setzero_ps();
#pragma omp parallel for num_threads(simd::threads()) schedule(dynamic)
    for (int rb = 0; rb < (rows + 15) / 16; rb++) {
        alignas(64) uint8_t b[BLOCK];
        if (rb * 16 + 16 > rows) std::memset(b, 0, BLOCK);   // rows past `rows` stay 0
        for (int kc = 0; kc < w.N / 128; kc++) {
            for (int i = 0; i < 16 && rb * 16 + i < rows; i++) {
                const uint16_t* yh = y_.data() + (size_t)(rb * 16 + i) * w.n_pad;
                uint8_t* h = b + (i / 8) * 72 + (i % 8) * 9;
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
                    alignas(64) float a[16];
                    _mm512_store_ps(a, v);
                    encode2(h + kt * 144, h + (kt + 1) * 144, a, nullptr);
                }
            }
            std::memcpy(x + ((size_t)rb * KC + kc0 + kc) * BLOCK, b, BLOCK);
        }
    }
}

void d1o_gemm::run_ffn(const rows_fn& A, int M, int ffn0, int ffn1, int w2, float* C, int ldc) {
    if (M <= 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    const std::vector<weight_t*> g = {weights_.at(ffn0).get(), weights_.at(ffn1).get()};
    weight_t& d = *weights_.at(w2);
    if (!g[0]->swiglu || !g[1]->swiglu || g[0]->K != g[1]->K || g[0]->perm != g[1]->perm || g[0]->exact_a != g[1]->exact_a)
        throw std::runtime_error("d1o_gemm: run_ffn takes two add_swiglu weights that share K, perm and exact_a");
    if (d.swiglu || d.exact_a || !d.perm.empty() || d.K != g[0]->N + g[1]->N || g[0]->N % 128 || g[1]->N % 128)
        throw std::runtime_error("d1o_gemm: run_ffn's w2 reads the hidden columns in order, 128 at a time, without exact_a");
    run_fused(A, M, g, epi::swiglu, d, C, ldc);
}

void d1o_gemm::run_mlp(const rows_fn& A, int M, int w1, epi act, int w2, float* C, int ldc) {
    if (M <= 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    const std::vector<weight_t*> g = {weights_.at(w1).get()};
    weight_t& d = *weights_.at(w2);
    if (g[0]->swiglu || (act != epi::relu && act != epi::gelu_tanh && act != epi::gelu_erf && act != epi::silu && act != epi::store))
        throw std::runtime_error("d1o_gemm: run_mlp takes an add_weight and an elementwise activation");
    if (d.swiglu || d.exact_a || !d.perm.empty() || d.K != g[0]->N || g[0]->N % 128)
        throw std::runtime_error("d1o_gemm: run_mlp's w2 reads the hidden columns in order, 128 at a time, without exact_a");
    run_fused(A, M, g, act, d, C, ldc);
}

void d1o_gemm::run_fused(const rows_fn& A, int M, const std::vector<weight_t*>& g, epi act, weight_t& d, float* C, int ldc) {
    const uint32_t KC1 = g[0]->k_pad / 128, KC2 = d.k_pad / 128;
    const int parts = g[0]->exact_a ? 2 : 1;
    auto cap_of = [](uint32_t KC, int parts) {
        return (int)(KC > seqg::KC_SINGLE ? std::min(seqg::MAX_ROUNDS, seqg::MAX_QUEUE_REPEAT / KC) : seqg::MAX_ROUNDS) * 256 / parts;
    };
    const int cap = std::min(cap_of(KC1, parts), cap_of(KC2, 1));
    const int calls = (M + cap - 1) / cap;
    const int per = ((M + calls - 1) / calls + 15) / 16 * 16;
    static const bool prof = std::getenv("D1O_GEMM_PROF") != nullptr;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration t) { return std::chrono::duration<double, std::milli>(t).count(); };
    constexpr size_t BLOCK = seqg::X_BLOCK_WORDS * 4;
    // SwiGLU on the cores (act 2): each gate / up product writes its hidden chunks, in bfp16, straight into w2's A
    bool on_npu = npu_glu_ && act == epi::swiglu && parts == 1 && !d.dup;
    int hidden_chunks = 0;
    for (const weight_t* w : g) {
        on_npu = on_npu && w->N % 512 == 0;
        hidden_chunks += w->N / 128;
    }
    on_npu = on_npu && hidden_chunks == (int)KC2;
    for (int m0 = 0; m0 < M; m0 += per) {
        const int rows = std::min(per, M - m0), rows16 = (rows + 15) / 16 * 16;
        const int R1 = (parts * rows16 + 255) / 256, R2 = (rows16 + 255) / 256;
        const size_t xb = seqg::x_bytes(rows16, g[0]->k_pad), xr = seqg::x_bytes(R1 * 256, g[0]->k_pad);
        const size_t xb2 = seqg::x_bytes(rows16, d.k_pad), xr2 = seqg::x_bytes(R2 * 256, d.k_pad);
        int n_max = d.n_pad;
        for (const weight_t* w : g) n_max = std::max(n_max, w->n_pad);
        grow(xr, (size_t)std::max(R1, R2) * 256 * n_max, g[0]->K);
        if (x2_.size() < xr2) {
            x2_ = io_app_.create_bo_buffer<u8>(xr2);
            x2_.sync_to_device();   // the NPU path never writes it on the host: no zero-fill left in the cache to land later
        }
        const auto t0 = clk::now();
        pack_x(x_.data(), g[0]->exact_a ? x_.data() + xb : nullptr, A, g[0]->K, g[0]->perm, m0, rows, KC1, tmp_.data(), g[0]->dup);
        std::memset(x_.data() + parts * xb, 0, xr - parts * xb);
        x_.sync_to_device_bytes(xr);
        double npu = 0, host = ms(clk::now() - t0);
        int kc0 = 0;
        if (on_npu) {
            const auto t1 = clk::now();
            for (weight_t* w : g) {   // hidden chunk kc0 starts kc0 blocks into each 16-row block row of KC2 blocks
                flush_head(x2_);
                app_for((uint32_t)R1, KC1, (uint32_t)(w->n_pad / 1024), 2, KC2 * seqg::X_BLOCK_WORDS,
                        (size_t)2 * kc0 * seqg::X_BLOCK_WORDS)(x2_, x_, w->w);
                kc0 += w->N / 128;
            }
            npu += ms(clk::now() - t1);
        } else {
            for (weight_t* w : g) {   // act(w A) -> w2's A, hidden chunks [kc0, kc0 + N / 128)
                const auto t1 = clk::now();
                flush_head(y_);
                app_for((uint32_t)R1, KC1, (uint32_t)(w->n_pad / 1024))(y_, x_, w->w);
                const auto t2 = clk::now();
                const size_t ye = (size_t)rows16 * w->n_pad;
                y_.sync_from_device_bytes(parts * ye * sizeof(u16));
                pack_hidden(x2_.data(), *w, act, rows, ye, (int)KC2, kc0);
                kc0 += w->N / 128;
                npu += ms(t2 - t1);
                host += ms(clk::now() - t2);
            }
            const auto t3 = clk::now();
            if (d.dup)   // an exact w2: the hidden chunks again, right after them
                for (int rb = 0; rb < rows16 / 16; rb++) {
                    uint8_t* x = x2_.data() + (size_t)rb * KC2 * BLOCK;
                    std::memcpy(x + (size_t)kc0 * BLOCK, x, (size_t)kc0 * BLOCK);
                }
            const int filled = d.dup ? 2 * kc0 : kc0;
            if (filled < (int)KC2)   // w2's K padding (none at the d1o sizes)
                for (int rb = 0; rb < rows16 / 16; rb++) std::memset(x2_.data() + ((size_t)rb * KC2 + filled) * BLOCK, 0, (KC2 - filled) * BLOCK);
            std::memset(x2_.data() + xb2, 0, xr2 - xb2);
            x2_.sync_to_device_bytes(xr2);
            host += ms(clk::now() - t3);
        }
        const auto t4 = clk::now();
        flush_head(y_);
        app_for((uint32_t)R2, KC2, (uint32_t)(d.n_pad / 1024))(y_, x2_, d.w);
        const auto t5 = clk::now();
        y_.sync_from_device_bytes((size_t)rows16 * d.n_pad * sizeof(u16));
        unpack(d, out_t{-1, C, ldc, epi::add}, m0, rows, (size_t)rows16 * d.n_pad);
        npu += ms(t5 - t4);
        host += ms(clk::now() - t5);
        if (prof)
            std::fprintf(stderr, "[d1o_gemm] ffn%s M %d K %d H %d R %d/%d: host %.2f npu %.2f ms\n", on_npu ? " (npu glu)" : "", rows, g[0]->K, d.K, R1,
                         R2, host, npu);
    }
}
