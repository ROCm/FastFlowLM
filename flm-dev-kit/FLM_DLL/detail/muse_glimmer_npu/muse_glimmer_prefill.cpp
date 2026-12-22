// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_prefill.cpp
/// \brief Batched prefill of Muse-Glimmer-1.5-30B, see muse_glimmer_prefill.hpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include "muse_glimmer_prefill.hpp"

using namespace muse_cpu;

namespace {
const bool time_host = std::getenv("MUSE_TIME_HOST") != nullptr;
const bool mm_host = std::getenv("MUSE_MM_HOST") != nullptr;
const bool attn_host = std::getenv("MUSE_ATTN_HOST") != nullptr;
const bool mm_check = std::getenv("MUSE_MM_CHECK") != nullptr;
const bool no_host_opt = std::getenv("MUSE_NO_HOST_OPT") != nullptr;
const bool no_overlap = std::getenv("MUSE_NO_OVERLAP") != nullptr;
#if defined(FLM_USE_HRX)
constexpr bool is_hrx_backend = true;
#else
constexpr bool is_hrx_backend = false;
#endif
const int acc16_min_l = [] {
    const char* e = std::getenv("MUSE_ACC16_MIN_L");
    return e && *e ? std::atoi(e) : 0;
}();
using host_clock = std::chrono::steady_clock;

/// \brief adds the time since `t` to `acc` and moves `t` on
void lap(double& acc, host_clock::time_point& t) {
    const host_clock::time_point now = host_clock::now();
    acc += std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
}

const bf16* rms_weight(const muse_glimmer_layer_buffers& buf, const weight_desc_t& w) {
    return reinterpret_cast<const bf16*>((const u8*)buf.rms->data() + w.offset);
}

// ---- the host steps of the acc16 path, one row at a time, each ending in the pack of the next matmul's x ----
// The values are those of the unfused steps (rms_norm_row, add_rms_norm, sigmoid_gate up to the vector exp), the
// bf16 bits then packed as muse_acc16::pack16u packs them.

/// \brief 16 floats -> their bf16 bits into the x operand at d and one tile further
inline void pack16(uint8_t* d, __m512 v) {
    muse_acc16::pack16u(_mm512_slli_epi32(bf16_bits(v), 16), d, d + muse_acc16::TILE_BYTES);
}

/// \brief row l of the x operand (D columns) = w * bf16(x * rsqrt(mean(x^2) + eps)), rms_norm_row's values
void norm_pack_row(uint8_t* xop, size_t l, const bf16* xr, const bf16* w, int D, float eps) {
    const __m512 rv = _mm512_set1_ps(rms_scale(xr, D, eps));
    uint8_t* d = muse_acc16::row_dst(xop, l, (uint32_t)D);
    for (int i = 0; i < D; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(xr + i), rv));
        pack16(d, _mm512_mul_ps(n, load_bfloat16_to_m512(w + i)));
    }
}

/// \brief x += w * bf16(y * rsqrt(mean(y^2) + eps)), add_rms_norm's values, on one row
void add_norm_row(bf16* xr, const bf16* yr, const bf16* w, int D, float eps) {
    const __m512 rv = _mm512_set1_ps(rms_scale(yr, D, eps));
    for (int d = 0; d < D; d += 16) {
        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(yr + d), rv));
        const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(w + d)));
        store_bf16(xr + d, _mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
    }
}

/// \brief row l of the x operand (n columns) = bf16(bf16(sigmoid(g)) * o), sigmoid_gate's values
void gate_pack_row(uint8_t* xop, size_t l, const bf16* o, const bf16* g, int n) {
    const __m512 one = _mm512_set1_ps(1.0f);
    uint8_t* d = muse_acc16::row_dst(xop, l, (uint32_t)n);
    for (int i = 0; i < n; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
        const __m512 gv = load_bfloat16_to_m512(g + i);
        const __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_setzero_ps(), gv));
        const __m512 sg = round_bf16(_mm512_div_ps(one, _mm512_add_ps(one, e)));
        pack16(d, _mm512_mul_ps(sg, load_bfloat16_to_m512(o + i)));
    }
}

// ---- K-tiled 8-row tile-group packers: each worker owns disjoint 8-group (64-row) slices so
//      every BO sync boundary (yd0, ykvqg, xd, xq, attn_q, attn_o) lands on a 4096-byte page when
//      off % 64 == 0, keeping each worker's working set L2/L3-hot across invalidate -> compute -> flush ----
constexpr int PACK_KT = 256;

inline void sync_aligned(bytes& b, size_t offset, size_t nbytes, bool to_device) {
    if (nbytes == 0 || offset >= b.size()) return;
    constexpr size_t PAGE = 4096;
    const size_t start = offset & ~(PAGE - 1);
    const size_t raw_end = std::min(b.size(), offset + nbytes);
    const size_t end = std::min(b.size(), (raw_end + PAGE - 1) & ~(PAGE - 1));
    if (end <= start) return;
    if (to_device) b.sync_range_to_device_exact(start, end - start);
    else b.sync_range_from_device_exact(start, end - start);
}

struct scoped_run_slot {
    std::optional<muse_glimmer_acc16::run_handle>* slot = nullptr;
    scoped_run_slot() = default;
    explicit scoped_run_slot(std::optional<muse_glimmer_acc16::run_handle>& s) : slot(&s) {}
    scoped_run_slot(const scoped_run_slot&) = delete;
    scoped_run_slot& operator=(const scoped_run_slot&) = delete;
    ~scoped_run_slot() {
        if (slot && *slot) {
            flm::npu::release_failed_run(**slot);
            slot->reset();
        }
    }
};

struct scoped_run {
    std::optional<muse_glimmer_acc16::run_handle> r;
    scoped_run() = default;
    scoped_run(const scoped_run&) = delete;
    scoped_run& operator=(const scoped_run&) = delete;
    void set(muse_glimmer_acc16::run_handle&& h) { r.emplace(std::move(h)); }
    muse_glimmer_acc16::run_handle& get() { return *r; }
    void clear() { r.reset(); }
    void release_failed() {
        if (r) {
            flm::npu::release_failed_run(*r);
            r.reset();
        }
    }
    ~scoped_run() { release_failed(); }
};

inline void acc_sq_pd(__m512 v, __m512d& acc0, __m512d& acc1) {
    const __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
    const __m512d hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
    acc0 = _mm512_fmadd_pd(lo, lo, acc0);
    acc1 = _mm512_fmadd_pd(hi, hi, acc1);
}

void pack_normed_group(uint8_t* xop, int g, int m0, int m1, int off, const bf16* x, const bf16* w, const float rv[8],
                       int D) {
    uint8_t* const gbase = xop + (size_t)g * (size_t)(D / 8) * muse_acc16::TILE_BYTES;
    for (int k0 = 0; k0 < D; k0 += PACK_KT) {
        const int k1 = std::min(k0 + PACK_KT, D);
        uint8_t* const kbase = gbase + (size_t)(k0 / 8) * muse_acc16::TILE_BYTES;
        for (int m = m0; m < m1; m++) {
            const int l = g * 8 + m - off;
            const bf16* xr = x + (size_t)l * D;
            const __m512 rvv = _mm512_set1_ps(rv[m]);
            uint8_t* d = kbase + (size_t)m * 9;
            for (int i = k0; i < k1; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
                const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(xr + i), rvv));
                pack16(d, _mm512_mul_ps(n, load_bfloat16_to_m512(w + i)));
            }
        }
    }
}

void norm_pack_groups(uint8_t* xop, int off, const bf16* x, const bf16* w, int L, int D, float eps,
                      bytes* xd_buf = nullptr) {
    const int g0 = off / 8, g1 = (off + L + 7) / 8;
    const size_t gb = muse_acc16::x_bytes(8, (uint32_t)D);
    if (xd_buf) {
        const int n_chunks = (g1 - g0 + 7) / 8;
        prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
            const int gs = g0 + (int)c0 * 8;
            const int ge = std::min(g1, g0 + (int)c1 * 8);
            for (int g = gs; g < ge; g++) {
                const int m0 = std::max(0, off - g * 8);
                const int m1 = std::min(8, off + L - g * 8);
                float rv[8];
                for (int m = m0; m < m1; m++) rv[m] = rms_scale(x + (size_t)(g * 8 + m - off) * D, D, eps);
                pack_normed_group(xop, g, m0, m1, off, x, w, rv, D);
            }
            sync_aligned(*xd_buf, (size_t)gs * gb, (size_t)(ge - gs) * gb, true);
        });
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    prefill_pool().run(g1 - g0, [&](int64_t gi0, int64_t gi1, int) {
        for (int64_t gi = gi0; gi < gi1; gi++) {
            const int g = g0 + (int)gi;
            const int m0 = std::max(0, off - g * 8);
            const int m1 = std::min(8, off + L - g * 8);
            float rv[8];
            for (int m = m0; m < m1; m++) rv[m] = rms_scale(x + (size_t)(g * 8 + m - off) * D, D, eps);
            pack_normed_group(xop, g, m0, m1, off, x, w, rv, D);
        }
    });
}

void compute_sigmoid_gate(bf16* sg_out, const bf16* g_base, int g_stride, int L, int DQ) {
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        const __m512 one = _mm512_set1_ps(1.0f);
        for (int64_t l = l0; l < l1; l++) {
            const bf16* grow = g_base + (size_t)l * g_stride;
            bf16* sgrow = sg_out + (size_t)l * DQ;
            for (int i = 0; i < DQ; i += 16) {
                const __m512 gv = load_bfloat16_to_m512(grow + i);
                const __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_setzero_ps(), gv));
                store_bf16(sgrow + i, _mm512_div_ps(one, _mm512_add_ps(one, e)));
            }
        }
    });
}

void gate_pack_groups_pre(uint8_t* xop, int off, const bf16* o, const bf16* sg_base, int l_begin, int l_end, int DQ,
                          bytes* o_buf = nullptr, bytes* xq_buf = nullptr) {
    if (l_begin >= l_end) return;
    const int g0 = (off + l_begin) / 8, g1 = (off + l_end + 7) / 8;
    const size_t gb = muse_acc16::x_bytes(8, (uint32_t)DQ);
    auto do_range = [&](int gs, int ge) {
        for (int g = gs; g < ge; g++) {
            const int m0 = std::max(0, off + l_begin - g * 8);
            const int m1 = std::min(8, off + l_end - g * 8);
            uint8_t* const gbase = xop + (size_t)g * (size_t)(DQ / 8) * muse_acc16::TILE_BYTES;
            for (int k0 = 0; k0 < DQ; k0 += PACK_KT) {
                const int k1 = std::min(k0 + PACK_KT, DQ);
                uint8_t* const kbase = gbase + (size_t)(k0 / 8) * muse_acc16::TILE_BYTES;
                for (int m = m0; m < m1; m++) {
                    const int l = g * 8 + m - off;
                    const bf16* orow = o + (size_t)l * DQ;
                    const bf16* sgrow = sg_base + (size_t)l * DQ;
                    uint8_t* d = kbase + (size_t)m * 9;
                    for (int i = k0; i < k1; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
                        pack16(d, _mm512_mul_ps(load_bfloat16_to_m512(sgrow + i), load_bfloat16_to_m512(orow + i)));
                    }
                }
            }
        }
    };
    if (xq_buf || o_buf) {
        const int n_chunks = (g1 - g0 + 7) / 8;
        prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
            const int gs = g0 + (int)c0 * 8;
            const int ge = std::min(g1, g0 + (int)c1 * 8);
            const int ls = std::max(l_begin, gs * 8 - off);
            const int le = std::min(l_end, ge * 8 - off);
            if (o_buf) sync_aligned(*o_buf, (size_t)ls * DQ * sizeof(bf16), (size_t)(le - ls) * DQ * sizeof(bf16), false);
            do_range(gs, ge);
            if (xq_buf) sync_aligned(*xq_buf, (size_t)gs * gb, (size_t)(ge - gs) * gb, true);
        });
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    prefill_pool().run(g1 - g0, [&](int64_t gi0, int64_t gi1, int) { do_range(g0 + (int)gi0, g0 + (int)gi1); });
}

void gate_pack_groups(uint8_t* xop, int off, const bf16* o, const bf16* g_base, int g_stride, int l_begin, int l_end,
                      int DQ, bytes* o_buf = nullptr, bytes* xq_buf = nullptr) {
    if (l_begin >= l_end) return;
    const int g0 = (off + l_begin) / 8, g1 = (off + l_end + 7) / 8;
    const size_t gb = muse_acc16::x_bytes(8, (uint32_t)DQ);
    auto do_range = [&](int gs, int ge) {
        const __m512 one = _mm512_set1_ps(1.0f);
        for (int g = gs; g < ge; g++) {
            const int m0 = std::max(0, off + l_begin - g * 8);
            const int m1 = std::min(8, off + l_end - g * 8);
            uint8_t* const gbase = xop + (size_t)g * (size_t)(DQ / 8) * muse_acc16::TILE_BYTES;
            for (int k0 = 0; k0 < DQ; k0 += PACK_KT) {
                const int k1 = std::min(k0 + PACK_KT, DQ);
                uint8_t* const kbase = gbase + (size_t)(k0 / 8) * muse_acc16::TILE_BYTES;
                for (int m = m0; m < m1; m++) {
                    const int l = g * 8 + m - off;
                    const bf16* orow = o + (size_t)l * DQ;
                    const bf16* grow = g_base + (size_t)l * g_stride;
                    uint8_t* d = kbase + (size_t)m * 9;
                    for (int i = k0; i < k1; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
                        const __m512 gv = load_bfloat16_to_m512(grow + i);
                        const __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_setzero_ps(), gv));
                        const __m512 sg = round_bf16(_mm512_div_ps(one, _mm512_add_ps(one, e)));
                        pack16(d, _mm512_mul_ps(sg, load_bfloat16_to_m512(orow + i)));
                    }
                }
            }
        }
    };
    if (xq_buf || o_buf) {
        const int n_chunks = (g1 - g0 + 7) / 8;
        prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
            const int gs = g0 + (int)c0 * 8;
            const int ge = std::min(g1, g0 + (int)c1 * 8);
            const int ls = std::max(l_begin, gs * 8 - off);
            const int le = std::min(l_end, ge * 8 - off);
            if (o_buf) sync_aligned(*o_buf, (size_t)ls * DQ * sizeof(bf16), (size_t)(le - ls) * DQ * sizeof(bf16), false);
            do_range(gs, ge);
            if (xq_buf) sync_aligned(*xq_buf, (size_t)gs * gb, (size_t)(ge - gs) * gb, true);
        });
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    prefill_pool().run(g1 - g0, [&](int64_t gi0, int64_t gi1, int) { do_range(g0 + (int)gi0, g0 + (int)gi1); });
}

void add_norm_pack_groups(uint8_t* xop, int off, bf16* x, const bf16* yo, const bf16* wp, const bf16* wf, int l_begin,
                          int l_end, int D, float post_eps, float norm_eps, bytes* y_buf = nullptr,
                          bytes* xd_buf = nullptr) {
    if (l_begin >= l_end) return;
    const int g0 = (off + l_begin) / 8, g1 = (off + l_end + 7) / 8;
    const size_t gb = muse_acc16::x_bytes(8, (uint32_t)D);
    auto do_range = [&](int gs, int ge) {
        for (int g = gs; g < ge; g++) {
            const int m0 = std::max(0, off + l_begin - g * 8);
            const int m1 = std::min(8, off + l_end - g * 8);
            float rv_next[8];
            for (int m = m0; m < m1; m++) {
                const int l = g * 8 + m - off;
                bf16* xr = x + (size_t)l * D;
                const bf16* yr = yo + (size_t)l * D;
                const __m512 rvp = _mm512_set1_ps(rms_scale(yr, D, post_eps));
                if (wf) {
                    __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
                    for (int d = 0; d < D; d += 16) {
                        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(yr + d), rvp));
                        const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(wp + d)));
                        const __m512i xnb = bf16_bits(_mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + d), _mm512_cvtepi32_epi16(xnb));
                        acc_sq_pd(_mm512_castsi512_ps(_mm512_slli_epi32(xnb, 16)), acc0, acc1);
                    }
                    rv_next[m] = 1.0f / std::sqrt((float)(hsum_pd(_mm512_add_pd(acc0, acc1)) / D) + norm_eps);
                } else {
                    for (int d = 0; d < D; d += 16) {
                        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(yr + d), rvp));
                        const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(wp + d)));
                        store_bf16(xr + d, _mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
                    }
                }
            }
            if (wf) pack_normed_group(xop, g, m0, m1, off, x, wf, rv_next, D);
        }
    };
    if (y_buf || xd_buf) {
        const int n_chunks = (g1 - g0 + 7) / 8;
        prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
            const int gs = g0 + (int)c0 * 8;
            const int ge = std::min(g1, g0 + (int)c1 * 8);
            const int ls = std::max(l_begin, gs * 8 - off);
            const int le = std::min(l_end, ge * 8 - off);
            if (y_buf) sync_aligned(*y_buf, (size_t)(off + ls) * D * sizeof(bf16), (size_t)(le - ls) * D * sizeof(bf16), false);
            do_range(gs, ge);
            if (wf && xd_buf) sync_aligned(*xd_buf, (size_t)gs * gb, (size_t)(ge - gs) * gb, true);
        });
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    prefill_pool().run(g1 - g0, [&](int64_t gi0, int64_t gi1, int) { do_range(g0 + (int)gi0, g0 + (int)gi1); });
}

void down_add_norm_pack_groups(uint8_t* xop, int off, bf16* x, const bf16* y0, const bf16* y1, const bf16* wp,
                               const bf16* next_in_norm, int L, int D, float post_eps, float norm_eps) {
    const int g0 = off / 8, g1 = (off + L + 7) / 8;
    prefill_pool().run(g1 - g0, [&](int64_t gi0, int64_t gi1, int) {
        thread_local std::vector<bf16> sum;
        if (sum.size() < (size_t)D) sum.resize(D);
        for (int64_t gi = gi0; gi < gi1; gi++) {
            const int g = g0 + (int)gi;
            const int m0 = std::max(0, off - g * 8);
            const int m1 = std::min(8, off + L - g * 8);
            float rv_next[8];
            for (int m = m0; m < m1; m++) {
                const int l = g * 8 + m - off;
                const bf16* a = y0 + (size_t)l * D;
                const bf16* b = y1 + (size_t)l * D;
                __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
                for (int d = 0; d < D; d += 16) {
                    const __m512i sb = bf16_bits(_mm512_add_ps(load_bfloat16_to_m512(a + d), load_bfloat16_to_m512(b + d)));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sum.data() + d), _mm512_cvtepi32_epi16(sb));
                    acc_sq_pd(_mm512_castsi512_ps(_mm512_slli_epi32(sb, 16)), s0, s1);
                }
                const __m512 rvp = _mm512_set1_ps(1.0f / std::sqrt((float)(hsum_pd(_mm512_add_pd(s0, s1)) / D) + post_eps));
                bf16* xr = x + (size_t)l * D;
                if (next_in_norm) {
                    __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
                    for (int d = 0; d < D; d += 16) {
                        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(sum.data() + d), rvp));
                        const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(wp + d)));
                        const __m512i xnb = bf16_bits(_mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(xr + d), _mm512_cvtepi32_epi16(xnb));
                        acc_sq_pd(_mm512_castsi512_ps(_mm512_slli_epi32(xnb, 16)), acc0, acc1);
                    }
                    rv_next[m] = 1.0f / std::sqrt((float)(hsum_pd(_mm512_add_pd(acc0, acc1)) / D) + norm_eps);
                } else {
                    for (int d = 0; d < D; d += 16) {
                        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(sum.data() + d), rvp));
                        const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(wp + d)));
                        store_bf16(xr + d, _mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
                    }
                }
            }
            if (next_in_norm) pack_normed_group(xop, g, m0, m1, off, x, next_in_norm, rv_next, D);
        }
    });
}

/// \brief rope_store_kv reading the k|v|q|gate rows without writing them (an NPU output buffer: the host must not
///        dirty its lines), the K / V rows into the cache and the normed + roped q heads to q_out ([L][DQ])
void rope_store_kv_to(const bf16* kvqg, int l_begin, int l_end, const muse_glimmer_desc& desc, const rope_table& rope,
                      const kv_cache_view& kv, int pos0, const bf16* q_norm, const bf16* k_norm, bool rope_on,
                      bf16* q_out, bytes* ykvqg_buf = nullptr, bytes* attn_q_buf = nullptr, int off = 0) {
    if (l_begin >= l_end) return;
    const int DH = desc.DH, half = desc.RoPE_DIM / 2;
    assert(half * 2 == DH && half % 16 == 0);
    const int stride = desc.kvqg_stride();
    const float eps = desc.rms_norm_eps;
    auto do_rows = [&](int l0, int l1) {
        for (int l = l0; l < l1; l++) {
            const float* c = rope_on ? rope.cos_t.data() + (size_t)l * half : nullptr;
            const float* s = rope_on ? rope.sin_t.data() + (size_t)l * half : nullptr;
            const bf16* row = kvqg + (size_t)l * stride;
            for (uint32_t h = 0; h < desc.num_kv_heads; h++) {
                bf16* k = kv.row(0, h, pos0 + l);
                rms_norm_row(k, row + h * DH, k_norm, DH, eps);
                if (rope_on) head_rope(k, half, c, s);
                memcpy(kv.row(1, h, pos0 + l), row + desc.DK + h * DH, DH * sizeof(bf16));
            }
            bf16* qr = q_out + (size_t)l * desc.DQ;
            for (uint32_t h = 0; h < desc.num_heads; h++) {
                bf16* q = qr + h * DH;
                rms_norm_row(q, row + desc.DK + desc.DV + h * DH, q_norm, DH, eps);
                if (rope_on) head_rope(q, half, c, s);
            }
        }
    };
    if (ykvqg_buf || attn_q_buf) {
        const int n_rows = l_end - l_begin;
        const int n_chunks = (n_rows + 63) / 64;
        prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
            const int ls = l_begin + (int)c0 * 64;
            const int le = std::min(l_end, l_begin + (int)c1 * 64);
            if (ykvqg_buf)
                sync_aligned(*ykvqg_buf, (size_t)(off + ls) * stride * sizeof(bf16),
                             (size_t)(le - ls) * stride * sizeof(bf16), false);
            do_rows(ls, le);
            if (attn_q_buf)
                sync_aligned(*attn_q_buf, (size_t)ls * desc.DQ * sizeof(bf16),
                             (size_t)(le - ls) * desc.DQ * sizeof(bf16), true);
        });
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    prefill_pool().run(l_end - l_begin,
                       [&](int64_t l0, int64_t l1, int) { do_rows(l_begin + (int)l0, l_begin + (int)l1); });
}

void sync_kv_slice(buffer<bf16>& kv_cache, const muse_glimmer_desc& desc, uint32_t MAX_L, int pos0, int l_begin,
                   int l_end) {
    if (!kv_cache.has_bo() || l_begin >= l_end) return;
    const size_t row_bytes = desc.kv_col_row() * sizeof(bf16);
    const size_t blocks = (desc.DK + desc.DV) / desc.kv_col_row();
    const size_t nbytes = (size_t)(l_end - l_begin) * row_bytes;
    if (is_hrx_backend || no_host_opt || blocks <= 1) {
        for (size_t b = 0; b < blocks; b++) {
            sync_aligned(kv_cache, (b * MAX_L + (size_t)(pos0 + l_begin)) * row_bytes, nbytes, true);
        }
    } else {
        prefill_pool().run((int64_t)blocks, [&](int64_t b0, int64_t b1, int) {
            for (int64_t b = b0; b < b1; b++) {
                sync_aligned(kv_cache, ((size_t)b * MAX_L + (size_t)(pos0 + l_begin)) * row_bytes, nbytes, true);
            }
        });
    }
}
}  // namespace

// =============================================================================
// weight views: every block in the proj order (row blocks in pairs)
// =============================================================================
q4k_matrix muse_glimmer_prefill_context::kvqg(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.attn_k.offset;
    m.K = desc.D;
    m.N = desc.kvqg_stride();   // k, v, q, gate back to back, each reorder_cpy(.., 2) on its own
    return m;
}

q4k_matrix muse_glimmer_prefill_context::o(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.attn_output.offset;
    m.K = desc.DQ;
    m.N = desc.D;
    return m;
}

q4k_matrix muse_glimmer_prefill_context::up_gate(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.ffn_up.offset;
    m.K = desc.D;
    m.N = 2 * desc.ffn_width;   // [up SLAB | gate SLAB] per round
    return m;
}

q4k_matrix muse_glimmer_prefill_context::down(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.ffn_down.offset;
    m.K = desc.ffn_width;
    m.N = desc.D;
    return m;
}

// =============================================================================
// forward
// =============================================================================
void muse_glimmer_prefill_context::_reserve(int L) {
    if (L <= capacity) return;
    capacity = L;
    const size_t D = desc.D, F = desc.ffn_width;
    xn.resize((size_t)L * D);
    kvqg_out.resize((size_t)L * desc.kvqg_stride());
    attn_out.resize((size_t)L * desc.DQ);
    proj_out.resize((size_t)L * D);
    fused.resize((size_t)L * 2 * F);
    hid.resize((size_t)L * F);
}

void muse_glimmer_prefill_context::prewarm(int L) {
    _reserve(L);
    prefill_pool();   // its threads start here
}

void muse_glimmer_prefill_context::_mm(bf16* y, const q4k_matrix& w, buffer<u8>& proj, const bf16* x, int L,
                                       int glu_piece) {
    if (!npu_mm) {
        if (!glu_piece) {
            dequant_mm(y, w, x, L);
            return;
        }
        dequant_mm(fused.data(), w, x, L);
        silu_glu(y, fused.data(), L, w.N / 2, glu_piece);
        return;
    }
    muse_glimmer_prefill_overlay::dq_weight dw;
    dw.offset = (size_t)(w.base - proj.data());
    overlay->dequant_mm(y, x, L, proj, dw, w.K, w.N, glu_piece);
    if (mm_check) {
        const int Dy = glu_piece ? w.N / 2 : w.N;
        std::vector<bf16> ref((size_t)L * Dy);
        if (glu_piece) {
            dequant_mm(fused.data(), w, x, L);
            silu_glu(ref.data(), fused.data(), L, Dy, glu_piece);
        } else {
            dequant_mm(ref.data(), w, x, L);
        }
        double dot = 0, na = 0, nb = 0, nd = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            const double a = (float)y[i], b = (float)ref[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            nd += (a - b) * (a - b);
        }
        std::cout << "[muse mm check] " << w.K << " -> " << w.N << (glu_piece ? " glu" : "") << " L " << L
                  << ": cos " << dot / std::sqrt(na * nb + 1e-30) << " rel-rms " << std::sqrt(nd / (nb + 1e-30))
                  << std::endl;
    }
}

void muse_glimmer_prefill_context::forward(bf16* x, int L, int pos0, std::vector<muse_glimmer_layer_buffers>& layers,
                                           uint32_t MAX_L) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    const host_clock::time_point t0 = host_clock::now();
    rope.build(L, desc, pos0);

    npu_mm = overlay && !mm_host;
    npu_attn = overlay && !attn_host && L <= muse_glimmer_prefill_overlay::MAX_ROWS;
    use_acc16 = acc16 && npu_mm && npu_attn && !mm_check && L >= acc16_min_l;
    const bool use_sw_attn = use_acc16 && acc16->has_switched_attn();
    if (overlay) {
        overlay->reset_timers();
        if (!use_sw_attn) {
            overlay->invalidate();   // the decode layers / lm_head ran since the last forward()
            if (npu_attn) overlay->prepare_attention(L, pos0, MAX_L);
        }
    }

    if (use_acc16) {
        acc16->reset_timers();
        acc16->prepare(L, pos0);
        if (use_sw_attn) acc16->prepare_attn(L, pos0, MAX_L);
        host_clock::time_point t = host_clock::now();
        const int D = desc.D;
        const bf16* w = rms_weight(layers[0], desc.layer.input_norm);
        uint8_t* xd = acc16->x_d();
        const int off = acc16->row_off();
        const bool can_fuse = !is_hrx_backend && !no_host_opt && (off % 64 == 0) && acc16->is_single_down();
        const bool use_ovl = !is_hrx_backend && can_fuse && acc16->num_chunks() >= 2 && !no_overlap;
        if (no_host_opt) {
            prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                for (int64_t l = l0; l < l1; l++) norm_pack_row(xd, off + l, x + (size_t)l * D, w, D, desc.rms_norm_eps);
            });
        } else {
            norm_pack_groups(xd, off, x, w, L, D, desc.rms_norm_eps, can_fuse ? &acc16->x_d_buf() : nullptr);
        }
        lap(stage_us[S_NORM], t);
        muse_vision_array_lock array(use_sw_attn);
        if (use_ovl) {
            std::optional<muse_glimmer_acc16::run_handle> pending_kvqg[2];
            scoped_run_slot g0(pending_kvqg[0]), g1(pending_kvqg[1]);
            for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
                const bool has_next = layer + 1 < desc.num_hidden_layers;
                buffer<u8>* next_proj = has_next ? layers[layer + 1].proj : nullptr;
                const bf16* next_norm = has_next ? rms_weight(layers[layer + 1], desc.layer.input_norm) : nullptr;
                _acc16_layer_ovl(layer, x, L, pos0, layers[layer], next_proj, next_norm, MAX_L, pending_kvqg);
            }
        } else {
            for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
                const bf16* next =
                    layer + 1 < desc.num_hidden_layers ? rms_weight(layers[layer + 1], desc.layer.input_norm) : nullptr;
                _acc16_layer(layer, x, L, pos0, layers[layer], next, MAX_L);
                if (on_layer) on_layer(layer, x, L, pos0);
            }
        }
    } else {
        for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
            _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
            _mlp(layer, x, L, layers[layer]);
            if (on_layer) on_layer(layer, x, L, pos0);
        }
    }

    if (time_host) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm k|v|q|g, o", "q/k norm + rope + kv store",
                                             "attention", "dequant_mm mlp", "gate + glu + residual", "kv cache sync"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[muse prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), matmuls on "
                  << (use_acc16 ? (acc16->is_share() ? "npu (acc16s)" : "npu (acc16)")
                                : npu_mm ? "npu (overlay)" : "host")
                  << ", attention on " << (use_sw_attn ? "npu (switched)" : npu_attn ? "npu" : "host") << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
        }
        if (overlay) {
            std::cout << "    overlay: dequant_mm runs " << overlay->mm_us / 1000.0 << " ms (" << overlay->mm_calls
                      << "), attention runs " << overlay->attn_us / 1000.0 << " ms (" << overlay->attn_calls
                      << "), BO syncs " << overlay->sync_us / 1000.0 << " ms, copies " << overlay->copy_us / 1000.0
                      << " ms" << std::endl;
        }
        if (use_acc16) {
            std::cout << "    acc16: runs " << acc16->run_us / 1000.0 << " ms (" << acc16->calls << "), BO syncs "
                      << acc16->sync_us / 1000.0 << " ms";
            if (use_sw_attn) {
                std::cout << ", switched attn " << acc16->attn_us / 1000.0 << " ms (" << acc16->attn_calls
                          << "), attn syncs " << acc16->attn_sync_us / 1000.0 << " ms";
            }
            std::cout << std::endl;
            std::cout << "    acc16 ops: kvqg " << acc16->op_us[0] / 1000.0 << " ms, o " << acc16->op_us[1] / 1000.0
                      << " ms, glu " << acc16->op_us[2] / 1000.0 << " ms, down0 " << acc16->op_us[3] / 1000.0
                      << " ms, down1 " << acc16->op_us[4] / 1000.0 << " ms" << std::endl;
        }
    }
}

void muse_glimmer_prefill_context::_acc16_layer_ovl(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                                                    buffer<u8>* next_proj, const bf16* next_in_norm, uint32_t MAX_L,
                                                    std::optional<muse_glimmer_acc16::run_handle> pending_kvqg[2]) {
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D, DQ = desc.DQ, stride = desc.kvqg_stride();
    const int off = acc16->row_off();
    const bool sw = acc16->has_switched_attn();
    const int n_chunks = acc16->num_chunks();
    const int kd_split = acc16->kd_head_chunks() * (int)muse_acc16::ROUND_M - off;
    const int og_split = acc16->og_head_chunks() * (int)muse_acc16::ROUND_M - off;
    host_clock::time_point t = host_clock::now();

    // Stage 1: k|v|q|gate head + tail; overlap head's RoPE + KV-cache sync with tail on NPU
    if (!pending_kvqg[0]) {
        pending_kvqg[0].emplace(acc16->start_kvqg_part(0, *buf.proj));
        pending_kvqg[1].emplace(acc16->start_kvqg_part(1, *buf.proj));
    }
    const bf16* y = acc16->y_kvqg();
    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    const bf16* rr = buf.rope_rms->data();
    bf16* q_dst = sw ? acc16->attn_q_rows() : overlay->q_rows();

    acc16->wait_kvqg_part(0, *pending_kvqg[0], *buf.proj);
    pending_kvqg[0].reset();
    lap(stage_us[S_MM_ATTN], t);
    rope_store_kv_to(y, 0, kd_split, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                     desc.has_rope(layer), q_dst, &acc16->y_kvqg_buf(), sw ? &acc16->attn_q_buf() : nullptr, off);
    lap(stage_us[S_ROPE_KV], t);
    sync_kv_slice(*buf.kv_cache, desc, MAX_L, pos0, 0, kd_split);
    lap(stage_us[S_SYNC], t);

    acc16->wait_kvqg_part(1, *pending_kvqg[1], *buf.proj);
    pending_kvqg[1].reset();
    lap(stage_us[S_MM_ATTN], t);
    rope_store_kv_to(y, kd_split, L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                     desc.has_rope(layer), q_dst, &acc16->y_kvqg_buf(), sw ? &acc16->attn_q_buf() : nullptr, off);
    lap(stage_us[S_ROPE_KV], t);
    sync_kv_slice(*buf.kv_cache, desc, MAX_L, pos0, kd_split, L);
    lap(stage_us[S_SYNC], t);

    // Stage 2: attention + sigmoid(gate) + progressive sentinel-driven gate*o packing -> o head/tail
    const bf16* g = y + desc.DK + desc.DV + desc.DQ;
    const bf16* o_rows = sw ? acc16->attn_o_rows() : overlay->o_rows();
    uint8_t* xq = acc16->x_q();
    int packed_to = 0;
    if (sw) {
        // In gen_switched_attn_seq, round r_sent = r_last + 2 only launches after round r_last's S2MM AXI BRESP
        // completed, so non-sentinel head=1 words on row r_sent*128+{0,64} guarantee rows [0, l1) are visible in RAM.
        const int Q_chunks = acc16->attn_padded_rows() / 128;
        int sent_round[8], sent_l1[8];
        constexpr uint32_t SENTINEL = 0xFFFFFFFFu;
        int n_sent = 0;
        bf16* const attn_o_ptr = acc16->attn_o_buf().data();
        const int max_c = std::min(n_chunks - 1, 8);
        for (int c = 0; c < max_c; c++) {
            const int l1 = std::min(L, (c + 1) * (int)muse_acc16::ROUND_M - off);
            if (l1 <= 0) continue;
            const int r_sent = (l1 - 1) / 128 + 2;
            if (r_sent >= Q_chunks) break;
            sent_round[n_sent] = r_sent;
            sent_l1[n_sent] = l1;
            n_sent++;
            for (int col = 0; col < 2; col++) {
                const size_t row = (size_t)r_sent * 128 + (size_t)col * 64;
                bf16* p = attn_o_ptr + row * DQ + 2048;
                for (int cu = 0; cu < 4; cu++) std::memcpy(static_cast<void*>(p + cu * 512), &SENTINEL, sizeof(SENTINEL));
                acc16->attn_o_buf().sync_range_to_device_exact(
                    row * (size_t)DQ * sizeof(bf16) + 2048 * sizeof(bf16), 4096);
            }
        }
        acc16->start_attn(*buf.kv_cache, layer, desc.is_sliding(layer), false);
        compute_sigmoid_gate(attn_out.data(), g, stride, L, DQ);
        if (n_sent > 0) {
            bool attn_done = false;
            for (int s = 0; s < n_sent && !attn_done; s++) {
                const int r_sent = sent_round[s];
                uint32_t spin = 0;
                while (!attn_done) {
                    bool ready = true;
                    for (int col = 0; col < 2; col++) {
                        const size_t row = (size_t)r_sent * 128 + (size_t)col * 64;
                        acc16->attn_o_buf().sync_range_from_device_exact(
                            row * (size_t)DQ * sizeof(bf16) + 2048 * sizeof(bf16), 4096);
                        const bf16* p = attn_o_ptr + row * DQ + 2048;
                        for (int cu = 0; cu < 4; cu++) {
                            uint32_t v = 0;
                            std::memcpy(&v, p + cu * 512, sizeof(v));
                            if (v == SENTINEL) {
                                ready = false;
                                break;
                            }
                        }
                        if (!ready) break;
                    }
                    if (ready) break;
                    if ((++spin & 15u) == 0u && acc16->poll_attn(layer)) attn_done = true;
                    else _mm_pause();
                }
                if (!attn_done) {
                    gate_pack_groups_pre(xq, off, o_rows, attn_out.data(), packed_to, sent_l1[s], DQ,
                                         &acc16->attn_o_buf(), &acc16->x_q_buf());
                    packed_to = sent_l1[s];
                }
            }
        }
        const bool attn_retried = acc16->finish_attn(*buf.kv_cache, layer, desc.is_sliding(layer), false);
        if (attn_retried) packed_to = 0;
    } else {
        overlay->invalidate();
        overlay->attention_in_place(*buf.kv_cache, layer, desc.is_sliding(layer));
    }
    lap(stage_us[S_ATTN], t);

    auto pack_o_range = [&](int ls, int le) {
        if (ls >= le) return;
        if (sw) {
            gate_pack_groups_pre(xq, off, o_rows, attn_out.data(), ls, le, DQ, &acc16->attn_o_buf(),
                                 &acc16->x_q_buf());
        } else {
            gate_pack_groups(xq, off, o_rows, g, stride, ls, le, DQ, nullptr, &acc16->x_q_buf());
        }
    };
    if (packed_to < og_split) {
        pack_o_range(packed_to, og_split);
        packed_to = og_split;
    }
    lap(stage_us[S_GLU_ADD], t);

    // Stage 3: o head/tail <-> post-attn norm/pack <-> up|gate GLU head/tail -> down0 head/tail
    scoped_run o_h, o_t, glu_h, glu_t, dn_h, dn_t;
    o_h.set(acc16->start_o_part(0, *buf.proj));
    if (packed_to < L) {
        pack_o_range(packed_to, L);
        packed_to = L;
    }
    o_t.set(acc16->start_o_part(1, *buf.proj));
    lap(stage_us[S_GLU_ADD], t);

    const bf16* yo = acc16->y_out(0);
    const bf16* wp_attn = rms_weight(buf, W.post_attention_norm);
    const bf16* wf_pre = rms_weight(buf, W.pre_feedforward_norm);
    uint8_t* xd = acc16->x_d();

    acc16->wait_o_part(0, o_h.get(), *buf.proj);
    o_h.clear();
    lap(stage_us[S_MM_ATTN], t);
    add_norm_pack_groups(xd, off, x, yo, wp_attn, wf_pre, 0, og_split, D, desc.post_norm_eps, desc.rms_norm_eps,
                         &acc16->y_out_buf(0), &acc16->x_d_buf());
    lap(stage_us[S_GLU_ADD], t);
    glu_h.set(acc16->start_glu_part(0, *buf.proj));

    acc16->wait_o_part(1, o_t.get(), *buf.proj);
    o_t.clear();
    lap(stage_us[S_MM_ATTN], t);
    add_norm_pack_groups(xd, off, x, yo, wp_attn, wf_pre, og_split, L, D, desc.post_norm_eps, desc.rms_norm_eps,
                         &acc16->y_out_buf(0), &acc16->x_d_buf());
    lap(stage_us[S_GLU_ADD], t);
    glu_t.set(acc16->start_glu_part(1, *buf.proj));
    dn_h.set(acc16->start_down0_part(0, *buf.proj));
    dn_t.set(acc16->start_down0_part(1, *buf.proj));

    const bool gh_retried = acc16->wait_glu_part(0, glu_h.get(), *buf.proj);
    glu_h.clear();
    const bool gt_retried = acc16->wait_glu_part(1, glu_t.get(), *buf.proj);
    glu_t.clear();
    if (gh_retried || gt_retried) {
        dn_h.release_failed();
        dn_t.release_failed();
        dn_h.set(acc16->start_down0_part(0, *buf.proj));
        dn_t.set(acc16->start_down0_part(1, *buf.proj));
    }
    lap(stage_us[S_MM_MLP], t);

    // Stage 4: down0 head/tail <-> post-ffn norm/pack -> pre-queue next layer's kvqg head/tail + overlap on_layer
    const bf16* wp_ffn = rms_weight(buf, W.post_feedforward_norm);
    acc16->wait_down0_part(0, dn_h.get(), *buf.proj);
    dn_h.clear();
    lap(stage_us[S_MM_MLP], t);
    add_norm_pack_groups(xd, off, x, yo, wp_ffn, next_in_norm, 0, kd_split, D, desc.post_norm_eps, desc.rms_norm_eps,
                         &acc16->y_out_buf(0), next_in_norm ? &acc16->x_d_buf() : nullptr);
    lap(stage_us[S_GLU_ADD], t);
    if (next_proj) pending_kvqg[0].emplace(acc16->start_kvqg_part(0, *next_proj));

    acc16->wait_down0_part(1, dn_t.get(), *buf.proj);
    dn_t.clear();
    lap(stage_us[S_MM_MLP], t);
    add_norm_pack_groups(xd, off, x, yo, wp_ffn, next_in_norm, kd_split, L, D, desc.post_norm_eps, desc.rms_norm_eps,
                         &acc16->y_out_buf(0), next_in_norm ? &acc16->x_d_buf() : nullptr);
    lap(stage_us[S_GLU_ADD], t);
    if (next_proj) pending_kvqg[1].emplace(acc16->start_kvqg_part(1, *next_proj));
    if (on_layer) on_layer(layer, x, L, pos0);
}

void muse_glimmer_prefill_context::_acc16_layer(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                                                const bf16* next_in_norm, uint32_t MAX_L) {
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D, DQ = desc.DQ, stride = desc.kvqg_stride();
    const int off = acc16->row_off();   // token pos0 + l is row off + l of the x operands
    const bool sw = acc16->has_switched_attn();
    const bool can_fuse = !is_hrx_backend && !no_host_opt && (off % 64 == 0) && acc16->is_single_down();
    host_clock::time_point t = host_clock::now();

    // k|v|q|gate of the packed input norm (x_d, written by the previous layer / forward())
    acc16->run_kvqg(*buf.proj, !can_fuse, !can_fuse);
    lap(stage_us[S_MM_ATTN], t);
    const bf16* y = acc16->y_kvqg();

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    const bf16* rr = buf.rope_rms->data();
    rope_store_kv_to(y, 0, L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                     desc.has_rope(layer), sw ? acc16->attn_q_rows() : overlay->q_rows(),
                     can_fuse ? &acc16->y_kvqg_buf() : nullptr,
                     (can_fuse && sw) ? &acc16->attn_q_buf() : nullptr, off);
    lap(stage_us[S_ROPE_KV], t);
    sync_kv_slice(*buf.kv_cache, desc, MAX_L, pos0, 0, L);
    lap(stage_us[S_SYNC], t);

    const bf16* g = y + desc.DK + desc.DV + desc.DQ;
    const bool overlap_gate = sw && !no_host_opt;
    if (sw) {
        if (overlap_gate) {
            acc16->start_attn(*buf.kv_cache, layer, desc.is_sliding(layer), !can_fuse);
            // Compute bf16(sigmoid(g)) on host while NPU executes switched attention; attn_out is idle on acc16 path.
            compute_sigmoid_gate(attn_out.data(), g, stride, L, DQ);
            acc16->finish_attn(*buf.kv_cache, layer, desc.is_sliding(layer), !can_fuse);
        } else {
            acc16->run_attn(*buf.kv_cache, layer, desc.is_sliding(layer));
        }
    } else {
        // the acc16 context ran since the overlay's last run: its configuration is gone
        overlay->invalidate();
        overlay->attention_in_place(*buf.kv_cache, layer, desc.is_sliding(layer));
    }
    lap(stage_us[S_ATTN], t);

    // o's x = the gated attention output
    {
        const bf16* o = sw ? acc16->attn_o_rows() : overlay->o_rows();
        uint8_t* xq = acc16->x_q();
        if (no_host_opt) {
            prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                for (int64_t l = l0; l < l1; l++) gate_pack_row(xq, off + l, o + (size_t)l * DQ, g + (size_t)l * stride, DQ);
            });
        } else if (overlap_gate) {
            gate_pack_groups_pre(xq, off, o, attn_out.data(), 0, L, DQ,
                                 (can_fuse && sw) ? &acc16->attn_o_buf() : nullptr,
                                 can_fuse ? &acc16->x_q_buf() : nullptr);
        } else {
            gate_pack_groups(xq, off, o, g, stride, 0, L, DQ,
                             (can_fuse && sw) ? &acc16->attn_o_buf() : nullptr,
                             can_fuse ? &acc16->x_q_buf() : nullptr);
        }
    }
    lap(stage_us[S_GLU_ADD], t);
    acc16->run_o(*buf.proj, !can_fuse, !can_fuse);
    lap(stage_us[S_MM_ATTN], t);

    // x += post-attention norm(o); up|gate's x = the pre-ffn norm
    {
        const bf16* yo = acc16->y_out(0);
        const bf16* wp = rms_weight(buf, W.post_attention_norm);
        const bf16* wf = rms_weight(buf, W.pre_feedforward_norm);
        uint8_t* xd = acc16->x_d();
        if (no_host_opt) {
            prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                for (int64_t l = l0; l < l1; l++) {
                    bf16* xr = x + (size_t)l * D;
                    add_norm_row(xr, yo + (size_t)l * D, wp, D, desc.post_norm_eps);
                    norm_pack_row(xd, off + l, xr, wf, D, desc.rms_norm_eps);
                }
            });
        } else {
            add_norm_pack_groups(xd, off, x, yo, wp, wf, 0, L, D, desc.post_norm_eps, desc.rms_norm_eps,
                                 can_fuse ? &acc16->y_out_buf(0) : nullptr,
                                 can_fuse ? &acc16->x_d_buf() : nullptr);
        }
    }
    lap(stage_us[S_GLU_ADD], t);
    acc16->run_mlp(*buf.proj, !can_fuse, !can_fuse);
    lap(stage_us[S_MM_MLP], t);

    // x += post-ffn norm(down); the next layer's x = its input norm
    {
        const bf16* y0 = acc16->y_out(0);
        const bf16* wp = rms_weight(buf, W.post_feedforward_norm);
        uint8_t* xd = acc16->x_d();
        if (acc16->is_single_down()) {
            if (no_host_opt) {
                prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                    for (int64_t l = l0; l < l1; l++) {
                        bf16* xr = x + (size_t)l * D;
                        add_norm_row(xr, y0 + (size_t)l * D, wp, D, desc.post_norm_eps);
                        if (next_in_norm) norm_pack_row(xd, off + l, xr, next_in_norm, D, desc.rms_norm_eps);
                    }
                });
            } else {
                add_norm_pack_groups(xd, off, x, y0, wp, next_in_norm, 0, L, D, desc.post_norm_eps, desc.rms_norm_eps,
                                     can_fuse ? &acc16->y_out_buf(0) : nullptr,
                                     (can_fuse && next_in_norm) ? &acc16->x_d_buf() : nullptr);
            }
        } else {
            const bf16* y1 = acc16->y_out(1);
            if (no_host_opt) {
                prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
                    std::vector<bf16> sum(D);
                    for (int64_t l = l0; l < l1; l++) {
                        // down's two k halves (each a bf16 output), added in fp32 and rounded once
                        const bf16* a = y0 + (size_t)l * D;
                        const bf16* b = y1 + (size_t)l * D;
                        for (int d = 0; d < D; d += 16)
                            store_bf16(sum.data() + d,
                                       _mm512_add_ps(load_bfloat16_to_m512(a + d), load_bfloat16_to_m512(b + d)));
                        bf16* xr = x + (size_t)l * D;
                        add_norm_row(xr, sum.data(), wp, D, desc.post_norm_eps);
                        if (next_in_norm) norm_pack_row(xd, off + l, xr, next_in_norm, D, desc.rms_norm_eps);
                    }
                });
            } else {
                down_add_norm_pack_groups(xd, off, x, y0, y1, wp, next_in_norm, L, D, desc.post_norm_eps, desc.rms_norm_eps);
            }
        }
    }
    lap(stage_us[S_GLU_ADD], t);
}

void muse_glimmer_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                                                    uint32_t MAX_L) {
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();

    rms_norm(xn.data(), x, rms_weight(buf, W.input_norm), L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);

    _mm(kvqg_out.data(), kvqg(*buf.proj), *buf.proj, xn.data(), L);
    lap(stage_us[S_MM_ATTN], t);

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    // host attention: rows before pos0 may have come from the NPU, see them before
    // writing ours. The NPU attention reads them on the device; the host never does.
    if (!npu_attn && pos0 > 0 && buf.kv_cache->has_bo()) buf.kv_cache->sync_from_device();
    lap(stage_us[S_SYNC], t);
    // the q / k norm weights sit behind the cos / sin table (muse_glimmer_model_def.cpp)
    const bf16* rr = buf.rope_rms->data();
    rope_store_kv(kvqg_out.data(), L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                  desc.has_rope(layer));
    lap(stage_us[S_ROPE_KV], t);
    // the attention / decode read them next on the device
    if (buf.kv_cache->has_bo()) {
        if (npu_attn) {
            // only the rows written: pos0 .. pos0 + L - 1 of each column block
            const size_t row_bytes = desc.kv_col_row() * sizeof(bf16);
            const size_t blocks = (desc.DK + desc.DV) / desc.kv_col_row();
            for (size_t b = 0; b < blocks; b++) {
                buf.kv_cache->sync_range_to_device_exact((b * MAX_L + (size_t)pos0) * row_bytes, (size_t)L * row_bytes);
            }
        } else {
            buf.kv_cache->sync_to_device();
        }
    }
    lap(stage_us[S_SYNC], t);

    const int stride = desc.kvqg_stride();
    const bf16* q = kvqg_out.data() + desc.DK + desc.DV;
    const bf16* g = q + desc.DQ;
    if (npu_attn) {
        overlay->attention(attn_out.data(), q, stride, *buf.kv_cache, layer, desc.is_sliding(layer));
    } else {
        attention(attn_out.data(), q, stride, kv, L, pos0, desc.num_heads, desc.num_kv_heads,
                  desc.is_sliding(layer) ? (int)desc.sliding_window : 0);
    }
    lap(stage_us[S_ATTN], t);

    sigmoid_gate(attn_out.data(), g, stride, L, desc.DQ);
    lap(stage_us[S_GLU_ADD], t);
    _mm(proj_out.data(), o(*buf.proj), *buf.proj, attn_out.data(), L);
    lap(stage_us[S_MM_ATTN], t);
    add_rms_norm(x, proj_out.data(), rms_weight(buf, W.post_attention_norm), L, D, desc.post_norm_eps);
    lap(stage_us[S_GLU_ADD], t);
}

void muse_glimmer_prefill_context::_mlp(int layer, bf16* x, int L, muse_glimmer_layer_buffers& buf) {
    (void)layer;
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();
    rms_norm(xn.data(), x, rms_weight(buf, W.pre_feedforward_norm), L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);
    if (npu_mm && !mm_check) {
        // up|gate + GLU and down back to back on the NPU: the hidden rows stay there
        const q4k_matrix& ug = up_gate(*buf.proj);
        const q4k_matrix& dn = down(*buf.proj);
        muse_glimmer_prefill_overlay::dq_weight w1, w2;
        w1.offset = (size_t)(ug.base - buf.proj->data());
        w2.offset = (size_t)(dn.base - buf.proj->data());
        overlay->dequant_mm_glu(proj_out.data(), xn.data(), L, *buf.proj, w1, ug.K, ug.N,
                                muse_glimmer_desc::UP_GATE_SLAB, w2, dn.N);
        lap(stage_us[S_MM_MLP], t);
    } else {
        _mm(hid.data(), up_gate(*buf.proj), *buf.proj, xn.data(), L, muse_glimmer_desc::UP_GATE_SLAB);
        lap(stage_us[S_MM_MLP], t);
        _mm(proj_out.data(), down(*buf.proj), *buf.proj, hid.data(), L);
        lap(stage_us[S_MM_MLP], t);
    }
    add_rms_norm(x, proj_out.data(), rms_weight(buf, W.post_feedforward_norm), L, D, desc.post_norm_eps);
    lap(stage_us[S_GLU_ADD], t);
}
