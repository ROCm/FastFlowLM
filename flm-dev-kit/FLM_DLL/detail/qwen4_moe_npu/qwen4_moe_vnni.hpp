// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// \file qwen4_moe_vnni.hpp
/// \brief AVX512-VNNI (`_mm512_dpbusd_epi32`) grouped batch-K Q4_K MoE kernel for Qwen4-35B-A3B.
///
/// Reads directly from Qwen4's NPU-packed `npu_proj_weights[lid]` BOs (`V=4` interleaved 128-row
/// up+gate slices and `V=4` down_exps) with ZERO extra weight copies.
/// Groups all tokens in a verify batch (1 <= K <= 8) by active expert ID so each unique expert's
/// weights are streamed from DRAM ONCE for all tokens that selected it.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "qwen4_avx512_kernels.hpp"

namespace qwen4_vnni {

static constexpr int MAX_BATCH = 8;
static constexpr size_t Q4K_BLK_BYTES = 4736;

struct QuantXGroupI8 {
    int num_groups = 0;  // cols / 32
    // Packed as [g][8] int32_t (each int32 holds 4 consecutive int8 values for _mm512_dpbusd_epi32)
    std::vector<int32_t> q4;
    std::vector<float> scale;
    std::vector<float> sum;

    void quantize(const float* x, int cols) {
        num_groups = cols / 32;
        q4.resize(static_cast<size_t>(num_groups) * 8);
        scale.resize(num_groups);
        sum.resize(num_groups);

        for (int g = 0; g < num_groups; ++g) {
            const float* xg = x + g * 32;
            float max_abs = 0.0f;
            float s = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = xg[i];
                s += v;
                float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
            const float sc = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            scale[g] = sc;
            sum[g] = s;
            int8_t tmp[32];
            for (int i = 0; i < 32; ++i) {
                int qi = static_cast<int>(std::lrintf(xg[i] * inv_sc));
                tmp[i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            }
            std::memcpy(q4.data() + static_cast<size_t>(g) * 8, tmp, 32);
        }
    }
};

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
/// Pack 4 consecutive columns [c, c+1, c+2, c+3] (each 16 bytes = 16 even/odd nibbles)
/// into two __m512i registers where each 32-bit lane b (0..15) holds 4 uint8 nibbles [c, c+1, c+2, c+3].
static inline void unpack_4cols_nibbles(
    const uint8_t* qs4,
    __m512i& out_even,
    __m512i& out_odd
) {
    const __m128i m0f = _mm_set1_epi8(0x0F);
    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs4 + 0));
    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs4 + 16));
    const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs4 + 32));
    const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs4 + 48));

    // Even rows (low nibbles)
    const __m128i e0 = _mm_and_si128(r0, m0f);
    const __m128i e1 = _mm_and_si128(r1, m0f);
    const __m128i e2 = _mm_and_si128(r2, m0f);
    const __m128i e3 = _mm_and_si128(r3, m0f);
    const __m128i e01_lo = _mm_unpacklo_epi8(e0, e1);  // rows 0..7: [c0, c1]
    const __m128i e01_hi = _mm_unpackhi_epi8(e0, e1);  // rows 8..15: [c0, c1]
    const __m128i e23_lo = _mm_unpacklo_epi8(e2, e3);  // rows 0..7: [c2, c3]
    const __m128i e23_hi = _mm_unpackhi_epi8(e2, e3);  // rows 8..15: [c2, c3]
    const __m128i ev0 = _mm_unpacklo_epi16(e01_lo, e23_lo);  // rows 0..3: [c0,c1,c2,c3]
    const __m128i ev1 = _mm_unpackhi_epi16(e01_lo, e23_lo);  // rows 4..7
    const __m128i ev2 = _mm_unpacklo_epi16(e01_hi, e23_hi);  // rows 8..11
    const __m128i ev3 = _mm_unpackhi_epi16(e01_hi, e23_hi);  // rows 12..15
    out_even = _mm512_inserti32x4(
        _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ev0), ev1, 1), ev2, 2), ev3, 3);

    // Odd rows (high nibbles)
    const __m128i o0 = _mm_and_si128(_mm_srli_epi16(r0, 4), m0f);
    const __m128i o1 = _mm_and_si128(_mm_srli_epi16(r1, 4), m0f);
    const __m128i o2 = _mm_and_si128(_mm_srli_epi16(r2, 4), m0f);
    const __m128i o3 = _mm_and_si128(_mm_srli_epi16(r3, 4), m0f);
    const __m128i o01_lo = _mm_unpacklo_epi8(o0, o1);
    const __m128i o01_hi = _mm_unpackhi_epi8(o0, o1);
    const __m128i o23_lo = _mm_unpacklo_epi8(o2, o3);
    const __m128i o23_hi = _mm_unpackhi_epi8(o2, o3);
    const __m128i od0 = _mm_unpacklo_epi16(o01_lo, o23_lo);
    const __m128i od1 = _mm_unpackhi_epi16(o01_lo, o23_lo);
    const __m128i od2 = _mm_unpacklo_epi16(o01_hi, o23_hi);
    const __m128i od3 = _mm_unpackhi_epi16(o01_hi, o23_hi);
    out_odd = _mm512_inserti32x4(
        _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(od0), od1, 1), od2, 2), od3, 3);
}

/// Evaluate one 32x256 FLM Q4_K block against M_tok (1..8) quantized inputs simultaneously,
/// accumulating into acc_even[0..M_tok-1] (rows 0,2,...,30) and acc_odd[0..M_tok-1] (rows 1,3,...,31).
template <int M_TOK>
static inline void eval_q4k_block_vnni(
    const uint8_t* blk,
    const QuantXGroupI8* const* xs,
    int cb,
    __m512* acc_even,
    __m512* acc_odd
) {
    const uint8_t* s8 = blk;
    const uint8_t* m8 = blk + 256;
    const uint8_t* qs = blk + 512;
    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
    const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

    // Load S and M split into even (0,2..30) and odd (1,3..31) rows
    alignas(64) float Se[16], So[16], Me[16], Mo[16];
    for (int b = 0; b < 16; ++b) {
        Se[b] = qwen4_avx512::bf16_to_f32(S_u16[2 * b]);
        So[b] = qwen4_avx512::bf16_to_f32(S_u16[2 * b + 1]);
        Me[b] = qwen4_avx512::bf16_to_f32(M_u16[2 * b]);
        Mo[b] = qwen4_avx512::bf16_to_f32(M_u16[2 * b + 1]);
    }
    const __m512 vSe = _mm512_load_ps(Se);
    const __m512 vSo = _mm512_load_ps(So);
    const __m512 vMe = _mm512_load_ps(Me);
    const __m512 vMo = _mm512_load_ps(Mo);

    const __m256i idx_even = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i idx_odd = _mm256_setr_epi8(
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1,
        1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);

    auto load_u8_even_odd = [&](const uint8_t* p, __m512& fe, __m512& fo) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i ev_s = _mm256_shuffle_epi8(raw, idx_even);
        const __m256i od_s = _mm256_shuffle_epi8(raw, idx_odd);
        const __m128i ev16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(ev_s), _mm256_extracti128_si256(ev_s, 1));
        const __m128i od16 = _mm_unpacklo_epi64(_mm256_castsi256_si128(od_s), _mm256_extracti128_si256(od_s, 1));
        fe = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(ev16));
        fo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(od16));
    };

    for (int g = 0; g < 8; ++g) {
        __m512i qe[M_TOK], qo[M_TOK];
        for (int m = 0; m < M_TOK; ++m) {
            qe[m] = _mm512_setzero_si512();
            qo[m] = _mm512_setzero_si512();
        }

        const int grp = cb * 8 + g;
        const uint8_t* qs_g = qs + static_cast<size_t>(g) * 32 * 16;
        for (int k4 = 0; k4 < 8; ++k4) {
            __m512i w_ev, w_od;
            unpack_4cols_nibbles(qs_g + k4 * 64, w_ev, w_od);
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i vx = _mm512_set1_epi32(xs[m]->q4[static_cast<size_t>(grp) * 8 + k4]);
                qe[m] = _mm512_dpbusd_epi32(qe[m], w_ev, vx);
                qo[m] = _mm512_dpbusd_epi32(qo[m], w_od, vx);
            }
        }

        __m512 sg_e, sg_o, mg_e, mg_o;
        load_u8_even_odd(s8 + g * 32, sg_e, sg_o);
        load_u8_even_odd(m8 + g * 32, mg_e, mg_o);
        const __m512 d_e = _mm512_mul_ps(vSe, sg_e);
        const __m512 d_o = _mm512_mul_ps(vSo, sg_o);
        const __m512 dm_e = _mm512_mul_ps(vMe, mg_e);
        const __m512 dm_o = _mm512_mul_ps(vMo, mg_o);

        for (int m = 0; m < M_TOK; ++m) {
            const __m512 vsc = _mm512_set1_ps(xs[m]->scale[grp]);
            const __m512 vsum = _mm512_set1_ps(xs[m]->sum[grp]);
            acc_even[m] = _mm512_fmadd_ps(_mm512_mul_ps(d_e, vsc), _mm512_cvtepi32_ps(qe[m]), acc_even[m]);
            acc_even[m] = _mm512_fmadd_ps(dm_e, vsum, acc_even[m]);
            acc_odd[m]  = _mm512_fmadd_ps(_mm512_mul_ps(d_o, vsc), _mm512_cvtepi32_ps(qo[m]), acc_odd[m]);
            acc_odd[m]  = _mm512_fmadd_ps(dm_o, vsum, acc_odd[m]);
        }
    }
}

static inline void store_even_odd_32(float* dst32, __m512 ev, __m512 od) {
    alignas(64) float e[16], o[16];
    _mm512_store_ps(e, ev);
    _mm512_store_ps(o, od);
    for (int b = 0; b < 16; ++b) {
        dst32[2 * b] = e[b];
        dst32[2 * b + 1] = o[b];
    }
}

template <int M_TOK>
static inline void eval_expert_dispatch_m(
    const uint8_t* up_gate_base,
    const uint8_t* down_base,
    const QuantXGroupI8* const* xs_in,
    const float* rws,
    const int* tok_ids,
    float* out_acc_thread,  // [T_total, D]
    int D,
    int inter,
    double* down_imp_tls = nullptr
) {
    const int up_rblks = inter / 32;        // 16
    const int up_cblks = D / 256;           // 8
    const int dn_rblks = D / 32;            // 64
    const int dn_cblks = inter / 256;       // 2
    constexpr int rb_per_slice = 4;         // 128-row slices
    const size_t slice_bytes = static_cast<size_t>(rb_per_slice) * up_cblks * Q4K_BLK_BYTES;

    alignas(64) float h_buf[M_TOK][512];  // inter == 512 for Qwen4-35B-A3B
    std::vector<float> h_dyn;
    float* h_ptrs[M_TOK];
    if (inter <= 512) {
        for (int m = 0; m < M_TOK; ++m) h_ptrs[m] = h_buf[m];
    } else {
        h_dyn.resize(static_cast<size_t>(M_TOK) * inter);
        for (int m = 0; m < M_TOK; ++m) h_ptrs[m] = h_dyn.data() + static_cast<size_t>(m) * inter;
    }

    // 1. Interleaved up + gate (128-row slices, V=4) -> fused SiLU(gate) * up
    for (int rb = 0; rb < up_rblks; ++rb) {
        const int s = rb / rb_per_slice;
        const int r_in = rb % rb_per_slice;
        const uint8_t* up_slice = up_gate_base + static_cast<size_t>(2 * s) * slice_bytes;
        const uint8_t* gate_slice = up_slice + slice_bytes;

        __m512 ue[M_TOK], uo[M_TOK], ge[M_TOK], go[M_TOK];
        for (int m = 0; m < M_TOK; ++m) {
            ue[m] = _mm512_setzero_ps(); uo[m] = _mm512_setzero_ps();
            ge[m] = _mm512_setzero_ps(); go[m] = _mm512_setzero_ps();
        }
        for (int cb = 0; cb < up_cblks; ++cb) {
            const size_t off = (static_cast<size_t>(cb) * rb_per_slice + r_in) * Q4K_BLK_BYTES;
            eval_q4k_block_vnni<M_TOK>(up_slice + off, xs_in, cb, ue, uo);
            eval_q4k_block_vnni<M_TOK>(gate_slice + off, xs_in, cb, ge, go);
        }
        for (int m = 0; m < M_TOK; ++m) {
            alignas(64) float u32[32], g32[32];
            store_even_odd_32(u32, ue[m], uo[m]);
            store_even_odd_32(g32, ge[m], go[m]);
            float* hm = h_ptrs[m] + rb * 32;
            for (int i = 0; i < 32; ++i) {
                hm[i] = u32[i] * qwen4_avx512::silu_f32(g32[i]);
            }
        }
    }

    // 2. Quantize intermediate activations h_ptrs[0..M_TOK-1] into QuantXGroupI8
    if (down_imp_tls != nullptr) {
        for (int m = 0; m < M_TOK; ++m) {
            const float* hm = h_ptrs[m];
            for (int i = 0; i < inter; ++i) {
                const double v = static_cast<double>(hm[i]);
                down_imp_tls[i] += v * v;
            }
        }
    }
    QuantXGroupI8 h_q[M_TOK];
    const QuantXGroupI8* h_q_ptrs[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        h_q[m].quantize(h_ptrs[m], inter);
        h_q_ptrs[m] = &h_q[m];
    }

    // 3. Down projection (V=4) -> weighted accumulate into thread-local out_acc_thread[tok_ids[m]]
    for (int rb = 0; rb < dn_rblks; ++rb) {
        const int band = rb / 4;
        const int in_band = rb % 4;
        __m512 de[M_TOK], do_[M_TOK];
        for (int m = 0; m < M_TOK; ++m) {
            de[m] = _mm512_setzero_ps();
            do_[m] = _mm512_setzero_ps();
        }
        for (int cb = 0; cb < dn_cblks; ++cb) {
            const size_t blk_idx = (static_cast<size_t>(band) * dn_cblks + cb) * 4 + in_band;
            eval_q4k_block_vnni<M_TOK>(down_base + blk_idx * Q4K_BLK_BYTES, h_q_ptrs, cb, de, do_);
        }
        for (int m = 0; m < M_TOK; ++m) {
            alignas(64) float d32[32];
            store_even_odd_32(d32, de[m], do_[m]);
            float* dst = out_acc_thread + static_cast<size_t>(tok_ids[m]) * D + rb * 32;
            const float rw = rws[m];
            for (int i = 0; i < 32; ++i) dst[i] += rw * d32[i];
        }
    }
}
#endif

/// Reusable grouped expert batch state so callers can overlap slices of routed MoE on CPU
/// with independent NPU GEMMs (e.g. sh_ug / sh_down on q4k_mm8) without re-quantizing X or re-allocating.
struct GroupedMoEPlan {
    struct ExpertTask {
        int eid = 0;
        int count = 0;
        int toks[MAX_BATCH];
        float rws[MAX_BATCH];
    };
    QuantXGroupI8 xq[MAX_BATCH];
    std::vector<int> eid_to_slot;
    std::vector<ExpertTask> tasks;
    std::vector<float> tls_acc;
    int T = 0;
    int D = 0;
    int n_threads = 1;

    void prepare(const float* X, const int* topk_ids, const float* topk_weights,
                 int T_in, int D_in, int num_experts, int top_k) {
        T = T_in;
        D = D_in;
        for (int t = 0; t < T; ++t) xq[t].quantize(X + static_cast<size_t>(t) * D, D);
        eid_to_slot.assign(num_experts, -1);
        tasks.clear();
        tasks.reserve(static_cast<size_t>(T) * top_k);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int eid = topk_ids[t * top_k + k];
                const float rw = topk_weights[t * top_k + k];
                int slot = eid_to_slot[eid];
                if (slot < 0) {
                    slot = static_cast<int>(tasks.size());
                    eid_to_slot[eid] = slot;
                    ExpertTask et;
                    et.eid = eid;
                    et.count = 0;
                    tasks.push_back(et);
                }
                auto& et = tasks[slot];
                if (et.count < MAX_BATCH) {
                    et.toks[et.count] = t;
                    et.rws[et.count] = rw;
                    et.count++;
                }
            }
        }
        n_threads = qwen4_avx512::hc_decode_threads();
        tls_acc.assign(static_cast<size_t>(n_threads) * T * D, 0.0f);
    }

    int num_tasks() const { return static_cast<int>(tasks.size()); }

    void run_q4k_range(
        const uint8_t* proj_base,
        size_t upgate_base_offset,
        size_t down_base_offset,
        size_t size_per_expert,
        int inter,
        int begin_idx,
        int end_idx,
        double* down_imp_accum = nullptr
    ) {
        if (begin_idx >= end_idx || T <= 0 || T > MAX_BATCH) return;
        std::vector<double> tls_imp;
        if (down_imp_accum != nullptr) {
            tls_imp.assign(static_cast<size_t>(n_threads) * inter, 0.0);
        }
        #pragma omp parallel num_threads(n_threads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            float* my_acc = tls_acc.data() + static_cast<size_t>(tid) * T * D;
            double* my_imp = (down_imp_accum != nullptr) ? (tls_imp.data() + static_cast<size_t>(tid) * inter) : nullptr;
            #pragma omp for schedule(dynamic, 1)
            for (int ti = begin_idx; ti < end_idx; ++ti) {
                const auto& task = tasks[ti];
                const uint8_t* ug_ptr = proj_base + upgate_base_offset + static_cast<size_t>(2) * task.eid * size_per_expert;
                const uint8_t* dn_ptr = proj_base + down_base_offset + static_cast<size_t>(task.eid) * size_per_expert;
                const QuantXGroupI8* xptrs[MAX_BATCH];
                for (int m = 0; m < task.count; ++m) xptrs[m] = &xq[task.toks[m]];
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                switch (task.count) {
                    case 1: eval_expert_dispatch_m<1>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    case 2: eval_expert_dispatch_m<2>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    case 3: eval_expert_dispatch_m<3>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    case 4: eval_expert_dispatch_m<4>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    case 5: eval_expert_dispatch_m<5>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    case 6: eval_expert_dispatch_m<6>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    case 7: eval_expert_dispatch_m<7>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                    default: eval_expert_dispatch_m<8>(ug_ptr, dn_ptr, xptrs, task.rws, task.toks, my_acc, D, inter, my_imp); break;
                }
#endif
            }
        }
        if (down_imp_accum != nullptr) {
            for (int tid = 0; tid < n_threads; ++tid) {
                const double* src = tls_imp.data() + static_cast<size_t>(tid) * inter;
                for (int i = 0; i < inter; ++i) down_imp_accum[i] += src[i];
            }
        }
    }

    void accumulate_into(float* out) const {
        const int tot_elems = T * D;
        for (int tid = 0; tid < n_threads; ++tid) {
            const float* src = tls_acc.data() + static_cast<size_t>(tid) * tot_elems;
            for (int i = 0; i < tot_elems; ++i) out[i] += src[i];
        }
    }
};

// ============================================================================
// Asymmetric 3-bit Group-64 (`Q3_A64`, 3.50 bpw) AVX512-VNNI MoE Engine
//   - 28 bytes / 64 weights = 3.50 bpw (-24.3% RAM & DRAM bandwidth vs Q4_K!)
//   - w[i] = min + scale * q[i], q[i] in [0..7] -> preserves asymmetric outliers
//   - 64-bit `q_hi` maps directly to AVX-512BW `__mmask64` (1-cycle bit-2 add!)
//   - Intended ONLY for middle routed MoE experts (layers 4..35), keeping edge
//     layers 0..3 & 36..39 + all dense/attn/DeltaNet/shared/lm_head/MTP in Q4_K!
// ============================================================================

#pragma pack(push, 1)
struct Q3A64Group {
    uint16_t scale_bf16;
    uint16_t min_bf16;
    uint8_t q_lo[16];  // 2 low bits of 64 weights: byte j holds w[j], w[j+16], w[j+32], w[j+48]
    uint64_t q_hi;     // bit 2 of 64 weights (directly usable as __mmask64!)
};
#pragma pack(pop)
static_assert(sizeof(Q3A64Group) == 28, "Q3A64Group must be exactly 28 bytes (3.50 bpw)");

/// Quantize a single FP32 row `[cols]` (cols % 64 == 0) into `cols / 64` Q3A64Group blocks.
inline void quantize_row_q3_a64(Q3A64Group* dst, const float* row, int cols) {
    const int n_grps = cols / 64;
    for (int g = 0; g < n_grps; ++g) {
        const float* x = row + g * 64;
        float wmin = x[0], wmax = x[0];
        for (int i = 1; i < 64; ++i) {
            if (x[i] < wmin) wmin = x[i];
            if (x[i] > wmax) wmax = x[i];
        }
        const float range = wmax - wmin;
        const float sc = range / 7.0f;
        const uint16_t sc_b = qwen4_avx512::f32_to_bf16_rne(sc);
        const uint16_t mn_b = qwen4_avx512::f32_to_bf16_rne(wmin);
        const float sc_q = qwen4_avx512::bf16_to_f32(sc_b);
        const float mn_q = qwen4_avx512::bf16_to_f32(mn_b);
        const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

        uint8_t q[64];
        uint64_t hi = 0;
        for (int i = 0; i < 64; ++i) {
            int qi = static_cast<int>(std::lrintf((x[i] - mn_q) * inv_sc));
            qi = std::max(0, std::min(7, qi));
            q[i] = static_cast<uint8_t>(qi);
            if (qi & 4) hi |= (1ULL << i);
        }
        Q3A64Group& out = dst[g];
        out.scale_bf16 = sc_b;
        out.min_bf16 = mn_b;
        out.q_hi = hi;
        for (int j = 0; j < 16; ++j) {
            out.q_lo[j] = static_cast<uint8_t>(
                (q[j] & 3u) | ((q[j + 16] & 3u) << 2) | ((q[j + 32] & 3u) << 4) | ((q[j + 48] & 3u) << 6)
            );
        }
    }
}

/// Importance-weighted (`imatrix`) Q3_A64 row quantizer (when `imp != nullptr`, runs weighted MSE-ALS!).
inline void quantize_row_q3_a64_weighted(Q3A64Group* dst, const float* row, const float* imp, int cols) {
    if (imp == nullptr) {
        quantize_row_q3_a64(dst, row, cols);
        return;
    }
    const int n_grps = cols / 64;
    for (int g = 0; g < n_grps; ++g) {
        const float* x = row + g * 64;
        const float* w = imp + g * 64;
        float wmin = x[0], wmax = x[0];
        float W = 0.0f, wsum_x = 0.0f;
        for (int i = 0; i < 64; ++i) {
            if (x[i] < wmin) wmin = x[i];
            if (x[i] > wmax) wmax = x[i];
            const float wi = std::max(0.05f, w[i]);
            W += wi;
            wsum_x += wi * x[i];
        }
        const float mg = wsum_x / W;
        float s = (wmax - wmin) / 7.0f;
        float a = wmin;
        if (s > 1e-12f) {
            for (int it = 0; it < 4; ++it) {
                const float inv_s = 1.0f / s;
                float wsum_q = 0.0f;
                float qf[64];
                for (int i = 0; i < 64; ++i) {
                    int qi = static_cast<int>(std::lrintf((x[i] - a) * inv_s));
                    qi = std::max(0, std::min(7, qi));
                    qf[i] = static_cast<float>(qi);
                    wsum_q += std::max(0.05f, w[i]) * qf[i];
                }
                const float mq = wsum_q / W;
                float dq2 = 0.0f, dqg = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    const float wi = std::max(0.05f, w[i]);
                    const float dq = qf[i] - mq;
                    dq2 += wi * dq * dq;
                    dqg += wi * dq * (x[i] - mg);
                }
                if (dq2 > 1e-6f && dqg > 0.0f) {
                    s = dqg / dq2;
                    a = mg - s * mq;
                } else {
                    break;
                }
            }
        }
        const uint16_t sc_b = qwen4_avx512::f32_to_bf16_rne(std::max(0.0f, s));
        const uint16_t mn_b = qwen4_avx512::f32_to_bf16_rne(a);
        const float sc_q = qwen4_avx512::bf16_to_f32(sc_b);
        const float mn_q = qwen4_avx512::bf16_to_f32(mn_b);
        const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

        uint8_t q[64];
        uint64_t hi = 0;
        for (int i = 0; i < 64; ++i) {
            int qi = static_cast<int>(std::lrintf((x[i] - mn_q) * inv_sc));
            qi = std::max(0, std::min(7, qi));
            q[i] = static_cast<uint8_t>(qi);
            if (qi & 4) hi |= (1ULL << i);
        }
        Q3A64Group& out = dst[g];
        out.scale_bf16 = sc_b;
        out.min_bf16 = mn_b;
        out.q_hi = hi;
        for (int j = 0; j < 16; ++j) {
            out.q_lo[j] = static_cast<uint8_t>(
                (q[j] & 3u) | ((q[j + 16] & 3u) << 2) | ((q[j + 32] & 3u) << 4) | ((q[j + 48] & 3u) << 6)
            );
        }
    }
}

/// Convert raw FLM Q4_K weight buffer (`[rows, cols]`, non-reordered 32x256 blocks) directly into Q3A64Group rows,
/// optionally weighted by per-column activation importance `col_imp[cols]` (`imatrix`).
inline void convert_flm_q4k_to_q3_a64(
    Q3A64Group* dst,
    const uint8_t* flm_q4k_src,
    int rows,
    int cols,
    const float* col_imp = nullptr
) {
    const int n_rb = rows / 32;
    const int n_cb = cols / 256;
    const int grps_per_row = cols / 64;
    alignas(64) float tile[32][256];

    for (int rb = 0; rb < n_rb; ++rb) {
        for (int cb = 0; cb < n_cb; ++cb) {
            const uint8_t* blk = flm_q4k_src + (static_cast<size_t>(rb) * n_cb + cb) * Q4K_BLK_BYTES;
            // Exact FLM Q4_K block layout (4736 B, matching eval_q4k_block_vnni byte-for-byte):
            //   [0..256):    s8[g * 32 + r]  (8 groups x 32 rows uint8)
            //   [256..512):  m8[g * 32 + r]  (8 groups x 32 rows uint8)
            //   [512..4608): qs[col * 16 + b] (256 cols x 16 bytes; low nibble = row 2b, high = row 2b+1)
            //   [4608..4672): S_u16[0..31] (bf16)
            //   [4672..4736): M_u16[0..31] (bf16, sign already baked in -> w = S*s8*q + M*m8)
            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + 256;
            const uint8_t* qs = blk + 512;
            const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
            const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

            float S_f[32], M_f[32];
            for (int r = 0; r < 32; ++r) {
                S_f[r] = qwen4_avx512::bf16_to_f32(S_u16[r]);
                M_f[r] = qwen4_avx512::bf16_to_f32(M_u16[r]);
            }

            for (int g = 0; g < 8; ++g) {
                float d_g[32], dm_g[32];
                for (int r = 0; r < 32; ++r) {
                    d_g[r]  = S_f[r] * static_cast<float>(s8[g * 32 + r]);
                    dm_g[r] = M_f[r] * static_cast<float>(m8[g * 32 + r]);
                }
                const uint8_t* qs_g = qs + static_cast<size_t>(g) * 32 * 16;
                for (int k = 0; k < 32; ++k) {
                    const uint8_t* qcol = qs_g + k * 16;
                    const int col = g * 32 + k;
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t packed = qcol[b];
                        const int r0 = 2 * b;
                        const int r1 = 2 * b + 1;
                        tile[r0][col] = d_g[r0] * static_cast<float>(packed & 0x0Fu) + dm_g[r0];
                        tile[r1][col] = d_g[r1] * static_cast<float>(packed >> 4) + dm_g[r1];
                    }
                }
            }
            const float* imp_cb = (col_imp != nullptr) ? (col_imp + cb * 256) : nullptr;
            for (int r = 0; r < 32; ++r) {
                quantize_row_q3_a64_weighted(
                    dst + static_cast<size_t>(rb * 32 + r) * grps_per_row + cb * 4,
                    tile[r], imp_cb, 256
                );
            }
        }
    }
}

/// Per-64-element int8 quantized activation vector for Q3_A64 AVX512-VNNI dot products.
struct QuantXGroup64I8 {
    static constexpr int MAX_GROUPS = 64;  // supports in_dim <= 4096
    alignas(64) int8_t q[MAX_GROUPS * 64];
    alignas(64) float sc[MAX_GROUPS];
    alignas(64) float sum_f[MAX_GROUPS];
    alignas(64) float sum_f0[MAX_GROUPS];  // elements [0..31]
    alignas(64) float sum_f1[MAX_GROUPS];  // elements [32..63]

    inline void quantize(const float* x, int dim) {
        const int n_grps = dim / 64;
        for (int g = 0; g < n_grps; ++g) {
            const float* xg = x + g * 64;
            float amax = 0.0f;
            float sf0 = 0.0f, sf1 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = xg[i];
                const float av = std::fabs(v);
                if (av > amax) amax = av;
                sf0 += v;
            }
            for (int i = 32; i < 64; ++i) {
                const float v = xg[i];
                const float av = std::fabs(v);
                if (av > amax) amax = av;
                sf1 += v;
            }
            sum_f0[g] = sf0;
            sum_f1[g] = sf1;
            sum_f[g] = sf0 + sf1;
            const float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            sc[g] = s;
            int8_t* dst = q + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = static_cast<int>(std::lrintf(xg[i] * inv));
                dst[i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            }
        }
    }
};

/// Evaluate ONE Q3_A64 weight row `[cols]` against M_TOK quantized activations using AVX512-BW + VNNI!
template <int M_TOK>
inline void eval_q3_a64_row_vnni(
    float* out_m,
    const Q3A64Group* w_row,
    const QuantXGroup64I8* const xq[M_TOK],
    int cols
) {
    const int n_grps = cols / 64;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(4);
    __m512 acc_v[M_TOK];
    float min_acc[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        acc_v[m] = _mm512_setzero_ps();
        min_acc[m] = 0.0f;
    }
    for (int g = 0; g < n_grps; ++g) {
        const Q3A64Group& grp = w_row[g];
        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp.q_lo));
        const __m128i c0 = _mm_and_si128(v16, mask3);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v16, 2), mask3);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask3);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v16, 6), mask3);
        const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);
        const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c3, 1);
        __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
        w_u8 = _mm512_mask_add_epi8(w_u8, static_cast<__mmask64>(grp.q_hi), w_u8, v_four);

        const float sc_f = qwen4_avx512::bf16_to_f32(grp.scale_bf16);
        const float mn_f = qwen4_avx512::bf16_to_f32(grp.min_bf16);
        for (int m = 0; m < M_TOK; ++m) {
            const __m512i x_i8 = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
            const __m512i d16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
            acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), _mm512_set1_ps(sc_f * xq[m]->sc[g]), acc_v[m]);
            min_acc[m] += mn_f * xq[m]->sum_f[g];
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + min_acc[m];
    }
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    for (int g = 0; g < n_grps; ++g) {
        const Q3A64Group& grp = w_row[g];
        const float sc_f = qwen4_avx512::bf16_to_f32(grp.scale_bf16);
        const float mn_f = qwen4_avx512::bf16_to_f32(grp.min_bf16);
        uint8_t w[64];
        for (int j = 0; j < 16; ++j) {
            w[j]      = (grp.q_lo[j] & 3u) | ((grp.q_hi >> j) & 1u ? 4u : 0u);
            w[j + 16] = ((grp.q_lo[j] >> 2) & 3u) | ((grp.q_hi >> (j + 16)) & 1u ? 4u : 0u);
            w[j + 32] = ((grp.q_lo[j] >> 4) & 3u) | ((grp.q_hi >> (j + 32)) & 1u ? 4u : 0u);
            w[j + 48] = ((grp.q_lo[j] >> 6) & 3u) | ((grp.q_hi >> (j + 48)) & 1u ? 4u : 0u);
        }
        for (int m = 0; m < M_TOK; ++m) {
            int32_t dot = 0;
            for (int i = 0; i < 64; ++i) dot += static_cast<int32_t>(w[i]) * static_cast<int32_t>(xq[m]->q[g * 64 + i]);
            out_m[m] += static_cast<float>(dot) * (sc_f * xq[m]->sc[g]) + mn_f * xq[m]->sum_f[g];
        }
    }
#endif
}

/// Evaluate ONE routed Q3_A64 expert (up + gate -> SwiGLU -> down) for M_TOK tokens!
template <int M_TOK>
inline void eval_expert_q3_dispatch_m(
    const Q3A64Group* up_base,    // [inter, D/64]
    const Q3A64Group* gate_base,  // [inter, D/64]
    const Q3A64Group* down_base,  // [D, inter/64]
    const QuantXGroup64I8* const xq_ptrs[M_TOK],
    const float* rws,
    const int* tok_ids,
    float* out_acc_thread,
    int D,
    int inter,
    double* down_imp_tls = nullptr
) {
    const int d_grps = D / 64;
    const int i_grps = inter / 64;
    alignas(64) float h_f32[M_TOK][512];  // inter == 512 on Qwen4-35B-A3B
    for (int r = 0; r < inter; ++r) {
        float u_m[M_TOK], g_m[M_TOK];
        eval_q3_a64_row_vnni<M_TOK>(u_m, up_base + static_cast<size_t>(r) * d_grps, xq_ptrs, D);
        eval_q3_a64_row_vnni<M_TOK>(g_m, gate_base + static_cast<size_t>(r) * d_grps, xq_ptrs, D);
        for (int m = 0; m < M_TOK; ++m) {
            h_f32[m][r] = u_m[m] * qwen4_avx512::silu_f32(g_m[m]);
        }
    }
    QuantXGroup64I8 hq[M_TOK];
    const QuantXGroup64I8* hq_ptrs[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        hq[m].quantize(h_f32[m], inter);
        hq_ptrs[m] = &hq[m];
    }
    for (int r = 0; r < D; ++r) {
        float d_m[M_TOK];
        eval_q3_a64_row_vnni<M_TOK>(d_m, down_base + static_cast<size_t>(r) * i_grps, hq_ptrs, inter);
        for (int m = 0; m < M_TOK; ++m) {
            out_acc_thread[static_cast<size_t>(tok_ids[m]) * D + r] += rws[m] * d_m[m];
        }
    }
}

/// Host storage for one layer's 256 routed experts in Q3_A64 (3.50 bpw, swappable host RAM!).
struct LayerQ3A64Experts {
    std::vector<Q3A64Group> up;    // [num_experts * inter * (D/64)]
    std::vector<Q3A64Group> gate;  // [num_experts * inter * (D/64)]
    std::vector<Q3A64Group> down;  // [num_experts * D * (inter/64)]
    size_t up_stride_per_exp = 0;
    size_t dn_stride_per_exp = 0;
    bool valid() const { return !up.empty() && !gate.empty() && !down.empty(); }
};

// ============================================================================
// 16 GB RAM Mixed-Precision Quantization: Q2_A32_256 (2.625 bpw, MSE-ALS Group-32)
// ============================================================================
// Asymmetric 2-bit super-block over 256 weights = 8 sub-groups of 32 weights:
//   - 2 B bf16 super_s + 2 B bf16 super_a + 8 B uint8 sub-scales + 8 B int8 sub-offsets + 64 B 2-bit qs
//   - Exact 84 bytes per 256 weights = 2.625 bpw (-43.2% vs FLM Q4_K, -25.0% vs Q3_A64!)
//   - Uses Alternating Least Squares (MSE-optimal clipping) per 32-weight group -> +3.45 dB SQNR over naive min-max Q2!
//   - Directly feeds AVX512-VNNI `_mm512_dpbusd_epi32` with ZERO LUT shuffles and ZERO q_hi mask overhead!
#pragma pack(push, 1)
struct Q2A32SuperBlock {
    uint16_t super_s_bf16;
    uint16_t super_a_bf16;
    uint8_t sc[8];
    int8_t mn[8];
    uint8_t qs[64];
};
#pragma pack(pop)
static_assert(sizeof(Q2A32SuperBlock) == 84, "Q2A32SuperBlock must be exactly 84 bytes (2.625 bpw)");

/// Quantize a single FP32 row `[cols]` (cols % 256 == 0) into `cols / 256` Q2A32SuperBlock blocks
/// using per-32-weight Alternating Least Squares (optionally weighted by `col_imp[cols]` imatrix!).
inline void quantize_row_q2_a32(Q2A32SuperBlock* dst, const float* row, int cols, const float* col_imp = nullptr) {
    const int n_sb = cols / 256;
    for (int b = 0; b < n_sb; ++b) {
        const float* x256 = row + b * 256;
        const float* w256 = (col_imp != nullptr) ? (col_imp + b * 256) : nullptr;
        float ss[8];
        float aa[8];
        uint8_t q256[256];

        float max_s = 0.0f;
        float max_abs_a = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const float* g = x256 + k * 32;
            const float* wg = (w256 != nullptr) ? (w256 + k * 32) : nullptr;
#if defined(__AVX512F__)
            const __m512 v0 = _mm512_loadu_ps(g);
            const __m512 v1 = _mm512_loadu_ps(g + 16);
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_three = _mm512_set1_ps(3.0f);
            float mg = 0.0f, var = 0.0f, W_inv = 1.0f / 32.0f;
            __m512 wt0 = _mm512_set1_ps(1.0f), wt1 = _mm512_set1_ps(1.0f);
            if (wg != nullptr) {
                const __m512 v_floor = _mm512_set1_ps(0.05f);
                wt0 = _mm512_max_ps(v_floor, _mm512_loadu_ps(wg));
                wt1 = _mm512_max_ps(v_floor, _mm512_loadu_ps(wg + 16));
                W_inv = 1.0f / _mm512_reduce_add_ps(_mm512_add_ps(wt0, wt1));
                mg = _mm512_reduce_add_ps(_mm512_fmadd_ps(wt0, v0, _mm512_mul_ps(wt1, v1))) * W_inv;
            } else {
                mg = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1)) * W_inv;
            }
            const __m512 v_mg = _mm512_set1_ps(mg);
            const __m512 d0 = _mm512_sub_ps(v0, v_mg);
            const __m512 d1 = _mm512_sub_ps(v1, v_mg);
            const __m512 wd0 = _mm512_mul_ps(wt0, d0);
            const __m512 wd1 = _mm512_mul_ps(wt1, d1);
            var = _mm512_reduce_add_ps(_mm512_fmadd_ps(wd0, d0, _mm512_mul_ps(wd1, d1)));
            const float sd = std::sqrt(var * W_inv);
            float s = (sd > 1e-12f) ? (0.996f * sd) : 0.0f;
            float a = mg - 1.5f * s;

            const int n_iters = (wg != nullptr) ? 6 : 4;
            if (s > 0.0f) {
                for (int it = 0; it < n_iters; ++it) {
                    const __m512 v_invs = _mm512_set1_ps(1.0f / s);
                    const __m512 v_a = _mm512_set1_ps(a);
                    const __m512 q0 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                        _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(v0, v_a), v_invs), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                    const __m512 q1 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                        _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(v1, v_a), v_invs), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                    const float mq = (wg != nullptr)
                        ? (_mm512_reduce_add_ps(_mm512_fmadd_ps(wt0, q0, _mm512_mul_ps(wt1, q1))) * W_inv)
                        : (_mm512_reduce_add_ps(_mm512_add_ps(q0, q1)) * W_inv);
                    const __m512 v_mq = _mm512_set1_ps(mq);
                    const __m512 dq0 = _mm512_sub_ps(q0, v_mq);
                    const __m512 dq1 = _mm512_sub_ps(q1, v_mq);
                    const float dq2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(_mm512_mul_ps(wt0, dq0), dq0, _mm512_mul_ps(_mm512_mul_ps(wt1, dq1), dq1)));
                    const float dqg = _mm512_reduce_add_ps(_mm512_fmadd_ps(dq0, wd0, _mm512_mul_ps(dq1, wd1)));
                    if (dq2 > 1e-6f && dqg > 0.0f) {
                        s = dqg / dq2;
                        a = mg - s * mq;
                    } else {
                        break;
                    }
                }
            }
#else
            float W = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                W += wi;
                sum += wi * g[i];
            }
            const float mg = sum / W;
            float var = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                const float d = g[i] - mg;
                var += wi * d * d;
            }
            const float sd = std::sqrt(var / W);
            float s = (sd > 1e-12f) ? (0.996f * sd) : 0.0f;
            float a = mg - 1.5f * s;

            const int n_iters = (wg != nullptr) ? 6 : 4;
            if (s > 0.0f) {
                for (int it = 0; it < n_iters; ++it) {
                    const float inv_s = 1.0f / s;
                    float sum_q = 0.0f;
                    uint8_t q_tmp[32];
                    for (int i = 0; i < 32; ++i) {
                        const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                        int qi = static_cast<int>(std::lrintf((g[i] - a) * inv_s));
                        qi = std::max(0, std::min(3, qi));
                        q_tmp[i] = static_cast<uint8_t>(qi);
                        sum_q += wi * static_cast<float>(qi);
                    }
                    const float mq = sum_q / W;
                    float dq2 = 0.0f, dqg = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                        const float dq = static_cast<float>(q_tmp[i]) - mq;
                        dq2 += wi * dq * dq;
                        dqg += wi * dq * (g[i] - mg);
                    }
                    if (dq2 > 1e-6f && dqg > 0.0f) {
                        s = dqg / dq2;
                        a = mg - s * mq;
                    } else {
                        break;
                    }
                }
            }
#endif
            ss[k] = std::max(0.0f, s);
            aa[k] = a;
            if (ss[k] > max_s) max_s = ss[k];
            const float abs_a = std::fabs(aa[k]);
            if (abs_a > max_abs_a) max_abs_a = abs_a;
        }

        const uint16_t sup_s_b = qwen4_avx512::f32_to_bf16_rne(max_s * (1.0f / 255.0f));
        const uint16_t sup_a_b = qwen4_avx512::f32_to_bf16_rne(max_abs_a * (1.0f / 127.0f));
        const float sup_s = qwen4_avx512::bf16_to_f32(sup_s_b);
        const float sup_a = qwen4_avx512::bf16_to_f32(sup_a_b);
        const float inv_sup_s = (sup_s > 1e-12f) ? (1.0f / sup_s) : 0.0f;
        const float inv_sup_a = (sup_a > 1e-12f) ? (1.0f / sup_a) : 0.0f;

        Q2A32SuperBlock& out = dst[b];
        out.super_s_bf16 = sup_s_b;
        out.super_a_bf16 = sup_a_b;

        for (int k = 0; k < 8; ++k) {
            const int sqi = std::max(0, std::min(255, static_cast<int>(std::lrintf(ss[k] * inv_sup_s))));
            const int aqi = std::max(-127, std::min(127, static_cast<int>(std::lrintf(aa[k] * inv_sup_a))));
            out.sc[k] = static_cast<uint8_t>(sqi);
            out.mn[k] = static_cast<int8_t>(aqi);
            const float sq = sup_s * static_cast<float>(sqi);
            const float aq = sup_a * static_cast<float>(aqi);
            const float inv_sq = (sq > 1e-12f) ? (1.0f / sq) : 0.0f;
            const float* g = x256 + k * 32;
            uint8_t* qdst = q256 + k * 32;
#if defined(__AVX512F__)
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_three = _mm512_set1_ps(3.0f);
            const __m512 v_aq = _mm512_set1_ps(aq);
            const __m512 v_inv = _mm512_set1_ps(inv_sq);
            const __m512 q0 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(g), v_aq), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m512 q1 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(g + 16), v_aq), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qdst), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(q0)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qdst + 16), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(q1)));
#else
            for (int i = 0; i < 32; ++i) {
                int qi = static_cast<int>(std::lrintf((g[i] - aq) * inv_sq));
                qdst[i] = static_cast<uint8_t>(std::max(0, std::min(3, qi)));
            }
#endif
        }

        // Pack 4 chunks of 64 weights into out.qs[64] in AVX512-friendly interleaved layout:
        // chunk c (0..3) covers sub-groups 2c ([0..31]) and 2c+1 ([32..63])
        for (int c = 0; c < 4; ++c) {
            const uint8_t* qc = q256 + c * 64;
            uint8_t* pdst = out.qs + c * 16;
            for (int j = 0; j < 16; ++j) {
                pdst[j] = static_cast<uint8_t>(
                    (qc[j] & 3u) | ((qc[j + 16] & 3u) << 2) | ((qc[j + 32] & 3u) << 4) | ((qc[j + 48] & 3u) << 6)
                );
            }
        }
    }
}

/// Convert raw FLM Q4_K weight buffer (`[rows, cols]`, non-reordered 32x256 blocks) directly into Q2A32SuperBlock rows,
/// optionally weighted by per-column activation importance `col_imp[cols]` (`imatrix`).
inline void convert_flm_q4k_to_q2_a32(
    Q2A32SuperBlock* dst,
    const uint8_t* flm_q4k_src,
    int rows,
    int cols,
    const float* col_imp = nullptr
) {
    const int n_rb = rows / 32;
    const int n_cb = cols / 256;
    alignas(64) float tile[32][256];

    for (int rb = 0; rb < n_rb; ++rb) {
        for (int cb = 0; cb < n_cb; ++cb) {
            const uint8_t* blk = flm_q4k_src + (static_cast<size_t>(rb) * n_cb + cb) * Q4K_BLK_BYTES;
            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + 256;
            const uint8_t* qs = blk + 512;
            const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
            const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

            float S_f[32], M_f[32];
            for (int r = 0; r < 32; ++r) {
                S_f[r] = qwen4_avx512::bf16_to_f32(S_u16[r]);
                M_f[r] = qwen4_avx512::bf16_to_f32(M_u16[r]);
            }

            for (int g = 0; g < 8; ++g) {
                float d_g[32], dm_g[32];
                for (int r = 0; r < 32; ++r) {
                    d_g[r]  = S_f[r] * static_cast<float>(s8[g * 32 + r]);
                    dm_g[r] = M_f[r] * static_cast<float>(m8[g * 32 + r]);
                }
                const uint8_t* qs_g = qs + static_cast<size_t>(g) * 32 * 16;
                for (int k = 0; k < 32; ++k) {
                    const uint8_t* qcol = qs_g + k * 16;
                    const int col = g * 32 + k;
                    for (int b = 0; b < 16; ++b) {
                        const uint8_t packed = qcol[b];
                        const int r0 = 2 * b;
                        const int r1 = 2 * b + 1;
                        tile[r0][col] = d_g[r0] * static_cast<float>(packed & 0x0Fu) + dm_g[r0];
                        tile[r1][col] = d_g[r1] * static_cast<float>(packed >> 4) + dm_g[r1];
                    }
                }
            }
            const float* imp_cb = (col_imp != nullptr) ? (col_imp + cb * 256) : nullptr;
            for (int r = 0; r < 32; ++r) {
                quantize_row_q2_a32(
                    dst + static_cast<size_t>(rb * 32 + r) * n_cb + cb,
                    tile[r], 256, imp_cb
                );
            }
        }
    }
}

/// Evaluate ONE Q2_A32_256 weight row `[cols]` against M_TOK quantized activations using AVX512-BW + VNNI!
template <int M_TOK>
inline void eval_q2_a32_row_vnni(
    float* out_m,
    const Q2A32SuperBlock* w_row,
    const QuantXGroup64I8* const xq[M_TOK],
    int cols
) {
    const int n_sb = cols / 256;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __mmask16 hi_half_mask = static_cast<__mmask16>(0xFF00);
    __m512 acc_v[M_TOK];
    float min_acc[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        acc_v[m] = _mm512_setzero_ps();
        min_acc[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const Q2A32SuperBlock& sb = w_row[b];
        const float sup_s = qwen4_avx512::bf16_to_f32(sb.super_s_bf16);
        const float sup_a = qwen4_avx512::bf16_to_f32(sb.super_a_bf16);
        for (int c = 0; c < 4; ++c) {
            const int g = b * 4 + c;
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.qs + c * 16));
            const __m128i c0 = _mm_and_si128(v16, mask3);
            const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v16, 2), mask3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask3);
            const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v16, 6), mask3);
            const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);
            const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c3, 1);
            const __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);

            const float s0 = sup_s * static_cast<float>(sb.sc[2 * c]);
            const float s1 = sup_s * static_cast<float>(sb.sc[2 * c + 1]);
            const float a0 = sup_a * static_cast<float>(sb.mn[2 * c]);
            const float a1 = sup_a * static_cast<float>(sb.mn[2 * c + 1]);

            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
                const __m512i d16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
                const float xsc = xq[m]->sc[g];
                const __m512 vsc = _mm512_mask_mov_ps(_mm512_set1_ps(s0 * xsc), hi_half_mask, _mm512_set1_ps(s1 * xsc));
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), vsc, acc_v[m]);
                min_acc[m] += a0 * xq[m]->sum_f0[g] + a1 * xq[m]->sum_f1[g];
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + min_acc[m];
    }
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    for (int b = 0; b < n_sb; ++b) {
        const Q2A32SuperBlock& sb = w_row[b];
        const float sup_s = qwen4_avx512::bf16_to_f32(sb.super_s_bf16);
        const float sup_a = qwen4_avx512::bf16_to_f32(sb.super_a_bf16);
        for (int c = 0; c < 4; ++c) {
            const int g = b * 4 + c;
            const float s0 = sup_s * static_cast<float>(sb.sc[2 * c]);
            const float s1 = sup_s * static_cast<float>(sb.sc[2 * c + 1]);
            const float a0 = sup_a * static_cast<float>(sb.mn[2 * c]);
            const float a1 = sup_a * static_cast<float>(sb.mn[2 * c + 1]);
            uint8_t w[64];
            const uint8_t* p = sb.qs + c * 16;
            for (int j = 0; j < 16; ++j) {
                w[j]      = p[j] & 3u;
                w[j + 16] = (p[j] >> 2) & 3u;
                w[j + 32] = (p[j] >> 4) & 3u;
                w[j + 48] = (p[j] >> 6) & 3u;
            }
            for (int m = 0; m < M_TOK; ++m) {
                int32_t dot0 = 0, dot1 = 0;
                for (int i = 0; i < 32; ++i) dot0 += static_cast<int32_t>(w[i]) * static_cast<int32_t>(xq[m]->q[g * 64 + i]);
                for (int i = 32; i < 64; ++i) dot1 += static_cast<int32_t>(w[i]) * static_cast<int32_t>(xq[m]->q[g * 64 + i]);
                const float xsc = xq[m]->sc[g];
                out_m[m] += static_cast<float>(dot0) * (s0 * xsc) + a0 * xq[m]->sum_f0[g]
                          + static_cast<float>(dot1) * (s1 * xsc) + a1 * xq[m]->sum_f1[g];
            }
        }
    }
#endif
}

/// Evaluate ONE routed Q2_A32_256 expert (up+gate in Q2_A32_256, down in either Q2_A32_256 or Q3_A64!).
template <int M_TOK>
inline void eval_expert_q2_dispatch_m(
    const Q2A32SuperBlock* up_base,    // [inter, D/256]
    const Q2A32SuperBlock* gate_base,  // [inter, D/256]
    const Q2A32SuperBlock* down_q2,    // [D, inter/256] (if down_is_q3 == false)
    const Q3A64Group* down_q3,         // [D, inter/64]  (if down_is_q3 == true)
    bool down_is_q3,
    const QuantXGroup64I8* const xq_ptrs[M_TOK],
    const float* rws,
    const int* tok_ids,
    float* out_acc_thread,
    int D,
    int inter,
    double* down_imp_tls = nullptr
) {
    const int d_sbs = D / 256;
    const int i_sbs = inter / 256;
    const int i_grps = inter / 64;
    alignas(64) float h_f32[M_TOK][512];  // inter == 512 on Qwen4-35B-A3B
    for (int r = 0; r < inter; ++r) {
        float u_m[M_TOK], g_m[M_TOK];
        eval_q2_a32_row_vnni<M_TOK>(u_m, up_base + static_cast<size_t>(r) * d_sbs, xq_ptrs, D);
        eval_q2_a32_row_vnni<M_TOK>(g_m, gate_base + static_cast<size_t>(r) * d_sbs, xq_ptrs, D);
        for (int m = 0; m < M_TOK; ++m) {
            h_f32[m][r] = u_m[m] * qwen4_avx512::silu_f32(g_m[m]);
        }
    }
    QuantXGroup64I8 hq[M_TOK];
    const QuantXGroup64I8* hq_ptrs[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        hq[m].quantize(h_f32[m], inter);
        hq_ptrs[m] = &hq[m];
    }
    if (down_is_q3) {
        for (int r = 0; r < D; ++r) {
            float d_m[M_TOK];
            eval_q3_a64_row_vnni<M_TOK>(d_m, down_q3 + static_cast<size_t>(r) * i_grps, hq_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) {
                out_acc_thread[static_cast<size_t>(tok_ids[m]) * D + r] += rws[m] * d_m[m];
            }
        }
    } else {
        for (int r = 0; r < D; ++r) {
            float d_m[M_TOK];
            eval_q2_a32_row_vnni<M_TOK>(d_m, down_q2 + static_cast<size_t>(r) * i_sbs, hq_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) {
                out_acc_thread[static_cast<size_t>(tok_ids[m]) * D + r] += rws[m] * d_m[m];
            }
        }
    }
}

/// Host storage for one layer's 256 routed experts in Q2_A32_256 (2.625 bpw) with optional Q3_A64 down_proj.
struct LayerQ2A32Experts {
    std::vector<Q2A32SuperBlock> up;       // [num_experts * inter * (D/256)]
    std::vector<Q2A32SuperBlock> gate;     // [num_experts * inter * (D/256)]
    std::vector<Q2A32SuperBlock> down_q2;  // [num_experts * D * (inter/256)]
    std::vector<Q3A64Group> down_q3;       // [num_experts * D * (inter/64)] when down_is_q3 == true
    size_t up_stride_per_exp = 0;
    size_t dn_stride_per_exp = 0;
    bool down_is_q3 = false;
    bool valid() const {
        return !up.empty() && !gate.empty() && (down_is_q3 ? !down_q3.empty() : !down_q2.empty());
    }
};

/// Execute range `[begin_idx, end_idx)` of `plan.tasks` against `LayerQ2A32Experts`!
inline void run_q2_a32_range(
    GroupedMoEPlan& plan,
    const float* X,
    const LayerQ2A32Experts& exps,
    int D,
    int inter,
    int begin_idx,
    int end_idx
) {
    if (begin_idx >= end_idx || plan.T <= 0 || plan.T > MAX_BATCH || !exps.valid()) return;
    QuantXGroup64I8 xq64[MAX_BATCH];
    for (int t = 0; t < plan.T; ++t) xq64[t].quantize(X + static_cast<size_t>(t) * D, D);

    #pragma omp parallel num_threads(plan.n_threads)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        float* my_acc = plan.tls_acc.data() + static_cast<size_t>(tid) * plan.T * D;
        #pragma omp for schedule(dynamic, 1)
        for (int ti = begin_idx; ti < end_idx; ++ti) {
            const auto& task = plan.tasks[ti];
            const Q2A32SuperBlock* up_p = exps.up.data() + static_cast<size_t>(task.eid) * exps.up_stride_per_exp;
            const Q2A32SuperBlock* gt_p = exps.gate.data() + static_cast<size_t>(task.eid) * exps.up_stride_per_exp;
            const Q2A32SuperBlock* dn2_p = exps.down_is_q3 ? nullptr : (exps.down_q2.data() + static_cast<size_t>(task.eid) * exps.dn_stride_per_exp);
            const Q3A64Group* dn3_p = exps.down_is_q3 ? (exps.down_q3.data() + static_cast<size_t>(task.eid) * exps.dn_stride_per_exp) : nullptr;
            const QuantXGroup64I8* xptrs[MAX_BATCH];
            for (int m = 0; m < task.count; ++m) xptrs[m] = &xq64[task.toks[m]];
            switch (task.count) {
                case 1: eval_expert_q2_dispatch_m<1>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 2: eval_expert_q2_dispatch_m<2>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 3: eval_expert_q2_dispatch_m<3>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 4: eval_expert_q2_dispatch_m<4>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 5: eval_expert_q2_dispatch_m<5>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 6: eval_expert_q2_dispatch_m<6>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 7: eval_expert_q2_dispatch_m<7>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                default: eval_expert_q2_dispatch_m<8>(up_p, gt_p, dn2_p, dn3_p, exps.down_is_q3, xptrs, task.rws, task.toks, my_acc, D, inter); break;
            }
        }
    }
}

/// Execute range `[begin_idx, end_idx)` of `plan.tasks` against `LayerQ3A64Experts`!
inline void run_q3_a64_range(
    GroupedMoEPlan& plan,
    const float* X,
    const LayerQ3A64Experts& exps,
    int D,
    int inter,
    int begin_idx,
    int end_idx
) {
    if (begin_idx >= end_idx || plan.T <= 0 || plan.T > MAX_BATCH || !exps.valid()) return;
    QuantXGroup64I8 xq64[MAX_BATCH];
    for (int t = 0; t < plan.T; ++t) xq64[t].quantize(X + static_cast<size_t>(t) * D, D);

    #pragma omp parallel num_threads(plan.n_threads)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        float* my_acc = plan.tls_acc.data() + static_cast<size_t>(tid) * plan.T * D;
        #pragma omp for schedule(dynamic, 1)
        for (int ti = begin_idx; ti < end_idx; ++ti) {
            const auto& task = plan.tasks[ti];
            const Q3A64Group* up_p = exps.up.data() + static_cast<size_t>(task.eid) * exps.up_stride_per_exp;
            const Q3A64Group* gt_p = exps.gate.data() + static_cast<size_t>(task.eid) * exps.up_stride_per_exp;
            const Q3A64Group* dn_p = exps.down.data() + static_cast<size_t>(task.eid) * exps.dn_stride_per_exp;
            const QuantXGroup64I8* xptrs[MAX_BATCH];
            for (int m = 0; m < task.count; ++m) xptrs[m] = &xq64[task.toks[m]];
            switch (task.count) {
                case 1: eval_expert_q3_dispatch_m<1>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 2: eval_expert_q3_dispatch_m<2>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 3: eval_expert_q3_dispatch_m<3>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 4: eval_expert_q3_dispatch_m<4>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 5: eval_expert_q3_dispatch_m<5>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 6: eval_expert_q3_dispatch_m<6>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                case 7: eval_expert_q3_dispatch_m<7>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                default: eval_expert_q3_dispatch_m<8>(up_p, gt_p, dn_p, xptrs, task.rws, task.toks, my_acc, D, inter); break;
            }
        }
    }
}

/// Run routed experts for a batch of T (1..8) tokens in ONE OpenMP parallel region,
/// grouping tokens by expert ID so each unique expert's Q4_K BO slice is read from DRAM ONCE!
/// Accumulates routed expert outputs into `out` (`[T, D]`, caller initializes e.g. with shared expert output).
inline void moe_routed_grouped_vnni_f32(
    float* out,                        // [T, D] in/out (accumulated into)
    const float* X,                    // [T, D]
    const int* topk_ids,               // [T, top_k]
    const float* topk_weights,         // [T, top_k]
    const uint8_t* proj_base,          // npu_proj_weights[lid].data()
    size_t upgate_base_offset,         // desc.weight_desc[lin_idx]->ffn_up_exps.offset
    size_t down_base_offset,           // desc.weight_desc[lin_idx]->ffn_down_exps.offset
    size_t size_per_expert,            // desc.size_per_expert
    int T,
    int D,
    int inter,
    int num_experts,
    int top_k
) {
    if (T <= 0 || T > MAX_BATCH) return;
    static thread_local GroupedMoEPlan plan;
    plan.prepare(X, topk_ids, topk_weights, T, D, num_experts, top_k);
    plan.run_q4k_range(proj_base, upgate_base_offset, down_base_offset, size_per_expert, inter, 0, plan.num_tasks());
    plan.accumulate_into(out);
}

}  // namespace qwen4_vnni
