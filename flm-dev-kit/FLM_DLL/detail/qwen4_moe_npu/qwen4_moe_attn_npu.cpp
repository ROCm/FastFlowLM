// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_attn_npu.cpp
/// \brief qwen4_moe_attn_npu.hpp: q, K and V^T as the kernel's bfp16 tiles (16 rows of 288 B: 32 blocks of a shared
///        exponent byte and 8 mantissas), one run of 16 heads, then the gate on the host
#include "qwen4_moe_attn_npu.hpp"
#include "qwen4_moe_prefill_launch.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <optional>
#include <stdexcept>

#include "npu_utils/npu_utils.hpp"
#include "npu_utils/runtime_wait.hpp"
#include "qwen4_moe_pool.hpp"

namespace q4m {
namespace {

#ifdef FLM_USE_HRX
using run_t = hrx::run;
#else
using run_t = xrt::run;
#endif

// the kernel's RTPs (FLM_Xclbin/rtp_addresses.lock.txt, Qwen3_5/gated_attention_prefill_chunked)
constexpr uint32_t RTP_L_BEGIN = 64256, RTP_L_END = 64288, RTP_WINDOW = 64320;
constexpr int ROUND = 256;                   // query rows per round: 8 cores x 32 of one q head
constexpr int CU = 4;                        // q heads per round
constexpr size_t ROW_B = (size_t)DH * 9 / 8; // 288: a tile row of 256 values
constexpr int MAX_ROWS = 8192;               // keys the buffers grow to at most

/// \brief 8 bf16 bit patterns (as the top halves of fp32 bits) -> one bfp16 block: the largest exponent, then the
///        8 two's complement mantissas truncated like the AIE2P conversion (the kernel's test host's bfp16_block)
inline void bfp16_block(uint8_t* out, const uint32_t* bits) {
    uint32_t max_exp = 0;
    for (int i = 0; i < 8; i++) max_exp = std::max(max_exp, (bits[i] >> 23) & 0xFF);
    out[0] = (uint8_t)max_exp;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = (bits[i] >> 23) & 0xFF;
        int32_t m = (int32_t)((bits[i] & 0x7FFFFF) | (e ? 0x800000 : 0));
        if (bits[i] >> 31) m = -m;
        out[1 + i] = (uint8_t)(m >> std::min<int>(17 + max_exp - e, 31));
    }
}

/// \brief 16 bf16 bit patterns (top halves of 16 uint32 lanes) -> two bfp16 blocks (bit-exact with bfp16_block)
inline void bfp16_block2(uint8_t* out0, uint8_t* out1, __m512i u) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i exp = _mm512_and_si512(_mm512_srli_epi32(u, 23), _mm512_set1_epi32(0xFF));
    auto hmax8 = [](__m256i v) -> int {
        v = _mm256_max_epu32(v, _mm256_permute2x128_si256(v, v, 1));
        v = _mm256_max_epu32(v, _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
        v = _mm256_max_epu32(v, _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm256_cvtsi256_si32(v);
    };
    const int e0 = hmax8(_mm512_castsi512_si256(exp));
    const int e1 = hmax8(_mm512_extracti64x4_epi64(exp, 1));
    out0[0] = (uint8_t)e0;
    out1[0] = (uint8_t)e1;
    const __m512i max_e = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(e0)), _mm256_set1_epi32(e1), 1);
    const __mmask16 nz = _mm512_cmpneq_epi32_mask(exp, zero);
    __m512i m = _mm512_or_si512(_mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFF)),
                                _mm512_maskz_set1_epi32(nz, 0x800000));
    m = _mm512_mask_sub_epi32(m, _mm512_cmplt_epi32_mask(u, zero), zero, m);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(_mm512_set1_epi32(17), max_e), exp),
                                        _mm512_set1_epi32(31));
    const __m128i q = _mm512_cvtepi32_epi8(_mm512_srav_epi32(m, sh));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(out0 + 1), q);
    _mm_storeh_pi(reinterpret_cast<__m64*>(out1 + 1), _mm_castsi128_ps(q));
}

/// \brief 16 fp32 -> 16 bf16 bit patterns (round to nearest even) in top halves of uint32 lanes
inline __m512i bf16_bits16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF),
                                             _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    return _mm512_and_si512(u, _mm512_set1_epi32((int)0xFFFF0000u));
}

/// \brief fp32 -> bf16 bits (round to nearest even) in the top half
inline uint32_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return u & 0xFFFF0000u;
}

// byte offset of (row r, dh block kb) in a q or K tile array: [r / 16][dh / 8][2][72]
inline size_t tile_off(int r, int kb) { return (((size_t)(r / 16) * (DH / 8) + kb) * 2 + (r % 16) / 8) * 72 + (size_t)(r % 8) * 9; }

// byte offset of (keys t .. t + 7, column d) in the chunk-major V^T tiles: per 128 keys, 8 chunks of 4 dh blocks,
// [pair][key tile][V00 V01 V10 V11] (the kernel's attn_kernel.h)
inline size_t vt_off(int t, int d) {
    const int b = d / 8;
    return ((size_t)(t / 128) * 512 + (size_t)(b / 4) * 64 + (size_t)((b % 4) / 2) * 32 + (size_t)((t % 128) / 16) * 4 + (size_t)(b % 2) * 2 + (t % 16) / 8) * 72 + (size_t)(d % 8) * 9;
}

inline __m512 exp16(__m512 x) {
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

inline __m512 sigmoid16(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

}  // namespace

struct npu_attn::Impl {
    pf_launch* ll = nullptr;
    npu_app_manager* am = nullptr;
    std::unique_ptr<npu_app> app;
    std::unique_ptr<buffer<u8>> qb, kvb;
    std::unique_ptr<buffer<u16>> ob;
    int q_rows = 0, kv_rows = 0;            // the buffers' rows (q: per head; kv: per part and kv head)
    int seq_begin = -1, seq_rows = -1, seq_kv = -1, seq_heads = -1;
    bool failed = false;
    // pre_switch(): its app (one write of RTP_WINDOW, which every run writes), a buffer for its arguments, the run
    std::unique_ptr<npu_app> pre_app;
    std::unique_ptr<buffer<u16>> pre_bo;
    std::optional<run_t> pre;

    ~Impl() { pre_wait(); }
    void pre_wait() {
        if (!pre) return;
        try {
            const ert_cmd_state st = pre->wait();
            if (st != ERT_CMD_STATE_COMPLETED) std::fprintf(stderr, "qwen4_moe: prefill attention switch run ended with state %d\n", (int)st);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "qwen4_moe: prefill attention switch run: %s\n", e.what());
        }
        flm::npu::release_failed_run(*pre);   // a switch run that did not complete is not freed (XRT aborts the process)
        pre.reset();
    }

    /// \brief the run's sequence (the kernel's host/seq_gen.hpp; q head h reads kv head h / (NH / NKV))
    void gen_seq(int L_begin, int L, int heads) {
        npu_sequence* seq = app->seq();
        npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
        const int half_round = ROUND / 2;
        const int window = kv_rows;   // >= every query position: each query sees every key before it
        const int rounds = L / ROUND;
        seq->clear_cmds();
        for (int row = 2; row < 6; row++)
            for (int col = 0; col < 8; col++) {
                const npu_tiles tile = get_tile(row, col);
                seq->rtp_write(tile, RTP_L_BEGIN, L_begin);
                seq->rtp_write(tile, RTP_L_END, rounds);
                seq->rtp_write(tile, RTP_WINDOW, window);
            }
        for (int group = 0; group < heads / CU; group++) {
            const int kvh = group * CU / (NH / NKV);
            for (int round = 0; round < rounds; round++) {
                const int lq = L_begin + round * ROUND;
                const int kv_end = (lq + ROUND + 127) / 128 * 128;
                const int bd = (round % 2) * 8;
                for (int cu = 0; cu < CU; cu++) {
                    const int h = group * CU + cu;
                    for (int col = 0; col < 2; col++) {
                        const size_t y_off = (size_t)h * DH + (size_t)(round * ROUND + col * half_round) * QD;
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd + 0), it_channel_0, {0, 0, 0, (uint32_t)y_off},
                                               {1, 1, (uint32_t)half_round, (uint32_t)DH}, {0, 0, (uint32_t)QD, 1}, -1, 0, true);
                    }
                    const uint32_t q_bytes = (uint32_t)(((size_t)h * L + round * ROUND) * ROW_B);
                    for (int half = 0; half < 2; half++)
                        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[cu][0], (npu_bd_id)(bd + 1 + half), half == 0 ? it_channel_0 : it_channel_1,
                                               {0, 0, 0, q_bytes + (uint32_t)(half * half_round * ROW_B)},
                                               {1, 1, (uint32_t)(half_round * ROW_B / 512), 512}, {0, 0, 512, 1}, -1, 0, false);
                }
                for (int part = 0; part < 2; part++) {
                    const uint32_t kv_bytes = (uint32_t)(((size_t)(part * NKV + kvh) * kv_rows) * ROW_B);
                    seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[1][1], (npu_bd_id)(bd + 3 + part), part == 0 ? it_channel_0 : it_channel_1,
                                           {0, 0, 0, kv_bytes}, {1, (uint32_t)kv_end / 128, (uint32_t)(128 * ROW_B / 512), 512},
                                           {0, (uint32_t)(128 * ROW_B), 512, 1}, -1, 0, false);
                }
                if (round > 0)
                    for (int cu = 0; cu < CU; cu++)
                        for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
            for (int cu = 0; cu < CU; cu++)
                for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
        seq->cmds2seq();
    }
};

bool npu_attn::on() {
    static const bool v = !(std::getenv("Q4M_NPU_ATTN") && std::atoi(std::getenv("Q4M_NPU_ATTN")) == 0);
    return v;
}

npu_attn::npu_attn(npu_xclbin_manager& mgr, const std::string& xclbin) : p_(std::make_unique<Impl>()) {
    p_->am = mgr.register_xclbin(xclbin);
    p_->app = std::make_unique<npu_app>(p_->am->create_app());
}

npu_attn::npu_attn(pf_launch* ll, npu_app_manager* ovl_am) : p_(std::make_unique<Impl>()) {
    p_->ll = ll;
    p_->am = ovl_am;
    p_->app = std::make_unique<npu_app>(ovl_am->create_app());
}

npu_attn::~npu_attn() = default;

void npu_attn::pre_switch() {
    Impl& P = *p_;
    if (P.ll || P.failed || P.pre) return;
    if (!P.pre_app) {
        P.pre_app = std::make_unique<npu_app>(P.am->create_app());
        P.pre_bo = std::make_unique<buffer<u16>>(P.pre_app->create_bo_buffer<u16>(1024));
        npu_sequence* seq = P.pre_app->seq();
        seq->clear_cmds();
        seq->rtp_write(get_tile(2, 0), RTP_WINDOW, MAX_ROWS);
        seq->cmds2seq();
    }
    P.pre.emplace(P.pre_app->create_run(*P.pre_bo, *P.pre_bo, *P.pre_bo));
    P.pre->start();
}

bool npu_attn::run(const float* qf, const u16* kc, const u16* vc, int P0, int T, float* o, int heads,
                   const std::function<void()>& done, bool cold) {
    Impl& P = *p_;
    if (P.failed || T <= 0 || heads <= 0 || heads > NH || heads % CU) return false;
    const int kv_heads = (heads + NH / NKV - 1) / (NH / NKV);
    static const bool prof = std::getenv("Q4M_ATTN_PROF") != nullptr;
    static double acc[5];
    static int calls;
    auto t = std::chrono::steady_clock::now();
    auto lap = [&](int i) {
        if (!prof) return;
        const auto n = std::chrono::steady_clock::now();
        acc[i] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    };
    const int L = (T + ROUND - 1) / ROUND * ROUND;
    const int need = (P0 + L + 127) / 128 * 128;   // the keys the last round reads
    if (need > MAX_ROWS) return false;
    if (L > P.q_rows) {
        P.q_rows = L;
        P.qb = std::make_unique<buffer<u8>>(P.app->create_bo_buffer<u8>((size_t)NH * L * ROW_B));
        P.ob = std::make_unique<buffer<u16>>(P.app->create_bo_buffer<u16>((size_t)L * QD));
        P.ob->sync_to_device();
        P.seq_rows = -1;
    }
    if (need > P.kv_rows) {
        P.kv_rows = std::max(need, 2560);
        P.kvb = std::make_unique<buffer<u8>>(P.app->create_bo_buffer<u8>((size_t)2 * NKV * P.kv_rows * ROW_B));
        P.seq_kv = -1;
    }
    // q [head][L / 16] tiles; the rows past T zero
    u8* const qt = P.qb->data();
    const size_t q_head = (size_t)L * ROW_B;
    par_for((int64_t)heads * (L / 16), [&](int64_t i) {
        const int h = (int)(i / (L / 16)), r0 = (int)(i % (L / 16)) * 16;
        u8* const out = qt + h * q_head;
        for (int r = r0; r < r0 + 16; r++) {
            if (r >= T) {
                for (int kb = 0; kb < DH / 8; kb++) std::memset(out + tile_off(r, kb), 0, 9);
                continue;
            }
            const float* q = qf + (size_t)r * 2 * QD + h * DH;
            for (int kb = 0; kb < DH / 8; kb += 2)
                bfp16_block2(out + tile_off(r, kb), out + tile_off(r, kb + 1), bf16_bits16(_mm512_loadu_ps(q + kb * 8)));
        }
    });
    lap(0);
    // K then V^T [kv head][kv_rows] tiles of keys 0 .. need - 1; keys from P0 + T on zero (the 8 keys of a V^T block
    // share an exponent)
    u8* const kvt = P.kvb->data();
    const int end = P0 + T;
    const int groups = need / 16;
    par_for((int64_t)kv_heads * groups, [&](int64_t i) {
        const int h = (int)(i / groups), t0 = (int)(i % groups) * 16;
        u8* const k_out = kvt + (size_t)h * P.kv_rows * ROW_B;
        u8* const v_out = kvt + (size_t)(NKV + h) * P.kv_rows * ROW_B;
        for (int t = t0; t < t0 + 16; t++) {
            if (t >= end) {
                for (int kb = 0; kb < DH / 8; kb++) std::memset(k_out + tile_off(t, kb), 0, 9);
                continue;
            }
            const u16* ks = kc + (size_t)t * KVD + h * DH;
            for (int kb = 0; kb < DH / 8; kb += 2) {
                const __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ks + kb * 8))), 16);
                bfp16_block2(k_out + tile_off(t, kb), k_out + tile_off(t, kb + 1), u);
            }
        }
        for (int t = t0; t < t0 + 16; t += 8) {
            for (int d = 0; d < DH; d += 16) {
                __m256i r[8];
                for (int j = 0; j < 8; j++)
                    r[j] = t + j < end ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vc + (size_t)(t + j) * KVD + h * DH + d))
                                       : _mm256_setzero_si256();
                // 8x16 u16 in-lane transpose: c[k] holds col k in low 128b and col k+8 in high 128b
                const __m256i a0 = _mm256_unpacklo_epi16(r[0], r[1]), a1 = _mm256_unpackhi_epi16(r[0], r[1]);
                const __m256i a2 = _mm256_unpacklo_epi16(r[2], r[3]), a3 = _mm256_unpackhi_epi16(r[2], r[3]);
                const __m256i a4 = _mm256_unpacklo_epi16(r[4], r[5]), a5 = _mm256_unpackhi_epi16(r[4], r[5]);
                const __m256i a6 = _mm256_unpacklo_epi16(r[6], r[7]), a7 = _mm256_unpackhi_epi16(r[6], r[7]);
                const __m256i b0 = _mm256_unpacklo_epi32(a0, a2), b1 = _mm256_unpackhi_epi32(a0, a2);
                const __m256i b2 = _mm256_unpacklo_epi32(a1, a3), b3 = _mm256_unpackhi_epi32(a1, a3);
                const __m256i b4 = _mm256_unpacklo_epi32(a4, a6), b5 = _mm256_unpackhi_epi32(a4, a6);
                const __m256i b6 = _mm256_unpacklo_epi32(a5, a7), b7 = _mm256_unpackhi_epi32(a5, a7);
                const __m256i c[8] = {
                    _mm256_unpacklo_epi64(b0, b4), _mm256_unpackhi_epi64(b0, b4),
                    _mm256_unpacklo_epi64(b1, b5), _mm256_unpackhi_epi64(b1, b5),
                    _mm256_unpacklo_epi64(b2, b6), _mm256_unpackhi_epi64(b2, b6),
                    _mm256_unpacklo_epi64(b3, b7), _mm256_unpackhi_epi64(b3, b7),
                };
                for (int k = 0; k < 8; k++)
                    bfp16_block2(v_out + vt_off(t, d + k), v_out + vt_off(t, d + k + 8),
                                 _mm512_slli_epi32(_mm512_cvtepu16_epi32(c[k]), 16));
            }
        }
    });
    lap(1);
    if (P.seq_begin != P0 || P.seq_rows != L || P.seq_kv != P.kv_rows || P.seq_heads != heads) {
        P.gen_seq(P0, L, heads);
        P.seq_begin = P0;
        P.seq_rows = L;
        P.seq_kv = P.kv_rows;
        P.seq_heads = heads;
    }
    P.qb->sync_to_device_bytes((size_t)heads * L * ROW_B);
    if (need < P.kv_rows || kv_heads < NKV) {
        const size_t head_b = (size_t)P.kv_rows * ROW_B, used_b = (size_t)need * ROW_B;
        for (int p = 0; p < 2; p++)
            for (int h = 0; h < kv_heads; h++)
                P.kvb->sync_range_to_device_exact((size_t)(p * NKV + h) * head_b, used_b);
    } else {
        P.kvb->sync_to_device();
    }
    P.pre_wait();
    lap(2);
#if !defined(FLM_USE_HRX)
    if (P.ll && P.ll->ready) {
        try {
            const bool m8 = P.ll->use_mm8s;
            std::vector<pf_launch::hop> hops(1);
            hops[0].to = m8 ? "mm8s_then_attnc" : "ovl_then_attnc";
            hops[0].runs.push_back(P.app->create_run(*P.ob, *P.qb, *P.kvb));
            P.ll->window(P.am, hops, m8 ? "attnc_then_mm8s" : "attnc_then_ovl", m8 ? false : cold);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "qwen4_moe: prefill attention switch run failed: %s\n", ex.what());
            P.failed = true;
            return false;
        }
        lap(3);
    } else
#endif
    {
        (void)cold;
        const ert_cmd_state st = P.app->run_for_state(*P.ob, *P.qb, *P.kvb);
        lap(3);
        if (st != ERT_CMD_STATE_COMPLETED) {
            std::fprintf(stderr, "qwen4_moe: prefill attention run ended with state %d: the host's from now on\n", (int)st);
            P.failed = true;
            return false;
        }
        if (done) done();
    }
    P.ob->sync_from_device_bytes((size_t)T * QD * sizeof(u16));
    const u16* const y = P.ob->data();
    par_for(T, [&](int t) {
        const float* g = qf + (size_t)t * 2 * QD + QD;
        float* ot = o + (size_t)t * QD;
        const u16* yt = y + (size_t)t * QD;
        for (int i = 0; i < heads * DH; i += 16)
            _mm512_storeu_ps(ot + i, _mm512_mul_ps(load_bf16x16(yt + i), sigmoid16(_mm512_loadu_ps(g + i))));
    });
    lap(4);
    if (prof && ++calls % 10 == 0)
        std::fprintf(stderr, "attn prof ms/10 calls: q %.1f kv %.1f seq+sync %.1f run %.1f out %.1f\n", acc[0], acc[1], acc[2], acc[3],
                     acc[4]), std::fill(acc, acc + 5, 0.0);
    return true;
}

}  // namespace q4m
