// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// qwen4_moe_gdn_npu.cpp : NPU conv1d (convb) + gated delta net (gdn) driver for Qwen4-35B-A3B prefill.
#include "qwen4_moe_gdn_npu.hpp"
#include "qwen4_moe_overlay.hpp"
#include "qwen4_moe_pool.hpp"
#include "qwen4_moe_prefill_launch.hpp"

#include "typedef.hpp"
#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "npu_sequences/GateDeltaNetPrefillRuntimeSequence.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace q4m {

namespace {

inline __m512 gdn_load_bf16x16(const u16* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

inline void gdn_store_bf16x16(u16* p, __m512 v) {
    // round-to-nearest-even fp32 -> bf16
    const __m512i u = _mm512_castps_si512(v);
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF),
                                          _mm512_and_epi32(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)));
    const __m512i r = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(r));
}

inline __m512 gdn_exp16(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(80.0f)), _mm512_set1_ps(-80.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.38888889e-3f), r, _mm512_set1_ps(8.33333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i s = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(s));
}

inline __m512 gdn_sigmoid16(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, gdn_exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

inline float gdn_softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

inline float gdn_sigmoid(float x) {
    const float c = std::clamp(x, -80.0f, 80.0f);
    return 1.0f / (1.0f + std::exp(-c));
}

/// \brief Generate convb (block causal conv1d, CONV_T=16, D=8192) runtime sequence.
///        Arg 0: O_out [Lp][8192] bf16; Arg 1: x_in [Lp][y_ld] bf16 (cols 0..8191 read);
///        Arg 2: w_hist [7][8192] bf16 (rows 0..3 = weights, rows 4..6 = conv ring history).
void gen_convb_seq(npu_sequence* seq, uint32_t Lp, uint32_t y_ld) {
    constexpr uint32_t D = GCONV_CH;          // 8192
    constexpr uint32_t d_per_col = 1024;      // 8192 / 8 cols
    constexpr uint32_t window = GCONV;        // 4
    constexpr uint32_t x_skip = window - 1;   // 3
    constexpr uint32_t l_addr = 49152;        // bank 3 start in convb
    constexpr uint32_t X_blk = 64;            // 64 * 13312 / 2 = 425,984 < 2^19 shim stride words
    constexpr uint32_t Y_blk = 1024;          // 1024 / 64 = 16 < 64 BD repeat limit
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    seq->clear_cmds();

    for (uint32_t row = 2; row < 6; row++) {
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), l_addr, Lp);
        }
    }

    // Weight rows [0..3] followed by conv-state rows [4..6] from Arg 2 (conv_w) on it_channel_1.
    for (uint32_t col = 0; col < 8; col++) {
        const uint32_t col_off = col * d_per_col;
        seq->npu_dma_memcpy_nd(sizeof(u16), 2, MM2S, IT[col], (npu_bd_id)2, it_channel_1,
                               {0, 0, 0, col_off}, {1, 1, window, d_per_col}, {0, 0, D, 1},
                               -1, 0, false);
        seq->npu_dma_memcpy_nd(sizeof(u16), 2, MM2S, IT[col], (npu_bd_id)4, it_channel_1,
                               {0, 0, 0, window * D + col_off}, {1, 1, x_skip, d_per_col}, {0, 0, D, 1},
                               -1, 0, false);
    }

    // Stream input rows [0 .. Lp) (stride y_ld) and output rows [0 .. Lp) (stride D) in 1024-row ping-pong rounds.
    // MM2S uses BD 3 / BD 11 and S2MM uses BD 0 / BD 8, both with issue_token=true so arbitrary Lp and y_ld stay
    // well below the 64-repeat and 20-bit stride limits.
    const uint32_t nrec = (Lp + Y_blk - 1) / Y_blk;
    for (uint32_t r = 0; r < nrec; r++) {
        const uint32_t bd_in = 3 + (r % 2) * 8;
        const uint32_t bd_out = (r % 2) * 8;
        const uint32_t rows = (r + 1 == nrec && Lp % Y_blk != 0) ? (Lp % Y_blk) : Y_blk;
        const uint32_t nb = rows / X_blk;
        for (uint32_t col = 0; col < 8; col++) {
            const uint32_t x_off = col * d_per_col + r * Y_blk * y_ld;
            seq->npu_dma_memcpy_nd(sizeof(u16), 1, MM2S, IT[col], (npu_bd_id)bd_in, it_channel_0,
                                   {0, 0, 0, x_off}, {1, nb, X_blk, d_per_col}, {0, X_blk * y_ld, y_ld, 1},
                                   -1, 0, true);
            const uint32_t o_off = col * d_per_col + r * Y_blk * D;
            seq->npu_dma_memcpy_nd(sizeof(u16), 0, S2MM, IT[col], (npu_bd_id)bd_out, it_channel_0,
                                   {0, 0, 0, o_off}, {1, 1, rows, d_per_col}, {0, 0, D, 1},
                                   -1, 0, true);
        }
        if (r > 0) {
            for (uint32_t col = 0; col < 8; col++) seq->npu_dma_wait(IT[col], MM2S, it_channel_0);
            for (uint32_t col = 0; col < 8; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    for (uint32_t col = 0; col < 8; col++) seq->npu_dma_wait(IT[col], MM2S, it_channel_0);
    for (uint32_t col = 0; col < 8; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);

    seq->cmds2seq();
}

/// \brief Gate heads [h0, h1) of GDN output directly into out_proj's sx bfp16 layout [K/256][G8][32][8][9 B].
///        Rows t >= T are zeroed. Each 8-head group maps to 4 contiguous kb blocks [h0/2 .. h1/2).
void gate_heads_sx(u8* out, uint32_t G8, const u16* src, size_t src_stride, int src_head_base,
                   const u16* y, size_t y_ld, const u16* ssm_norm, int T, int h0, int h1) {
    namespace ov = q4m_overlay;
    namespace xq = q4m_xbfp;
    constexpr uint32_t TB = 32 * ov::SX_TILE;
    static_assert(TB % 64 == 0, "sx block streams in whole lines");

    alignas(64) float nw[GDH];
    for (int d = 0; d < GDH; d += 16) _mm512_store_ps(nw + d, gdn_load_bf16x16(ssm_norm + d));

    const uint32_t kb0 = (uint32_t)h0 / 2;
    const uint32_t nkb = (uint32_t)(h1 - h0) / 2;
    const bool nt = (reinterpret_cast<uintptr_t>(out) % 64 == 0);

    par_for((int)G8, [&](int g) {
        alignas(64) u8 stg[TB];
        for (uint32_t ki = 0; ki < nkb; ki++) {
            const uint32_t kb = kb0 + ki;
            for (uint32_t r = 0; r < 8; r++) {
                const int t = 8 * g + (int)r;
                u8* d = stg + r * xq::XB_ROW8;
                if (t >= T) {
                    for (uint32_t k8 = 0; k8 < 32; k8++) std::memset(d + k8 * ov::SX_TILE, 0, xq::XB_ROW8);
                    continue;
                }
                const u16* srow = src + (size_t)t * src_stride;
                const u16* zrow = y + (size_t)t * y_ld + GCONV_CH;
                for (int sub = 0; sub < 2; sub++) {
                    const int h = (int)(2 * kb) + sub;
                    const u16* sh = srow + (size_t)(h - src_head_base) * GDH;
                    const u16* zh = zrow + (size_t)h * GDH;

                    __m512 v0[8];
                    __m512 ss = _mm512_setzero_ps();
                    for (int e = 0; e < 8; e++) {
                        v0[e] = gdn_load_bf16x16(sh + e * 16);
                        ss = _mm512_fmadd_ps(v0[e], v0[e], ss);
                    }
                    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / (float)GDH + EPS));
                    const uint32_t c_base = (uint32_t)sub * GDH;
                    for (int e = 0; e < 8; e++) {
                        __m512 w = _mm512_load_ps(nw + e * 16);
                        __m512 z = gdn_load_bf16x16(zh + e * 16);
                        __m512 v = _mm512_mul_ps(_mm512_mul_ps(v0[e], inv), _mm512_mul_ps(w, gdn_sigmoid16(z)));
                        const uint32_t k8 = (c_base + (uint32_t)e * 16) / 8;
                        xq::put16_f32(v, d + k8 * ov::SX_TILE, d + (k8 + 1) * ov::SX_TILE);
                    }
                }
            }
            u8* dst = out + ((size_t)kb * G8 + (uint32_t)g) * TB;
            if (nt) {
                for (size_t o = 0; o < TB; o += 64)
                    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + o), _mm512_load_si512(stg + o));
            } else {
                std::memcpy(dst, stg, TB);
            }
        }
    }, G8 >= 4);
    if (nt) _mm_sfence();
}

/// \brief Gate heads [h0, h1) of GDN output into o[T][GVD] = rms_norm(gdn_o, ssm_norm) * sigmoid(z).
///        src: either group block [Lp][8*128] (src_stride = 8*128, src_head_base = h0)
///             or full output [Lp][32*128] (src_stride = 32*128, src_head_base = 0).
void gate_heads(float* o, const u16* src, size_t src_stride, int src_head_base,
                const u16* y, size_t y_ld, const u16* ssm_norm, int T, int h0, int h1) {
    // Load ssm_norm[128] once into fp32.
    alignas(64) float nw[GDH];
    for (int d = 0; d < GDH; d += 16) _mm512_store_ps(nw + d, gdn_load_bf16x16(ssm_norm + d));

    const int nh = h1 - h0;
    par_for(T, [&](int t) {
        const u16* srow = src + (size_t)t * src_stride;
        const u16* zrow = y + (size_t)t * y_ld + GCONV_CH;
        float* orow = o + (size_t)t * GVD;
        for (int hi = 0; hi < nh; hi++) {
            const int h = h0 + hi;
            const u16* sh = srow + (size_t)(h - src_head_base) * GDH;
            const u16* zh = zrow + (size_t)h * GDH;
            float* oh = orow + (size_t)h * GDH;

            __m512 v0[8];
            __m512 ss = _mm512_setzero_ps();
            for (int e = 0; e < 8; e++) {
                v0[e] = gdn_load_bf16x16(sh + e * 16);
                ss = _mm512_fmadd_ps(v0[e], v0[e], ss);
            }
            const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / (float)GDH + EPS));
            for (int e = 0; e < 8; e++) {
                __m512 w = _mm512_load_ps(nw + e * 16);
                __m512 z = gdn_load_bf16x16(zh + e * 16);
                __m512 v = _mm512_mul_ps(_mm512_mul_ps(v0[e], inv), _mm512_mul_ps(w, gdn_sigmoid16(z)));
                _mm512_storeu_ps(oh + e * 16, v);
            }
        }
    }, T >= 32);
}

}   // namespace

struct npu_gdn::Impl {
    pf_launch* ll = nullptr;
    npu_app_manager* conv_am = nullptr;
    npu_app_manager* gdn_am = nullptr;
    bool ready = false;

    struct seq_entry {
        int T = -1;
        int Lp = -1;
        uint32_t y_ld = 0;
        bool gm = false;
        npu_app conv;
        npu_app gdn;
    };
    std::vector<std::unique_ptr<seq_entry>> cache;
    static constexpr size_t MAX_CACHE = 8;

    // Grow-only BOs.
    int bo_cap_Lp = 0;
    buffer<u16> conv_in;
    buffer<u16> conv_w;
    buffer<u16> conv_qkv;
    buffer<float> ab;
    buffer<float> s_buf;
    buffer<u16> gdn_out;

    seq_entry* get_apps(int T, int Lp, uint32_t y_ld, bool gm) {
        for (size_t i = 0; i < cache.size(); i++) {
            if (cache[i]->T == T && cache[i]->Lp == Lp && cache[i]->y_ld == y_ld && cache[i]->gm == gm) {
                if (i > 0) std::rotate(cache.begin(), cache.begin() + (ptrdiff_t)i, cache.begin() + (ptrdiff_t)i + 1);
                return cache[0].get();
            }
        }
        auto e = std::make_unique<seq_entry>();
        e->T = T;
        e->Lp = Lp;
        e->y_ld = y_ld;
        e->gm = gm;
        e->conv = conv_am->create_app();
        e->gdn = gdn_am->create_app();
        gen_convb_seq(e->conv.seq(), (uint32_t)Lp, y_ld);
        generate_gate_delta_net_prefill_sequence(
            *e->gdn.seq(),
            8, 4, 2, GV_H, 128,
            (uint32_t)T, (uint32_t)Lp,
            GDH, GDH, GDH,
            0, 0, (uint32_t)(Lp * GV_H),
            gm);
        if (cache.size() >= MAX_CACHE) cache.pop_back();
        cache.insert(cache.begin(), std::move(e));
        return cache[0].get();
    }

    void ensure_bos(seq_entry* e, int Lp, bool need_conv_in) {
        if (conv_w.size() == 0) {
            conv_w = e->conv.create_bo_buffer<u16>((size_t)(GCONV + GCONV - 1) * GCONV_CH);
            s_buf = e->gdn.create_bo_buffer<float>((size_t)GV_H * GDH * GDH);
            conv_w.sync_to_device();
            s_buf.sync_to_device();
        }
        if (Lp > bo_cap_Lp) {
            conv_qkv = e->conv.create_bo_buffer<u16>((size_t)Lp * GCONV_CH);
            ab = e->gdn.create_bo_buffer<float>((size_t)Lp * GV_H * 2);
            gdn_out = e->gdn.create_bo_buffer<u16>((size_t)Lp * GVD);
            // Flush zero-filled CPU cache lines so late evictions cannot overwrite NPU S2MM output.
            conv_qkv.sync_to_device();
            ab.sync_to_device();
            gdn_out.sync_to_device();
            bo_cap_Lp = Lp;
        }
        if (need_conv_in && conv_in.size() < (size_t)Lp * GCONV_CH) {
            conv_in = e->conv.create_bo_buffer<u16>((size_t)Lp * GCONV_CH);
            conv_in.sync_to_device();
        }
    }
};

npu_gdn::npu_gdn(pf_launch* ll, npu_app_manager* ovl_am) : p(new Impl) {
    if (!ll || !ll->ready || !ovl_am) return;
    p->ll = ll;
    p->conv_am = ovl_am;
    p->gdn_am = ovl_am;
    p->ready = true;
}

npu_gdn::npu_gdn(npu_xclbin_manager* npu, const std::string& conv_xclbin, const std::string& gdn_xclbin) : p(new Impl) {
    if (!npu) return;
    try {
        std::ifstream fc(conv_xclbin), fg(gdn_xclbin);
        if (!fc || !fg) return;
        p->conv_am = npu->register_xclbin(conv_xclbin);
        p->gdn_am = npu->register_xclbin(gdn_xclbin);
        p->ready = (p->conv_am != nullptr && p->gdn_am != nullptr);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[q4m] standalone convb/gdn load failed: %s\n", ex.what());
        p->ready = false;
    }
}

npu_gdn::~npu_gdn() = default;

bool npu_gdn::ok() const { return p && p->ready; }

bool npu_gdn::can(int T) const {
    static const int min_T = [] {
        const char* e = std::getenv("Q4M_NPU_GDN_MIN_T");
        return e ? std::atoi(e) : 128;
    }();
    static const bool enabled = [] {
        const char* e = std::getenv("Q4M_NPU_GDN");
        return !(e && e[0] == '0');
    }();
    return enabled && ok() && T >= min_T;
}

bool npu_gdn::run(const layer_weights& L, int P0, int T, const u16* y, size_t ld,
                  float* ring, float* ssm, float* o, bool cold,
                  buffer<u16>* y_bo, buffer<u16>* sx_out, uint32_t sx_G8) {
    if (!can(T)) return false;
    Impl& P = *p;
    const int Lp = (T + 127) / 128 * 128;
    const bool zc_in = (y_bo != nullptr && y_bo->size() >= (size_t)Lp * ld && ld <= 16384 && (ld % 2 == 0));
    const uint32_t conv_ld = zc_in ? (uint32_t)ld : (uint32_t)GCONV_CH;
    const bool to_sx = (sx_out != nullptr && sx_G8 > 0);
#if !defined(FLM_USE_HRX)
    static const bool use_ovl = [] {
        const char* e = std::getenv("Q4M_GDN_OVL");
        return !(e && e[0] == '0');
    }();
    const bool gm = (P.ll != nullptr && P.ll->ready && use_ovl);
#else
    const bool gm = false;
#endif

    static const bool gprof = [] {
        const char* e = std::getenv("Q4M_GDN_PROF");
        return e && e[0] == '1';
    }();
    static struct { double pack = 0, sin = 0, npu = 0, conv = 0, gdn = 0, sout = 0, gate = 0, ssm = 0; int n = 0; } gp;
    auto tnow = [] { return std::chrono::steady_clock::now(); };
    auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = tnow();

    Impl::seq_entry* e = P.get_apps(T, Lp, conv_ld, gm);
    P.ensure_bos(e, Lp, !zc_in);

    // 1. Copy conv weights [0..3] + conv ring history [4..6] into conv_w [7][8192], and initial SSM state.
    u16* cw = P.conv_w.data();
    std::memcpy(cw, L.conv, (size_t)GCONV * GCONV_CH * sizeof(u16));
    for (int j = 0; j < GCONV - 1; j++) {
        const int pj = P0 - (GCONV - 1) + j;
        u16* dst = cw + (size_t)(GCONV + j) * GCONV_CH;
        if (pj < 0) {
            std::memset(dst, 0, (size_t)GCONV_CH * sizeof(u16));
        } else {
            const float* src = ring + (size_t)(pj % (GCONV - 1)) * GCONV_CH;
            for (int ch = 0; ch < GCONV_CH; ch += 16) gdn_store_bf16x16(dst + ch, _mm512_loadu_ps(src + ch));
        }
    }
    std::memcpy(P.s_buf.data(), ssm, (size_t)GV_H * GDH * GDH * sizeof(float));

    // 2. Pack activated alpha_beta[2][Lp][32] (and conv_in when not zero-copy).
    u16* cin = zc_in ? nullptr : P.conv_in.data();
    float* ap = P.ab.data();
    float* bp = ap + (size_t)Lp * GV_H;
    par_for(T, [&](int t) {
        const u16* yt = y + (size_t)t * ld;
        if (cin) std::memcpy(cin + (size_t)t * GCONV_CH, yt, (size_t)GCONV_CH * sizeof(u16));

        const u16* al_raw = yt + GCONV_CH + GVD;
        const u16* be_raw = al_raw + GV_H;
        float* at = ap + (size_t)t * GV_H;
        float* bt = bp + (size_t)t * GV_H;
        for (int h = 0; h < GV_H; h++) {
            float av, bv;
            uint32_t au = (uint32_t)al_raw[h] << 16, bu = (uint32_t)be_raw[h] << 16;
            std::memcpy(&av, &au, 4);
            std::memcpy(&bv, &bu, 4);
            at[h] = std::exp(gdn_softplus(av + L.dt_bias[h]) * L.ssm_a[h]);
            bt[h] = gdn_sigmoid(bv);
        }
    }, T >= 32);
    if (Lp > T) {
        if (zc_in) {
            std::memset(y_bo->data() + (size_t)T * ld, 0, (size_t)(Lp - T) * ld * sizeof(u16));
        } else {
            std::memset(cin + (size_t)T * GCONV_CH, 0, (size_t)(Lp - T) * GCONV_CH * sizeof(u16));
        }
        for (int t = T; t < Lp; t++) {
            float* at = ap + (size_t)t * GV_H;
            float* bt = bp + (size_t)t * GV_H;
            for (int h = 0; h < GV_H; h++) {
                at[h] = 1.0f;
                bt[h] = 0.0f;
            }
        }
    }

    // Update ring buffer with the last 3 raw qkv rows (tokens max(0, T-3) .. T-1) AFTER copying history.
    for (int t = std::max(0, T - (GCONV - 1)); t < T; t++) {
        const u16* yt = y + (size_t)t * ld;
        float* dst = ring + (size_t)((P0 + t) % (GCONV - 1)) * GCONV_CH;
        for (int ch = 0; ch < GCONV_CH; ch += 16) _mm512_storeu_ps(dst + ch, gdn_load_bf16x16(yt + ch));
    }
    auto t1 = tnow();

    // 3. Sync inputs to device.
    P.conv_w.sync_to_device();
    P.s_buf.sync_to_device();
    if (zc_in) {
        if (Lp > T) {
            y_bo->sync_range_to_device_exact((size_t)T * ld * sizeof(u16), (size_t)(Lp - T) * ld * sizeof(u16));
        }
    } else {
        P.conv_in.sync_range_to_device_exact(0, (size_t)Lp * GCONV_CH * sizeof(u16));
    }
    P.ab.sync_range_to_device_exact(0, (size_t)Lp * GV_H * 2 * sizeof(float));
    auto t2 = tnow();

    buffer<u16>& conv_src_bo = zc_in ? *y_bo : P.conv_in;
    auto do_gate = [&](const u16* src, size_t src_stride, int src_head_base, int h0, int h1) {
        if (to_sx) {
            constexpr size_t TB = 32 * q4m_overlay::SX_TILE;
            gate_heads_sx(reinterpret_cast<u8*>(sx_out->data()), sx_G8, src, src_stride, src_head_base,
                          y, ld, L.ssm_norm, T, h0, h1);
            sx_out->sync_range_to_device_exact((size_t)(h0 / 2) * sx_G8 * TB,
                                               (size_t)((h1 - h0) / 2) * sx_G8 * TB);
        } else {
            gate_heads(o, src, src_stride, src_head_base, y, ld, L.ssm_norm, T, h0, h1);
        }
    };

    auto dump_gp = [&] {
        if (!gprof) return;
        gp.n++;
        if (gp.n == 30) {
            std::fprintf(stderr,
                         "[gdn_prof 30L] pack=%.1f sin=%.1f npu=%.1f (conv=%.1f gdn=%.1f) sout=%.1f gate=%.1f ssm=%.1f | sum=%.1f ms\n",
                         gp.pack, gp.sin, gp.npu, gp.conv, gp.gdn, gp.sout, gp.gate, gp.ssm,
                         gp.pack + gp.sin + gp.npu + gp.sout + gp.gate + gp.ssm);
            gp = {};
        }
    };

    // 4. Execute convb + gdn on NPU, overlapping host rms_norm*sigmoid gating when switch mode + gm is active.
#if !defined(FLM_USE_HRX)
    if (P.ll != nullptr && P.ll->ready) {
        const bool m8 = P.ll->use_mm8s;
        const bool do_cold = m8 ? false : cold;
        const char* back_sw = m8 ? "gdn_then_mm8s" : "gdn_then_ovl";
        std::vector<pf_launch::hop> hops(2);
        hops[0].to = m8 ? "mm8s_then_convb" : "ovl_then_convb";
        hops[0].runs.push_back(e->conv.create_run(P.conv_qkv, conv_src_bo, P.conv_w));
        hops[1].to = "convb_then_gdn";
        hops[1].runs.push_back(e->gdn.create_run(P.s_buf, P.conv_qkv, P.ab, P.gdn_out));

        if (gm) {
            constexpr uint32_t G = GV_H / 8;     // 4 head groups
            constexpr uint32_t gw = 8 * GDH;     // 1024 bf16 per row per group
            const size_t gsz = (size_t)Lp * gw;
            u16* am = P.gdn_out.data();
            constexpr uint32_t S = 0xFFFFFFFFu;
            for (uint32_t g = 1; g < G; g++) {
                for (uint32_t c = 0; c < 8; c++) std::memcpy(am + g * gsz + c * GDH, &S, sizeof(S));
                P.gdn_out.sync_range_to_device_exact(g * gsz * sizeof(u16), gw * sizeof(u16));
            }

            xrt::runlist rl = P.ll->submit(P.conv_am, hops, back_sw, do_cold);
            bool done = false;
            for (uint32_t g = 0; g + 1 < G; g++) {
                auto tp0 = tnow();
                for (uint32_t spin = 0; !done; spin++) {
                    P.gdn_out.sync_range_from_device_exact((g + 1) * gsz * sizeof(u16), gw * sizeof(u16));
                    bool all = true;
                    for (uint32_t c = 0; c < 8 && all; c++) {
                        uint32_t v;
                        std::memcpy(&v, am + (g + 1) * gsz + c * GDH, sizeof(v));
                        all = (v != S);
                    }
                    if (all) break;
                    if (spin % 16 == 15 && rl.poll()) done = true;
                    else _mm_pause();
                }
                auto tp1 = tnow();
                P.gdn_out.sync_range_from_device_exact(g * gsz * sizeof(u16), (size_t)T * gw * sizeof(u16));
                auto tp2 = tnow();
                do_gate(am + g * gsz, gw, (int)(g * 8), (int)(g * 8), (int)((g + 1) * 8));
                auto tp3 = tnow();
                if (gprof) { gp.npu += dms(tp0, tp1); gp.sout += dms(tp1, tp2); gp.gate += dms(tp2, tp3); }
            }
            auto tw0 = tnow();
            pf_launch::wait(rl);
            auto tw1 = tnow();
            const uint32_t gl = G - 1;
            P.gdn_out.sync_range_from_device_exact(gl * gsz * sizeof(u16), (size_t)T * gw * sizeof(u16));
            auto tw2 = tnow();
            do_gate(am + gl * gsz, gw, (int)(gl * 8), (int)(gl * 8), (int)GV_H);
            auto tw3 = tnow();
            P.s_buf.sync_from_device();
            std::memcpy(ssm, P.s_buf.data(), (size_t)GV_H * GDH * GDH * sizeof(float));
            auto tw4 = tnow();
            if (gprof) {
                gp.pack += dms(t0, t1); gp.sin += dms(t1, t2);
                gp.npu += dms(tw0, tw1); gp.sout += dms(tw1, tw2); gp.gate += dms(tw2, tw3); gp.ssm += dms(tw3, tw4);
                dump_gp();
            }
            return true;
        }

        P.ll->window(P.conv_am, hops, back_sw, do_cold);
        auto t3 = tnow();
        P.gdn_out.sync_range_from_device_exact(0, (size_t)T * GVD * sizeof(u16));
        P.s_buf.sync_from_device();
        auto t4 = tnow();
        do_gate(P.gdn_out.data(), GVD, 0, 0, GV_H);
        auto t5 = tnow();
        std::memcpy(ssm, P.s_buf.data(), (size_t)GV_H * GDH * GDH * sizeof(float));
        auto t6 = tnow();
        if (gprof) {
            gp.pack += dms(t0, t1); gp.sin += dms(t1, t2); gp.npu += dms(t2, t3);
            gp.sout += dms(t3, t4); gp.gate += dms(t4, t5); gp.ssm += dms(t5, t6);
            dump_gp();
        }
        return true;
    }
#else
    (void)cold;
#endif

    // Standalone path (HRX or Q4M_PF_NO_SWITCH=1).
    e->conv(P.conv_qkv, conv_src_bo, P.conv_w);
    auto tc = tnow();
    e->gdn(P.s_buf, P.conv_qkv, P.ab, P.gdn_out);
    auto t3 = tnow();
    P.gdn_out.sync_range_from_device_exact(0, (size_t)T * GVD * sizeof(u16));
    P.s_buf.sync_from_device();
    auto t4 = tnow();
    do_gate(P.gdn_out.data(), GVD, 0, 0, GV_H);
    auto t5 = tnow();
    std::memcpy(ssm, P.s_buf.data(), (size_t)GV_H * GDH * GDH * sizeof(float));
    auto t6 = tnow();
    if (gprof) {
        gp.pack += dms(t0, t1); gp.sin += dms(t1, t2); gp.npu += dms(t2, t3);
        gp.conv += dms(t2, tc); gp.gdn += dms(tc, t3);
        gp.sout += dms(t3, t4); gp.gate += dms(t4, t5); gp.ssm += dms(t5, t6);
        dump_gp();
    }
    return true;
}

}   // namespace q4m
