// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_vision_npu.cpp
/// \brief see muse_glimmer_vision_npu.hpp
#include "muse_glimmer_vision_npu.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "muse_glimmer_vision_acc16.hpp"
#include "muse_glimmer_vision_launch.hpp"
#include "utils/debug_utils.hpp"
#include "npu_sequences/image_attention_sequence.hpp"

namespace muse_vision {

namespace {

namespace a16 = muse_vision_acc16;

constexpr int M_PAD = (int)a16::ROUND_M;   // the mm runs whole 512-row rounds
constexpr int ATTN_PAD = 512;              // a batch of the attention: L and S padded to this, the real S masked
constexpr int PATCH_KP = 1280;             // PATCH_K padded to the 256-k slice
constexpr int FFN_P = 9216;                // FFN padded to the 1024-column round
constexpr int QKV = 3 * DIM;
constexpr int ROT = HDIM / 2;

// the attention xclbin's tile shape (VisionAttention MODEL_TYPE MUSE_GLIMMER-VISION-ATTENTION)
constexpr uint32_t LQ_PER_CT = 32, LK_PER_CT = 512, LQ_INT = 32, LK_INT = 16, COLS = 8, ROWS = 4, CU_MODE = 2;

inline int up(int v, int m) { return (v + m - 1) / m * m; }

inline float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
inline u16 f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}

/// 16 fp32 -> bf16 bit patterns, one per 32-bit lane (round to nearest even; zeros and denormals to signed zero)
inline __m512i bf16_bits(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i trunc = _mm512_srli_epi32(u, 16);
    const __m512i lsb = _mm512_and_si512(trunc, _mm512_set1_epi32(1));
    __m512i r = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb), 16);
    const __mmask16 zero_or_denorm = _mm512_fpclass_ps_mask(v, 0x02 | 0x04 | 0x20);
    return _mm512_mask_and_epi32(r, zero_or_denorm, trunc, _mm512_set1_epi32(0x8000));
}

/// \brief dst rows (pitch dst_pitch) = bf16(src rows [rows][cols]), columns [cols, pad) zeroed
void narrow(u16* dst, int dst_pitch, const float* src, int rows, int cols, int pad) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const float* s = src + (size_t)r * cols;
        u16* d = dst + (size_t)r * dst_pitch;
        int i = 0;
        for (; i + 16 <= cols; i += 16) _mm256_storeu_si256((__m256i*)(d + i), _mm512_cvtepi32_epi16(bf16_bits(_mm512_loadu_ps(s + i))));
        for (; i < cols; i++) d[i] = f2bf(s[i]);
        for (; i < pad; i++) d[i] = 0;
    }
}

/// \brief dst[r][0, cols) = float(src[r][0, cols)) for src rows of pitch src_pitch
void widen(float* dst, const u16* src, int src_pitch, int rows, int cols) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const u16* s = src + (size_t)r * src_pitch;
        float* d = dst + (size_t)r * cols;
        int i = 0;
        for (; i + 16 <= cols; i += 16)
            _mm512_storeu_ps(d + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(s + i))), 16)));
        for (; i < cols; i++) d[i] = bf2f(s[i]);
    }
}

inline __m512 load_bf16(const u16* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
inline void store_bf16(u16* p, __m512 v) { _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(bf16_bits(v))); }

/// \brief dst rows (pitch DIM) = bf16(layer_norm(x rows; w, b)), eps 1e-5 (the sums in fp32 lanes)
void ln_narrow(u16* dst, const float* x, const float* w, const float* b, int rows) {
    static_assert(DIM % 16 == 0, "DIM");
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const float* xr = x + (size_t)r * DIM;
        __m512 acc = _mm512_setzero_ps();
        for (int i = 0; i < DIM; i += 16) acc = _mm512_add_ps(acc, _mm512_loadu_ps(xr + i));
        const float mean = _mm512_reduce_add_ps(acc) / DIM;
        const __m512 m = _mm512_set1_ps(mean);
        acc = _mm512_setzero_ps();
        for (int i = 0; i < DIM; i += 16) {
            const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + i), m);
            acc = _mm512_fmadd_ps(d, d, acc);
        }
        const __m512 inv = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(acc) / DIM + 1e-5f));
        u16* o = dst + (size_t)r * DIM;
        for (int i = 0; i < DIM; i += 16) {
            const __m512 d = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xr + i), m), inv);
            store_bf16(o + i, _mm512_fmadd_ps(d, _mm512_loadu_ps(w + i), _mm512_loadu_ps(b + i)));
        }
    }
}

/// \brief x[r][0, DIM) += float(src[r][0, DIM)), src rows of pitch DIM
void add_widen(float* x, const u16* src, int rows) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        float* xr = x + (size_t)r * DIM;
        const u16* sr = src + (size_t)r * DIM;
        for (int i = 0; i < DIM; i += 16) _mm512_storeu_ps(xr + i, _mm512_add_ps(_mm512_loadu_ps(xr + i), load_bf16(sr + i)));
    }
}

/// \brief the exact GELU in place on rows x cols of pitch pitch
void gelu_rows(u16* a, int pitch, int rows, int cols) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        u16* p = a + (size_t)r * pitch;
        for (int i = 0; i < cols; i++) {
            const float x = bf2f(p[i]);
            p[i] = f2bf(0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)));
        }
    }
}

/// \brief rotate q and k of the first L rows of a [.][QKV] bf16 buffer: value j of a head with value j + 48
void rope_inplace(u16* qkv, int L, const float* cs, const float* sn) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < L; t++) {
        u16* row = qkv + (size_t)t * QKV;
        const float* c = cs + (size_t)t * ROT;
        const float* s = sn + (size_t)t * ROT;
        static_assert(ROT % 16 == 0, "ROT");
        __m512 cv[ROT / 16], sv[ROT / 16];
        for (int i = 0; i < ROT / 16; i++) {
            cv[i] = _mm512_loadu_ps(c + 16 * i);
            sv[i] = _mm512_loadu_ps(s + 16 * i);
        }
        for (int part = 0; part < 2; part++)
            for (int hd = 0; hd < NHEAD; hd++) {
                u16* v = row + part * DIM + hd * HDIM;
                for (int i = 0; i < ROT / 16; i++) {
                    const __m512 a = load_bf16(v + 16 * i), b = load_bf16(v + ROT + 16 * i);
                    store_bf16(v + 16 * i, _mm512_fmsub_ps(a, cv[i], _mm512_mul_ps(b, sv[i])));
                    store_bf16(v + ROT + 16 * i, _mm512_fmadd_ps(b, cv[i], _mm512_mul_ps(a, sv[i])));
                }
            }
    }
}

/// \brief the attention sequence: one batch per segment [seg[i], seg[i + 1]) of the rows, q / k / v of row t at
///        t * QKV + {0, DIM, 2 DIM}, the output at t * DIM. The batches run in order, each writing its padded rows
///        (past the segment's end: the next segment's rows or the buffer's tail) before the next one writes its
///        own, so the compact layout needs no gaps; the buffers need ATTN_PAD rows past the last segment.
void gen_attention(npu_sequence* seq, int rows, const std::vector<int>& seg) {
    std::vector<int> l_list, s_list, s_pad, q_off, k_off, v_off, o_off;
    for (size_t i = 0; i + 1 < seg.size(); i++) {
        const int r0 = seg[i], n = seg[i + 1] - seg[i];
        l_list.push_back(up(n, ATTN_PAD));
        s_list.push_back(n);
        s_pad.push_back(up(n, ATTN_PAD));
        q_off.push_back(r0 * QKV);
        k_off.push_back(r0 * QKV + DIM);
        v_off.push_back(r0 * QKV + 2 * DIM);
        o_off.push_back(r0 * DIM);
    }
    const uint32_t total = (uint32_t)rows;
    AttentionConfig config = {
        (uint32_t)HDIM, (uint32_t)NHEAD,
        LQ_PER_CT, LK_PER_CT, LQ_INT, LK_INT, COLS, ROWS, CU_MODE,
        (uint32_t)l_list.size(),
        1, 1, 1, 0,   // q, k, v from argument 1 (the qkv buffer), o to argument 0
        (uint32_t)QKV, (uint32_t)QKV, (uint32_t)QKV, (uint32_t)DIM,
        false,
        total, total, total};
    BatchMetadata batch = {l_list, s_list, s_pad, q_off, k_off, v_off, o_off};
    seq->clear_cmds();
    setup_SHM_configuration<bf16, bf16>(*seq, config, batch, 1.0 / std::sqrt((double)HDIM));
}

using clk = std::chrono::steady_clock;
inline double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

static u16* ptr(buffer<bf16>& b) { return reinterpret_cast<u16*>(b.data()); }

/// \brief one kind of product: its app (the sequence regenerated when the rows change), the shape and the act
struct mm_kind {
    npu_app app;
    uint32_t Din = 0, Dout = 0, pitch = 0;
    int act = 0, rows = -1;
};

class npu_accel final : public accel {
public:
    npu_accel(npu_xclbin_manager* npu, const std::string& mm_xclbin, const std::string& attn_xclbin, const npu_options& o)
        : opt(o), mm(npu->register_xclbin(mm_xclbin)) {
        if (!mm) throw std::runtime_error("muse vision: cannot register " + mm_xclbin);
        // the attention runs in vision_mm_acc16's context when the folder has muse_vision.switches (built against
        // the two xclbins, FLM_Xclbin/MuseGlimmer/vision_switches, see muse_glimmer_vision_launch.hpp); runlists
        // need preemption off. Else vision_attn.xclbin gets its own context (a context switch, ~2.7 ms, each way).
        const std::string sw = (std::filesystem::path(attn_xclbin).parent_path() / "muse_vision.switches").string();
        if (!npu->is_preemption_enabled() && ll.ensure(mm, sw)) {
            header_print("muse vision", "vision attention shares the vision mm hardware context (control-packet switches)");
            at = mm;
        } else {
            at = npu->register_xclbin(attn_xclbin);
            if (!at) throw std::runtime_error("muse vision: cannot register " + attn_xclbin);
        }
        const int g = opt.host_gelu ? 0 : 2;   // act 2: the kernel's tanh GELU
        kind(k_patch, PATCH_KP, DIM, 0);
        kind(k_qkv, DIM, QKV, 0);
        kind(k_proj, DIM, DIM, 0);
        kind(k_fc1, DIM, FFN_P, g);
        kind(k_fc2, FFN_P, DIM, 0);
        kind(k_ad1, MERGED, ADAPT, g);
        kind(k_ad2, ADAPT, ADAPT, g);
        kind(k_out, ADAPT, OUT_DIM, 0);
        attn_win = at->create_app();
        attn_full = at->create_app();
    }

    void bind(const mat& patch, const std::vector<layer_mats>& layers, const mat& adapter1, const mat& adapter2,
              const mat& out) override {
        auto t0 = clk::now();
        w_patch = pack({&patch}, PATCH_KP, DIM);
        w_layers.resize(layers.size());
        for (size_t i = 0; i < layers.size(); i++) {
            const layer_mats& m = layers[i];
            w_layers[i].qkv = pack({&m.q, &m.k, &m.v}, DIM, QKV);
            w_layers[i].proj = pack({&m.proj}, DIM, DIM);
            w_layers[i].fc1 = pack({&m.fc1}, DIM, FFN_P);
            w_layers[i].fc2 = pack({&m.fc2}, FFN_P, DIM);
        }
        w_ad1 = pack({&adapter1}, MERGED, ADAPT);
        w_ad2 = pack({&adapter2}, ADAPT, ADAPT);
        w_out = pack({&out}, ADAPT, OUT_DIM);
        if (opt.profile) fprintf(stderr, "[muse vision npu] weights packed in %.0f ms\n", ms_since(t0));
    }

    void embed(const float* patches, int N, float* y) override {
        auto t0 = clk::now();
        const int Mp = up(N, M_PAD);
        stage(Mp);
        narrow(ptr(b_x), PATCH_KP, patches, N, PATCH_K, PATCH_KP);
        t_host += ms_since(t0);
        run(k_patch, Mp, N, b_x, w_patch, b_y, t_patch);
        t0 = clk::now();
        widen(y, ptr(b_y), DIM, N, DIM);
        t_host += ms_since(t0);
    }

    void attention(int layer, const float* h, int L, const float* cos, const float* sin, const std::vector<int>& seg,
                   float* delta) override {
        auto t0 = clk::now();
        stage(up(L, M_PAD));
        narrow(ptr(b_x), DIM, h, L, DIM, DIM);
        t_host += ms_since(t0);
        attention_core(layer, L, cos, sin, seg);
        t0 = clk::now();
        widen(delta, ptr(b_y), DIM, L, DIM);
        t_host += ms_since(t0);
    }

    bool attention_block(int layer, float* x, const float* ln_w, const float* ln_b, int L, const float* cos,
                         const float* sin, const std::vector<int>& seg) override {
        auto t0 = clk::now();
        stage(up(L, M_PAD));
        ln_narrow(ptr(b_x), x, ln_w, ln_b, L);
        t_host += ms_since(t0);
        attention_core(layer, L, cos, sin, seg);
        t0 = clk::now();
        add_widen(x, ptr(b_y), L);
        t_host += ms_since(t0);
        return true;
    }

    void mlp(int layer, const float* h, int L, float* delta) override {
        auto t0 = clk::now();
        stage(up(L, M_PAD));
        narrow(ptr(b_x), DIM, h, L, DIM, DIM);
        t_host += ms_since(t0);
        mlp_core(layer, L);
        t0 = clk::now();
        widen(delta, ptr(b_y), DIM, L, DIM);
        t_host += ms_since(t0);
    }

    bool mlp_block(int layer, float* x, const float* ln_w, const float* ln_b, int L) override {
        auto t0 = clk::now();
        stage(up(L, M_PAD));
        ln_narrow(ptr(b_x), x, ln_w, ln_b, L);
        t_host += ms_since(t0);
        mlp_core(layer, L);
        t0 = clk::now();
        add_widen(x, ptr(b_y), L);
        t_host += ms_since(t0);
        return true;
    }

private:
    /// \brief b_y's first L rows = proj(attention(rope(qkv(b_x)))), b_x's first L rows filled
    void attention_core(int layer, int L, const float* cos, const float* sin, const std::vector<int>& seg) {
        const int Mp = up(L, M_PAD);
        run(k_qkv, Mp, L, b_x, w_layers[layer].qkv, b_qkv, t_qkv);
        auto t0 = clk::now();
        rope_inplace(ptr(b_qkv), L, cos, sin);
        // The kernel's bf16 products run as bfp16 blocks of 8 along k; in p . v that is 8 keys, so the masked keys
        // [L, up(L, 8)) of the last segment share the block exponent of v with the last real ones. Those rows are
        // whatever the qkv product made of b_x's rows past L, i.e. of the last larger image: zero them, or the
        // output depends on the images before (the keys past the block get a probability of exactly 0 and do not
        // matter; every segment but the last has a multiple of 8 rows, see tower::encode's windows).
        const int L8 = up(L, 8);
        if (L8 > L) memset(ptr(b_qkv) + (size_t)L * QKV, 0, (size_t)(L8 - L) * QKV * sizeof(u16));
        b_qkv.sync_range_to_device_exact(0, (size_t)L8 * QKV * sizeof(u16));
        t_rope += ms_since(t0);
        // one app per segment layout: the window layers and the full ones alternate
        const bool full = seg.size() == 2;
        npu_app& app = full ? attn_full : attn_win;
        std::vector<int>& key = full ? seg_full : seg_win;
        t0 = clk::now();
        auto& rl = full ? rl_full : rl_win;
        if (key != seg) {
            gen_attention(app.seq(), Mp + ATTN_PAD, seg);
            key = seg;
            rl.reset();
        }
#if !defined(FLM_USE_HRX)
        if (ll.ready) {
            // one submission: cold_mm, mm -> attention, the attention, attention -> mm; built once per layout and
            // buffers, executed again. The array lock keeps another process's context off the array meanwhile.
            if (!rl) {
                std::vector<muse_vision_launch::hop> hops(1);
                hops[0].to = "mm_then_attn";
                hops[0].runs.push_back(app.create_run(b_ao, b_qkv));
                rl = std::make_unique<xrt::runlist>(ll.build(mm, hops, "attn_then_mm"));
            }
            muse_vision_array_lock array(true);
            rl->execute();
            rl->wait();
        } else
#endif
        {
            app(b_ao, b_qkv);
        }
        t_attn += ms_since(t0);
        if (full) t_attn_full += ms_since(t0);
        run(k_proj, Mp, L, b_ao, w_layers[layer].proj, b_y, t_proj, false);
    }

    /// \brief b_y's first L rows = fc2(gelu(fc1(b_x))), b_x's first L rows filled
    void mlp_core(int layer, int L) {
        const int Mp = up(L, M_PAD);
        run(k_fc1, Mp, L, b_x, w_layers[layer].fc1, b_ff, t_fc1, true, opt.host_gelu);
        if (opt.host_gelu) {
            const auto t0 = clk::now();
            gelu_rows(ptr(b_ff), FFN_P, L, FFN);
            b_ff.sync_range_to_device_exact(0, (size_t)L * FFN_P * sizeof(u16));
            t_gelu += ms_since(t0);
        }
        run(k_fc2, Mp, L, b_ff, w_layers[layer].fc2, b_y, t_fc2, false);
    }

public:
    void merge(const float* rows, int N, float* out) override {
        auto t0 = clk::now();
        const int Mp = up(N, M_PAD);
        stage(Mp);
        narrow(ptr(b_ff), MERGED, rows, N, MERGED, MERGED);
        t_host += ms_since(t0);
        run(k_ad1, Mp, N, b_ff, w_ad1, b_m, t_merge, true, opt.host_gelu);
        if (opt.host_gelu) {
            t0 = clk::now();
            gelu_rows(ptr(b_m), ADAPT, N, ADAPT);
            b_m.sync_range_to_device_exact(0, (size_t)N * ADAPT * sizeof(u16));
            t_gelu += ms_since(t0);
        }
        run(k_ad2, Mp, N, b_m, w_ad2, b_ff, t_merge, false, opt.host_gelu);
        if (opt.host_gelu) {
            t0 = clk::now();
            b_ff.sync_range_from_device_exact(0, (size_t)N * ADAPT * sizeof(u16));
            gelu_rows(ptr(b_ff), ADAPT, N, ADAPT);
            b_ff.sync_range_to_device_exact(0, (size_t)N * ADAPT * sizeof(u16));
            t_gelu += ms_since(t0);
        }
        run(k_out, Mp, N, b_ff, w_out, b_y, t_merge, false);
        t0 = clk::now();
        widen(out, ptr(b_y), OUT_DIM, N, OUT_DIM);
        t_host += ms_since(t0);
        if (opt.profile) {
            fprintf(stderr,
                    "[muse vision npu] patch %.1f  qkv %.1f  rope %.1f  attn %.1f  proj %.1f  fc1 %.1f  gelu %.1f  fc2 %.1f  "
                    "adapter+out %.1f  pack/unpack %.1f ms (each with its syncs; mm syncs %.1f, full-layer attn %.1f)\n",
                    t_patch, t_qkv, t_rope, t_attn, t_proj, t_fc1, t_gelu, t_fc2, t_merge, t_host, t_sync, t_attn_full);
        }
        last = {t_patch, t_qkv, t_rope, t_attn, t_proj, t_fc1, t_gelu, t_fc2, t_merge, t_host};
        t_patch = t_qkv = t_rope = t_attn = t_proj = t_fc1 = t_gelu = t_fc2 = t_merge = t_host = t_sync = t_attn_full = 0;
    }

private:
    struct layer_w {
        buffer<bf16> qkv, proj, fc1, fc2;
    };

    void kind(mm_kind& k, uint32_t Din, uint32_t Dout, int act) {
        if (!a16::supports_w16(a16::ROUND_M, Din, Dout, act))
            throw std::runtime_error("muse vision: vision_mm_acc16 cannot run " + std::to_string(Din) + " -> " + std::to_string(Dout));
        k.app = mm->create_app();
        k.Din = Din;
        k.Dout = Dout;
        k.act = act;
    }

    /// \brief the rows of ms stacked ([N][K] each, bias or zeros), zero padded to Din x Dout, packed into a weight BO
    buffer<bf16> pack(std::initializer_list<const mat*> ms, uint32_t Din, uint32_t Dout) {
        std::vector<const u16*> row(Dout, nullptr);
        std::vector<int> row_k(Dout, 0);
        std::vector<u16> bias(Dout, 0);
        uint32_t r = 0;
        for (const mat* m : ms) {
            if ((uint32_t)m->K > Din || r + (uint32_t)m->N > Dout) throw std::runtime_error("muse vision: a matrix does not fit its product");
            for (int n = 0; n < m->N; n++, r++) {
                row[r] = m->w + (size_t)n * m->K;
                row_k[r] = m->K;
                if (m->bias) bias[r] = m->bias[n];
            }
        }
        // a 16-value run past a row's end (K % 16 != 0 or K < Din) comes from a zero padded copy
        static const u16 zeros[16] = {};
        std::vector<std::vector<u16>> tails(Dout);
        for (uint32_t i = 0; i < Dout; i++)
            if (row[i] && row_k[i] % 16) {
                tails[i].assign(16, 0);
                const int k0 = row_k[i] / 16 * 16;
                memcpy(tails[i].data(), row[i] + k0, (row_k[i] - k0) * sizeof(u16));
            }
        buffer<bf16> bo = mm->create_bo_buffer<bf16>(a16::w16_bytes(Din, Dout) / sizeof(bf16));
        a16::pack_w16((uint8_t*)bo.data(),
                      [&](uint32_t n, uint32_t k) -> const uint16_t* {
                          if (!row[n] || (int)k >= row_k[n]) return zeros;
                          if ((int)k + 16 > row_k[n]) return tails[n].data();
                          return row[n] + k;
                      },
                      bias.data(), Din, Dout);
        bo.sync_to_device();
        return bo;
    }

    /// \brief size the staging buffers for Mp rows (grow only; zeroed, so padded rows are finite)
    void stage(int Mp) {
        if (Mp <= staged) return;
        auto mk = [&](buffer<bf16>& b, size_t n) {
            b = mm->create_bo_buffer<bf16>(n);
            memset(b.data(), 0, n * sizeof(bf16));
            b.sync_to_device();
        };
        mk(b_x, (size_t)Mp * DIM);
        mk(b_qkv, (size_t)(Mp + ATTN_PAD) * QKV);
        mk(b_ao, (size_t)(Mp + ATTN_PAD) * DIM);
        mk(b_ff, (size_t)Mp * FFN_P);
        mk(b_m, (size_t)Mp * ADAPT);
        mk(b_y, (size_t)Mp * OUT_DIM);
        staged = Mp;
        rl_win.reset();   // the runlists hold the old buffers
        rl_full.reset();
    }

    /// \brief y = act(x W^T + bias) over Mp rows; x's first L rows flushed first (when x_from_host), y's first L read back
    void run(mm_kind& k, int Mp, int L, buffer<bf16>& x, buffer<bf16>& w, buffer<bf16>& y, double& acc,
             bool x_from_host = true, bool y_to_host = true) {
        auto t0 = clk::now();
        if (k.rows != Mp) {
            a16::gen_mm_w16(k.app.seq(), (uint32_t)Mp, k.Din, k.Dout, 0, 0, k.act);
            k.rows = Mp;
        }
        if (x_from_host) x.sync_range_to_device_exact(0, (size_t)L * k.Din * sizeof(u16));
        const auto t1 = clk::now();
        k.app(y, x, w);
        const auto t2 = clk::now();
        if (y_to_host) y.sync_range_from_device_exact(0, (size_t)L * k.Dout * sizeof(u16));
        acc += ms_since(t0);
        t_sync += std::chrono::duration<double, std::milli>(t1 - t0).count() + ms_since(t2);
    }

    npu_options opt;
    npu_app_manager* mm;
    npu_app_manager* at = nullptr;   // mm itself when the attention runs on the switches
    muse_vision_launch ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "MUSE_VISION"};
    mm_kind k_patch, k_qkv, k_proj, k_fc1, k_fc2, k_ad1, k_ad2, k_out;
    npu_app attn_win, attn_full;
#if !defined(FLM_USE_HRX)
    std::unique_ptr<xrt::runlist> rl_win, rl_full;   // the attention windows on the switches (ll.ready)
#else
    std::unique_ptr<int> rl_win, rl_full;
#endif
    std::vector<int> seg_win, seg_full;
    buffer<bf16> w_patch, w_ad1, w_ad2, w_out;
    std::vector<layer_w> w_layers;
    int staged = 0;
    buffer<bf16> b_x, b_qkv, b_ao, b_ff, b_m, b_y;
    double t_sync = 0, t_attn_full = 0, t_patch = 0, t_qkv = 0, t_rope = 0, t_attn = 0, t_proj = 0, t_fc1 = 0, t_gelu = 0, t_fc2 = 0, t_merge = 0, t_host = 0;
    std::vector<double> last;
};

}  // namespace

std::unique_ptr<accel> make_npu_accel(npu_xclbin_manager* npu, const std::string& mm_xclbin, const std::string& attn_xclbin,
                                      const npu_options& opt) {
    return std::make_unique<npu_accel>(npu, mm_xclbin, attn_xclbin, opt);
}

}  // namespace muse_vision
