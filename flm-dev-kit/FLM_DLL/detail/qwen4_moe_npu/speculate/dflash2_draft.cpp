// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_draft.cpp
/// \brief the DFlash2 drafter on the host (see dflash2_draft.hpp)
#include "dflash2_draft.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <chrono>

#include "dflash2_q4nx_file.hpp"
#include "../qwen4_moe_host.hpp"
#include "../qwen4_moe_pool.hpp"

namespace q4m_dflash2 {
namespace {

using u8 = uint8_t;
using u16 = uint16_t;

constexpr int H = 16, KVH = 2, HD = 128, NL = 5, WIN = 2048, G = 16, QD = H * HD, KVD = KVH * HD, FF = 6144;
constexpr int RANK = 256, TOPK = 16, VPAD = 248320, NG = D / G;
constexpr float EPS = 1e-6f, THETA = 10000000.0f, ATTN_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr int KP = 4 * NG;   // kernel_projection rows: [s 2][o 2][NG]
constexpr int CAP = 4096;   // context ring (positions): window + room for the block
// Host thread team per draft. A full-width team (24 on Strix) oversubscribes the host while XRT waits, so a draft
// that follows NPU work spends 30-200 ms in these small loops; 8 threads keep it at ~1 ms, bit-identical.
// The per-element steps on the 8 rows (norms, conv, rope, the attention merge, silu) run on the calling thread:
// a team woken after an NPU run costs more than the work (~0.5 ms per draft in the speculative cycle).
// The Q4_K matrices and the dynamic conv kernels run on the target's host pool instead (q4m::qmm_host, par_for): 8
// rows of the drafter's Q4_K, 28 -> 8 ms per draft.
constexpr int OMP_T = 8;
// The remaining loops (bf16 matrices, attention heads, selector) run on the target's host pool too (Q4M_DRAFT_POOL=0:
// OpenMP teams of OMP_T). libgomp's team keeps spinning after each region and starves the pool's threads of the qmm
// that follows (draft 19.7 -> ~12.5 ms). Every item is computed alone, so the results do not depend on the split.
inline bool draft_pool() {
    static const bool on = [] {
        const char* e = std::getenv("Q4M_DRAFT_POOL");
        return !(e && e[0] == '0');
    }();
    return on;
}
/// \brief f(i, part) for i in [0, n): static parts on the pool, or an OpenMP team of OMP_T (part = thread)
template <typename F>
void draft_for(int n, F&& f) {
    if (draft_pool()) {
        q4m::pool().run(n, [&](int64_t b, int64_t e, int p) {
            for (int64_t i = b; i < e; i++) f((int)i, p);
        });
        return;
    }
#pragma omp parallel for num_threads(OMP_T) schedule(static)
    for (int i = 0; i < n; i++) f(i, omp_get_thread_num());
}

inline float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float dot(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/// \brief e^x for x <= 88 (relative error ~2e-7): x = n ln2 + r, |r| <= ln2 / 2, a degree-6 Taylor polynomial, scaled by 2^n
inline __m512 exp16(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-104.0f));   // below that e^x is 0 in float
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-06f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

inline void rms(float* y, const float* x, const float* g, int n) {
    const float inv = 1.0f / std::sqrt(dot(x, x, n) / n + EPS);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * g[i];
}

/// \brief a package matrix: bfp16 uint8 [N][K/8][9], value q 2^(e - 133), e < 6: zero; or q4k: the FLM q4_k blocks
///        [N/32][K/256][4736] (s8 [8 g][32 row], m8 likewise, q [256 col][16 B] with row 2i in the low nibble of byte i,
///        bf16 S [32], bf16 M [32] stored negated): value S s8 q + M m8
struct bmat {
    int N = 0, K = 0;
    const u8* data = nullptr;
    bool q4k = false;
    void dequant_row(int n, float* dst) const {
        if (q4k) {
            const int r = n % 32;
            for (int cb = 0; cb < K / 256; cb++) {
                const u8* blk = data + ((size_t)(n / 32) * (K / 256) + cb) * 4736;
                const float S = bf2f(reinterpret_cast<const u16*>(blk + 4608)[r]), M = bf2f(reinterpret_cast<const u16*>(blk + 4672)[r]);
                for (int g = 0; g < 8; g++) {
                    const float sc = S * blk[g * 32 + r], mn = M * blk[256 + g * 32 + r];
                    for (int c = 32 * g; c < 32 * g + 32; c++) dst[256 * cb + c] = sc * (float)((blk[512 + c * 16 + r / 2] >> (4 * (r & 1))) & 15) + mn;
                }
            }
            return;
        }
        const u8* p = data + (size_t)n * (K / 8) * 9;
        for (int b = 0; b < K / 8; b++, p += 9) {
            const int e = p[0];
            const float s = e < 6 ? 0.0f : std::ldexp(1.0f, e - 133);
            for (int i = 0; i < 8; i++) dst[b * 8 + i] = s * (float)(int8_t)p[1 + i];
        }
    }
};

/// \brief Y[T][ldy] (N columns) = X[T][K] W^T; Q4_K on the target's host matmul (its block format, its pool)
void mm(const bmat& w, const float* X, int T, float* Y, int ldy) {
    if (w.q4k) return q4m::qmm_host({q4m::qfmt::q4k, w.N, w.K, w.data}, X, T, Y, ldy);
    thread_local std::vector<float> row;
    draft_for(w.N, [&](int n, int) {
        row.resize(w.K);
        w.dequant_row(n, row.data());
        for (int t = 0; t < T; t++) Y[(size_t)t * ldy + n] = dot(row.data(), X + (size_t)t * w.K, w.K);
    });
}

struct layer {
    bmat q, k, v, o, gate, up, down;
    std::vector<float> in_norm, post_norm, q_norm, k_norm;
    std::vector<float> a_base, m_base;               // [2][2][D]: conv (0: input, 1: output), tap
    std::vector<float> a_kp, m_kp;                   // kernel_projection [KP][D]
};

}  // namespace

struct drafter::impl {
    std::vector<layer> L;
    bmat fc;
    std::vector<float> hidden_norm, norm, sel_proj;   // sel_proj [RANK][D]
    const u16* pred = nullptr;
    const u16* succ = nullptr;
    q4nx_file file;
    // context K/V per layer: [CAP][KVD], position p at p % CAP (K after k_norm and rope)
    std::vector<float> K[NL], V[NL];
    int filled = 0;   // positions [base, filled) are known
    int base = 0;
    drafter::phases ph;
    std::vector<float> hn;      // [8][D]
    // rope angles of the last 16 positions seen (slot pos % 16): the 5 layers and all heads share a position's
    mutable float rope_cs[16][HD];             // [cos HD/2][sin HD/2]
    mutable int rope_pos[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

    static std::vector<float> f32v(const q4nx_file& f, const std::string& name, size_t n) {
        const auto& t = f.find(name);
        if (t.dtype != "BF16" || t.bytes != n * 2) throw std::runtime_error("dflash2: " + name + " has the wrong type or size");
        const u16* p = reinterpret_cast<const u16*>(t.data);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) v[i] = bf2f(p[i]);
        return v;
    }
    static bmat bm(const q4nx_file& f, const std::string& name, int N, int K) {
        const auto& t = f.find(name);
        if (t.dtype != "U8" && t.dtype != "I8")
            throw std::runtime_error("dflash2: " + name + " is " + t.dtype + ", expected a bfp16 or Q4_K matrix");
        if (t.bytes == (size_t)N * K / 8 * 9) return {N, K, t.data, false};
        if (N % 32 == 0 && K % 256 == 0 && t.bytes == (size_t)(N / 32) * (K / 256) * 4736) return {N, K, t.data, true};
        throw std::runtime_error("dflash2: " + name + " has the wrong size");
    }

    void rope(float* x, int heads, int pos) const {   // rotate-half, theta 1e7, [heads][HD]
        float* cs = rope_cs[pos & 15];
        if (rope_pos[pos & 15] != pos) {
            for (int i = 0; i < HD / 2; i++) {
                const double ang = (double)pos * std::pow((double)THETA, -2.0 * i / HD);
                cs[i] = (float)std::cos(ang);
                cs[HD / 2 + i] = (float)std::sin(ang);
            }
            rope_pos[pos & 15] = pos;
        }
        for (int h = 0; h < heads; h++) {
            float* v = x + (size_t)h * HD;
            for (int i = 0; i < HD / 2; i++) {
                const float c = cs[i], s = cs[HD / 2 + i];
                const float a = v[i], b = v[i + HD / 2];
                v[i] = a * c - b * s;
                v[i + HD / 2] = b * c + a * s;
            }
        }
    }

    /// \brief out[l] = sum_o (base[o] + dyn[l][o][c / G]) * x[l - o][c]; dyn [T][2][NG], base [2][D]; x row -1 is zero
    static void conv(const float* x, const float* dyn, const float* base, int T, float* out) {
        for (int l = 0; l < T; l++)
            for (int c = 0; c < D; c++) {
                const int g = c / G;
                float s = (base[c] + dyn[(size_t)l * 2 * NG + g]) * x[(size_t)l * D + c];
                if (l) s += (base[D + c] + dyn[(size_t)l * 2 * NG + NG + g]) * x[(size_t)(l - 1) * D + c];
                out[(size_t)l * D + c] = s;
            }
    }
};

drafter::drafter() : p_(new impl) {}
drafter::~drafter() = default;

void drafter::load(const std::string& path) {
    impl& s = *p_;
    std::string f = path;
    if (std::filesystem::is_directory(f)) f += "/dflash_weight.q4nx";
    s.file.open(f);
    const auto& q = s.file;
    s.L.assign(NL, {});
    for (int l = 0; l < NL; l++) {
        const std::string b = "model.layers." + std::to_string(l) + ".";
        layer& y = s.L[l];
        y.q = impl::bm(q, b + "self_attn.q_proj.weight", QD, D);
        y.k = impl::bm(q, b + "self_attn.k_proj.weight", KVD, D);
        y.v = impl::bm(q, b + "self_attn.v_proj.weight", KVD, D);
        y.o = impl::bm(q, b + "self_attn.o_proj.weight", D, QD);
        y.gate = impl::bm(q, b + "mlp.gate_proj.weight", FF, D);
        y.up = impl::bm(q, b + "mlp.up_proj.weight", FF, D);
        y.down = impl::bm(q, b + "mlp.down_proj.weight", D, FF);
        y.in_norm = impl::f32v(q, b + "input_layernorm.weight", D);
        y.post_norm = impl::f32v(q, b + "post_attention_layernorm.weight", D);
        y.q_norm = impl::f32v(q, b + "self_attn.q_norm.weight", HD);
        y.k_norm = impl::f32v(q, b + "self_attn.k_norm.weight", HD);
        y.a_base = impl::f32v(q, b + "attention_conv.base_kernel", 4 * D);
        y.m_base = impl::f32v(q, b + "mlp_conv.base_kernel", 4 * D);
        y.a_kp = impl::f32v(q, b + "attention_conv.kernel_projection.weight", (size_t)KP * D);
        y.m_kp = impl::f32v(q, b + "mlp_conv.kernel_projection.weight", (size_t)KP * D);
    }
    s.fc = impl::bm(q, "model.fc.weight", D, NTAP * D);
    s.hidden_norm = impl::f32v(q, "model.hidden_norm.weight", D);
    s.norm = impl::f32v(q, "model.norm.weight", D);
    s.sel_proj = impl::f32v(q, "model.candidate_selector.hidden_projection.weight", (size_t)RANK * D);
    s.pred = q.bf16("model.candidate_selector.predecessor_codebook", {VPAD, RANK});
    s.succ = q.bf16("model.candidate_selector.successor_codebook", {VPAD, RANK});
    for (int l = 0; l < NL; l++) {
        s.K[l].assign((size_t)CAP * KVD, 0.0f);
        s.V[l].assign((size_t)CAP * KVD, 0.0f);
    }
    s.hn.assign((size_t)BLOCK * D, 0.0f);
    s.filled = s.base = 0;
}

void drafter::reset() {
    p_->filled = p_->base = 0;
}
void drafter::restart(int pos) {
    p_->filled = p_->base = std::max(0, pos);
}
int drafter::context_length() const { return p_->filled; }

// a draft at position >= filled attends to keys from max(base, pos - WIN + 1) on: the last WIN positions are all of it
void drafter::save_context(context& c) const {
    const impl& s = *p_;
    c.filled = s.filled;
    c.base = std::max(s.base, s.filled - WIN);
    const size_t n = (size_t)(c.filled - c.base);
    c.kv.resize((size_t)NL * 2 * n * KVD);
    float* o = c.kv.data();
    for (int l = 0; l < NL; l++)
        for (const std::vector<float>* src : {&s.K[l], &s.V[l]})
            for (int p = c.base; p < c.filled; p++, o += KVD) std::memcpy(o, src->data() + (size_t)(p % CAP) * KVD, KVD * sizeof(float));
}

void drafter::load_context(const context& c) {
    impl& s = *p_;
    const size_t n = c.filled >= c.base && c.base >= 0 ? (size_t)(c.filled - c.base) : 0;
    if (n > (size_t)WIN || c.kv.size() != (size_t)NL * 2 * n * KVD) throw std::runtime_error("dflash2: misshapen saved context");
    const float* in = c.kv.data();
    for (int l = 0; l < NL; l++)
        for (std::vector<float>* dst : {&s.K[l], &s.V[l]})
            for (int p = c.base; p < c.filled; p++, in += KVD) std::memcpy(dst->data() + (size_t)(p % CAP) * KVD, in, KVD * sizeof(float));
    s.base = c.base;
    s.filled = c.filled;
}

size_t drafter::context_bytes(int length) { return (size_t)std::clamp(length, 0, WIN) * NL * 2 * KVD * sizeof(float); }
const drafter::phases& drafter::last_phases() const { return p_->ph; }
const float* drafter::last_hidden() const { return p_->hn.data(); }

void drafter::extend(int pos0, int n, const float* taps) {
    impl& s = *p_;
    if (pos0 > s.filled || pos0 < s.base) s.base = pos0;   // not contiguous (the taps older than the target's window are gone)
    if (n > CAP - BLOCK) {   // only the window can be attended to
        taps += (size_t)(n - (CAP - BLOCK)) * NTAP * D;
        pos0 += n - (CAP - BLOCK);
        n = CAP - BLOCK;
        s.base = pos0;
    }
    const int CH = 256;
    std::vector<float> th((size_t)CH * D), kb((size_t)CH * KVD), vb((size_t)CH * KVD);
    for (int c0 = 0; c0 < n; c0 += CH) {
        const int m = std::min(CH, n - c0);
        mm(s.fc, taps + (size_t)c0 * NTAP * D, m, th.data(), D);
        for (int t = 0; t < m; t++) rms(th.data() + (size_t)t * D, th.data() + (size_t)t * D, s.hidden_norm.data(), D);
        for (int l = 0; l < NL; l++) {
            const layer& y = s.L[l];
            mm(y.k, th.data(), m, kb.data(), KVD);
            mm(y.v, th.data(), m, vb.data(), KVD);
            for (int t = 0; t < m; t++) {
                const int pos = pos0 + c0 + t;
                float* k = kb.data() + (size_t)t * KVD;
                for (int h = 0; h < KVH; h++) rms(k + h * HD, k + h * HD, y.k_norm.data(), HD);
                s.rope(k, KVH, pos);
                std::memcpy(&s.K[l][(size_t)(pos % CAP) * KVD], k, KVD * sizeof(float));
                std::memcpy(&s.V[l][(size_t)(pos % CAP) * KVD], vb.data() + (size_t)t * KVD, KVD * sizeof(float));
            }
        }
    }
    s.filled = pos0 + n;
}

void drafter::draft(int a, int anchor, const float* anchor_emb, const float* mask_emb, const lm_head_fn& lm, int* out) {
    impl& s = *p_;
    if (a != s.filled) throw std::runtime_error("dflash2: draft() position is not the context length");
    constexpr int T = BLOCK;
    using clk = std::chrono::steady_clock;
    s.ph = {};
    auto now = [] { return clk::now(); };
    auto add = [](double& a, clk::time_point t0) { a += std::chrono::duration<double>(clk::now() - t0).count(); };
    const auto t_start = now();
    std::vector<float> h((size_t)T * D), x((size_t)T * D), xc((size_t)T * D), dyn((size_t)T * KP), q((size_t)T * QD),
        kn((size_t)T * KVD), vn((size_t)T * KVD), o((size_t)T * QD), y((size_t)T * D), g((size_t)T * FF), u((size_t)T * FF);
    std::memcpy(h.data(), anchor_emb, D * sizeof(float));
    for (int t = 1; t < T; t++) std::memcpy(h.data() + (size_t)t * D, mask_emb, D * sizeof(float));
#define TM(x) do { const auto t_ = now(); x; add(s.ph.mm, t_); } while (0)
    std::vector<float> sc;
    std::vector<float> d0((size_t)T * 2 * NG), d1((size_t)T * 2 * NG);
    for (int l = 0; l < NL; l++) {
        const layer& L = s.L[l];
        // ---- attention
        for (int t = 0; t < T; t++) rms(&x[(size_t)t * D], &h[(size_t)t * D], L.in_norm.data(), D);
        auto t0 = now();
        q4m::par_for((int64_t)T * KP, [&](int64_t i) { dyn[i] = dot(&x[(size_t)(i / KP) * D], &L.a_kp[(size_t)(i % KP) * D], D); });
        add(s.ph.dyn, t0);
        // dyn row: [s 2][o 2][NG]; s = 0: input conv, 1: output conv. conv() wants [T][2 o][NG] per s
        for (int t = 0; t < T; t++) {
            std::memcpy(&d0[(size_t)t * 2 * NG], &dyn[(size_t)t * KP], 2 * NG * sizeof(float));
            std::memcpy(&d1[(size_t)t * 2 * NG], &dyn[(size_t)t * KP + 2 * NG], 2 * NG * sizeof(float));
        }
        impl::conv(x.data(), d0.data(), L.a_base.data(), T, xc.data());
        TM(mm(L.q, xc.data(), T, q.data(), QD));
        TM(mm(L.k, xc.data(), T, kn.data(), KVD));
        TM(mm(L.v, xc.data(), T, vn.data(), KVD));
        const auto t_attn = now();
        for (int t = 0; t < T; t++) {
            float* qt = &q[(size_t)t * QD];
            for (int hh = 0; hh < H; hh++) rms(qt + hh * HD, qt + hh * HD, L.q_norm.data(), HD);
            s.rope(qt, H, a + t);
            float* kt = &kn[(size_t)t * KVD];
            for (int hh = 0; hh < KVH; hh++) rms(kt + hh * HD, kt + hh * HD, L.k_norm.data(), HD);
            s.rope(kt, KVH, a + t);
        }
        auto head = [&](int t, int hh, std::vector<float>& sc) {
            const int qpos = a + t;
            const int first = std::max(s.base, qpos - WIN + 1);   // visible ctx keys: [first, a)
            const int nctx = std::max(0, a - first);
            const int nblk = t + 1;   // causal within the block (the draft's is_causal)
            {
                const int kv = hh / (H / KVH);
                sc.assign((size_t)nctx + T, -1e30f);
                const float* qh = &q[(size_t)t * QD + hh * HD];
                for (int i = 0; i < nctx; i++)
                    sc[i] = ATTN_SCALE * dot(qh, &s.K[l][(size_t)((first + i) % CAP) * KVD + kv * HD], HD);
                for (int j = 0; j < nblk; j++) sc[nctx + j] = ATTN_SCALE * dot(qh, &kn[(size_t)j * KVD + kv * HD], HD);
                float mx = -1e30f;
                for (float v : sc) mx = std::max(mx, v);
                float sum = 0;
                for (float& v : sc) sum += (v = std::exp(v - mx));
                float* oh = &o[(size_t)t * QD + hh * HD];
                std::fill(oh, oh + HD, 0.0f);
                for (int i = 0; i < nctx; i++) {
                    const float* vv = &s.V[l][(size_t)((first + i) % CAP) * KVD + kv * HD];
                    const float w = sc[i] / sum;
                    for (int c = 0; c < HD; c++) oh[c] += w * vv[c];
                }
                for (int j = 0; j < T; j++) {
                    const float* vv = &vn[(size_t)j * KVD + kv * HD];
                    const float w = sc[nctx + j] / sum;
                    for (int c = 0; c < HD; c++) oh[c] += w * vv[c];
                }
            }
        };
        if (draft_pool()) {
            // all rows' heads in one job (8 OpenMP regions otherwise)
            draft_for(T * H, [&](int i, int) {
                thread_local std::vector<float> sct;
                head(i / H, i % H, sct);
            });
        } else {
            for (int t = 0; t < T; t++) {
#pragma omp parallel for num_threads(OMP_T) schedule(static) firstprivate(sc)
                for (int hh = 0; hh < H; hh++) head(t, hh, sc);
            }
        }
        add(s.ph.attn, t_attn);
        TM(mm(L.o, o.data(), T, y.data(), D));
        impl::conv(y.data(), d1.data(), L.a_base.data() + 2 * D, T, xc.data());
        for (size_t i = 0; i < (size_t)T * D; i++) h[i] += xc[i];
        // ---- MLP
        for (int t = 0; t < T; t++) rms(&x[(size_t)t * D], &h[(size_t)t * D], L.post_norm.data(), D);
        t0 = now();
        q4m::par_for((int64_t)T * KP, [&](int64_t i) { dyn[i] = dot(&x[(size_t)(i / KP) * D], &L.m_kp[(size_t)(i % KP) * D], D); });
        add(s.ph.dyn, t0);
        for (int t = 0; t < T; t++) {
            std::memcpy(&d0[(size_t)t * 2 * NG], &dyn[(size_t)t * KP], 2 * NG * sizeof(float));
            std::memcpy(&d1[(size_t)t * 2 * NG], &dyn[(size_t)t * KP + 2 * NG], 2 * NG * sizeof(float));
        }
        impl::conv(x.data(), d0.data(), L.m_base.data(), T, xc.data());
        // silu(g) * u into g
        const float* gp = g.data();
        const float* up = u.data();
        size_t ld = FF;
        TM(mm(L.gate, xc.data(), T, g.data(), FF));
        TM(mm(L.up, xc.data(), T, u.data(), FF));
        for (int t = 0; t < T; t++) {
            const float* gt = gp + (size_t)t * ld;
            const float* ut = up + (size_t)t * ld;
            float* o = &g[(size_t)t * FF];
            // silu: exp(-g) overflows below g = -88, and -ffast-math makes g / inf a NaN there; the clamp keeps silu = -0 exactly
            static_assert(FF % 16 == 0);
            for (int i = 0; i < FF; i += 16) {
                const __m512 gv = _mm512_loadu_ps(gt + i);
                const __m512 e = exp16(_mm512_min_ps(_mm512_sub_ps(_mm512_setzero_ps(), gv), _mm512_set1_ps(80.0f)));
                _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_div_ps(gv, _mm512_add_ps(_mm512_set1_ps(1.0f), e)), _mm512_loadu_ps(ut + i)));
            }
        }
        TM(mm(L.down, g.data(), T, y.data(), D));
        impl::conv(y.data(), d1.data(), L.m_base.data() + 2 * D, T, xc.data());
        for (size_t i = 0; i < (size_t)T * D; i++) h[i] += xc[i];
    }
    s.ph.elem = std::chrono::duration<double>(clk::now() - t_start).count() - s.ph.mm - s.ph.dyn - s.ph.attn;
    const auto t_sel = now();
    for (int t = 0; t < T; t++) rms(&s.hn[(size_t)t * D], &h[(size_t)t * D], s.norm.data(), D);

    // ---- candidate selector: raw target logits of rows 1..7, top 16, then the predecessor x successor correction
    std::vector<float> proj((size_t)T * RANK);   // row 0 (the anchor) is not drafted
    draft_for(NDRAFT * RANK, [&](int i, int) {
        const int t = 1 + i / RANK, r = i % RANK;
        proj[(size_t)t * RANK + r] = dot(&s.hn[(size_t)t * D], &s.sel_proj[(size_t)r * D], D);
    });
    const int NV = VOCAB;
    std::vector<float> logits((size_t)NDRAFT * NV);
    const auto t_lm = now();
    lm(&s.hn[D], NDRAFT, logits.data());
    add(s.ph.lm, t_lm);
    // top 16 of every row (rows in parallel; the minimum is tracked, so a scan step is one compare)
    int cid[NDRAFT][TOPK];
    float cval[NDRAFT][TOPK];
    draft_for(T - 1, [&](int j1, int) {
        const int j = j1 + 1;
        const float* lg = &logits[(size_t)(j - 1) * NV];
        int* ids = cid[j - 1];
        float* vals = cval[j - 1];
        for (int i = 0; i < TOPK; i++) { ids[i] = i; vals[i] = lg[i]; }
        int mn = 0;
        for (int i = 1; i < TOPK; i++) if (vals[i] < vals[mn]) mn = i;
        float mnv = vals[mn];
        for (int v = TOPK; v < NV; v++) {
            if (lg[v] > mnv) {
                vals[mn] = lg[v]; ids[mn] = v;
                mn = 0;
                for (int i = 1; i < TOPK; i++) if (vals[i] < vals[mn]) mn = i;
                mnv = vals[mn];
            }
        }
    });
    int prev = anchor;
    for (int j = 1; j < T; j++) {
        const int* ids = cid[j - 1];
        const float* vals = cval[j - 1];
        float pw[RANK];
        const u16* pp = s.pred + (size_t)prev * RANK;
        for (int r = 0; r < RANK; r++) pw[r] = bf2f(pp[r]) * proj[(size_t)j * RANK + r];
        int best = 0;
        float bv = -1e30f;
        for (int i = 0; i < TOPK; i++) {
            const u16* sp = s.succ + (size_t)ids[i] * RANK;
            float c = 0;
            for (int r = 0; r < RANK; r++) c += bf2f(sp[r]) * pw[r];
            const float v = vals[i] + c;
            if (v > bv || (v == bv && ids[i] < ids[best])) { bv = v; best = i; }
        }
        prev = ids[best];
        out[j - 1] = prev;
    }
    s.ph.sel = std::chrono::duration<double>(clk::now() - t_sel).count() - s.ph.lm;
#undef TM
}

}  // namespace q4m_dflash2
