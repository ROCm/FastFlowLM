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
#include <fstream>
#include <stdexcept>
#include <chrono>

#include "dflash2_q4k_fit.hpp"
#include "dflash2_q4nx_file.hpp"
#include "nlohmann/json.hpp"

namespace muse_dflash2 {
namespace {

using u8 = uint8_t;
using u16 = uint16_t;

// every drafter's; the shapes the package sets (dims()) are impl's members
constexpr int WIN = 2048, G = 16;
constexpr int RANK = 256, TOPK = 16, VPAD = VOCAB;   // VPAD: the codebooks' rows
constexpr int CAP = 4096;   // context ring (positions): window + room for the block
// Host thread team per draft. A full-width team (24 on Strix) oversubscribes the host while XRT waits, so a draft
// that follows NPU work spends 30-200 ms in these small loops; 8 threads keep it at ~1 ms, bit-identical.
// The per-element steps on the 8 rows (norms, conv, rope, the attention merge, silu) run on the calling thread:
// a team woken after an NPU run costs more than the work (~0.5 ms per draft in the speculative cycle).
constexpr int OMP_T = 8;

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

inline void rms(float* y, const float* x, const float* g, int n, float eps) {
    const float inv = 1.0f / std::sqrt(dot(x, x, n) / n + eps);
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

/// \brief Y[T][ldy] (N columns) = X[T][K] W^T
void mm(const bmat& w, const float* X, int T, float* Y, int ldy) {
#pragma omp parallel num_threads(OMP_T)
    {
        std::vector<float> row(w.K);
#pragma omp for schedule(static)
        for (int n = 0; n < w.N; n++) {
            w.dequant_row(n, row.data());
            for (int t = 0; t < T; t++) Y[(size_t)t * ldy + n] = dot(row.data(), X + (size_t)t * w.K, w.K);
        }
    }
}

struct layer {
    bmat q, k, v, o, gate, up, down;
    std::vector<float> in_norm, post_norm, q_norm, k_norm;
    std::vector<float> a_base, m_base;               // [2][2][D]: conv (0: input, 1: output), tap
    std::vector<float> a_kp, m_kp;                   // kernel_projection [KP][D]
};

}  // namespace

struct drafter::impl {
    shape sh;
    // sh's, for the loops: hidden, taps, layers, heads, kv heads, head dim, MLP, q / kv widths, conv groups, kernel
    // projection rows; rope theta, 1 / sqrt(HD)
    int D = 0, NTAP = 0, NL = 0, H = 0, KVH = 0, HD = 0, FF = 0, QD = 0, KVD = 0, NG = 0, KP = 0;
    float THETA = 0, ATTN_SCALE = 0, EPS = 1e-6f;   // EPS: the RMS norms' (sh.eps)
    bool plain = false;   // a DFlash (v1) drafter: no convolutions, no selector (the head's argmax)
    std::vector<layer> L;
    bmat fc;
    std::vector<float> hidden_norm, norm, sel_proj;   // sel_proj [RANK][D]
    const u16* pred = nullptr;
    const u16* succ = nullptr;
    q4nx_file file;
    // context K/V per layer: [CAP][KVD], position p at p % CAP (K after k_norm and rope)
    std::vector<std::vector<float>> K, V;   // [NL]
    int filled = 0;   // positions [base, filled) are known
    int base = 0;
    drafter::phases ph;
    matmul_backend* be = nullptr;
    struct ids { int qkv, o, gu, down, adyn, mdyn; };
    std::vector<ids> bid;
    std::vector<std::vector<uint8_t>> kpb;   // bfp16ebs8 copies of the kernel projections [2 per layer][KP][D/8][9]
    int fc_id = -1, kv_id = -1;
    std::vector<int> vids;                  // the pruned head's vocabulary ids (empty: the lm callback)
    std::vector<uint8_t> vblk;              // their lm_head rows, bfp16ebs8 [n][D/8][9] (or q4_k blocks, vq4k)
    bool vq4k = false;
    int v_id = -1;
    std::vector<float> hn;      // [8][D]
    // rope angles of the last 16 positions seen (slot pos % 16): the layers and all heads share a position's
    mutable std::vector<float> rope_cs;        // [16][cos HD/2, sin HD/2]
    mutable int rope_pos[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

    static std::vector<float> f32v(const q4nx_file& f, const std::string& name, size_t n) {
        const auto& t = f.find(name);
        if (t.dtype != "BF16" || t.bytes != n * 2) throw std::runtime_error("dflash2: " + name + " has the wrong type or size");
        const u16* p = reinterpret_cast<const u16*>(t.data);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; i++) v[i] = bf2f(p[i]);
        return v;
    }
    /// \brief a package matrix's N x K from its block shape: [N/32][K/256][4736] (Q4_K) or [N][K/8][9] (bfp16)
    static std::pair<int, int> nk(const q4nx_file& f, const std::string& name) {
        const auto& s = f.find(name).shape;
        if (s.size() == 3 && s[2] == 4736) return {(int)s[0] * 32, (int)s[1] * 256};
        if (s.size() == 3 && s[2] == 9) return {(int)s[0], (int)s[1] * 8};
        throw std::runtime_error("dflash2: " + name + " is not a [N/32][K/256][4736] or [N][K/8][9] matrix");
    }
    static bmat bm(const q4nx_file& f, const std::string& name, int N, int K) {
        const auto& t = f.find(name);
        if (t.dtype != "U8" && t.dtype != "I8")
            throw std::runtime_error("dflash2: " + name + " is " + t.dtype + ", expected a bfp16 or Q4_K matrix");
        if (t.bytes == (size_t)N * K / 8 * 9) return {N, K, t.data, false};
        if (N % 32 == 0 && K % 256 == 0 && t.bytes == (size_t)(N / 32) * (K / 256) * 4736) return {N, K, t.data, true};
        throw std::runtime_error("dflash2: " + name + " has the wrong size");
    }

    void rope(float* x, int heads, int pos) const {   // rotate-half, [heads][HD]
        float* cs = &rope_cs[(size_t)(pos & 15) * HD];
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
    void conv(const float* x, const float* dyn, const float* base, int T, float* out) const {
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
    // the shapes: the matrices' and norms', rope theta and the norms' eps from config.json (top level or
    // transformer_layer_config; shape's defaults, Muse's, without)
    shape& z = s.sh;
    z = shape{};
    z.D = (int)q.find("model.norm.weight").shape.at(0);
    z.HD = (int)q.find("model.layers.0.self_attn.q_norm.weight").shape.at(0);
    z.NL = 0;
    while (q.has("model.layers." + std::to_string(z.NL) + ".self_attn.q_proj.weight")) z.NL++;
    z.H = impl::nk(q, "model.layers.0.self_attn.q_proj.weight").first / z.HD;
    z.KVH = impl::nk(q, "model.layers.0.self_attn.k_proj.weight").first / z.HD;
    z.FF = impl::nk(q, "model.layers.0.mlp.gate_proj.weight").first;
    z.NTAP = impl::nk(q, "model.fc.weight").second / z.D;
    if (std::ifstream cf(std::filesystem::path(f).parent_path() / "config.json"); cf) {
        const nlohmann::json c = nlohmann::json::parse(cf, nullptr, false);
        // [rope_parameters.]rope_theta at the top (Muse's package), else in transformer_layer_config
        std::function<bool(const nlohmann::json&)> theta_in = [&](const nlohmann::json& j) {
            if (!j.is_object()) return false;
            if (j.contains("rope_parameters") && theta_in(j["rope_parameters"])) return true;
            if (j.contains("rope_theta") && j["rope_theta"].is_number()) { z.theta = j["rope_theta"].get<float>(); return true; }
            return false;
        };
        if (!theta_in(c) && c.is_object() && c.contains("transformer_layer_config")) theta_in(c["transformer_layer_config"]);
        // rms_norm_eps likewise (Muse's: 1e-5)
        auto eps_in = [&](const nlohmann::json& j) {
            if (!j.is_object() || !j.contains("rms_norm_eps") || !j["rms_norm_eps"].is_number()) return false;
            z.eps = j["rms_norm_eps"].get<float>();
            return true;
        };
        if (!eps_in(c) && c.is_object() && c.contains("transformer_layer_config")) eps_in(c["transformer_layer_config"]);
        // a DFlash2 config's selector and conv groups must be the ones compiled in
        if (c.is_object() && c.contains("dflash_config")) {
            const nlohmann::json& d = c["dflash_config"];
            if (d.value("conv_group_size", G) != G || d.value("selector_rank", RANK) != RANK ||
                d.value("selector_top_k", TOPK) != TOPK)
                throw std::runtime_error("dflash2: dflash_config of " + f + " differs from the engine's (conv group " +
                                         std::to_string(G) + ", selector rank " + std::to_string(RANK) + ", top-k " +
                                         std::to_string(TOPK) + ")");
        }
    }
    if (z.NL < 1 || z.D % 256 || z.HD % 16 || z.FF % 16 || z.NTAP < 1 || z.KVH < 1 || z.H % z.KVH)
        throw std::runtime_error("dflash2: unexpected shapes in " + f);
    s.D = z.D; s.NTAP = z.NTAP; s.NL = z.NL; s.H = z.H; s.KVH = z.KVH; s.HD = z.HD; s.FF = z.FF;
    s.QD = z.QD(); s.KVD = z.KVD(); s.NG = z.D / G; s.KP = z.KP();
    s.THETA = z.theta;
    s.EPS = z.eps;
    s.ATTN_SCALE = 1.0f / std::sqrt((float)z.HD);
    s.rope_cs.assign((size_t)16 * z.HD, 0.0f);
    std::fill(std::begin(s.rope_pos), std::end(s.rope_pos), -1);
    const int D = s.D, NL = s.NL, QD = s.QD, KVD = s.KVD, FF = s.FF, HD = s.HD, NTAP = s.NTAP, KP = s.KP;
    // no attention_conv: a DFlash (v1) drafter, the same layers without the convolutions and the candidate selector
    s.plain = !q.has("model.layers.0.attention_conv.base_kernel");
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
        if (s.plain) continue;
        y.a_base = impl::f32v(q, b + "attention_conv.base_kernel", 4 * D);
        y.m_base = impl::f32v(q, b + "mlp_conv.base_kernel", 4 * D);
        y.a_kp = impl::f32v(q, b + "attention_conv.kernel_projection.weight", (size_t)KP * D);
        y.m_kp = impl::f32v(q, b + "mlp_conv.kernel_projection.weight", (size_t)KP * D);
    }
    s.fc = impl::bm(q, "model.fc.weight", D, NTAP * D);
    s.hidden_norm = impl::f32v(q, "model.hidden_norm.weight", D);
    s.norm = impl::f32v(q, "model.norm.weight", D);
    if (!s.plain) {
        s.sel_proj = impl::f32v(q, "model.candidate_selector.hidden_projection.weight", (size_t)RANK * D);
        s.pred = q.bf16("model.candidate_selector.predecessor_codebook", {VPAD, RANK});
        s.succ = q.bf16("model.candidate_selector.successor_codebook", {VPAD, RANK});
    } else if (q.has("model.candidate_selector.hidden_projection.weight")) {
        throw std::runtime_error("dflash2: " + f + " has a candidate selector but no convolutions");
    }
    s.K.assign(NL, {});
    s.V.assign(NL, {});
    for (int l = 0; l < NL; l++) {
        s.K[l].assign((size_t)CAP * KVD, 0.0f);
        s.V[l].assign((size_t)CAP * KVD, 0.0f);
    }
    s.hn.assign((size_t)BLOCK * D, 0.0f);
    s.filled = s.base = 0;
}

const shape& drafter::dims() const { return p_->sh; }

/// rows [32][ld] (columns c0 .. c0 + 255) -> one FLM q4_k block (4736 B), the fit of dflash2_q4k_fit.hpp
static void rows_to_q4k(const float* x0, size_t ld, uint8_t* dst) {
    namespace hq = q4k_fit;
    uint8_t* sc = dst;
    uint8_t* mi = dst + 256;
    uint8_t* qs = dst + 512;
    uint16_t* S = reinterpret_cast<uint16_t*>(dst + 4608);
    uint16_t* M = S + 32;
    std::memset(qs, 0, 4096);
    for (int r = 0; r < 32; r++) {
        const float* x = x0 + (size_t)r * ld;
        float t[8], u[8];
        for (int g = 0; g < 8; g++) hq::fit_group(x + g * 32, t[g], u[g]);
        uint8_t sp[8], mp[8];
        hq::refit(t, S[r], sp);
        hq::refit(u, M[r], mp);
        const float Sf = hq::bf2f(S[r]), Mf = hq::bf2f(M[r]);
        M[r] = hq::f2bf(-Mf);
        for (int g = 0; g < 8; g++) {
            sc[g * 32 + r] = sp[g];
            mi[g * 32 + r] = mp[g];
            const float d = Sf * sp[g], dm = Mf * mp[g];
            for (int c = 32 * g; c < 32 * g + 32; c++) {
                const int q = d > 0 ? (int)std::clamp(std::nearbyint((x[c] + dm) / d), 0.f, 15.f) : 0;
                qs[c * 16 + r / 2] |= (uint8_t)(q << ((r & 1) * 4));
            }
        }
    }
}

/// bf16-valued floats [N][K] -> bfp16ebs8 blocks (exponent byte = the max's biased exponent, 8 int8 mantissas, value = q 2^(e-133))
static std::vector<uint8_t> to_blocks(const float* w, size_t n) {
    std::vector<uint8_t> o(n / 8 * 9);
    for (size_t b = 0; b < n / 8; b++) {
        float mx = 0;
        for (int i = 0; i < 8; i++) mx = std::max(mx, std::fabs(w[b * 8 + i]));
        uint32_t bits;
        std::memcpy(&bits, &mx, 4);
        const int e = (int)((bits >> 23) & 0xff);
        uint8_t* d = &o[b * 9];
        if (mx == 0 || e < 6) { std::memset(d, 0, 9); continue; }
        d[0] = (uint8_t)e;
        const float inv = std::ldexp(1.0f, 133 - e);
        for (int i = 0; i < 8; i++) {
            const int q = (int)std::nearbyint(w[b * 8 + i] * inv);
            d[1 + i] = (uint8_t)(int8_t)std::max(-127, std::min(127, q));
        }
    }
    return o;
}

void drafter::set_vocab(const std::vector<int>& ids, const std::function<void(int, float*)>& row, bool q4k) {
    impl& s = *p_;
    const int D = s.D;
    if (ids.size() % 32) throw std::runtime_error("dflash2: the pruned vocabulary needs a multiple of 32 ids");
    s.vids = ids;
    s.vq4k = q4k;
    if (q4k) {   // [row block][column block] q4_k blocks
        s.vblk.assign(ids.size() / 32 * (D / 256) * 4736, 0);
        const int64_t nrb = (int64_t)(ids.size() / 32);
#pragma omp parallel
        {
            std::vector<float> r((size_t)32 * D);
#pragma omp for schedule(static)
            for (int64_t rb = 0; rb < nrb; rb++) {   // OpenMP loop indices: signed
                for (int i = 0; i < 32; i++) row(ids[(size_t)rb * 32 + i], &r[(size_t)i * D]);
                for (int cb = 0; cb < D / 256; cb++) rows_to_q4k(&r[256 * cb], D, &s.vblk[((size_t)rb * (D / 256) + cb) * 4736]);
            }
        }
        return;
    }
    s.vblk.assign(ids.size() * (D / 8) * 9, 0);
    const int64_t nid = (int64_t)ids.size();
#pragma omp parallel
    {
        std::vector<float> r(D);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < nid; i++) {
            row(ids[(size_t)i], r.data());
            const auto b = to_blocks(r.data(), D);
            std::memcpy(&s.vblk[(size_t)i * (D / 8) * 9], b.data(), b.size());
        }
    }
}

void drafter::set_vocab_q4k(const std::vector<int>& ids, const std::function<const uint8_t*(int, int*)>& row) {
    impl& s = *p_;
    const int D = s.D, NCB = D / 256;
    if (ids.size() % 32) throw std::runtime_error("dflash2: the pruned vocabulary needs a multiple of 32 ids");
    s.vids = ids;
    s.vq4k = true;
    // [row block][column block] q4_k blocks: row i of block rb is ids[32 rb + i]'s row, copied from its own block
    // (every field of a q4_k block is per row: s8 / m8 [g][32 r], the nibble of (c, r) in byte c * 16 + r / 2, S / M [r])
    s.vblk.assign(ids.size() / 32 * NCB * 4736, 0);
    const int64_t nrb = (int64_t)(ids.size() / 32);
    int bad = 0;   // a row outside its block (no throw inside the parallel loop)
#pragma omp parallel for schedule(static) reduction(|| : bad)
    for (int64_t rb = 0; rb < nrb; rb++) {   // OpenMP loop indices: signed
        for (int i = 0; i < 32; i++) {
            int r = -1;
            const u8* src = row(ids[(size_t)rb * 32 + i], &r);
            if (!src || r < 0 || r >= 32) { bad = 1; continue; }
            for (int cb = 0; cb < NCB; cb++) {
                const u8* sb = src + (size_t)cb * 4736;
                u8* db = &s.vblk[((size_t)rb * NCB + cb) * 4736];
                for (int g = 0; g < 8; g++) {
                    db[g * 32 + i] = sb[g * 32 + r];
                    db[256 + g * 32 + i] = sb[256 + g * 32 + r];
                }
                for (int c = 0; c < 256; c++) {
                    const u8 q = (sb[512 + c * 16 + r / 2] >> (4 * (r & 1))) & 15;
                    db[512 + c * 16 + i / 2] |= (u8)(q << (4 * (i & 1)));
                }
                std::memcpy(db + 4608 + 2 * i, sb + 4608 + 2 * r, 2);   // S
                std::memcpy(db + 4672 + 2 * i, sb + 4672 + 2 * r, 2);   // M
            }
        }
    }
    if (bad) throw std::runtime_error("dflash2: set_vocab_q4k got no row block, or a row outside it, for an id");
}

void drafter::set_backend(matmul_backend* mm) {
    impl& s = *p_;
    s.be = mm;
    if (!mm) return;
    s.bid.clear();
    s.kpb.clear();
    const int D = s.D, NL = s.NL, QD = s.QD, KVD = s.KVD, FF = s.FF, NTAP = s.NTAP, KP = s.KP;
    std::vector<mm_part> kv;
    for (int l = 0; l < NL; l++) {
        const layer& y = s.L[l];
        impl::ids i;
        i.qkv = mm->add({{y.q.data, QD, y.q.q4k}, {y.k.data, KVD, y.k.q4k}, {y.v.data, KVD, y.v.q4k}}, D);
        i.o = mm->add({{y.o.data, D, y.o.q4k}}, QD);
        i.gu = mm->add({{y.gate.data, FF, y.gate.q4k}, {y.up.data, FF, y.up.q4k}}, D);
        i.down = mm->add({{y.down.data, D, y.down.q4k}}, FF);
        i.adyn = i.mdyn = -1;
        if (!s.plain) {
            s.kpb.push_back(to_blocks(y.a_kp.data(), (size_t)KP * D));
            s.kpb.push_back(to_blocks(y.m_kp.data(), (size_t)KP * D));
            i.adyn = mm->add({{s.kpb[2 * l].data(), KP}}, D);
            i.mdyn = mm->add({{s.kpb[2 * l + 1].data(), KP}}, D);
        }
        s.bid.push_back(i);
        kv.push_back({y.k.data, KVD, y.k.q4k});
        kv.push_back({y.v.data, KVD, y.v.q4k});
    }
    if (s.QD == 4096 && s.KVD == 1024 && s.H == 4 * s.KVH) mm->attn_init(NL, s.HD);   // the overlay's attention shapes
    s.fc_id = mm->add({{s.fc.data, D, s.fc.q4k}}, NTAP * D);
    s.kv_id = mm->add(kv, D);
    s.v_id = s.vids.empty() ? -1 : mm->add({{s.vblk.data(), (int)s.vids.size(), s.vq4k}}, D);
    mm->commit();
}

void drafter::reset() {
    p_->filled = p_->base = 0;
    if (p_->be) p_->be->attn_reset();   // drafts must not depend on an earlier request's context
}
void drafter::restart(int pos) {
    p_->filled = p_->base = std::max(0, pos);
    if (p_->be) p_->be->attn_reset();
}
int drafter::context_length() const { return p_->filled; }

// a draft at position >= filled attends to keys from max(base, pos - WIN + 1) on: the last WIN positions are all of it
void drafter::save_context(context& c) const {
    const impl& s = *p_;
    const int KVD = s.KVD;
    c.filled = s.filled;
    c.base = std::max(s.base, s.filled - WIN);
    const size_t n = (size_t)(c.filled - c.base);
    c.kv.resize((size_t)s.NL * 2 * n * KVD);
    float* o = c.kv.data();
    for (int l = 0; l < s.NL; l++)
        for (const std::vector<float>* src : {&s.K[l], &s.V[l]})
            for (int p = c.base; p < c.filled; p++, o += KVD) std::memcpy(o, src->data() + (size_t)(p % CAP) * KVD, KVD * sizeof(float));
}

void drafter::load_context(const context& c) {
    impl& s = *p_;
    const int KVD = s.KVD;
    const size_t n = c.filled >= c.base && c.base >= 0 ? (size_t)(c.filled - c.base) : 0;
    if (n > (size_t)WIN || c.kv.size() != (size_t)s.NL * 2 * n * KVD) throw std::runtime_error("dflash2: misshapen saved context");
    const float* in = c.kv.data();
    for (int l = 0; l < s.NL; l++)
        for (std::vector<float>* dst : {&s.K[l], &s.V[l]})
            for (int p = c.base; p < c.filled; p++, in += KVD) std::memcpy(dst->data() + (size_t)(p % CAP) * KVD, in, KVD * sizeof(float));
    s.base = c.base;
    s.filled = c.filled;
    if (s.be) {
        // the ring as a fresh extend() of these positions leaves it: the V groups of 8 slots encode from these rows
        // and zeros only
        s.be->attn_reset();
        for (int l = 0; l < s.NL; l++)
            for (int p = c.base; p < c.filled; p++)
                s.be->attn_store(l, p, &s.K[l][(size_t)(p % CAP) * KVD], &s.V[l][(size_t)(p % CAP) * KVD]);
        s.be->attn_flush();
    }
}

size_t drafter::context_bytes(int length) const { return (size_t)std::clamp(length, 0, WIN) * p_->NL * 2 * p_->KVD * sizeof(float); }
const drafter::phases&drafter::last_phases() const { return p_->ph; }
const float* drafter::last_hidden() const { return p_->hn.data(); }

void drafter::extend(int pos0, int n, const float* taps) {
    impl& s = *p_;
    const int D = s.D, NL = s.NL, KVD = s.KVD, KVH = s.KVH, HD = s.HD, NTAP = s.NTAP;
    if (pos0 > s.filled || pos0 < s.base) s.base = pos0;   // not contiguous (the taps older than the target's window are gone)
    if (n > CAP - BLOCK) {   // only the window can be attended to
        taps += (size_t)(n - (CAP - BLOCK)) * NTAP * D;
        pos0 += n - (CAP - BLOCK);
        n = CAP - BLOCK;
        s.base = pos0;
    }
    if (s.be) {   // the NPU takes 8 rows at a time
        std::vector<float> th((size_t)8 * D), kv((size_t)8 * NL * 2 * KVD);
        for (int c0 = 0; c0 < n; c0 += 8) {
            const int m = std::min(8, n - c0);
            s.be->run(s.fc_id, taps + (size_t)c0 * NTAP * D, m, th.data(), D);
            for (int t = 0; t < m; t++) rms(th.data() + (size_t)t * D, th.data() + (size_t)t * D, s.hidden_norm.data(), D, s.EPS);
            s.be->run(s.kv_id, th.data(), m, kv.data(), NL * 2 * KVD);
            for (int l = 0; l < NL; l++)
                for (int t = 0; t < m; t++) {
                    const int pos = pos0 + c0 + t;
                    float* k = kv.data() + (size_t)t * NL * 2 * KVD + (size_t)l * 2 * KVD;
                    for (int h = 0; h < KVH; h++) rms(k + h * HD, k + h * HD, s.L[l].k_norm.data(), HD, s.EPS);
                    s.rope(k, KVH, pos);
                    std::memcpy(&s.K[l][(size_t)(pos % CAP) * KVD], k, KVD * sizeof(float));
                    std::memcpy(&s.V[l][(size_t)(pos % CAP) * KVD], k + KVD, KVD * sizeof(float));
                    s.be->attn_store(l, pos, k, k + KVD);
                }
        }
        s.be->attn_flush();
        s.filled = pos0 + n;
        return;
    }
    const int CH = 256;
    std::vector<float> th((size_t)CH * D), kb((size_t)CH * KVD), vb((size_t)CH * KVD);
    for (int c0 = 0; c0 < n; c0 += CH) {
        const int m = std::min(CH, n - c0);
        mm(s.fc, taps + (size_t)c0 * NTAP * D, m, th.data(), D);
        for (int t = 0; t < m; t++) rms(th.data() + (size_t)t * D, th.data() + (size_t)t * D, s.hidden_norm.data(), D, s.EPS);
        for (int l = 0; l < NL; l++) {
            const layer& y = s.L[l];
            mm(y.k, th.data(), m, kb.data(), KVD);
            mm(y.v, th.data(), m, vb.data(), KVD);
            for (int t = 0; t < m; t++) {
                const int pos = pos0 + c0 + t;
                float* k = kb.data() + (size_t)t * KVD;
                for (int h = 0; h < KVH; h++) rms(k + h * HD, k + h * HD, y.k_norm.data(), HD, s.EPS);
                s.rope(k, KVH, pos);
                std::memcpy(&s.K[l][(size_t)(pos % CAP) * KVD], k, KVD * sizeof(float));
                std::memcpy(&s.V[l][(size_t)(pos % CAP) * KVD], vb.data() + (size_t)t * KVD, KVD * sizeof(float));
            }
        }
    }
    s.filled = pos0 + n;
}

bool drafter::prime_weights(const uint8_t** fc, std::vector<const uint8_t*>* kv) const {
    const impl& s = *p_;
    if (!s.fc.q4k) return false;
    kv->clear();
    for (const layer& y : s.L) {
        if (!y.k.q4k || !y.v.q4k) return false;
        kv->push_back(y.k.data);
        kv->push_back(y.v.data);
    }
    *fc = s.fc.data;
    return true;
}

const float* drafter::ctx_row(int layer, int pos, bool v) const {
    return &(v ? p_->V : p_->K)[layer][(size_t)(pos % CAP) * p_->KVD];
}

void drafter::hidden_norm(float* x, int n) const {
    const int D = p_->D;
    for (int t = 0; t < n; t++) rms(x + (size_t)t * D, x + (size_t)t * D, p_->hidden_norm.data(), D, p_->EPS);
}

void drafter::extend_kv(int pos0, int n, const std::function<const uint16_t*(int t)>& row) {
    impl& s = *p_;
    const int NL = s.NL, KVD = s.KVD, KVH = s.KVH, HD = s.HD;
    const float THETA = s.THETA;
    if (pos0 > s.filled || pos0 < s.base) s.base = pos0;
    if (n > CAP - BLOCK) {
        const int skip = n - (CAP - BLOCK);
        const auto r0 = row;
        extend_kv(pos0 + skip, n - skip, [&](int t) { return r0(t + skip); });
        return;
    }
    // k_norm and rope per position (each with its own angles: rope()'s cache is not for threads), into the ring
#pragma omp parallel num_threads(OMP_T)
    {
        std::vector<float> cs(HD), k(KVD);
#pragma omp for schedule(static)
        for (int t = 0; t < n; t++) {
            const int pos = pos0 + t;
            for (int i = 0; i < HD / 2; i++) {
                const double ang = (double)pos * std::pow((double)THETA, -2.0 * i / HD);
                cs[i] = (float)std::cos(ang);
                cs[HD / 2 + i] = (float)std::sin(ang);
            }
            const u16* r = row(t);
            for (int l = 0; l < NL; l++) {
                const u16* kr = r + (size_t)l * 2 * KVD;
                for (int i = 0; i < KVD; i++) k[i] = bf2f(kr[i]);
                for (int h = 0; h < KVH; h++) {
                    float* v = k.data() + h * HD;
                    rms(v, v, s.L[l].k_norm.data(), HD, s.EPS);
                    for (int i = 0; i < HD / 2; i++) {
                        const float c = cs[i], sn = cs[HD / 2 + i], a = v[i], b = v[i + HD / 2];
                        v[i] = a * c - b * sn;
                        v[i + HD / 2] = b * c + a * sn;
                    }
                }
                std::memcpy(&s.K[l][(size_t)(pos % CAP) * KVD], k.data(), KVD * sizeof(float));
                float* vd = &s.V[l][(size_t)(pos % CAP) * KVD];
                for (int i = 0; i < KVD; i++) vd[i] = bf2f(kr[KVD + i]);
            }
        }
    }
    if (s.be) {
        // the device ring: a layer's slots are its own (one thread per layer)
#pragma omp parallel for num_threads(NL) schedule(static, 1)
        for (int l = 0; l < NL; l++)
            for (int t = 0; t < n; t++) {
                const int pos = pos0 + t;
                s.be->attn_store(l, pos, &s.K[l][(size_t)(pos % CAP) * KVD], &s.V[l][(size_t)(pos % CAP) * KVD]);
            }
        s.be->attn_flush();
    }
    s.filled = pos0 + n;
}

void drafter::draft(int a, int anchor, const float* anchor_emb, const float* mask_emb, const lm_head_fn& lm, int* out) {
    impl& s = *p_;
    if (a != s.filled) throw std::runtime_error("dflash2: draft() position is not the context length");
    // the selector's predecessor codebook has VPAD rows: an anchor past them (an engine pad id) is not a token
    if (!s.plain && (anchor < 0 || anchor >= VPAD)) throw std::runtime_error("dflash2: draft() anchor id out of the vocabulary");
    constexpr int T = BLOCK;
    const int D = s.D, NL = s.NL, H = s.H, KVH = s.KVH, HD = s.HD, QD = s.QD, KVD = s.KVD, FF = s.FF, NG = s.NG, KP = s.KP;
    const float ATTN_SCALE = s.ATTN_SCALE;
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
    std::vector<float> sc, qkv, gu;
    std::vector<float> d0((size_t)T * 2 * NG), d1((size_t)T * 2 * NG), cm((size_t)T * H), cl((size_t)T * H);
    if (s.be) {
        qkv.resize((size_t)T * (QD + 2 * KVD));
        gu.resize((size_t)T * 2 * FF);
    }
    for (int l = 0; l < NL; l++) {
        const layer& L = s.L[l];
        // ---- attention
        for (int t = 0; t < T; t++) rms(&x[(size_t)t * D], &h[(size_t)t * D], L.in_norm.data(), D, s.EPS);
        auto t0 = now();
        // the projections' input: the input conv's output, or (plain) the normed rows themselves
        const float* xin = s.plain ? x.data() : xc.data();
        if (!s.plain) {
            if (s.be) s.be->run(s.bid[l].adyn, x.data(), T, dyn.data(), KP);
            else
                for (int t = 0; t < T; t++)
                    for (int j = 0; j < KP; j++) dyn[(size_t)t * KP + j] = dot(&x[(size_t)t * D], &L.a_kp[(size_t)j * D], D);
            add(s.ph.dyn, t0);
            // dyn row: [s 2][o 2][NG]; s = 0: input conv, 1: output conv. conv() wants [T][2 o][NG] per s
            for (int t = 0; t < T; t++) {
                std::memcpy(&d0[(size_t)t * 2 * NG], &dyn[(size_t)t * KP], 2 * NG * sizeof(float));
                std::memcpy(&d1[(size_t)t * 2 * NG], &dyn[(size_t)t * KP + 2 * NG], 2 * NG * sizeof(float));
            }
            s.conv(x.data(), d0.data(), L.a_base.data(), T, xc.data());
        }
        if (s.be) {
            TM(s.be->run(s.bid[l].qkv, xin, T, qkv.data(), QD + 2 * KVD));
            for (int t = 0; t < T; t++) {
                std::memcpy(&q[(size_t)t * QD], &qkv[(size_t)t * (QD + 2 * KVD)], QD * 4);
                std::memcpy(&kn[(size_t)t * KVD], &qkv[(size_t)t * (QD + 2 * KVD) + QD], KVD * 4);
                std::memcpy(&vn[(size_t)t * KVD], &qkv[(size_t)t * (QD + 2 * KVD) + QD + KVD], KVD * 4);
            }
        } else {
            TM(mm(L.q, xin, T, q.data(), QD));
            TM(mm(L.k, xin, T, kn.data(), KVD));
            TM(mm(L.v, xin, T, vn.data(), KVD));
        }
        const auto t_attn = now();
        for (int t = 0; t < T; t++) {
            float* qt = &q[(size_t)t * QD];
            for (int hh = 0; hh < H; hh++) rms(qt + hh * HD, qt + hh * HD, L.q_norm.data(), HD, s.EPS);
            s.rope(qt, H, a + t);
            float* kt = &kn[(size_t)t * KVD];
            for (int hh = 0; hh < KVH; hh++) rms(kt + hh * HD, kt + hh * HD, L.k_norm.data(), HD, s.EPS);
            s.rope(kt, KVH, a + t);
        }
        if (s.be && s.be->has_attention()) {
            // context on the NPU (partial softmax: m, l, O), the block's own 8 keys here
            const float QS = ATTN_SCALE * 1.4426950408889634f;
            std::fill(cm.begin(), cm.end(), 0.0f);
            std::fill(cl.begin(), cl.end(), 0.0f);
            s.be->attn_ctx(l, q.data(), T, QS, a, s.base, cm.data(), cl.data(), o.data());
            for (int th = 0; th < T * H; th++) {
                    const int t = th / H, hh = th % H;
                    const int kv = hh / (H / KVH);
                    const float* qh = &q[(size_t)t * QD + hh * HD];
                    float sj[T], M = cm[(size_t)t * H + hh];
                    for (int j = 0; j < T; j++) {
                        sj[j] = QS * dot(qh, &kn[(size_t)j * KVD + kv * HD], HD);
                        M = std::max(M, sj[j]);
                    }
                    const float wc = cl[(size_t)t * H + hh] > 0 ? std::exp2(cm[(size_t)t * H + hh] - M) : 0.0f;
                    float sum = wc * cl[(size_t)t * H + hh];
                    float* oh = &o[(size_t)t * QD + hh * HD];
                    for (int c = 0; c < HD; c++) oh[c] *= wc;
                    for (int j = 0; j < T; j++) {
                        const float w = std::exp2(sj[j] - M);
                        sum += w;
                        const float* vv = &vn[(size_t)j * KVD + kv * HD];
                        for (int c = 0; c < HD; c++) oh[c] += w * vv[c];
                    }
                    for (int c = 0; c < HD; c++) oh[c] /= sum;
                }
        } else
        for (int t = 0; t < T; t++) {
            const int qpos = a + t;
            const int first = std::max(s.base, qpos - WIN + 1);   // visible ctx keys: [first, a)
            const int nctx = std::max(0, a - first);
#pragma omp parallel for num_threads(OMP_T) schedule(static) firstprivate(sc)
            for (int hh = 0; hh < H; hh++) {
                const int kv = hh / (H / KVH);
                sc.assign((size_t)nctx + T, 0.0f);
                const float* qh = &q[(size_t)t * QD + hh * HD];
                for (int i = 0; i < nctx; i++)
                    sc[i] = ATTN_SCALE * dot(qh, &s.K[l][(size_t)((first + i) % CAP) * KVD + kv * HD], HD);
                for (int j = 0; j < T; j++) sc[nctx + j] = ATTN_SCALE * dot(qh, &kn[(size_t)j * KVD + kv * HD], HD);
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
        }
        add(s.ph.attn, t_attn);
        if (s.be) TM(s.be->run(s.bid[l].o, o.data(), T, y.data(), D));
        else TM(mm(L.o, o.data(), T, y.data(), D));
        const float* yo = y.data();   // the residual branch: the output conv's output, or (plain) the projection's
        if (!s.plain) {
            s.conv(y.data(), d1.data(), L.a_base.data() + 2 * D, T, xc.data());
            yo = xc.data();
        }
        for (size_t i = 0; i < (size_t)T * D; i++) h[i] += yo[i];
        // ---- MLP
        for (int t = 0; t < T; t++) rms(&x[(size_t)t * D], &h[(size_t)t * D], L.post_norm.data(), D, s.EPS);
        if (!s.plain) {
            t0 = now();
            if (s.be) s.be->run(s.bid[l].mdyn, x.data(), T, dyn.data(), KP);
            else
                for (int t = 0; t < T; t++)
                    for (int j = 0; j < KP; j++) dyn[(size_t)t * KP + j] = dot(&x[(size_t)t * D], &L.m_kp[(size_t)j * D], D);
            add(s.ph.dyn, t0);
            for (int t = 0; t < T; t++) {
                std::memcpy(&d0[(size_t)t * 2 * NG], &dyn[(size_t)t * KP], 2 * NG * sizeof(float));
                std::memcpy(&d1[(size_t)t * 2 * NG], &dyn[(size_t)t * KP + 2 * NG], 2 * NG * sizeof(float));
            }
            s.conv(x.data(), d0.data(), L.m_base.data(), T, xc.data());
        }
        // silu(g) * u into g; the NPU's gu rows are [g FF][u FF] per token, read in place
        const float* gp = g.data();
        const float* up = u.data();
        size_t ld = FF;
        if (s.be) {
            TM(s.be->run(s.bid[l].gu, xin, T, gu.data(), 2 * FF));
            gp = gu.data();
            up = gu.data() + FF;
            ld = 2 * FF;
        } else {
            TM(mm(L.gate, xin, T, g.data(), FF));
            TM(mm(L.up, xin, T, u.data(), FF));
        }
        for (int t = 0; t < T; t++) {
            const float* gt = gp + (size_t)t * ld;
            const float* ut = up + (size_t)t * ld;
            float* o = &g[(size_t)t * FF];
            // silu: exp(-g) overflows below g = -88, and -ffast-math makes g / inf a NaN there; the clamp keeps silu = -0 exactly
            for (int i = 0; i < FF; i += 16) {
                const __m512 gv = _mm512_loadu_ps(gt + i);
                const __m512 e = exp16(_mm512_min_ps(_mm512_sub_ps(_mm512_setzero_ps(), gv), _mm512_set1_ps(80.0f)));
                _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_div_ps(gv, _mm512_add_ps(_mm512_set1_ps(1.0f), e)), _mm512_loadu_ps(ut + i)));
            }
        }
        if (s.be) TM(s.be->run(s.bid[l].down, g.data(), T, y.data(), D));
        else TM(mm(L.down, g.data(), T, y.data(), D));
        yo = y.data();
        if (!s.plain) {
            s.conv(y.data(), d1.data(), L.m_base.data() + 2 * D, T, xc.data());
            yo = xc.data();
        }
        for (size_t i = 0; i < (size_t)T * D; i++) h[i] += yo[i];
    }
    s.ph.elem = std::chrono::duration<double>(clk::now() - t_start).count() - s.ph.mm - s.ph.dyn - s.ph.attn;
    const auto t_sel = now();
    for (int t = 0; t < T; t++) rms(&s.hn[(size_t)t * D], &h[(size_t)t * D], s.norm.data(), D, s.EPS);
    if (s.plain) {   // the head's argmax of rows 1..7 (the lowest id on a tie)
        const int NV = s.vids.empty() ? VOCAB : (int)s.vids.size();
        std::vector<float> logits((size_t)NDRAFT * NV);
        const auto t_lm = now();
        if (s.vids.empty()) lm(&s.hn[D], NDRAFT, logits.data());
        else if (s.be && s.v_id >= 0) s.be->run(s.v_id, &s.hn[D], NDRAFT, logits.data(), NV);
        else mm(bmat{NV, D, s.vblk.data(), s.vq4k}, &s.hn[D], NDRAFT, logits.data(), NV);
        add(s.ph.lm, t_lm);
        for (int j = 0; j < NDRAFT; j++) {
            const float* lg = &logits[(size_t)j * NV];
            const int b = (int)(std::max_element(lg, lg + NV) - lg);
            out[j] = s.vids.empty() ? b : s.vids[b];
        }
        s.ph.sel = std::chrono::duration<double>(clk::now() - t_sel).count() - s.ph.lm;
        return;
    }

    // ---- candidate selector: raw target logits of rows 1..7, top 16, then the predecessor x successor correction
    std::vector<float> proj((size_t)T * RANK);   // row 0 (the anchor) is not drafted
#pragma omp parallel for num_threads(OMP_T) schedule(static)
    for (int i = 0; i < NDRAFT * RANK; i++) {
        const int t = 1 + i / RANK, r = i % RANK;
        proj[(size_t)t * RANK + r] = dot(&s.hn[(size_t)t * D], &s.sel_proj[(size_t)r * D], D);
    }
    const int NV = s.vids.empty() ? VOCAB : (int)s.vids.size();
    std::vector<float> logits((size_t)NDRAFT * NV);
    const auto t_lm = now();
    if (s.vids.empty()) lm(&s.hn[D], NDRAFT, logits.data());
    else if (s.be && s.v_id >= 0) s.be->run(s.v_id, &s.hn[D], NDRAFT, logits.data(), NV);
    else mm(bmat{NV, D, s.vblk.data(), s.vq4k}, &s.hn[D], NDRAFT, logits.data(), NV);
    add(s.ph.lm, t_lm);
    // top 16 of every row (rows in parallel; the minimum is tracked, so a scan step is one compare)
    int cid[NDRAFT][TOPK];
    float cval[NDRAFT][TOPK];
#pragma omp parallel for num_threads(OMP_T) schedule(static, 1)
    for (int j = 1; j < T; j++) {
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
        if (!s.vids.empty())
            for (int i = 0; i < TOPK; i++) ids[i] = s.vids[ids[i]];
    }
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

}  // namespace muse_dflash2
