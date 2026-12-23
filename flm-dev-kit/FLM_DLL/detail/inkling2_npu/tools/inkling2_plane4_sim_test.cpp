// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tools/inkling2_plane4_sim_test.cpp
/// \brief Standalone numerical simulator for Inkling2 attention on the
///        head_dim=128, kv_heads=8 (GQA 3:1) plane4 "128x8" geometry.
///
/// The simulator models the full proposed plane4 attention pipeline:
///   raw K/V stream -> conv_head (dynamic taps on global layers) -> K l2-clip /
///   V RMS-norm -> bf16 -> pack_row4 into plane4 (16-key groups, 4 columns,
///   4-byte RMS slots, no RoPE) -> register dequant of K codes -> Q forward
///   WHT -> Q.K * key_rms / sqrt(DH) + rel_bias[1024][16] + sink -> softmax
///   (sink is an extra zero-value entry) -> P * value_rms * V centroids ->
///   O inverse WHT * sigmoid(gate).
///
/// It compares the simulated output against bf16 attention (the same
/// bf16-rounded inputs, reference dot/softmax in double) and reports Cosine
/// similarity, SNR (dB), Relative L2 and MaxAbs error. It also exercises:
///   - global attention with dynamic conv_head before quantization;
///   - SWA ring 1024 and ring 2048 (SWA_RING = SWA + SUB);
///   - a partial final 16-key group (MAX_L aligned to 16, unused rows are
///     sentinel bytes and must not contribute to attention).
///
/// Build (from flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/):
///   g++ -O2 -std=c++20 -I../../../include inkling2_plane4_sim_test.cpp
///       -o /tmp/opencode/inkling2_plane4_sim_test

#include "tq4/tq4_plane4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using flm::tq4::plane4_layout;

constexpr int DH = 128;          // Inkling2 head_dim
constexpr int NH = 24;           // query heads
constexpr int NKV = 8;           // kv heads, GQA 3:1
constexpr int GQA = NH / NKV;    // 3 query heads per kv head
constexpr int NREL = 16;         // relative features per head
constexpr int REL_EXT = 1024;    // rel_bias rows
constexpr int SWA = 1024;        // sliding window (pq - pk < SWA)
constexpr float INV_SQRT_DH = 1.0f / 11.313708498984761f;  // 1/sqrt(128)
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr float EPS = 1e-6f;
constexpr uint32_t SEED = flm::tq4::SEED;

using Layout = plane4_layout<DH, NKV>;
static_assert(Layout::NUM_COLS == 4, "128x8 must have 4 packed columns");
static_assert(Layout::CHUNK_BYTES == 2176, "128x8 chunk must be 2048 + 128 B");
static_assert(Layout::GROUP_BYTES == 8704, "128x8 group must be 4 * 2176 B");
static_assert(Layout::KEY_BYTES == 544, "128x8 key must be 544 B/plane");
static_assert(Layout::LAYER_KEY_BYTES == 1088, "128x8 key must be 1088 B K+V");

inline uint16_t f2bf16(float f) { return flm::tq4::float_to_bf16_bits(f); }
inline float bf16f(uint16_t b) { return flm::tq4::bf16_bits_to_float(b); }
inline float round_bf16(float f) { return bf16f(f2bf16(f)); }

// The bf16-exact Lloyd-Max centroids as the kernel LUT would return them.
const float* centroid_table() {
    static float cb[16];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 16; ++i)
            cb[i] = bf16f(f2bf16(flm::tq4::CB[i]));
        init = true;
    }
    return cb;
}

inline float centroid(uint8_t byte, int dim) {
    const int code = (byte >> (4 * (dim & 1))) & 0xF;
    return centroid_table()[code];
}

// ---- biased-RNG helpers ----------------------------------------------------

struct rng_t {
    std::mt19937_64 g;
    explicit rng_t(uint64_t seed) : g(seed) {}
    float normal(float sigma = 1.0f) {
        std::normal_distribution<float> d(0.0f, sigma);
        return d(g);
    }
};

// ---- Inkling2 preparation helpers (match inkling2_host.cpp / glue.hpp) ----

void l2_clip(float* x, int n, float thr) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float norm = (float)std::sqrt(ss) + 1e-6f;
    const float f = std::min(std::max(thr / norm, 0.0f), 1.0f);
    for (int i = 0; i < n; ++i) x[i] *= f;
}

void rms_norm(float* x, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float)(ss / n) + EPS);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

void conv_head(float* out, const float* x0, const float* x1, const float* x2,
               const float* x3, const float* w, const float* dyn, float inv) {
    const float* const xs[4] = {x0, x1, x2, x3};
    for (int c = 0; c < DH; ++c) {
        double acc = x3[c];
        for (int k = 0; k < 4; ++k)
            acc += ((double)w[k * DH + c] + (double)dyn[3 - k]) * xs[k][c];
        out[c] = (float)(acc * inv);
    }
}

// ---- Test input bundle -----------------------------------------------------

struct inputs {
    int N = 0;          // key positions [0, N)
    int T = 0;          // query positions [N - T, N)
    int window = 0;     // 0 = global, else SWA distance window (pq - pk < window)
    int ring = 0;       // 0 = no ring, else ring rows
    int layout_rows = 0;  // plane4 MAX_L (multiple of 16)
    bool global_layer = false;

    // prepared bf16-rounded activations in float form (same for sim and ref)
    std::vector<float> q;         // [T][NH][DH]
    std::vector<float> r;         // [T][NH][NREL]
    std::vector<float> sinks;     // [T][NH]
    std::vector<float> gate;      // [T][NH][DH]
    std::vector<float> rel_bias;  // [REL_EXT][NREL]
    std::vector<float> krows;     // [N][NKV][DH], conv+clip, bf16 rounded
    std::vector<float> vrows;     // [N][NKV][DH], conv+norm, bf16 rounded

    const float* k_at(int pos, int kv) const {
        return &krows[((size_t)pos * NKV + kv) * DH];
    }
    const float* v_at(int pos, int kv) const {
        return &vrows[((size_t)pos * NKV + kv) * DH];
    }
};

inputs make_inputs(uint64_t seed, int N, int T, int window, int ring,
                   bool global_layer, int layout_rows) {
    rng_t rg(seed);
    inputs in;
    in.N = N;
    in.T = T;
    in.window = window;
    in.ring = ring;
    in.layout_rows = layout_rows;
    in.global_layer = global_layer;

    in.rel_bias.resize((size_t)REL_EXT * NREL);
    for (auto& v : in.rel_bias) v = round_bf16(rg.normal(0.08f));

    std::vector<float> q_clip((size_t)NH * DH), rel_clip((size_t)NH * NREL);
    for (auto& v : q_clip) v = 0.5f + 0.5f * std::fabs(rg.normal(0.3f));
    for (auto& v : rel_clip) v = 0.5f + 0.5f * std::fabs(rg.normal(0.3f));

    in.q.resize((size_t)T * NH * DH);
    in.r.resize((size_t)T * NH * NREL);
    in.sinks.resize((size_t)T * NH);
    in.gate.resize((size_t)T * NH * DH);

    for (int t = 0; t < T; ++t) {
        const int pq = N - T + t;
        const float tau = global_layer
                              ? 1.0f + 0.1f * std::log(std::max(1.0f, (float)(pq + 1) / 8192.0f))
                              : 1.0f;
        for (int h = 0; h < NH; ++h) {
            float* q = &in.q[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c)
                q[c] = rg.normal(1.0f) * q_clip[(size_t)h * DH + c];
            l2_clip(q, DH, QK_CLIP);
            for (int c = 0; c < DH; ++c) q[c] = round_bf16(q[c] * tau);

            float* r = &in.r[((size_t)t * NH + h) * NREL];
            for (int c = 0; c < NREL; ++c)
                r[c] = rg.normal(1.0f) * rel_clip[(size_t)h * NREL + c];
            l2_clip(r, NREL, REL_CLIP);
            for (int c = 0; c < NREL; ++c) r[c] = round_bf16(r[c] * tau);

            in.sinks[(size_t)t * NH + h] = rg.normal(1.0f) * 1.5f;

            float* g = &in.gate[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c) g[c] = round_bf16(rg.normal(1.0f));
        }
    }

    // Raw K/V stream for every position, then Inkling2 conv_head + clip/norm.
    std::vector<float> raw_k((size_t)N * NKV * DH);
    std::vector<float> raw_v((size_t)N * NKV * DH);
    for (auto& v : raw_k) v = rg.normal(1.3f);
    for (auto& v : raw_v) v = rg.normal(1.1f);

    // Static taps w[head][4][DH], and (global) dynamic taps [N][head][4].
    std::vector<float> k_taps((size_t)NKV * 4 * DH);
    std::vector<float> v_taps((size_t)NKV * 4 * DH);
    const float tap_scale = 1.0f / std::sqrt(5.0f);
    for (auto& v : k_taps) v = rg.normal(tap_scale);
    for (auto& v : v_taps) v = rg.normal(tap_scale);
    std::vector<float> k_dyn, v_dyn;
    if (global_layer) {
        k_dyn.resize((size_t)N * NKV * 4);
        v_dyn.resize((size_t)N * NKV * 4);
        for (auto& v : k_dyn) v = rg.normal(0.25f);
        for (auto& v : v_dyn) v = rg.normal(0.25f);
    }

    in.krows.assign((size_t)N * NKV * DH, 0.0f);
    in.vrows.assign((size_t)N * NKV * DH, 0.0f);
    const float inv = global_layer ? (1.0f / 3.0f) : 0.4472135954999579f;
    const std::vector<float> zeros((size_t)NKV * DH, 0.0f);
    for (int p = 0; p < N; ++p) {
        const float* raw_p[4];
        for (int k = 0; k < 4; ++k) {
            const int pp = p - 3 + k;  // k=0 oldest, k=3 current
            raw_p[k] = pp >= 0 ? &raw_k[((size_t)pp * NKV) * DH] : zeros.data();
        }
        const float* rawp_v[4];
        for (int k = 0; k < 4; ++k) {
            const int pp = p - 3 + k;
            rawp_v[k] = pp >= 0 ? &raw_v[((size_t)pp * NKV) * DH] : zeros.data();
        }
        for (int kv = 0; kv < NKV; ++kv) {
            float* ko = &in.krows[((size_t)p * NKV + kv) * DH];
            float* vo = &in.vrows[((size_t)p * NKV + kv) * DH];
            const float* xk[4] = {raw_p[0] + kv * DH, raw_p[1] + kv * DH,
                                  raw_p[2] + kv * DH, raw_p[3] + kv * DH};
            const float* xv[4] = {rawp_v[0] + kv * DH, rawp_v[1] + kv * DH,
                                  rawp_v[2] + kv * DH, rawp_v[3] + kv * DH};
            const float* dyn_k = global_layer
                                     ? &k_dyn[((size_t)p * NKV + kv) * 4]
                                     : zeros.data();
            const float* dyn_v = global_layer
                                     ? &v_dyn[((size_t)p * NKV + kv) * 4]
                                     : zeros.data();
            conv_head(ko, xk[0], xk[1], xk[2], xk[3],
                      &k_taps[(size_t)kv * 4 * DH], dyn_k, inv);
            conv_head(vo, xv[0], xv[1], xv[2], xv[3],
                      &v_taps[(size_t)kv * 4 * DH], dyn_v, inv);
            l2_clip(ko, DH, QK_CLIP);
            rms_norm(vo, DH);
            for (int c = 0; c < DH; ++c) {
                ko[c] = round_bf16(ko[c]);
                vo[c] = round_bf16(vo[c]);
            }
        }
    }
    return in;
}

// ---- Reference bf16 attention ---------------------------------------------

// Valid keys for query position pq: k in [lo, hi] (causal, SWA window).
inline void key_range(const inputs& in, int pq, int& lo, int& hi) {
    hi = pq;
    lo = in.window > 0 ? std::max(0, pq - in.window + 1) : 0;
}

std::vector<float> reference_attention(const inputs& in) {
    std::vector<float> out((size_t)in.T * NH * DH, 0.0f);
    std::vector<double> tab(REL_EXT);
    for (int t = 0; t < in.T; ++t) {
        const int pq = in.N - in.T + t;
        int lo, hi;
        key_range(in, pq, lo, hi);
        for (int h = 0; h < NH; ++h) {
            const int g = h / GQA;
            const float* r = &in.r[((size_t)t * NH + h) * NREL];
            for (int d = 0; d < REL_EXT; ++d) {
                double a = 0.0;
                for (int j = 0; j < NREL; ++j)
                    a += (double)in.rel_bias[(size_t)d * NREL + j] * r[j];
                tab[d] = a;
            }
            const float* q = &in.q[((size_t)t * NH + h) * DH];
            std::vector<double> s((size_t)(hi - lo + 1));
            double mx = (double)in.sinks[(size_t)t * NH + h];
            for (int k = lo; k <= hi; ++k) {
                const float* kv = in.k_at(k, g);
                double dot = 0.0;
                for (int c = 0; c < DH; ++c) dot += (double)q[c] * kv[c];
                const int dist = pq - k;
                const double bias = dist < REL_EXT ? tab[dist] : 0.0;
                const double sc = dot * INV_SQRT_DH + bias;
                s[(size_t)(k - lo)] = sc;
                mx = std::max(mx, sc);
            }
            double denom = std::exp((double)in.sinks[(size_t)t * NH + h] - mx);
            for (double sc : s) denom += std::exp(sc - mx);
            std::vector<double> acc(DH, 0.0);
            for (int k = lo; k <= hi; ++k) {
                const double pk = std::exp(s[(size_t)(k - lo)] - mx) / denom;
                const float* vv = in.v_at(k, g);
                for (int c = 0; c < DH; ++c) acc[c] += pk * (double)vv[c];
            }
            float* o = &out[((size_t)t * NH + h) * DH];
            const float* gate = &in.gate[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c) {
                const float sig = 1.0f / (1.0f + std::exp(-gate[c]));
                o[c] = (float)(acc[c] * sig);
            }
        }
    }
    return out;
}

// ---- Plane4 pack + register-dequant simulator ------------------------------

struct packed_planes {
    Layout lay;
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
};

packed_planes pack_planes(const inputs& in) {
    packed_planes pp;
    pp.lay = Layout::build((size_t)in.layout_rows);
    // Sentinel: any un-written byte must keep 0xA5 so partial groups and
    // out-of-range rows are clearly detectable.
    pp.k.assign(pp.lay.total, 0xA5);
    pp.v.assign(pp.lay.total, 0xA5);
    const int rows = in.ring > 0 ? in.ring : in.N;
    for (int p = 0; p < in.N; ++p) {
        const int row = in.ring > 0 ? p % in.ring : p;
        if (row >= rows || row >= in.layout_rows) continue;
        for (int kv = 0; kv < NKV; ++kv) {
            const float* ksrc = in.k_at(p, kv);
            const float* vsrc = in.v_at(p, kv);
            uint8_t* kc = pp.lay.k_codes_at(pp.k.data(), row, kv);
            uint8_t* vc = pp.lay.v_codes_at(pp.v.data(), row, kv);
            uint16_t* kr = pp.lay.k_rms_ptr(pp.k.data(), row, kv);
            uint16_t* vr = pp.lay.v_rms_ptr(pp.v.data(), row, kv);
            flm::tq4::pack_row4_scalar<DH>(ksrc, SEED, flm::tq4::CB, kc, kr);
            flm::tq4::pack_row4_scalar<DH>(vsrc, SEED, flm::tq4::CB, vc, vr);
        }
    }
    return pp;
}

// Register-style decode: no bf16 tiled scratch is materialised; each byte's
// two nibbles are looked up in the centroid table and immediately consumed.
inline double dot_q_domain_codes(const float* q_dom, const uint8_t* codes) {
    double acc = 0.0;
    for (int b = 0; b < DH / 2; ++b) {
        const uint8_t byte = codes[b];
        acc += (double)q_dom[2 * b] * centroid_table()[byte & 0xF];
        acc += (double)q_dom[2 * b + 1] * centroid_table()[byte >> 4];
    }
    return acc;
}

inline void accumulate_v_codes(double* acc, double p, const uint8_t* codes) {
    for (int b = 0; b < DH / 2; ++b) {
        const uint8_t byte = codes[b];
        acc[2 * b] += p * centroid_table()[byte & 0xF];
        acc[2 * b + 1] += p * centroid_table()[byte >> 4];
    }
}

std::vector<float> plane4_attention(const inputs& in, packed_planes& pp) {
    std::vector<float> out((size_t)in.T * NH * DH, 0.0f);
    std::vector<double> tab(REL_EXT);
    std::vector<float> q_dom(DH);
    std::vector<double> acc(DH);
    for (int t = 0; t < in.T; ++t) {
        const int pq = in.N - in.T + t;
        int lo, hi;
        key_range(in, pq, lo, hi);
        for (int h = 0; h < NH; ++h) {
            const int g = h / GQA;
            const float* r = &in.r[((size_t)t * NH + h) * NREL];
            for (int d = 0; d < REL_EXT; ++d) {
                double a = 0.0;
                for (int j = 0; j < NREL; ++j)
                    a += (double)in.rel_bias[(size_t)d * NREL + j] * r[j];
                tab[d] = a;
            }
            const float* q = &in.q[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c) q_dom[c] = q[c];
            // Q forward WHT (full-DH codec domain; ROTARY_DIM == 0 -> no RoPE
            // rotation is applied before/after this transform).
            flm::tq4::to_domain(q_dom.data(), DH, SEED);

            const int nk = hi - lo + 1;
            std::vector<double> scores((size_t)nk);
            double mx = (double)in.sinks[(size_t)t * NH + h];
            for (int k = lo; k <= hi; ++k) {
                const int row = in.ring > 0 ? k % in.ring : k;
                const uint8_t* codes = pp.lay.k_codes_at(pp.k.data(), row, g);
                const uint16_t rms_q = *pp.lay.k_rms_ptr(pp.k.data(), row, g);
                const double rms = flm::tq4::q16_to_rms(rms_q);
                const int dist = pq - k;
                const double bias = dist < REL_EXT ? tab[dist] : 0.0;
                const double sc = dot_q_domain_codes(q_dom.data(), codes) * rms *
                                      (double)INV_SQRT_DH + bias;
                scores[(size_t)(k - lo)] = sc;
                mx = std::max(mx, sc);
            }
            double denom = std::exp((double)in.sinks[(size_t)t * NH + h] - mx);
            for (double sc : scores) denom += std::exp(sc - mx);

            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = lo; k <= hi; ++k) {
                const double pk = std::exp(scores[(size_t)(k - lo)] - mx) / denom;
                const int row = in.ring > 0 ? k % in.ring : k;
                const uint8_t* vcodes = pp.lay.v_codes_at(pp.v.data(), row, g);
                const uint16_t vrms_q = *pp.lay.v_rms_ptr(pp.v.data(), row, g);
                const double vrms = flm::tq4::q16_to_rms(vrms_q);
                accumulate_v_codes(acc.data(), pk * vrms, vcodes);
            }
            std::vector<float> o_dom(DH);
            for (int c = 0; c < DH; ++c) o_dom[c] = (float)acc[c];
            // O inverse WHT: WHT, 1/sqrt(DH), signs.
            flm::tq4::from_domain(o_dom.data(), DH, SEED);
            float* o = &out[((size_t)t * NH + h) * DH];
            const float* gate = &in.gate[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c) {
                const float sig = 1.0f / (1.0f + std::exp(-gate[c]));
                o[c] = round_bf16(o_dom[c] * sig);
            }
        }
    }
    return out;
}

// ---- Metrics ---------------------------------------------------------------

struct metrics {
    double cosine = 0.0;
    double snr_db = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

metrics compare(const std::vector<float>& sim, const std::vector<float>& ref) {
    double ss_ref = 0.0, ss_sim = 0.0, dot = 0.0, ss_err = 0.0, mx = 0.0;
    for (size_t i = 0; i < sim.size(); ++i) {
        const double a = sim[i], b = ref[i];
        ss_ref += b * b;
        ss_sim += a * a;
        dot += a * b;
        const double e = a - b;
        ss_err += e * e;
        mx = std::max(mx, std::abs(e));
    }
    metrics m;
    m.cosine = dot / std::sqrt(std::max(1e-300, ss_ref * ss_sim));
    m.snr_db = 10.0 * std::log10(std::max(1e-300, ss_ref) /
                                 std::max(1e-300, ss_err));
    m.rel_l2 = std::sqrt(ss_err / std::max(1e-300, ss_ref));
    m.max_abs = mx;
    return m;
}

int g_failures = 0;

struct case_result {
    std::string name;
    metrics m;
};

case_result run_case(const char* name, uint64_t seed, int N, int T, int window,
                     int ring, bool global_layer, int layout_rows,
                     bool check_partial_sentinel) {
    inputs in = make_inputs(seed, N, T, window, ring, global_layer, layout_rows);
    packed_planes pp = pack_planes(in);
    // Layout sanity: full 128x8 format accounting.
    if (pp.lay.bytes() != (size_t)layout_rows * Layout::LAYER_KEY_BYTES) {
        std::printf("  FAIL %s: plane4 bytes %zu != MAX_L * %zu\n", name,
                    pp.lay.bytes(), Layout::LAYER_KEY_BYTES);
        ++g_failures;
    }
    if (check_partial_sentinel) {
        const int used_rows = ring > 0 ? std::min(ring, N) : N;
        // Rows in the last, partially-used 16-key group must keep the 0xA5
        // sentinel in K and V code/rms regions for all 8 KV heads.
        bool clean = true;
        for (int row = used_rows; row < layout_rows; ++row) {
            for (int kv = 0; kv < NKV; ++kv) {
                const uint8_t* kc = pp.lay.k_codes_at(pp.k.data(), row, kv);
                const uint8_t* vc = pp.lay.v_codes_at(pp.v.data(), row, kv);
                const uint8_t* kr = (const uint8_t*)pp.lay.k_rms_ptr(
                    const_cast<uint8_t*>(pp.k.data()), row, kv);
                const uint8_t* vr = (const uint8_t*)pp.lay.v_rms_ptr(
                    const_cast<uint8_t*>(pp.v.data()), row, kv);
                for (size_t b = 0; b < Layout::CODE_BYTES; ++b)
                    clean &= (kc[b] == 0xA5 && vc[b] == 0xA5);
                for (size_t b = 0; b < 4; ++b)
                    clean &= (kr[b] == 0xA5 && vr[b] == 0xA5);
            }
        }
        if (!clean) {
            std::printf("  FAIL %s: unused rows of partial group were overwritten\n",
                        name);
            ++g_failures;
        }
    }
    std::vector<float> ref = reference_attention(in);
    std::vector<float> sim = plane4_attention(in, pp);
    metrics m = compare(sim, ref);
    std::printf(
        "  %-24s N=%4d T=%d ring=%4d win=%4d  Cos=%.6f  SNR=%6.2f dB  "
        "RelL2=%.5f  MaxAbs=%.5f\n",
        name, N, T, ring, window, m.cosine, m.snr_db, m.rel_l2, m.max_abs);
    const bool ok = std::isfinite(m.cosine) && std::isfinite(m.rel_l2) &&
                    m.cosine > 0.98 && m.rel_l2 < 0.20 && m.max_abs < 0.5;
    if (!ok) {
        std::printf("  FAIL %s: accuracy metrics outside sanity bounds\n", name);
        ++g_failures;
    }
    return {name, m};
}

}  // namespace

int main() {
    std::printf("Inkling2 plane4 128x8 attention simulator (DH=128, NH=24, "
                "NKV=8, GQA 3:1, SWA=1024, REL_EXT=1024)\n");
    std::printf("Geometry: NUM_COLS=%d CHUNK=%zu B GROUP=%zu B KEY=%zu B "
                "LAYER_KEY=%zu B\n\n",
                Layout::NUM_COLS, Layout::CHUNK_BYTES, Layout::GROUP_BYTES,
                Layout::KEY_BYTES, Layout::LAYER_KEY_BYTES);

    std::printf("== Convolution range / global / SWA ring / partial group ==\n");
    // Global layer: dynamic conv_head before quantization, N=512.
    run_case("global_conv_512", 0x1001, 512, 4, 0, 0, true, 512, false);
    // SWA ring 1024 (plain 1024-row ring), N=2304 forces wraparound.
    run_case("swa_ring1024", 0x1002, 2304, 4, SWA, 1024, false, 1024, false);
    // SWA ring 2048 (Inkling2 SWA_RING = SWA + SUB), N=2304 forces wrap.
    run_case("swa_ring2048", 0x1003, 2304, 4, SWA, 2048, false, 2048, false);
    // Partial final 16-key group: N=1003 => 11 keys in last group, MAX_L=1008.
    run_case("partial_group_1003", 0x1004, 1003, 4, 0, 0, false, 1008, true);
    // Small partial group crossing exactly one 16-key boundary (N=17, 1 key).
    run_case("partial_group_17", 0x1005, 17, 1, 0, 0, false, 32, true);
    // Decode-like short SWA without ring wrap (T=1, N=64, 1024 window).
    run_case("swa_short_decode", 0x1006, 64, 1, SWA, 0, false, 64, false);

    if (g_failures) {
        std::printf("\nFAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("\nPASSED: all plane4 128x8 simulation cases\n");
    return 0;
}
