// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tools/inkling2_verify_layer_plane4_m2_test.cpp
/// \brief Autonomous CPU-only M2 test of the Inkling2 plane4 verify layer (no NPU, no XRT).
///
/// Geometry: head_dim 128, 24 query heads, 8 KV heads (GQA 3:1), 16 relative
/// features, 1024 rel-bias rows, 1024-key sliding window.
///
/// The 8-row verify batch is modelled as two 4-row passes (rows P..P+3 and
/// P+4..P+7). Inside a pass the 4 rows share one cache scan: K/V are read once
/// per key and fed to all 4 rows x 3 heads of a KV group. A partner split hr
/// decides who scores a row: rows < hr by the glue's own QK, rows >= hr by the
/// partner's mailbox QK, both with the full bf16 hi+lo Q split and the packed
/// key rms. Softmax (sink first, online max rescale) and PV are shared.
///
/// Also checked: the explicit column-major chunk format, partial final 16-key
/// groups with the 0xA5 sentinel, rel_bias/sink/conv_head/SWA ring wrap, batch
/// starts at 16-key chunk slots 0, 8 and 12, rollback of a rejected or partly
/// committed batch (keep in {0,1,4,8}) over packed 2176-B chunks and ring rows,
/// and the inkling2_caps PLANE4 bit (value 7 has bit 2, value 3 does not).
///
/// Build (from the repository root):
///   g++ -O2 -std=c++20 -Iflm-dev-kit/FLM_DLL/include
///       flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_verify_layer_plane4_m2_test.cpp
///       -o /tmp/opencode/inkling2_verify_layer_plane4_m2_test
/// Exit status: 0 when every gate passes, 1 otherwise.

#include "tq4/tq4_plane4.hpp"

#include "../inkling2_caps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using flm::tq4::plane4_layout;

constexpr int DH = 128;
constexpr int NH = 24;
constexpr int NKV = 8;
constexpr int GQA = NH / NKV;
constexpr int NREL = 16;
constexpr int REL_EXT = 1024;
constexpr int SWA = 1024;
constexpr int NR = 4;  // rows per verify pass
constexpr float INV_SQRT_DH = 1.0f / 11.313708498984761f;
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr float EPS = 1e-6f;
constexpr uint32_t SEED = flm::tq4::SEED;

constexpr double COS_MIN = 0.99;
constexpr double REL_L2_MAX = 0.15;

using Layout = plane4_layout<DH, NKV>;
static_assert(Layout::NUM_COLS == 4, "128x8 must have 4 packed columns");
static_assert(Layout::CHUNK_BYTES == 2176, "128x8 chunk must be 2048 + 128 B");
static_assert(Layout::GROUP_BYTES == 8704, "128x8 group must be 4 * 2176 B");
static_assert(Layout::KEY_BYTES == 544, "128x8 key must be 544 B/plane");
static_assert(Layout::LAYER_KEY_BYTES == 1088, "128x8 key must be 1088 B K+V");

constexpr int KEYS_PER_CHUNK = 16;
constexpr int HEADS_PER_COL = 2;
constexpr size_t CODE_BYTES = DH / 2;
constexpr size_t CHUNK_CODE_BYTES = KEYS_PER_CHUNK * HEADS_PER_COL * CODE_BYTES;
constexpr size_t CHUNK_RMS_BYTES = KEYS_PER_CHUNK * HEADS_PER_COL * 4;
constexpr size_t CHUNK_BYTES = CHUNK_CODE_BYTES + CHUNK_RMS_BYTES;
constexpr size_t GROUP_BYTES = Layout::NUM_COLS * CHUNK_BYTES;
constexpr size_t KEY_BYTES = GROUP_BYTES / KEYS_PER_CHUNK;
constexpr size_t LAYER_KEY_BYTES = 2 * KEY_BYTES;
static_assert(CHUNK_BYTES == Layout::CHUNK_BYTES && GROUP_BYTES == Layout::GROUP_BYTES &&
                  KEY_BYTES == Layout::KEY_BYTES && LAYER_KEY_BYTES == Layout::LAYER_KEY_BYTES,
              "explicit plane geometry disagrees with plane4_layout");

int g_failures = 0;

void fail(const char* what) {
    std::printf("  FAIL: %s\n", what);
    ++g_failures;
}

// ---- bf16 helpers ----------------------------------------------------------

inline uint16_t f2bf16(float f) { return flm::tq4::float_to_bf16_bits(f); }
inline float bf16f(uint16_t b) { return flm::tq4::bf16_bits_to_float(b); }
inline float round_bf16(float f) { return bf16f(f2bf16(f)); }

const float* centroid_table() {
    static float cb[16];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 16; ++i) cb[i] = bf16f(f2bf16(flm::tq4::CB[i]));
        init = true;
    }
    return cb;
}

// ---- deterministic RNG -----------------------------------------------------

struct rng_t {
    std::mt19937_64 g;
    explicit rng_t(uint64_t seed) : g(seed) {}
    float normal(float sigma = 1.0f) {
        std::normal_distribution<float> d(0.0f, sigma);
        return d(g);
    }
    float uniform(float a, float b) {
        std::uniform_real_distribution<float> d(a, b);
        return d(g);
    }
};

// ---- Inkling2 per-key preparation ------------------------------------------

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

// ---- Test inputs -----------------------------------------------------------

struct case_cfg {
    const char* name;
    uint64_t seed;
    int N;
    int T;
    int window;
    int ring;
    int layout_rows;
    bool global;
    bool sentinel;
    bool want_masked;
    int want_start_slot;  // (N - T) % 16, -1 = don't care
};

struct inputs {
    int N = 0, T = 0, window = 0, ring = 0, layout_rows = 0;
    bool global_layer = false;
    std::vector<float> q, r, sinks, gate, rel_bias, krows, vrows;
    const float* k_at(int pos, int kv) const { return &krows[((size_t)pos * NKV + kv) * DH]; }
    const float* v_at(int pos, int kv) const { return &vrows[((size_t)pos * NKV + kv) * DH]; }
};

inputs make_inputs(const case_cfg& c) {
    rng_t rg(c.seed);
    inputs in;
    in.N = c.N;
    in.T = c.T;
    in.window = c.window;
    in.ring = c.ring;
    in.layout_rows = c.layout_rows;
    in.global_layer = c.global;

    in.rel_bias.resize((size_t)REL_EXT * NREL);
    for (auto& v : in.rel_bias) v = round_bf16(rg.normal(0.08f));

    std::vector<float> q_clip((size_t)NH * DH), rel_clip((size_t)NH * NREL);
    for (auto& v : q_clip) v = 0.5f + 0.5f * std::fabs(rg.normal(0.3f));
    for (auto& v : rel_clip) v = 0.5f + 0.5f * std::fabs(rg.normal(0.3f));

    in.q.resize((size_t)c.T * NH * DH);
    in.r.resize((size_t)c.T * NH * NREL);
    in.sinks.resize((size_t)c.T * NH);
    in.gate.resize((size_t)c.T * NH * DH);
    for (int t = 0; t < c.T; ++t) {
        const int pq = c.N - c.T + t;
        const float tau = c.global ? 1.0f + 0.1f * std::log(std::max(1.0f, (float)(pq + 1) / 8192.0f)) : 1.0f;
        for (int h = 0; h < NH; ++h) {
            float* q = &in.q[((size_t)t * NH + h) * DH];
            for (int d = 0; d < DH; ++d) q[d] = rg.normal(1.0f) * q_clip[(size_t)h * DH + d];
            l2_clip(q, DH, QK_CLIP);
            for (int d = 0; d < DH; ++d) q[d] = round_bf16(q[d] * tau);
            float* r = &in.r[((size_t)t * NH + h) * NREL];
            for (int d = 0; d < NREL; ++d) r[d] = rg.normal(1.0f) * rel_clip[(size_t)h * NREL + d];
            l2_clip(r, NREL, REL_CLIP);
            for (int d = 0; d < NREL; ++d) r[d] = round_bf16(r[d] * tau);
            in.sinks[(size_t)t * NH + h] = rg.normal(1.0f) * 1.5f;
            float* g = &in.gate[((size_t)t * NH + h) * DH];
            for (int d = 0; d < DH; ++d) g[d] = round_bf16(rg.normal(1.0f));
        }
    }

    std::vector<float> raw_k((size_t)c.N * NKV * DH), raw_v((size_t)c.N * NKV * DH);
    for (auto& v : raw_k) v = rg.normal(1.3f);
    for (auto& v : raw_v) v = rg.normal(1.1f);
    std::vector<float> k_taps((size_t)NKV * 4 * DH), v_taps((size_t)NKV * 4 * DH);
    const float tap_scale = 1.0f / std::sqrt(5.0f);
    for (auto& v : k_taps) v = rg.normal(tap_scale);
    for (auto& v : v_taps) v = rg.normal(tap_scale);
    std::vector<float> k_dyn, v_dyn;
    if (c.global) {
        k_dyn.resize((size_t)c.N * NKV * 4);
        v_dyn.resize((size_t)c.N * NKV * 4);
        for (auto& v : k_dyn) v = rg.normal(0.25f);
        for (auto& v : v_dyn) v = rg.normal(0.25f);
    }
    in.krows.assign((size_t)c.N * NKV * DH, 0.0f);
    in.vrows.assign((size_t)c.N * NKV * DH, 0.0f);
    const float inv = c.global ? (1.0f / 3.0f) : 0.4472135954999579f;
    const std::vector<float> zeros((size_t)NKV * DH, 0.0f);
    for (int p = 0; p < c.N; ++p) {
        const float* rawp_k[4];
        const float* rawp_v[4];
        for (int k = 0; k < 4; ++k) {
            const int pp = p - 3 + k;
            rawp_k[k] = pp >= 0 ? &raw_k[((size_t)pp * NKV) * DH] : zeros.data();
            rawp_v[k] = pp >= 0 ? &raw_v[((size_t)pp * NKV) * DH] : zeros.data();
        }
        for (int kv = 0; kv < NKV; ++kv) {
            float* ko = &in.krows[((size_t)p * NKV + kv) * DH];
            float* vo = &in.vrows[((size_t)p * NKV + kv) * DH];
            const float* xk[4] = {rawp_k[0] + kv * DH, rawp_k[1] + kv * DH, rawp_k[2] + kv * DH, rawp_k[3] + kv * DH};
            const float* xv[4] = {rawp_v[0] + kv * DH, rawp_v[1] + kv * DH, rawp_v[2] + kv * DH, rawp_v[3] + kv * DH};
            const float* dyn_k = c.global ? &k_dyn[((size_t)p * NKV + kv) * 4] : zeros.data();
            const float* dyn_v = c.global ? &v_dyn[((size_t)p * NKV + kv) * 4] : zeros.data();
            conv_head(ko, xk[0], xk[1], xk[2], xk[3], &k_taps[(size_t)kv * 4 * DH], dyn_k, inv);
            conv_head(vo, xv[0], xv[1], xv[2], xv[3], &v_taps[(size_t)kv * 4 * DH], dyn_v, inv);
            l2_clip(ko, DH, QK_CLIP);
            rms_norm(vo, DH);
            for (int d = 0; d < DH; ++d) {
                ko[d] = round_bf16(ko[d]);
                vo[d] = round_bf16(vo[d]);
            }
        }
    }
    return in;
}

// ---- Explicit column-major 128x8 addressing ---------------------------------

constexpr size_t x_code_off(size_t plane, int t, int h) {
    return plane + (size_t)(t / KEYS_PER_CHUNK) * GROUP_BYTES +
           (size_t)(h / HEADS_PER_COL) * CHUNK_BYTES +
           (size_t)(t % KEYS_PER_CHUNK) * (HEADS_PER_COL * CODE_BYTES) +
           (size_t)(h % HEADS_PER_COL) * CODE_BYTES;
}
constexpr size_t x_rms_off(size_t plane, int t, int h) {
    return plane + (size_t)(t / KEYS_PER_CHUNK) * GROUP_BYTES +
           (size_t)(h / HEADS_PER_COL) * CHUNK_BYTES + CHUNK_CODE_BYTES +
           (size_t)(h % HEADS_PER_COL) * (KEYS_PER_CHUNK * 4) +
           (size_t)(t % KEYS_PER_CHUNK) * 4;
}

void check_layout_offsets(int max_l) {
    const Layout lay = Layout::build((size_t)max_l);
    int bad = 0;
    for (int t = 0; t < max_l; ++t)
        for (int h = 0; h < NKV; ++h) {
            bad += x_code_off(0, t, h) != lay.k_code_at(t, h);
            bad += x_rms_off(0, t, h) != lay.k_rms_at(t, h);
            bad += x_code_off(lay.v_plane, t, h) != lay.v_code_at(t, h);
            bad += x_rms_off(lay.v_plane, t, h) != lay.v_rms_at(t, h);
        }
    if (bad) fail("explicit column-major offsets disagree with plane4_layout");
    if (max_l == 32) {
        const size_t base = GROUP_BYTES + 2 * CHUNK_BYTES;
        if (x_code_off(0, 17, 5) != base + 1 * (HEADS_PER_COL * CODE_BYTES) + 1 * CODE_BYTES)
            fail("code offset is not group + col*2176 + slot*128 + hi*64");
        if (x_rms_off(0, 17, 5) != base + CHUNK_CODE_BYTES + 1 * (KEYS_PER_CHUNK * 4) + 1 * 4)
            fail("rms offset is not chunk + 2048 + hi*64 + slot*4");
    }
}

struct packed_planes {
    Layout lay;
    std::vector<uint8_t> k, v;
};

uint16_t write_row(uint8_t* bo, size_t plane, int t, int h, const float* src) {
    uint8_t codes[CODE_BYTES];
    uint16_t rms = 0;
    flm::tq4::pack_row4_scalar<DH>(src, SEED, flm::tq4::CB, codes, &rms);
    std::memcpy(bo + x_code_off(plane, t, h), codes, CODE_BYTES);
    std::memcpy(bo + x_rms_off(plane, t, h), &rms, sizeof(rms));
    return rms;
}

packed_planes pack_planes(const inputs& in) {
    packed_planes pp;
    pp.lay = Layout::build((size_t)in.layout_rows);
    pp.k.assign(pp.lay.total, 0xA5);
    pp.v.assign(pp.lay.total, 0xA5);
    const int rows = in.ring > 0 ? in.ring : in.N;
    for (int p = 0; p < in.N; ++p) {
        const int row = in.ring > 0 ? p % in.ring : p;
        if (row >= rows || row >= in.layout_rows) continue;
        for (int kv = 0; kv < NKV; ++kv) {
            write_row(pp.k.data(), 0, row, kv, in.k_at(p, kv));
            write_row(pp.v.data(), pp.lay.v_plane, row, kv, in.v_at(p, kv));
        }
    }
    return pp;
}

inline uint16_t read_rms(const uint8_t* bo, size_t plane, int t, int h) {
    uint16_t v = 0;
    std::memcpy(&v, bo + x_rms_off(plane, t, h), sizeof(v));
    return v;
}

// ---- Kernel-like scoring ----------------------------------------------------

// Full bf16 hi+lo Q against the code centroids: the kernel's two bf16 macs.
inline double dot_q_split(const float* qhi, const float* qlo, const uint8_t* codes) {
    const float* cb = centroid_table();
    double acc = 0.0;
    for (int b = 0; b < DH / 2; ++b) {
        const uint8_t byte = codes[b];
        const float c0 = cb[byte & 0xF], c1 = cb[byte >> 4];
        acc += (double)qhi[2 * b] * c0;
        acc += (double)qlo[2 * b] * c0;
        acc += (double)qhi[2 * b + 1] * c1;
        acc += (double)qlo[2 * b + 1] * c1;
    }
    return acc;
}

inline void accumulate_v(double* acc, double p, const uint8_t* codes) {
    const float* cb = centroid_table();
    for (int b = 0; b < DH / 2; ++b) {
        const uint8_t byte = codes[b];
        acc[2 * b] += p * cb[byte & 0xF];
        acc[2 * b + 1] += p * cb[byte >> 4];
    }
}

// The glue's own QK path.
inline double glue_qk(const float* qhi, const float* qlo, const uint8_t* codes) {
    return dot_q_split(qhi, qlo, codes);
}

// The partner mailbox QK path: the q hi+lo split handed over, same math.
struct mailbox_q {
    float hi[DH];
    float lo[DH];
};

inline void mailbox_fill(mailbox_q& mb, const float* qhi, const float* qlo) {
    std::memcpy(mb.hi, qhi, sizeof(mb.hi));
    std::memcpy(mb.lo, qlo, sizeof(mb.lo));
}

inline double mailbox_qk(const mailbox_q& mb, const uint8_t* codes) {
    return dot_q_split(mb.hi, mb.lo, codes);
}

inline void key_range(const inputs& in, int pq, int& lo, int& hi) {
    hi = pq;
    lo = in.window > 0 ? std::max(0, pq - in.window + 1) : 0;
    if (in.ring > 0) lo = std::max(lo, (in.N - 1) - in.ring + 1);
}

// One 4-row verify pass: K/V read once per key for the 4 rows x 3 heads of a
// KV group; the partner split decides the scoring path per row.
void run_pass4(const inputs& in, const packed_planes& pp, int t0, int hr, std::vector<float>& out) {
    struct state {
        double mx = 0.0, sum = 0.0;
        double acc[DH] = {};
    };
    std::vector<double> tab((size_t)NR * GQA * REL_EXT);
    std::vector<float> qhi((size_t)NR * GQA * DH), qlo((size_t)NR * GQA * DH);
    mailbox_q mb[NR][GQA];
    state st[NR][GQA];
    int lo[NR], hi[NR];

    for (int g = 0; g < NKV; ++g) {
        for (int u = 0; u < NR; ++u) {
            const int t = t0 + u;
            const int pq = in.N - in.T + t;
            key_range(in, pq, lo[u], hi[u]);
            for (int hh = 0; hh < GQA; ++hh) {
                const int h = g * GQA + hh;
                const float* r = &in.r[((size_t)t * NH + h) * NREL];
                double* tb = &tab[((size_t)u * GQA + hh) * REL_EXT];
                for (int d = 0; d < REL_EXT; ++d) {
                    double a = 0.0;
                    for (int j = 0; j < NREL; ++j) a += (double)in.rel_bias[(size_t)d * NREL + j] * r[j];
                    tb[d] = a;
                }
                float* qh = &qhi[((size_t)u * GQA + hh) * DH];
                float* ql = &qlo[((size_t)u * GQA + hh) * DH];
                std::vector<float> q_dom(DH);
                const float* q = &in.q[((size_t)t * NH + h) * DH];
                for (int c = 0; c < DH; ++c) q_dom[c] = q[c];
                flm::tq4::to_domain(q_dom.data(), DH, SEED);
                for (int c = 0; c < DH; ++c) {
                    qh[c] = round_bf16(q_dom[c]);
                    ql[c] = round_bf16(q_dom[c] - qh[c]);
                }
                mailbox_fill(mb[u][hh], qh, ql);
                st[u][hh].mx = in.sinks[(size_t)t * NH + h];
                st[u][hh].sum = 1.0;
                std::fill(std::begin(st[u][hh].acc), std::end(st[u][hh].acc), 0.0);
            }
        }
        // The shared cache scan: one K/V read per key for all 4 rows.
        int kmin = lo[0], kmax = hi[0];
        for (int u = 1; u < NR; ++u) {
            kmin = std::min(kmin, lo[u]);
            kmax = std::max(kmax, hi[u]);
        }
        for (int k = kmin; k <= kmax; ++k) {
            const int row = in.ring > 0 ? k % in.ring : k;
            const uint8_t* kc = pp.k.data() + x_code_off(0, row, g);
            const double rms = flm::tq4::q16_to_rms(read_rms(pp.k.data(), 0, row, g));
            const uint8_t* vc = pp.v.data() + x_code_off(pp.lay.v_plane, row, g);
            const double vrms = flm::tq4::q16_to_rms(read_rms(pp.v.data(), pp.lay.v_plane, row, g));
            for (int u = 0; u < NR; ++u) {
                if (k < lo[u] || k > hi[u]) continue;
                const int t = t0 + u;
                const int pq = in.N - in.T + t;
                const int dist = pq - k;
                for (int hh = 0; hh < GQA; ++hh) {
                    const double bias = dist < REL_EXT ? tab[((size_t)u * GQA + hh) * REL_EXT + dist] : 0.0;
                    const double qk = u < hr ? glue_qk(&qhi[((size_t)u * GQA + hh) * DH], &qlo[((size_t)u * GQA + hh) * DH], kc)
                                            : mailbox_qk(mb[u][hh], kc);
                    const double sc = qk * rms * (double)INV_SQRT_DH + bias;
                    state& s = st[u][hh];
                    if (sc > s.mx) {
                        const double e = std::exp(s.mx - sc);
                        s.sum *= e;
                        for (int c = 0; c < DH; ++c) s.acc[c] *= e;
                        s.mx = sc;
                    }
                    const double p = std::exp(sc - s.mx);
                    s.sum += p;
                    accumulate_v(s.acc, p * vrms, vc);
                }
            }
        }
        for (int u = 0; u < NR; ++u) {
            const int t = t0 + u;
            for (int hh = 0; hh < GQA; ++hh) {
                const int h = g * GQA + hh;
                std::vector<float> o_dom(DH);
                for (int c = 0; c < DH; ++c) o_dom[c] = (float)(st[u][hh].acc[c] / st[u][hh].sum);
                flm::tq4::from_domain(o_dom.data(), DH, SEED);
                float* o = &out[((size_t)t * NH + h) * DH];
                const float* gate = &in.gate[((size_t)t * NH + h) * DH];
                for (int c = 0; c < DH; ++c) {
                    const float sig = 1.0f / (1.0f + std::exp(-gate[c]));
                    o[c] = round_bf16(o_dom[c] * sig);
                }
            }
        }
    }
}

// ---- Reference bf16 attention ----------------------------------------------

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
                for (int j = 0; j < NREL; ++j) a += (double)in.rel_bias[(size_t)d * NREL + j] * r[j];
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
    m.snr_db = 10.0 * std::log10(std::max(1e-300, ss_ref) / std::max(1e-300, ss_err));
    m.rel_l2 = std::sqrt(ss_err / std::max(1e-300, ss_ref));
    m.max_abs = mx;
    return m;
}

void run_case(const case_cfg& c, int hr) {
    inputs in = make_inputs(c);
    packed_planes pp = pack_planes(in);
    if (pp.lay.bytes() != (size_t)c.layout_rows * LAYER_KEY_BYTES)
        fail("plane4 byte count is not MAX_L * 1088");

    if (c.want_start_slot >= 0 && (c.N - c.T) % KEYS_PER_CHUNK != c.want_start_slot)
        fail("case does not start the batch at the requested 16-key chunk slot");

    if (c.sentinel) {
        const int used = c.ring > 0 ? std::min(c.ring, c.N) : c.N;
        int stray = 0;
        for (int row = used; row < c.layout_rows; ++row)
            for (int kv = 0; kv < NKV; ++kv) {
                for (size_t b = 0; b < CODE_BYTES; ++b) {
                    stray += pp.k[x_code_off(0, row, kv) + b] != 0xA5;
                    stray += pp.v[x_code_off(pp.lay.v_plane, row, kv) + b] != 0xA5;
                }
                for (size_t b = 0; b < 4; ++b) {
                    stray += pp.k[x_rms_off(0, row, kv) + b] != 0xA5;
                    stray += pp.v[x_rms_off(pp.lay.v_plane, row, kv) + b] != 0xA5;
                }
            }
        if (stray) fail("unused rows of a partial 16-key group were overwritten");
    }

    if (c.want_masked) {
        int masked = 0;
        for (int t = 0; t < c.T; ++t) {
            int lo, hi;
            key_range(in, c.N - c.T + t, lo, hi);
            for (int k = lo; k <= hi; ++k) masked += (c.N - c.T + t) - k >= REL_EXT;
        }
        if (masked == 0) fail("case was meant to exercise rel_bias masking beyond 1024");
    }

    std::vector<float> sim((size_t)c.T * NH * DH, 0.0f);
    run_pass4(in, pp, 0, hr, sim);
    run_pass4(in, pp, NR, hr, sim);

    // Both scoring paths must agree exactly on the same q split and codes.
    {
        rng_t rg(0x777);
        std::vector<float> qd(DH), qh(DH), ql(DH);
        for (auto& v : qd) v = rg.normal(1.0f);
        flm::tq4::to_domain(qd.data(), DH, SEED);
        for (int d = 0; d < DH; ++d) {
            qh[d] = round_bf16(qd[d]);
            ql[d] = round_bf16(qd[d] - qh[d]);
        }
        uint8_t codes[CODE_BYTES];
        uint16_t rms = 0;
        flm::tq4::pack_row4_scalar<DH>(qd.data(), SEED, flm::tq4::CB, codes, &rms);
        mailbox_q mb;
        mailbox_fill(mb, qh.data(), ql.data());
        if (glue_qk(qh.data(), ql.data(), codes) != mailbox_qk(mb, codes))
            fail("glue and mailbox QK paths disagree");
    }

    const std::vector<float> ref = reference_attention(in);
    const metrics m = compare(sim, ref);
    const bool ok = std::isfinite(m.cosine) && std::isfinite(m.rel_l2) &&
                    m.cosine >= COS_MIN && m.rel_l2 < REL_L2_MAX && m.max_abs < 0.5;
    std::printf("  %-22s hr=%d N=%4d T=%d ring=%4d win=%4d slot=%2d  Cos=%.6f  SNR=%6.2f dB  RelL2=%.5f  MaxAbs=%.5f  %s\n",
                c.name, hr, c.N, c.T, c.ring, c.window, (c.N - c.T) % KEYS_PER_CHUNK,
                m.cosine, m.snr_db, m.rel_l2, m.max_abs, ok ? "PASS" : "FAIL");
    if (!ok) fail("accuracy metrics outside the gate (Cos >= 0.99, RelL2 < 0.15)");
}

// ---- Rollback: snapshot / commit of a packed ring ---------------------------

struct ring_cache {
    Layout lay;
    std::vector<uint8_t> k, v;
    std::vector<int> pos;
};

ring_cache make_ring(int rows) {
    ring_cache rc;
    rc.lay = Layout::build((size_t)rows);
    rc.k.assign(rc.lay.total, 0xA5);
    rc.v.assign(rc.lay.total, 0xA5);
    rc.pos.assign((size_t)rows, -1);
    return rc;
}

// A deterministic synthetic row for a ring slot / position.
void ring_write_row(ring_cache& rc, int slot, int position, rng_t& rg) {
    for (int kv = 0; kv < NKV; ++kv) {
        std::vector<float> k(DH), v(DH);
        for (int d = 0; d < DH; ++d) {
            k[d] = rg.normal(1.0f) + 0.01f * position;
            v[d] = rg.normal(0.7f) - 0.005f * position;
        }
        write_row(rc.k.data(), 0, slot, kv, k.data());
        write_row(rc.v.data(), rc.lay.v_plane, slot, kv, v.data());
    }
    rc.pos[(size_t)slot] = position;
}

// Restore one rejected ring row (all 8 KV heads, K and V: 64 B code + u16 rms).
void restore_row(ring_cache& dst, const ring_cache& snap, int slot) {
    for (int kv = 0; kv < NKV; ++kv) {
        std::memcpy(dst.k.data() + x_code_off(0, slot, kv), snap.k.data() + x_code_off(0, slot, kv), CODE_BYTES);
        std::memcpy(dst.k.data() + x_rms_off(0, slot, kv), snap.k.data() + x_rms_off(0, slot, kv), sizeof(uint16_t));
        std::memcpy(dst.v.data() + x_code_off(dst.lay.v_plane, slot, kv),
                    snap.v.data() + x_code_off(snap.lay.v_plane, slot, kv), CODE_BYTES);
        std::memcpy(dst.v.data() + x_rms_off(dst.lay.v_plane, slot, kv),
                    snap.v.data() + x_rms_off(snap.lay.v_plane, slot, kv), sizeof(uint16_t));
    }
    dst.pos[(size_t)slot] = snap.pos[(size_t)slot];
}

bool row_equal(const ring_cache& a, const ring_cache& b, int slot) {
    for (int kv = 0; kv < NKV; ++kv) {
        if (std::memcmp(a.k.data() + x_code_off(0, slot, kv), b.k.data() + x_code_off(0, slot, kv), CODE_BYTES) != 0) return false;
        if (read_rms(a.k.data(), 0, slot, kv) != read_rms(b.k.data(), 0, slot, kv)) return false;
        if (std::memcmp(a.v.data() + x_code_off(a.lay.v_plane, slot, kv),
                        b.v.data() + x_code_off(b.lay.v_plane, slot, kv), CODE_BYTES) != 0) return false;
        if (read_rms(a.v.data(), a.lay.v_plane, slot, kv) != read_rms(b.v.data(), b.lay.v_plane, slot, kv)) return false;
    }
    return a.pos[(size_t)slot] == b.pos[(size_t)slot];
}

// A deterministic attention output of one ring row, to prove an accepted row's
// state (and therefore its output) is untouched by the rollback.
void row_output(const ring_cache& rc, int slot, rng_t& rg, float* out) {
    std::vector<float> q(DH);
    for (auto& x : q) x = rg.normal(1.0f);
    flm::tq4::to_domain(q.data(), DH, SEED);
    double acc[DH] = {};
    double mx = -1e30, sum = 0.0;
    for (int j = 0; j < 32; ++j) {
        const int s = (slot - j + (int)rc.pos.size()) % (int)rc.pos.size();
        for (int kv = 0; kv < NKV; ++kv) {
            const uint8_t* kc = rc.k.data() + x_code_off(0, s, kv);
            const double rms = flm::tq4::q16_to_rms(read_rms(rc.k.data(), 0, s, kv));
            double dot = 0.0;
            const float* cb = centroid_table();
            for (int b = 0; b < DH / 2; ++b) {
                const uint8_t byte = kc[b];
                dot += (double)q[2 * b] * cb[byte & 0xF];
                dot += (double)q[2 * b + 1] * cb[byte >> 4];
            }
            const double sc = dot * rms * INV_SQRT_DH;
            if (sc > mx) {
                const double e = std::exp(mx - sc);
                sum *= e;
                for (int c = 0; c < DH; ++c) acc[c] *= e;
                mx = sc;
            }
            const double p = std::exp(sc - mx);
            sum += p;
            const uint8_t* vc = rc.v.data() + x_code_off(rc.lay.v_plane, s, kv);
            const double vrms = flm::tq4::q16_to_rms(read_rms(rc.v.data(), rc.lay.v_plane, s, kv));
            accumulate_v(acc, p * vrms, vc);
        }
    }
    for (int c = 0; c < DH; ++c) out[c] = (float)(acc[c] / sum);
}

void rollback_case(int ring_rows, int batch_pos, int keep) {
    rng_t rg(0x3000u + (uint64_t)ring_rows * 131 + (uint64_t)batch_pos * 7 + (uint64_t)keep);
    ring_cache rc = make_ring(ring_rows);
    for (int slot = 0; slot < ring_rows; ++slot) ring_write_row(rc, slot, slot, rg);
    const ring_cache snap = rc;

    for (int j = 0; j < 8; ++j) ring_write_row(rc, (batch_pos + j) % ring_rows, batch_pos + j, rg);
    const ring_cache written = rc;

    std::vector<float> before((size_t)8 * DH);
    for (int j = 0; j < keep; ++j) {
        rng_t rq(0x9000u + (uint64_t)j);
        row_output(written, (batch_pos + j) % ring_rows, rq, &before[(size_t)j * DH]);
    }

    // A reject / partial commit: keep the first `keep` rows, restore the rest.
    for (int j = keep; j < 8; ++j) restore_row(rc, snap, (batch_pos + j) % ring_rows);

    int bad = 0;
    for (int j = 0; j < 8; ++j) {
        const int slot = (batch_pos + j) % ring_rows;
        if (j < keep) bad += !row_equal(rc, written, slot);
        else bad += !row_equal(rc, snap, slot);
    }
    for (int slot = 0; slot < ring_rows; ++slot) {
        bool touched = false;
        for (int j = 0; j < 8; ++j) touched |= ((batch_pos + j) % ring_rows) == slot;
        if (!touched) bad += !row_equal(rc, snap, slot);
    }
    for (int j = 0; j < keep; ++j) {
        rng_t rq(0x9000u + (uint64_t)j);
        std::vector<float> after(DH);
        row_output(rc, (batch_pos + j) % ring_rows, rq, after.data());
        bad += std::memcmp(after.data(), &before[(size_t)j * DH], DH * sizeof(float)) != 0;
    }
    std::printf("  rollback ring=%d P=%d keep=%d: %s\n", ring_rows, batch_pos, keep, bad ? "FAIL" : "PASS");
    if (bad) fail("rollback did not restore exactly the rejected rows / preserve the accepted ones");
}

// ---- Caps ------------------------------------------------------------------

std::vector<uint8_t> axlf_image(const std::string& kv_body) {
    auto wr = [](std::vector<uint8_t>& b, size_t at, uint64_t v, int n) {
        for (int i = 0; i < n; i++) b[at + i] = (uint8_t)(v >> (8 * i));
    };
    const std::string section = "{\"key_values\":[" + kv_body + "]}\n";
    size_t at = inkling2_caps::AX_SECS + inkling2_caps::AX_SECSZ;
    std::vector<uint8_t> b(at, 0);
    std::memcpy(b.data(), "xclbin2\0", 8);
    wr(b, inkling2_caps::AX_NSEC, 1, 4);
    wr(b, inkling2_caps::AX_SECS, inkling2_caps::KIND_KEYVALUE, 4);
    wr(b, inkling2_caps::AX_SECS + 24, b.size(), 8);
    wr(b, inkling2_caps::AX_SECS + 32, section.size(), 8);
    b.insert(b.end(), section.begin(), section.end());
    wr(b, inkling2_caps::AX_LENGTH, b.size(), 8);
    return b;
}

void check_caps() {
    static_assert(inkling2_caps::PLANE4 == 4, "PLANE4 is bit 2");
    static_assert((inkling2_caps::MIX_NU & 1) == 1, "MIX_NU stays bit 0");
    if (!inkling2_caps::has_plane4(7) || inkling2_caps::has_plane4(3))
        fail("caps bit 2 (PLANE4) is not 4: 7 must have it, 3 must not");

    const auto c7 = axlf_image("{\"key\":\"I2V8_CAPS\",\"value\":\"7\"}");
    const auto c3 = axlf_image("{\"key\":\"I2V8_CAPS\",\"value\":\"3\"}");
    const auto none = axlf_image("{\"key\":\"OTHER\",\"value\":\"7\"}");
    const uint32_t v7 = inkling2_caps::parse(c7.data(), c7.size());
    const uint32_t v3 = inkling2_caps::parse(c3.data(), c3.size());
    const uint32_t v0 = inkling2_caps::parse(none.data(), none.size());
    if (v7 != 7 || !inkling2_caps::has_plane4(v7)) fail("synthetic caps 7 did not parse with the PLANE4 bit");
    if (v3 != 3 || inkling2_caps::has_plane4(v3)) fail("synthetic caps 3 wrongly carries the PLANE4 bit");
    if (v0 != 0 || inkling2_caps::has_plane4(v0)) fail("unstamped xclbin did not fail closed to caps 0");
    std::printf("  caps: PLANE4=4, parse(7)=%u with bit2, parse(3)=%u without, unstamped=%u: %s\n", v7, v3, v0,
                g_failures ? "see failures" : "PASS");
}

}  // namespace

int main() {
    std::printf("Inkling2 plane4 128x8 verify-layer M2 test (CPU only)\n");
    std::printf("Geometry: DH=%d NH=%d NKV=%d GQA=%d NREL=%d REL_EXT=%d SWA=%d NR=%d\n",
                DH, NH, NKV, GQA, NREL, REL_EXT, SWA, NR);
    std::printf("Thresholds: Cosine >= %.2f, Rel-L2 < %.2f\n\n", COS_MIN, REL_L2_MAX);

    check_layout_offsets(32);
    check_layout_offsets(1008);
    if (!g_failures) std::printf("Layout offset contract (explicit column-major == plane4_layout): PASS\n");

    std::printf("\n== Verify batch cases (two 4-row passes, shared softmax/PV) ==\n");
    run_case({"verify_global_conv", 0x4001, 512, 8, 0, 0, 512, true, false, false, 8}, 2);
    run_case({"verify_swa_ring2048", 0x4002, 2300, 8, SWA, 2048, 2048, false, false, false, 4}, 2);
    run_case({"verify_swa_ring1024", 0x4003, 2300, 8, SWA, 1024, 1024, false, false, false, 4}, 2);
    run_case({"verify_partial_group", 0x4004, 1003, 8, 0, 0, 1008, false, true, false, 3}, 2);
    // The 8-row batch starts at 16-key chunk slots 0, 8 and 12.
    run_case({"verify_slot0_0", 0x4005, 264, 8, SWA, 0, 272, false, false, false, 0}, 1);
    run_case({"verify_slot0_8", 0x4006, 272, 8, SWA, 0, 272, false, false, false, 8}, 1);
    run_case({"verify_slot0_12", 0x4007, 276, 8, SWA, 0, 288, false, false, false, 12}, 1);
    run_case({"verify_rel_beyond", 0x4008, 1200, 8, 0, 0, 1200, false, false, true, 8}, 2);
    // Every partner split hr = 1..4 on one case.
    run_case({"verify_hr_split", 0x4009, 512, 8, 0, 0, 512, false, false, false, 8}, 1);
    run_case({"verify_hr_split", 0x4009, 512, 8, 0, 0, 512, false, false, false, 8}, 2);
    run_case({"verify_hr_split", 0x4009, 512, 8, 0, 0, 512, false, false, false, 8}, 3);
    run_case({"verify_hr_split", 0x4009, 512, 8, 0, 0, 512, false, false, false, 8}, 4);

    std::printf("\n== Rollback (snapshot / reject / partial commit) ==\n");
    for (int keep : {0, 1, 4, 8}) rollback_case(64, 64, keep);
    for (int keep : {0, 1, 4, 8}) rollback_case(64, 60, keep);  // crosses ring and chunk ends

    std::printf("\n== Caps ==\n");
    check_caps();

    if (g_failures) {
        std::printf("\nM2 GATE: FAIL (verify_layer_plane4), %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("\nM2 GATE: PASS (verify_layer_plane4)\n");
    return 0;
}
