// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tools/inkling2_decode_layer_plane4_m2_test.cpp
/// \brief Autonomous CPU-only M2 test of the Inkling2 plane4 decode layer (no NPU, no XRT).
///
/// Geometry: head_dim 128, 24 query heads, 8 KV heads (GQA 3:1), 16 relative
/// features, 1024 rel-bias rows, 1024-key sliding window. The test models the
/// whole decode pipeline of one layer:
///   raw K/V -> conv_head (4 static taps; dynamic taps on global layers;
///   inv = 1/3 global, 1/sqrt(5) SWA) -> K l2-clip / V RMS-norm -> bf16 ->
///   pack_row4 into the column-major 128x8 plane4 chunks -> register dequant of
///   the K codes -> Q forward WHT, split into bf16 hi+lo -> Q.K * key_rms /
///   sqrt(DH) + rel_bias (distances 0..1023, beyond masked) + sink ->
///   online softmax (max rescale) -> P * value_rms * V centroids -> O inverse
///   WHT * sigmoid(gate) -> bf16.
/// The reference is bf16 attention on the same bf16-rounded K/V inputs with a
/// double dot / softmax. Reported metrics: Cosine, SNR, Rel-L2, MaxAbs.
///
/// The plane4 bytes are written and read through explicit column-major offsets
/// (group + col*2176 + slot*128 + hi*64 for codes, chunk + 2048 + hi*64 +
/// slot*4 for the rms), cross-checked against plane4_layout, and unused rows of
/// a partial 16-key group must keep the 0xA5 sentinel.
///
/// Build (from the repository root):
///   g++ -O2 -std=c++20 -Iflm-dev-kit/FLM_DLL/include
///       flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_decode_layer_plane4_m2_test.cpp
///       -o /tmp/opencode/inkling2_decode_layer_plane4_m2_test
/// Exit status: 0 when every gate passes, 1 otherwise.

#include "tq4/tq4_plane4.hpp"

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

constexpr int DH = 128;      // head_dim
constexpr int NH = 24;       // query heads
constexpr int NKV = 8;       // kv heads (GQA 3:1)
constexpr int GQA = NH / NKV;
constexpr int NREL = 16;     // relative features per head
constexpr int REL_EXT = 1024;  // rel-bias rows (distances 0..1023)
constexpr int SWA = 1024;    // sliding window: pq - pk < SWA
constexpr float INV_SQRT_DH = 1.0f / 11.313708498984761f;  // 1/sqrt(128)
constexpr float QK_CLIP = 22.627416997969522f;
constexpr float REL_CLIP = 8.0f;
constexpr float EPS = 1e-6f;
constexpr uint32_t SEED = flm::tq4::SEED;  // 0x1234

// Gate thresholds, explicit: a case passes only inside both.
constexpr double COS_MIN = 0.99;
constexpr double REL_L2_MAX = 0.15;

using Layout = plane4_layout<DH, NKV>;
static_assert(Layout::NUM_COLS == 4, "128x8 must have 4 packed columns");
static_assert(Layout::CHUNK_BYTES == 2176, "128x8 chunk must be 2048 + 128 B");
static_assert(Layout::GROUP_BYTES == 8704, "128x8 group must be 4 * 2176 B");
static_assert(Layout::KEY_BYTES == 544, "128x8 key must be 544 B/plane");
static_assert(Layout::LAYER_KEY_BYTES == 1088, "128x8 key must be 1088 B K+V");

// The explicit column-major geometry, written out independently of
// plane4_layout so a layout change cannot silently move both sides.
constexpr int KEYS_PER_CHUNK = 16;
constexpr int HEADS_PER_COL = 2;
constexpr size_t CODE_BYTES = DH / 2;  // 64 B per head
constexpr size_t CHUNK_CODE_BYTES = KEYS_PER_CHUNK * HEADS_PER_COL * CODE_BYTES;  // 2048
constexpr size_t CHUNK_RMS_BYTES = KEYS_PER_CHUNK * HEADS_PER_COL * 4;           // 128
constexpr size_t CHUNK_BYTES = CHUNK_CODE_BYTES + CHUNK_RMS_BYTES;               // 2176
constexpr size_t GROUP_BYTES = Layout::NUM_COLS * CHUNK_BYTES;                   // 8704
constexpr size_t KEY_BYTES = GROUP_BYTES / KEYS_PER_CHUNK;                       // 544
constexpr size_t LAYER_KEY_BYTES = 2 * KEY_BYTES;                                // 1088
static_assert(CHUNK_CODE_BYTES == 2048 && CHUNK_RMS_BYTES == 128, "chunk is 2048 code + 128 rms bytes");
static_assert(CHUNK_BYTES == Layout::CHUNK_BYTES, "explicit chunk size disagrees with the layout");
static_assert(GROUP_BYTES == Layout::GROUP_BYTES, "explicit group size disagrees with the layout");
static_assert(KEY_BYTES == Layout::KEY_BYTES, "explicit key size disagrees with the layout");
static_assert(LAYER_KEY_BYTES == Layout::LAYER_KEY_BYTES, "explicit K+V key size disagrees with the layout");

int g_failures = 0;

void fail(const char* what) {
    std::printf("  FAIL: %s\n", what);
    ++g_failures;
}

// ---- bf16 helpers ----------------------------------------------------------

inline uint16_t f2bf16(float f) { return flm::tq4::float_to_bf16_bits(f); }
inline float bf16f(uint16_t b) { return flm::tq4::bf16_bits_to_float(b); }
inline float round_bf16(float f) { return bf16f(f2bf16(f)); }

// The bf16-exact Lloyd-Max centroids as the kernel LUT returns them.
const float* centroid_table() {
    static float cb[16];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 16; ++i) cb[i] = bf16f(f2bf16(flm::tq4::CB[i]));
        init = true;
    }
    return cb;
}

inline float centroid(uint8_t byte, int dim) {
    return centroid_table()[(byte >> (4 * (dim & 1))) & 0xF];
}

// ---- deterministic RNG -----------------------------------------------------

struct rng_t {
    std::mt19937_64 g;
    explicit rng_t(uint64_t seed) : g(seed) {}
    float normal(float sigma = 1.0f) {
        std::normal_distribution<float> d(0.0f, sigma);
        return d(g);
    }
};

// ---- Inkling2 per-key preparation (matches inkling2_host.cpp / glue.hpp) ----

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

// x3 is the current raw row, x0..x2 the three older ones; w the static taps,
// dyn the per-key dynamic taps (global layers only), inv the 1/3 or 1/sqrt(5).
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
    int N;            // key positions [0, N)
    int T;            // query positions [N - T, N)
    int window;       // 0 = global, else SWA distance window
    int ring;         // 0 = no ring, else ring rows
    int layout_rows;  // plane4 MAX_L (multiple of 16)
    bool global;      // global layer (dynamic conv taps, 1/3 conv scale)
    bool sentinel;    // check unused rows of a partial 16-key group
    bool want_masked; // the case must have keys beyond the 1024 rel-bias rows
};

struct inputs {
    int N = 0, T = 0, window = 0, ring = 0, layout_rows = 0;
    bool global_layer = false;
    std::vector<float> q;         // [T][NH][DH], clipped, tau-scaled, bf16
    std::vector<float> r;         // [T][NH][NREL], clipped, tau-scaled, bf16
    std::vector<float> sinks;     // [T][NH]
    std::vector<float> gate;      // [T][NH][DH], bf16
    std::vector<float> rel_bias;  // [REL_EXT][NREL], bf16
    std::vector<float> krows;     // [N][NKV][DH], conv+clip, bf16
    std::vector<float> vrows;     // [N][NKV][DH], conv+norm, bf16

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
        const float tau = c.global
                              ? 1.0f + 0.1f * std::log(std::max(1.0f, (float)(pq + 1) / 8192.0f))
                              : 1.0f;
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

    // Raw K/V stream for every position, then conv_head + clip/norm.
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
            const int pp = p - 3 + k;  // k = 0 oldest, k = 3 current
            rawp_k[k] = pp >= 0 ? &raw_k[((size_t)pp * NKV) * DH] : zeros.data();
            rawp_v[k] = pp >= 0 ? &raw_v[((size_t)pp * NKV) * DH] : zeros.data();
        }
        for (int kv = 0; kv < NKV; ++kv) {
            float* ko = &in.krows[((size_t)p * NKV + kv) * DH];
            float* vo = &in.vrows[((size_t)p * NKV + kv) * DH];
            const float* xk[4] = {rawp_k[0] + kv * DH, rawp_k[1] + kv * DH,
                                  rawp_k[2] + kv * DH, rawp_k[3] + kv * DH};
            const float* xv[4] = {rawp_v[0] + kv * DH, rawp_v[1] + kv * DH,
                                  rawp_v[2] + kv * DH, rawp_v[3] + kv * DH};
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

// code of key slot t, head h: group + col*2176 + slot*128 + hi*64
constexpr size_t x_code_off(size_t plane, int t, int h) {
    return plane + (size_t)(t / KEYS_PER_CHUNK) * GROUP_BYTES +
           (size_t)(h / HEADS_PER_COL) * CHUNK_BYTES +
           (size_t)(t % KEYS_PER_CHUNK) * (HEADS_PER_COL * CODE_BYTES) +
           (size_t)(h % HEADS_PER_COL) * CODE_BYTES;
}
// rms of key slot t, head h: chunk + 2048 + hi*64 + slot*4
constexpr size_t x_rms_off(size_t plane, int t, int h) {
    return plane + (size_t)(t / KEYS_PER_CHUNK) * GROUP_BYTES +
           (size_t)(h / HEADS_PER_COL) * CHUNK_BYTES + CHUNK_CODE_BYTES +
           (size_t)(h % HEADS_PER_COL) * (KEYS_PER_CHUNK * 4) +
           (size_t)(t % KEYS_PER_CHUNK) * 4;
}

// The explicit offsets must agree with plane4_layout on every row and head,
// in both planes, for a sample and a full-size layout.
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
        // spot-check the literal formula: key 17, head 5 -> group 1, col 2, slot 1, hi 1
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

// Write one (key slot, head) row at the explicit offsets; returns the u16 rms.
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
    // Sentinel: every un-written byte keeps 0xA5 so partial groups and
    // out-of-range rows are clearly detectable.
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

// ---- Kernel-like attention --------------------------------------------------

// q as bf16 hi + lo against the code centroids: the kernel's two bf16 macs.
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

// Valid keys of query position pq: causal, inside the SWA window, and still
// resident in the ring (the ring holds the last `ring` positions up to the end
// of the batch).
inline void key_range(const inputs& in, int pq, int& lo, int& hi) {
    hi = pq;
    lo = in.window > 0 ? std::max(0, pq - in.window + 1) : 0;
    if (in.ring > 0) lo = std::max(lo, (in.N - 1) - in.ring + 1);
}

std::vector<float> plane4_attention(const inputs& in, const packed_planes& pp) {
    std::vector<float> out((size_t)in.T * NH * DH, 0.0f);
    std::vector<double> tab(REL_EXT);
    std::vector<float> q_dom(DH), qhi(DH), qlo(DH);
    std::vector<double> acc(DH);
    bool kv_head_used[NKV] = {};
    for (int t = 0; t < in.T; ++t) {
        const int pq = in.N - in.T + t;
        int lo, hi;
        key_range(in, pq, lo, hi);
        for (int h = 0; h < NH; ++h) {
            const int g = h / GQA;
            kv_head_used[g] = true;
            const float* r = &in.r[((size_t)t * NH + h) * NREL];
            for (int d = 0; d < REL_EXT; ++d) {
                double a = 0.0;
                for (int j = 0; j < NREL; ++j) a += (double)in.rel_bias[(size_t)d * NREL + j] * r[j];
                tab[d] = a;
            }
            const float* q = &in.q[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c) q_dom[c] = q[c];
            // forward WHT as the kernel does it: signs, WHT, 1/sqrt(DH).
            flm::tq4::to_domain(q_dom.data(), DH, SEED);
            for (int c = 0; c < DH; ++c) {
                qhi[c] = round_bf16(q_dom[c]);
                qlo[c] = round_bf16(q_dom[c] - qhi[c]);
            }

            // Online softmax: the sink is the first entry (value 0), every key
            // rescales the running max / sum / PV accumulator when it wins.
            double mx = in.sinks[(size_t)t * NH + h];
            double sum = 1.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int k = lo; k <= hi; ++k) {
                const int row = in.ring > 0 ? k % in.ring : k;
                const uint8_t* kc = pp.k.data() + x_code_off(0, row, g);
                const double rms = flm::tq4::q16_to_rms(read_rms(pp.k.data(), 0, row, g));
                const int dist = pq - k;
                const double bias = dist < REL_EXT ? tab[dist] : 0.0;
                const double sc = dot_q_split(qhi.data(), qlo.data(), kc) * rms * (double)INV_SQRT_DH + bias;
                if (sc > mx) {
                    const double e = std::exp(mx - sc);
                    sum *= e;
                    for (int c = 0; c < DH; ++c) acc[c] *= e;
                    mx = sc;
                }
                const double p = std::exp(sc - mx);
                sum += p;
                const uint8_t* vc = pp.v.data() + x_code_off(pp.lay.v_plane, row, g);
                const double vrms = flm::tq4::q16_to_rms(read_rms(pp.v.data(), pp.lay.v_plane, row, g));
                accumulate_v(acc.data(), p * vrms, vc);
            }
            std::vector<float> o_dom(DH);
            for (int c = 0; c < DH; ++c) o_dom[c] = (float)(acc[c] / sum);
            // inverse WHT: WHT, 1/sqrt(DH), signs.
            flm::tq4::from_domain(o_dom.data(), DH, SEED);
            float* o = &out[((size_t)t * NH + h) * DH];
            const float* gate = &in.gate[((size_t)t * NH + h) * DH];
            for (int c = 0; c < DH; ++c) {
                const float sig = 1.0f / (1.0f + std::exp(-gate[c]));
                o[c] = round_bf16(o_dom[c] * sig);
            }
        }
    }
    int used = 0;
    for (bool u : kv_head_used) used += u;
    if (used != NKV) fail("not every KV head was addressed by the 24 query heads");
    return out;
}

// ---- Reference bf16 attention (double dot / softmax) -----------------------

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

void run_case(const case_cfg& c) {
    inputs in = make_inputs(c);
    packed_planes pp = pack_planes(in);

    if (pp.lay.bytes() != (size_t)c.layout_rows * LAYER_KEY_BYTES)
        fail("plane4 byte count is not MAX_L * 1088");

    // Partial group: rows past the last used one must keep the 0xA5 sentinel
    // in both planes, for every KV head, codes and rms slot alike.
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

    // The case must cover keys beyond the 1024 rel-bias rows when asked.
    if (c.want_masked) {
        int masked = 0;
        for (int t = 0; t < c.T; ++t) {
            int lo, hi;
            inputs probe = in;
            key_range(probe, c.N - c.T + t, lo, hi);
            for (int k = lo; k <= hi; ++k) masked += (c.N - c.T + t) - k >= REL_EXT;
        }
        if (masked == 0) fail("case was meant to exercise rel_bias masking beyond 1024");
    }

    const std::vector<float> ref = reference_attention(in);
    const std::vector<float> sim = plane4_attention(in, pp);
    const metrics m = compare(sim, ref);
    const bool ok = std::isfinite(m.cosine) && std::isfinite(m.rel_l2) &&
                    m.cosine >= COS_MIN && m.rel_l2 < REL_L2_MAX && m.max_abs < 0.5;
    std::printf("  %-22s N=%4d T=%d ring=%4d win=%4d  Cos=%.6f  SNR=%6.2f dB  RelL2=%.5f  MaxAbs=%.5f  %s\n",
                c.name, c.N, c.T, c.ring, c.window, m.cosine, m.snr_db, m.rel_l2, m.max_abs,
                ok ? "PASS" : "FAIL");
    if (!ok) fail("accuracy metrics outside the gate (Cos >= 0.99, RelL2 < 0.15)");
}

// The 24 query heads must map 3:1 onto the 8 KV heads: with the 3 heads of a
// group fed identical inputs their outputs must be bit-identical.
void check_gqa_mapping() {
    int per_group[NKV] = {};
    for (int h = 0; h < NH; ++h) per_group[h / GQA]++;
    for (int g = 0; g < NKV; ++g)
        if (per_group[g] != GQA) fail("query head -> KV head map is not 3:1");

    case_cfg c{"gqa_equal_inputs", 0x2001, 48, 1, 0, 0, 48, false, false, false};
    inputs in = make_inputs(c);
    for (int g = 0; g < NKV; ++g) {
        const int h0 = g * GQA;
        for (int hh = 1; hh < GQA; ++hh) {
            const int h = h0 + hh;
            std::memcpy(&in.q[((size_t)0 * NH + h) * DH], &in.q[((size_t)0 * NH + h0) * DH], DH * sizeof(float));
            std::memcpy(&in.r[((size_t)0 * NH + h) * NREL], &in.r[((size_t)0 * NH + h0) * NREL], NREL * sizeof(float));
            std::memcpy(&in.gate[((size_t)0 * NH + h) * DH], &in.gate[((size_t)0 * NH + h0) * DH], DH * sizeof(float));
            in.sinks[(size_t)0 * NH + h] = in.sinks[(size_t)0 * NH + h0];
        }
    }
    packed_planes pp = pack_planes(in);
    const std::vector<float> out = plane4_attention(in, pp);
    for (int g = 0; g < NKV; ++g) {
        const int h0 = g * GQA;
        for (int hh = 1; hh < GQA; ++hh) {
            const int h = h0 + hh;
            if (std::memcmp(&out[((size_t)0 * NH + h) * DH], &out[((size_t)0 * NH + h0) * DH], DH * sizeof(float)) != 0)
                fail("GQA heads of one group did not produce identical outputs");
        }
    }
}

}  // namespace

int main() {
    std::printf("Inkling2 plane4 128x8 decode-layer M2 test (CPU only)\n");
    std::printf("Geometry: DH=%d NH=%d NKV=%d GQA=%d NREL=%d REL_EXT=%d SWA=%d\n",
                DH, NH, NKV, GQA, NREL, REL_EXT, SWA);
    std::printf("Thresholds: Cosine >= %.2f, Rel-L2 < %.2f\n\n", COS_MIN, REL_L2_MAX);

    check_layout_offsets(32);
    check_layout_offsets(1008);
    if (!g_failures) std::printf("Layout offset contract (explicit column-major == plane4_layout): PASS\n");

    std::printf("\n== Decode cases ==\n");
    // Global layer: dynamic conv_head, 1/3 conv scale, no window.
    run_case({"global_conv", 0x1001, 512, 4, 0, 0, 512, true, false, false});
    // SWA ring 1024 with wrap (N > ring); the oldest keys are evicted by the
    // batch and are excluded from both the model and the reference.
    run_case({"swa_ring1024", 0x1002, 2304, 4, SWA, 1024, 1024, false, false, false});
    // SWA ring 2048 (SWA + batch slack): wrap without eviction.
    run_case({"swa_ring2048", 0x1003, 2304, 4, SWA, 2048, 2048, false, false, false});
    // Partial final 16-key group: N=1003 -> 11 keys in the last group, MAX_L=1008.
    run_case({"partial_group_1003", 0x1004, 1003, 4, 0, 0, 1008, false, true, false});
    // Small partial group crossing exactly one 16-key boundary (N=17).
    run_case({"partial_group_17", 0x1005, 17, 1, 0, 0, 32, false, true, false});
    // Short decode: one token, no ring wrap, SWA window.
    run_case({"short_decode_T1", 0x1006, 64, 1, SWA, 0, 64, false, false, false});
    // rel_bias beyond 1024 rows is masked (no bias) and the online max rescale
    // runs; N=1200 with T=1 reaches distances 0..1199.
    run_case({"rel_bias_beyond_1024", 0x1007, 1200, 1, 0, 0, 1200, false, false, true});

    std::printf("\n== GQA mapping ==\n");
    check_gqa_mapping();
    std::printf("  24 query heads -> 8 KV heads (3:1), equal-input group outputs identical: %s\n",
                g_failures ? "see failures" : "PASS");

    if (g_failures) {
        std::printf("\nM2 GATE: FAIL (decode_layer_plane4), %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("\nM2 GATE: PASS (decode_layer_plane4)\n");
    return 0;
}
