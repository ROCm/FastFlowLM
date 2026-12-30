// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tests/tq4_plane4_test.cpp
/// \brief Standalone host gate for `tq4/tq4_plane4.hpp`: the true 4-bit KV
///        plane (128 B of codes + 16-bit RMS per head/key for DH=256).
///
/// No NPU, no engine: this checks the format the shim/kernels will consume.
///   - layout: regions tile the BO exactly (every byte addressed once),
///     contract addresses, 64-B region/key alignment, MAX_L_LIMIT edges;
///   - golden bytes: a known pattern row against a hard-coded 128-byte array
///     and an independent O(n^2) Hadamard reference; a single-spike vector
///     pins the nibble order (low nibble = even dim) and the RMS byte order;
///   - round-trip: N(0,1), K-like and V-like vectors against the bf16 truth,
///     compared with a local legacy 16-bit slot reference (same 4-bit
///     codebook) on SNR/cos;
///   - boundaries: t = 0/15/16/MAX_L-1, the last RMS slot, zero vector;
///   - full-plane pack/unpack of 8426 rows x 4 heads (OpenMP) for timing and
///     for sentinel checks that no plane writes outside its own region.
///
/// Build (from the repository root):
///   g++ -O2 -std=c++20 -fopenmp -I flm-dev-kit/FLM_DLL/include
///       flm-dev-kit/FLM_DLL/tests/tq4_plane4_test.cpp -o /tmp/tq4_plane4_test
/// Add -mavx512f -mavx512bw (and -mavx512dq -mavx512vl for perf) to build
/// the AVX-512 row codecs; without those flags the scalar fallback is built.

#include "tq4/tq4.hpp"
#include "tq4/tq4_plane4.hpp"

#include <omp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

// The shared 4-bit centroid codebook (`flm::tq4::CB`), bf16-exact.
constexpr float CB[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};

// Shared DH=256, 4 KV-head geometry used by the legacy per-section checks.
constexpr int DIM = 256;
constexpr size_t ROW_BYTES = 512;
using Plane4Layout256x4 = flm::tq4::plane4_layout<256, 4>;
constexpr uint32_t PLANE4_SEED = flm::tq4::SEED;
constexpr int PLANE4_HEADS = Plane4Layout256x4::HEADS;
constexpr size_t PLANE4_CODE_BYTES = Plane4Layout256x4::CODE_BYTES;
constexpr size_t PLANE4_RMS_KEY_STRIDE = Plane4Layout256x4::RMS_KEY_STRIDE;
constexpr float PLANE4_RMS_STEP = flm::tq4::RMS_STEP;

inline float bf16_round(float f) {
    return flm::tq4::bf16_bits_to_float(flm::tq4::float_to_bf16_bits(f));
}

int g_failures = 0;

template <typename... A>
void check(bool ok, const char* fmt, A... a) {
    if (ok) return;
    std::printf("  FAIL: ");
    if constexpr (sizeof...(A) == 0)
        std::printf("%s", fmt);
    else
        std::printf(fmt, a...);
    std::printf("\n");
    ++g_failures;
}

void section(const char* name) { std::printf("\n== %s ==\n", name); }

// ---------------------------------------------------------------------------
// Independent scalar reference: a direct O(n^2) Hadamard sum plus the same
// LCG, written out here so the golden check does not reuse tq4.hpp's in-place
// WHT (it would hide a wrong transform order).
// ---------------------------------------------------------------------------
uint32_t ref_lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// g = signs, WHT, 1/sqrt(n), with WHT[k] = sum_d (-1)^popcount(k&d) x[d].
void ref_to_domain(const double* a, int n, uint32_t seed, double* y) {
    std::vector<double> x(a, a + n);
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (ref_lcg(s) & 0x80000000u) x[i] = -x[i];
    const double k = 1.0 / std::sqrt((double)n);
    for (int r = 0; r < n; ++r) {
        double acc = 0.0;
        for (int c = 0; c < n; ++c)
            acc += (std::popcount((unsigned)(r & c)) & 1) ? -x[c] : x[c];
        y[r] = acc * k;
    }
}

// f = WHT, 1/sqrt(n), signs.
void ref_from_domain(const double* a, int n, uint32_t seed, double* y) {
    const double k = 1.0 / std::sqrt((double)n);
    for (int r = 0; r < n; ++r) {
        double acc = 0.0;
        for (int c = 0; c < n; ++c)
            acc += (std::popcount((unsigned)(r & c)) & 1) ? -a[c] : a[c];
        y[r] = acc * k;
    }
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (ref_lcg(s) & 0x80000000u) y[i] = -y[i];
}

// `tq4::nearest` picks the lower index on a tie in the binary search but then
// keeps the higher one unless the lower is strictly closer; a linear scan with
// `<=` reproduces that.
int ref_nearest(const float* cb, double x) {
    int best = 0;
    double best_d = std::fabs(x - (double)cb[0]);
    for (int i = 1; i < 16; ++i) {
        const double d = std::fabs(x - (double)cb[i]);
        if (d <= best_d) {
            best_d = d;
            best = i;
        }
    }
    return best;
}

uint16_t ref_rms16(double rms) {
    long q = std::lround(rms / (16.0 / 65535.0));
    if (q < 0) q = 0;
    if (q > 65535) q = 65535;
    return (uint16_t)q;
}

// Legacy 16-bit slot reference: slot = (rms12 << 4) | code, 512 B/row.
constexpr float REF_SLOT_RMS_STEP = 16.0f / 4095.0f;

inline uint16_t ref_slot_rms_q(float rms) {
    long q = std::lround(rms / REF_SLOT_RMS_STEP);
    if (q < 0) q = 0;
    if (q > 4095) q = 4095;
    return (uint16_t)q;
}

inline float ref_pack_slot16(const float* v, uint32_t seed, const float* cb,
                             uint8_t* row) {
    uint8_t packed[DIM / 2];
    const float rms = flm::tq4::pack(v, DIM, 4, seed, cb, packed);
    const uint16_t rq = ref_slot_rms_q(rms);
    for (int c = 0; c < DIM; ++c) {
        const uint16_t code =
            (uint16_t)((packed[c >> 1] >> (4 * (c & 1))) & 0xF);
        const uint16_t slot = (uint16_t)((rq << 4) | code);
        std::memcpy(row + (size_t)c * 2, &slot, 2);
    }
    return rms;
}

inline void ref_unpack_slot16(const uint8_t* row, const float* cb, float* out,
                              float* rms) {
    for (int c = 0; c < DIM; ++c) {
        uint16_t s;
        std::memcpy(&s, row + (size_t)c * 2, 2);
        out[c] = cb[s & 0xF];
    }
    if (rms) {
        uint16_t s;
        std::memcpy(&s, row, 2);
        *rms = (float)(s >> 4) * REF_SLOT_RMS_STEP;
    }
}

// ===========================================================================
// 1. Layout: the four regions tile the BO, contract addresses, alignment.
// ===========================================================================
void test_layout() {
    section("layout / addressing (Fix A: per-chunk interleave)");

    // Small planes: mark every byte each (t, h, d) names. A perfect tiling
    // means no overlaps AND no holes, which is the real "regions don't
    // intersect" check. The plane has no gaps any more: every byte belongs to
    // a key's code row or to its rms slot.
    for (size_t max_l : {size_t(32), size_t(64)}) {
        const auto lay = Plane4Layout256x4::build(max_l);
        check(lay.bytes() == max_l * 1056,
              "max_l=%zu: bytes()=%zu, want %zu", max_l, lay.bytes(),
              max_l * 1056);
        check(lay.k_plane == 0 && lay.v_plane == max_l * 528 &&
                  lay.bytes() == 2 * max_l * 528,
              "max_l=%zu: plane bases %zu/%zu, total %zu", max_l, lay.k_plane,
              lay.v_plane, lay.bytes());

        std::vector<uint8_t> hits(lay.bytes(), 0);
        for (int t = 0; t < (int)max_l; ++t) {
            for (int h = 0; h < 4; ++h) {
                const size_t kc = lay.k_code_at(t, h);
                const size_t vc = lay.v_code_at(t, h);
                for (size_t b = 0; b < 128; ++b) {
                    hits[kc + b]++;
                    hits[vc + b]++;
                }
                for (size_t b = 0; b < PLANE4_RMS_KEY_STRIDE; ++b) {
                    hits[lay.k_rms_at(t, h) + b]++;
                    hits[lay.v_rms_at(t, h) + b]++;
                }
            }
        }
        bool once = true;
        for (size_t b = 0; b < hits.size(); ++b)
            if (hits[b] != 1) once = false;
        check(once, "max_l=%zu: regions do not tile the BO exactly", max_l);

        // The chunk contract: 4224 B per (group, column), 8448 per group.
        check(lay.k_chunk_at(0, 0) == 0 &&
                  lay.k_chunk_at(0, 1) == 4224 &&
                  lay.k_chunk_at(15, 0) == 0 &&
                  lay.k_chunk_at(16, 0) == 8448 &&
                  lay.k_chunk_at(17, 1) == 8448 + 4224,
              "max_l=%zu: chunk bases are not group*8448 + col*4224", max_l);
        check(lay.k_rms_chunk_at(0, 0) == 4096 &&
                  lay.k_rms_chunk_at(0, 1) == 4224 + 4096,
              "max_l=%zu: rms chunk base is not chunk + 4096", max_l);
        check(lay.k_chunk_at((int)max_l - 1, 1) + 4224 == lay.v_plane,
              "max_l=%zu: the last K chunk does not close the K plane", max_l);
        check(lay.v_chunk_at((int)max_l - 1, 1) + 4224 == lay.bytes(),
              "max_l=%zu: the last V chunk does not close the BO", max_l);
    }

    // The literal contract at the engine's cap.
    constexpr size_t MAXL = 130944; // attn_layout::MAX_L_LIMIT
    const auto big = Plane4Layout256x4::build(MAXL);
    check(big.bytes() == MAXL * 1056, "MAX_L_LIMIT: bytes()=%zu", big.bytes());
    check(big.k_plane == 0 && big.v_plane == MAXL * 528,
          "MAX_L_LIMIT: plane bases %zu/%zu", big.k_plane, big.v_plane);
    check(big.k_chunk_at(0, 0) == 0 && big.k_chunk_at(0, 1) == 4224 &&
              big.k_chunk_at(16, 0) == 8448 &&
              big.k_chunk_at(8426, 1) == (8426 / 16) * 8448 + 4224,
          "k_chunk_at is not (t/16)*8448 + col*4224");
    check(big.k_code_at(0, 0) == 0 && big.k_code_at(0, 1) == 128 &&
              big.k_code_at(1, 0) == 256 &&
              big.k_code_at(15, 3) == 4224 + 15 * 256 + 128 &&
              big.k_code_at(16, 0) == 8448,
          "k_code_at is not (t/16)*8448 + (h/2)*4224 + (t%16)*256 + (h%2)*128");
    check(big.k_rms_at(0, 0) == 4096 && big.k_rms_at(0, 1) == 4096 + 64 &&
              big.k_rms_at(15, 3) == 4224 + 4096 + 64 + 15 * 4 &&
              big.k_rms_at(16, 0) == 8448 + 4096,
          "k_rms_at is not (t/16)*8448 + (h/2)*4224 + 4096 + (h%2)*64 + (t%16)*4");
    check(big.v_code_at(0, 0) == big.v_plane &&
              big.v_rms_at(0, 0) == big.v_plane + 4096,
          "the V plane does not mirror the K plane");
    check(big.k_code_at((int)MAXL - 1, 3) + 128 ==
              big.k_chunk_at((int)MAXL - 1, 1) + 4096,
          "the last K code row does not end where its chunk's rms begins");
    check(big.v_rms_at(MAXL - 1, 3) + 4 == big.bytes(),
          "the last V rms slot does not end at bytes()");
    std::printf("  MAX_L_LIMIT=%zu: bytes %zu (%.2f MiB); old bf16 plane "
                "%.2f MiB\n",
                MAXL, big.bytes(), big.bytes() / 1048576.0,
                (double)MAXL * 4096 / 1048576.0);

    // 64-B alignment of the plane bases, every chunk and every key's code row.
    for (size_t max_l : {size_t(8432), MAXL}) {
        const auto lay = Plane4Layout256x4::build(max_l);
        check(lay.k_plane % 64 == 0 && lay.v_plane % 64 == 0 &&
                  lay.bytes() % 64 == 0,
              "max_l=%zu: a plane base / total is not 64-B aligned "
              "(%zu/%zu/%zu)",
              max_l, lay.k_plane, lay.v_plane, lay.bytes());
        for (int t : {0, 1, 15, 16, (int)max_l - 1}) {
            check(lay.k_chunk_at(t, 0) % 64 == 0 &&
                      lay.k_chunk_at(t, 1) % 64 == 0 &&
                      lay.k_rms_chunk_at(t, 0) % 64 == 0,
                  "max_l=%zu t=%d: a chunk / rms block is not 64-B aligned",
                  max_l, t);
            for (int h = 0; h < 4; ++h)
                check(lay.k_code_at(t, h) % 64 == 0 &&
                          lay.v_code_at(t, h) % 64 == 0 &&
                          lay.k_rms_at(t, h) % 2 == 0 &&
                          lay.v_rms_at(t, h) % 2 == 0,
                      "max_l=%zu t=%d h=%d: a code row / rms slot is not aligned",
                      max_l, t, h);
        }
    }
    std::printf("  plane bases and every chunk are 64-B aligned; "
                "v_plane %% 64 = %zu\n", big.v_plane % 64);

    // MAX_L % 16 != 0 is the one illegal height: the last group would be
    // short and every 8448-B stride would be wrong. build() must reject it.
    bool threw = false;
    try {
        (void)Plane4Layout256x4::build(8426);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "build(8426) did not reject a MAX_L that is not a multiple "
                 "of 16");
}

// ===========================================================================
// 2. Golden bytes: one pattern row against a hard-coded array + reference.
// ===========================================================================
void test_golden_pattern() {
    section("golden bytes (pattern row)");
    using namespace flm::tq4;

    // v[d] = 1.6 for d % 4 == 0, -1.6 for d % 4 == 2, zero for odd d.
    float v[256];
    for (int d = 0; d < 256; ++d)
        v[d] = 1.6f * ((d & 1) ? 0.0f : ((d & 2) ? -1.0f : 1.0f));

    uint8_t codes[128];
    uint16_t rq = 0;
    const float rms = pack_row_k4<256>(v, PLANE4_SEED, CB, codes, &rq);

    // Pinned bytes: code row and the little-endian RMS (0x121a = 4634).
    static const uint8_t GOLD[128] = {
        0xdd, 0x55, 0xbb, 0x88, 0x44, 0x77, 0xaa, 0x77,
        0x55, 0x55, 0x55, 0xbb, 0xcc, 0x77, 0x44, 0x44,
        0xcc, 0xcc, 0xee, 0xee, 0xbb, 0xbb, 0xbb, 0x11,
        0x77, 0x44, 0xcc, 0xaa, 0x55, 0x88, 0x33, 0x55,
        0x22, 0xcc, 0x77, 0xcc, 0xbb, 0xbb, 0x88, 0xdd,
        0xee, 0xcc, 0x22, 0x44, 0xdd, 0x55, 0x88, 0x55,
        0x33, 0x55, 0x88, 0xbb, 0xaa, 0x22, 0x77, 0xaa,
        0x33, 0xdd, 0xbb, 0xbb, 0x44, 0xaa, 0xaa, 0x44,
        0xdd, 0x88, 0x88, 0x88, 0xee, 0x11, 0xcc, 0xcc,
        0x55, 0x88, 0x88, 0x55, 0xff, 0x44, 0x77, 0xaa,
        0xcc, 0x44, 0x77, 0xaa, 0x55, 0x88, 0x33, 0x55,
        0x77, 0x77, 0xaa, 0xaa, 0x55, 0xbb, 0x55, 0xbb,
        0xee, 0xcc, 0xcc, 0x44, 0x88, 0x55, 0x33, 0x55,
        0x22, 0x77, 0x77, 0x77, 0xbb, 0xbb, 0x88, 0x33,
        0xbb, 0x11, 0x33, 0x33, 0x77, 0x77, 0x77, 0x77,
        0x55, 0xdd, 0x55, 0x33, 0xcc, 0x44, 0x44, 0x77,
    };
    check(std::memcmp(codes, GOLD, sizeof(GOLD)) == 0,
          "code row does not match the pinned golden bytes");
    check(rq == 0x121a, "rms q=%u, want 0x121a (4634)", rq);
    uint8_t raw[2];
    std::memcpy(raw, &rq, 2);
    check(raw[0] == 0x1a && raw[1] == 0x12,
          "rms bytes are %02x %02x, want 1a 12 (little-endian)",
          raw[0], raw[1]);

    // Independent reference for the same row: rotation, centroid choice, rms.
    // The centroids are chosen in the RMS-normalised domain, so the reference
    // must normalise first -- exactly what `pack` does.
    double vd[256], rot[256];
    double ss = 0.0;
    for (int d = 0; d < 256; ++d) {
        vd[d] = v[d];
        ss += (double)v[d] * (double)v[d];
    }
    const double ref_rms = std::sqrt(ss / 256.0);
    check(std::fabs((double)rms - ref_rms) < 1e-6,
          "packed rms %.9f != reference %.9f", (double)rms, ref_rms);
    check(rq == ref_rms16(ref_rms), "rms16 %u != reference %u", rq,
          ref_rms16(ref_rms));
    for (int d = 0; d < 256; ++d) vd[d] /= ref_rms;
    ref_to_domain(vd, 256, PLANE4_SEED, rot);
    int code_mismatch = 0;
    for (int d = 0; d < 256; ++d) {
        const int got = (codes[d >> 1] >> (4 * (d & 1))) & 0xF;
        const int want = ref_nearest(CB, rot[d]);
        if (got != want) ++code_mismatch;
    }
    check(code_mismatch == 0, "%d/256 codes disagree with the reference",
          code_mismatch);
    // The reference must be comfortably away from every centroid midpoint;
    // otherwise float-vs-double could flip a code and this golden would flake.
    double margin = 1e9;
    for (int d = 0; d < 256; ++d)
        for (int c = 0; c < 15; ++c) {
            const double mid = 0.5 * ((double)CB[c] + (double)CB[c + 1]);
            margin = std::min(margin, std::fabs(rot[d] - mid));
        }
    check(margin > 1e-3, "golden row is only %.3g from a centroid midpoint",
          margin);

    // V uses the identical format: same bytes, same rms.
    uint8_t vcodes[128];
    uint16_t vrq = 0;
    const float vrms = pack_row_v4<256>(v, PLANE4_SEED, CB, vcodes, &vrq);
    check(vrms == rms && vrq == rq &&
              std::memcmp(vcodes, codes, sizeof(codes)) == 0,
          "pack_row_v4 differs from pack_row_k4");

    std::printf("  rms=%.9f q=%u (0x%04x) bytes=%02x %02x; codes[0..7]=",
                (double)rms, rq, rq, raw[0], raw[1]);
    for (int i = 0; i < 8; ++i) std::printf("%02x%s", codes[i], i == 7 ? "\n" : " ");
    std::printf("  reference: %d/256 codes agree, min midpoint margin %.4f\n",
                256 - code_mismatch, margin);

    // Write exactly 128 B of codes and one u16: canaries on both sides.
    uint8_t guarded[128 + 32];
    std::memset(guarded, 0x5A, sizeof(guarded));
    uint16_t rms_guard[3] = {0xBEEF, 0, 0xBEEF};
    pack_row_k4<256>(v, PLANE4_SEED, CB, guarded, &rms_guard[1]);
    bool canary_ok = true;
    for (size_t i = 128; i < sizeof(guarded); ++i)
        canary_ok &= guarded[i] == 0x5A;
    canary_ok &= rms_guard[0] == 0xBEEF && rms_guard[2] == 0xBEEF;
    canary_ok &= std::memcmp(guarded, GOLD, 128) == 0 && rms_guard[1] == rq;
    check(canary_ok, "pack_row_k4 wrote outside its 128 B + 2 B slots");
}

// ===========================================================================
// 3. Golden nibble order: a single spike in the rotated domain.
// ===========================================================================
void test_golden_spike() {
    section("golden nibble order (single spike)");
    using namespace flm::tq4;

    // u = 2*e_j is the (normalised) rotated vector after RMS scaling, so the
    // row is a+b*... : every code is 8 (zero) except j, which saturates at 15.
    for (int j : {6, 7, 100}) {
        double u[256] = {0.0}, vd[256];
        u[j] = 2.0;
        ref_from_domain(u, 256, PLANE4_SEED, vd);
        float v[256];
        for (int d = 0; d < 256; ++d) v[d] = (float)vd[d];

        uint8_t codes[128];
        uint16_t rq = 0;
        const float rms = pack_row_k4<256>(v, PLANE4_SEED, CB, codes, &rq);
        int bad = 0;
        for (int b = 0; b < 128; ++b) {
            const uint8_t want = (b == j / 2) ? ((j & 1) ? 0xF8 : 0x8F) : 0x88;
            if (codes[b] != want) ++bad;
        }
        check(bad == 0, "j=%d: %d/128 code bytes differ from 0x88/0x8f/0xf8",
              j, bad);
        check(rq == 512, "j=%d: rms q=%u, want 512 (rms 2/16 = 0.125)", j, rq);
        check(std::fabs((double)rms - 0.125) < 1e-9,
              "j=%d: rms %.9f, want exactly 0.125", j, (double)rms);
        if (j == 6)
            std::printf("  j=6: codes 0xdd-style row -> 0x88 everywhere except "
                        "byte 3 = 0x8f; rms q=512\n");
        if (j == 7)
            std::printf("  j=7: byte 3 = 0xf8 (high nibble = odd dim); "
                        "even/odd nibble order pinned\n");
    }
}

// ===========================================================================
// 4. Round-trip vs bf16 truth, new plane vs the current 16-bit slot.
// ===========================================================================
struct stats {
    double sn = 0, se_new = 0, se_old = 0;
    double dot_new = 0, dot_old = 0, nn_new = 0, nn_old = 0;
    int nvec = 0;
};

void run_distribution(const char* name, int nvec, double rms_lo, double rms_hi,
                      std::mt19937& rng) {
    using namespace flm::tq4;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<double> ud(rms_lo, rms_hi);
    stats st;
    uint8_t oldrow[ROW_BYTES];
    int code_mismatch = 0;

    for (int it = 0; it < nvec; ++it) {
        float v[256], ref[256], rec[256], old[256];
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) {
            float x = nd(rng);
            v[d] = x;
            ss += (double)x * (double)x;
        }
        if (rms_hi > 0.0) {
            const double target = ud(rng);
            const double scale = target / std::sqrt(ss / 256.0);
            for (int d = 0; d < 256; ++d) v[d] *= (float)scale;
        }
        // The engine stages bf16 rows before packing; make the truth bf16 too.
        for (int d = 0; d < 256; ++d) {
            ref[d] = bf16_round(v[d]);
            v[d] = ref[d];
        }

        uint8_t codes[128];
        uint16_t rq = 0;
        pack_row_k4<256>(v, PLANE4_SEED, CB, codes, &rq);
        unpack_row4<256>(codes, rq, CB, rec);

        // The current 16-bit slot, dequantised exactly like attn_layer::to_bf16.
        const float old_rms_raw = ref_pack_slot16(v, PLANE4_SEED, CB, oldrow);
        (void)old_rms_raw;
        float cent[256], old_rms = 0.0f;
        ref_unpack_slot16(oldrow, CB, cent, &old_rms);
        from_domain(cent, 256, PLANE4_SEED);
        for (int d = 0; d < 256; ++d)
            old[d] = bf16_round(cent[d] * old_rms);

        // Code bits must be unchanged: only the packaging got denser.
        for (int d = 0; d < 256; ++d) {
            const int a = (codes[d >> 1] >> (4 * (d & 1))) & 0xF;
            const int b = oldrow[2 * d] & 0xF;
            if (a != b) ++code_mismatch;
        }

        for (int d = 0; d < 256; ++d) {
            st.sn += (double)ref[d] * (double)ref[d];
            st.se_new += (double)(ref[d] - rec[d]) * (double)(ref[d] - rec[d]);
            st.se_old += (double)(ref[d] - old[d]) * (double)(ref[d] - old[d]);
            st.dot_new += (double)ref[d] * (double)rec[d];
            st.dot_old += (double)ref[d] * (double)old[d];
            st.nn_new += (double)rec[d] * (double)rec[d];
            st.nn_old += (double)old[d] * (double)old[d];
        }
        st.nvec++;
    }

    const auto snr = [](double sn, double se) {
        return 10.0 * std::log10(sn / (se + 1e-300));
    };
    const auto cos = [](double dot, double sn, double nn) {
        return dot / std::sqrt((sn + 1e-300) * (nn + 1e-300));
    };
    const double snr_new = snr(st.sn, st.se_new);
    const double snr_old = snr(st.sn, st.se_old);
    const double cos_new = cos(st.dot_new, st.sn, st.nn_new);
    const double cos_old = cos(st.dot_old, st.sn, st.nn_old);

    std::printf("  %-9s %4d vec | new 4.0625b: SNR %6.2f dB cos %.6f | "
                "slot16: SNR %6.2f dB cos %.6f | dSNR %+5.2f | relL2 %.4f\n",
                name, st.nvec, snr_new, cos_new, snr_old, cos_old,
                snr_new - snr_old, std::sqrt(st.se_new / st.sn));
    check(snr_new >= snr_old - 0.01,
          "%s: new plane is %.2f dB below the 16-bit slot", name,
          snr_old - snr_new);
    check(cos_new >= 0.995, "%s: cos %.6f unexpectedly low", name, cos_new);
    check(code_mismatch == 0, "%s: %d code nibbles differ from the slot",
          name, code_mismatch);
}

void test_roundtrip() {
    section("round-trip (bf16 truth)");
    std::mt19937 rng(11);
    run_distribution("N(0,1)", 2000, 0.0, 0.0, rng);
    run_distribution("K-like", 1000, 0.9, 1.8, rng);
    run_distribution("V-like", 1000, 2.0, 5.4, rng);
    std::printf("  (code nibbles are bit-identical between the two formats; "
                "16-bit RMS only improves the scale)\n");
}

// ===========================================================================
// 5. Boundaries: t = 0/15/16/MAX_L-1, last slot, zero vector.
// ===========================================================================
void test_boundaries() {
    section("boundaries / zero");
    using namespace flm::tq4;
    constexpr size_t max_l = 8432; // multiple of 16; 8426 real rows + 6 spare
    const auto lay = Plane4Layout256x4::build(max_l);

    // The slack after the last RMS slot: written slots must end exactly where
    // the next region starts, and the last token's key must close its region.
    // Each column chunk closes with its rms: head 1 of key 15 ends column 0's
    // chunk, and the last group's column 1 ends the K plane.
    check(lay.k_rms_at(15, 1) +
                  PLANE4_RMS_KEY_STRIDE == lay.k_chunk_at(15, 1),
          "key 15 head 1 does not close the column-0 chunk");
    check(lay.k_rms_at((int)max_l - 1, 3) +
                  PLANE4_RMS_KEY_STRIDE == lay.v_plane,
          "the last K rms slot does not end at the V plane");
    check(lay.v_rms_at((int)max_l - 1, 3) +
                  PLANE4_RMS_KEY_STRIDE == lay.bytes(),
          "the last V rms slot does not end at bytes()");
    check(lay.k_rms_at(16, 0) == lay.k_chunk_at(16, 0) + 4096,
          "key 16 does not start the next group's rms block");
    check(lay.k_rms_at(1, 0) - lay.k_rms_at(0, 0) == 4,
          "rms slots are not 4-byte words");

    // Sentinel: pack one row at each boundary token, then require that exactly
    // the code row (512 B) and the four 2-B rms slots changed -- nothing else.
    std::vector<uint8_t> bo(lay.bytes(), 0xAB);
    std::vector<uint8_t> changed(lay.bytes(), 0);
    const int ts[4] = {0, 15, 16, (int)max_l - 1};
    for (int ti = 0; ti < 4; ++ti) {
        const int t = ts[ti];
        float row[256];
        for (int d = 0; d < 256; ++d)
            row[d] = std::sin(0.013f * (float)(t * 256 + d)) * 1.7f +
                     0.25f * (float)((d + t) % 7);
        for (int h = 0; h < 4; ++h) {
            uint8_t codes[128];
            uint16_t rq = 0;
            pack_row_k4<256>(row, PLANE4_SEED, CB, codes, &rq);
            std::memcpy(bo.data() + lay.k_code_at(t, h), codes, 128);
            std::memcpy(bo.data() + lay.k_rms_at(t, h), &rq, 2);
            std::memset(changed.data() + lay.k_code_at(t, h), 1, 128);
            std::memset(changed.data() + lay.k_rms_at(t, h), 1, 2);
        }
    }
    int stray = 0;
    for (size_t b = 0; b < bo.size(); ++b) {
        // Only "a byte changed where nothing should have been written" is a
        // bug; a written byte that happens to equal the sentinel is not.
        if (!changed[b] && bo[b] != 0xAB) ++stray;
    }
    check(stray == 0, "%d bytes written outside the addressed slots", stray);
    check(lay.k_chunk_at(15, 0) != lay.k_chunk_at(16, 0),
          "keys 15 and 16 share a chunk");
    std::printf("  4 boundary rows wrote exactly %d B (4 x (512 + 8)); "
                "group 15|16 split OK\n", 4 * (512 + 8));

    // Batch append path: pack 2 rows at t0 = 16 (first key of the second RMS
    // block), leave 15 and 18 sentinel, and match the row-wise pack.
    {
        std::vector<uint8_t> p(lay.bytes(), 0xCD);
        float rows2[2 * 1024];
        for (int r = 0; r < 2; ++r)
            for (int d = 0; d < 1024; ++d)
                rows2[r * 1024 + d] =
                    std::cos(0.021f * (float)(r * 1024 + d)) * 2.0f;
        pack_plane(lay, rows2, 2, PLANE4_SEED, CB, p.data(), 16);
        int bad = 0;
        for (int r = 0; r < 2; ++r)
            for (int h = 0; h < 4; ++h) {
                uint8_t codes[128];
                uint16_t rq = 0;
                pack_row_k4<256>(rows2 + r * 1024 + h * 256, PLANE4_SEED, CB, codes,
                            &rq);
                bad += std::memcmp(p.data() + lay.k_code_at(16 + r, h),
                                   codes, 128) != 0;
                bad += load_rms16(p.data() + lay.k_rms_at(16 + r, h)) != rq;
            }
        for (int t : {15, 18}) {
            for (int h = 0; h < 4; ++h) {
                for (size_t b = 0; b < 128; ++b)
                    bad += p[lay.k_code_at(t, h) + b] != 0xCD;
                bad += p[lay.k_rms_at(t, h)] != 0xCD ||
                       p[lay.k_rms_at(t, h) + 1] != 0xCD;
            }
        }
        check(bad == 0, "t0=16 batch append: %d wrong/overwritten bytes", bad);
        std::printf("  batch append at t0=16 matches row pack; t=15/18 "
                    "untouched\n");
    }

    // Zero and sub-threshold vectors: zero codes, zero rms, zero output.
    {
        float zero[256] = {0.0f}, out[256];
        uint8_t codes[128];
        std::memset(codes, 0xEE, sizeof(codes));
        uint16_t rq = 0xFFFF;
        const float rms = pack_row_k4<256>(zero, PLANE4_SEED, CB, codes, &rq);
        int nz = 0;
        for (int b = 0; b < 128; ++b) nz += codes[b] != 0;
        check(rms == 0.0f && rq == 0 && nz == 0,
              "zero vector: rms=%g q=%u nonzero code bytes=%d", (double)rms, rq,
              nz);
        unpack_row4<256>(codes, rq, CB, out);
        int nz_out = 0;
        for (int d = 0; d < 256; ++d) nz_out += out[d] != 0.0f;
        check(nz_out == 0, "zero vector unpacked to %d nonzero values", nz_out);
    }
    {
        float tiny[256];
        for (int d = 0; d < 256; ++d) tiny[d] = 1e-9f;
        uint8_t codes[128];
        uint16_t rq = 0xFFFF;
        const float rms = pack_row_k4<256>(tiny, PLANE4_SEED, CB, codes, &rq);
        check(rms == 0.0f && rq == 0, "sub-threshold vector: rms=%g q=%u",
              (double)rms, rq);
    }

    // RMS field: round-trip and saturation.
    for (float r : {0.0f, 0.125f, 1.0f, 5.4f, 15.999f, 16.0f, 100.0f}) {
        const uint16_t q = rms_to_q16(r);
        const float back = q16_to_rms(q);
        check(std::fabs(back - std::min(r, 16.0f)) <=
                  0.5f * PLANE4_RMS_STEP + 1e-6f,
              "rms %g -> q %u -> %g is outside half a step", (double)r,
              q, (double)back);
    }
    check(rms_to_q16(100.0f) == 65535 && q16_to_rms(65535) == 16.0f,
          "rms saturation: q=%u, back=%g", rms_to_q16(100.0f),
          (double)q16_to_rms(65535));
    std::printf("  zero/tiny vector -> rms 0, codes 0, output 0; rms 16-bit "
                "saturates at 16.0\n");
}

// ===========================================================================
// 6. Full-plane pack/unpack: integrity, sentinels, timing (8426 x 4 heads).
// ===========================================================================
void test_plane_throughput() {
    section("full plane 8426 rows x 4 heads (OpenMP)");
    using namespace flm::tq4;
    constexpr int ROWS = 8426;
    constexpr size_t max_l = 8432; // multiple of 16; ROWS + 6 spare tokens
    const auto lay = Plane4Layout256x4::build(max_l);
    const size_t row_elems = (size_t)ROWS * 4 * 256;

    std::vector<float> krows(row_elems), vrows(row_elems);
    std::vector<float> kout(row_elems), vout(row_elems);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < row_elems; ++i) {
        krows[i] = bf16_round(nd(rng) * 1.2f);
        vrows[i] = bf16_round(nd(rng) * 3.0f);
    }

    std::vector<uint8_t> bo(lay.bytes() + 64, 0xAB);

    // The two planes are disjoint, so a K pack must leave every V byte alone.
    double t0 = omp_get_wtime();
    pack_plane(lay, krows.data(), ROWS, PLANE4_SEED, CB, bo.data());
    const double pack_k_s = omp_get_wtime() - t0;
    size_t untouched_v = 0;
    for (size_t b = lay.v_plane; b < lay.bytes(); ++b) untouched_v += bo[b] == 0xAB;
    check(untouched_v == lay.bytes() - lay.v_plane,
          "K pack wrote %zu bytes into the V plane",
          (lay.bytes() - lay.v_plane) - untouched_v);

    t0 = omp_get_wtime();
    pack_plane_v(lay, vrows.data(), ROWS, PLANE4_SEED, CB, bo.data());
    const double pack_v_s = omp_get_wtime() - t0;
    size_t tail_ok = 0;
    for (size_t b = lay.bytes(); b < bo.size(); ++b) tail_ok += bo[b] == 0xAB;
    check(tail_ok == 64, "%zu/64 bytes past the BO changed", 64 - tail_ok);

    // Tokens 8426..8431 are spare: their code rows and rms slots must still be
    // sentinel. This catches a row stride that rounds the loop up.
    int spare_bad = 0;
    for (int t = ROWS; t < (int)max_l; ++t) {
        for (int h = 0; h < 4; ++h) {
            // The last 16-key group has slots 10..15 free for t = 8426..8431.
            for (size_t b = 0; b < 128; ++b) {
                spare_bad += bo[lay.k_code_at(t, h) + b] != 0xAB;
                spare_bad += bo[lay.v_code_at(t, h) + b] != 0xAB;
            }
            for (size_t b = 0; b < 2; ++b) {
                spare_bad += bo[lay.k_rms_at(t, h) + b] != 0xAB;
                spare_bad += bo[lay.v_rms_at(t, h) + b] != 0xAB;
            }
        }
    }
    check(spare_bad == 0, "%d spare-token bytes were written", spare_bad);

    t0 = omp_get_wtime();
    unpack_plane(lay, bo.data(), ROWS, CB, kout.data());
    const double unpack_k_s = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    unpack_plane_v(lay, bo.data(), ROWS, CB, vout.data());
    const double unpack_v_s = omp_get_wtime() - t0;

    // Batch output must equal the row-wise path bit for bit, including the
    // 15/16 block boundary.
    int row_bad = 0;
    const int probes[6] = {0, 1, 15, 16, ROWS / 2, ROWS - 1};
    for (int pi = 0; pi < 6; ++pi) {
        const int t = probes[pi];
        for (int h = 0; h < 4; ++h) {
            float rec[256], rms_f = 0.0f;
            unpack_row4<256>(bo.data() + lay.k_code_at(t, h),
                        load_rms16(bo.data() + lay.k_rms_at(t, h)), CB, rec,
                        &rms_f);
            row_bad += std::memcmp(rec, kout.data() + (size_t)t * 1024 + h * 256,
                                   1024) != 0;
            unpack_row4<256>(bo.data() + lay.v_code_at(t, h),
                        load_rms16(bo.data() + lay.v_rms_at(t, h)), CB, rec);
            row_bad += std::memcmp(rec, vout.data() + (size_t)t * 1024 + h * 256,
                                   1024) != 0;
        }
    }
    check(row_bad == 0, "%d sampled rows differ between batch and row unpack",
          row_bad);

    // Reconstructing the bf16 input is the only quality claim here; the code
    // comparison at the top already pins the format.
    double sn = 0, se = 0, dot = 0, nn = 0;
    for (size_t i = 0; i < row_elems; ++i) {
        sn += (double)krows[i] * krows[i];
        se += (double)(krows[i] - kout[i]) * (double)(krows[i] - kout[i]);
        dot += (double)krows[i] * kout[i];
        nn += (double)kout[i] * kout[i];
    }
    const double cos = dot / std::sqrt(sn * nn);
    check(cos > 0.99, "full-plane K cos %.6f", cos);

    const double rows_total = 2.0 * 4.0 * ROWS;
    std::printf("  threads=%d rows=%d plane=%.2f MiB (1056 B/key)\n",
                omp_get_max_threads(), ROWS, lay.bytes() / 1048576.0);
    std::printf("  pack   K %7.1f ms  V %7.1f ms  (%.2f M row-packs, %.0f MB/s)\n",
                pack_k_s * 1e3, pack_v_s * 1e3, rows_total / 1e6,
                (2.0 * 512 * ROWS) / (pack_k_s + pack_v_s) / 1e6);
    std::printf("  unpack K %7.1f ms  V %7.1f ms  (same rows, %.0f MB/s)\n",
                unpack_k_s * 1e3, unpack_v_s * 1e3,
                (2.0 * 512 * ROWS) / (unpack_k_s + unpack_v_s) / 1e6);
    std::printf("  K cos vs bf16 staging %.6f; batch == row-wise unpack "
                "(%d probes)\n", cos, 12);

    // One-thread pass for scaling, and a repeated two-plane pass for the
    // steady-state number (first touch of the output buffers is counted above).
    const int saved = omp_get_max_threads();
    omp_set_num_threads(1);
    t0 = omp_get_wtime();
    pack_plane(lay, krows.data(), ROWS, PLANE4_SEED, CB, bo.data());
    pack_plane_v(lay, vrows.data(), ROWS, PLANE4_SEED, CB, bo.data());
    const double pack_1t = omp_get_wtime() - t0;
    t0 = omp_get_wtime();
    unpack_plane(lay, bo.data(), ROWS, CB, kout.data());
    unpack_plane_v(lay, bo.data(), ROWS, CB, vout.data());
    const double unpack_1t = omp_get_wtime() - t0;
    omp_set_num_threads(saved);

    double best_pack = 1e9, best_unpack = 1e9;
    for (int rep = 0; rep < 3; ++rep) {
        t0 = omp_get_wtime();
        pack_plane(lay, krows.data(), ROWS, PLANE4_SEED, CB, bo.data());
        pack_plane_v(lay, vrows.data(), ROWS, PLANE4_SEED, CB, bo.data());
        best_pack = std::min(best_pack, omp_get_wtime() - t0);
        t0 = omp_get_wtime();
        unpack_plane(lay, bo.data(), ROWS, CB, kout.data());
        unpack_plane_v(lay, bo.data(), ROWS, CB, vout.data());
        best_unpack = std::min(best_unpack, omp_get_wtime() - t0);
    }
    std::printf("  best of 3 (K+V): pack %.1f ms, unpack %.1f ms; "
                "1 thread: pack %.1f ms, unpack %.1f ms\n",
                best_pack * 1e3, best_unpack * 1e3, pack_1t * 1e3,
                unpack_1t * 1e3);
    check(best_pack < 5.0 && best_unpack < 5.0,
          "pack %.2f s / unpack %.2f s, expected about 1 s", best_pack,
          best_unpack);
}

// ===========================================================================
// 7. bf16 staging plane -> 4-bit plane (npu_attn_layer::to_packed/to_bf16).
// ===========================================================================
void test_bf16_staging() {
    section("bf16 staging <-> 4-bit plane");
    using namespace flm::tq4;

    constexpr int ROWS = 48;
    const auto lay = Plane4Layout256x4::build(64);
    const size_t row = PLANE4_HEADS * DIM;

    // A bf16 plane, laid out exactly like the engine's staging BO: K rows
    // first, then V, each [MAX_L][HEADS*DIM] of raw bf16 bits.
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> k((size_t)lay.max_l * row, 0x7fc0 /*NaN sentinel*/);
    std::vector<uint16_t> v((size_t)lay.max_l * row, 0x7fc0);
    auto to_bf16_bits = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    };
    for (int r = 0; r < ROWS; ++r)
        for (size_t c = 0; c < row; ++c) {
            k[(size_t)r * row + c] = to_bf16_bits(nd(rng));
            v[(size_t)r * row + c] = to_bf16_bits(nd(rng));
        }

    std::vector<uint8_t> bo(lay.bytes(), 0x5a);
    pack_plane_bf16(lay, k.data(), ROWS, PLANE4_SEED, CB, bo.data());
    pack_plane_v_bf16(lay, v.data(), ROWS, PLANE4_SEED, CB, bo.data());

    // Row-wise reference straight through pack_row_k4/pack_row_v4.
    std::vector<uint8_t> ref(lay.bytes(), 0x5a);
    for (int t = 0; t < ROWS; ++t)
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            float f[DIM];
            for (int c = 0; c < DIM; ++c) {
                uint32_t u = (uint32_t)k[(size_t)t * row + (size_t)h * DIM + c] << 16;
                std::memcpy(&f[c], &u, 4);
            }
            pack_row_k4<256>(f, PLANE4_SEED, CB, ref.data() + lay.k_code_at(t, h),
                        (uint16_t*)(ref.data() + lay.k_rms_at(t, h)));
            for (int c = 0; c < DIM; ++c) {
                uint32_t u = (uint32_t)v[(size_t)t * row + (size_t)h * DIM + c] << 16;
                std::memcpy(&f[c], &u, 4);
            }
            pack_row_v4<256>(f, PLANE4_SEED, CB, ref.data() + lay.v_code_at(t, h),
                        (uint16_t*)(ref.data() + lay.v_rms_at(t, h)));
        }
    size_t bad = 0;
    for (size_t i = 0; i < bo.size(); ++i) bad += bo[i] != ref[i];
    check(bad == 0, "batch pack from bf16 differs from row-wise pack in %zu B", bad);
    check(bo.size() == (size_t)lay.max_l * 1056,
          "the 4-bit plane is not 1056 B/key (got %zu B)", bo.size());
    check(bo.size() < (size_t)lay.max_l * 4096 / 3,
          "the 4-bit plane is not compressed about 4x");

    // Unpack and check the staging plane is only written up to ROWS rows and
    // the decoded rows track the input at the expected cosine.
    std::vector<uint16_t> k2((size_t)lay.max_l * row, 0x7fc0);
    std::vector<uint16_t> v2((size_t)lay.max_l * row, 0x7fc0);
    unpack_plane_bf16(lay, bo.data(), ROWS, CB, k2.data());
    unpack_plane_v_bf16(lay, bo.data(), ROWS, CB, v2.data());
    bool clean = true;
    for (int r = ROWS; r < (int)lay.max_l; ++r)
        for (size_t c = 0; c < row; ++c)
            clean &= k2[(size_t)r * row + c] == 0x7fc0 &&
                     v2[(size_t)r * row + c] == 0x7fc0;
    check(clean, "unpack wrote past the row count");

    double dot = 0, na = 0, nb = 0;
    auto from_bits = [](uint16_t b) {
        uint32_t u = (uint32_t)b << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    for (size_t i = 0; i < (size_t)ROWS * row; ++i) {
        const double a = from_bits(k[i]), b = from_bits(k2[i]);
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double cos = dot / std::sqrt(na * nb);
    check(cos > 0.99, "bf16 staging round-trip cos %.5f", cos);
    std::printf("  %d rows: batch pack byte-exact vs row-wise, region %.2f MiB "
                "(staging %.2f MiB), round-trip cos %.5f\n",
                ROWS, lay.bytes() / 1048576.0,
                (double)lay.max_l * 4096 / 1048576.0, cos);
}

// ===========================================================================
// 8. sub-range pack/unpack: the snapshot path (npu_attn_layer::read_rows /
//    write_rows after S1/S2). A snapshot covers [from, to) of a plane whose
//    other rows must not move by one byte, and both directions are called on a
//    live BO -- so every check here is "outside the range is bit-identical".
// ===========================================================================
void test_subrange() {
    section("sub-range pack/unpack (snapshot path)");
    using namespace flm::tq4;

    constexpr int ROWS = 40;                 // spans three 16-key groups
    const auto lay = Plane4Layout256x4::build(64);
    const size_t row = PLANE4_HEADS * DIM;

    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto bf16_bits = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    };
    // Two independent row sets: `a` fills the plane first, `b` is the snapshot.
    // Each is a staging plane: K rows, then V rows, like the engine's BO.
    const size_t plane_rows = (size_t)lay.max_l * row;
    std::vector<uint16_t> a(2 * plane_rows), b(2 * plane_rows);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = bf16_bits(nd(rng));
        b[i] = bf16_bits(nd(rng));
    }
    const uint16_t* ak = a.data();
    const uint16_t* av = a.data() + plane_rows;
    const uint16_t* bk = b.data();
    const uint16_t* bv = b.data() + plane_rows;

    // Reference planes: `full_a` packed from a, `full_b` from b.
    std::vector<uint8_t> full_a(lay.bytes(), 0x5a), full_b(lay.bytes(), 0x5a);
    pack_plane_bf16(lay, ak, ROWS, PLANE4_SEED, CB, full_a.data());
    pack_plane_v_bf16(lay, av, ROWS, PLANE4_SEED, CB, full_a.data());
    pack_plane_bf16(lay, bk, ROWS, PLANE4_SEED, CB, full_b.data());
    pack_plane_v_bf16(lay, bv, ROWS, PLANE4_SEED, CB, full_b.data());

    // FNV-1a over one key's bytes in one plane, the granularity a neighbour
    // check needs (a whole-group write would change other keys only).
    auto row_hash = [&](const std::vector<uint8_t>& bo, int t) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int h4 = 0; h4 < PLANE4_HEADS; ++h4)
            for (size_t i = 0; i < PLANE4_CODE_BYTES; ++i) {
                h = (h ^ bo[lay.k_code_at(t, h4) + i]) * 0x100000001b3ull;
                h = (h ^ bo[lay.v_code_at(t, h4) + i]) * 0x100000001b3ull;
            }
        for (int h4 = 0; h4 < PLANE4_HEADS; ++h4)
            for (size_t i = 0; i < PLANE4_RMS_KEY_STRIDE; ++i) {
                h = (h ^ bo[lay.k_rms_at(t, h4) + i]) * 0x100000001b3ull;
                h = (h ^ bo[lay.v_rms_at(t, h4) + i]) * 0x100000001b3ull;
            }
        return h;
    };

    const int starts[] = {0, 1, 15, 16, 17};
    const int lens[]   = {1, 8, 16};
    int cases = 0, sentinel_cases = 0;
    size_t rt_rms_moved = 0, rt_rms_slots = 0, rt_rms_n = 0;
    size_t rt_code_moved = 0, rt_code_bytes = 0;
    double rt_rms_min = 1e9, rt_rms_max = -1e9, rt_rms_sum = 0.0;
    uint64_t checked_neighbour_rows = 0;

    for (int t0 : starts)
        for (int n : lens) {
            if (t0 + n > ROWS) continue;
            ++cases;

            // --- expected: full_a everywhere except [t0, t0+n) from full_b ---
            std::vector<uint8_t> want = full_a;
            for (int t = t0; t < t0 + n; ++t)
                for (int h4 = 0; h4 < PLANE4_HEADS; ++h4) {
                    std::memcpy(&want[lay.k_code_at(t, h4)], &full_b[lay.k_code_at(t, h4)], PLANE4_CODE_BYTES);
                    std::memcpy(&want[lay.v_code_at(t, h4)], &full_b[lay.v_code_at(t, h4)], PLANE4_CODE_BYTES);
                    std::memcpy(&want[lay.k_rms_at(t, h4)], &full_b[lay.k_rms_at(t, h4)], PLANE4_RMS_KEY_STRIDE);
                    std::memcpy(&want[lay.v_rms_at(t, h4)], &full_b[lay.v_rms_at(t, h4)], PLANE4_RMS_KEY_STRIDE);
                }
            check(want != full_a && want != full_b,
                  "t0=%d n=%d: the expected plane equals one of its sources -- the check would be vacuous", t0, n);

            // --- the call under test: sub-range pack into a live BO ---
            std::vector<uint8_t> bo = full_a;
            pack_plane_bf16(lay, bk + (size_t)t0 * row, n, PLANE4_SEED, CB, bo.data(), t0);
            pack_plane_v_bf16(lay, bv + (size_t)t0 * row, n, PLANE4_SEED, CB, bo.data(), t0);
            check(bo == want, "t0=%d n=%d: sub-range pack is not full_a + full_b[t0,t0+n)", t0, n);

            // --- neighbours: every row hash outside the range is unchanged ---
            uint64_t moved = 0;
            for (int t = 0; t < (int)lay.max_l; ++t) {
                if (t >= t0 && t < t0 + n) continue;
                moved += row_hash(bo, t) != row_hash(full_a, t);
                ++checked_neighbour_rows;
            }
            check(moved == 0, "t0=%d n=%d: %llu rows outside the range changed",
                  t0, n, (unsigned long long)moved);

            // --- sentinel: one sub-range into a fresh BO, nothing else written ---
            ++sentinel_cases;
            std::vector<uint8_t> s(lay.bytes(), 0x5a);
            pack_plane_bf16(lay, bk + (size_t)t0 * row, n, PLANE4_SEED, CB, s.data(), t0);
            pack_plane_v_bf16(lay, bv + (size_t)t0 * row, n, PLANE4_SEED, CB, s.data(), t0);
            size_t stray = 0;
            for (int t = 0; t < (int)lay.max_l; ++t) {
                if (t >= t0 && t < t0 + n) continue;
                for (int h4 = 0; h4 < PLANE4_HEADS; ++h4) {
                    for (size_t i = 0; i < PLANE4_CODE_BYTES; ++i)
                        stray += s[lay.k_code_at(t, h4) + i] != 0x5a ||
                                 s[lay.v_code_at(t, h4) + i] != 0x5a;
                    for (size_t i = 0; i < PLANE4_RMS_KEY_STRIDE; ++i)
                        stray += s[lay.k_rms_at(t, h4) + i] != 0x5a ||
                                 s[lay.v_rms_at(t, h4) + i] != 0x5a;
                }
            }
            check(stray == 0, "t0=%d n=%d: %zu sentinel bytes outside the range were written", t0, n, stray);

            // --- idempotence: pack is a pure function of the bf16 rows (same
            // input, same bytes), and a pack -> unpack -> pack round trip
            // moves no code byte at all. (The RMS slot is recomputed from the
            // decoded row, so it moves by a fraction of a percent; the codes --
            // what the kernel's LUT reads -- do not move, measured below.)
            std::vector<uint8_t> pure = full_a;
            pack_plane_bf16(lay, bk + (size_t)t0 * row, n, PLANE4_SEED, CB, pure.data(), t0);
            pack_plane_v_bf16(lay, bv + (size_t)t0 * row, n, PLANE4_SEED, CB, pure.data(), t0);
            check(pure == bo, "t0=%d n=%d: packing the same rows twice is not byte-identical", t0, n);

            std::vector<uint16_t> kd((size_t)n * row), vd((size_t)n * row);
            unpack_plane_bf16(lay, bo.data(), n, CB, kd.data(), t0);
            unpack_plane_v_bf16(lay, bo.data(), n, CB, vd.data(), t0);
            std::vector<uint8_t> again = bo;
            pack_plane_bf16(lay, kd.data(), n, PLANE4_SEED, CB, again.data(), t0);
            pack_plane_v_bf16(lay, vd.data(), n, PLANE4_SEED, CB, again.data(), t0);
            size_t code_moved = 0, rms_moved = 0;
            for (int t = t0; t < t0 + n; ++t)
                for (int h4 = 0; h4 < PLANE4_HEADS; ++h4) {
                    for (size_t i = 0; i < PLANE4_CODE_BYTES; ++i)
                        code_moved += again[lay.k_code_at(t, h4) + i] != bo[lay.k_code_at(t, h4) + i] ||
                                      again[lay.v_code_at(t, h4) + i] != bo[lay.v_code_at(t, h4) + i];
                    for (int plane = 0; plane < 2; ++plane) {
                        const size_t at = plane ? lay.v_rms_at(t, h4) : lay.k_rms_at(t, h4);
                        const size_t q1 = load_rms16(&bo[at]), q2 = load_rms16(&again[at]);
                        rms_moved += q1 != q2;
                        if (q1 > 0) {
                            const double ratio = (double)q2 / (double)q1;
                            rt_rms_min = std::min(rt_rms_min, ratio);
                            rt_rms_max = std::max(rt_rms_max, ratio);
                            rt_rms_sum += ratio;
                            ++rt_rms_n;
                        }
                    }
                }
            check(code_moved == 0, "t0=%d n=%d: a pack->unpack->pack round trip moved %zu code bytes", t0, n, code_moved);
            rt_code_moved += code_moved;
            rt_code_bytes += (size_t)2 * (size_t)n * PLANE4_HEADS * PLANE4_CODE_BYTES;
            rt_rms_moved += rms_moved;
            rt_rms_slots += (size_t)2 * (size_t)n * PLANE4_HEADS;
        }
    // The RMS is re-derived from the decoded row, whose second moment is the
    // codebook's (0.988), so a round trip rescales a row by 0.4% on average and the
    // per-head spread is the 256-sample noise of that second moment. The bound
    // is deliberately loose: what the engine's correctness rests on is the code
    // stream below, which does not move at all.
    check(rt_rms_n > 0 && rt_rms_min > 0.9 && rt_rms_max < 1.1,
          "a round trip rescales a row by [%.4f, %.4f], expected about 1", rt_rms_min, rt_rms_max);
    std::printf("  %d sub-ranges over t0 in {0,1,15,16,17}, n in {1,8,16}: "
                "byte-exact against a full-plane reference, %d sentinel planes, "
                "%llu neighbour row hashes unchanged\n",
                cases, sentinel_cases, (unsigned long long)checked_neighbour_rows);
    std::printf("  idempotence: same rows twice -> identical bytes; "
                "pack->unpack->pack: %zu/%zu code bytes moved, %zu/%zu rms "
                "slots re-derived (ratio %.4f..%.4f, mean %.4f -- codebook "
                "second moment, not this code)\n",
                rt_code_moved, rt_code_bytes, rt_rms_moved, rt_rms_slots,
                rt_rms_min, rt_rms_max,
                rt_rms_n ? rt_rms_sum / (double)rt_rms_n : 1.0);

    // --- edges in the sub-range path: a zero row, and a row at rms = 16 ---
    {
        std::vector<uint16_t> zero((size_t)row, 0), out((size_t)row, 0x7fc0);
        std::vector<uint8_t> bo(lay.bytes(), 0x5a);
        pack_plane_bf16(lay, zero.data(), 1, PLANE4_SEED, CB, bo.data(), 17);
        pack_plane_v_bf16(lay, zero.data(), 1, PLANE4_SEED, CB, bo.data(), 17);
        unpack_plane_bf16(lay, bo.data(), 1, CB, out.data(), 17);
        // -0.0 is a legitimate encoding of zero: compare the magnitude bits.
        bool all_zero = true;
        for (size_t i = 0; i < row; ++i) all_zero &= (out[i] & 0x7fffu) == 0;
        check(all_zero, "a zero row does not decode to zeros (rms 0)");
        check(load_rms16(bo.data() + lay.k_rms_at(17, 0)) == 0, "a zero row does not encode rms 0");
        // the neighbours of key 17 inside its own group are untouched
        bool neighbours = bo[lay.k_code_at(16, 0)] == 0x5a &&
                          bo[lay.k_code_at(18, 0)] == 0x5a &&
                          bo[lay.v_rms_at(31, 3)] == 0x5a;
        check(neighbours, "a one-row sub-range touched a neighbour in the same 16-key group");

        // rms at the top of the 16-bit scale: the largest value the field holds
        std::vector<uint16_t> big((size_t)row);
        auto bf16_of = [](float f) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            return (uint16_t)(u >> 16);
        };
        for (size_t i = 0; i < row; ++i) big[i] = bf16_of(40.0f);
        std::vector<uint8_t> bob(lay.bytes(), 0x5a);
        pack_plane_bf16(lay, big.data(), 1, PLANE4_SEED, CB, bob.data(), 16);
        const uint16_t q = load_rms16(bob.data() + lay.k_rms_at(16, 0));
        check(q == 65535, "an out-of-range row does not clamp rms to 65535 (got %u)", (unsigned)q);
        unpack_plane_bf16(lay, bob.data(), 1, CB, out.data(), 16);
        float scale = q16_to_rms(q);
        check(scale == 16.0f, "rms 65535 does not decode to 16.0 (got %f)", (double)scale);
        bool finite = true;
        for (size_t i = 0; i < row; ++i) {
            uint32_t u = (uint32_t)out[i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            finite &= std::isfinite(f);
        }
        check(finite, "the clamped row decoded to a non-finite value");
        std::printf("  edges: zero row -> rms 0 -> exact zeros; rms clamps to 65535 "
                    "(scale %.1f), neighbours in the same group untouched\n", (double)scale);
    }
}

// ===========================================================================
// 9. Geometry-parameterised checks over the shared codec:
//    Qwen3.8 (256 x 4, 2 cols, 1056 B/key), Qwen4 (256 x 2, 1 col,
//    528 B/key) and synthetic 128 x 2 / 128 x 4 geometries.
// ===========================================================================
template <int DH, int KVH>
void test_geometry_layout(const char* label, size_t key_bytes_per_plane,
                          size_t cols) {
    using Lay = flm::tq4::plane4_layout<DH, KVH>;
    section("geometry layout / addressing");
    check(Lay::NUM_COLS == cols, "%s: NUM_COLS=%d, want %zu", label,
          Lay::NUM_COLS, cols);
    check(Lay::KEY_BYTES == key_bytes_per_plane,
          "%s: KEY_BYTES=%zu, want %zu", label, Lay::KEY_BYTES,
          key_bytes_per_plane);
    check(Lay::LAYER_KEY_BYTES == 2 * key_bytes_per_plane,
          "%s: K+V=%zu, want %zu", label, Lay::LAYER_KEY_BYTES,
          2 * key_bytes_per_plane);
    check(Lay::GROUP_BYTES == cols * Lay::CHUNK_BYTES &&
              Lay::KEY_BYTES * Lay::CHUNK_KEYS == Lay::GROUP_BYTES,
          "%s: group/key byte arithmetic inconsistent", label);

    for (size_t max_l : {size_t(32), size_t(64)}) {
        const auto lay = Lay::build(max_l);
        check(lay.bytes() == max_l * Lay::LAYER_KEY_BYTES &&
                  lay.k_plane == 0 &&
                  lay.v_plane == max_l * Lay::KEY_BYTES &&
                  lay.bytes() == 2 * max_l * Lay::KEY_BYTES,
              "%s: max_l=%zu bases %zu/%zu total %zu", label, max_l,
              lay.k_plane, lay.v_plane, lay.bytes());
        std::vector<uint8_t> hits(lay.bytes(), 0);
        for (int t = 0; t < (int)max_l; ++t) {
            for (int h = 0; h < KVH; ++h) {
                const size_t kc = lay.k_code_at(t, h);
                const size_t vc = lay.v_code_at(t, h);
                for (size_t b = 0; b < Lay::CODE_BYTES; ++b) {
                    hits[kc + b]++;
                    hits[vc + b]++;
                }
                for (size_t b = 0; b < Lay::RMS_KEY_STRIDE; ++b) {
                    hits[lay.k_rms_at(t, h) + b]++;
                    hits[lay.v_rms_at(t, h) + b]++;
                }
            }
        }
        bool once = true;
        for (size_t b = 0; b < hits.size(); ++b)
            if (hits[b] != 1) once = false;
        check(once, "%s: max_l=%zu regions do not tile the BO exactly", label,
              max_l);
        for (int c = 0; c < Lay::NUM_COLS; ++c) {
            check(lay.k_chunk_at(0, c) == (size_t)c * Lay::CHUNK_BYTES &&
                      lay.k_rms_chunk_at(0, c) ==
                          lay.k_chunk_at(0, c) + Lay::CHUNK_CODE_BYTES,
                  "%s: chunk/rms contract wrong for col %d", label, c);
            check(lay.k_chunk_at((int)max_l - 1, c) + Lay::CHUNK_BYTES <=
                      lay.v_plane,
                  "%s: K chunk overruns the K plane (col %d)", label, c);
        }
        check(lay.k_chunk_at(16, 0) == Lay::GROUP_BYTES &&
                  lay.k_chunk_at(17, Lay::NUM_COLS - 1) ==
                      Lay::GROUP_BYTES +
                          (size_t)(Lay::NUM_COLS - 1) * Lay::CHUNK_BYTES,
              "%s: chunk(t,col) is not group*GROUP + col*CHUNK", label);
        check(lay.k_chunk_at((int)max_l - 1, Lay::NUM_COLS - 1) +
                      Lay::CHUNK_BYTES ==
                  lay.v_plane &&
                  lay.v_chunk_at((int)max_l - 1, Lay::NUM_COLS - 1) +
                      Lay::CHUNK_BYTES ==
                  lay.bytes(),
              "%s: last chunks do not close the planes", label);
        check(lay.k_plane % 64 == 0 && lay.v_plane % 64 == 0 &&
                  lay.bytes() % 64 == 0,
              "%s: plane bases / total are not 64-B aligned", label);
        for (int t : {0, 1, 15, 16, (int)max_l - 1}) {
            check(lay.k_chunk_at(t, 0) % 64 == 0 &&
                      lay.v_chunk_at(t, 0) % 64 == 0 &&
                      lay.k_rms_chunk_at(t, 0) % 64 == 0,
                  "%s: chunk/rms block is not 64-B aligned", label);
            for (int h = 0; h < KVH; ++h)
                check(lay.k_code_at(t, h) % 64 == 0 &&
                          lay.v_code_at(t, h) % 64 == 0 &&
                          lay.k_rms_at(t, h) % 4 == 0 &&
                          lay.v_rms_at(t, h) % 4 == 0,
                      "%s: t=%d h=%d code/rms alignment wrong", label, t, h);
        }
    }
    bool threw = false;
    try {
        (void)Lay::build(8426);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "%s: build(8426) did not reject MAX_L %% 16 != 0", label);
    std::printf("  %s: %d heads, %d cols, chunk %zu B, group %zu B, "
                "%zu B/key/plane, %zu B/key K+V\n",
                label, KVH, Lay::NUM_COLS, Lay::CHUNK_BYTES,
                Lay::GROUP_BYTES, Lay::KEY_BYTES, Lay::LAYER_KEY_BYTES);
}

template <int DH, int KVH>
void test_geometry_golden(const char* label) {
    using Lay = flm::tq4::plane4_layout<DH, KVH>;
    section("geometry golden bytes / nibble order");
    float v[DH];
    for (int d = 0; d < DH; ++d)
        v[d] = 1.6f * ((d & 1) ? 0.0f : ((d & 2) ? -1.0f : 1.0f));
    uint8_t codes[DH / 2];
    uint16_t rq = 0;
    const float rms = flm::tq4::pack_row_k4<DH>(
        v, flm::tq4::SEED, flm::tq4::CB, codes, &rq);
    if constexpr (DH == 256) {
        static const uint8_t GOLD[128] = {
            0xdd, 0x55, 0xbb, 0x88, 0x44, 0x77, 0xaa, 0x77,
            0x55, 0x55, 0x55, 0xbb, 0xcc, 0x77, 0x44, 0x44,
            0xcc, 0xcc, 0xee, 0xee, 0xbb, 0xbb, 0xbb, 0x11,
            0x77, 0x44, 0xcc, 0xaa, 0x55, 0x88, 0x33, 0x55,
            0x22, 0xcc, 0x77, 0xcc, 0xbb, 0xbb, 0x88, 0xdd,
            0xee, 0xcc, 0x22, 0x44, 0xdd, 0x55, 0x88, 0x55,
            0x33, 0x55, 0x88, 0xbb, 0xaa, 0x22, 0x77, 0xaa,
            0x33, 0xdd, 0xbb, 0xbb, 0x44, 0xaa, 0xaa, 0x44,
            0xdd, 0x88, 0x88, 0x88, 0xee, 0x11, 0xcc, 0xcc,
            0x55, 0x88, 0x88, 0x55, 0xff, 0x44, 0x77, 0xaa,
            0xcc, 0x44, 0x77, 0xaa, 0x55, 0x88, 0x33, 0x55,
            0x77, 0x77, 0xaa, 0xaa, 0x55, 0xbb, 0x55, 0xbb,
            0xee, 0xcc, 0xcc, 0x44, 0x88, 0x55, 0x33, 0x55,
            0x22, 0x77, 0x77, 0x77, 0xbb, 0xbb, 0x88, 0x33,
            0xbb, 0x11, 0x33, 0x33, 0x77, 0x77, 0x77, 0x77,
            0x55, 0xdd, 0x55, 0x33, 0xcc, 0x44, 0x44, 0x77,
        };
        check(std::memcmp(codes, GOLD, sizeof(GOLD)) == 0,
              "%s: code row != pinned golden", label);
    } else if constexpr (DH == 128) {
        static const uint8_t GOLD128[64] = {
            0xee, 0x77, 0xaa, 0x88, 0xaa, 0x22, 0xcc, 0xaa,
            0x55, 0x77, 0x77, 0x88, 0xff, 0x55, 0x55, 0x77,
            0xdd, 0x88, 0xcc, 0xdd, 0x88, 0xaa, 0x77, 0x22,
            0x77, 0x55, 0xcc, 0xaa, 0x55, 0xaa, 0x33, 0x88,
            0x88, 0xdd, 0xaa, 0x88, 0xaa, 0x88, 0x55, 0xaa,
            0x88, 0xaa, 0x33, 0x55, 0xdd, 0x88, 0x88, 0x33,
            0x77, 0x22, 0x55, 0x77, 0x88, 0x33, 0x77, 0x88,
            0x33, 0xee, 0x88, 0x77, 0x88, 0x77, 0x77, 0x55,
        };
        check(std::memcmp(codes, GOLD128, sizeof(GOLD128)) == 0,
              "%s: 128-dim code row != pinned golden", label);
    }
    double vd[DH], rot[DH];
    double ss = 0.0;
    for (int d = 0; d < DH; ++d) {
        vd[d] = v[d];
        ss += (double)v[d] * (double)v[d];
    }
    const double ref_rms = std::sqrt(ss / (double)DH);
    check(std::fabs((double)rms - ref_rms) < 1e-6,
          "%s: packed rms %.9f != reference %.9f", label, (double)rms,
          ref_rms);
    check(rq == ref_rms16(ref_rms), "%s: rms16 %u != reference %u", label, rq,
          ref_rms16(ref_rms));
    for (int d = 0; d < DH; ++d) vd[d] /= ref_rms;
    ref_to_domain(vd, DH, flm::tq4::SEED, rot);
    int code_mismatch = 0;
    for (int d = 0; d < DH; ++d) {
        const int got = (codes[d >> 1] >> (4 * (d & 1))) & 0xF;
        const int want = ref_nearest(flm::tq4::CB, rot[d]);
        if (got != want) ++code_mismatch;
    }
    check(code_mismatch == 0, "%s: %d/%d codes disagree with reference",
          label, code_mismatch, DH);

    // Nibble order + RMS quantiser on a single rotated spike.
    for (int j : {DH / 4, DH - 2}) {
        double u[DH] = {0.0}, vv[DH];
        u[j] = 2.0;
        ref_from_domain(u, DH, flm::tq4::SEED, vv);
        float fv[DH];
        for (int d = 0; d < DH; ++d) fv[d] = (float)vv[d];
        uint8_t sc[DH / 2];
        uint16_t srq = 0;
        flm::tq4::pack_row_k4<DH>(fv, flm::tq4::SEED, flm::tq4::CB, sc, &srq);
        int bad = 0;
        for (int b = 0; b < DH / 2; ++b) {
            const uint8_t want =
                (b == j / 2) ? ((j & 1) ? 0xF8 : 0x8F) : 0x88;
            if (sc[b] != want) ++bad;
        }
        check(bad == 0, "%s: spike j=%d, %d bytes wrong", label, j, bad);
        check(srq == ref_rms16(2.0 / std::sqrt((double)DH)),
              "%s: spike j=%d rms q=%u", label, j, srq);
    }
    (void)Lay::build(32);
    // V uses the identical format.
    uint8_t vcodes[DH / 2];
    uint16_t vrq = 0;
    const float vrms = flm::tq4::pack_row_v4<DH>(
        v, flm::tq4::SEED, flm::tq4::CB, vcodes, &vrq);
    check(vrms == rms && vrq == rq &&
              std::memcmp(vcodes, codes, sizeof(codes)) == 0,
          "%s: pack_row_v4 differs from pack_row_k4", label);
    std::printf("  %s: golden + independent reference OK (rms q=0x%04x)\n",
                label, rq);
}

template <int DH, int KVH>
void test_geometry_roundtrip(const char* label) {
    section("geometry round-trip (bf16 truth)");
    std::mt19937 rng(11 + DH + KVH * 7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<double> ud(0.8, 5.4);
    double sn = 0, se = 0, dot = 0, nn = 0;
    int nvec = 0;
    for (int it = 0; it < 600; ++it) {
        float v[DH], ref[DH], rec[DH];
        double ss = 0.0;
        for (int d = 0; d < DH; ++d) {
            v[d] = nd(rng);
            ss += (double)v[d] * (double)v[d];
        }
        const double target = ud(rng);
        const double scale = target / std::sqrt(ss / (double)DH);
        for (int d = 0; d < DH; ++d) {
            ref[d] = bf16_round(v[d] * (float)scale);
            v[d] = ref[d];
        }
        uint8_t codes[DH / 2];
        uint16_t rq = 0;
        flm::tq4::pack_row_k4<DH>(v, flm::tq4::SEED, flm::tq4::CB, codes, &rq);
        flm::tq4::unpack_row4<DH>(codes, rq, flm::tq4::CB, rec);
        for (int d = 0; d < DH; ++d) {
            sn += (double)ref[d] * (double)ref[d];
            se += (double)(ref[d] - rec[d]) * (double)(ref[d] - rec[d]);
            dot += (double)ref[d] * (double)rec[d];
            nn += (double)rec[d] * (double)rec[d];
        }
        ++nvec;
    }
    const double snr = 10.0 * std::log10(sn / (se + 1e-300));
    const double cos = dot / std::sqrt((sn + 1e-300) * (nn + 1e-300));
    check(snr >= 18.0, "%s: SNR %.2f dB too low", label, snr);
    check(cos >= 0.994, "%s: cos %.6f too low", label, cos);
    std::printf("  %s: %d vecs, SNR %.2f dB, cos %.6f\n", label, nvec, snr,
                cos);
}

template <int DH, int KVH>
void test_geometry_boundaries(const char* label) {
    using Lay = flm::tq4::plane4_layout<DH, KVH>;
    section("geometry boundaries / zero / sentinel");
    constexpr size_t max_l = 64;
    const auto lay = Lay::build(max_l);
    check(lay.k_rms_at(1, 0) - lay.k_rms_at(0, 0) == 4,
          "%s: rms slots are not 4-byte words", label);
    check(lay.k_rms_at(15, KVH - 1) + Lay::RMS_KEY_STRIDE ==
              lay.k_chunk_at(15, Lay::NUM_COLS - 1) + Lay::CHUNK_BYTES,
          "%s: last key/head does not close the last chunk", label);
    check(lay.k_rms_at((int)max_l - 1, KVH - 1) + Lay::RMS_KEY_STRIDE ==
              lay.v_plane &&
              lay.v_rms_at((int)max_l - 1, KVH - 1) + Lay::RMS_KEY_STRIDE ==
                  lay.bytes(),
          "%s: last rms slot does not close the plane/BO", label);

    std::vector<uint8_t> bo(lay.bytes(), 0xAB);
    std::vector<uint8_t> changed(lay.bytes(), 0);
    const int ts[4] = {0, 15, 16, (int)max_l - 1};
    for (int ti = 0; ti < 4; ++ti) {
        const int t = ts[ti];
        float row[DH];
        for (int d = 0; d < DH; ++d)
            row[d] = std::sin(0.013f * (float)(t * DH + d)) * 1.7f +
                     0.25f * (float)((d + t) % 7);
        for (int h = 0; h < KVH; ++h) {
            uint8_t codes[DH / 2];
            uint16_t rq = 0;
            flm::tq4::pack_row_k4<DH>(row, flm::tq4::SEED, flm::tq4::CB, codes,
                                      &rq);
            std::memcpy(bo.data() + lay.k_code_at(t, h), codes, DH / 2);
            flm::tq4::store_rms16(bo.data() + lay.k_rms_at(t, h), rq);
            std::memset(changed.data() + lay.k_code_at(t, h), 1, DH / 2);
            std::memset(changed.data() + lay.k_rms_at(t, h), 1, 2);
        }
    }
    int stray = 0;
    for (size_t b = 0; b < bo.size(); ++b)
        if (!changed[b] && bo[b] != 0xAB) ++stray;
    check(stray == 0, "%s: %d bytes written outside addressed slots", label,
          stray);

    // Zero and sub-threshold vectors.
    float zero[DH] = {0.0f}, out[DH];
    uint8_t zc[DH / 2];
    std::memset(zc, 0xEE, sizeof(zc));
    uint16_t zrq = 0xFFFF;
    const float zrms =
        flm::tq4::pack_row_k4<DH>(zero, flm::tq4::SEED, flm::tq4::CB, zc, &zrq);
    int nz = 0;
    for (int b = 0; b < DH / 2; ++b) nz += zc[b] != 0;
    check(zrms == 0.0f && zrq == 0 && nz == 0,
          "%s: zero vector rms=%g q=%u nonzero=%d", label, (double)zrms, zrq,
          nz);
    flm::tq4::unpack_row4<DH>(zc, zrq, flm::tq4::CB, out);
    int nz_out = 0;
    for (int d = 0; d < DH; ++d) nz_out += out[d] != 0.0f;
    check(nz_out == 0, "%s: zero vector unpacked to %d nonzero", label,
          nz_out);
    check(flm::tq4::rms_to_q16(100.0f) == 65535 &&
              flm::tq4::q16_to_rms(65535) == 16.0f,
          "%s: rms 16-bit saturation wrong", label);
    std::printf("  %s: 4 boundary rows wrote exactly %d B, no stray bytes\n",
                label, 4 * KVH * (DH / 2 + 2));
}

template <int DH, int KVH>
void test_geometry_bf16_staging(const char* label) {
    using Lay = flm::tq4::plane4_layout<DH, KVH>;
    section("geometry bf16 staging <-> 4-bit plane");
    constexpr int ROWS = 40;
    const auto lay = Lay::build(64);
    constexpr size_t row = (size_t)KVH * DH;
    std::mt19937 rng(17 + DH + KVH);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> k((size_t)lay.max_l * row, 0x7fc0);
    std::vector<uint16_t> v((size_t)lay.max_l * row, 0x7fc0);
    for (int r = 0; r < ROWS; ++r)
        for (size_t c = 0; c < row; ++c) {
            k[(size_t)r * row + c] =
                flm::tq4::float_to_bf16_bits(nd(rng));
            v[(size_t)r * row + c] =
                flm::tq4::float_to_bf16_bits(nd(rng));
        }
    std::vector<uint8_t> bo(lay.bytes(), 0x5a);
    flm::tq4::pack_plane_bf16(lay, k.data(), ROWS, flm::tq4::SEED,
                              flm::tq4::CB, bo.data());
    flm::tq4::pack_plane_v_bf16(lay, v.data(), ROWS, flm::tq4::SEED,
                                flm::tq4::CB, bo.data());
    std::vector<uint8_t> ref(lay.bytes(), 0x5a);
    for (int t = 0; t < ROWS; ++t)
        for (int h = 0; h < KVH; ++h) {
            float f[DH];
            for (int c = 0; c < DH; ++c)
                f[c] = flm::tq4::bf16_bits_to_float(
                    k[(size_t)t * row + (size_t)h * DH + c]);
            uint16_t rq = 0;
            flm::tq4::pack_row_k4<DH>(f, flm::tq4::SEED, flm::tq4::CB,
                                      ref.data() + lay.k_code_at(t, h), &rq);
            flm::tq4::store_rms16(ref.data() + lay.k_rms_at(t, h), rq);
            for (int c = 0; c < DH; ++c)
                f[c] = flm::tq4::bf16_bits_to_float(
                    v[(size_t)t * row + (size_t)h * DH + c]);
            flm::tq4::pack_row_v4<DH>(f, flm::tq4::SEED, flm::tq4::CB,
                                      ref.data() + lay.v_code_at(t, h), &rq);
            flm::tq4::store_rms16(ref.data() + lay.v_rms_at(t, h), rq);
        }
    size_t bad = 0;
    for (size_t i = 0; i < bo.size(); ++i) bad += bo[i] != ref[i];
    check(bad == 0, "%s: batch bf16 pack != row-wise (%zu B)", label, bad);
    check(bo.size() == (size_t)lay.max_l * Lay::LAYER_KEY_BYTES,
          "%s: plane is not %zu B/key", label, Lay::LAYER_KEY_BYTES);
    std::vector<uint16_t> k2((size_t)lay.max_l * row, 0x7fc0);
    std::vector<uint16_t> v2((size_t)lay.max_l * row, 0x7fc0);
    flm::tq4::unpack_plane_bf16(lay, bo.data(), ROWS, flm::tq4::CB, k2.data());
    flm::tq4::unpack_plane_v_bf16(lay, bo.data(), ROWS, flm::tq4::CB, v2.data());
    bool clean = true;
    for (int r = ROWS; r < (int)lay.max_l; ++r)
        for (size_t c = 0; c < row; ++c)
            clean &= k2[(size_t)r * row + c] == 0x7fc0 &&
                     v2[(size_t)r * row + c] == 0x7fc0;
    check(clean, "%s: unpack wrote past ROWS", label);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < (size_t)ROWS * row; ++i) {
        const double a = flm::tq4::bf16_bits_to_float(k[i]);
        const double b = flm::tq4::bf16_bits_to_float(k2[i]);
        dot += a * b; na += a * a; nb += b * b;
    }
    const double cos = dot / std::sqrt(na * nb);
    check(cos > 0.99, "%s: staging round-trip cos %.5f", label, cos);
    std::printf("  %s: %d rows batch == row-wise, round-trip cos %.5f\n",
                label, ROWS, cos);
}

template <int DH, int KVH>
void test_geometry_subrange(const char* label) {
    using Lay = flm::tq4::plane4_layout<DH, KVH>;
    section("geometry sub-range pack/unpack (snapshot path)");
    constexpr int ROWS = 40;
    const auto lay = Lay::build(64);
    constexpr size_t row = (size_t)KVH * DH;
    std::mt19937 rng(23 + DH + KVH);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t plane_rows = (size_t)lay.max_l * row;
    std::vector<uint16_t> a(2 * plane_rows), b(2 * plane_rows);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = flm::tq4::float_to_bf16_bits(nd(rng));
        b[i] = flm::tq4::float_to_bf16_bits(nd(rng));
    }
    const uint16_t* ak = a.data();
    const uint16_t* av = a.data() + plane_rows;
    const uint16_t* bk = b.data();
    const uint16_t* bv = b.data() + plane_rows;
    std::vector<uint8_t> full_a(lay.bytes(), 0x5a), full_b(lay.bytes(), 0x5a);
    flm::tq4::pack_plane_bf16(lay, ak, ROWS, flm::tq4::SEED, flm::tq4::CB,
                              full_a.data());
    flm::tq4::pack_plane_v_bf16(lay, av, ROWS, flm::tq4::SEED, flm::tq4::CB,
                                full_a.data());
    flm::tq4::pack_plane_bf16(lay, bk, ROWS, flm::tq4::SEED, flm::tq4::CB,
                              full_b.data());
    flm::tq4::pack_plane_v_bf16(lay, bv, ROWS, flm::tq4::SEED, flm::tq4::CB,
                                full_b.data());
    auto row_hash = [&](const std::vector<uint8_t>& bo, int t) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int hh = 0; hh < KVH; ++hh)
            for (size_t i = 0; i < Lay::CODE_BYTES; ++i) {
                h = (h ^ bo[lay.k_code_at(t, hh) + i]) * 0x100000001b3ull;
                h = (h ^ bo[lay.v_code_at(t, hh) + i]) * 0x100000001b3ull;
            }
        for (int hh = 0; hh < KVH; ++hh)
            for (size_t i = 0; i < Lay::RMS_KEY_STRIDE; ++i) {
                h = (h ^ bo[lay.k_rms_at(t, hh) + i]) * 0x100000001b3ull;
                h = (h ^ bo[lay.v_rms_at(t, hh) + i]) * 0x100000001b3ull;
            }
        return h;
    };
    const int starts[] = {0, 1, 15, 16, 17};
    const int lens[] = {1, 8, 16};
    int cases = 0, sentinel_cases = 0;
    size_t rt_code_moved = 0, rt_code_bytes = 0;
    double rt_rms_min = 1e9, rt_rms_max = -1e9;
    uint64_t checked_rows = 0;
    for (int t0 : starts)
        for (int n : lens) {
            if (t0 + n > ROWS) continue;
            ++cases;
            std::vector<uint8_t> want = full_a;
            for (int t = t0; t < t0 + n; ++t)
                for (int hh = 0; hh < KVH; ++hh) {
                    std::memcpy(&want[lay.k_code_at(t, hh)],
                                &full_b[lay.k_code_at(t, hh)], Lay::CODE_BYTES);
                    std::memcpy(&want[lay.v_code_at(t, hh)],
                                &full_b[lay.v_code_at(t, hh)], Lay::CODE_BYTES);
                    std::memcpy(&want[lay.k_rms_at(t, hh)],
                                &full_b[lay.k_rms_at(t, hh)],
                                Lay::RMS_KEY_STRIDE);
                    std::memcpy(&want[lay.v_rms_at(t, hh)],
                                &full_b[lay.v_rms_at(t, hh)],
                                Lay::RMS_KEY_STRIDE);
                }
            std::vector<uint8_t> bo = full_a;
            flm::tq4::pack_plane_bf16(lay, bk + (size_t)t0 * row, n,
                                      flm::tq4::SEED, flm::tq4::CB, bo.data(),
                                      t0);
            flm::tq4::pack_plane_v_bf16(lay, bv + (size_t)t0 * row, n,
                                        flm::tq4::SEED, flm::tq4::CB,
                                        bo.data(), t0);
            check(bo == want, "%s: t0=%d n=%d sub-range != full_b slice", label,
                  t0, n);
            uint64_t moved = 0;
            for (int t = 0; t < (int)lay.max_l; ++t) {
                if (t >= t0 && t < t0 + n) continue;
                moved += row_hash(bo, t) != row_hash(full_a, t);
                ++checked_rows;
            }
            check(moved == 0, "%s: t0=%d n=%d %llu neighbour rows changed",
                  label, t0, n, (unsigned long long)moved);
            ++sentinel_cases;
            std::vector<uint8_t> s(lay.bytes(), 0x5a);
            flm::tq4::pack_plane_bf16(lay, bk + (size_t)t0 * row, n,
                                      flm::tq4::SEED, flm::tq4::CB, s.data(),
                                      t0);
            flm::tq4::pack_plane_v_bf16(lay, bv + (size_t)t0 * row, n,
                                        flm::tq4::SEED, flm::tq4::CB,
                                        s.data(), t0);
            size_t stray = 0;
            for (int t = 0; t < (int)lay.max_l; ++t) {
                if (t >= t0 && t < t0 + n) continue;
                for (int hh = 0; hh < KVH; ++hh) {
                    for (size_t i = 0; i < Lay::CODE_BYTES; ++i)
                        stray += s[lay.k_code_at(t, hh) + i] != 0x5a ||
                                 s[lay.v_code_at(t, hh) + i] != 0x5a;
                    for (size_t i = 0; i < Lay::RMS_KEY_STRIDE; ++i)
                        stray += s[lay.k_rms_at(t, hh) + i] != 0x5a ||
                                 s[lay.v_rms_at(t, hh) + i] != 0x5a;
                }
            }
            check(stray == 0, "%s: t0=%d n=%d %zu sentinel bytes written", label,
                  t0, n, stray);
            std::vector<uint16_t> kd((size_t)n * row), vd((size_t)n * row);
            flm::tq4::unpack_plane_bf16(lay, bo.data(), n, flm::tq4::CB,
                                        kd.data(), t0);
            flm::tq4::unpack_plane_v_bf16(lay, bo.data(), n, flm::tq4::CB,
                                          vd.data(), t0);
            std::vector<uint8_t> again = bo;
            flm::tq4::pack_plane_bf16(lay, kd.data(), n, flm::tq4::SEED,
                                      flm::tq4::CB, again.data(), t0);
            flm::tq4::pack_plane_v_bf16(lay, vd.data(), n, flm::tq4::SEED,
                                        flm::tq4::CB, again.data(), t0);
            size_t code_moved = 0;
            for (int t = t0; t < t0 + n; ++t)
                for (int hh = 0; hh < KVH; ++hh) {
                    for (size_t i = 0; i < Lay::CODE_BYTES; ++i)
                        code_moved +=
                            again[lay.k_code_at(t, hh) + i] !=
                                bo[lay.k_code_at(t, hh) + i] ||
                            again[lay.v_code_at(t, hh) + i] !=
                                bo[lay.v_code_at(t, hh) + i];
                    for (int plane = 0; plane < 2; ++plane) {
                        const size_t at = plane ? lay.v_rms_at(t, hh)
                                                : lay.k_rms_at(t, hh);
                        const uint16_t q1 = flm::tq4::load_rms16(&bo[at]);
                        const uint16_t q2 = flm::tq4::load_rms16(&again[at]);
                        if (q1 > 0) {
                            const double ratio = (double)q2 / (double)q1;
                            rt_rms_min = std::min(rt_rms_min, ratio);
                            rt_rms_max = std::max(rt_rms_max, ratio);
                        }
                    }
                }
            check(code_moved == 0,
                  "%s: t0=%d n=%d pack->unpack->pack moved %zu code B",
                  label, t0, n, code_moved);
            rt_code_moved += code_moved;
            rt_code_bytes += (size_t)2 * n * KVH * Lay::CODE_BYTES;
        }
    check(rt_rms_min > 0.9 && rt_rms_max < 1.1,
          "%s: round-trip rms rescale [%.4f, %.4f]", label, rt_rms_min,
          rt_rms_max);
    std::printf("  %s: %d sub-ranges byte-exact, %d sentinel planes, "
                "%llu neighbour hashes, %zu/%zu code B moved\n",
                label, cases, sentinel_cases, (unsigned long long)checked_rows,
                rt_code_moved, rt_code_bytes);
}

// ===========================================================================
// 10. AVX-512 vs scalar row-codec cross-test and micro-benchmark.
// ===========================================================================
template <int DH, int KVH>
void test_geometry_avx512_cross(const char* label) {
    section("AVX-512 vs scalar row codec cross-test");
    (void)KVH;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if constexpr (DH == 256 || DH == 128) {
        const float* cb = flm::tq4::CB;
        const uint32_t seed = flm::tq4::SEED;
        int pack_cases = 0, pack_code_bad = 0, pack_dispatch_bad = 0;
        int pack_bf16_bad = 0, unpack_cases = 0, unpack_bad = 0;
        int unpack_bf16_bad = 0, q_bad = 0, q_delta1 = 0;
        double max_rms_rel = 0.0;

        auto check_unpack = [&](const uint8_t* codes, uint16_t rq) {
            ++unpack_cases;
            float os[DH], ov[DH], op[DH];
            float ros = -1.0f, rov = -2.0f, rop = -3.0f;
            flm::tq4::unpack_row4_scalar<DH>(codes, rq, cb, os, &ros);
            flm::tq4::unpack_row4_avx512<DH>(codes, rq, cb, ov, &rov);
            flm::tq4::unpack_row4<DH>(codes, rq, cb, op, &rop);
            const bool bad =
                std::memcmp(os, ov, sizeof(os)) != 0 || ros != rov ||
                std::memcmp(op, ov, sizeof(op)) != 0 || rop != rov;
            if (bad) ++unpack_bad;

            uint16_t bs[DH], bv[DH];
            flm::tq4::unpack_row4_bf16_scalar<DH>(codes, rq, cb, bs);
            flm::tq4::unpack_row4_bf16_avx512<DH>(codes, rq, cb, bv);
            if (std::memcmp(bs, bv, sizeof(bs)) != 0) ++unpack_bf16_bad;
        };

        auto check_pack = [&](const float* v, uint32_t useed = flm::tq4::SEED) {
            ++pack_cases;
            uint8_t cs[DH / 2], cv[DH / 2], cp[DH / 2];
            uint16_t qs = 0, qv = 0, qp = 0;
            const float rs = flm::tq4::pack_row4_scalar<DH>(v, useed, cb, cs, &qs);
            const float rv = flm::tq4::pack_row4_avx512<DH>(v, useed, cb, cv, &qv);
            if (std::memcmp(cs, cv, DH / 2) != 0) ++pack_code_bad;
            const float rp = flm::tq4::pack_row_k4<DH>(v, useed, cb, cp, &qp);
            if (std::memcmp(cp, cv, DH / 2) != 0 || qp != qv || rp != rv)
                ++pack_dispatch_bad;
            const int dq = std::abs((int)qs - (int)qv);
            if (dq > 1) ++q_bad;
            else if (dq == 1) ++q_delta1;
            const double rel =
                std::fabs((double)rs - (double)rv) /
                std::max(1.0, std::fabs((double)rs));
            if (rel > max_rms_rel) max_rms_rel = rel;
            check_unpack(cs, qs);
        };

        float v[DH];
        // Zero and sub-threshold vectors (early return path).
        std::fill(v, v + DH, 0.0f);
        check_pack(v);
        std::fill(v, v + DH, 1e-9f);
        check_pack(v);

        // Negative / alternating / large finite values.
        std::fill(v, v + DH, -1.5f);
        check_pack(v);
        for (int d = 0; d < DH; ++d) v[d] = (d & 1) ? -2.0f : 2.0f;
        check_pack(v);
        for (int d = 0; d < DH; ++d)
            v[d] = (((d * 37) % 17) - 8) * 1250.0f;
        check_pack(v);
        for (int d = 0; d < DH; ++d)
            v[d] = (d % 3 == 0) ? 1.0e5f : ((d % 3 == 1) ? -5.0e4f : 3.0e4f);
        check_pack(v);

        // Inverse-rotated targets whose rotated coordinate sits 1e-3 from each
        // CB4 midpoint.  The deltas stay well outside the float RMS summation
        // difference while still sitting next to a quantisation boundary.
        static const double MID[15] = {
            -2.3984375, -1.83984375, -1.4375, -1.099609375,
            -0.798828125, -0.5224609375, -0.25830078125, -0x1p-27,
            0.25830078125, 0.5224609375, 0.798828125, 1.099609375,
            1.4375, 1.83984375, 2.3984375};
        for (int c = 0; c < 15; ++c) {
            for (float delta : {-0.001f, 0.001f}) {
                double target[DH];
                const double t0 = MID[c] + (double)delta;
                target[0] = t0;
                double rest = (double)DH - t0 * t0;
                if (rest < 0.0) rest = 0.0;
                const double a = std::sqrt(rest / (double)(DH - 1));
                for (int d = 1; d < DH; ++d) target[d] = (d & 1) ? a : -a;
                double ss = 0.0;
                for (int d = 0; d < DH; ++d) ss += target[d] * target[d];
                const double rr = std::sqrt(ss / (double)DH);
                for (int d = 0; d < DH; ++d) target[d] /= rr;
                double raw[DH];
                ref_from_domain(target, DH, seed, raw);
                for (int d = 0; d < DH; ++d) v[d] = (float)raw[d];
                check_pack(v);
            }
        }

        // Random floats, mixed bf16-rounded and full-precision, several scales.
        std::mt19937 rng(911 + DH * 3 + KVH);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int it = 0; it < 128; ++it) {
            const float scale = (it % 4 == 0)   ? 0.05f
                                : (it % 4 == 1) ? 1.0f
                                : (it % 4 == 2) ? 8.0f
                                                : 1.0e3f;
            for (int d = 0; d < DH; ++d) v[d] = nd(rng) * scale;
            if (it & 1)
                for (int d = 0; d < DH; ++d) v[d] = bf16_round(v[d]);
            check_pack(v);
        }
        // Non-default seed exercises the scalar-generated sign masks.
        for (int d = 0; d < DH; ++d) v[d] = nd(rng);
        check_pack(v, 0xCAFEBABEu);

        // bf16-input pack path (used by pack_plane_bf16) vs float scalar.
        std::mt19937 rngb(313 + DH + KVH);
        for (int it = 0; it < 64; ++it) {
            uint16_t bits[DH];
            float vf[DH];
            for (int d = 0; d < DH; ++d) {
                bits[d] = flm::tq4::float_to_bf16_bits(nd(rngb) * 2.5f);
                vf[d] = flm::tq4::bf16_bits_to_float(bits[d]);
            }
            uint8_t cs[DH / 2], cv[DH / 2], cp[DH / 2];
            uint16_t qs = 0, qv = 0, qp = 0;
            (void)flm::tq4::pack_row4_scalar<DH>(vf, seed, cb, cs, &qs);
            (void)flm::tq4::pack_row4_bf16_avx512<DH>(bits, seed, cb, cv, &qv);
            (void)flm::tq4::pack_row_k4_bf16<DH>(bits, seed, cb, cp, &qp);
            if (std::memcmp(cs, cv, DH / 2) != 0 ||
                std::memcmp(cv, cp, DH / 2) != 0)
                ++pack_bf16_bad;
            const int dq = std::abs((int)qs - (int)qv);
            if (dq > 1) ++q_bad;
            else if (dq == 1) ++q_delta1;
        }

        // Explicit unpack patterns: all nibbles, extremes and random codes at
        // several RMS scales.
        for (int pat = 0; pat < 5; ++pat) {
            uint8_t codes[DH / 2];
            for (int b = 0; b < DH / 2; ++b) {
                if (pat == 0) codes[b] = 0x00;
                else if (pat == 1) codes[b] = 0xFF;
                else if (pat == 2) codes[b] = 0x88;
                else if (pat == 3) codes[b] = (uint8_t)(b * 37 + 11);
                else codes[b] = (uint8_t)((b * 73 + 29) ^ (b << 3));
            }
            static const uint16_t RMSV[] = {0, 1, 512, 12345, 65535};
            for (uint16_t rq : RMSV) check_unpack(codes, rq);
        }

        // The scalar cutoff threshold for each CB4 midpoint must round ties to
        // the higher index; the vector quantiser compares x >= threshold.
        int cutoff_bad = 0;
        for (int c = 0; c < 15; ++c) {
            const float t = flm::tq4::avx512_detail::STD_THRESHOLDS[c];
            const float below = std::nextafterf(t, -1.0e30f);
            if (flm::tq4::nearest(cb, 16, t) != c + 1 ||
                flm::tq4::nearest(cb, 16, below) != c)
                ++cutoff_bad;
        }
        check(cutoff_bad == 0, "%s: %d/15 scalar nearest cutoff thresholds wrong",
              label, cutoff_bad);
        check(pack_code_bad == 0,
              "%s: pack AVX-512 vs scalar code bytes differ in %d/%d cases",
              label, pack_code_bad, pack_cases);
        check(pack_dispatch_bad == 0,
              "%s: public pack_row_k4 dispatch differs from AVX-512 in %d cases",
              label, pack_dispatch_bad);
        check(pack_bf16_bad == 0,
              "%s: bf16-input pack differs from scalar in %d/64 cases", label,
              pack_bf16_bad);
        check(q_bad == 0,
              "%s: rms16 slot differed by more than 1 in %d cases", label,
              q_bad);
        check(max_rms_rel < 1e-5,
              "%s: pack RMS max relative difference %.3g too large", label,
              max_rms_rel);
        check(unpack_bad == 0,
              "%s: unpack AVX-512 vs scalar differ in %d/%d cases", label,
              unpack_bad, unpack_cases);
        check(unpack_bf16_bad == 0,
              "%s: unpack bf16-bit AVX-512 vs scalar differ in %d cases",
              label, unpack_bf16_bad);
        std::printf("  %s: %d pack cases byte-exact (%d f32 + 64 bf16 inputs, "
                    "max RMS rel %.2g, rms16 +-1: %d), "
                    "%d unpack cases bit-exact (float+bf16), 15/15 cutoff ties\n",
                    label, pack_cases, pack_cases, max_rms_rel, q_delta1,
                    unpack_cases);
    }
#else
    (void)label;
    std::printf("  %s: AVX-512 not enabled in this build; scalar fallback only\n",
                label);
#endif
}

template <int DH>
void test_scalar_fallback_small_dh(const char* label) {
    static_assert(DH == 32 || DH == 64,
                  "small-DH scalar fallback test expects DH 32 or 64");
    const float* cb = flm::tq4::CB;
    const uint32_t seed = flm::tq4::SEED;
    int cases = 0, pack_bad = 0, unpack_bad = 0, bf16_bad = 0;

    auto check_case = [&](const float* v) {
        ++cases;
        uint8_t cs[DH / 2], ck[DH / 2], cv[DH / 2];
        uint16_t qs = 0, qk = 0, qv = 0;
        const float rs =
            flm::tq4::pack_row4_scalar<DH>(v, seed, cb, cs, &qs);
        const float rk = flm::tq4::pack_row_k4<DH>(v, seed, cb, ck, &qk);
        const float rv = flm::tq4::pack_row_v4<DH>(v, seed, cb, cv, &qv);
        if (std::memcmp(cs, ck, sizeof(cs)) != 0 || qs != qk || rs != rk ||
            std::memcmp(cs, cv, sizeof(cs)) != 0 || qs != qv || rs != rv)
            ++pack_bad;

        float os[DH], op[DH];
        float ros = -1.0f, rop = -2.0f;
        flm::tq4::unpack_row4_scalar<DH>(cs, qs, cb, os, &ros);
        flm::tq4::unpack_row4<DH>(cs, qs, cb, op, &rop);
        if (std::memcmp(os, op, sizeof(os)) != 0 || ros != rop)
            ++unpack_bad;

        uint16_t bits[DH], osb[DH], opb[DH];
        for (int d = 0; d < DH; ++d)
            bits[d] = flm::tq4::float_to_bf16_bits(v[d]);
        uint8_t cbs[DH / 2], cbk[DH / 2], cbv[DH / 2];
        uint16_t qbs = 0, qbk = 0, qbv = 0;
        (void)flm::tq4::pack_row4_bf16_scalar<DH>(bits, seed, cb, cbs, &qbs);
        (void)flm::tq4::pack_row_k4_bf16<DH>(bits, seed, cb, cbk, &qbk);
        (void)flm::tq4::pack_row_v4_bf16<DH>(bits, seed, cb, cbv, &qbv);
        if (std::memcmp(cbs, cbk, sizeof(cbs)) != 0 || qbs != qbk ||
            std::memcmp(cbs, cbv, sizeof(cbs)) != 0 || qbs != qbv)
            ++bf16_bad;
        float rosb = -3.0f, ropb = -4.0f;
        flm::tq4::unpack_row4_bf16_scalar<DH>(cs, qs, cb, osb, &rosb);
        flm::tq4::unpack_row4_bf16<DH>(cs, qs, cb, opb, &ropb);
        if (std::memcmp(osb, opb, sizeof(osb)) != 0 || rosb != ropb)
            ++bf16_bad;
    };

    float v[DH];
    std::fill(v, v + DH, 0.0f);
    check_case(v);
    std::fill(v, v + DH, 1e-9f);
    check_case(v);
    std::fill(v, v + DH, -1.5f);
    check_case(v);
    for (int d = 0; d < DH; ++d) v[d] = (d & 1) ? -2.0f : 2.0f;
    check_case(v);
    std::mt19937 rng(4242 + DH);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int it = 0; it < 32; ++it) {
        const float scale = (it % 3 == 0)   ? 0.05f
                            : (it % 3 == 1) ? 1.0f
                                            : 8.0f;
        for (int d = 0; d < DH; ++d) v[d] = nd(rng) * scale;
        if (it & 1)
            for (int d = 0; d < DH; ++d) v[d] = bf16_round(v[d]);
        check_case(v);
    }

    check(pack_bad == 0,
          "%s: scalar fallback pack_row_k4/v4 differs from scalar in %d/%d "
          "cases",
          label, pack_bad, cases);
    check(unpack_bad == 0,
          "%s: scalar fallback unpack_row4 differs from scalar in %d/%d "
          "cases",
          label, unpack_bad, cases);
    check(bf16_bad == 0,
          "%s: scalar fallback bf16 codec differs from scalar in %d cases",
          label, bf16_bad);
    std::printf("  %s: %d cases scalar fallback byte-exact (f32 + bf16 "
                "pack/unpack)\n",
                label, cases);
}

template <int DH, int KVH>
void bench_geometry_avx512(const char* label) {
    (void)KVH;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if constexpr (DH == 256 || DH == 128) {
        const float* cb = flm::tq4::CB;
        const uint32_t seed = flm::tq4::SEED;
        constexpr int ROWS = 16;
        constexpr int REPS = 512;
        constexpr int TOTAL = ROWS * REPS;
        std::vector<float> in((size_t)ROWS * DH);
        for (int r = 0; r < ROWS; ++r)
            for (int d = 0; d < DH; ++d)
                in[(size_t)r * DH + d] =
                    std::sin(0.013f * (float)(r * DH + d)) * 1.7f +
                    0.3f * std::cos(0.031f * (float)(r * 7 + d));
        std::vector<uint8_t> codes((size_t)ROWS * (DH / 2));
        std::vector<uint16_t> rq(ROWS);
        double acc = 0.0;
        const auto barrier = [] {
#if defined(__GNUC__) || defined(__clang__)
            __asm__ __volatile__("" ::: "memory");
#endif
        };
        double t0 = omp_get_wtime();
        for (int rep = 0; rep < REPS; ++rep)
            for (int r = 0; r < ROWS; ++r) {
                const int idx = (rep * 7 + r) & (ROWS - 1);
                uint16_t q = 0;
                const float rms = flm::tq4::pack_row4_scalar<DH>(
                    in.data() + (size_t)idx * DH, seed, cb,
                    codes.data() + (size_t)idx * (DH / 2), &q);
                acc += (double)rms + (double)q +
                       (double)codes[(size_t)idx * (DH / 2)];
                barrier();
            }
        const double pack_scalar_s = omp_get_wtime() - t0;

        t0 = omp_get_wtime();
        for (int rep = 0; rep < REPS; ++rep)
            for (int r = 0; r < ROWS; ++r) {
                const int idx = (rep * 7 + r) & (ROWS - 1);
                uint16_t q = 0;
                const float rms = flm::tq4::pack_row4_avx512<DH>(
                    in.data() + (size_t)idx * DH, seed, cb,
                    codes.data() + (size_t)idx * (DH / 2), &q);
                acc += (double)rms + (double)q +
                       (double)codes[(size_t)idx * (DH / 2)];
                barrier();
            }
        const double pack_avx_s = omp_get_wtime() - t0;

        // Fill the packed plane deterministically with the AVX-512 path for
        // the unpack timings (outside the timed loops).
        for (int r = 0; r < ROWS; ++r)
            (void)flm::tq4::pack_row4_avx512<DH>(
                in.data() + (size_t)r * DH, seed, cb,
                codes.data() + (size_t)r * (DH / 2), &rq[r]);
        std::vector<float> out((size_t)ROWS * DH);
        t0 = omp_get_wtime();
        for (int rep = 0; rep < REPS; ++rep)
            for (int r = 0; r < ROWS; ++r) {
                const int idx = (rep * 7 + r) & (ROWS - 1);
                flm::tq4::unpack_row4_scalar<DH>(
                    codes.data() + (size_t)idx * (DH / 2), rq[idx], cb,
                    out.data() + (size_t)idx * DH);
                acc += (double)out[(size_t)idx * DH];
                barrier();
            }
        const double unpack_scalar_s = omp_get_wtime() - t0;

        t0 = omp_get_wtime();
        for (int rep = 0; rep < REPS; ++rep)
            for (int r = 0; r < ROWS; ++r) {
                const int idx = (rep * 7 + r) & (ROWS - 1);
                flm::tq4::unpack_row4_avx512<DH>(
                    codes.data() + (size_t)idx * (DH / 2), rq[idx], cb,
                    out.data() + (size_t)idx * DH);
                acc += (double)out[(size_t)idx * DH];
                barrier();
            }
        const double unpack_avx_s = omp_get_wtime() - t0;

        // Keep the accumulated outputs observable.
        volatile double sink = acc;
        (void)sink;
        const double ps = pack_scalar_s / TOTAL * 1e9;
        const double pa = pack_avx_s / TOTAL * 1e9;
        const double us = unpack_scalar_s / TOTAL * 1e9;
        const double ua = unpack_avx_s / TOTAL * 1e9;
        std::printf("  %-18s pack %8.1f -> %6.1f ns/row (x%.1f) | "
                    "unpack %7.1f -> %5.1f ns/row (x%.1f)\n",
                    label, ps, pa, ps / pa, us, ua, us / ua);
    }
#else
    (void)label;
#endif
}

template <int DH, int KVH>
void run_geometry(const char* label, size_t key_bytes_per_plane,
                  size_t cols) {
    std::printf("\n### geometry %s (head_dim=%d, kv_heads=%d) ###\n", label,
                DH, KVH);
    test_geometry_layout<DH, KVH>(label, key_bytes_per_plane, cols);
    test_geometry_golden<DH, KVH>(label);
    test_geometry_roundtrip<DH, KVH>(label);
    test_geometry_boundaries<DH, KVH>(label);
    test_geometry_bf16_staging<DH, KVH>(label);
    test_geometry_subrange<DH, KVH>(label);
    test_geometry_avx512_cross<DH, KVH>(label);
}

} // namespace

int main() {
    std::printf("TQ4 4-bit plane (M2) host test\n");
    std::printf("plane4_layout::build(8432).bytes() = %zu\n",
                Plane4Layout256x4::build(8432).bytes());
    test_layout();
    test_golden_pattern();
    test_golden_spike();
    test_roundtrip();
    test_boundaries();
    test_bf16_staging();
    test_subrange();
    test_plane_throughput();

    // Shared codec across model geometries. Qwen3.8 is 256 x 4 (2 columns,
    // 1056 B/key K+V); Qwen4 is 256 x 2 (1 column, 528 B/key K+V); the
    // 128-dim cases cover synthetic smaller heads with both column counts.
    run_geometry<256, 4>("Qwen3.8 256x4", 528, 2);
    run_geometry<256, 2>("Qwen4 256x2", 264, 1);
    run_geometry<128, 2>("synthetic 128x2", 136, 1);
    run_geometry<128, 4>("synthetic 128x4", 272, 2);

    section("Scalar fallback for DH = 32 and DH = 64");
    test_scalar_fallback_small_dh<32>("DH=32");
    test_scalar_fallback_small_dh<64>("DH=64");

    section("AVX-512 row-codec micro-benchmark (ns/row)");
    bench_geometry_avx512<256, 4>("Qwen3.8 256x4");
    bench_geometry_avx512<256, 2>("Qwen4 256x2");
    bench_geometry_avx512<128, 2>("synthetic 128x2");

    // Shared kv_layer_idx mapping for hybrid stacks (attention at il%4==3).
    section("kv_layer_idx mapping");
    check(flm::tq4::kv_layer_idx(3, 4) == 0 &&
              flm::tq4::kv_layer_idx(7, 4) == 1 &&
              flm::tq4::kv_layer_idx(63, 4) == 15,
          "Qwen3.8 kv_layer_idx: attention layers 3..63 must map to 0..15");
    check(flm::tq4::kv_layer_idx(39, 4, 3) == 9,
          "Qwen4 kv_layer_idx: layer 39 must map to attention ordinal 9");
    check(flm::tq4::kv_layer_idx(2, 4) == -1 &&
              flm::tq4::kv_layer_idx(-1, 4) == -1,
          "kv_layer_idx accepted a non-attention/invalid layer");
    auto is_attn = [](int i) { return i % 4 == 3; };
    check(flm::tq4::kv_layer_idx_of(35, 40, is_attn) == 8 &&
              flm::tq4::kv_layer_idx_of(34, 40, is_attn) == -1,
          "kv_layer_idx_of does not match the layer_types scan");

    if (g_failures == 0) {
        std::printf("\nM2 GATE: PASS (all checks)\n");
        return 0;
    }
    std::printf("\nM2 GATE: FAIL (%d checks)\n", g_failures);
    return 1;
}
