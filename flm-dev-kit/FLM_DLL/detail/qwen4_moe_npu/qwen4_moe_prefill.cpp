// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_prefill.cpp
/// \brief npu_prefill: a prefill pass's matrix products on the prefill overlay (FLM_Xclbin/Qwen4/prefill_overlay)
/// \note The overlay's rules (its README): `configured` is the op the array is set up for, and any other xclbin's run
///       (the decode) loses it (begin()). A job of r rows computes dq_rows(r) rows: x rows past r are zeros here and
///       their y rows are dropped. A run that does not complete (the driver ended it and reset the array) runs once
///       more from a full switch. HRX may load the overlay again between two runs: there every run switches in full.
#include "qwen4_moe_prefill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#if !defined(FLM_USE_HRX)
#include "launch/txn/elf.hpp"
#endif
#include "npu_utils/npu_utils.hpp"
#include "npu_utils/runtime_wait.hpp"
#include "qwen4_moe_attn_npu.hpp"
#include "qwen4_moe_decode.hpp"
#include "qwen4_moe_hct.hpp"
#include "qwen4_moe_overlay.hpp"
#include "qwen4_moe_pool.hpp"

namespace q4m {
namespace {

namespace ov = q4m_overlay;
namespace xq = q4m_xbfp;
using clk = std::chrono::steady_clock;
using product = npu_decode::product;
#ifdef FLM_USE_HRX
using run_t = hrx::run;
#else
using run_t = xrt::run;
#endif

constexpr int OP_NONE = -1;   // the array's configuration is unknown: the next run switches in full
// the configuration a run leaves for the next: its op's, but unknown where the runtime may load the overlay again
// between two runs (HRX)
#if defined(FLM_USE_HRX)
constexpr int after(int) { return OP_NONE; }
#else
constexpr int after(int op) { return op; }
#endif

double ms_since(clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); }

u16 f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}
float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// a copy of qwen4_moe_forward.cpp's exp16(): exp of 16 lanes, |x| <= 87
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
// silu of 16 lanes, clamped like the host model's: exp(-v) overflows past 88. In vectors: MSVC has no vector exp()
inline __m512 silu16(__m512 v) {
    const __m512 c = _mm512_min_ps(_mm512_max_ps(v, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
    return _mm512_div_ps(v, _mm512_add_ps(_mm512_set1_ps(1.0f), exp16(_mm512_sub_ps(_mm512_setzero_ps(), c))));
}

enum prof_cat { P_HC, P_IN, P_OUT, P_SH, P_EGU, P_EDN, P_PLE, P_N };
constexpr const char* PROF_NAME[P_N] = {"mhc", "in_proj", "out_proj", "shexp", "exp_gu", "exp_dn", "ple"};

// Q4M_PLE_NPU=0: the PLE block's products on the host (bf16 weights) instead of the sx op (their Q8_0 copy)
bool ple_npu() {
    static const bool on = [] { const char* e = std::getenv("Q4M_PLE_NPU"); return !e || std::atoi(e) != 0; }();
    return on;
}

/// \brief the bf16 w[N][K] as Q8_0 blocks (qmat's layout) at dst: per row and 32 columns a bf16 scale amax / 127 and
///        the values over it rounded to int8
void q8_from_bf16(u8* dst, const u16* w, int N, int K) {
    const int CB = K / QCOLS;
    par_for(N / QROWS * CB, [&](int i) {
        const int rb = i / CB, cb = i % CB;
        u8* b = dst + (size_t)i * Q80_BYTES;
        for (int r = 0; r < QROWS; r++) {
            const u16* row = w + (size_t)(QROWS * rb + r) * K + cb * QCOLS;
            for (int g = 0; g < QCOLS / 32; g++) {
                float amax = 0;
                for (int k = 0; k < 32; k++) amax = std::max(amax, std::fabs(bf2f(row[32 * g + k])));
                const u16 d = f2bf(amax / 127.0f);
                std::memcpy(b + 2 * (g * 32 + r), &d, 2);
                const float df = bf2f(d), id = df > 0 ? 1.0f / df : 0.0f;
                for (int k = 0; k < 32; k++) {
                    const float q = std::nearbyint(bf2f(row[32 * g + k]) * id);
                    b[512 + (32 * g + k) * 32 + r] = (u8)(int8_t)std::clamp(q, -127.0f, 127.0f);
                }
            }
        }
    });
}

/// \brief y columns of a job of `groups` groups: passes of 8 groups, 512 columns each (GLU: 256)
uint32_t pitch_of(uint32_t groups, bool glu) { return (groups + 7) / 8 * (glu ? 256 : 512); }

// Q4M_FAKE_FAIL_AT=<n>[,<n>...]: the n-th overlay run of the process (0-based) reports a failure (a run again after
// one is the next: n,n+1 fails run n twice)
bool fake_fail() {
    static const std::set<long> at = [] {
        std::set<long> s;
        const char* p = std::getenv("Q4M_FAKE_FAIL_AT");
        while (p && *p) {
            char* end = nullptr;
            const long n = std::strtol(p, &end, 10);
            if (end == p) break;
            s.insert(n);
            p = *end ? end + 1 : end;
        }
        return s;
    }();
    static std::atomic<long> runs{0};
    if (at.empty()) return false;
    return at.count(runs++) > 0;
}

/// \brief dst[rows][ld] = src[T][n] as bf16; columns past n and rows past T: zeros
void to_bf16(u16* dst, size_t ld, const float* src, int n, int T, int rows) {
    par_for(rows, [&](int r) {
        u16* d = dst + (size_t)r * ld;
        if (r >= T) {
            std::memset(d, 0, ld * sizeof(u16));
            return;
        }
        const float* s = src + (size_t)r * n;
        for (int i = 0; i < n; i++) d[i] = f2bf(s[i]);
        if ((size_t)n < ld) std::memset(d + n, 0, (ld - n) * sizeof(u16));
    });
}

/// \brief dst[T][n] = the first n columns of src[T][ld]
void from_bf16(float* dst, int n, const u16* src, size_t ld, int T) {
    par_for(T, [&](int r) {
        const u16* s = src + (size_t)r * ld;
        float* d = dst + (size_t)r * n;
        for (int i = 0; i < n; i++) d[i] = bf2f(s[i]);
    });
}

// Q4M_PF_DQX=0: x of every product as bf16 rows (the dq op) instead of the bfp16 A tiles the host packs (the dqx op;
// the same numbers, 44% fewer x bytes for the array to move); a mask of DQX_HC | DQX_PROJ | DQX_MOE (default all)
enum { DQX_HC = 1, DQX_PROJ = 2, DQX_MOE = 4 };
int dqx_mask() {
    static const int m = [] { const char* e = std::getenv("Q4M_PF_DQX"); return e ? std::atoi(e) : 7; }();
    return m;
}

// Q4M_PF_SX: the dense Q8_0 products on the sx op (x as bfp16 A tiles in its own layout, 128 n per array column; the
// same numbers as dqx up to the order of the sums) instead of dq / dqx: a mask of SX_HC (mHC up) | SX_IN (in_proj) |
// SX_OUT (out_proj) | SX_HCD (mHC down, its two splits' partial sums added on the host), default all; 0: none
enum { SX_HC = 1, SX_IN = 2, SX_OUT = 4, SX_HCD = 8 };
int sx_mask() {
    static const int m = [] { const char* e = std::getenv("Q4M_PF_SX"); return e ? std::atoi(e) : 15; }();
    return m;
}

// Q4M_HCD_T=0: mHC down as its own sx round (x = xn) at every T, instead of transposed (qwen4_moe_hct.hpp) from
// Q4M_HCD_T_MIN tokens (default 128: 400 / 800 tokens 765 -> 738 / 1053 -> 980 ms; fewer: the plain round is as fast),
// or a head_pass
bool hct_env(int P0, int T) {
    static const bool on = [] { const char* e = std::getenv("Q4M_HCD_T"); return !e || std::atoi(e) != 0; }();
    static const int min_t = [] { const char* e = std::getenv("Q4M_HCD_T_MIN"); return e ? std::atoi(e) : 128; }();
    return on && (T >= min_t || head_pass(P0, T));
}

/// \brief u16 elements of x[rows][Din] as bfp16 A tiles
size_t xq_elems(int rows, uint32_t Din) { return (size_t)rows * Din * 9 / 16; }

// pack_f32 / pack_sx: each contiguous block of the layout made in L1, then streamed past the caches (the sync then has
// little to flush; Q4M_PACK_NT=0: written in place); out 64-byte aligned only
bool pack_nt(const u8* out) {
    static const bool on = [] { const char* e = std::getenv("Q4M_PACK_NT"); return !e || std::atoi(e) != 0; }();
    return on && reinterpret_cast<uintptr_t>(out) % 64 == 0;
}
/// \brief dst[0 .. n) = stg (n a multiple of 64, both 64-byte aligned) with streaming stores
inline void stream_out(u8* dst, const u8* stg, size_t n) {
    for (size_t o = 0; o < n; o += 64) _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + o), _mm512_load_si512(stg + o));
}

/// \brief out = src[T][Din] (fp32, rounded to bf16 first) as bfp16 A tiles of R / 16 16-row blocks; rows past T: zeros
void pack_f32(u8* out, const float* src, uint32_t Din, int T, int R) {
    const uint32_t NB = (uint32_t)R / 16;
    if (Din % 512 == 0 && pack_nt(out)) {
        static_assert(xq::XB_BLOCK % 64 == 0, "a block streams in whole lines");
        par_for((int)NB, [&](int b) {
            alignas(64) u8 stg[xq::XB_BLOCK];
            for (uint32_t ch = 0; ch < Din / 512; ch++) {
                for (uint32_t r = 0; r < 16; r++) {
                    const int t = 16 * b + (int)r;
                    u8* d = stg + r * xq::XB_ROW8;
                    if (t >= T) {
                        for (uint32_t k8 = 0; k8 < 64; k8++) std::memset(d + k8 * xq::XB_K8, 0, xq::XB_ROW8);
                        continue;
                    }
                    const float* s = src + (size_t)t * Din + 512 * ch;
                    for (uint32_t c = 0; c < 512; c += 16)
                        xq::put16_f32(_mm512_loadu_ps(s + c), d + c / 8 * xq::XB_K8, d + (c / 8 + 1) * xq::XB_K8);
                }
                stream_out(out + ((size_t)ch * NB + b) * xq::XB_BLOCK, stg, xq::XB_BLOCK);
            }
        });
        _mm_sfence();
        return;
    }
    par_for((int)NB, [&](int b) {
        for (int t = 16 * b; t < 16 * b + 16; t++) {
            if (t >= T) {
                xq::zero_row(out, NB, (uint32_t)t, Din);
                continue;
            }
            const float* s = src + (size_t)t * Din;
            for (uint32_t c = 0; c < Din; c += 16)
                xq::put16_f32(_mm512_loadu_ps(s + c), out + xq::off(NB, (uint32_t)t, c), out + xq::off(NB, (uint32_t)t, c + 8));
        }
    });
}

/// \brief out = src[T][K] (fp32, rounded to bf16 first) in the sx layout of R rows (ov::sx_off); rows past T: zeros
void pack_sx(u8* out, const float* src, uint32_t K, int T, int R) {
    const uint32_t G8 = (uint32_t)R / 8;
    // a group's 256 k: 32 tiles of 8 rows, contiguous
    constexpr uint32_t TB = 32 * ov::SX_TILE;
    if (K % 256 == 0 && pack_nt(out)) {
        static_assert(TB % 64 == 0, "a block streams in whole lines");
        par_for((int)G8, [&](int g) {
            alignas(64) u8 stg[TB];
            for (uint32_t kb = 0; kb < K / 256; kb++) {
                for (uint32_t r = 0; r < 8; r++) {
                    const int t = 8 * g + (int)r;
                    u8* d = stg + r * xq::XB_ROW8;
                    if (t >= T) {
                        for (uint32_t k8 = 0; k8 < 32; k8++) std::memset(d + k8 * ov::SX_TILE, 0, xq::XB_ROW8);
                        continue;
                    }
                    const float* s = src + (size_t)t * K + 256 * kb;
                    for (uint32_t c = 0; c < 256; c += 16)
                        xq::put16_f32(_mm512_loadu_ps(s + c), d + c / 8 * ov::SX_TILE, d + (c / 8 + 1) * ov::SX_TILE);
                }
                stream_out(out + ((size_t)kb * G8 + g) * TB, stg, TB);
            }
        });
        _mm_sfence();
        return;
    }
    par_for((int)G8, [&](int g) {
        for (int t = 8 * g; t < 8 * g + 8; t++) {
            if (t >= T) {
                for (uint32_t c = 0; c < K; c += 8) std::memset(out + ov::sx_off(G8, (uint32_t)t, c), 0, xq::XB_ROW8);
                continue;
            }
            const float* s = src + (size_t)t * K;
            for (uint32_t c = 0; c < K; c += 16)
                xq::put16_f32(_mm512_loadu_ps(s + c), out + ov::sx_off(G8, (uint32_t)t, c), out + ov::sx_off(G8, (uint32_t)t, c + 8));
        }
    });
}

/// \brief a run did not complete: Q4M_SUSPECT_FILE (test scripts) marks the device suspect, like the decode does
void mark_suspect(const char* what, int st) {
    if (const char* sf = std::getenv("Q4M_SUSPECT_FILE"))
        if (FILE* f = std::fopen(sf, "w")) {
            std::fprintf(f, "qwen4_moe prefill %s run state %d\n", what, st);
            std::fclose(f);
        }
}

/// \brief the direct ELF writer, several times faster than aiebu (the experts' sequences are written every call); HRX
///        builds its executables from the stream itself
void use_elf_writer(npu_app& a) {
#if !defined(FLM_USE_HRX)
    a.set_elf_writer([](const uint32_t* w, size_t n) { return launch::txn::to_elf(std::vector<uint32_t>(w, w + n)); });
#else
    (void)a;
#endif
}

/// \brief an experts' run's commands, written in Q4M_SEQ_SPLIT slices (default 8; 0 or 1: one thread);
///        Q4M_SEQ_CHECK=1 compares every split sequence with the one-thread one
void gen_expert_seq(npu_sequence* seq, int& configured, const std::vector<ov::dq_job>& jobs, uint32_t Din, int act, bool xbfp) {
    static const int parts = [] { const char* e = std::getenv("Q4M_SEQ_SPLIT"); return e ? std::atoi(e) : 8; }();
    static const bool check = [] { const char* e = std::getenv("Q4M_SEQ_CHECK"); return e && std::atoi(e) != 0; }();
    const int from = configured;
    ov::gen_dq_seq_split(seq, configured, jobs, Din, ov::DQ_FMT_Q4K, act, parts, xbfp);
    if (!check) return;
    npu_sequence ref(device_npu2, false);
    int c = from;
    ov::gen_dq_seq(&ref, c, jobs, Din, ov::DQ_FMT_Q4K, act, xbfp);
    const std::pair<uint32_t*, size_t> a = seq->dump(), b = ref.dump();
    const bool same = a.second == b.second && std::equal(a.first, a.first + a.second, b.first);
    static int n = 0;
    if (!same || ++n % 40 == 1) std::fprintf(stderr, "qwen4_moe prefill: split sequence %s (%zu words)\n", same ? "identical" : "DIFFERS", a.second);
    if (!same) throw std::runtime_error("qwen4_moe prefill: split sequence differs");
}

/// \brief back-to-back runs queued (Q4M_RUNQ, default on; 0: each run waited for before the next is started)
bool runq_on() {
    static const bool on = [] { const char* e = std::getenv("Q4M_RUNQ"); return !e || std::atoi(e) != 0; }();
    return on;
}

}  // namespace

struct npu_prefill::Impl {
    npu_decode* dec = nullptr;
    npu_app_manager* am = nullptr;
    int configured = OP_NONE;
    int P0 = 0;   // the pass's first row (begin)
    // run arguments: a dense product's x and y (xa, ya; mHC up's xb, yb), the experts' x, gate | up y and down y
    std::unique_ptr<buffer<u16>> xa, ya, xb, yb, xe, ye_gu, ye_dn;
    // the dense runs by (product, rows, the op the array comes from): one for every layer, whose weights are a run
    // argument at the same place in each layer's buffer
    std::map<std::tuple<int, int, int, int>, std::unique_ptr<npu_app>> dense_runs;   // (..., 0 dq / 1 dqx / 2 sx)
    // dqx: in_proj / out_proj; dqx_hc: mHC; dqx_moe: the gate | up products
    const bool dqx = dqx_mask() & DQX_PROJ, dqx_hc = dqx_mask() & DQX_HC, dqx_moe = dqx_mask() & DQX_MOE;
    bool sx[npu_decode::LM + 1] = {};   // the products on the sx op (set by the constructor)
    bool hc_q = false;   // hc_bf16's x: bfp16 A tiles (hc_xq), else bf16 rows (hc_x)
    bool sx_hcd = false;   // mHC down (both mixers) on sx: hc_xq's x in the sx layout
    std::vector<u8> xrow;   // dqx moe: each token's bfp16 row (D / 8 blocks of 9 bytes), copied to the experts' layouts
    // the experts' runs: their jobs change with every call, so the sequence is written each time (exp_gu2: the gate |
    // up's second run, Q4M_EXP_SPLIT; exp_dn2: the down's, Q4M_DN_SPLIT)
    std::unique_ptr<npu_app> exp_gu, exp_gu2, exp_dn, exp_dn2;
    std::unique_ptr<npu_attn> at;   // the dense attention (null: on the host)
    // the switch back from the attention's hw_context (Q4M_ATTN_PRESW): a run of one RTP write (every run's header
    // writes it), started by attn(), waited for by the next run
    std::unique_ptr<npu_app> pre_app;
    std::unique_ptr<buffer<u16>> pre_bo;
    std::optional<run_t> pre;
    void pre_wait() {
        if (!pre) return;
        try {
            const ert_cmd_state st = pre->wait();
            if (st != ERT_CMD_STATE_COMPLETED) std::fprintf(stderr, "qwen4_moe prefill: switch run ended with state %d\n", (int)st);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "qwen4_moe prefill: switch run: %s\n", e.what());
        }
        flm::npu::release_failed_run(*pre);   // a switch run that did not complete is not freed (XRT aborts the process)
        pre.reset();
    }
    ~Impl() {
        abandon();
        pre_wait();
    }
    // the PLE block's key | value matrices as one Q8_0 round (null: on the host), its x and y
    std::unique_ptr<buffer<u8>> ple_w;
    npu_decode::dense_units ple_u;
    std::unique_ptr<buffer<u16>> xp, yp;
    // mHC down transposed (hcT): hc_bf16's x is xt (hc_xt); every mixer's down rows as sx x of 256 rows, made on its
    // first use (2.36 MB each, 81 mixers), and y [256][hct::y_pitch(T)]
    bool hct_ok = false, hc_t = false;
    std::unique_ptr<buffer<u8>> xt;
    std::vector<std::unique_ptr<buffer<u16>>> hct_x;
    std::unique_ptr<buffer<u16>> yt;

    // step_ms: the stepwise runs (written by run_worker only; part of the product's total)
    struct prof { long runs = 0; double run_ms = 0, prep_ms = 0, total_ms = 0, step_ms = 0, ops = 0; } pf[P_N];
    double seq_ms = 0, gen_ms = 0, moe_ms = 0, conv_ms = 0, sync_ms = 0;
    // slots 1 and 2 of the stepwise in_proj / out_proj (slot 0: xa, ya)
    std::unique_ptr<buffer<u16>> xc, yc, xd, yd;
    std::unique_ptr<buffer<u16>>& slot_x(int s) { return s == 0 ? xa : s == 1 ? xc : xd; }
    std::unique_ptr<buffer<u16>>& slot_y(int s) { return s == 0 ? ya : s == 1 ? yc : yd; }
    /// \brief the stepwise run of slot s (on run_worker)
    void step(int s, bool out, int il, int T) {
        const auto t0 = clk::now();
        buffer<u16>& x = *slot_x(s);
        buffer<u16>& y = *slot_y(s);
        if (out) {
            const int K = is_attn(il) ? QD : GVD;
            proj(P_OUT, npu_decode::O_PROJ, dec->dense_buffer(il), T, K, x, y, 2.0 * T * K * D, dqx);
        } else {
            const product p = is_attn(il) ? npu_decode::IN_A : npu_decode::IN_G;
            const int N = is_attn(il) ? IN_ATTN : IN_GDN;
            proj(P_IN, p, dec->dense_buffer(il), T, D, x, y, 2.0 * T * D * N, dqx);
        }
        pf[out ? P_OUT : P_IN].step_ms += ms_since(t0);
    }
    // persistent worker overlapping NPU shared expert with host VNNI routed experts (declared last so it joins before any other member is destroyed)
    side_thread sh_worker;
    // the stepwise products' runs (start / wait): only the run itself, no pool work, so the caller's par_for goes on
    side_thread run_worker;

    /// \brief b[rows][ld] = src[T][n] as bf16 (zero padded), synced to the device
    void put(buffer<u16>& b, size_t ld, const float* src, int n, int T, int rows) {
        const auto t0 = clk::now();
        to_bf16(b.data(), ld, src, n, T, rows);
        const auto t1 = clk::now();
        sync_pieces((size_t)rows * ld * sizeof(u16), [&](size_t o, size_t n) { b.sync_range_to_device_exact(o, n); });
        conv_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sync_ms += ms_since(t1);
    }
    /// \brief b = src[T][Din] as bfp16 A tiles of `rows` rows (zero padded), synced to the device
    void put_q(buffer<u16>& b, const float* src, uint32_t Din, int T, int rows) {
        const auto t0 = clk::now();
        pack_f32(reinterpret_cast<u8*>(b.data()), src, Din, T, rows);
        const auto t1 = clk::now();
        sync_pieces(xq_elems(rows, Din) * sizeof(u16), [&](size_t o, size_t n) { b.sync_range_to_device_exact(o, n); });
        conv_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sync_ms += ms_since(t1);
    }
    /// \brief b = src[T][K] in the sx layout of `rows` rows (zero padded), synced to the device
    void put_sx(buffer<u16>& b, const float* src, uint32_t K, int T, int rows) {
        const auto t0 = clk::now();
        pack_sx(reinterpret_cast<u8*>(b.data()), src, K, T, rows);
        const auto t1 = clk::now();
        sync_pieces(xq_elems(rows, K) * sizeof(u16), [&](size_t o, size_t n) { b.sync_range_to_device_exact(o, n); });
        conv_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sync_ms += ms_since(t1);
    }
    /// \brief dst[T][n] = the first n columns of b[rows][ld], synced from the device
    void get(float* dst, int n, buffer<u16>& b, size_t ld, int T, int rows) {
        const auto t0 = clk::now();
        sync_pieces((size_t)rows * ld * sizeof(u16), [&](size_t o, size_t n) { b.sync_range_from_device_exact(o, n); });
        const auto t1 = clk::now();
        from_bf16(dst, n, b.data(), ld, T);
        sync_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        conv_ms += ms_since(t1);
    }
    /// \brief f(offset, bytes) over [0, bytes): a large range in page-aligned pieces on the pool (a sync is one serial
    ///        cache flush in the driver; the experts' x and y are ~80 MB a layer). Q4M_PSYNC=0: one piece;
    ///        Q4M_PSYNC_N: the pieces (default 32, a piece per pool thread: the experts' y synced in 20 ms a pass, not 25)
    template <typename F>
    static void sync_pieces(size_t bytes, F&& f) {
        static const bool on = [] { const char* e = std::getenv("Q4M_PSYNC"); return !e || std::atoi(e) != 0; }();
        constexpr size_t MIN = (size_t)4 << 20, PAGE = 4096;
        static const int PIECES = [] { const char* e = std::getenv("Q4M_PSYNC_N"); return e ? std::max(1, std::atoi(e)) : 32; }();
        if (!on || bytes < MIN) return f((size_t)0, bytes);
        const size_t step = (bytes / PIECES + PAGE - 1) / PAGE * PAGE;
        par_for(PIECES, [&](int i) {
            const size_t a = (size_t)i * step, e = std::min(bytes, a + step);
            if (a < e) f(a, e - a);
        });
    }
    void sync_to(buffer<u16>& b, size_t elems) {
        const auto t0 = clk::now();
        sync_pieces(elems * sizeof(u16), [&](size_t o, size_t n) { b.sync_range_to_device_exact(o, n); });
        sync_ms += ms_since(t0);
    }
    void sync_from(buffer<u16>& b, size_t elems, size_t first = 0) {
        const auto t0 = clk::now();
        const size_t base = first * sizeof(u16);
        sync_pieces(elems * sizeof(u16), [&](size_t o, size_t n) { b.sync_range_from_device_exact(base + o, n); });
        sync_ms += ms_since(t0);
    }

    buffer<u16>& ensure(std::unique_ptr<buffer<u16>>& b, size_t elems) {
        // a new buffer only changes a run's argument, never the run
        if (!b || b->size() < elems) {
#if defined(FLM_USE_HRX)
            // HRX allocates and frees on the one stream run_worker's runs use, with no lock: the GDN loop's in_put /
            // out_put grow a slot while the worker's pair runs (prefill failed in ~30% of runs: "semaphore already
            // signaled", "command buffer is not in a recording state"). Only a slot's first growth waits
            run_worker.wait();
#endif
            b = std::make_unique<buffer<u16>>(am->create_bo_buffer<u16>(elems + elems / 4));
        }
        return *b;
    }

    ov::dq_weights q8_weights(product p, uint32_t reps) const { return q8_weights(dec->units(p), reps); }
    static ov::dq_weights q8_weights(const npu_decode::dense_units& u, uint32_t reps) {
        ov::dq_weights w;
        w.fmt = ov::DQ_FMT_Q8;
        w.base = u.base;
        w.w_ch = u.w_ch;
        w.U = u.U;
        w.S = u.S;
        w.nc = u.nc;
        w.nb = u.nb;
        w.G = u.G;
        w.reps = reps;
        return w;
    }
    uint32_t pitch(product p, bool glu) const { return pitch_of(q8_weights(p, 1).groups(glu), glu); }

    // a plain (no GLU, reps 1) product on whichever op serves it: sx, else dqx (when x_q) or dq
    /// \brief the rows a run of T rows computes (x and y span them)
    int rows_of(product p, int T) const { return (int)(sx[p] ? ov::sx_rows((uint32_t)T) : ov::dq_rows((uint32_t)T)); }
    /// \brief y's pitch
    uint32_t y_pitch(product p) const {
        const npu_decode::dense_units u = dec->units(p);
        return sx[p] ? (uint32_t)(u.S * ((u.U + 63) / 64) * 1024) : pitch(p, false);
    }
    /// \brief b = x[T][K] the way product p takes it, synced; x_q: dqx (else dq) when p is not on sx
    buffer<u16>& put_x(std::unique_ptr<buffer<u16>>& b, product p, const float* src, uint32_t K, int T, bool x_q) {
        const int R = rows_of(p, T);
        buffer<u16>& x = ensure(b, (size_t)R * K);
        if (sx[p]) put_sx(x, src, K, T, R);
        else if (x_q) put_q(x, src, K, T, R);
        else put(x, K, src, (int)K, T, R);
        return x;
    }
    void proj(prof_cat cat, product p, buffer<u8>& w, int T, uint32_t K, buffer<u16>& x, buffer<u16>& y, double ops, bool x_q) {
        if (sx[p]) dense_sx(cat, p, w, T, K, x, y, y_pitch(p), ops);
        else dense(cat, p, w, T, K, false, 1, x, y, y_pitch(p), ops, x_q);
    }

    /// \brief run app(configured) of op `op` on (y, x, w); once more from a full switch if it did not complete
    template <typename App>
    void run(prof_cat cat, double ops, int op, App app, buffer<u16>& y, buffer<u16>& x, buffer<u8>& w) {
        auto t0 = clk::now();
        pre_wait();
        npu_app& a = app(configured);
        pf[cat].prep_ms += ms_since(t0);
        t0 = clk::now();
        if (queue_runs) {
            runq.push_back({cat, ops, op, app, &y, &x, &w, a.create_run(y, x, w), t0});
            runq.back().run.start();
            configured = after(op);
            return;
        }
        ert_cmd_state st = a.run_for_state(y, x, w);
        const bool fake = fake_fail();
        if (fake) st = ERT_CMD_STATE_TIMEOUT;
        if (st != ERT_CMD_STATE_COMPLETED) {
            std::string detail;
            std::swap(detail, flm::npu::ert_failure_detail());
            if (!fake) mark_suspect(PROF_NAME[cat], (int)st);
            std::fprintf(stderr, "qwen4_moe prefill: %s run ended with state %d%s, not completed: running it again from a full switch\n",
                         PROF_NAME[cat], (int)st, detail.empty() ? "" : (" (" + detail + ")").c_str());
            configured = OP_NONE;
            st = app(configured).run_for_state(y, x, w);
            const bool fake_again = fake_fail();   // the run again is the next overlay run
            if (fake_again) st = ERT_CMD_STATE_TIMEOUT;
            if (st != ERT_CMD_STATE_COMPLETED) {
                if (!fake_again) mark_suspect(PROF_NAME[cat], (int)st);
                std::string message = std::string("qwen4_moe prefill: ") + PROF_NAME[cat] + " run failed twice (state " + std::to_string((int)st) + ")";
                if (!flm::npu::ert_failure_detail().empty()) {
                    message += ": " + flm::npu::ert_failure_detail();
                    flm::npu::ert_failure_detail().clear();
                }
                throw npu_error(message);
            }
        }
        configured = after(op);
        prof& p = pf[cat];
        p.runs++;
        p.run_ms += ms_since(t0);
        p.ops += ops;
    }

    // queued runs (queue_runs, Q4M_RUNQ): run() starts its run behind the ones queued and returns, so the NPU goes
    // from one to the next without a round trip through the host; drain() waits for them in order (a queued run's
    // run_ms: its start to its wait's return). A run that does not complete is run again with every run queued after
    // it, one at a time from a full switch (their inputs are intact: a queue holds runs of one chain)
    struct queued {
        prof_cat cat;
        double ops;
        int op;
        std::function<npu_app&(int)> app;
        buffer<u16>* y;
        buffer<u16>* x;
        buffer<u8>* w;
        run_t run;
        clk::time_point t0;
    };
    bool queue_runs = false;
    std::vector<queued> runq;
    size_t runq_done = 0;   // the runs waited for
    /// \brief wait for the first n queued runs (all: the queue then empty)
    void drain(size_t n = SIZE_MAX) {
        n = std::min(n, runq.size());
        for (; runq_done < n; runq_done++) {
            queued& r = runq[runq_done];
            ert_cmd_state st = r.run.wait();
            const bool fake = fake_fail();
            if (fake) st = ERT_CMD_STATE_TIMEOUT;
            if (st != ERT_CMD_STATE_COMPLETED) {
                std::string detail;
                std::swap(detail, flm::npu::ert_failure_detail());
                if (!fake) mark_suspect(PROF_NAME[r.cat], (int)st);
                std::fprintf(stderr, "qwen4_moe prefill: queued %s run ended with state %d%s, not completed: running it and the %zu after it again\n",
                             PROF_NAME[r.cat], (int)st, detail.empty() ? "" : (" (" + detail + ")").c_str(), runq.size() - runq_done - 1);
                for (size_t i = runq_done + 1; i < runq.size(); i++) {
                    try { runq[i].run.wait(); } catch (...) {}
                }
                // the runs are not used again; one that did not complete is not freed (XRT aborts the process)
                for (size_t i = runq_done; i < runq.size(); i++) flm::npu::release_failed_run(runq[i].run);
                std::vector<queued> again(std::make_move_iterator(runq.begin() + (std::ptrdiff_t)runq_done), std::make_move_iterator(runq.end()));
                runq.clear();
                runq_done = 0;
                const bool qr = queue_runs;
                queue_runs = false;
                configured = OP_NONE;
                try {
                    for (queued& g : again) run(g.cat, g.ops, g.op, g.app, *g.y, *g.x, *g.w);
                } catch (...) {
                    queue_runs = qr;
                    throw;
                }
                queue_runs = qr;
                return;
            }
            prof& p = pf[r.cat];
            p.runs++;
            p.run_ms += ms_since(r.t0);
            p.ops += r.ops;
        }
        if (runq_done == runq.size()) {
            runq.clear();
            runq_done = 0;
        }
    }
    /// \brief the queue left on an exception: its runs waited for, their states dropped
    void abandon() noexcept {
        queue_runs = false;
        for (size_t i = runq_done; i < runq.size(); i++) {
            try { runq[i].run.wait(); } catch (...) {}
            flm::npu::release_failed_run(runq[i].run);   // one that did not complete is not freed (XRT aborts the process)
        }
        runq.clear();
        runq_done = 0;
    }

    /// \brief the run of dense product p over dq_rows(T) rows, the array coming from op `from` (one run serves every T of
    ///        a geometry: the sequence depends on the rows only through it)
    npu_app& dense_app(product p, int T, int from, uint32_t Din, bool glu, uint32_t reps, uint32_t y_pitch, bool xbfp) {
        const int rows = (int)ov::dq_rows(T);
        const auto key = std::make_tuple((int)p, rows, from, (int)xbfp);
        auto it = dense_runs.find(key);
        if (it != dense_runs.end()) return *it->second;
        if (dense_runs.size() >= 256 && runq.empty()) dense_runs.clear();   // (not under a queued run)
        const auto t0 = clk::now();
        auto a = std::make_unique<npu_app>(am->create_app());
        use_elf_writer(*a);
        ov::dq_job j;
        j.rows = (uint32_t)rows;
        j.y_pitch = y_pitch;
        j.w = q8_weights(p, reps);
        int c = from;
        ov::gen_dq_seq(a->seq(), c, {j}, Din, ov::DQ_FMT_Q8, glu ? ov::DQ_ACT_GLU : 0, xbfp);
        gen_ms += ms_since(t0);
        a->update_ctrl_seq();
        seq_ms += ms_since(t0);
        return *dense_runs.emplace(key, std::move(a)).first->second;
    }

    /// \brief y[dq_rows(T)][y_pitch] = product p of x[dq_rows(T)][Din] (bf16 rows, or bfp16 A tiles when xbfp; the
    ///        buffers synced by the caller)
    void dense(prof_cat cat, product p, buffer<u8>& w, int T, uint32_t Din, bool glu, uint32_t reps, buffer<u16>& x, buffer<u16>& y,
               uint32_t y_pitch, double ops, bool xbfp = false) {
        // (by value: a queued run's app may be made again after this returns)
        run(cat, ops, xbfp ? ov::OP_DQX : ov::OP_DQ,
            [this, p, T, Din, glu, reps, y_pitch, xbfp](int from) -> npu_app& { return dense_app(p, T, from, Din, glu, reps, y_pitch, xbfp); }, y, x, w);
    }

    /// \brief the sx run of dense product p (Q8_0, S 1, nb | 8) over sx_rows(T) rows, the array coming from op `from`;
    ///        p PLE: the PLE block's matrices (ple_u)
    static constexpr int PLE = npu_decode::LM + 1;
    npu_app& sx_app(int p, int T, int from, uint32_t K, uint32_t y_pitch) {
        const int rows = (int)ov::sx_rows((uint32_t)T);
        const auto key = std::make_tuple(p, rows, from, 2);
        auto it = dense_runs.find(key);
        if (it != dense_runs.end()) return *it->second;
        if (dense_runs.size() >= 256 && runq.empty()) dense_runs.clear();   // (not under a queued run)
        const auto t0 = clk::now();
        auto a = std::make_unique<npu_app>(am->create_app());
        use_elf_writer(*a);
        ov::sx_job j;
        j.rows = (uint32_t)rows;
        j.y_pitch = y_pitch;
        j.w = p == PLE ? q8_weights(ple_u, 1) : q8_weights((product)p, 1);
        j.x_groups = (uint32_t)rows / 8;
        int c = from;
        ov::gen_sx_seq(a->seq(), c, j, K);
        gen_ms += ms_since(t0);
        a->update_ctrl_seq();
        seq_ms += ms_since(t0);
        return *dense_runs.emplace(key, std::move(a)).first->second;
    }

    /// \brief y[sx_rows(T)][y_pitch] = product p of x[sx_rows(T)][K] in the sx layout (the buffers synced by the caller)
    void dense_sx(prof_cat cat, int p, buffer<u8>& w, int T, uint32_t K, buffer<u16>& x, buffer<u16>& y, uint32_t y_pitch, double ops) {
        run(cat, ops, ov::OP_SX, [this, p, T, K, y_pitch](int from) -> npu_app& { return sx_app(p, T, from, K, y_pitch); }, y, x, w);
    }

    /// \brief the hcT run of G groups (all 64 G units: the padding tokens' y is dropped), the array coming from op `from`
    static constexpr int HCT = npu_decode::LM + 2;
    npu_app& hct_app(uint32_t G, int from) {
        const auto key = std::make_tuple(HCT, (int)G, from, 2);
        auto it = dense_runs.find(key);
        if (it != dense_runs.end()) return *it->second;
        if (dense_runs.size() >= 256 && runq.empty()) dense_runs.clear();   // (not under a queued run)
        const auto t0 = clk::now();
        auto a = std::make_unique<npu_app>(am->create_app());
        use_elf_writer(*a);
        ov::sx_job j;
        j.rows = HC_RANK;
        j.y_pitch = hct::S * G * 1024;
        j.x_groups = HC_RANK / 8;
        j.w.fmt = ov::DQ_FMT_Q8;
        j.w.base = 0;
        j.w.U = 64 * G;
        j.w.S = hct::S;
        j.w.nc = hct::NC;
        j.w.nb = hct::NB;
        j.w.G = G;
        j.w.w_ch = (size_t)G * hct::NC * hct::NB * ov::UNIT;
        int c = from;
        ov::gen_sx_seq(a->seq(), c, j, HCD);
        gen_ms += ms_since(t0);
        a->update_ctrl_seq();
        seq_ms += ms_since(t0);
        return *dense_runs.emplace(key, std::move(a)).first->second;
    }

    /// \brief layer il's mixer (2: the head's) down rows (times the 1 / HC the decode folds into them) as the hcT x:
    ///        bf16 q d / HC of each Q8_0 value, in the sx layout of 256 rows; made on first use
    buffer<u16>& hct_down(int il, int mixer) {
        std::unique_ptr<buffer<u16>>& b = hct_x.at(mixer == 2 ? 2 * NL : 2 * il + mixer);
        if (b) return *b;
        const auto t0 = clk::now();
        const weights& W = dec->host_weights();
        const qmat& q = mixer == 2 ? W.hc_head.down : mixer == 1 ? W.layer[il].hc_ffn.down : W.layer[il].hc_attn.down;
        std::vector<float> f((size_t)HC_RANK * HCD);
        const int CB = HCD / QCOLS;
        par_for(HC_RANK / QROWS * CB, [&](int k) {
            const int rb = k / CB, cb = k % CB;
            const u8* blk = q.block(rb, cb);
            for (int r = 0; r < QROWS; r++)
                for (int g = 0; g < QCOLS / 32; g++) {
                    u16 d;
                    std::memcpy(&d, blk + 2 * (g * 32 + r), 2);
                    const float df = bf2f(f2bf(bf2f(d) * (1.0f / HC)));
                    float* o = f.data() + (size_t)(QROWS * rb + r) * HCD + QCOLS * cb + 32 * g;
                    for (int c = 0; c < 32; c++) o[c] = (float)(int8_t)blk[512 + (32 * g + c) * 32 + r] * df;
                }
        });
        b = std::make_unique<buffer<u16>>(am->create_bo_buffer<u16>(xq_elems(HC_RANK, HCD)));
        pack_sx(reinterpret_cast<u8*>(b->data()), f.data(), HCD, HC_RANK, HC_RANK);
        b->sync_to_device();
        conv_ms += ms_since(t0);
        return *b;
    }

    /// \brief the experts' run for the array coming from a run of its own op (its commands and kernel), made on a
    ///        worker; the ms of the commands and of the whole returned
    static std::future<std::pair<double, double>> expert_cmds(npu_app& a, const std::vector<ov::dq_job>& jobs, uint32_t Din, int act,
                                                              bool xbfp) {
        return std::async(std::launch::async, [&a, &jobs, Din, act, xbfp] {
            const auto t0 = clk::now();
            int c = after(xbfp ? ov::OP_DQX : ov::OP_DQ);
            gen_expert_seq(a.seq(), c, jobs, Din, act, xbfp);
            const double gen = ms_since(t0);
            a.update_ctrl_seq();
            return std::make_pair(gen, ms_since(t0));
        });
    }

    /// \brief the experts' run a for the array coming from op `from`: the worker's when it was made for it, else made
    ///        again now
    npu_app& expert_app(npu_app& a, std::future<std::pair<double, double>>& cmds, const std::vector<ov::dq_job>& jobs, uint32_t Din,
                        int act, int from, bool xbfp) {
        if (cmds.valid()) {
            const std::pair<double, double> ms = cmds.get();
            gen_ms += ms.first;
            seq_ms += ms.second;
        }
        if (from != after(xbfp ? ov::OP_DQX : ov::OP_DQ)) {
            const auto t0 = clk::now();
            int c = from;
            gen_expert_seq(a.seq(), c, jobs, Din, act, xbfp);
            gen_ms += ms_since(t0);
            a.update_ctrl_seq();
            seq_ms += ms_since(t0);
        }
        return a;
    }
};

npu_prefill::npu_prefill(npu_xclbin_manager& mgr, const std::string& xclbin, npu_decode& dec) : p_(std::make_unique<Impl>()) {
    Impl& P = *p_;
    P.dec = &dec;
    P.am = mgr.register_xclbin(xclbin);
    for (std::unique_ptr<npu_app>* a : {&P.exp_gu, &P.exp_gu2, &P.exp_dn, &P.exp_dn2}) {
        *a = std::make_unique<npu_app>(P.am->create_app());
        use_elf_writer(**a);
    }
    // the shapes the overlay takes (its README); the decode's rounds are planned for them
    if (P.pitch(npu_decode::SH_GU, true) != SFF || P.pitch(npu_decode::SH_D, false) != D || P.pitch(npu_decode::O_PROJ, false) != D
        || P.pitch(npu_decode::HCU_A, false) != HCD || P.pitch(npu_decode::HCD_A, false) != 512)
        throw std::runtime_error("qwen4_moe prefill: the decode's rounds do not have the overlay's shapes");
    // sx takes a round whose groups' units divide the 8 a column takes per pass, of one split (mHC down: of two, whose
    // partial sums the reader adds)
    const std::pair<product, int> sx_ops[] = {{npu_decode::HCU_A, SX_HC}, {npu_decode::HCU_F, SX_HC}, {npu_decode::IN_G, SX_IN},
                                              {npu_decode::IN_A, SX_IN}, {npu_decode::O_PROJ, SX_OUT},
                                              {npu_decode::HCD_A, SX_HCD}, {npu_decode::HCD_F, SX_HCD}};
    for (const auto& [p, bit] : sx_ops) {
        const npu_decode::dense_units u = dec.units(p);
        P.sx[p] = (sx_mask() & bit) && (u.S == 1 || (bit == SX_HCD && u.S == 2)) && 8 % u.nb == 0;
    }
    P.sx_hcd = P.sx[npu_decode::HCD_A] && P.sx[npu_decode::HCD_F];
    P.sx[npu_decode::HCD_A] = P.sx[npu_decode::HCD_F] = P.sx_hcd;
    // hcT where both mHC products are on sx and every down matrix is Q8_0 256 x HCD
    {
        const weights& W = dec.host_weights();
        auto q8 = [](const qmat& q) { return q.fmt == qfmt::q80 && q.N == HC_RANK && q.K == HCD && q.data; };
        bool ok = P.sx_hcd && P.sx[npu_decode::HCU_A] && P.sx[npu_decode::HCU_F] && q8(W.hc_head.down);
        for (int il = 0; ok && il < NL; il++) ok = q8(W.layer[il].hc_attn.down) && q8(W.layer[il].hc_ffn.down);
        P.hct_ok = ok;
        P.hct_x.resize(2 * NL + 1);
    }
    // the attention kernel beside the overlay, when there is one
    if (npu_attn::on()) {
        const size_t slash = xclbin.find_last_of("/\\");
        const std::string attn = (slash == std::string::npos ? std::string() : xclbin.substr(0, slash + 1)) + "attn_bfp16c.xclbin";
        if (std::FILE* f = std::fopen(attn.c_str(), "rb")) {
            std::fclose(f);
            try {
                P.at = std::make_unique<npu_attn>(mgr, attn);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "qwen4_moe prefill: attention on the host (%s)\n", e.what());
            }
        }
    }
    // the PLE block's key | value rows stacked (HCD + D rows of PLE_DIM), 4 units a group (sx: nb | 8)
    const layer_weights& L = dec.host_weights().layer[PLE_LAYER];
    if (ple_npu() && L.ple_key && L.ple_value) {
        constexpr int N = HCD + D;
        std::vector<u8> q((size_t)N / QROWS * (PLE_DIM / QCOLS) * Q80_BYTES);
        q8_from_bf16(q.data(), L.ple_key, HCD, PLE_DIM);
        q8_from_bf16(q.data() + (size_t)HCD / QROWS * (PLE_DIM / QCOLS) * Q80_BYTES, L.ple_value, D, PLE_DIM);
        const qmat m{qfmt::q80, N, PLE_DIM, q.data()};
        P.ple_u = npu_decode::pack_dense(m, 4, nullptr);
        if (P.ple_u.S == 1 && 8 % P.ple_u.nb == 0) {
            P.ple_w = std::make_unique<buffer<u8>>(P.am->create_bo_buffer<u8>(npu_decode::dense_bytes(P.ple_u)));
            npu_decode::pack_dense(m, 4, P.ple_w->data());
            P.ple_w->sync_to_device();
        }
    }
}

bool npu_prefill::ple_on(int T) const {
    static const int min_t = std::getenv("Q4M_PLE_NPU_MIN") ? std::atoi(std::getenv("Q4M_PLE_NPU_MIN")) : 256;
    return p_->ple_w != nullptr && (T >= min_t || head_pass(p_->P0, T));
}

void npu_prefill::ple(const float* emb, int T, float* key, float* value) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    constexpr int N = HCD + D;
    const int R = (int)ov::sx_rows((uint32_t)T);
    const uint32_t pitch = (uint32_t)(P.ple_u.S * ((P.ple_u.U + 63) / 64) * 1024);
    buffer<u16>& x = P.ensure(P.xp, xq_elems(R, PLE_DIM));
    P.put_sx(x, emb, PLE_DIM, T, R);
    buffer<u16>& y = P.ensure(P.yp, (size_t)R * pitch);
    P.dense_sx(P_PLE, Impl::PLE, *P.ple_w, T, PLE_DIM, x, y, pitch, 2.0 * T * PLE_DIM * N);
    P.sync_from(y, (size_t)T * pitch);
    const auto t1 = clk::now();
    from_bf16(key, HCD, y.data(), pitch, T);
    from_bf16(value, D, y.data() + HCD, pitch, T);
    P.conv_ms += ms_since(t1);
    P.pf[P_PLE].total_ms += ms_since(t0);
}

npu_prefill::~npu_prefill() = default;

void npu_prefill::begin(int P0) {
    p_->configured = OP_NONE;
    p_->P0 = P0;
}

namespace {
// fewer rows: the host's attention is about as fast (Q4M_NPU_ATTN_MIN)
int attn_min_t() {
    static const int v = std::getenv("Q4M_NPU_ATTN_MIN") ? std::atoi(std::getenv("Q4M_NPU_ATTN_MIN")) : 256;
    return v;
}
bool attn_presw() {
    static const bool v = [] { const char* e = std::getenv("Q4M_ATTN_PRESW"); return !e || std::atoi(e) != 0; }();
    return v;
}
}  // namespace

void npu_prefill::attn_ahead(int T) {
    Impl& P = *p_;
    if (!P.at || (T < attn_min_t() && !head_pass(P.P0, T)) || !attn_presw()) return;
    P.configured = OP_NONE;
    P.at->pre_switch();
}

bool npu_prefill::attn(const float* qf, const u16* kc, const u16* vc, int P0, int T, float* o) {
    Impl& P = *p_;
    if (!P.at || (T < attn_min_t() && !head_pass(P.P0, T))) return false;
    P.configured = OP_NONE;   // another hw_context runs: the overlay's next run switches in full
    if (!attn_presw()) return P.at->run(qf, kc, vc, P0, T, o);
    return P.at->run(qf, kc, vc, P0, T, o, [&P] {
        if (!P.pre_app) {
            P.pre_app = std::make_unique<npu_app>(P.am->create_app());
            use_elf_writer(*P.pre_app);
            P.pre_bo = std::make_unique<buffer<u16>>(P.pre_app->create_bo_buffer<u16>(1024));
            npu_sequence* seq = P.pre_app->seq();
            seq->clear_cmds();
            ov::write_reg(seq, 2, 0, ov::RTP_ADDR + 4 * ov::RTP_SWITCHED, 1);
            seq->cmds2seq();
        }
        P.pre.emplace(P.pre_app->create_run(*P.pre_bo, *P.pre_bo, *P.pre_bo));
        P.pre->start();
    });
}

void npu_prefill::hc(int il, int mixer, const float* xn, int T, float* gate) {
    Impl& P = *p_;
    uint32_t nb = 0, rg = 16;
    if (u8* q = hc_xq(T, nb, rg)) {
        const auto t0 = clk::now();
        if (P.sx_hcd) pack_sx(q, xn, HCD, T, (int)nb * 8);
        else pack_f32(q, xn, HCD, T, (int)nb * 16);
        P.conv_ms += ms_since(t0);
    } else {
        u16* x = hc_x(T);
        const auto t0 = clk::now();
        to_bf16(x, HCD, xn, HCD, T, T);
        P.conv_ms += ms_since(t0);
    }
    const u16* y = hc_bf16(il, mixer, T);
    const auto t1 = clk::now();
    from_bf16(gate, HCD, y, HCD, T);
    P.conv_ms += ms_since(t1);
}

u16* npu_prefill::hc_x(int T) {
    Impl& P = *p_;
    const int R = (int)ov::dq_rows(T);
    buffer<u16>& x = P.ensure(P.xa, (size_t)R * HCD);
    std::memset(x.data() + (size_t)T * HCD, 0, (size_t)(R - T) * HCD * sizeof(u16));
    P.hc_q = false;
    P.hc_t = false;
    return x.data();
}

u8* npu_prefill::hc_xt(int T) {
    Impl& P = *p_;
    if (!P.hct_ok || !hct_env(P.P0, T)) return nullptr;
    const size_t n = hct::bytes(T);
    // the units past T's tokens are never read back (their y columns are dropped)
    if (!P.xt || P.xt->size() < n) P.xt = std::make_unique<buffer<u8>>(P.am->create_bo_buffer<u8>(n + n / 4));
    P.hc_t = true;
    return P.xt->data();
}

u8* npu_prefill::hc_xq(int T, uint32_t& nb, uint32_t& rg) {
    Impl& P = *p_;
    P.hc_t = false;
    if (P.sx_hcd) {
        const int R = (int)ov::sx_rows((uint32_t)T);
        u8* x = reinterpret_cast<u8*>(P.ensure(P.xa, xq_elems(R, HCD)).data());
        nb = (uint32_t)R / 8;
        rg = 8;
        for (int t = T; t < R; t++)
            for (uint32_t c = 0; c < HCD; c += 8) std::memset(x + ov::sx_off(nb, (uint32_t)t, c), 0, xq::XB_ROW8);
        P.hc_q = true;
        return x;
    }
    if (!P.dqx_hc) return nullptr;
    const int R = (int)ov::dq_rows(T);
    u8* x = reinterpret_cast<u8*>(P.ensure(P.xa, xq_elems(R, HCD)).data());
    nb = (uint32_t)R / 16;
    rg = 16;
    for (int t = T; t < R; t++) xq::zero_row(x, nb, (uint32_t)t, HCD);
    P.hc_q = true;
    return x;
}

const u16* npu_prefill::hc_bf16(int il, int mixer, int T) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const product down = mixer == 1 ? npu_decode::HCD_F : npu_decode::HCD_A, up = mixer == 1 ? npu_decode::HCU_F : npu_decode::HCU_A;
    buffer<u8>& w = P.dec->dense_buffer(mixer == 2 ? NL : il);
    const int R = (int)ov::dq_rows(T);
    constexpr uint32_t UP_DIN = 512;   // mHC up's x: 256 columns, zero padded
    const bool q = P.hc_q, sxd = P.sx[down], ht = P.hc_t;
    // mHC down's rows and y pitch (sx: two partial sums, at 0 and 1024)
    const int RD = P.rows_of(down, T);
    const uint32_t LO = sxd ? P.y_pitch(down) : 512, PART = sxd ? LO / 2 : 0;
    const bool sxu = P.sx[up];
    const int RU = P.rows_of(up, T);   // mHC up's rows
    buffer<u16>& x2 = P.ensure(P.xb, (size_t)RU * UP_DIN);
    buffer<u16>& y = P.ensure(P.yb, (size_t)std::max(R, RU) * HCD);
    if (ht) {
        // transposed: y [256][LT] = down . xn^T, token t's partial sums at t and LT / 2 + t of each row
        const uint32_t G = hct::groups(T), LT = hct::y_pitch(T);
        buffer<u16>& dx = P.hct_down(il, mixer);
        buffer<u16>& yt = P.ensure(P.yt, (size_t)HC_RANK * LT);
        buffer<u8>& xt = *P.xt;
        {
            const auto t1 = clk::now();
            Impl::sync_pieces(hct::bytes(T), [&](size_t o, size_t n) { xt.sync_range_to_device_exact(o, n); });
            P.sync_ms += ms_since(t1);
        }
        P.run(P_HC, 2.0 * T * HCD * HC_RANK, ov::OP_SX, [&](int from) -> npu_app& { return P.hct_app(G, from); }, yt, dx, xt);
        P.sync_from(yt, (size_t)HC_RANK * LT);
        u8* d = reinterpret_cast<u8*>(x2.data());
        const uint32_t G8 = (uint32_t)RU / 8, HALF = LT / 2;
        par_for((int)G8, [&](int g) {
            alignas(64) float v[8][HC_RANK];   // the sx path's values exactly (its partial sums added, then silu)
            const int r0 = 8 * g;
            const __mmask8 in = (__mmask8)(T - r0 >= 8 ? 0xFF : (1u << std::max(0, T - r0)) - 1);   // tokens < T (else 0)
            for (int i = 0; i < HC_RANK; i += 2) {
                // the 8 tokens of rows i (lanes 0 .. 7) and i + 1 (lanes 8 .. 15) at offset o
                auto rows = [&](size_t o) {
                    const u16* s = yt.data() + (size_t)i * LT + r0 + o;
                    const __m256i u = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_maskz_loadu_epi16(in, s)), _mm_maskz_loadu_epi16(in, s + LT), 1);
                    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u), 16));
                };
                alignas(64) float e[16];
                _mm512_store_ps(e, silu16(_mm512_add_ps(rows(0), rows(HALF))));
                for (int k = 0; k < 8; k++) {
                    v[k][i] = e[k];
                    v[k][i + 1] = e[8 + k];
                }
            }
            for (int k = 0; k < 8; k++)
                for (uint32_t c = 0; c < (uint32_t)HC_RANK; c += 16)
                    xq::put16_f32(_mm512_load_ps(v[k] + c), d + ov::sx_off(G8, (uint32_t)(r0 + k), c), d + ov::sx_off(G8, (uint32_t)(r0 + k), c + 8));
        });
        P.sync_to(x2, xq_elems(RU, HC_RANK));
        P.dense_sx(P_HC, up, w, T, HC_RANK, x2, y, HCD, 2.0 * T * HC_RANK * HCD);
        P.sync_from(y, (size_t)T * HCD);
        P.pf[P_HC].total_ms += ms_since(t0);
        return y.data();
    }
    buffer<u16>& x = P.ensure(P.xa, q ? xq_elems(RD, HCD) : (size_t)R * HCD);
    buffer<u16>& lo = P.ensure(P.ya, (size_t)RD * LO);
    P.sync_to(x, q ? xq_elems(RD, HCD) : (size_t)R * HCD);
    if (sxd) P.dense_sx(P_HC, down, w, T, HCD, x, lo, LO, 2.0 * T * HCD * HC_RANK);
    else P.dense(P_HC, down, w, T, HCD, false, 1, x, lo, LO, 2.0 * T * HCD * HC_RANK, q);
    P.sync_from(lo, (size_t)T * LO);
    // silu of mHC down's values [i, i + 16) of row r (sx: its partial sums added), 0 past the tokens
    auto silu_lo = [&](int r, int i) {
        if (r >= T) return _mm512_setzero_ps();
        const u16* s = lo.data() + (size_t)r * LO + i;
        return silu16(sxd ? _mm512_add_ps(load_bf16x16(s), load_bf16x16(s + PART)) : load_bf16x16(s));
    };
    // silu (the down weights carry the 1 / HC); mHC up streams its weights twice against the 512 columns (sx: once
    // against its 256). The same values in each layout
    if (sxu) {
        u8* d = reinterpret_cast<u8*>(x2.data());
        const uint32_t G8 = (uint32_t)RU / 8;
        par_for((int)G8, [&](int g) {
            for (int r = 8 * g; r < 8 * g + 8; r++)
                for (uint32_t c = 0; c < (uint32_t)HC_RANK; c += 16)
                    xq::put16_f32(silu_lo(r, (int)c), d + ov::sx_off(G8, (uint32_t)r, c), d + ov::sx_off(G8, (uint32_t)r, c + 8));
        });
        P.sync_to(x2, xq_elems(RU, HC_RANK));
    } else if (q) {
        u8* d = reinterpret_cast<u8*>(x2.data());
        const uint32_t NB = (uint32_t)R / 16;
        par_for((int)NB, [&](int b) {
            for (int r = 16 * b; r < 16 * b + 16; r++)
                for (uint32_t c = 0; c < UP_DIN; c += 16)
                    xq::put16_f32(c < (uint32_t)HC_RANK ? silu_lo(r, (int)c) : _mm512_setzero_ps(), d + xq::off(NB, (uint32_t)r, c),
                                  d + xq::off(NB, (uint32_t)r, c + 8));
        });
        P.sync_to(x2, xq_elems(R, UP_DIN));
    } else {
        par_for(R, [&](int r) {
            u16* d = x2.data() + (size_t)r * UP_DIN;
            for (int i = 0; i < HC_RANK; i += 16) {
                alignas(64) float e[16];
                _mm512_store_ps(e, silu_lo(r, i));
                for (int k = 0; k < 16; k++) d[i + k] = f2bf(e[k]);
            }
            std::memset(d + HC_RANK, 0, (UP_DIN - HC_RANK) * sizeof(u16));
        });
        P.sync_to(x2, (size_t)R * UP_DIN);
    }
    if (sxu) P.dense_sx(P_HC, up, w, T, HC_RANK, x2, y, HCD, 2.0 * T * HC_RANK * HCD);
    else P.dense(P_HC, up, w, T, UP_DIN, false, 2, x2, y, HCD, 2.0 * T * HC_RANK * HCD, q);
    P.sync_from(y, (size_t)T * HCD);
    P.pf[P_HC].total_ms += ms_since(t0);
    return y.data();
}

void npu_prefill::in_proj(int il, const float* xin, int T, float* yout) {
    size_t ld = 0;
    const u16* y = in_proj_bf16(il, xin, T, ld);
    const auto t0 = clk::now();
    from_bf16(yout, is_attn(il) ? IN_ATTN : IN_GDN, y, ld, T);
    p_->conv_ms += ms_since(t0);
}

const u16* npu_prefill::in_proj_bf16(int il, const float* xin, int T, size_t& ld) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const product p = is_attn(il) ? npu_decode::IN_A : npu_decode::IN_G;
    const int N = is_attn(il) ? IN_ATTN : IN_GDN;
    const uint32_t pitch = P.y_pitch(p);
    buffer<u16>& x = P.put_x(P.xa, p, xin, D, T, P.dqx);
    buffer<u16>& y = P.ensure(P.ya, (size_t)P.rows_of(p, T) * pitch);
    P.proj(P_IN, p, P.dec->dense_buffer(il), T, D, x, y, 2.0 * T * D * N, P.dqx);
    P.sync_from(y, (size_t)T * pitch);
    P.pf[P_IN].total_ms += ms_since(t0);
    ld = pitch;
    return y.data();
}

void npu_prefill::out_proj(int il, const float* o, int T, float* out) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const int K = is_attn(il) ? QD : GVD;
    const int R = P.rows_of(npu_decode::O_PROJ, T);
    buffer<u16>& x = P.put_x(P.xa, npu_decode::O_PROJ, o, K, T, P.dqx);
    buffer<u16>& y = P.ensure(P.ya, (size_t)R * D);
    P.proj(P_OUT, npu_decode::O_PROJ, P.dec->dense_buffer(il), T, K, x, y, 2.0 * T * K * D, P.dqx);
    P.get(out, D, y, D, T, R);
    P.pf[P_OUT].total_ms += ms_since(t0);
}

void npu_prefill::in_put(int s, int il, const float* xin, int T) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const product p = is_attn(il) ? npu_decode::IN_A : npu_decode::IN_G;
    P.put_x(P.slot_x(s), p, xin, D, T, P.dqx);
    P.ensure(P.slot_y(s), (size_t)P.rows_of(p, T) * P.y_pitch(p));
    P.pf[P_IN].total_ms += ms_since(t0);
}

void npu_prefill::out_put(int s, int il, const float* o, int T) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const int K = is_attn(il) ? QD : GVD;
    P.put_x(P.slot_x(s), npu_decode::O_PROJ, o, K, T, P.dqx);
    P.ensure(P.slot_y(s), (size_t)P.rows_of(npu_decode::O_PROJ, T) * D);
    P.pf[P_OUT].total_ms += ms_since(t0);
}

void npu_prefill::start(int s, bool out, int il, int T) {
    Impl& P = *p_;
    P.run_worker.post([&P, s, out, il, T] { P.step(s, out, il, T); });
}

void npu_prefill::start_pair(int s, bool out, int T, int s2, bool out2, int T2, int il) {
    Impl& P = *p_;
    // the two runs queued (Q4M_RUNQ=0: each waited for)
    P.run_worker.post([&P, s, out, T, s2, out2, T2, il] {
        struct queue_guard {
            Impl& P;
            ~queue_guard() { P.abandon(); }
        } qg{P};
        P.queue_runs = runq_on();
        P.step(s, out, il, T);
        P.step(s2, out2, il, T2);
        const auto t0 = clk::now();
        P.drain();
        P.queue_runs = false;
        P.pf[out2 ? P_OUT : P_IN].step_ms += ms_since(t0);
    });
}

void npu_prefill::wait() { p_->run_worker.wait(); }

const u16* npu_prefill::in_take(int s, int il, int T, size_t& ld) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const uint32_t pitch = P.y_pitch(is_attn(il) ? npu_decode::IN_A : npu_decode::IN_G);
    buffer<u16>& y = *P.slot_y(s);
    P.sync_from(y, (size_t)T * pitch);
    P.pf[P_IN].total_ms += ms_since(t0);
    ld = pitch;
    return y.data();
}

void npu_prefill::out_take(int s, int il, int T, float* out) {
    Impl& P = *p_;
    (void)il;
    const auto t0 = clk::now();
    P.get(out, D, *P.slot_y(s), D, T, P.rows_of(npu_decode::O_PROJ, T));
    P.pf[P_OUT].total_ms += ms_since(t0);
}

void npu_prefill::moe(int il, const float* xin, int T, const int* top, const float* topw, const float* sgate, float* out) {
    Impl& P = *p_;
    const auto t0 = clk::now();
    const int R = (int)ov::dq_rows(T);

    buffer<u16>& x = P.ensure(P.xa, (size_t)R * D);
    buffer<u16>& sh = P.ensure(P.ya, (size_t)R * SFF);
    buffer<u16>& sd = P.ensure(P.yb, (size_t)R * D);

    const layer_weights& L = P.dec->host_weights().layer[il];
    // the gate | up products take x as bfp16 A tiles (the downs' x is the NPU's own bf16 y)
    const bool q = P.dqx_moe && !L.host_moe.valid();
    static const bool ovl = [] { const char* e = std::getenv("Q4M_MOE_OVL"); return !e || std::atoi(e) != 0; }();
    // with dqx and the overlap, the shared expert's x made once the experts' commands and x are under way (they take
    // xin; Q4M_MOE_EARLY=0: first)
    static const bool early = [] { const char* e = std::getenv("Q4M_MOE_EARLY"); return !e || std::atoi(e) != 0; }();
    const bool late_x = q && ovl && early;
    if (!late_x) {
        if (q) P.put_q(x, xin, D, T, R);
        else P.put(x, D, xin, D, T, R);
    }
    if (L.host_moe.valid()) {
        // Overlap NPU Q8_0 shared expert (SH_GU + SH_D + sync_from) on persistent `sh_worker`
        // with host AVX-512BW VNNI routed experts (disjoint buffers/state; guard joins on unwind).
        buffer<u8>& w = P.dec->dense_buffer(il);
        P.sh_worker.post([&] {
            P.dense(P_SH, npu_decode::SH_GU, w, T, D, true, 1, x, sh, SFF, 2.0 * T * D * 2 * SFF);
            P.dense(P_SH, npu_decode::SH_D, w, T, SFF, false, 1, sh, sd, D, 2.0 * T * SFF * D);
            P.sync_from(sd, (size_t)R * D);
        });
        struct sh_guard {
            side_thread& w;
            bool waited = false;
            ~sh_guard() {
                if (!waited) {
                    try { w.wait(); } catch (...) {}
                }
            }
        } guard{P.sh_worker};

        std::vector<float> routed((size_t)T * D);
        vnni::eval_host_moe_batch(routed.data(), xin, top, topw, L.host_moe, T, D, FF, NE, TOPK);
        guard.waited = true;
        P.sh_worker.wait();

        const auto tg = clk::now();
        par_for(T, [&](int t) {
            float* o = out + (size_t)t * D;
            const u16* s = sd.data() + (size_t)t * D;
            const float* r = routed.data() + (size_t)t * D;
            const float sg = sgate[t];
            for (int d = 0; d < D; d++) o[d] = sg * bf2f(s[d]) + r[d];
        });
        P.conv_ms += ms_since(tg);
        P.moe_ms += ms_since(t0);
        return;
    }

    // the routed experts: tokens grouped by expert, each expert's rows padded to the rows its job computes
    std::vector<int> cnt(NE, 0), row0(NE + 1, 0), slot((size_t)T * TOPK);
    for (int i = 0; i < T * TOPK; i++) cnt[top[i]]++;
    for (int e = 0; e < NE; e++) row0[e + 1] = row0[e] + (cnt[e] ? (int)ov::dq_rows(cnt[e]) : 0);
    {
        std::vector<int> fill(row0.begin(), row0.end() - 1);
        for (int i = 0; i < T * TOPK; i++) slot[i] = fill[top[i]]++;
    }
    const int RE = row0[NE];
    std::vector<ov::dq_job> jgu, jdn;
    for (int e = 0; e < NE; e++) {
        if (!cnt[e]) continue;
        ov::dq_job j;
        j.row = (uint32_t)row0[e];
        j.rows = (uint32_t)cnt[e];
        j.w.fmt = ov::DQ_FMT_Q4K;
        j.groups = FF / 32;   // 32 GLU channels per group
        j.y_pitch = FF;
        j.w.base = (size_t)e * npu_decode::expert_gate_up_bytes();
        j.w.gunits = 16;
        // dqx: each expert's x a layout of its own (one of all the rows would pass the DMA's stride)
        if (q) j.xb_off = (size_t)row0[e] / 16 * (D / 512) * xq::XB_BLOCK;
        jgu.push_back(j);
        j.xb_off = 0;
        j.groups = D / 64;
        j.y_pitch = D;
        j.w.base = (size_t)e * npu_decode::expert_down_bytes();
        j.w.gunits = 4;
        jdn.push_back(j);
    }
    // their runs are made while the NPU runs the shared expert and the gate | up (each run follows a run of its op:
    // the shared expert's gate | up, its down); the down's once the gate | up's is made, so the first needed has the
    // cores to itself (Q4M_DN_LATE=0: both at once)
    static const bool dn_late = [] { const char* e = std::getenv("Q4M_DN_LATE"); return !e || std::atoi(e) != 0; }();
    // the gate | up in two runs (Q4M_EXP_SPLIT: % of the rows in the first, default 35; 0: one run): the first's
    // commands are written in about a third of the time, the second's while it runs. Each expert keeps its job (its
    // tile height, its results)
    static const int split_pct = [] { const char* e = std::getenv("Q4M_EXP_SPLIT"); return e ? std::atoi(e) : 35; }();
    std::vector<ov::dq_job> jgb;
    double fa = 1;   // the first run's share of the rows
    if (split_pct > 0 && split_pct < 100) {
        size_t na = 0;
        while (na < jgu.size() && (int64_t)jgu[na].row * 100 < (int64_t)RE * split_pct) na++;
        if (na > 0 && na < jgu.size()) {
            int ra = 0;
            for (size_t k = 0; k < na; k++) ra += (int)jgu[k].rows;
            fa = (double)ra / (T * TOPK);
            jgb.assign(jgu.begin() + (std::ptrdiff_t)na, jgu.end());
            jgu.resize(na);
        }
    }
    // with queued runs, the down in two runs too (Q4M_DN_SPLIT: % of the rows in the first, default 75; 0: one run):
    // the first's y read in and combined while the second runs
    static const int dn_pct = [] { const char* e = std::getenv("Q4M_DN_SPLIT"); return e ? std::atoi(e) : 75; }();
    std::vector<ov::dq_job> jdb;
    int RA = RE;      // the first down run's rows
    double fd = 1;   // its share of the rows
    if (q && ovl && runq_on() && dn_pct > 0 && dn_pct < 100) {
        size_t na = 0;
        while (na < jdn.size() && (int64_t)jdn[na].row * 100 < (int64_t)RE * dn_pct) na++;
        if (na > 0 && na < jdn.size()) {
            int ra = 0;
            for (size_t k = 0; k < na; k++) ra += (int)jdn[k].rows;
            fd = (double)ra / (T * TOPK);
            RA = (int)jdn[na].row;
            jdb.assign(jdn.begin() + (std::ptrdiff_t)na, jdn.end());
            jdn.resize(na);
        }
    }
    std::future<std::pair<double, double>> cgu = Impl::expert_cmds(*P.exp_gu, jgu, D, ov::DQ_ACT_GLU, q), cgb, cdn, cdb;
    if (!dn_late) cdn = Impl::expert_cmds(*P.exp_dn, jdn, FF, 0, false);

    buffer<u16>& xe = P.ensure(P.xe, q ? xq_elems(RE, D) : (size_t)RE * D);
    buffer<u16>& gu = P.ensure(P.ye_gu, (size_t)RE * FF);
    buffer<u16>& dn = P.ensure(P.ye_dn, (size_t)RE * D);
    // the experts' x (gathered by expert, padded) and its sync; on sh_worker while the NPU runs the shared expert
    // (Q4M_MOE_OVL=0: after it)
    auto gather = [&] {
        const auto tg = clk::now();
        if (q) {
            // each token's row converted once, then its 9-byte blocks copied into each expert's layout, a 16-row block
            // per task (Q4M_MOE_XROW=0: every row converted in place)
            static const bool xrow = [] { const char* e = std::getenv("Q4M_MOE_XROW"); return !e || std::atoi(e) != 0; }();
            // with xrow: each 16-row x 512-k block of the layout made in L1, then streamed past the caches (the sync then
            // has little to flush; Q4M_GATHER_NT=0: written in place)
            static const bool nt_env = [] { const char* e = std::getenv("Q4M_GATHER_NT"); return !e || std::atoi(e) != 0; }();
            constexpr uint32_t RB = D / 8 * xq::XB_ROW8;   // bytes of a token's row
            if (xrow) {
                P.xrow.resize((size_t)T * RB);
                par_for(T, [&](int t) {
                    const float* s = xin + (size_t)t * D;
                    u8* d = P.xrow.data() + (size_t)t * RB;
                    for (uint32_t c = 0; c < (uint32_t)D; c += 16)
                        xq::put16_f32(_mm512_loadu_ps(s + c), d + c / 8 * xq::XB_ROW8, d + c / 8 * xq::XB_ROW8 + xq::XB_ROW8);
                });
            }
            std::vector<int> tok(RE, -1), blk_e(RE / 16);
            for (int i = 0; i < T * TOPK; i++) tok[slot[i]] = i / TOPK;
            for (int e = 0; e < NE; e++)
                for (int b = row0[e] / 16; b < row0[e + 1] / 16; b++) blk_e[b] = e;
            u8* const base = reinterpret_cast<u8*>(xe.data());
            const bool nt = nt_env && xrow && reinterpret_cast<uintptr_t>(base) % 64 == 0;
            par_for(RE / 16, [&](int b) {
                const int e = blk_e[b];
                const uint32_t NB = (uint32_t)(row0[e + 1] - row0[e]) / 16;
                u8* const lay = base + (size_t)row0[e] / 16 * (D / 512) * xq::XB_BLOCK;
                if (nt) {
                    static_assert(xq::XB_BLOCK % 64 == 0, "a block streams in whole lines");
                    alignas(64) u8 stg[xq::XB_BLOCK];
                    const uint32_t bb = (uint32_t)(b - row0[e] / 16);
                    for (uint32_t ch = 0; ch < (uint32_t)D / 512; ch++) {
                        for (uint32_t r = 0; r < 16; r++) {
                            const int t = tok[16 * b + r];
                            const u8* s = t < 0 ? nullptr : P.xrow.data() + (size_t)t * RB + ch * 64 * xq::XB_ROW8;
                            for (uint32_t k8 = 0; k8 < 64; k8++) {
                                u8* d = stg + k8 * xq::XB_K8 + r * xq::XB_ROW8;
                                if (s) std::memcpy(d, s + k8 * xq::XB_ROW8, xq::XB_ROW8);
                                else std::memset(d, 0, xq::XB_ROW8);
                            }
                        }
                        u8* const dst = lay + ((size_t)ch * NB + bb) * xq::XB_BLOCK;
                        for (uint32_t o = 0; o < xq::XB_BLOCK; o += 64)
                            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + o), _mm512_load_si512(stg + o));
                    }
                    return;
                }
                for (int g = 16 * b; g < 16 * b + 16; g++) {
                    const uint32_t r = (uint32_t)(g - row0[e]);
                    if (tok[g] < 0) {
                        xq::zero_row(lay, NB, r, D);
                        continue;
                    }
                    if (xrow) {
                        const u8* s = P.xrow.data() + (size_t)tok[g] * RB;
                        for (uint32_t c = 0; c < (uint32_t)D; c += 8) std::memcpy(lay + xq::off(NB, r, c), s + c / 8 * xq::XB_ROW8, xq::XB_ROW8);
                        continue;
                    }
                    const float* s = xin + (size_t)tok[g] * D;
                    for (uint32_t c = 0; c < (uint32_t)D; c += 16)
                        xq::put16_f32(_mm512_loadu_ps(s + c), lay + xq::off(NB, r, c), lay + xq::off(NB, r, c + 8));
                }
            });
            if (nt) _mm_sfence();
            P.conv_ms += ms_since(tg);
            P.sync_to(xe, xq_elems(RE, D));
            return;
        }
        par_for(T * TOPK, [&](int i) { std::memcpy(xe.data() + (size_t)slot[i] * D, x.data() + (size_t)(i / TOPK) * D, D * sizeof(u16)); });
        for (int e = 0; e < NE; e++)
            if (cnt[e]) std::memset(xe.data() + (size_t)(row0[e] + cnt[e]) * D, 0, (size_t)(row0[e + 1] - row0[e] - cnt[e]) * D * sizeof(u16));
        P.conv_ms += ms_since(tg);
        P.sync_to(xe, (size_t)RE * D);
    };
    struct worker_guard {   // joins the worker on unwind
        side_thread& w;
        bool armed = false;
        void wait() { armed = false; w.wait(); }
        ~worker_guard() {
            if (armed) try { w.wait(); } catch (...) {}
        }
    } wg{P.sh_worker};
    if (ovl) {
        wg.armed = true;
        P.sh_worker.post(gather);
    }
    if (late_x) P.put_q(x, xin, D, T, R);

    // the shared expert: gate | up with the fused GLU, then down on its y; with dqx (q) its down after the experts'
    // gate | up, so the two dqx runs and the two dq runs are each back to back
    buffer<u8>& w = P.dec->dense_buffer(il);
    const double eops = 2.0 * T * TOPK * D * FF;
    // with dqx: the five runs queued (Q4M_RUNQ=0: each waited for), the shared expert's y read in once its down is done
    struct queue_guard {   // the queue's runs waited for on unwind
        Impl& P;
        ~queue_guard() { P.abandon(); }
    } qg{P};
    P.queue_runs = q && ovl && runq_on();
    size_t sd_runs = 0;   // the queued runs up to the shared expert's down
    auto sh_down = [&] {
        P.dense(P_SH, npu_decode::SH_D, w, T, SFF, false, 1, sh, sd, D, 2.0 * T * SFF * D);
        sd_runs = P.runq.size();
        // the shared expert's y is final: read it in while the experts run
        if (ovl && !P.queue_runs) {
            wg.armed = true;
            P.sh_worker.post([&] { P.sync_from(sd, (size_t)R * D); });
        }
    };
    P.dense(P_SH, npu_decode::SH_GU, w, T, D, true, 1, x, sh, SFF, 2.0 * T * D * 2 * SFF, q);
    if (!q) P.dense(P_SH, npu_decode::SH_D, w, T, SFF, false, 1, sh, sd, D, 2.0 * T * SFF * D);
    if (ovl) wg.wait();
    else gather();
    if (!q && ovl) {
        wg.armed = true;
        P.sh_worker.post([&] { P.sync_from(sd, (size_t)R * D); });
    }

    // each gate | up run starts the next run's commands (the second gate | up's, then the down's) before it goes
    P.run(P_EGU, 2 * eops * fa, q ? ov::OP_DQX : ov::OP_DQ,
          [&](int from) -> npu_app& {
              npu_app& a = P.expert_app(*P.exp_gu, cgu, jgu, D, ov::DQ_ACT_GLU, from, q);
              if (!jgb.empty()) {
                  if (!cgb.valid()) cgb = Impl::expert_cmds(*P.exp_gu2, jgb, D, ov::DQ_ACT_GLU, q);
              } else if (dn_late && !cdn.valid()) cdn = Impl::expert_cmds(*P.exp_dn, jdn, FF, 0, false);
              return a;
          }, gu, xe, P.dec->experts_gate_up(il));
    if (!jgb.empty())
        P.run(P_EGU, 2 * eops * (1 - fa), q ? ov::OP_DQX : ov::OP_DQ,
              [&](int from) -> npu_app& {
                  npu_app& a = P.expert_app(*P.exp_gu2, cgb, jgb, D, ov::DQ_ACT_GLU, from, q);
                  if (dn_late && !cdn.valid()) cdn = Impl::expert_cmds(*P.exp_dn, jdn, FF, 0, false);
                  return a;
              }, gu, xe, P.dec->experts_gate_up(il));
    if (q) sh_down();
    P.run(P_EDN, eops * fd, ov::OP_DQ,
          [&](int from) -> npu_app& {
              npu_app& a = P.expert_app(*P.exp_dn, cdn, jdn, FF, 0, from, false);
              if (!jdb.empty() && !cdb.valid()) cdb = Impl::expert_cmds(*P.exp_dn2, jdb, FF, 0, false);
              return a;
          }, dn, gu, P.dec->experts_down(il));
    const size_t dn_runs = P.runq.size();   // the queued runs up to the first down
    if (!jdb.empty())
        P.run(P_EDN, eops * (1 - fd), ov::OP_DQ, [&](int from) -> npu_app& { return P.expert_app(*P.exp_dn2, cdb, jdb, FF, 0, from, false); },
              dn, gu, P.dec->experts_down(il));
    // the experts' y of rows below r1 added to out, in each token's expert order: a token's sum stops at its first
    // expert not read in yet and the next call goes on from there (the order, and so the results, of one run's)
    std::vector<uint8_t> kdone(jdb.empty() ? 0 : (size_t)T, 0);
    auto add_rows = [&](int r1) {
        par_for(T, [&](int t) {
            float* o = out + (size_t)t * D;
            int k = kdone[(size_t)t];
            for (; k < TOPK; k++) {
                const int sl = slot[(size_t)t * TOPK + k];
                if (sl >= r1) break;
                const float wk = topw[(size_t)t * TOPK + k];
                const u16* r = dn.data() + (size_t)sl * D;
                for (int d = 0; d < D; d++) o[d] += wk * bf2f(r[d]);
            }
            kdone[(size_t)t] = (uint8_t)k;
        });
    };
    if (P.queue_runs) {
        P.drain(sd_runs);
        wg.armed = true;
        P.sh_worker.post([&] { P.sync_from(sd, (size_t)R * D); });
        if (!jdb.empty()) {
            // the first down's y combined with the shared expert's while the second down runs
            P.drain(dn_runs);
            wg.wait();
            P.sync_from(dn, (size_t)RA * D);
            const auto tg = clk::now();
            par_for(T, [&](int t) {
                float* o = out + (size_t)t * D;
                const u16* s = sd.data() + (size_t)t * D;
                for (int d = 0; d < D; d++) o[d] = sgate[t] * bf2f(s[d]);
            });
            add_rows(RA);
            P.conv_ms += ms_since(tg);
        }
        P.drain();
        P.queue_runs = false;
    }
    if (ovl) wg.wait();
    else P.sync_from(sd, (size_t)R * D);
    const int r0 = jdb.empty() ? 0 : RA;   // the rows not read in yet
    P.sync_from(dn, (size_t)(RE - r0) * D, (size_t)r0 * D);

    auto tg = clk::now();
    if (!jdb.empty()) add_rows(RE);
    else
        par_for(T, [&](int t) {
            float* o = out + (size_t)t * D;
            const u16* s = sd.data() + (size_t)t * D;
            for (int d = 0; d < D; d++) o[d] = sgate[t] * bf2f(s[d]);
            for (int k = 0; k < TOPK; k++) {
                const float wk = topw[(size_t)t * TOPK + k];
                const u16* r = dn.data() + (size_t)slot[(size_t)t * TOPK + k] * D;
                for (int d = 0; d < D; d++) o[d] += wk * bf2f(r[d]);
            }
        });
    P.conv_ms += ms_since(tg);
    P.moe_ms += ms_since(t0);
}

void npu_prefill::print_profile(int passes) {
    Impl& P = *p_;
    if (passes <= 0) passes = 1;
    std::fprintf(stderr, "prefill npu profile, per pass over %d:\n  %-9s %6s %9s %7s %8s %9s\n", passes, "product", "runs", "npu ms", "TOPS",
                 "prep ms", "+host ms");
    double run = 0, total = 0;
    for (int c = 0; c < P_N; c++) {
        const Impl::prof& p = P.pf[c];
        if (!p.runs) continue;
        const bool has_total = c == P_HC || c == P_IN || c == P_OUT;
        std::fprintf(stderr, "  %-9s %6.0f %9.2f %7.2f %8.2f", PROF_NAME[c], (double)p.runs / passes, p.run_ms / passes,
                     p.run_ms > 0 ? p.ops / (p.run_ms * 1e9) : 0.0, p.prep_ms / passes);
        if (has_total) std::fprintf(stderr, " %9.2f", (p.total_ms + p.step_ms) / passes);
        std::fprintf(stderr, "\n");
        run += p.run_ms;
        if (has_total) total += p.total_ms + p.step_ms;
    }
    total += P.moe_ms;
    std::fprintf(stderr, "  moe (shexp + experts + host glue) %.2f ms; sequences written %.2f ms (commands %.2f); npu %.2f ms; products %.2f ms\n",
                 P.moe_ms / passes, P.seq_ms / passes, P.gen_ms / passes, run / passes, total / passes);
    std::fprintf(stderr, "  host glue: bf16 conversion / gather / combine %.2f ms, buffer syncs %.2f ms\n", P.conv_ms / passes,
                 P.sync_ms / passes);
    for (Impl::prof& p : P.pf) p = Impl::prof();
    P.seq_ms = P.gen_ms = P.moe_ms = P.conv_ms = P.sync_ms = 0;
}

}  // namespace q4m
