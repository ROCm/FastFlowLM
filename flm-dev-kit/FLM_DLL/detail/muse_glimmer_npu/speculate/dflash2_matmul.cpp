// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_matmul.cpp
/// \brief see dflash2_matmul.hpp
///
/// Layout per matrix: 16 channels (core (c % 8, 3 + c / 8)), each with the same number of 16-row pairs (rows past N are zero
/// blocks). Per channel the weights BO holds one stream per K slice (K <= 3072 each): the task's header + x (the kernel
/// reads x from the stream; the host rewrites it every run, one copy per channel) and then the slice's units, [pair][column
/// block]; one BD per channel feeds all of it. The io BO takes the y units: per slice, per pair, two 96-float units whose
/// first 64 floats are [row 8][token 8].
///
/// A bfp16 matrix of 2 .. 16 K slices with few rows (kspl; Muse's [KP][D] kernel projections, 13 slices) is cut by K
/// instead: channel c is slice c of every row, its header + x in the io BO (written once, two BDs per channel), so the
/// host writes nsl copies of x instead of 16 x nsl; the host sums the channels' y.
///
/// Q4_K matrices (the package's FLM q4_k blocks) run as OP_PROJ8: K is cut into nsl slices (nsl divides 16, a slice
/// at most 3072 columns), 16 / nsl channels per slice, each channel one task: the groups (3 row blocks of 32 rows)
/// g0 .. g0 + ng - 1 of its slice, the blocks [group][column block][3] in the kernel's order (q4k_to_npu). The task's
/// header + x come from the io BO (written once per slice and group count, after the y area), the blocks from the
/// weights BO: two BDs per channel. y: per group 8 units, one per token (row i of the group at y[i]).
#include "dflash2_matmul.hpp"
#include "dflash2_q4nx_file.hpp"
#include "npu_utils/runtime_wait.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <immintrin.h>
#include <omp.h>

#if !defined(FLM_USE_HRX)
namespace muse_dflash2 {
namespace {
constexpr int UNIT = 4736, X_OFF = 128, YU = 96, NCH = 16, OP_PROJ8 = 8, OP_GEMMB = 11, OP_ATTN = 13, KMAX = 3072;
constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
// 64 floats (times s) -> bf16, rounded to nearest even
void f2bf64(const float* x, uint16_t* d, float s = 1.0f) {
    const __m512 vs = _mm512_set1_ps(s);
    for (int i = 0; i < 64; i += 16) {
        const __m256bh h = _mm512_cvtneps_pbh(_mm512_mul_ps(_mm512_loadu_ps(x + i), vs));
        std::memcpy(d + i, &h, sizeof h);   // no vector cast: MSVC and GCC type __m256bh differently
    }
}

// A run that does not complete leaves cores stalled; tearing its hw context down right away can wedge amdxdna
ert_cmd_state wait_run(xrt::run& run, int ms) {
    ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
    // spin on the state for up to 20 ms (the runs take 0.1 - 3 ms; the interrupt wake-up costs ~0.03 ms a run),
    // then the blocking wait below
    {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            for (;;) {
                st = run.state();
                if (st == ERT_CMD_STATE_COMPLETED) return st;
                if (st != ERT_CMD_STATE_NEW && st != ERT_CMD_STATE_QUEUED && st != ERT_CMD_STATE_RUNNING && st != ERT_CMD_STATE_SUBMITTED) break;
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(20)) break;
                _mm_pause();
            }
        } catch (const std::exception& e) { std::fprintf(stderr, "dflash2 npu: state: %s\n", e.what()); }
    }
    try { st = run.wait(std::chrono::milliseconds(ms)); } catch (const std::exception& e) { std::fprintf(stderr, "dflash2 npu: wait: %s\n", e.what()); }
    if (st != ERT_CMD_STATE_COMPLETED) {
        if (FILE* f = std::getenv("FLM_DFLASH2_SUSPECT_FILE") ? std::fopen(std::getenv("FLM_DFLASH2_SUSPECT_FILE"), "w") : nullptr) {
            std::fprintf(f, "dflash2 npu run state %d\n", (int)st);
            std::fclose(f);
        }
        std::fprintf(stderr, "dflash2 npu: RUN DID NOT COMPLETE (state %d): holding the context 90 s\n", (int)st);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        try { st = run.wait(std::chrono::milliseconds(1)); } catch (...) {}
    }
    return st;
}

// bfp16ebs8 block of 8 values: exponent byte, 8 int8 mantissas (value = q 2^(e - 133)); e < 6 is a zero block
void enc8(const float* v, uint8_t* blk) {
    float mx = 0;
    for (int i = 0; i < 8; i++) mx = std::max(mx, std::fabs(v[i]));
    uint32_t bits;
    std::memcpy(&bits, &mx, 4);
    const int e = (int)((bits >> 23) & 0xff);
    if (mx == 0 || e < 6) { std::memset(blk, 0, 9); return; }
    blk[0] = (uint8_t)e;
    const float inv = std::ldexp(1.0f, 133 - e);
    for (int i = 0; i < 8; i++) blk[1 + i] = (uint8_t)(int8_t)std::max(-127, std::min(127, (int)std::nearbyint(v[i] * inv)));
}

// the attention caches (OP_ATTN; q width 4096, kv width 1024, 4 q heads per kv head): per layer 16 channels c, the q
// heads AH c / 2 .. + AH - 1 (AH = 512 / head dim: 2 of 256, 4 of 128) of kv head g = AH (c / 2) / 4, ring slots
// [1024 (c % 2), +1024). Per layer first every channel's A_HDRU header units (task header + Q), then per kv head and ring
// half (kv = 2 g + c % 2; head dim 256: the two channels of a kv head's q head pairs stream the same units) ku units:
// 4 AKU K units of ASU slots (the max pass), then per block of 256 slots its AKU K units and AQ V^T units (16 dims each)
constexpr int A_RING = 2048, A_HDRU = 2, A_YU = 65, A_KVD = 1024, A_QD = 4096;
struct attn_geom {
    int HD = 0, H = 0, KVH = 0, AH = 0, AKT = 0, ASU = 0, AKU = 0, AJ = 0, AQ = 0, NKV = 0, ku = 0, lu = 0;
    explicit attn_geom(int hd = 256)
        : HD(hd), H(A_QD / hd), KVH(A_KVD / hd), AH(512 / hd), AKT(hd / 8), ASU(4096 / hd), AKU(256 / ASU), AJ(ASU / 16),
          AQ(hd / 16), NKV(2 * KVH), ku(4 * AKU + 4 * (AKU + AQ)), lu(16 * A_HDRU + NKV * ku) {}
    size_t kv_unit(int layer, int kv, int u) const { return (size_t)layer * lu + 16 * A_HDRU + (size_t)kv * ku + u; }
    size_t hdr_unit(int layer, int c) const { return (size_t)layer * lu + (size_t)c * A_HDRU; }
    int kv_head(int c) const { return AH * (c / 2) / 4; }
};

struct matrix {
    std::vector<npu_matmul::part> parts;
    int N = 0, K = 0, nsl = 0, ks = 0, ncb = 0, npc = 0, hdr = 0;   // slices, K per slice, column blocks per slice, pairs per channel, header units
    size_t off = 0;           // in the weights BO (bytes)
    size_t ch_bytes = 0;      // per channel
    size_t y_units = 0;       // per channel (y units of YU floats)
    bool kspl = false;        // bfp16, 2 .. 16 slices: channel c is slice c of every row, its header + x in the io BO
    // Q4_K (OP_PROJ8)
    bool q4k = false;
    int G = 0;                                  // groups of 3 row blocks
    std::vector<int> k0, kc;                    // per slice: first column, columns
    std::vector<int> cs, g0, ng;                // per channel: slice, first group, groups
    std::vector<size_t> woff, wlen;             // per channel: weights (bytes from off)
    std::vector<size_t> xoff;                   // per channel: header + x in the io BO (bytes)
    std::vector<std::array<int, 3>> xv;         // header variants: slice, groups, io offset
    std::vector<int> hdru;                      // per slice: header units
    long long runs = 0;
    double dev = 0, prep = 0, bytes = 0, sync = 0;
};
}  // namespace

struct npu_matmul::impl {
    npu_xclbin_manager* npu;
    npu_xclbin_manager* mgr_unused = nullptr;
    npu_app_manager* am = nullptr;
    npu_app app;
    std::map<std::vector<size_t>, npu_app> shape_app;     // one executable per matrix shape (weights bound at a byte offset)
    size_t x_base = 0;                                    // io BO: the Q4_K tasks' header + x from here
    std::map<std::array<int, 4>, npu_app> attn_app;       // per visible-block range
    std::vector<matrix> m;
    buffer<uint8_t> io, wt;
    size_t wt_bytes = 0, io_bytes = 0, x_bytes = 0;
    bool committed = false;
    bool counting = true;   // count_stats()
    double t_pre = 0, t_seq = 0, t_dev = 0;
    double secs = 0, wbytes = 0;
    long long nruns = 0;
    // attention
    int a_layers = 0;
    attn_geom ag;
    buffer<uint8_t> a_io, a_wt;
    std::vector<float> a_vm;                 // [layer][ring slot][KVD]: V rows, for re-encoding groups of 8 slots
    std::vector<uint8_t> a_dirty;            // [layer][kv head][ring half][unit] (the K/V units)
    std::vector<uint8_t> a_gdirty;           // [layer][slot / 8]
    double t_attn = 0, b_attn = 0;   // wall seconds, bytes streamed
    long long n_attn = 0;
    // one run object per (executable, weight offset), restarted every time: building it (and the sub-buffer of the
    // offset) costs more than the run's own submission
    std::map<std::pair<const npu_app*, size_t>, xrt::run> runs;
    xrt::run& run_for(npu_app& a, buffer<uint8_t>& o, buffer<uint8_t>& w, size_t off) {
        auto it = runs.find({&a, off});
        if (it == runs.end()) it = runs.emplace(std::make_pair(&a, off), a.create_run(o, bound_arg{&w, off})).first;
        return it->second;
    }
    // a run that did not complete: out of the cache (the next call builds a new one); XRT aborts the process when a
    // run still in progress is freed, which the cache's destructor (the drafter's unload) would otherwise do
    void drop_run(npu_app& a, size_t off) {
        auto it = runs.find({&a, off});
        if (it == runs.end()) return;
        flm::npu::release_failed_run(it->second);
        runs.erase(it);
    }
};

npu_matmul::npu_matmul(npu_xclbin_manager* npu, const std::string& xclbin) : p_(new impl) {
    p_->npu = npu;
    // the team size is the caller's (the engine's compute thread): with XRT active, teams wider than 16 threads
    // oversubscribe the host side of the runs (host attention / selector 5-20x slower at 32 threads)
    p_->am = npu->register_xclbin(xclbin);
    p_->app = p_->am->create_app();
}
npu_matmul::npu_matmul(npu_app_manager* guest) : p_(new impl) {
    p_->npu = nullptr;
    p_->am = guest;
    p_->app = p_->am->create_app();
}
npu_matmul::~npu_matmul() = default;
double npu_matmul::seconds() const { return p_->secs; }
long long npu_matmul::runs() const { return p_->nruns; }
double npu_matmul::seconds_prep() const { return p_->t_pre; }
double npu_matmul::seconds_seq() const { return p_->t_seq; }
double npu_matmul::seconds_dev() const { return p_->t_dev; }
npu_matmul::matrix_stats npu_matmul::stats(int id) const {
    const matrix& m = p_->m.at(id);
    return {m.runs, m.dev, m.prep, m.bytes, m.N, m.K, m.sync};
}
long long npu_matmul::attn_runs() const { return p_->n_attn; }
double npu_matmul::attn_run_bytes() const { return p_->n_attn ? p_->b_attn / p_->n_attn : 0.0; }
double npu_matmul::seconds_attn() const { return p_->t_attn; }
double npu_matmul::weight_bytes() const { return p_->wbytes; }
size_t npu_matmul::device_bytes() const { return p_->wt_bytes + p_->a_wt.size(); }
int npu_matmul::matrices() const { return (int)p_->m.size(); }
void npu_matmul::count_stats(bool on) { p_->counting = on; }
void npu_matmul::reset_stats() {
    impl& s = *p_;
    s.t_pre = s.t_seq = s.t_dev = s.secs = s.wbytes = s.t_attn = s.b_attn = 0;
    s.nruns = s.n_attn = 0;
    for (auto& mx : s.m) { mx.runs = 0; mx.dev = mx.prep = mx.bytes = mx.sync = 0; }
}

int npu_matmul::add(const std::vector<part>& parts, int K) {
    impl& s = *p_;
    if (s.committed) throw std::runtime_error("dflash2 npu: add after commit");
    if (K % 256) throw std::runtime_error("dflash2 npu: K must be a multiple of 256");
    matrix mx;
    mx.parts = parts;
    mx.K = K;
    for (auto& p : parts) mx.N += p.N;
    if (!parts.empty() && parts[0].q4k) {
        for (auto& p : parts)
            if (!p.q4k || p.N % 32) throw std::runtime_error("dflash2 npu: Q4_K parts must all be Q4_K, 32-row blocks");
        mx.q4k = true;
        const int ncbt = K / 256;
        mx.nsl = 1;
        while ((ncbt + mx.nsl - 1) / mx.nsl > KMAX / 256) mx.nsl *= 2;
        for (int sl = 0, c0 = 0; sl < mx.nsl; sl++) {
            const int n = ncbt / mx.nsl + (sl < ncbt % mx.nsl);
            mx.k0.push_back(256 * c0);
            mx.kc.push_back(256 * n);
            mx.hdru.push_back((X_OFF + 256 * n * 16 + UNIT - 1) / UNIT);
            c0 += n;
        }
        mx.G = (mx.N / 32 + 2) / 3;
        const int cps = NCH / mx.nsl;
        size_t w = 0, ymax = 0;
        for (int c = 0; c < NCH; c++) {
            const int sl = c / cps, i = c % cps;
            const int a = mx.G * i / cps, b = mx.G * (i + 1) / cps;
            mx.cs.push_back(sl);
            mx.g0.push_back(a);
            mx.ng.push_back(b - a);
            mx.woff.push_back(w);
            mx.wlen.push_back((size_t)(b - a) * (mx.kc[sl] / 256) * 3 * UNIT);
            w += mx.wlen.back();
            ymax = std::max(ymax, (size_t)(b - a) * 8);
            if (b == a) throw std::runtime_error("dflash2 npu: Q4_K matrix too small for 16 channels");
        }
        size_t xo = 0;
        for (int c = 0; c < NCH; c++) {
            auto it = std::find_if(mx.xv.begin(), mx.xv.end(), [&](const std::array<int, 3>& v) { return v[0] == mx.cs[c] && v[1] == mx.ng[c]; });
            if (it == mx.xv.end()) {
                mx.xv.push_back({mx.cs[c], mx.ng[c], (int)xo});
                xo += (size_t)mx.hdru[mx.cs[c]] * UNIT;
                it = mx.xv.end() - 1;
            }
            mx.xoff.push_back((size_t)(*it)[2]);
        }
        mx.y_units = ymax;
        mx.ch_bytes = 0;
        mx.off = s.wt_bytes;
        s.wt_bytes += (w + 4095) / 4096 * 4096;
        s.io_bytes = std::max(s.io_bytes, mx.y_units * YU * 4 * NCH);
        s.x_bytes = std::max(s.x_bytes, xo);
        s.m.push_back(std::move(mx));
        return (int)s.m.size() - 1;
    }
    // equal slices of whole 256-column blocks, at most KMAX columns each: the fewest slices that divide K's column
    // blocks evenly (Muse's D = 6656 = 26 blocks: 13 slices of 512, where ceil(K / KMAX) = 3 does not divide 26).
    // A K of 2560 or 4096 keeps its 1 or 2 slices
    if (K % 256) throw std::runtime_error("dflash2 npu: K does not split into 256-column slices");
    const int ncbt = K / 256;
    mx.nsl = 1;
    while (ncbt % mx.nsl || ncbt / mx.nsl > KMAX / 256) mx.nsl++;
    mx.ks = K / mx.nsl;
    mx.ncb = mx.ks / 256;
    mx.hdr = (X_OFF + mx.ks * 16 + UNIT - 1) / UNIT;
    const int pairs = (mx.N + 15) / 16;
    if (mx.nsl > 1 && mx.nsl <= NCH) {
        // one slice per channel, all rows: x goes once per slice (not into every channel's header of every slice, 16 nsl
        // copies and syncs per run) and no channel pads its rows; NCH - nsl channels stay idle (Muse's D = 6656: 13
        // channels of 104 pairs x 2 column blocks, as many units each as 16 channels of 13 slices x 7 pairs would stream)
        mx.kspl = true;
        mx.npc = pairs;
        mx.ch_bytes = (size_t)mx.npc * mx.ncb * UNIT;
        mx.y_units = (size_t)mx.npc * 2;
        mx.off = s.wt_bytes;
        s.wt_bytes += mx.ch_bytes * mx.nsl;
        s.io_bytes = std::max(s.io_bytes, mx.y_units * YU * 4 * NCH);
        s.x_bytes = std::max(s.x_bytes, (size_t)mx.nsl * mx.hdr * UNIT);
        s.m.push_back(std::move(mx));
        return (int)s.m.size() - 1;
    }
    mx.npc = (pairs + NCH - 1) / NCH;
    mx.ch_bytes = (size_t)mx.nsl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT;
    mx.y_units = (size_t)mx.nsl * mx.npc * 2;
    mx.off = s.wt_bytes;
    s.wt_bytes += mx.ch_bytes * NCH;
    s.io_bytes = std::max(s.io_bytes, mx.y_units * YU * 4 * NCH);
    if (mx.nsl == 1) s.x_bytes = std::max(s.x_bytes, (size_t)mx.hdr * UNIT);   // one shared header + x in the io BO
    s.m.push_back(std::move(mx));
    return (int)s.m.size() - 1;
}

void npu_matmul::commit() {
    impl& s = *p_;
    s.x_base = (s.io_bytes + 4095) / 4096 * 4096;
    s.io = s.app.create_bo_buffer<uint8_t>(s.x_base + std::max<size_t>(s.x_bytes, 4096));
    std::memset(s.io.data(), 0, s.io.size());
    s.wt = s.app.create_bo_buffer<uint8_t>(s.wt_bytes);
    std::memset(s.wt.data(), 0, s.wt_bytes);
    for (auto& mx : s.m) {
        if (mx.q4k) {
            // row block rb of the matrix -> its part's blocks
            std::vector<const uint8_t*> rbmap;
            for (auto& p : mx.parts)
                for (int r = 0; r < p.N / 32; r++) rbmap.push_back(p.data + (size_t)r * (mx.K / 256) * UNIT);
            const int RB = (int)rbmap.size();
#pragma omp parallel for schedule(static)
            for (int c = 0; c < NCH; c++) {
                const int sl = mx.cs[c], cb0 = mx.k0[sl] / 256, ncb = mx.kc[sl] / 256;
                uint8_t* d = s.wt.data() + mx.off + mx.woff[c];
                for (int g = mx.g0[c]; g < mx.g0[c] + mx.ng[c]; g++)
                    for (int cb = 0; cb < ncb; cb++)
                        for (int b = 0; b < 3; b++, d += UNIT)
                            if (3 * g + b < RB) q4k_to_npu(d, rbmap[3 * g + b] + (size_t)(cb0 + cb) * UNIT);
            }
            continue;
        }
        const int kb = mx.K / 8;
        // row r of the matrix -> its part and row there
        std::vector<std::pair<const uint8_t*, int>> rowmap;
        rowmap.reserve(mx.N);
        for (auto& p : mx.parts)
            for (int r = 0; r < p.N; r++) rowmap.push_back({p.data + (size_t)r * kb * 9, r});
        if (mx.kspl) {
            // channel sl: [pair][column block] units of slice sl (no header: it is in the io BO)
#pragma omp parallel for schedule(static)
            for (int sl = 0; sl < mx.nsl; sl++) {
                uint8_t* u = s.wt.data() + mx.off + (size_t)sl * mx.ch_bytes;
                for (int g = 0; g < mx.npc; g++)
                    for (int cb = 0; cb < mx.ncb; cb++, u += UNIT)
                        for (int kt = 0; kt < 32; kt++)
                            for (int half = 0; half < 2; half++)
                                for (int r8 = 0; r8 < 8; r8++) {
                                    const int row = g * 16 + half * 8 + r8;
                                    uint8_t* d = u + kt * 144 + half * 72 + r8 * 9;
                                    if (row < mx.N) std::memcpy(d, rowmap[row].first + ((size_t)sl * mx.ks / 8 + (size_t)cb * 32 + kt) * 9, 9);
                                }
            }
            continue;
        }
#pragma omp parallel for schedule(static)
        for (int c = 0; c < NCH; c++) {
            uint8_t* ch = s.wt.data() + mx.off + (size_t)c * mx.ch_bytes;
            for (int sl = 0; sl < mx.nsl; sl++) {
                uint8_t* sp = ch + (size_t)sl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT;
                int32_t* h = (int32_t*)sp;
                h[0] = OP_GEMMB; h[1] = mx.npc; h[2] = mx.ncb; h[3] = 1;
                uint8_t* u = sp + (size_t)mx.hdr * UNIT;
                for (int g = 0; g < mx.npc; g++)
                    for (int cb = 0; cb < mx.ncb; cb++, u += UNIT)
                        for (int kt = 0; kt < 32; kt++)
                            for (int half = 0; half < 2; half++)
                                for (int r8 = 0; r8 < 8; r8++) {
                                    const int row = (c * mx.npc + g) * 16 + half * 8 + r8;
                                    uint8_t* d = u + kt * 144 + half * 72 + r8 * 9;
                                    if (row < mx.N) std::memcpy(d, rowmap[row].first + ((size_t)sl * mx.ks / 8 + (size_t)cb * 32 + kt) * 9, 9);
                                }
            }
        }
    }
    s.wt.sync_to_device();
    if (s.a_layers) {
        s.a_io = s.app.create_bo_buffer<uint8_t>((size_t)NCH * A_YU * YU * 4);
        s.a_wt = s.app.create_bo_buffer<uint8_t>((size_t)s.a_layers * s.ag.lu * UNIT);
        std::memset(s.a_wt.data(), 0, s.a_wt.size());
        s.a_wt.sync_to_device();
        s.a_vm.assign((size_t)s.a_layers * A_RING * A_KVD, 0.0f);
        s.a_dirty.assign((size_t)s.a_layers * s.ag.NKV * s.ag.ku, 0);
        s.a_gdirty.assign((size_t)s.a_layers * A_RING / 8, 0);
    }
    s.committed = true;
}

void npu_matmul::attn_init(int layers, int hd) {
    if (p_->committed) throw std::runtime_error("dflash2 npu: attn_init after commit");
    if (hd != 128 && hd != 256) return;   // the overlay's head dims; others stay on the host
    p_->a_layers = layers;
    p_->ag = attn_geom(hd);
}
bool npu_matmul::has_attention() const { return p_->a_layers > 0 && p_->committed; }

void npu_matmul::attn_store(int layer, int pos, const float* k, const float* v) {
    impl& s = *p_;
    const attn_geom& z = s.ag;
    const int slot = pos & (A_RING - 1), sl = slot / 1024, sp = slot % 1024;
    std::memcpy(&s.a_vm[((size_t)layer * A_RING + slot) * A_KVD], v, A_KVD * 4);
    // the slot's K row in its max-pass unit and its block's unit: 16-slot half j, row ri
    const int u1 = sp / z.ASU, u2 = 4 * z.AKU + (sp / 256) * (z.AKU + z.AQ) + (sp % 256) / z.ASU, j = (sp % z.ASU) / 16, ri = sp % 16;
    for (int g = 0; g < z.KVH; g++) {
        const int kv = 2 * g + sl;
        uint8_t* w = s.a_wt.data();
        for (int kt = 0; kt < z.AKT; kt++) {
            const size_t o = (size_t)(z.AKT * j + kt) * 144 + (ri / 8) * 72 + (ri % 8) * 9;
            enc8(k + g * z.HD + kt * 8, w + z.kv_unit(layer, kv, u1) * UNIT + o);
            enc8(k + g * z.HD + kt * 8, w + z.kv_unit(layer, kv, u2) * UNIT + o);
        }
        s.a_dirty[((size_t)layer * z.NKV + kv) * z.ku + u1] = 1;
        s.a_dirty[((size_t)layer * z.NKV + kv) * z.ku + u2] = 1;
    }
    s.a_gdirty[(size_t)layer * (A_RING / 8) + slot / 8] = 1;
}

void npu_matmul::attn_reset() {
    impl& s = *p_;
    if (s.a_layers && !s.a_vm.empty()) std::fill(s.a_vm.begin(), s.a_vm.end(), 0.0f);
}

void npu_matmul::attn_flush() {
    impl& s = *p_;
    const attn_geom& z = s.ag;
    for (int layer = 0; layer < s.a_layers; layer++) {
        for (int grp = 0; grp < A_RING / 8; grp++) {
            uint8_t& gd = s.a_gdirty[(size_t)layer * (A_RING / 8) + grp];
            if (!gd) continue;
            gd = 0;
            const int slot0 = grp * 8, sl = slot0 / 1024, sp = slot0 % 1024, b = sp / 256, kt = (sp % 256) / 8;
            for (int g = 0; g < z.KVH; g++) {
                const int kv = 2 * g + sl;
                for (int q = 0; q < z.AQ; q++) {
                    const int ui = 4 * z.AKU + b * (z.AKU + z.AQ) + z.AKU + q;
                    uint8_t* un = s.a_wt.data() + z.kv_unit(layer, kv, ui) * UNIT + (size_t)kt * 144;
                    for (int n = 0; n < 16; n++) {
                        float v8[8];
                        for (int i = 0; i < 8; i++) v8[i] = s.a_vm[((size_t)layer * A_RING + slot0 + i) * A_KVD + g * z.HD + 16 * q + n];
                        enc8(v8, un + (n / 8) * 72 + (n % 8) * 9);
                    }
                    s.a_dirty[((size_t)layer * z.NKV + kv) * z.ku + ui] = 1;
                }
            }
        }
        for (int kv = 0; kv < z.NKV; kv++) {
            const size_t base = ((size_t)layer * z.NKV + kv) * z.ku;
            for (int u = 0; u < z.ku;) {
                if (!s.a_dirty[base + u]) { u++; continue; }
                int e = u;
                while (e < z.ku && s.a_dirty[base + e]) s.a_dirty[base + e++] = 0;
                s.a_wt.sync_range_to_device_exact(z.kv_unit(layer, kv, u) * UNIT, (size_t)(e - u) * UNIT);
                u = e;
            }
        }
    }
}

void npu_matmul::attn_ctx(int layer, const float* Q, int T, float qscale, int a, int base, float* m, float* l, float* O) {
    impl& s = *p_;
    const attn_geom& z = s.ag;
    const auto t0 = std::chrono::steady_clock::now();
    int L[8] = {0};
    for (int t = 0; t < T; t++) L[t] = std::max(0, std::min(a - base, A_RING - 1 - t));
    // the blocks of 256 slots the visible keys (positions [a - Lmax, a), slot = pos mod 2048) are in, per ring half: the
    // stream covers only the blocks b0 .. b0 + nb - 1 (the kernel masks by slot, slot0 = the first slot streamed)
    int b0[2] = {0, 0}, nbk[2] = {1, 1};
    {
        const int n = L[0];
        int lo[2] = {1 << 30, 1 << 30}, hi[2] = {-1, -1};
        for (int B = 0; B < 8; B++) {
            // the cyclic interval [s0, s0 + n) against the block [256 B, 256 B + 256)
            const int s0 = (a - n) & (A_RING - 1);
            const bool act = n > 0 && (((256 * B - s0) & (A_RING - 1)) < n || ((s0 - 256 * B) & (A_RING - 1)) < 256);
            if (act) { lo[B / 4] = std::min(lo[B / 4], B % 4); hi[B / 4] = std::max(hi[B / 4], B % 4); }
        }
        for (int sl = 0; sl < 2; sl++)
            if (hi[sl] >= 0) { b0[sl] = lo[sl]; nbk[sl] = hi[sl] - lo[sl] + 1; }
    }
    const int HK = z.HD / 64;   // x-chunks per q head
    for (int c = 0; c < NCH; c++) {
        const int qh0 = z.AH * (c / 2), sl = c % 2;
        uint8_t* ch = s.a_wt.data() + z.hdr_unit(layer, c) * UNIT;
        int32_t* h = (int32_t*)ch;
        h[0] = OP_ATTN; h[1] = nbk[sl]; h[2] = sl * 1024 + 256 * b0[sl]; h[3] = (a - 1) & (A_RING - 1);
        for (int t = 0; t < 8; t++) h[4 + t] = L[t];
        uint16_t* xq = (uint16_t*)(ch + X_OFF);
        for (int hl = 0; hl < z.AH; hl++)
            for (int kk = 0; kk < HK; kk++)
                for (int t = 0; t < 8; t++) {
                    uint16_t* d = xq + ((size_t)(hl * HK + kk) * 8 + t) * 64;
                    if (t < T) f2bf64(Q + (size_t)t * A_QD + (qh0 + hl) * z.HD + 64 * kk, d, qscale);
                    else std::memset(d, 0, 128);
                }
    }
    s.a_wt.sync_range_to_device_exact(z.hdr_unit(layer, 0) * UNIT, (size_t)16 * A_HDRU * UNIT);
    const size_t yc = (size_t)A_YU * YU;
    const std::array<int, 4> key = {b0[0], nbk[0], b0[1], nbk[1]};
    auto it = s.attn_app.find(key);
    if (it == s.attn_app.end()) {
        it = s.attn_app.emplace(key, s.am->create_app()).first;
        npu_sequence* seq = it->second.seq();
        seq->clear_cmds();
        for (int c = 0; c < NCH; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * yc)}, {1, 1, 1, (uint32_t)yc}, {0, 0, 0, 1});
            const int sl = c % 2, kv = 2 * z.kv_head(c) + sl, bb = b0[sl], nb = nbk[sl], bu = z.AKU + z.AQ;
            // header + Q, the first pass's K units of the blocks, then per block its K and V^T units (offsets from the layer)
            const size_t hb = z.hdr_unit(0, c) * UNIT, kb = z.kv_unit(0, kv, 0) * UNIT;
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(8 + 3 * r), chn(r), {0, 0, 0, (uint32_t)hb}, {1, 1, 1, (uint32_t)(A_HDRU * UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(9 + 3 * r), chn(r), {0, 0, 0, (uint32_t)(kb + (size_t)z.AKU * bb * UNIT)}, {1, 1, 1, (uint32_t)(z.AKU * nb * UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(10 + 3 * r), chn(r), {0, 0, 0, (uint32_t)(kb + (size_t)(4 * z.AKU + bu * bb) * UNIT)}, {1, 1, 1, (uint32_t)(bu * nb * UNIT)}, {0, 0, 0, 1});
        }
        for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    xrt::run& run = s.run_for(it->second, s.a_io, s.a_wt, (size_t)layer * z.lu * UNIT);
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) {
        s.drop_run(it->second, (size_t)layer * z.lu * UNIT);
        throw std::runtime_error("dflash2 npu: attention run did not complete");
    }
    s.a_io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, (size_t)NCH * yc * 4, 0);
    const float* y = (const float*)s.a_io.data();
    // the two ring halves of a channel pair's q heads (channels c0, c0 + 1) merged
    for (int c0 = 0; c0 < NCH; c0 += 2)
        for (int hl = 0; hl < z.AH; hl++)
            for (int t = 0; t < T; t++) {
                const int hh = z.AH * (c0 / 2) + hl;
                const float* y0 = y + (size_t)c0 * yc;
                const float* y1 = y + (size_t)(c0 + 1) * yc;
                const float m0 = y0[64 * YU + hl * 8 + t], l0 = y0[64 * YU + 32 + hl * 8 + t];
                const float m1 = y1[64 * YU + hl * 8 + t], l1 = y1[64 * YU + 32 + hl * 8 + t];
                float* o = O + (size_t)t * A_QD + hh * z.HD;
                if (l0 <= 0 && l1 <= 0) {
                    m[t * z.H + hh] = -1e30f;
                    l[t * z.H + hh] = 0;
                    std::fill(o, o + z.HD, 0.0f);
                    continue;
                }
                const float M = std::max(l0 > 0 ? m0 : -1e30f, l1 > 0 ? m1 : -1e30f);
                const float w0 = l0 > 0 ? std::exp2(m0 - M) : 0.0f, w1 = l1 > 0 ? std::exp2(m1 - M) : 0.0f;
                m[t * z.H + hh] = M;
                l[t * z.H + hh] = w0 * l0 + w1 * l1;
                for (int n = 0; n < z.HD; n++) {
                    const int q = n / 16, half = (n % 16) / 8, r = n % 8;
                    const size_t u = ((size_t)(hl * z.AQ + q) * 2 + half) * YU + 8 * r + t;
                    o[n] = w0 * y0[u] + w1 * y1[u];
                }
            }
    if (s.counting) {
        s.n_attn++;
        s.b_attn += (double)NCH * (A_HDRU + (2 * z.AKU + z.AQ) * (nbk[0] + nbk[1]) / 2) * UNIT;   // header + Q, AKU K + AKU K / AQ V^T units per block
        s.t_attn += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
}

void npu_matmul::run(int id, const float* X, int T, float* Y, int ldy) {
    impl& s = *p_;
    matrix& mx = s.m.at(id);
    if (T < 1 || T > 8) throw std::runtime_error("dflash2 npu: T must be 1 .. 8");
    if (mx.q4k) { run_q4k(id, X, T, Y, ldy); return; }
    const auto t0 = std::chrono::steady_clock::now();
    const bool shared = mx.nsl == 1;
    const int nch = mx.kspl ? mx.nsl : NCH;   // channels that run
    // x -> [64-column chunk][token 8][64] bf16: one slice: once, in the io BO (every channel's stream starts there, then
    // continues with its weights); a slice per channel (kspl): each slice once, in the io BO, one sync; more slices
    // otherwise: in every channel's header of every slice
    static thread_local std::vector<uint16_t> xs;   // kept across runs (no allocation per run)
    xs.assign(shared || mx.kspl ? 0 : (size_t)mx.ks * 8, 0);
    if (shared) {
        uint8_t* at = s.io.data() + s.x_base;
        int32_t* h = (int32_t*)at;
        std::memset(at, 0, X_OFF);
        h[0] = OP_GEMMB; h[1] = mx.npc; h[2] = mx.ncb; h[3] = 1;
        uint16_t* x = (uint16_t*)(at + X_OFF);
        for (int t = 0; t < 8; t++)
            for (int j = 0; j < mx.ks / 64; j++) {
                uint16_t* d = x + ((size_t)j * 8 + t) * 64;
                if (t < T) f2bf64(X + (size_t)t * mx.K + 64 * j, d);
                else std::memset(d, 0, 128);
            }
        s.io.sync_range_to_device_exact(s.x_base, (size_t)X_OFF + (size_t)mx.ks * 16);
    }
    if (mx.kspl) {
        for (int sl = 0; sl < mx.nsl; sl++) {
            uint8_t* at = s.io.data() + s.x_base + (size_t)sl * mx.hdr * UNIT;
            int32_t* h = (int32_t*)at;
            std::memset(at, 0, X_OFF);
            h[0] = OP_GEMMB; h[1] = mx.npc; h[2] = mx.ncb; h[3] = 1;
            uint16_t* x = (uint16_t*)(at + X_OFF);
            for (int t = 0; t < 8; t++)
                for (int j = 0; j < mx.ks / 64; j++) {
                    uint16_t* d = x + ((size_t)j * 8 + t) * 64;
                    if (t < T) f2bf64(X + (size_t)t * mx.K + (size_t)sl * mx.ks + 64 * j, d);
                    else std::memset(d, 0, 128);
                }
        }
        s.io.sync_range_to_device_exact(s.x_base, (size_t)mx.nsl * mx.hdr * UNIT);
    }
    for (int sl = 0; sl < (shared || mx.kspl ? 0 : mx.nsl); sl++) {
        std::fill(xs.begin(), xs.end(), (uint16_t)0);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < mx.ks / 64; j++) f2bf64(X + (size_t)t * mx.K + (size_t)sl * mx.ks + 64 * j, &xs[((size_t)j * 8 + t) * 64]);
        for (int c = 0; c < NCH; c++) {
            const size_t at = mx.off + (size_t)c * mx.ch_bytes + (size_t)sl * ((size_t)mx.hdr + (size_t)mx.npc * mx.ncb) * UNIT + X_OFF;
            std::memcpy(s.wt.data() + at, xs.data(), xs.size() * 2);
            s.wt.sync_range_to_device_exact(at, xs.size() * 2);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const std::vector<size_t> key = {shared ? 2u : mx.kspl ? 3u : 0u, (size_t)mx.nsl, (size_t)mx.hdr, (size_t)mx.npc, (size_t)mx.ncb, mx.y_units, mx.ch_bytes};
    auto it = s.shape_app.find(key);
    if (it == s.shape_app.end()) {
        it = s.shape_app.emplace(key, s.am->create_app()).first;
        npu_sequence* seq = it->second.seq();
        seq->clear_cmds();
        for (int c = 0; c < nch; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.y_units * YU)}, {1, 1, 1, (uint32_t)(mx.y_units * YU)}, {0, 0, 0, 1});
            if (mx.kspl) {
                const size_t hb = (size_t)mx.hdr * UNIT;
                seq->npu_dma_memcpy_nd(4, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)((s.x_base + (size_t)c * hb) / 4)}, {1, 1, 1, (uint32_t)(hb / 4)}, {0, 0, 0, 1});
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.ch_bytes)}, {1, 1, 1, (uint32_t)mx.ch_bytes}, {0, 0, 0, 1});
            } else if (shared) {
                const size_t hb = (size_t)mx.hdr * UNIT;   // the header units in the weights stay unused
                seq->npu_dma_memcpy_nd(4, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)(s.x_base / 4)}, {1, 1, 1, (uint32_t)(hb / 4)}, {0, 0, 0, 1});
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.ch_bytes + hb)}, {1, 1, 1, (uint32_t)(mx.ch_bytes - hb)}, {0, 0, 0, 1});
            } else
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.ch_bytes)}, {1, 1, 1, (uint32_t)mx.ch_bytes}, {0, 0, 0, 1});
        }
        for (int c = 0; c < nch; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    const auto t2 = std::chrono::steady_clock::now();
    xrt::run& run = s.run_for(it->second, s.io, s.wt, mx.off);
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) {
        s.drop_run(it->second, mx.off);
        throw std::runtime_error("dflash2 npu: run did not complete");
    }
    const auto t2s = std::chrono::steady_clock::now();
    s.io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mx.y_units * YU * 4 * nch, 0);
    // y: [channel][slice][pair][half] units, [row 8][token 8]; partial sums over the slices (kspl: [channel = slice][pair][half])
    const auto t3 = std::chrono::steady_clock::now();
    if (s.counting) {
        s.t_pre += std::chrono::duration<double>(t1 - t0).count();
        s.t_seq += std::chrono::duration<double>(t2 - t1).count();
        s.t_dev += std::chrono::duration<double>(t3 - t2).count();
        mx.dev += std::chrono::duration<double>(t3 - t2).count();
        mx.sync += std::chrono::duration<double>(t3 - t2s).count();
        mx.prep += std::chrono::duration<double>(t1 - t0).count();
        mx.runs++;
        mx.bytes += (double)mx.ch_bytes * nch;
    }
    const float* y = (const float*)s.io.data();
    for (int t = 0; t < T; t++) std::memset(Y + (size_t)t * ldy, 0, (size_t)mx.N * 4);
    const int ysl = mx.kspl ? 1 : mx.nsl;   // slices per channel
    for (int c = 0; c < nch; c++)
        for (int sl = 0; sl < ysl; sl++)
            for (int g = 0; g < mx.npc; g++)
                for (int half = 0; half < 2; half++) {
                    const float* u = y + ((size_t)c * mx.y_units + ((size_t)sl * mx.npc + g) * 2 + half) * YU;
                    for (int r = 0; r < 8; r++) {
                        const int row = ((mx.kspl ? 0 : c) * mx.npc + g) * 16 + half * 8 + r;
                        if (row >= mx.N) continue;
                        for (int t = 0; t < T; t++) Y[(size_t)t * ldy + row] += u[8 * r + t];
                    }
                }
    if (s.counting) {
        s.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        s.nruns++;
        s.wbytes += (double)mx.ch_bytes * nch;
    }
}

void npu_matmul::run_q4k(int id, const float* X, int T, float* Y, int ldy) {
    impl& s = *p_;
    matrix& mx = s.m.at(id);
    const auto t0 = std::chrono::steady_clock::now();
    // header + x ([64-column chunk][token 8][64] bf16) of every slice and group count, once each
    for (const auto& v : mx.xv) {
        const int sl = v[0], kc = mx.kc[sl], k0 = mx.k0[sl];
        uint8_t* at = s.io.data() + s.x_base + v[2];
        int32_t* h = (int32_t*)at;
        std::memset(at, 0, X_OFF);
        h[0] = OP_PROJ8; h[1] = v[1]; h[2] = kc / 256; h[3] = 1;
        uint16_t* xs = (uint16_t*)(at + X_OFF);
        for (int t = 0; t < 8; t++)
            for (int j = 0; j < kc / 64; j++) {
                uint16_t* d = xs + ((size_t)j * 8 + t) * 64;
                if (t < T) f2bf64(X + (size_t)t * mx.K + k0 + 64 * j, d);
                else std::memset(d, 0, 128);
            }
        s.io.sync_range_to_device_exact(s.x_base + v[2], (size_t)X_OFF + (size_t)kc * 16);
    }
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<size_t> key = {1, (size_t)id};
    auto it = s.shape_app.end();
    {
        // the layers' matrices of one kind share their shape: key on everything the sequence holds but the weight base
        key.assign({1, (size_t)mx.K, mx.y_units});
        for (int c = 0; c < NCH; c++) { key.push_back(mx.woff[c]); key.push_back(mx.wlen[c]); key.push_back(mx.xoff[c]); key.push_back(mx.ng[c]); key.push_back(mx.hdru[mx.cs[c]]); }
        it = s.shape_app.find(key);
    }
    if (it == s.shape_app.end()) {
        it = s.shape_app.emplace(key, s.am->create_app()).first;
        npu_sequence* seq = it->second.seq();
        seq->clear_cmds();
        for (int c = 0; c < NCH; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((size_t)c * mx.y_units * YU)}, {1, 1, 1, (uint32_t)((size_t)mx.ng[c] * 8 * YU)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(4, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)((s.x_base + mx.xoff[c]) / 4)}, {1, 1, 1, (uint32_t)((size_t)mx.hdru[mx.cs[c]] * UNIT / 4)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)mx.woff[c]}, {1, 1, 1, (uint32_t)mx.wlen[c]}, {0, 0, 0, 1});
        }
        for (int c = 0; c < NCH; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    const auto t2 = std::chrono::steady_clock::now();
    xrt::run& run = s.run_for(it->second, s.io, s.wt, mx.off);
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) {
        s.drop_run(it->second, mx.off);
        throw std::runtime_error("dflash2 npu: Q4_K run did not complete");
    }
    const auto t2s = std::chrono::steady_clock::now();
    s.io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, mx.y_units * YU * 4 * NCH, 0);
    const auto t3 = std::chrono::steady_clock::now();
    const float* y = (const float*)s.io.data();
    // the channels go slice by slice and every slice covers all rows: slice 0 writes, the others add
#pragma omp parallel for num_threads(8) schedule(static) if ((size_t)T * mx.N >= 65536)
    for (int t = 0; t < T; t++)
        for (int c = 0; c < NCH; c++)
            for (int j = 0; j < mx.ng[c]; j++) {
                const int row0 = 96 * (mx.g0[c] + j), n = std::min(96, mx.N - row0);
                const float* u = y + ((size_t)c * mx.y_units + (size_t)j * 8 + t) * YU;
                float* yo = Y + (size_t)t * ldy + row0;
                if (mx.cs[c] == 0) std::memcpy(yo, u, (size_t)n * 4);
                else
                    for (int i = 0; i < n; i++) yo[i] += u[i];
            }
    size_t wb = 0;
    for (int c = 0; c < NCH; c++) wb += mx.wlen[c];
    if (s.counting) {
        s.t_pre += std::chrono::duration<double>(t1 - t0).count();
        s.t_seq += std::chrono::duration<double>(t2 - t1).count();
        s.t_dev += std::chrono::duration<double>(t3 - t2).count();
        mx.dev += std::chrono::duration<double>(t3 - t2).count();
        mx.sync += std::chrono::duration<double>(t3 - t2s).count();
        mx.prep += std::chrono::duration<double>(t1 - t0).count();
        mx.runs++;
        mx.bytes += (double)wb;
    }
    if (s.counting) {
        s.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        s.nruns++;
        s.wbytes += (double)wb;
    }
}


}  // namespace muse_dflash2
#else   // FLM_USE_HRX: the runs below are XRT runs; the drafter has no NPU backend there (the engine does not speculate)
namespace muse_dflash2 {
struct npu_matmul::impl {};
npu_matmul::npu_matmul(npu_xclbin_manager*, const std::string&) { throw std::runtime_error("dflash2: no NPU backend on HRX"); }
npu_matmul::npu_matmul(npu_app_manager*) { throw std::runtime_error("dflash2: no NPU backend on HRX"); }
npu_matmul::~npu_matmul() = default;
int npu_matmul::add(const std::vector<part>&, int) { return -1; }
void npu_matmul::commit() {}
void npu_matmul::run(int, const float*, int, float*, int) {}
void npu_matmul::run_q4k(int, const float*, int, float*, int) {}
void npu_matmul::attn_init(int, int) {}
bool npu_matmul::has_attention() const { return false; }
void npu_matmul::attn_store(int, int, const float*, const float*) {}
void npu_matmul::attn_flush() {}
void npu_matmul::attn_reset() {}
void npu_matmul::attn_ctx(int, const float*, int, float, int, int, float*, float*, float*) {}
npu_matmul::matrix_stats npu_matmul::stats(int) const { return {}; }
void npu_matmul::reset_stats() {}
void npu_matmul::count_stats(bool) {}
int npu_matmul::matrices() const { return 0; }
double npu_matmul::seconds_attn() const { return 0; }
long long npu_matmul::attn_runs() const { return 0; }
double npu_matmul::attn_run_bytes() const { return 0; }
double npu_matmul::seconds() const { return 0; }
double npu_matmul::seconds_prep() const { return 0; }
double npu_matmul::seconds_seq() const { return 0; }
double npu_matmul::seconds_dev() const { return 0; }
long long npu_matmul::runs() const { return 0; }
double npu_matmul::weight_bytes() const { return 0; }
size_t npu_matmul::device_bytes() const { return 0; }
}  // namespace muse_dflash2
#endif   // !FLM_USE_HRX
