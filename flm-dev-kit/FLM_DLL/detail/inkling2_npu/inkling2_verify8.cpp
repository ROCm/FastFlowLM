// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_verify8.cpp
/// \brief the batched verifier on the NPU (see inkling2_verify8.hpp). The transfers of each step are the ones
///        FLM_Xclbin/Inkling2/verify_layer/host/host.cpp checks (proj8, route8, moe8, mixp tests; the attention and
///        o-proj streams are the decode's): the cores count on exactly these sizes, a mismatch stalls the array.

#include "inkling2_verify8.hpp"
#include "inkling2_caps.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <functional>
#include <thread>
#include <vector>

#include "inkling2_pool.hpp"
#if !defined(FLM_USE_HRX)
#include "launch/txn/elf.hpp"
#include "npu_utils/runtime_wait.hpp"
#endif

using namespace inkling2_host;

namespace {
constexpr int UNIT = 4736, X_OFF = 128, YU = 96;
constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
constexpr uint32_t HUB_ARGS = 0x8200, HUB_START_LOCK = 0x1F000 + 16 * 10;
constexpr int OP_PROJ8 = 8, OP_NOP = 9, OP_EXPERT8 = 10, OP_ROUTER8 = 11, OP_TOPK8 = 12, OP_ATTN = 17, OP_MIX = 18;
constexpr int NC = 9, OG = 24, ONC = 12, QS = 29, KPU = 8, VOFF = 11 * YU;   // v starts at the projection output's unit 11
constexpr size_t GB = (size_t)NC * 3 * UNIT;
constexpr size_t A_LEN = 4 * UNIT - 128 - 3072, RB = 2 * UNIT, RING = 9 * UNIT, REC0 = 10 * UNIT;
constexpr size_t LW = (size_t)353 * UNIT;   // inkling2_fused's per-layer stride in its argument 1 (unused: dense rows are ours)
constexpr size_t PS = (size_t)93 * YU * 4;
constexpr size_t EY_SLOT = (size_t)12 * YU * 4;   // the experts' y gather of one row: per half and union slot (bytes)
// pre 3 prefix: top-k units, then the gather of union slots [0, nu) of both halves
constexpr size_t P3(int nu) { return (size_t)3 * YU * 4 + (size_t)2 * nu * EY_SLOT; }

size_t up(size_t x) { return (x + 4095) / 4096 * 4096; }
float bf2f(u16 v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
u16 f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (u16)(u >> 16); }
npu_it_channel chn(int r) { return r ? it_channel_1 : it_channel_0; }
int slot_of(int g) { return g < 22 ? g : g < 86 ? g + 7 : g - 64; }

// bfp16ebs8: blocks of 8 bf16 (9 B: the largest exponent, 8 int8 mantissas; value q 2^(e - 133))
void bfp_enc8(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t sg = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = sg >> sh;
        const int32_t rem = sg - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}
void bfp_dec8(float* d, const uint8_t* b) {
    for (int i = 0; i < 8; i++) d[i] = (float)std::ldexp((double)(int8_t)b[1 + i], (int)b[0] - 133);
}
// w (n = 8) = hi + lo: hi = bfp(bf16(w)), lo = bfp(bf16(w - hi))
void bfp_split8(const float* w, uint8_t* hi, uint8_t* lo) {
    uint16_t b[8];
    float dh[8];
    for (int i = 0; i < 8; i++) b[i] = f2bf(w[i]);
    bfp_enc8(hi, b);
    bfp_dec8(dh, hi);
    for (int i = 0; i < 8; i++) b[i] = f2bf(w[i] - dh[i]);
    bfp_enc8(lo, b);
}

ert_cmd_state wait_run(flm_rt::run& run, int ms) {
#if defined(FLM_USE_HRX)
    (void)ms;
    return run.wait();
#else
    ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
    try { st = run.wait(std::chrono::milliseconds(ms)); } catch (const std::exception& e) { std::fprintf(stderr, "inkling2 verify8: wait: %s\n", e.what()); }
    if (st != ERT_CMD_STATE_COMPLETED) {
        if (FILE* f = getenv("INKLING2_SUSPECT_FILE") ? fopen(getenv("INKLING2_SUSPECT_FILE"), "w") : nullptr) {
            std::fprintf(f, "inkling2 verify8 run state %d\n", (int)st);
            fclose(f);
        }
        std::fprintf(stderr, "inkling2 verify8: RUN DID NOT COMPLETE (state %d): holding the context 90 s\n", (int)st);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        try { st = run.wait(std::chrono::milliseconds(1)); } catch (...) {}
    }
    return st;
#endif
}

// the verify's 8 rows' router logits of expert e (fp32). A functor, not a lambda: the fused step (after the ffn controller)
// and host_route() run the same compiled loop
constexpr int RNB = inkling2_verify8::NB;
struct router_dot {
    const float* W;
    const float* X;
    float* lg;
    void operator()(int64_t e) const {
        const float* w = this->W + (size_t)e * D;
        for (int t = 0; t < RNB; t++) {
            const float* x = this->X + (size_t)t * D;
            float a = 0;
            for (int c = 0; c < D; c++) a += w[c] * x[c];
            this->lg[t * NE + e] = a;
        }
    }
};
/// \brief the pool's workers are woken PREWAKE_LEAD before a run's expected end and spin for the host region after it at
///        most PREWAKE_HOLD (a wake-up from a sleep through the run costs each region more than the short spin)
constexpr std::chrono::microseconds PREWAKE_LEAD(50), PREWAKE_HOLD(200);
}   // namespace

// ---- mix configurations (the fused engine's, for 8 rows: pass 0 only so far)

// main A: layer 0 mixes h0 (pre 0); later ones the previous experts (pre 3, gathered), ffn conv, residual, writing no ring
// row (the pre-pass did); pre: ring-only pre-pass
inkling2_verify8::mix_cfg inkling2_verify8::cfg_A8(int j, bool pre) {
    const auto I = inkling2_fused::info(j);
    if (pre) return {3, 8, 0, 0, 0, 0};
    if (j == 0) return {0, 0, 0, 1, 1, 1};
    if (I.pass > 0) {
        if (I.il == CORE0) return {3, 1 | 2 | 4 | 16, 0, 0, 0, 0};   // the pass's completion
        return {3, 1 | 2 | 4 | 16, I.S, I.glob ? 3 : 1, 3, 0};
    }
    return {3, 1 | 2 | 4 | 16, I.S, I.glob ? 3 : 1, 1, 1};
}
bool inkling2_verify8::own_cu(int j, int t) { return j > 0 && !is_c(j) && t < 7; }
int inkling2_verify8::tk_at(int j) {
    if (j >= inkling2_fused::NAPP || is_c(j)) return 4;
    return inkling2_fused::info(j).S;
}
inkling2_verify8::mix_cfg inkling2_verify8::cfg_F8(int j, bool pre) {
    const auto I = inkling2_fused::info(j);
    if (pre) return {2, 8, 0, 0, 0, 0};
    return {2, (I.starts ? 5 : 7) | 16, I.starts ? I.S + 1 : I.S, 1, I.pass > 0 ? 3 : 2, I.pass > 0 ? 0 : 1};
}
size_t inkling2_verify8::mix_pb8(const mix_cfg& C, int nu) { return C.pre == 3 ? P3(nu) : C.pre == 2 ? (size_t)2 * D * 4 : (size_t)D * 4; }
size_t inkling2_verify8::mix_bb8(const mix_cfg& C, int nu) {
    const size_t cb = (C.fl & 1) ? CB : 0, rb = (C.fl & 2) ? RES : 0, qb = (size_t)C.nq * (1 + C.nn) * D * 4;
    const size_t total = X_OFF + (size_t)C.S * D * 4 + mix_pb8(C, nu) + cb + rb + qb;
    return cb + rb + qb + ((total + UNIT - 1) / UNIT * UNIT - total);
}
void inkling2_verify8::hdr_mix(size_t at, const mix_cfg& C, int t, int rep) {
    int* mh = (int*)(this->io.data() + at);
    memset(mh, 0, 128);
    mh[0] = OP_MIX; mh[1] = C.pre; mh[2] = C.fl; mh[3] = this->p + t; mh[4] = C.S; mh[5] = C.nq; mh[6] = C.om; mh[7] = C.nn; mh[8] = t; mh[9] = rep;
    if (C.pre == 3 && (this->caps & inkling2_caps::MIX_NU)) { mh[2] |= 32; mh[10] = 8 * R_ROUNDS; }   // the gather's union slots: all until set_ey()
}
// the union slots the A (Z) mix of application j gathers: those of application j - 1's routing when its experts ran in
// this verify (the slots past it carry weight 0), else all; into the 16 mix headers of j. A kernel without MIX_NU always
// gathers all 48 (headers untouched)
int inkling2_verify8::set_ey(int j) {
    if (!(this->caps & inkling2_caps::MIX_NU)) return 8 * R_ROUNDS;
    const int nu = this->hs.j == j - 1 && this->hs.j >= 0 ? std::clamp(this->hs.nu, 1, 8 * R_ROUNDS) : 8 * R_ROUNDS;
    for (int kind = 0; kind < 2; kind++)
        for (int t = 0; t < NB; t++) ((int*)(this->io.data() + mhv(j, 0, kind, t)))[10] = nu;
    sync_range(mhv(j, 0, 0, 0), (size_t)2 * NB * 128);
    return nu;
}

// the projection plan of nx inputs: channel -> x, groups, y slot runs
void inkling2_verify8::plan(int nx, std::vector<pchan>& P, std::vector<dchan>& Dn) {
    P.assign(16, {});
    if (nx == 1) {
        for (int c = 0, g = 0; c < 16; c++) { P[c].x = 0; P[c].g0 = g; P[c].ng = c < 10 ? 6 : 5; g += P[c].ng; }
    } else {
        int g = 0;
        for (int c = 0; c < 16; c++) {
            P[c].g0 = g;
            P[c].ng = c == 0 || c == 2 ? 6 : c == 1 || c == 3 ? 5 : c < 15 ? 6 : 2;
            P[c].x = c < 2 ? 1 : c < 4 ? 2 : 0;
            g += P[c].ng;
        }
    }
    for (int c = 0; c < 16; c++) {
        for (int g = P[c].g0; g < P[c].g0 + P[c].ng; g++) {
            if (!P[c].runs.empty() && P[c].runs.back().first + P[c].runs.back().second == slot_of(g)) P[c].runs.back().second++;
            else P[c].runs.push_back({slot_of(g), 1});
        }
        if (P[c].runs.size() > 2) throw std::runtime_error("inkling2 verify8: projection channel with more than 2 runs");
    }
    // dense rows: sinks (24 rows, 3 channels of 8, x0, y slot 26), global: k conv (32 rows, 4 channels, x1, slot 27), v conv (x2, slot 28)
    Dn.clear();
    for (int i = 0; i < 3; i++) Dn.push_back({i, 0, 26, 8 * i, U_SINK + 9 * i});
    if (nx == 3) {
        for (int i = 0; i < 4; i++) Dn.push_back({3 + i, 1, 27, 8 * i, U_KC + 9 * i});
        for (int i = 0; i < 4; i++) Dn.push_back({7 + i, 2, 28, 8 * i, U_VC + 9 * i});
    }
}

inkling2_verify8::inkling2_verify8(npu_xclbin_manager* npu, const std::string& xclbin, inkling2_fused& fused) : F(fused) {
    this->p4 = this->F.plane4();
    const char* why = "";
    this->caps = inkling2_caps::from_file(xclbin, &why);
    if (this->p4 && !inkling2_caps::has_plane4(this->caps))
        throw std::runtime_error("inkling2 verify8: " + xclbin + " lacks the plane4 verify capability bit (caps=" +
                                 std::to_string(this->caps) + ", " + why + "); refusing a mixed plane4/bf16 cache");
    header_print("inkling2", "verify kernel caps " << this->caps << " (" << why << ")" << ((this->caps & inkling2_caps::MIX_NU) ? "" : ": full expert-y gathers"));
    this->mgr = npu->register_xclbin(xclbin);
    this->app = this->mgr->create_app();
#if !defined(FLM_USE_HRX)
    if (!getenv("INKLING2_AIEBU") || atoi(getenv("INKLING2_AIEBU")) == 0)
        this->app.set_elf_writer([](const uint32_t* w, size_t n) { return launch::txn::to_elf(std::vector<uint32_t>(w, w + n)); });
#endif
    plan(1, this->pl1, this->dn1);
    plan(3, this->pl3, this->dn3);
    // io layout
    size_t at = 0;
    this->PHV = at; at += 16 * 128;
    this->ZP = at = up(at); at += 16384;
    this->XR = at = up(at); at += 3 * XRS;
    this->PYV = at = up(at); at += NB * PYS;
    this->OXR = at = up(at); at += 2 * OXS;
    this->OYV = at = up(at); at += NB * OYS;
    this->STV = at = up(at); at += NB * SR;
    this->R8H = at = up(at); at += 16 * UNIT;
    this->X8 = at = up(at); at += 9 * UNIT;
    this->NOPU = this->X8 + 8 * UNIT;
    this->RYV = at = up(at); at += 2 * UNIT;
    this->HRT = at = up(at); at += 2 * UNIT;
    this->EYV = at = up(at); at += (size_t)2 * R_ROUNDS * 8 * 12 * 8 * YU * 4;
    this->CUV = at = up(at); at += (size_t)NB * D * 4;   // each row's pre-pass cu (rows 0 .. 6)
    this->DUMP = at = up(at); at += 4096;
    this->MHV = at = up(at); at += (size_t)(inkling2_fused::NAPP + 1) * 2 * 2 * NB * 128;
    this->AHV = at = up(at); at += (size_t)inkling2_fused::NAPP * NB * 8 * 128;
    this->XZV = at = up(at); at += NB * (size_t)D * 2;
    this->XCV = at = up(at); at += NB * XCS;
    this->XFV = at = up(at); at += NB * XFS;
    this->BANKV = at = up(at); at += NB * (size_t)D * 4;
    this->MSGV = at = up(at); at += NB * MSGS;
    this->MXV = at = up(at); at += (size_t)(NPASS - 1) * NB * 2 * 128;
    this->BA.resize(inkling2_fused::NAPP + 1);
    this->BF.resize(inkling2_fused::NAPP);
    this->BSA.resize(inkling2_fused::NAPP + 1);
    this->BSF.resize(inkling2_fused::NAPP);
    at = up(at);
    for (int j = 0; j < inkling2_fused::NAPP; j++) {
        this->BSA[j] = up(mix_bb8(cfg_A8(j, false)));
        this->BA[j] = at; at = up(at + 9 * this->BSA[j]);
        this->BSF[j] = up(mix_bb8(cfg_F8(j, false)));
        this->BF[j] = at; at = up(at + 9 * this->BSF[j]);
        if (is_c(j)) {
            this->BP[inkling2_fused::info(j).pass - 1] = at;
            at = up(at + mix_bb8(cfg_P8(j)));
        }
    }
    this->BM = at; at = up(at + mix_bb8(cfg_M8()));
    {   // the token's output blocks (the final mix: later)
        this->BSA[inkling2_fused::NAPP] = up(mix_bb8({3, 1 | 2 | 4 | 16, (NL - 1) / BLOCK + 1, 1, 1, 1}));
        this->BA[inkling2_fused::NAPP] = at; at = up(at + 9 * this->BSA[inkling2_fused::NAPP]);
    }
    this->P4_SINKV = at;
    at = up(at + (size_t)8 * 4736);
    this->XB = at;
    this->io = npu->create_bo_buffer<uint8_t>(at);
    uint8_t* io_ = this->io.data();
    memset(io_, 0, at);
    // PROJ8 headers: ncb 9 with 1..6 groups, ncb 6 with 3
    for (int ng = 1; ng <= 6; ng++) { int* h = (int*)(io_ + hdr8(9, ng)); h[0] = OP_PROJ8; h[1] = ng; h[2] = 9; h[3] = 1; }
    { int* h = (int*)(io_ + hdr8(6, 3)); h[0] = OP_PROJ8; h[1] = 3; h[2] = 6; h[3] = 1; }
    ((int*)(io_ + this->R8H))[0] = OP_ROUTER8;
    ((int*)(io_ + this->X8))[0] = OP_EXPERT8;
    ((int*)(io_ + this->NOPU))[0] = OP_NOP;
    { int* h = (int*)(io_ + this->HRT); h[0] = OP_TOPK8; h[1] = NB; h[2] = 1; }   // the host's routing tables at + 640
    // vw: per layer the dense rows (hi + lo)
    this->vw = npu->create_bo_buffer<uint8_t>((size_t)NL * U_LAYER * UNIT);
    memset(this->vw.data(), 0, this->vw.size());
    std::vector<float> row(D);
    auto pack = [&](uint8_t* base, int nch, int unit0, const std::function<void(int, float*)>& getrow) {
        // channel c: rows 8c .. 8c + 7; K = 2304 in 9 units of 32 k-tiles
        std::vector<float> W((size_t)8 * D);
        for (int c = 0; c < nch; c++) {
            for (int r = 0; r < 8; r++) getrow(8 * c + r, &W[(size_t)r * D]);
            for (int kt = 0; kt < D / 8; kt++)
                for (int r = 0; r < 8; r++) {
                    uint8_t* hi = base + ((size_t)(unit0 + c * 9 + kt / 32)) * UNIT + (size_t)(kt % 32) * 144 + 9 * r;
                    bfp_split8(&W[(size_t)r * D + 8 * kt], hi, hi + 72);
                }
        }
    };
    for (int il = 0; il < NL; il++) {
        const layer_weights& L = this->F.w.layer[il];
        uint8_t* b = this->vw.data() + lwv(il);
        pack(b, 3, U_SINK, [&](int r, float* d) { for (int c = 0; c < D; c++) d[c] = bf2f(L.sink_proj[(size_t)r * D + c]); });
        if (is_global(il)) {
            pack(b, 4, U_KC, [&](int r, float* d) { for (int c = 0; c < D; c++) d[c] = bf2f(L.k_conv_proj[(size_t)r * D + c]); });
            pack(b, 4, U_VC, [&](int r, float* d) { for (int c = 0; c < D; c++) d[c] = bf2f(L.v_conv_proj[(size_t)r * D + c]); });
        }
    }
    this->vw.sync_to_device();
}

size_t inkling2_verify8::a_cur(int j, int t) const {
    const auto I = inkling2_fused::info(j);
    if (is_c(j)) return this->BANKV + (size_t)t * D * 4;
    return I.starts ? st(t) + (size_t)I.S * D * 4 : this->BF[j] + (size_t)t * this->BSF[j] + CB;
}
size_t inkling2_verify8::f_cur(int j, int t) const { return this->BA[j + 1] + (size_t)t * this->BSA[j + 1] + CB; }

void inkling2_verify8::begin(const int* ids) {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    this->pend.valid = false;
    this->hs.j = -1;   // no routing of this verify yet (set_ey)
    const int p0 = this->p = this->F.pos;
    uint8_t* io_ = this->io.data();
    const uint8_t* fio = this->F.io.data();
    for (int t = 0; t < NB; t++) {
        // h0 = rmsnorm(embed[id]) * embed_norm
        float* h0 = (float*)(io_ + st(t));
        double ss = 0;
        for (int c = 0; c < D; c++) { h0[c] = bf2f(this->F.w.embed[(size_t)ids[t] * D + c]); ss += (double)h0[c] * h0[c]; }
        const float inv = (float)(1.0 / std::sqrt(ss / D + EPS));
        for (int c = 0; c < D; c++) h0[c] = h0[c] * inv * this->F.w.embed_norm[c];
    }
    for (int j = 0; j < inkling2_fused::NAPP; j++) {
        const auto I = inkling2_fused::info(j);
        const mix_cfg A = cfg_A8(j, false), Ap = cfg_A8(j, true), Fm = cfg_F8(j, false), Fp = cfg_F8(j, true);
        for (int t = 0; t < NB; t++) {
            const bool own = own_cu(j, t);
            mix_cfg A1 = A;
            if (own) A1.pre = 0;   // the pre-pass left this row's cu in CUV
            hdr_mix(mhv(j, 0, 1, t), A1, t, 0);
            hdr_mix(mhv(j, 1, 1, t), Fm, t, 0);
            const int rep = std::min(3, NB - t);
            hdr_mix(mhv(j, 0, 0, t), Ap, t, rep + own);
            hdr_mix(mhv(j, 1, 0, t), Fp, t, rep);
            const int pp = p0 + t;
            auto tau_of = [&](int q) { return I.glob ? (float)(1.0 + LOG_SCALE_ALPHA * std::log(std::max(1.0, (q + 1) / (double)LOG_SCALE_FLOOR))) : 1.0f; };
            // one attention task per head and 4 rows: [1] first position, [4] cached keys, [8 .. 11] the rows' log scales
            if (t % 4) continue;
            for (int g = 0; g < NKV; g++) {
                int* h = (int*)(io_ + ahv(j, t, g));
                memset(h, 0, 128);
                h[0] = OP_ATTN; h[1] = pp; h[2] = I.glob; h[3] = 4; h[4] = I.glob ? pp : std::min(pp, SWA); h[5] = !I.glob; h[6] = g;
                for (int u = 0; u < 4; u++) { const float tu = tau_of(pp + u); memcpy(h + 8 + u, &tu, 4); }
            }
        }
    }
    // the committed blocks into blocks 0 .. 8 (conv taps, ring rows, residual / queries), per app on the team, each app's A and F
    // blocks flushed while hot
    const bool sel = this->io_init;   // first use: one sync of all below (the constructor's headers)
    const auto tb0 = std::chrono::steady_clock::now();
    if (!this->mirror_ok)
        for (int j = 0; j < inkling2_fused::NAPP; j++) {
            size_t ca, cf;
            blk_bytes(j, ca, cf);
            this->F.io.sync_range_from_device_exact(this->F.BA[j], ca);
            this->F.io.sync_range_from_device_exact(this->F.BF[j], cf);
        }
    inkling2_pool::for_dynamic(inkling2_fused::NAPP, [&](int64_t jj) {
        const int j = (int)jj;
        size_t ca, cf;
        blk_bytes(j, ca, cf);
        for (int t = 0; t < 9; t++) {
            memcpy(io_ + this->BA[j] + (size_t)t * this->BSA[j], fio + this->F.BA[j], ca);
            memcpy(io_ + this->BF[j] + (size_t)t * this->BSF[j], fio + this->F.BF[j], cf);
        }
        if (sel) sync_range(this->BA[j], this->BF[j] + 9 * this->BSF[j] - this->BA[j]);
    });
    this->t_bcopy += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
    {
        const int j = inkling2_fused::NAPP;
        for (int t = 0; t < NB; t++) {
            hdr_mix(mhv(j, 0, 1, t), cfg_Z8(false), t, 0);
            hdr_mix(mhv(j, 0, 0, t), cfg_Z8(true), t, std::min(3, NB - t));
        }
        const mix_cfg Zc = inkling2_fused::cfg_Z();
        const size_t cz = CB + RES + (size_t)Zc.nq * (1 + Zc.nn) * D * 4;
        if (!this->mirror_ok) this->F.io.sync_range_from_device_exact(this->F.BA[j], cz);
        for (int t = 0; t < 9; t++) memcpy(io_ + this->BA[j] + (size_t)t * this->BSA[j], fio + this->F.BA[j], cz);
    }
    for (int k = 0; k < NPASS - 1; k++) {
        const int jc = CORE0 + (k + 1) * (CORE1 - CORE0);
        const mix_cfg Cp = cfg_P8(jc);
        for (int t = 0; t < NB; t++) {
            hdr_mix(mxv(k, t, 0), cfg_M8(), t, 0);
            hdr_mix(mxv(k, t, 1), Cp, t, 0);
        }
        memcpy(io_ + this->BP[k], fio + this->F.BP[k], (size_t)Cp.nq * D * 4);
    }
    memcpy(io_ + this->BM, fio + this->F.BM, (size_t)cfg_M8().nq * D * 4);
    const auto ts0 = std::chrono::steady_clock::now();
    if (!sel) this->io.sync_to_device();
    else {
        // the rest of what this wrote: the rows' h0, the headers (MHV .. the first block), the pass / M blocks, the Z blocks
        for (int t = 0; t < NB; t++) sync_range(st(t), (size_t)D * 4);
        sync_range(this->MHV, this->BA[0] - this->MHV);
        for (int k = 0; k < NPASS - 1; k++) sync_range(this->BP[k], (size_t)cfg_P8(CORE0 + (k + 1) * (CORE1 - CORE0)).nq * D * 4);
        sync_range(this->BM, (size_t)cfg_M8().nq * D * 4);
        sync_range(this->BA[inkling2_fused::NAPP], 9 * this->BSA[inkling2_fused::NAPP]);
    }
    this->t_bsync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    this->mirror_ok = true;
    this->io_init = true;
    if (this->track) snapshot();
}

void inkling2_verify8::blk_bytes(int j, size_t& ca, size_t& cf) const {
    const mix_cfg Ac = is_c(j) ? inkling2_fused::cfg_C() : j > 0 ? inkling2_fused::cfg_A(j) : cfg_A8(0, false), Fc = inkling2_fused::cfg_F(j);
    ca = ((Ac.fl & 1) ? CB : 0) + ((Ac.fl & 2) ? RES : 0) + (size_t)Ac.nq * (1 + Ac.nn) * D * 4;
    cf = ((Fc.fl & 1) ? CB : 0) + ((Fc.fl & 2) ? RES : 0) + (size_t)Fc.nq * (1 + Fc.nn) * D * 4;
}

// ---- command emission

void inkling2_verify8::absmm(int col, int r, int bd, uint64_t a, int elem, const std::vector<uint32_t>& sizes, const std::vector<uint32_t>& strides) {
    npu_sequence* s = this->seq;
    s->npu_dma_memcpy_nd(elem, 0, MM2S, IT[col], npu_bd_id(bd), chn(r), {0, 0, 0, 0}, sizes, strides, -1, 0, false, normal_cache, 15, false);
    const uint32_t bda = 0x1D000u + (uint32_t)bd * 0x20u;
    s->rtp_write(IT[col], bda + 4, (uint32_t)a);
    s->npu_maskwrite(IT[col], bda + 8, (uint32_t)(a >> 32) & 0xFFFFu, 0xFFFFu);
    s->rtp_write(IT[col], r ? 0x1D21Cu : 0x1D214u, (uint32_t)bd);
}

// mixes on glue_dn columns (one task per column): S2MM jobs (ids 4, 5, ...), the inputs (ids 0 ..), then the waits
void inkling2_verify8::run_mix(const std::vector<mtask>& T) {
    npu_sequence* s = this->seq;
    const npu_it_channel ch = it_channel_1;
    for (const auto& k : T) {
        int id = 5;
        for (const auto& o : k.outs) {
            s->npu_dma_memcpy_nd(4, 0, S2MM, IT[k.col], npu_bd_id(id++), ch, {0, 0, 0, (uint32_t)(o.at / 4)}, o.sizes, o.strides);
        }
        int b = 0;
        for (const auto& m : k.mm) {
            if (m.ey && !(this->caps & inkling2_caps::MIX_NU))   // all 48 slots of both halves (the kernel without fl 32)
                s->npu_dma_memcpy_nd(4, 0, MM2S, IT[k.col], npu_bd_id(b++), ch, {0, 0, 0, (uint32_t)(m.at / 4)}, {1, 96, 12, 96}, {0, 9216, 768, 1});
            else if (m.ey) s->npu_dma_memcpy_nd(4, 0, MM2S, IT[k.col], npu_bd_id(b++), ch, {0, 0, 0, (uint32_t)(m.at / 4)}, {2, (uint32_t)m.nu, 12, 96}, {(uint32_t)(48 * 9216), 9216, 768, 1});
            else { s->npu_dma_memcpy_nd(1, 0, MM2S, IT[k.col], npu_bd_id(b++), ch, {0, 0, 0, (uint32_t)m.at}, {1, 1, 1, (uint32_t)m.n}, {0, 0, 0, 1}); this->bacc += m.n; }
        }
    }
    for (const auto& k : T)
        for (size_t i = 0; i < k.outs.size(); i++) s->npu_dma_wait(IT[k.col], S2MM, ch);
}


void inkling2_verify8::add_A(int j) {
    const auto I = inkling2_fused::info(j);
    const int p0 = this->p;
    const mix_cfg A = cfg_A8(j, false);
    auto col = [](int r) { return 1 + r % 7; };
    const int nx = A.nq;
    auto xout = [&](int t) { return s2job{this->XR + (size_t)t * 128, {1, (uint32_t)nx, 36, 32}, {0, (uint32_t)(XRS / 4), 256, 1}}; };
    auto curout = [&](size_t at) { return s2job{at, {1, 1, 1, (uint32_t)(24 * YU)}, {0, 0, 0, 1}}; };
    const int nu = j > 0 ? set_ey(j) : 0;
    const size_t bb = mix_bb8(A, nu);
    const int tk = tk_at(j);
    // the ring-only pre-pass task of row r: its ring row into blocks r + 1 .. r + rep (block 8: the state after keep 8)
    auto pre = [&](int r, int c) {
        const int rep = std::min(3, NB - r);
        mtask k;
        k.col = c;
        k.mm = {{mhv(j, 0, 0, r), 128}, {st(r) + (size_t)tk * D * 4, (size_t)3 * YU * 4}, {this->EYV + (size_t)r * 384, 0, true, nu}, {this->ZP, pad8(128 + P3(nu))}};
        k.outs = {{this->BA[j] + (size_t)(r + 1) * this->BSA[j] + (size_t)(4 + ((p0 + r) & 3)) * 384, {1, (uint32_t)rep, 24, 96}, {0, (uint32_t)(this->BSA[j] / 4), 768, 1}}};
        if (own_cu(j, r)) k.outs.insert(k.outs.begin(), curout(this->CUV + (size_t)r * D * 4));
        return k;
    };
    if (j > 0) {
        std::vector<mtask> T;
        for (int r = 0; r < 7; r++) T.push_back(pre(r, col(r)));
        run_mix(T);
    }
    for (int w = 0; w < 2; w++) {
        std::vector<mtask> T;
        if (w && j > 0) T.push_back(pre(7, col(1)));   // row 7's ring row (block 8 only) on the run of row 7 (column 1), on column 2
        for (int t = w ? 7 : 0; t < (w ? 8 : 7); t++) {
            mtask k;
            k.col = col(t);
            const size_t blk = this->BA[j] + (size_t)t * this->BSA[j];
            if (j == 0) {
                k.mm = {{mhv(j, 0, 1, t), 128}, {st(t), (size_t)D * 4}, {blk, bb}};
                k.outs = {xout(t)};
            } else if (own_cu(j, t)) {
                mix_cfg A1 = A;
                A1.pre = 0;
                k.mm = {{mhv(j, 0, 1, t), 128}};
                if (A.S) k.mm.push_back({st(t), (size_t)A.S * D * 4});
                k.mm.push_back({this->CUV + (size_t)t * D * 4, (size_t)D * 4});
                k.mm.push_back({blk, mix_bb8(A1)});
                k.outs = {curout(a_cur(j, t))};
                if (I.pass > 0) k.outs.push_back(s2job{xc(t), {1, 1, 1, (uint32_t)(nx * 36 * YU)}, {0, 0, 0, 1}});
                else k.outs.push_back(xout(t));
            } else {
                k.mm = {{mhv(j, 0, 1, t), 128}};
                if (A.S) k.mm.push_back({st(t), (size_t)A.S * D * 4 + 3 * YU * 4});
                else k.mm.push_back({st(t) + (size_t)tk * D * 4, (size_t)3 * YU * 4});
                k.mm.push_back({this->EYV + (size_t)t * 384, 0, true, nu});
                k.mm.push_back({blk, bb});
                if (is_c(j)) k.outs = {curout(a_cur(j, t))};
                else if (I.pass > 0) k.outs = {curout(a_cur(j, t)), s2job{xc(t), {1, 1, 1, (uint32_t)(nx * 36 * YU)}, {0, 0, 0, 1}}};
                else k.outs = {curout(a_cur(j, t)), xout(t)};
            }
            T.push_back(k);
        }
        run_mix(T);
    }
    if (is_c(j)) {
        const int k = I.pass - 1;
        const mix_cfg M = cfg_M8(), P = cfg_P8(j);
        for (int w = 0; w < 2; w++) {   // the messages from [o11] and the pass output
            std::vector<mtask> T;
            for (int t = w ? 7 : 0; t < (w ? 8 : 7); t++) {
                mtask m;
                m.col = col(t);
                m.mm = {{mxv(k, t, 0), 128}, {st(t) + (size_t)2 * D * 4, (size_t)D * 4}, {this->BANKV + (size_t)t * D * 4, (size_t)D * 4}, {this->BM, mix_bb8(M)}};
                m.outs = {s2job{msg(t, CORE0, 0), {1, 1, 1, (uint32_t)(M.nq * 36 * YU)}, {0, 0, 0, 1}}};
                T.push_back(m);
            }
            run_mix(T);
        }
        for (int w = 0; w < 2; w++) {   // the first attention mix over [h0] and o5
            std::vector<mtask> T;
            for (int t = w ? 7 : 0; t < (w ? 8 : 7); t++) {
                mtask m;
                m.col = col(t);
                m.mm = {{mxv(k, t, 1), 128}, {st(t), (size_t)2 * D * 4}, {this->BP[k], mix_bb8(P)}};
                m.outs = {s2job{xc(t), {1, 1, 1, (uint32_t)(P.nq * 36 * YU)}, {0, 0, 0, 1}}};
                T.push_back(m);
            }
            run_mix(T);
        }
    }
}

void inkling2_verify8::add_proj(int j) {
    const auto I = inkling2_fused::info(j);
    const auto& P = I.three ? this->pl3 : this->pl1;
    const auto& Dn = I.glob ? this->dn3 : this->dn1;
    const inkling2_fused::layer_src& Ls = this->F.src[I.il];
    const uint64_t wa = Ls.w->device_address();
    npu_sequence* s = this->seq;
    for (int c = 0; c < 16; c++) {
        const int col = c % 8, r = c / 8, base = r ? 8 : 0;
        for (size_t i = 0; i < P[c].runs.size(); i++)
            s->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id((i ? 12 : 4) + r), chn(r), {0, 0, 0, (uint32_t)((this->PYV + (size_t)P[c].runs[i].first * YU * 4) / 4)},
                                 {1, (uint32_t)P[c].runs[i].second, 8, 96}, {0, 96, (uint32_t)(PYS / 4), 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base), chn(r), {0, 0, 0, (uint32_t)hdr8(9, P[c].ng)}, {1, 1, 1, 128}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base + 1), chn(r), {0, 0, 0, (uint32_t)(this->XR + (size_t)P[c].x * XRS)}, {1, 1, 1, 36864}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base + 2), chn(r), {0, 0, 0, (uint32_t)this->ZP}, {1, 1, 1, 896}, {0, 0, 0, 1});
        absmm(col, r, base + 3, wa + (size_t)P[c].g0 * GB, 1, {1, 1, 1, (uint32_t)(P[c].ng * GB)}, {0, 0, 0, 1});
        this->bacc += (size_t)P[c].ng * GB + 36864;
    }
    for (int c = 0; c < 16; c++)
        for (size_t i = 0; i < P[c].runs.size(); i++) s->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
    // the dense rows: ROUTER8 with x hi and zeros
    for (const auto& d : Dn) {
        const int col = d.c % 8, r = d.c / 8, base = r ? 8 : 0;
        s->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((this->PYV + ((size_t)d.slot * YU + d.row0) * 4) / 4)}, {1, 8, 8, 1}, {0, 1, (uint32_t)(PYS / 4), 1});
        s->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(12 + r), chn(r), {0, 0, 0, (uint32_t)(this->DUMP / 4)}, {1, 1, 1, 32}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base), chn(r), {0, 0, 0, (uint32_t)this->R8H}, {1, 1, 1, 128}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base + 1), chn(r), {0, 0, 0, (uint32_t)(this->XR + (size_t)d.x * XRS)}, {1, 1, 1, (uint32_t)XRS}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base + 2), chn(r), {0, 0, 0, (uint32_t)this->ZP}, {1, 1, 1, 1920}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 4, MM2S, IT[col], npu_bd_id(base + 3), chn(r), {0, 0, 0, (uint32_t)(lwv(I.il) + (size_t)d.u * UNIT)}, {1, 1, 1, (uint32_t)(9 * UNIT)}, {0, 0, 0, 1});
        this->bacc += (size_t)9 * UNIT + XRS;
    }
    for (const auto& d : Dn)
        for (int i = 0; i < 2; i++) s->npu_dma_wait(IT[d.c % 8], S2MM, chn(d.c / 8));
    (void)Ls;
}

void inkling2_verify8::add_attn(int j) {
    if (this->p4) return this->add_attn_p4(j);
    const auto I = inkling2_fused::info(j);
    npu_sequence* s = this->seq;
    int arg;
    size_t W0, rs;
    this->F.region(I.slot, arg, W0, rs);
    // 2 tasks of 4 rows per head; the second reads the first's records from the cache
    constexpr int NR = 4;
    for (int t0 = 0; t0 < NB; t0 += NR) {
        const int P = this->p + t0;
        const int nk = I.glob ? P : std::min(P, SWA);
        const size_t PYt0 = this->PYV + (size_t)t0 * PYS, Q0 = PYt0 + (size_t)QS * YU * 4, nu = (size_t)(nk + KPU - 1) / KPU;
        struct bd { size_t addr; uint32_t sz[4], st[4]; int a; };
        for (int stage = 0; stage < 2; stage++) {
            int nb[NKV] = {};
            for (int g = 0; g < NKV; g++) {
                const size_t rsg = W0 + g * rs;
                const size_t o_at = this->OXR + (size_t)(g / 4) * OXS + ((size_t)(g % 4) * 6 * 256 + (size_t)t0 * 32) * 4;
                // the stream out: the conv ring, then the rows' K and V (each split at a record unit boundary), then O
                bd L[6];   // ring, K (<= 2 parts), V (<= 2 parts), O
                int nl = 0;
                L[nl++] = {rsg + RING, {1, 1, 1, 1024}, {0, 0, 0, 1}, arg};
                const int rec0 = I.glob ? P : P % SWA;
                for (int part = 0; part < 2; part++)
                    for (int done = 0; done < NR;) {
                        const int rc = (rec0 + done) % (I.glob ? (1 << 30) : SWA), n = std::min(NR - done, KPU - rc % KPU);
                        const size_t ru = rsg + REC0 + (size_t)(rc / KPU) * UNIT;
                        if (part == 0) L[nl++] = {ru + (size_t)(rc % KPU) * 16, {1, (uint32_t)n, 16, 4}, {0, 4, 32, 1}, arg};
                        else L[nl++] = {ru + 2048 + (size_t)(rc % KPU) * 256, {1, 1, 1, (uint32_t)(64 * n)}, {0, 0, 0, 1}, arg};
                        done += n;
                    }
                L[nl++] = {o_at, {1, (uint32_t)NR, 6, 32}, {0, 32, 256, 1}, 0};
                const int lo = stage ? 4 : 0, hi = stage ? nl : std::min(4, nl);
                nb[g] = std::max(0, hi - lo);
                for (int i = lo; i < hi; i++)
                    s->npu_dma_memcpy_nd(4, L[i].a, S2MM, IT[g], npu_bd_id(4 + i - lo), it_channel_0, {0, 0, 0, (uint32_t)(L[i].addr / 4)},
                                         {L[i].sz[0], L[i].sz[1], L[i].sz[2], L[i].sz[3]}, {L[i].st[0], L[i].st[1], L[i].st[2], L[i].st[3]});
                if (stage) continue;
                s->npu_dma_memcpy_nd(1, 0, MM2S, IT[g], npu_bd_id(0), it_channel_0, {0, 0, 0, (uint32_t)ahv(j, t0, g)}, {1, 1, 1, 128}, {0, 0, 0, 1});
                s->npu_dma_memcpy_nd(1, 0, MM2S, IT[g], npu_bd_id(1), it_channel_0, {0, 0, 0, (uint32_t)(Q0 + g * 1536)}, {1, NR, 2, 1536}, {0, (uint32_t)PYS, QD * 4, 1});
                s->npu_dma_memcpy_nd(1, 0, MM2S, IT[g], npu_bd_id(2), it_channel_0, {0, 0, 0, (uint32_t)PYt0}, {NR, 1, 3, 4096}, {(uint32_t)PYS, 0, 4096, 1});
                this->bacc += 128 + NR * (3072 + 12288) + REC0 + nu * UNIT;
                s->npu_dma_memcpy_nd(1, arg, MM2S, IT[g], npu_bd_id(3), it_channel_0, {0, 0, 0, (uint32_t)rsg}, {1, 1, 1, (uint32_t)(REC0 + nu * UNIT)}, {0, 0, 0, 1});
            }
            for (int g = 0; g < NKV; g++)
                for (int i = 0; i < nb[g]; i++) s->npu_dma_wait(IT[g], S2MM, it_channel_0);
        }
    }
}

void inkling2_verify8::add_attn_p4(int j) {
    const auto I = inkling2_fused::info(j);
    npu_sequence* s = this->seq;
    int arg;
    size_t W0, rs;
    this->F.region(I.slot, arg, W0, rs);
    constexpr int NR = 4, CHUNK = 6;   // HRX shim queue allows at most 6 outstanding S2MM BDs per head
    const size_t car = inkling2_tq4::P4_CARRIER_BYTES;
    struct bd {
        int arg;
        uint32_t offw;
        uint32_t sz[4];
        uint32_t st[4];
    };
    auto linear = [](int a, size_t byte_off, size_t nbytes) -> bd {
        bd d{};
        d.arg = a;
        d.offw = (uint32_t)(byte_off / 4);
        d.sz[0] = d.sz[1] = d.sz[2] = 1;
        d.sz[3] = (uint32_t)(nbytes / 4);
        d.st[0] = d.st[1] = d.st[2] = 0;
        d.st[3] = 1;
        return d;
    };
    struct seg {
        size_t src, len, dst;
        int arg;
    };
    // one 4-row attention task at a time: the second reads the first's cache rows
    for (int t0 = 0; t0 < NB; t0 += NR) {
        const int P = this->p + t0;
        const int nk = I.glob ? P : std::min(P, SWA);
        const int ncar = (nk + 15) / 16;
        const size_t PYt0 = this->PYV + (size_t)t0 * PYS, Q0 = PYt0 + (size_t)QS * YU * 4;
        std::vector<std::vector<bd>> outs(NKV);
        for (int g = 0; g < NKV; g++) {
            const int col = g / 2, hi = g & 1;
            const size_t colbase = W0 + (size_t)col * rs;
            const size_t meta = colbase + (size_t)hi * REC0;
            const size_t carriers = colbase + 2 * REC0;
            const size_t o_at = this->OXR + (size_t)(g / 4) * OXS + ((size_t)(g % 4) * 6 * 256 + (size_t)t0 * 32) * 4;
            std::vector<bd>& out = outs[g];
            // MM2S inputs are issued in stage 0 below; S2MM outputs are in exact y-stream order:
            // ring 1056 f (1024 + 32 pad), K chunk 576 f (chunk 544 + 32 pad), V chunk 576 f, O 768 f.
            const size_t sbase = this->P4_SINKV + (size_t)g * 4736;
            out.push_back(linear(arg, meta + RING, 4096));          // ring row (1024 floats)
            out.push_back(linear(0, sbase, 128));   // ring y-padding
            for (int plane = 0; plane < 2; plane++) {
                const size_t pbase = plane ? inkling2_tq4::P4_CHUNK_BYTES : 0;
                std::vector<seg> segs;
                for (int u = 0; u < NR; u++) {
                    const int pos = P + u;
                    const int ridx = I.glob ? pos : pos % SWA;
                    const int group = ridx / 16, slot = ridx % 16;
                    const size_t cb = carriers + (size_t)group * car;
                    const size_t code_dst = cb + pbase + (size_t)slot * 128 + (size_t)hi * 64;
                    const size_t rms_dst = cb + pbase + 2048 + (size_t)hi * 64 + (size_t)slot * 4;
                    // source chunk layout: output rows are written at fixed slots 0..3
                    segs.push_back({(size_t)u * 128 + (size_t)hi * 64, 64, code_dst, arg});
                    segs.push_back({2048 + (size_t)hi * 64 + (size_t)u * 4, 4, rms_dst, arg});
                }
                std::sort(segs.begin(), segs.end(), [](const seg& a, const seg& b) { return a.src < b.src; });
                // merge contiguous source/destination segments
                std::vector<seg> merged;
                for (const auto& sg : segs) {
                    if (!merged.empty() && merged.back().src + merged.back().len == sg.src &&
                        merged.back().dst + merged.back().len == sg.dst && merged.back().arg == sg.arg)
                        merged.back().len += sg.len;
                    else
                        merged.push_back(sg);
                }
                const size_t chunk_sink = sbase + 128 + (size_t)plane * 2304;
                auto sink = [&](size_t src_at, size_t len) {
                    if (len) out.push_back(linear(0, chunk_sink + src_at, len));
                };
                size_t at = 0;
                for (const auto& sg : merged) {
                    if (sg.src > at) sink(at, sg.src - at);
                    out.push_back(linear(sg.arg, sg.dst, sg.len));
                    at = sg.src + sg.len;
                }
                if (at < 2304) sink(at, 2304 - at);   // chunk payload 2176 B + 128 B y padding
            }
            bd o{};
            o.arg = 0;
            o.offw = (uint32_t)(o_at / 4);
            o.sz[0] = 1; o.sz[1] = NR; o.sz[2] = 6; o.sz[3] = 32;
            o.st[0] = 0; o.st[1] = 32; o.st[2] = 256; o.st[3] = 1;
            out.push_back(o);
        }
        const int stages = (int)((std::max_element(outs.begin(), outs.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); })->size() + CHUNK - 1) / CHUNK);
        for (int st = 0; st < stages; st++) {
            int cnt[NKV] = {};
            for (int g = 0; g < NKV; g++) {
                const auto& out = outs[g];
                const int lo = st * CHUNK, hi = std::min((int)out.size(), lo + CHUNK);
                if (st == 0) {
                    // stream inputs: header, Q rows, A blocks, head metadata, shared column carriers
                    const int col = g / 2, hi_b = g & 1;
                    const size_t colbase = W0 + (size_t)col * rs;
                    const size_t meta = colbase + (size_t)hi_b * REC0, carriers = colbase + 2 * REC0;
                    s->npu_dma_memcpy_nd(1, 0, MM2S, IT[g], npu_bd_id(0), it_channel_0, {0, 0, 0, (uint32_t)ahv(j, t0, g)}, {1, 1, 1, 128}, {0, 0, 0, 1});
                    s->npu_dma_memcpy_nd(1, 0, MM2S, IT[g], npu_bd_id(1), it_channel_0, {0, 0, 0, (uint32_t)(Q0 + g * 1536)}, {1, NR, 2, 1536}, {0, (uint32_t)PYS, QD * 4, 1});
                    s->npu_dma_memcpy_nd(1, 0, MM2S, IT[g], npu_bd_id(2), it_channel_0, {0, 0, 0, (uint32_t)PYt0}, {NR, 1, 3, 4096}, {(uint32_t)PYS, 0, 4096, 1});
                    s->npu_dma_memcpy_nd(1, arg, MM2S, IT[g], npu_bd_id(3), it_channel_0, {0, 0, 0, (uint32_t)meta}, {1, 1, 1, (uint32_t)REC0}, {0, 0, 0, 1});
                    if (ncar > 0)
                        s->npu_dma_memcpy_nd(1, arg, MM2S, IT[g], npu_bd_id(4), it_channel_0, {0, 0, 0, (uint32_t)carriers},
                                             {1, 1, 1, (uint32_t)((size_t)ncar * car)}, {0, 0, 0, 1});
                }
                for (int i = lo; i < hi; i++) {
                    const bd& d = out[i];
                    const npu_bd_id id = npu_bd_id(5 + (i - lo));
                    s->npu_dma_memcpy_nd(4, d.arg, S2MM, IT[g], id, it_channel_0, {0, 0, 0, d.offw},
                                         {d.sz[0], d.sz[1], d.sz[2], d.sz[3]}, {d.st[0], d.st[1], d.st[2], d.st[3]});
                }
                cnt[g] = hi - lo;
            }
            for (int g = 0; g < NKV; g++)
                for (int i = 0; i < cnt[g]; i++) s->npu_dma_wait(IT[g], S2MM, it_channel_0);
        }
        this->bacc += (size_t)NKV * (128 + NR * (3072 + 12288) + REC0 + (size_t)ncar * car);
    }
    (void)rs;
}

void inkling2_verify8::add_oproj(int j) {
    const auto I = inkling2_fused::info(j);
    const inkling2_fused::layer_src& Ls = this->F.src[I.il];
    const uint64_t wa = Ls.w->device_address();
    npu_sequence* s = this->seq;
    for (int c = 0; c < 16; c++) {
        const int col = c % 8, r = c / 8, hu = c / 8, jj = c % 8, base = r ? 8 : 0;
        s->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)((this->OYV + (size_t)(hu * OG + 3 * jj) * YU * 4) / 4)}, {1, 3, 8, 96}, {0, 96, (uint32_t)(OYS / 4), 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base), chn(r), {0, 0, 0, (uint32_t)hdr8(6, 3)}, {1, 1, 1, 128}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base + 1), chn(r), {0, 0, 0, (uint32_t)(this->OXR + (size_t)hu * OXS)}, {1, 1, 1, (uint32_t)OXS}, {0, 0, 0, 1});
        s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(base + 2), chn(r), {0, 0, 0, (uint32_t)this->ZP}, {1, 1, 1, 3712}, {0, 0, 0, 1});
        this->bacc += (size_t)3 * 333 * 64 * 4 + OXS;
        absmm(col, r, base + 3, wa + Ls.o + (size_t)(3 * jj * ONC + 6 * hu) * 3 * UNIT, 4, {1, 3, 333, 64}, {0, (uint32_t)(ONC * 3 * UNIT / 4), 64, 1});
    }
    for (int c = 0; c < 16; c++) s->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
}

void inkling2_verify8::add_F(int j) {
    const auto I = inkling2_fused::info(j);
    const int p0 = this->p;
    const mix_cfg Fm = cfg_F8(j, false);
    auto col = [](int r) { return 1 + r % 7; };
    const size_t bb = mix_bb8(Fm);
    auto pre = [&](int r, int c) {   // as add_A's
        const int rep = std::min(3, NB - r);
        mtask k;
        k.col = c;
        k.mm = {{mhv(j, 1, 0, r), 128}, {this->OYV + (size_t)r * OYS, (size_t)2 * D * 4}, {this->ZP, pad8(128 + (size_t)2 * D * 4)}};
        k.outs = {{this->BF[j] + (size_t)(r + 1) * this->BSF[j] + (size_t)(4 + ((p0 + r) & 3)) * 384, {1, (uint32_t)rep, 24, 96}, {0, (uint32_t)(this->BSF[j] / 4), 768, 1}}};
        return k;
    };
    {
        std::vector<mtask> T;
        for (int r = 0; r < 7; r++) T.push_back(pre(r, col(r)));
        run_mix(T);
    }
    for (int w = 0; w < 2; w++) {
        std::vector<mtask> T;
        if (w) T.push_back(pre(7, col(1)));
        for (int t = w ? 7 : 0; t < (w ? 8 : 7); t++) {
            mtask k;
            k.col = col(t);
            k.mm = {{mhv(j, 1, 1, t), 128}, {st(t), (size_t)Fm.S * D * 4}, {this->OYV + (size_t)t * OYS, (size_t)2 * D * 4}, {this->BF[j] + (size_t)t * this->BSF[j], bb}};
            auto o1 = [&](size_t at) { return s2job{at + (size_t)t * 128, {1, 1, 36, 32}, {0, 0, 256, 1}}; };
            if (I.pass > 0) k.outs = {{f_cur(j, t), {1, 1, 1, (uint32_t)(24 * YU)}, {0, 0, 0, 1}}, {this->XFV + (size_t)t * XFS, {1, 1, 1, (uint32_t)(36 * YU)}, {0, 0, 0, 1}}};
            else k.outs = {{f_cur(j, t), {1, 1, 1, (uint32_t)(24 * YU)}, {0, 0, 0, 1}}, o1(this->R8H + X_OFF), o1(this->R8H + X_OFF + 36864), o1(this->X8 + X_OFF)};
            T.push_back(k);
        }
        run_mix(T);
    }
    (void)I;
}

// the NPU's expert rounds of application j: R rounds of 8 union slots (16 channels = 8 experts x 2 halves), the hub drives
// header + weights from the routing tables the host put in each row's top-k copy (add_hcopy)
void inkling2_verify8::add_experts(int j, int R) {
    const auto I = inkling2_fused::info(j);
    const inkling2_fused::layer_src& Ls = this->F.src[I.il];
    const uint64_t wa = Ls.w->device_address();
    const uint64_t gu_a = wa + Ls.gate_up, dn_a = wa + Ls.down, io_a = this->io.device_address();
    const npu_tiles HUB = get_tile(5, 0);
    npu_sequence* s = this->seq;
    if (R == 0) return;   // the host takes the whole union
    for (int col = 0; col < 8; col++)
        for (int b = 10; b < 16; b++)
            s->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(b), chn(b & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
    s->npu_maskwrite(HUB, 0x32038, 1, 1);
    s->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
    s->rtp_write(HUB, HUB_ARGS + 4 * 11, (uint32_t)gu_a);
    s->rtp_write(HUB, HUB_ARGS + 4 * 12, (uint32_t)(gu_a >> 32));
    s->rtp_write(HUB, HUB_ARGS + 4 * 13, (uint32_t)dn_a);
    s->rtp_write(HUB, HUB_ARGS + 4 * 14, (uint32_t)(dn_a >> 32));
    s->rtp_write(HUB, HUB_ARGS + 4 * 15, 3);
    const uint64_t x8 = io_a + this->X8;
    s->rtp_write(HUB, HUB_ARGS + 4 * 16, (uint32_t)x8);
    s->rtp_write(HUB, HUB_ARGS + 4 * 17, (uint32_t)(x8 >> 32));
    s->rtp_write(HUB, HUB_ARGS + 4 * 19, (uint32_t)(8 * UNIT));
    s->rtp_write(HUB, HUB_ARGS + 4 * 20, (uint32_t)this->host_c);
    s->rtp_write(HUB, HUB_ARGS + 4 * 21, (uint32_t)R);
    for (int rho = 0; rho < R; rho++) {
        s->rtp_write(HUB, HUB_ARGS + 4 * 18, (uint32_t)rho);
        s->rtp_write(HUB, HUB_START_LOCK, 1);
        for (int c = 0; c < 16; c++) {
            const int col = c % 8, r = c / 8, e = c % 8, half = c / 8;
            s->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((this->EYV + ((size_t)(half * 8 * this->R_ROUNDS + 8 * rho + e) * 96) * YU * 4) / 4)}, {1, 1, 1, (uint32_t)(96 * YU)}, {0, 0, 0, 1});
        }
        for (int c = 0; c < 16; c++) s->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
    }
}

// the host's routing (HRT, header word 2 = 1) through the hub-adjacent core into its copies after each row's block states, as
// the hub's routing would land (the hub is not started: the expert rounds read the tables the core put in its tk)
void inkling2_verify8::add_hcopy(int j) {
    npu_sequence* s = this->seq;
    const int Sn = tk_at(j + 1);
    s->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(5), it_channel_1, {0, 0, 0, (uint32_t)((this->STV + (size_t)Sn * D * 4) / 4)}, {1, 1, NB, 288}, {0, 0, (uint32_t)(SR / 4), 1});
    s->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(2), it_channel_1, {0, 0, 0, (uint32_t)this->HRT}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
    s->npu_dma_wait(IT[0], S2MM, it_channel_1);
}

bool inkling2_verify8::submit(prep_t& pr, int stages) {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    const auto t1 = std::chrono::steady_clock::now();
    pr.run.start();
    // the host region after the run: its workers woken shortly before the run's expected end (not for the expert rounds:
    // their host experts run on the workers during the run)
    if (stages != ST_HR && this->ema_run[stages & 511] > 0)
        if (inkling2_pool::pool* pp = inkling2_pool::get())
            pp->prewake(t1 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(this->ema_run[stages & 511])) - PREWAKE_LEAD, PREWAKE_HOLD);
#if !defined(FLM_USE_HRX)
    if (this->chain) {
        int nj, ns;
        if (next_seg(pr.j, pr.stages, nj, ns) && ns != ST_HR) this->pend = prepare(nj, ns);   // overlaps the run (an expert run: once its routing is known)
    }
#endif
    if (stages == ST_HR) host_experts();   // the host's share of the experts while the rounds run
    const ert_cmd_state st = wait_run(pr.run, 8000);
    if (st != ERT_CMD_STATE_COMPLETED) {
        // freeing a run still in progress aborts the process (XRT): pr (a kept expert-round run or run_seg's local)
        // gives the run up instead
        flm::npu::release_failed_run(pr.run);
        pr.valid = false;
        return false;
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (this->sync_full) this->io.sync_from_device();
    else
        for (const auto& w : this->want) this->io.sync_range_from_device_exact(w.first, w.second);
    const auto t3 = std::chrono::steady_clock::now();
    this->t_seq += pr.tseq;
    this->t_create += pr.tcreate;
    this->t_run += std::chrono::duration<double, std::milli>(t2 - t1).count();
    this->t_sync += std::chrono::duration<double, std::milli>(t3 - t2).count();
    this->n_run++;
    this->t_by[stages & 511] += std::chrono::duration<double, std::milli>(t2 - t1).count();
    this->n_by[stages & 511]++;
    double& em = this->ema_run[stages & 511];
    const double d = std::chrono::duration<double, std::milli>(t2 - t1).count();
    em = em > 0 ? em + 0.25 * (d - em) : d;
    return true;
}

// the run run_app issues after run_seg(j, stages) in a full verify
bool inkling2_verify8::next_seg(int j, int stages, int& nj, int& ns) const {
    constexpr int NA = inkling2_fused::NAPP, MID = ST_PROJ | ST_ATTN | ST_OPROJ | ST_F;
    if (j >= NA) return false;
    if (stages == ST_HR) stages = ST_MOE;   // then as after the MoE step
    else if (stages & ST_F) { nj = j; ns = ST_HR; return true; }
    if (inkling2_fused::info(j).pass > 0) {
        if (stages == ST_A) { nj = j; ns = MID; return true; }
        if (stages == MID) { nj = j; ns = ST_MOE; return true; }
    }
    nj = j + 1;
    ns = nj >= NA ? ST_Z : inkling2_fused::info(nj).pass == 0 ? ST_ALL & ~ST_MOE : ST_A;
    return true;
}

// the token's output: the last experts, ffn conv, residual; the final query and norm -> bf16 x per row (XZV)
void inkling2_verify8::add_Z() {
    const int j = inkling2_fused::NAPP;
    const int p0 = this->p;
    const mix_cfg Z = cfg_Z8(false);
    auto col = [](int r) { return 1 + r % 7; };
    const int nu = set_ey(j);
    const size_t bb = mix_bb8(Z, nu);
    auto pre = [&](int r, int c) {   // as add_A's
        const int rep = std::min(3, NB - r);
        mtask k;
        k.col = c;
        k.mm = {{mhv(j, 0, 0, r), 128}, {st(r) + (size_t)tk_at(j) * D * 4, (size_t)3 * YU * 4}, {this->EYV + (size_t)r * 384, 0, true, nu}, {this->ZP, pad8(128 + P3(nu))}};
        k.outs = {{this->BA[j] + (size_t)(r + 1) * this->BSA[j] + (size_t)(4 + ((p0 + r) & 3)) * 384, {1, (uint32_t)rep, 24, 96}, {0, (uint32_t)(this->BSA[j] / 4), 768, 1}}};
        return k;
    };
    {
        std::vector<mtask> T;
        for (int r = 0; r < 7; r++) T.push_back(pre(r, col(r)));
        run_mix(T);
    }
    for (int w = 0; w < 2; w++) {
        std::vector<mtask> T;
        if (w) T.push_back(pre(7, col(1)));
        for (int t = w ? 7 : 0; t < (w ? 8 : 7); t++) {
            mtask k;
            k.col = col(t);
            k.mm = {{mhv(j, 0, 1, t), 128}, {st(t), (size_t)Z.S * D * 4 + 3 * YU * 4}, {this->EYV + (size_t)t * 384, 0, true, nu}, {this->BA[j] + (size_t)t * this->BSA[j], bb}};
            k.outs = {{this->BANKV + (size_t)t * D * 4, {1, 1, 1, (uint32_t)(24 * YU)}, {0, 0, 0, 1}}, {this->XZV + (size_t)t * D * 2, {1, 1, 1, (uint32_t)(12 * YU)}, {0, 0, 0, 1}}};
            T.push_back(k);
        }
        run_mix(T);
    }
}

inkling2_verify8::prep_t inkling2_verify8::prepare(int j, int stages) {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    this->seq = this->app.seq();
    this->seq->clear_cmds();
    const auto t0 = std::chrono::steady_clock::now();
    prep_t pr;
    pr.j = j;
    pr.stages = stages;
    // what the host reads after the run: a loop pass's controller inputs (A: the mixes' raw outputs, the messages after the
    // completion; F: the FFN mix's), the final x
    std::vector<std::pair<size_t, size_t>>& want = pr.want;
    if (j < inkling2_fused::NAPP && inkling2_fused::info(j).pass > 0) {
        if (stages & ST_A) {
            want.push_back({this->XCV, (size_t)NB * XCS});
            if (is_c(j)) want.push_back({this->MSGV, (size_t)NB * MSGS});
        }
        if (stages & ST_F) want.push_back({this->XFV, (size_t)NB * XFS});
    }
    if (stages & ST_Z) want.push_back({this->XZV, (size_t)NB * D * 2});
    if (j < inkling2_fused::NAPP && inkling2_fused::info(j).pass == 0 && (stages & ST_F))
        want.push_back({this->R8H + X_OFF, (size_t)2 * 36864});   // the router's x (hi, lo) the F mix wrote
    auto acct = [&](int k) { this->mb_by[k] += (double)this->bacc / 1e6; this->bacc = 0; };
    this->bacc = 0;
    if (stages & ST_A) { add_A(j); acct(0); }
    if (stages & ST_PROJ) { add_proj(j); acct(1); }
    if (stages & ST_ATTN) { add_attn(j); acct(2); }
    if (stages & ST_OPROJ) { add_oproj(j); acct(3); }
    if (stages & ST_F) { add_F(j); acct(4); }
    if (stages & ST_HR) { add_hcopy(j); add_experts(j, this->hs.k); }
    if (stages & ST_Z) add_Z();
    this->seq->cmds2seq();
    const auto t1 = std::chrono::steady_clock::now();
    pr.run = this->app.create_run(this->io, this->F.wt, this->F.gl[0], this->F.gl[1], this->vw);
    pr.tseq = std::chrono::duration<double, std::milli>(t1 - t0).count();
    pr.tcreate = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    pr.valid = true;
    return pr;
}

bool inkling2_verify8::run_seg(int j, int stages) {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    if (stages == ST_HR) {
        // the visit's expert rounds for its k (built on the first use, then started again)
        const size_t at = (size_t)j * (HOST_RMAX + 1) + this->hs.k;
        if (this->hr_runs.size() <= at) this->hr_runs.resize((size_t)inkling2_fused::NAPP * (HOST_RMAX + 1));
        prep_t& pr = this->hr_runs[at];
        if (!pr.valid) pr = prepare(j, ST_HR);
        this->want = pr.want;
        const bool ok = submit(pr, stages);
        pr.tseq = pr.tcreate = 0;   // counted once
        return ok;
    }
    prep_t pr = (this->pend.valid && this->pend.j == j && this->pend.stages == stages) ? std::move(this->pend) : prepare(j, stages);
    this->pend.valid = false;
    this->want = pr.want;
    if (!submit(pr, stages)) { this->pend.valid = false; return false; }
    const auto tp0 = std::chrono::steady_clock::now();
    struct post_t { double& t; std::chrono::steady_clock::time_point t0; ~post_t() { t += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } post_guard{this->t_post, tp0};
    if (j < inkling2_fused::NAPP && this->track && (stages & ST_PROJ)) {
        // the rows' raw k / v (the K / V rings of a rolled-back row are rebuilt from them)
        if (this->kvraw.empty()) this->kvraw.assign((size_t)inkling2_fused::NAPP * NB * KVRAW, 0.0f);
        for (int t = 0; t < NB; t++) {
            this->io.sync_range_from_device_exact(this->PYV + (size_t)t * PYS, KVRAW * 4);
            memcpy(&this->kvraw[((size_t)j * NB + t) * KVRAW], this->io.data() + this->PYV + (size_t)t * PYS, KVRAW * 4);
        }
    }
    if (j < inkling2_fused::NAPP && (stages & ST_A)) {
        // the taps: the residual stream a visit reads (the A mix's cur, where the visit's experts of the previous one are in)
        const int ti = j == 5 ? 0 : j == 23 ? 1 : j == 41 ? 2 : -1;
        if (ti >= 0) {
            if (this->tapc.empty()) this->tapc.assign((size_t)3 * NB * D, 0.0f);
            for (int t = 0; t < NB; t++) {
                this->io.sync_range_from_device_exact(a_cur(j, t), (size_t)D * 4);
                memcpy(&this->tapc[((size_t)ti * NB + t) * D], this->io.data() + a_cur(j, t), (size_t)D * 4);
            }
        }
    }
    return true;
}

// a loop pass's attention inputs, per row: the A mix's raw output(s) through the q / k / v controllers, then the norms
// -> the projections' x regions (bf16, 36 chunks of 64 per row)
void inkling2_verify8::host_attn_ctrl(int j) {
    const auto I = inkling2_fused::info(j);
    const layer_weights& L = this->F.w.layer[I.il];
    uint8_t* io_ = this->io.data();
    // the 3 controllers x 8 rows in one region, each controller's weights read once; the rows' bf16 x on the same team
    static thread_local std::vector<float> ys((size_t)3 * NB * D);
    ctrl_rows jb[3];
    for (int k = 0; k < 3; k++) {
        jb[k].c = &L.ctrl[k];
        jb[k].g = I.glob ? L.qkv_norm[k] : L.attn_norm;
        for (int t = 0; t < NB; t++) {
            jb[k].x[t] = (const float*)(io_ + xc(t) + (I.glob ? (size_t)k * CQ : 0));
            jb[k].m[t] = (const float*)(io_ + msg(t, I.il, k));
            jb[k].y[t] = ys.data() + ((size_t)k * NB + t) * D;
        }
    }
    const float* y0 = ys.data();
    auto to_x = [&](int64_t q) {
        const int t = (int)(q / 3), k = (int)(q % 3);
        const float* y = y0 + ((size_t)k * NB + t) * D;
        for (int i = 0; i < 36; i++) {
            u16* d = (u16*)(io_ + this->XR + (size_t)k * XRS + (size_t)i * 1024 + (size_t)t * 128);
            for (int c = 0; c < 64; c++) d[c] = f2bf(y[64 * i + c]);
        }
    };
    control_norm_rows(jb, 3, NB, [&](const inkling2_pool::team& tm) { tm.for_static(NB * 3, to_x); });
    sync_range(this->XR, 3 * XRS);
}

// the FFN input per row: the F mix's raw output through the ffn controller, the norm -> router / expert x (hi lo hi)
void inkling2_verify8::host_ffn_ctrl(int j) {
    const auto I = inkling2_fused::info(j);
    const layer_weights& L = this->F.w.layer[I.il];
    uint8_t* io_ = this->io.data();
    hshare& H = this->hs;
    H.xr.resize((size_t)NB * D);
    static thread_local std::vector<float> ys((size_t)NB * D);
    ctrl_rows jb;
    jb.c = &L.ctrl[3];
    jb.g = L.ffn_norm;
    for (int t = 0; t < NB; t++) {
        jb.x[t] = (const float*)(io_ + this->XFV + (size_t)t * XFS);
        jb.m[t] = (const float*)(io_ + msg(t, I.il, 3));
        jb.y[t] = ys.data() + (size_t)t * D;
    }
    float* const y0 = ys.data();
    float* const xr = H.xr.data();
    auto to_x = [&](int64_t tt) {
        const int t = (int)tt;
        const float* y = y0 + (size_t)t * D;
        memcpy(xr + (size_t)t * D, y, (size_t)D * 4);
        for (int i = 0; i < 36; i++) {
            u16* h = (u16*)(io_ + this->R8H + X_OFF + (size_t)i * 1024 + (size_t)t * 128);
            u16* l = (u16*)(io_ + this->R8H + X_OFF + 36864 + (size_t)i * 1024 + (size_t)t * 128);
            u16* e = (u16*)(io_ + this->X8 + X_OFF + (size_t)i * 1024 + (size_t)t * 128);
            for (int c = 0; c < 64; c++) {
                const float v = y[64 * i + c];
                h[c] = e[c] = f2bf(v);
                l[c] = f2bf(v - bf2f(h[c]));
            }
        }
    };
    // the router logits from y (== the xr copy) on the same team; host_route() then only takes the top 8 + the union
    control_norm_rows(&jb, 1, NB, [&](const inkling2_pool::team& tm) {
        tm.for_static(NB, to_x);
        tm.for_static(NE, router_dot{L.router, y0, H.rlg});
    });
    H.routed = true;
    sync_range(this->R8H + X_OFF, 2 * 36864);
    sync_range(this->X8 + X_OFF, 36864);
}

bool inkling2_verify8::run_app(int j, int stages) {
    if (j >= inkling2_fused::NAPP) return run_seg(j, stages);
    if (inkling2_fused::info(j).pass == 0) {
        if ((stages & ~ST_MOE) && !run_seg(j, stages & ~ST_MOE)) return false;
        if (!(stages & ST_MOE)) return true;
        host_route(j);
        return run_experts(j);
    }
    // loop passes: host controllers between the mixes and the steps that read their outputs
    if (stages & ST_A) {
        if (!run_seg(j, ST_A)) return false;
        const auto tc = std::chrono::steady_clock::now();
        host_attn_ctrl(j);
        this->t_ctrl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
    }
    const int mid = stages & (ST_PROJ | ST_ATTN | ST_OPROJ | ST_F);
    if (mid) {
        if (!run_seg(j, mid)) return false;
        if (stages & ST_F) {
            const auto tc = std::chrono::steady_clock::now();
            host_ffn_ctrl(j);
            this->t_ctrl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        }
    }
    if (!(stages & ST_MOE)) return true;
    host_route(j);
    return run_experts(j);
}

// ---- the host's share of a visit's experts

// after the router + routing run of application j: the expert rounds (NPU) with the host's slots computed beside them, then
// the host's y into its slots
// the router (fp32) on the FFN input, sigmoid, top 8 on p + bias, w = p / sum * 8 (as moe()), the union in first-seen order
// (more than 8 R_ROUNDS: the rest dropped, as the hub's routing) -> the tables at HRT + 640 ([ids 64][weights 64][union 64][nu][ovf])
void inkling2_verify8::host_route(int j) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto I = inkling2_fused::info(j);
    const layer_weights& L = this->F.w.layer[I.il];
    hshare& H = this->hs;
    uint8_t* io_ = this->io.data();
    if (I.pass == 0) {
        // the F mix's hi + lo
        H.xr.resize((size_t)NB * D);
        for (int t = 0; t < NB; t++)
            for (int i = 0; i < 36; i++) {
                const u16* h = (const u16*)(io_ + this->R8H + X_OFF + (size_t)i * 1024 + (size_t)t * 128);
                const u16* l = (const u16*)(io_ + this->R8H + X_OFF + 36864 + (size_t)i * 1024 + (size_t)t * 128);
                for (int c = 0; c < 64; c++) H.xr[(size_t)t * D + 64 * i + c] = bf2f(h[c]) + bf2f(l[c]);
            }
    }
    // else the ffn controller's step computed the logits. The top 8 stays here, serial and as written: under -ffast-math a
    // copy of it elsewhere compiles to another sum order / scaling of w (not bit-identical)
    if (!H.routed || I.pass == 0) inkling2_pool::for_static(NE, router_dot{L.router, H.xr.data(), H.rlg});
    H.routed = false;
    const float* lg = H.rlg;
    H.nt = 0;
    int ovf = 0;
    for (int t = 0; t < NB; t++) {
        float p[NE], key[NE];
        int idx[NE];
        for (int e = 0; e < NE; e++) {
            p[e] = 1.0f / (1.0f + std::exp(-lg[t * NE + e]));
            key[e] = p[e] + L.expert_bias[e];
            idx[e] = e;
        }
        std::partial_sort(idx, idx + TOPK, idx + NE, [&](int a, int b) { return key[a] > key[b]; });
        float sum = 0;
        for (int q = 0; q < TOPK; q++) sum += p[idx[q]];
        for (int q = 0; q < TOPK; q++) {
            H.ids[8 * t + q] = idx[q];
            H.wts[8 * t + q] = p[idx[q]] / (sum + 1e-20f) * ROUTE_SCALE;
            bool f = false;
            for (int u = 0; u < H.nt; u++) f |= H.uni[u] == idx[q];
            if (!f && H.nt < 8 * this->R_ROUNDS) H.uni[H.nt++] = idx[q];
            else if (!f) ovf = 1;
        }
    }
    for (int u = H.nt; u < 64; u++) H.uni[u] = 0;
    this->hovf += ovf;
    int* tb = (int*)(io_ + this->HRT + 640);
    memcpy(tb, H.ids, 64 * 4);
    memcpy(tb + 64, H.wts, 64 * 4);
    memcpy(tb + 128, H.uni, 64 * 4);
    tb[192] = H.nt;
    tb[193] = ovf;
    sync_range(this->HRT + 640, 1024);
    this->t_route += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void inkling2_verify8::set_host_share(int c, int r) {
    this->host_c = std::clamp(c, 0, 8 * this->R_ROUNDS);
    this->host_r = std::clamp(r, 0, std::min(HOST_RMAX, this->R_ROUNDS));
    this->hr_runs.clear();   // their sequences carry host_c
}

bool inkling2_verify8::run_experts(int j) {
    const auto t0 = std::chrono::steady_clock::now();
    hshare& H = this->hs;
    const uint8_t* io_ = this->io.data();
    const int* ids = H.ids;
    const int* uni = H.uni;
    const int nu = H.nt;
    const int k = std::min(nu > this->host_c ? (nu - this->host_c + 7) / 8 : 0, this->host_r);
    H.j = j;
    H.k = k;
    H.nu = nu;
    H.slot.clear();
    H.exp.clear();
    H.cnt.clear();
    H.row.clear();
    // the host's slots [8 k, nu): per expert its rows
    for (int sl = 8 * k; sl < nu; sl++) {
        int c = 0;
        for (int t = 0; t < NB; t++)
            for (int q = 0; q < 8; q++)
                if (ids[8 * t + q] == uni[sl]) { H.row.push_back(t); c++; }
        H.slot.push_back(sl);
        H.exp.push_back(uni[sl]);
        H.cnt.push_back(c);
    }
    H.n = (int)H.slot.size();
    const int M = (int)H.row.size();
    if (H.X.size() < (size_t)M * D) H.X.resize((size_t)M * D);
    if (H.Z.size() < (size_t)M * D) H.Z.resize((size_t)M * D);
    // the experts' x: bf16 [chunk 36][row 8][64] after the header (== the router's hi)
    const u16* xb = (const u16*)(io_ + this->R8H + X_OFF);
    for (int r = 0; r < M; r++) {
        float* x = H.X.data() + (size_t)r * D;
        const int t = H.row[r];
        for (int i = 0; i < 36; i++)
            for (int c = 0; c < 64; c++) x[64 * i + c] = bf2f(xb[(size_t)i * 512 + (size_t)t * 64 + c]);
    }
    this->hk_sum += k;
    this->hn_sum += H.n;
    this->hnu_sum += nu;
    this->hvisits++;
    this->t_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!run_seg(j, ST_HR)) return false;
    host_merge();
    return true;
}

// in submit, while the expert rounds run
void inkling2_verify8::host_experts() {
    const auto t0 = std::chrono::steady_clock::now();
    const hshare& H = this->hs;
    if (H.n > 0) inkling2_host::expert_rows(this->F.w.layer[inkling2_fused::info(H.j).il], H.n, H.exp.data(), H.cnt.data(), H.X.data(), this->hs.Z.data());
    this->t_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// after the rounds: the host's y into its slots (the NPU ran only its k rounds; the slots past the union hold older finite
// y, weight 0 in the mix), layout as the S2MM of a channel: (half, slot) -> [group 12][row 8][96]
void inkling2_verify8::host_merge() {
    const auto t0 = std::chrono::steady_clock::now();
    const hshare& H = this->hs;
    uint8_t* io_ = this->io.data();
    auto at = [&](int half, int sl) { return this->EYV + (size_t)(half * 8 * this->R_ROUNDS + sl) * 96 * YU * 4; };
    int r = 0;
    for (int i = 0; i < H.n; i++) {
        for (int c = 0; c < H.cnt[i]; c++, r++) {
            const float* z = H.Z.data() + (size_t)r * D;
            const int t = H.row[r];
            for (int half = 0; half < 2; half++)
                for (int g = 0; g < 12; g++) {
                    float* y = (float*)(io_ + at(half, H.slot[i])) + ((size_t)g * 8 + t) * 96;
                    memcpy(y, z + half * 1152 + g * 96, 96 * 4);
                }
        }
    }
    for (int i = 0; i < H.n; i++)
        for (int half = 0; half < 2; half++) sync_range(at(half, H.slot[i]), (size_t)96 * YU * 4);
    this->t_merge += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}


// ---- state handling: commit / rollback, taps

void inkling2_verify8::tap_rows(int n, float* dst, size_t stride) const {
    for (int t = 0; t < n; t++) {
        float* d = dst + (size_t)t * stride;
        for (int ti = 0; ti < 3; ti++) memcpy(d + (size_t)ti * D, &this->tapc[((size_t)ti * NB + t) * D], (size_t)D * 4);
        const u16* x = (const u16*)(this->io.data() + this->XZV + (size_t)t * D * 2);
        for (int c = 0; c < D; c++) d[(size_t)3 * D + c] = bf2f(x[c]);
    }
}

void inkling2_verify8::check_ring(double& dk, double& dv, double& rel) {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    dk = dv = rel = 0;
    const int p0 = this->p;
    for (int j = 0; j < inkling2_fused::NAPP; j++) {
        const auto I = inkling2_fused::info(j);
        int arg;
        size_t off, rs;
        this->F.region(I.slot, arg, off, rs);
        buffer<uint8_t>& bo = arg == 1 ? this->F.wt : this->F.gl[arg - 2];
        for (int g = 0; g < NKV; g++) {
            const size_t Rg = this->p4 ? off + (size_t)(g / 2) * rs + (size_t)(g & 1) * REC0 : off + (size_t)g * rs;
            bo.sync_range_from_device_exact(Rg + RING, 4096);
            for (int q = p0 + 4; q < p0 + NB; q++) {
                const float* sl = (const float*)(bo.data() + Rg + RING + (size_t)(q & 3) * 1024);
                const float* r = &this->kvraw[((size_t)j * NB + (q - p0)) * KVRAW];
                double sk = 0;
                for (int c = 0; c < DH; c++) {
                    dk = std::max(dk, (double)std::fabs(sl[c] - r[g * DH + c]));
                    dv = std::max(dv, (double)std::fabs(sl[DH + c] - r[VOFF + g * DH + c]));
                    sk = std::max(sk, (double)std::fabs(sl[c]));
                }
                rel = std::max(rel, sk);
            }
        }
    }
}

namespace {
inline uint64_t swa_key(int j, int g, int u) { return ((uint64_t)j << 40) | ((uint64_t)g << 32) | (uint32_t)u; }
}

// before the rows: the K / V rings (4 slots of 256 floats per head) and, once the window wraps, the records the rows overwrite
void inkling2_verify8::snapshot() {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    const int p0 = this->p;
    this->ring_snap.resize((size_t)inkling2_fused::NAPP * NKV * 4096);
    this->swa_snap.clear();
    for (int j = 0; j < inkling2_fused::NAPP; j++) {
        const auto I = inkling2_fused::info(j);
        int arg;
        size_t off, rs;
        this->F.region(I.slot, arg, off, rs);
        buffer<uint8_t>& bo = arg == 1 ? this->F.wt : this->F.gl[arg - 2];
        if (this->p4) {
            const size_t car = inkling2_tq4::P4_CARRIER_BYTES;
            for (int g = 0; g < NKV; g++) {
                const size_t Rg = off + (size_t)(g / 2) * rs + (size_t)(g & 1) * REC0;
                bo.sync_range_from_device_exact(Rg + RING, 4096);
                memcpy(&this->ring_snap[((size_t)j * NKV + g) * 4096], bo.data() + Rg + RING, 4096);
            }
            if (I.glob || p0 + NB <= SWA) continue;
            for (int col = 0; col < 4; col++)
                for (int i = 0; i < NB; i++) {
                    if (p0 + i < SWA) continue;
                    const int u = ((p0 + i) % SWA) / 16;
                    const uint64_t key = ((uint64_t)j << 40) | ((uint64_t)col << 32) | (uint32_t)u;
                    bool have = false;
                    for (const auto& e : this->swa_snap) have |= e.first == key;
                    if (have) continue;
                    const size_t at = off + (size_t)col * rs + 2 * REC0 + (size_t)u * car;
                    bo.sync_range_from_device_exact(at, car);
                    this->swa_snap.push_back({key, std::vector<uint8_t>(bo.data() + at, bo.data() + at + car)});
                }
            continue;
        }
        for (int g = 0; g < NKV; g++) {
            const size_t Rg = off + (size_t)g * rs;
            bo.sync_range_from_device_exact(Rg + RING, 4096);
            memcpy(&this->ring_snap[((size_t)j * NKV + g) * 4096], bo.data() + Rg + RING, 4096);
            if (I.glob || p0 + NB <= SWA) continue;
            for (int i = 0; i < NB; i++) {
                if (p0 + i < SWA) continue;
                const int u = ((p0 + i) % SWA) / KPU;
                bool have = false;
                for (const auto& e : this->swa_snap) have |= e.first == swa_key(j, g, u);
                if (have) continue;
                bo.sync_range_from_device_exact(Rg + REC0 + (size_t)u * UNIT, UNIT);
                this->swa_snap.push_back({swa_key(j, g, u), std::vector<uint8_t>(bo.data() + Rg + REC0 + (size_t)u * UNIT, bo.data() + Rg + REC0 + (size_t)(u + 1) * UNIT)});
            }
        }
    }
}

void inkling2_verify8::commit(int keep) {
#if defined(FLM_USE_HRX)
    std::lock_guard<std::recursive_mutex> stream_lock(hrx::stream_mu());
#endif

    keep = std::max(0, std::min(keep, NB));
    const int p0 = this->p;
    uint8_t* io_ = this->io.data();
    uint8_t* fio = this->F.io.data();
    for (int j = 0; j <= inkling2_fused::NAPP; j++) {
        size_t ca, cf = 0;
        if (j < inkling2_fused::NAPP) blk_bytes(j, ca, cf);
        else {
            const mix_cfg Zc = inkling2_fused::cfg_Z();
            ca = CB + RES + (size_t)Zc.nq * (1 + Zc.nn) * D * 4;
        }
        const size_t a = this->BA[j] + (size_t)keep * this->BSA[j];
        this->io.sync_range_from_device_exact(a, ca);
        memcpy(fio + this->F.BA[j], io_ + a, ca);
        this->F.io.sync_range_to_device_exact(this->F.BA[j], ca);
        if (cf) {
            const size_t f = this->BF[j] + (size_t)keep * this->BSF[j];
            this->io.sync_range_from_device_exact(f, cf);
            memcpy(fio + this->F.BF[j], io_ + f, cf);
            this->F.io.sync_range_to_device_exact(this->F.BF[j], cf);
        }
    }
    if (keep < NB && this->track && !this->kvraw.empty()) {
        for (int j = 0; j < inkling2_fused::NAPP; j++) {
            const auto I = inkling2_fused::info(j);
            int arg;
            size_t off, rs;
            this->F.region(I.slot, arg, off, rs);
            buffer<uint8_t>& bo = arg == 1 ? this->F.wt : this->F.gl[arg - 2];
            if (this->p4) {
                const size_t car = inkling2_tq4::P4_CARRIER_BYTES;
                // raw conv ring slots overwritten by rejected rows
                for (int g = 0; g < NKV; g++) {
                    const size_t Rg = off + (size_t)(g / 2) * rs + (size_t)(g & 1) * REC0;
                    for (int q = p0 + keep - 3; q < p0 + keep; q++) {
                        if (q + 4 > p0 + NB - 1 || q < p0 - 4) continue;
                        float slot[256];
                        if (q >= p0) {
                            const float* r = &this->kvraw[((size_t)j * NB + (q - p0)) * KVRAW];
                            memcpy(slot, r + (size_t)g * DH, DH * 4);
                            memcpy(slot + DH, r + VOFF + (size_t)g * DH, DH * 4);
                        } else {
                            memcpy(slot, &this->ring_snap[((size_t)j * NKV + g) * 4096 + (size_t)(q & 3) * 1024], 1024);
                        }
                        memcpy(bo.data() + Rg + RING + (size_t)(q & 3) * 1024, slot, 1024);
                        bo.sync_range_to_device_exact(Rg + RING + (size_t)(q & 3) * 1024, 1024);
                    }
                }
                // plane4 SWA carrier rows: restore only rejected rows, keeping accepted rows intact
                if (I.glob || p0 + NB <= SWA) continue;
                for (int col = 0; col < 4; col++) {
                    bool done[SWA / 16] = {};
                    for (int i = keep; i < NB; i++) {
                        if (p0 + i < SWA) continue;
                        const int r = (p0 + i) % SWA, u = r / 16, slot = r % 16;
                        if (done[u]) continue;
                        done[u] = true;
                        const uint64_t key = ((uint64_t)j << 40) | ((uint64_t)col << 32) | (uint32_t)u;
                        const std::vector<uint8_t>* old = nullptr;
                        for (const auto& e : this->swa_snap) if (e.first == key) old = &e.second;
                        if (!old) continue;
                        const size_t at = off + (size_t)col * rs + 2 * REC0 + (size_t)u * car;
                        bo.sync_range_from_device_exact(at, car);
                        uint8_t* d = bo.data() + at;
                        for (int row = 0; row < NB; row++) {
                            const int p = p0 + row;
                            if (p < SWA || row < keep) continue;
                            if (((p % SWA) / 16) != u) continue;
                            const int sl = (p % SWA) % 16;
                            // K and V code rows (both heads), then both heads' rms words
                            memcpy(d + (size_t)sl * 128, old->data() + (size_t)sl * 128, 128);
                            memcpy(d + inkling2_tq4::P4_CHUNK_BYTES + (size_t)sl * 128,
                                   old->data() + inkling2_tq4::P4_CHUNK_BYTES + (size_t)sl * 128, 128);
                            for (int hi = 0; hi < 2; hi++) {
                                memcpy(d + 2048 + (size_t)hi * 64 + (size_t)sl * 4,
                                       old->data() + 2048 + (size_t)hi * 64 + (size_t)sl * 4, 4);
                                memcpy(d + inkling2_tq4::P4_CHUNK_BYTES + 2048 + (size_t)hi * 64 + (size_t)sl * 4,
                                       old->data() + inkling2_tq4::P4_CHUNK_BYTES + 2048 + (size_t)hi * 64 + (size_t)sl * 4, 4);
                            }
                        }
                        bo.sync_range_to_device_exact(at, car);
                    }
                }
                continue;
            }
            for (int g = 0; g < NKV; g++) {
                const size_t Rg = off + (size_t)g * rs;
                // ring slots of the positions the next token reads that a rejected row overwrote
                for (int q = p0 + keep - 3; q < p0 + keep; q++) {
                    if (q + 4 > p0 + NB - 1 || q < p0 - 4) continue;
                    float slot[256];
                    if (q >= p0) {
                        const float* r = &this->kvraw[((size_t)j * NB + (q - p0)) * KVRAW];
                        memcpy(slot, r + (size_t)g * DH, DH * 4);
                        memcpy(slot + DH, r + VOFF + (size_t)g * DH, DH * 4);
                    } else {
                        memcpy(slot, &this->ring_snap[((size_t)j * NKV + g) * 4096 + (size_t)(q & 3) * 1024], 1024);
                    }
                    memcpy(bo.data() + Rg + RING + (size_t)(q & 3) * 1024, slot, 1024);
                    bo.sync_range_to_device_exact(Rg + RING + (size_t)(q & 3) * 1024, 1024);
                }
                // sliding-window records of the rejected rows: back to what they overwrote
                if (I.glob || p0 + NB <= SWA) continue;
                for (int i = keep; i < NB; i++) {
                    if (p0 + i < SWA) continue;
                    const int r = (p0 + i) % SWA, u = r / KPU;
                    const std::vector<uint8_t>* old = nullptr;
                    for (const auto& e : this->swa_snap) if (e.first == swa_key(j, g, u)) old = &e.second;
                    if (!old) continue;
                    const size_t U = Rg + REC0 + (size_t)u * UNIT;
                    bo.sync_range_from_device_exact(U, UNIT);
                    uint8_t* d = bo.data() + U;
                    for (int c8 = 0; c8 < 16; c8++) memcpy(d + c8 * 128 + (r % KPU) * 16, old->data() + c8 * 128 + (r % KPU) * 16, 16);
                    memcpy(d + 2048 + (r % KPU) * 256, old->data() + 2048 + (r % KPU) * 256, 256);
                    bo.sync_range_to_device_exact(U, UNIT);
                }
            }
        }
    }
    this->F.pos = p0 + keep;
    this->mirror_ok = true;
}
