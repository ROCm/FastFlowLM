// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "cohere_asr_chain.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <fstream>
#include <future>
#include <list>
#include <map>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "cohere_asr_launch.hpp"
#include "../audio/cohere_asr_common.hpp"   // safetensors_file, bf16 helpers, threads()

#if !defined(FLM_USE_HRX)
#include "cohere_asr_gemm_bf16_seq.hpp"
#include "cohere_asr_rowops_seq.hpp"
#include "cohere_asr_attn_seq.hpp"
#include "cohere_asr_subsample_seq.hpp"
#include "cohere_asr_bnorm_seq.hpp"
#include "cohere_asr_melfe_seq.hpp"
#include "cohere_asr_gemm_seq.hpp"         // encode_block: the gemm's bfp16 values of the STFT weights
#include "../audio/cohere_asr_mel.hpp"     // the window, the filterbank, the dither noise
#include "cohere_asr_dec_chain.hpp"         // RING: the decoder's cross caches, its k_norm calls

namespace {
namespace rowops = cohere_asr_rowops;
namespace attn = cohere_asr_attn;
namespace subs = cohere_asr_subsample;
namespace bn = cohere_asr_bnorm;
namespace mf = cohere_asr_melfe;
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

constexpr int D = 768, FF = 2304;
// device buffers (bf16), row pitches in elements
constexpr uint32_t RES_PITCH = 2048;   // res: [x 768 | pad | xn or t at XN]: the residual stream, the normed row or a branch output
constexpr uint32_t BIG_PITCH = 5120;   // big: a product's wide output (gate | up, q | k | v, the conv module's a | b)
constexpr uint32_t H_PITCH = 2304, QK_PITCH = 2048, O_PITCH = 1024;
constexpr uint32_t XN = 1024;
// one plan at a time, the idle one freed before the next is made (~30 ms): a plan's ~1800 runs each hold an instruction
// buffer, and on Linux a context's share its 64 MB device heap. PLAN_AHEAD: prepare() makes the next chunk's plan on a
// thread while this one runs (off: get() makes it under the array lock, no runs made or freed beside a running pass)
constexpr size_t MAX_PLANS = 1;
constexpr bool PLAN_AHEAD = false;
constexpr uint32_t ROUND = 256;   // a product's rows per round
// encode(): the subsampler (C channels), the alignment heads, the decoder's cross-attention
constexpr uint32_t C = 256, MELS = 128, FQ = MELS / 8;   // [T][FQ][C] before the subsampler's Linear
constexpr uint32_t MEL_PAD = 2;                          // zero feature rows before the first: the k = 5 im2col reads t - 2
constexpr uint32_t BH = 256, SUB = 8;                    // the boundary head's channels, frames per token
constexpr uint32_t DEC_D = 1024, DEC_LAYERS = 4, DEC_HD = 128, DEC_HEADS = DEC_D / DEC_HD;
constexpr int CTC_BLOCK = 8, BOUNDARY_BLOCK = 18;        // cohere_asr_align_heads' timestamp_block, boundary_block
constexpr uint32_t half(uint32_t n) { return (n + 1) / 2; }
constexpr uint32_t rounds(uint32_t rows) { return (rows + ROUND - 1) / ROUND; }
constexpr uint32_t MAX_S = cohere_asr_chain::MAX_FRAMES / 4;   // the stem's output rows of [32][C]
constexpr size_t MAX_BH = (size_t)cohere_asr_chain::MAX_FRAMES * BH;
// the boundary head's blocks on the NPU (bnorm app): x' and the pw output t side by side as [x | t] rows of 2 BH in one of
// two X buffers (a block reads one, writes the other), the norm's output for the dilated conv in phases (bn::call_t)
constexpr uint32_t BND_BLOCKS = 4, BND_DIL[BND_BLOCKS] = {1, 2, 4, 8}, BND_PAD = 2;   // zero rows before each phase
constexpr uint32_t X2_ROWS = cohere_asr_chain::MAX_FRAMES + 2 * ROUND;              // rows of an X buffer (whole rounds)
constexpr uint32_t bnd_phase_rows(uint32_t d) { return BND_PAD + (cohere_asr_chain::MAX_FRAMES + 2 * bn::BLK) / d; }
constexpr size_t bnd_xn_elems(uint32_t d) { return ((size_t)d * bnd_phase_rows(d) + ROUND + 8) * BH; }   // + the last round's reads
constexpr size_t bnd_xn_offset(int b) {   // bnd_h: [X 0 | X 1 | xn of block 0 | ... | xn of block 3]
    size_t o = (size_t)2 * X2_ROWS * 2 * BH;
    for (int i = 0; i < b; i++) o += bnd_xn_elems(BND_DIL[i]);
    return o;
}

// the feature extractor in the pass (melfe app): samples and noise (fp32) after a zero block; the samples' bf16 pairs after
// YPAD zero samples (the STFT's row t starts at sample 160 t - 200); the spectrum [rows][1024] bf16; the log-mel [rows][128]
// fp32, then the columns' sums
constexpr uint32_t MAX_SAMPLES = cohere_asr_chain::MAX_FRAMES * mf::HOP + mf::HOP - 1;
constexpr uint32_t MAX_PRE_BLOCKS = (MAX_SAMPLES + mf::L - 1) / mf::L;
constexpr uint32_t YPAD = 256;
static_assert(YPAD >= mf::N_FFT / 2 - mf::STFT_OFF);
constexpr size_t LM_SUMS = (size_t)cohere_asr_chain::MAX_FRAMES * mf::MELS;

/// Where every core of an app has its RTP buffer in the shipped package, as FLM_Xclbin/cohere_asr/encoder_switches builds
/// it (its rtp_addresses.txt, locked in FLM_Xclbin/rtp_addresses.lock.txt; the dec app is dec_one, gemm_bf16 and dec_rows
/// side by side, a line per kernel). A kernel change that moves one fails CI's RTP check until this table moves with it.
const std::map<std::string, int>& package_rtp() {
    static const std::map<std::string, int> m = {
        {"attn", 60672}, {"bnorm", 24576}, {"dec.rtp", 64000}, {"dec.rtp_dec_rows", 21504},
        {"gemm", 64000}, {"melfe", 45056}, {"rowops", 35456},  {"sub", 57728},
    };
    return m;
}

/// "app address" lines of the .rtp file beside the switches (encoder_switches/build.sh writes it: a package built with
/// other apps), else package_rtp()
std::map<std::string, int> read_rtp(const std::string& switches) {
    std::string path = switches;
    if (const size_t dot = path.rfind(".switches"); dot != std::string::npos && dot + 9 == path.size()) path.resize(dot);
    path += ".rtp";
    std::ifstream f(path);
    if (!f) return package_rtp();
    std::map<std::string, int> m;
    std::string app;
    int addr;
    while (f >> app >> addr) m[app] = addr;
    return m;
}
}  // namespace

struct cohere_asr_chain::Impl {
    npu_app_manager* mgr;
    cohere_asr_gemm_npu& gemm;
    std::mutex own_mu;
    std::mutex& mu;
    cohere_asr_launch::switches sw;
    int layers = 0;
    timing t;
    int rowops_rtp = 0, attn_rtp = 0, sub_rtp = 0, bnorm_rtp = -1, melfe_rtp = -1;
    std::map<std::string, int> rtps;   // the .rtp file: every app of the package

    struct layer_t {
        int gu[2], down[2], qkv, o, pw1, pw2;   // the gemm's weight ids
        buffer<u16> n_ff1, n_att, n_conv, n_ff2, w_conv;
        std::vector<uint16_t> q_norm, k_norm;
    };
    std::vector<layer_t> lw;
    buffer<u16> res, big, hbuf, qk, obuf, none;

    // encode(): weights (gemm ids, parameter blocks) and buffers
    bool front = false, heads = false, cross = false;   // what the checkpoint and the package allow
    int sub_pw[2] = {-1, -1}, sub_out = -1, ctc = -1, enc_q = -1, mel_proj = -1, bridge = -1, dec_k = -1, dec_v = -1;
    int dec_kv[DEC_LAYERS] = {-1, -1, -1, -1};   // RING: layer l's [k_proj; v_proj], rows [K | V] into the decoder's caches
    int classes = 0, ctc_n = 0;                // the timestamp head's classes, padded to 128
    buffer<u16> w_stem, w_dw, n_final;
    std::vector<float> ck_norm;                // [DEC_LAYERS][DEC_HD]
    buffer<u16> mel, s1, p1, d2, p2;           // features, stem out, pw1 out, dw out, pw2 out (SiLU in place)
    buffer<u16> ctc_y, bq, bx, br, kc, vc;     // logits, [Q | Y], [x0 | junk], bridge out, cross keys, values
    // the boundary head's blocks and classifier (bnorm app): weight ids, the norms' parameter blocks, buffers
    bool bnd = false;
    int bnd_conv[BND_BLOCKS] = {}, bnd_pw[BND_BLOCKS] = {}, bnd_out = -1;
    buffer<u16> bnd_w, bnd_h, bnd_y, bnd_l;    // norm blocks, [X 0 | X 1 | xn], conv out, logits [rows][128]
    // encode_pcm(): the feature extractor (melfe app, the STFT product's weight id)
    bool pcm = false;
    int stft = -1;
    buffer<float> pcm_x, lm;                   // samples, log-mel + sums
    buffer<u16> ys, spec;                      // the samples' (hi, lo) pairs, the spectrum
    buffer<int32_t> fb;                        // the filterbank block
    // RING (encode_pcm_to): the decoder whose cross caches the passes write, this chain's logits slots
    cohere_asr_dec_chain* dec = nullptr;
    int ring = 0;
    size_t ctc_slot = 0, bnd_slot = 0;         // elements of a slot of ring_ctc ([groups][256 R][128]), ring_bnd ([rows][128])
    buffer<u16> ring_ctc, ring_bnd;

    /// the calls and windows of one (frames, n, first, last, cut points, what)
    struct plan {
        std::unique_ptr<npu_app> g_gu, g_down, g_qkv, g_o, g_pw1;
        std::unique_ptr<npu_app> r_res_half, r_res_one, r_norm, r_swiglu, r_qknorm, r_conv, a_attn;
        std::vector<std::unique_ptr<npu_app>> more;   // encode()'s other calls
        std::vector<buffer<u16>> w_qk;     // the QK norm's blocks (weights and RoPE tables) of blocks first..last
        std::vector<flm_rt::runlist> lists;   // the windows
        std::vector<int> ends;             // the block each window ends with
        buffer<float> noise;               // encode_pcm(): the dither noise of its samples
        // RING: the calls that write into a ring slot, between and after the windows (timed: [window 0, ctc, window 1,
        // tail], else [window 0, tail]), their runs per slot; the app the array holds before ctc / tail
        npu_app *ring_ctc = nullptr, *ring_bout = nullptr, *ring_kv = nullptr;
        std::string cut_app, tail_app;
        struct slot_lists {
            flm_rt::runlist ctc, tail;
            bool made = false;
        };
        std::map<int, slot_lists> slots;
    };
    // frames (0: run()), n, first, last, cut points, what, samples (encode_pcm(); 0: encode() from features)
    using key_t = std::tuple<int, int, int, int, std::vector<int>, int, int>;
    using plan_ptr = std::shared_ptr<plan>;
    std::mutex plan_mu;                                // plans, building, workers
    std::list<std::pair<key_t, plan_ptr>> plans;       // most recently used first
    std::map<key_t, std::shared_future<plan_ptr>> building;   // prepare()'s plans being made
    struct worker {
        std::thread th;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::vector<worker> workers;

    Impl(npu_app_manager* m, cohere_asr_gemm_npu& g, std::mutex* lock) : mgr(m), gemm(g), mu(lock ? *lock : own_mu) {}

    buffer<u16> zeros(size_t elems) {
        buffer<u16> b = mgr->create_bo_buffer<u16>(elems);
        std::memset(b.data(), 0, elems * 2);
        b.sync_to_device();
        return b;
    }

    static gemm_bf16::call_t gemm_call(uint32_t R, uint32_t N, uint32_t K, uint32_t ldy, size_t y_elems, uint32_t ldx, size_t x_elems) {
        gemm_bf16::call_t c{R, K / 128, (N + 1023) / 1024, N, ldx, ldy};
        c.exact_a = true;
        c.x_elems = x_elems;
        c.y_elems = y_elems;
        return c;
    }
    std::unique_ptr<npu_app> gemm_app(const gemm_bf16::call_t& c) {
        auto app = std::make_unique<npu_app>(mgr->create_app());
        gemm_bf16::gen_gemm(app->seq(), c);
        return app;
    }
    std::unique_ptr<npu_app> gemm_app(uint32_t R, uint32_t N, uint32_t K, uint32_t ldy, size_t y_elems, uint32_t ldx, size_t x_elems) {
        return gemm_app(gemm_call(R, N, K, ldy, y_elems, ldx, x_elems));
    }
    std::unique_ptr<npu_app> rowops_app(int n, rowops::call_t c) {
        auto app = std::make_unique<npu_app>(mgr->create_app());
        c.n = (uint32_t)n;
        c.rtp_address = rowops_rtp;
        rowops::gen_seq(app->seq(), c);
        return app;
    }
    std::unique_ptr<npu_app> sub_app(subs::call_t c) {
        auto app = std::make_unique<npu_app>(mgr->create_app());
        c.rtp_address = sub_rtp;
        subs::gen_seq(app->seq(), c);
        return app;
    }
    std::unique_ptr<npu_app> bnorm_app(bn::call_t c) {
        auto app = std::make_unique<npu_app>(mgr->create_app());
        c.rtp_address = bnorm_rtp;
        bn::gen_seq(app->seq(), c);
        return app;
    }
    std::unique_ptr<npu_app> melfe_app(mf::call_t c) {
        auto app = std::make_unique<npu_app>(mgr->create_app());
        c.rtp_address = melfe_rtp;
        mf::gen_seq(app->seq(), c);
        return app;
    }
    void load_front(const std::string& safetensors);   // encode()'s weights and buffers

    plan_ptr get(const key_t& k);
    void prepare(const key_t& k);
    void keep_plan(const key_t& k, const plan_ptr& p);   // under plan_mu
    std::unique_ptr<plan> make(const key_t& k);
    ~Impl() {
        for (worker& w : workers)
            if (w.th.joinable()) w.th.join();
    }
};

std::unique_ptr<cohere_asr_chain::Impl::plan> cohere_asr_chain::Impl::make(const key_t& key) {
    const auto& [frames, n, first, last, cuts, what, samples] = key;
    auto P = std::make_unique<plan>();
    const auto tm0 = clk::now();
    const uint32_t R = rounds((uint32_t)n);
    // products (dense y: the array columns past N idle); x is the normed row (res at XN) or a gate's / the attention's output
    P->g_gu = gemm_app(R, 2 * FF, D, BIG_PITCH, 0, RES_PITCH, XN);
    P->g_down = gemm_app(R, D, FF, RES_PITCH, XN, H_PITCH, 0);
    P->g_qkv = gemm_app(R, 3 * D, D, BIG_PITCH, 0, RES_PITCH, XN);
    P->g_o = gemm_app(R, D, D, RES_PITCH, XN, O_PITCH, 0);   // also pointwise_conv2
    P->g_pw1 = gemm_app(R, 2 * D, D, BIG_PITCH, 0, RES_PITCH, XN);

    rowops::call_t rc;
    rc.mode = rowops::RESNORM;   // res -> res in place: x' over x, the normed row over the branch output
    rc.in_pitch = rc.out_pitch = RES_PITCH;
    rc.a_offset = rc.y_offset = 0;
    rc.b_offset = rc.y2_offset = XN;
    rc.s = 0.5f;
    P->r_res_half = rowops_app(n, rc);
    rc.s = 1.0f;
    P->r_res_one = rowops_app(n, rc);
    rc.has_branch = false;       // the first block's first norm: x stays, the normed row goes to XN
    rc.emit_x = false;
    rc.y_offset = XN;
    rc.y2_offset = XN + 2;
    P->r_norm = rowops_app(n, rc);
    rc = rowops::call_t();
    rc.mode = rowops::GATE;      // big [gate | up] -> h
    rc.gate = rowops::SWIGLU;
    rc.chunks = 3;
    rc.in_pitch = BIG_PITCH, rc.a_offset = 0, rc.b_offset = FF;
    rc.out_pitch = H_PITCH, rc.y_offset = 0, rc.y2_offset = 2;
    P->r_swiglu = rowops_app(n, rc);
    rc = rowops::call_t();
    rc.mode = rowops::QKNORM;    // big [q | k | v] -> qk [q' | k']
    rc.w_per_column = true;
    rc.in_pitch = BIG_PITCH, rc.a_offset = 0, rc.b_offset = D;
    rc.out_pitch = QK_PITCH, rc.y_offset = 0, rc.y2_offset = 1024;
    P->r_qknorm = rowops_app(n, rc);
    rc = rowops::call_t();
    rc.mode = rowops::CONV;      // big [a | b] -> o
    rc.in_pitch = BIG_PITCH, rc.a_offset = 0, rc.b_offset = D;
    rc.out_pitch = O_PITCH, rc.y_offset = 0, rc.y2_offset = 2;
    P->r_conv = rowops_app(n, rc);
    P->a_attn = std::make_unique<npu_app>(mgr->create_app());
    {
        attn::call_t c;   // q, k from qk, v from big, o to obuf
        c.n = (uint32_t)n;
        c.rtp_address = attn_rtp;
        c.q = {QK_PITCH, 0};
        c.k = {QK_PITCH, 1024};
        c.v = {BIG_PITCH, 2 * D};
        c.o = {O_PITCH, 0};
        attn::gen_attn_seq(P->a_attn->seq(), c);
    }
    const double t_seq = since(tm0);
    for (int l = first; l <= last; l++) {
        buffer<u16> b = mgr->create_bo_buffer<u16>((size_t)8 * rowops::W_SLOTS);
        std::memset(b.data(), 0, b.size() * 2);
        rowops::pack_qknorm(b.data(), (uint32_t)n, lw[l].q_norm.data(), lw[l].k_norm.data(), cohere_asr_cpu::f2bf);
        b.sync_to_device();
        P->w_qk.push_back(std::move(b));
    }

    const double t_qk = since(tm0);
    // the windows: [cold_<app>, call, (switch,) call, ...], a new one after each cut
    std::string cur;
    auto open = [&] {
        P->lists.push_back(mgr->create_runlist());
        cur.clear();
    };
    auto add = [&](const char* app, flm_rt::run r) {
        flm_rt::runlist& rl = P->lists.back();
        if (cur.empty()) rl.add(sw.make_run(std::string("cold_") + app));
        else if (cur != app) rl.add(sw.make_run(cur + "_then_" + app));
        cur = app;
        rl.add(r);
    };
    auto W = [&](int id) -> buffer<u8>& { return gemm.weight_buffer(id); };
    auto own = [&](std::unique_ptr<npu_app> a) -> npu_app& {
        P->more.push_back(std::move(a));
        return *P->more.back();
    };
    open();
    const bool timed = frames > 0 && (what & TIMED), dec = frames > 0 && (what & CROSS);
    const bool ring = frames > 0 && (what & RING);
    if (ring && (!dec || (timed && !bnd))) throw std::runtime_error("cohere_asr_chain: RING passes write the cross keys / values (and the NPU boundary head's logits)");
    const uint32_t F = (uint32_t)frames, RF = rounds(F);
    std::unique_ptr<npu_app> g_ctc, g_encq, r_bsum;
    if (frames > 0) {
        // the subsampler: STEM (conv.0, SiLU, conv.2) -> pw conv.3 -> DW (SiLU, conv.5) -> pw conv.6 -> SiLU -> Linear
        const uint32_t S = half(half(F)), T = half(S), R1 = rounds(32 * S), R2 = rounds(FQ * T);
        subs::call_t sc;
        sc.mode = subs::STEM;
        sc.H = F;
        sc.in_offset = MEL_PAD * MELS;
        if (samples > 0) {   // the features: melfe PRE, the STFT product over overlapping rows of the pairs, LOGMEL, NORM
            const uint32_t ns = (uint32_t)samples, B = mf::pre_blocks(ns);
            P->noise = mgr->create_bo_buffer<float>((size_t)(B + 1) * mf::L);
            std::memset(P->noise.data(), 0, sizeof(float) * P->noise.size());
            const std::vector<float> nz = cohere_asr_mel::noise(ns);
            std::memcpy(P->noise.data() + mf::L, nz.data(), sizeof(float) * ns);
            P->noise.sync_to_device();
            mf::call_t c;
            c.mode = mf::MODE_PRE;
            c.n = ns;
            c.s_offset = mf::L;
            c.y_offset = 2 * YPAD;
            add("melfe", own(melfe_app(c)).create_run(ys, pcm_x, P->noise));
            gemm_bf16::call_t g = gemm_call(RF, mf::SPEC_N, 2 * mf::STFT_K, mf::SPEC_N, 0, 2 * mf::HOP, 2 * (YPAD - (mf::N_FFT / 2 - mf::STFT_OFF)));
            g.x_overlap = true;
            add("gemm", own(gemm_app(g)).create_run(spec, ys, W(stft)));
            c = mf::call_t();
            c.mode = mf::MODE_LOGMEL;
            c.T = F;
            c.sums_offset = LM_SUMS;
            add("melfe", own(melfe_app(c)).create_run(lm, spec, fb));
            c.mode = mf::MODE_NORM;
            c.f_offset = MEL_PAD * MELS;
            add("melfe", own(melfe_app(c)).create_run(mel, lm, lm));
        }
        add("sub", own(sub_app(sc)).create_run(s1, mel, w_stem));
        if (timed) {   // the boundary head's Conv1d k = 5 over the features: its im2col rows overlap, 128 apart
            gemm_bf16::call_t c = gemm_call(RF, BH, 5 * MELS, BH, MAX_BH, MELS, 0);   // Y after Q in bq
            c.x_overlap = true;
            add("gemm", own(gemm_app(c)).create_run(bq, mel, W(mel_proj)));
        }
        for (uint32_t r0 = 0; r0 < R1; r0 += gemm_bf16::MAX_ROUNDS) {
            const size_t e = (size_t)r0 * ROUND * C;
            add("gemm", own(gemm_app(std::min(gemm_bf16::MAX_ROUNDS, R1 - r0), C, C, C, e, C, e)).create_run(p1, s1, W(sub_pw[0])));
        }
        sc.mode = subs::DW;
        sc.H = S;
        sc.in_offset = 0;
        add("sub", own(sub_app(sc)).create_run(d2, p1, w_dw));
        for (uint32_t r0 = 0; r0 < R2; r0 += gemm_bf16::MAX_ROUNDS) {
            const size_t e = (size_t)r0 * ROUND * C;
            add("gemm", own(gemm_app(std::min(gemm_bf16::MAX_ROUNDS, R2 - r0), C, C, C, e, C, e)).create_run(p2, d2, W(sub_pw[1])));
        }
        rc = rowops::call_t();   // SiLU in place on [T][FQ][C] as rows of 768
        rc.mode = rowops::GATE;
        rc.gate = rowops::SILU;
        rc.in_pitch = rc.out_pitch = D;
        rc.a_offset = rc.y_offset = 0;
        rc.b_offset = rc.y2_offset = 2;
        add("rowops", own(rowops_app((int)((T * FQ * C + D - 1) / D), rc)).create_run(p2, p2, none));
        // the Linear reads [FQ][C] as one row of 4096 (its weight's columns permuted at load): y to res's x columns
        add("gemm", own(gemm_app(R, D, FQ * C, RES_PITCH, 0, FQ * C, 0)).create_run(res, p2, W(sub_out)));
        if (what & SUB) {
            P->ends.push_back(-1);
            return P;
        }
        if (timed) {
            g_ctc = [&] {   // logits of the 128-column group g at ctc_y + g (256 R) 128, [R 256][128]
                gemm_bf16::call_t c = gemm_call(R, (uint32_t)ctc_n, D, 128, 0, RES_PITCH, 0);
                c.y_group = (size_t)R * ROUND * 128;
                return gemm_app(c);
            }();
            // enc_proj + the frame embedding: token r's 8 frames as one row of 8 x 256, [8 R 256][256] from bq
            g_encq = gemm_app(R, SUB * BH, D, SUB * BH, 0, RES_PITCH, 0);
            if (!bnd) {   // the host runs the boundary head's blocks: it gets their input
                rc = rowops::call_t();   // x0 = Q + Y on rows of 768 (3 frames), to bx; the norm of the row to bx's second half
                rc.mode = rowops::RESNORM;
                rc.s = 1.0f;
                rc.in_pitch = rc.out_pitch = D;
                rc.a_offset = 0, rc.b_offset = (uint32_t)MAX_BH;
                rc.y_offset = 0, rc.y2_offset = (uint32_t)MAX_BH;
                r_bsum = rowops_app((int)((F * BH + D - 1) / D), rc);
            }
        }
    }
    add("rowops", P->r_norm->create_run(res, res, lw[first].n_ff1));
    for (int l = first; l <= last; l++) {
        layer_t& L = lw[l];
        buffer<u16>& wqk = P->w_qk[l - first];
        for (int j = 0; j < 2; j++) {
            if (j == 1) {   // attention, conv module
                add("gemm", P->g_qkv->create_run(big, res, W(L.qkv)));
                add("rowops", P->r_qknorm->create_run(qk, big, wqk));
                add("attn", P->a_attn->create_run(obuf, qk, qk, big));
                add("gemm", P->g_o->create_run(res, obuf, W(L.o)));
                add("rowops", P->r_res_one->create_run(res, res, L.n_conv));
                add("gemm", P->g_pw1->create_run(big, res, W(L.pw1)));
                add("rowops", P->r_conv->create_run(obuf, big, L.w_conv));
                add("gemm", P->g_o->create_run(res, obuf, W(L.pw2)));
                add("rowops", P->r_res_one->create_run(res, res, L.n_ff2));
            }
            // the heads read this block's output after its last call, before the next block's first product (no switch)
            if (j == 0 && l > first && timed && l - 1 == CTC_BLOCK) {
                if (ring) {   // the window ends; the slot's ctc call, then the next window from the gemm on the array
                    P->ring_ctc = g_ctc.get();
                    P->cut_app = cur;
                    P->ends.push_back(CTC_BLOCK);
                    open();
                    cur = "gemm";
                } else {
                    add("gemm", g_ctc->create_run(ctc_y, res, W(ctc)));
                }
            }
            if (j == 0 && l > first && timed && l - 1 == BOUNDARY_BLOCK) add("gemm", g_encq->create_run(bq, res, W(enc_q)));
            add("gemm", P->g_gu->create_run(big, res, W(L.gu[j])));
            if (j == 0 && l > first && r_bsum && l - 1 == BOUNDARY_BLOCK) add("rowops", r_bsum->create_run(bx, bq, lw[0].n_ff1));
            add("rowops", P->r_swiglu->create_run(hbuf, big, none));
            add("gemm", P->g_down->create_run(res, hbuf, W(L.down[j])));
            // x 0.5 residual, then the next norm: the attention's, the next block's first, or (the last block) the final norm
            buffer<u16>& nw = j == 0 ? L.n_att : (l < last ? lw[l + 1].n_ff1 : (front ? n_final : L.n_ff1));
            add("rowops", P->r_res_half->create_run(res, res, nw));
        }
        if (l < last && std::count(cuts.begin(), cuts.end(), l)) {
            P->ends.push_back(l);
            open();
        }
    }
    P->ends.push_back(last);
    if (timed && last <= std::max(CTC_BLOCK, BOUNDARY_BLOCK))
        throw std::runtime_error("cohere_asr_chain: the heads need blocks past " + std::to_string(BOUNDARY_BLOCK));
    if ((timed || dec) && (!front || last != layers - 1 || first != 0))
        throw std::runtime_error("cohere_asr_chain: encode() runs the whole encoder");
    if (timed && bnd) {
        // the boundary head's 4 blocks: x' = x + t (block 0: Q + Y from bq) and its GroupNorm (bnorm), the dilated Conv1d as d
        // products over the norm's phases (GELU; frame d u + r of phase r to row d u + r of bnd_y), the pointwise conv into the
        // X buffer's t; then the classifier on [x | t] with [W | W] (out = W (x + t) + b, the last residual unrounded)
        for (uint32_t b = 0; b < BND_BLOCKS; b++) {
            const uint32_t d = BND_DIL[b], PR = bnd_phase_rows(d);
            const size_t xo = (size_t)(b % 2) * X2_ROWS * 2 * BH, xi = (size_t)((b + 1) % 2) * X2_ROWS * 2 * BH;
            const size_t no = bnd_xn_offset((int)b);
            bn::call_t c;
            c.F = F;
            c.eps = 1e-5f;
            if (b == 0) c.a_offset = 0, c.a_pitch = BH, c.b_offset = (uint32_t)MAX_BH, c.b_pitch = BH;
            else c.a_offset = (uint32_t)xi, c.a_pitch = 2 * BH, c.b_offset = (uint32_t)(xi + BH), c.b_pitch = 2 * BH;
            c.x_offset = (uint32_t)xo, c.x_pitch = 2 * BH;
            c.n_offset = (uint32_t)(no + (size_t)BND_PAD * BH);
            c.phases = d, c.phase_pitch = PR;
            c.zero_blocks = 2;
            c.w_offset = b * bn::W_SLOTS;
            add("bnorm", own(bnorm_app(c)).create_run(bnd_h, b == 0 ? bq : bnd_h, b == 0 ? bq : bnd_h, bnd_w));
            const uint32_t Rd = rounds((F + d - 1) / d);
            for (uint32_t r = 0; r < d; r++) {   // output row u of phase r reads phase rows u .. u + 4: 5 frames d apart
                gemm_bf16::call_t g = gemm_call(Rd, BH, 5 * BH, d * BH, (size_t)r * BH, BH, no + (size_t)r * PR * BH);
                g.x_overlap = true;
                g.act = 1;
                add("gemm", own(gemm_app(g)).create_run(bnd_y, bnd_h, W(bnd_conv[b])));
            }
            add("gemm", own(gemm_app(RF, BH, BH, 2 * BH, xo + BH, BH, 0)).create_run(bnd_h, bnd_y, W(bnd_pw[b])));
        }
        npu_app& bout = own(gemm_app(RF, 128, 2 * BH, 128, 0, 2 * BH, (size_t)((BND_BLOCKS - 1) % 2) * X2_ROWS * 2 * BH));
        if (ring) P->ring_bout = &bout;
        else add("gemm", bout.create_run(bnd_l, bnd_h, W(bnd_out)));
    }
    if (dec) {   // the decoder's cross-attention: bridge, then the 4 layers' keys and values, head h of layer l at (8 l + h) 256 R 128
        add("gemm", own(gemm_app(R, DEC_D, D, DEC_D, 0, RES_PITCH, XN)).create_run(br, res, W(bridge)));
        if (ring) {   // per layer rows [K | V] into the slot of the decoder's cache (the tail's runs)
            P->ring_kv = &own(gemm_app(R, 2 * DEC_D, DEC_D, 2 * DEC_D, 0, DEC_D, 0));
        } else {
            for (int kv = 0; kv < 2; kv++) {
                gemm_bf16::call_t c = gemm_call(R, DEC_LAYERS * DEC_D, DEC_D, DEC_HD, 0, DEC_D, 0);
                c.y_group = (size_t)R * ROUND * DEC_HD;
                add("gemm", own(gemm_app(c)).create_run(kv ? vc : kc, br, W(kv ? dec_v : dec_k)));
            }
        }
    }
    if (ring) P->tail_app = cur;
    if (g_ctc) P->more.push_back(std::move(g_ctc));
    if (g_encq) P->more.push_back(std::move(g_encq));
    if (r_bsum) P->more.push_back(std::move(r_bsum));
    if (std::getenv("COHERE_ASR_ENC_PROF"))
        std::fprintf(stderr, "[chain] plan frames=%d n=%d: sequences %.0f ms, qk tables %.0f ms, runs %.0f ms\n", frames, n, t_seq * 1e3,
                     (t_qk - t_seq) * 1e3, (since(tm0) - t_qk) * 1e3);
    return P;
}

void cohere_asr_chain::Impl::keep_plan(const key_t& k, const plan_ptr& p) {
    plans.emplace_front(k, p);
    while (plans.size() > MAX_PLANS) plans.pop_back();   // a plan in use stays alive through its shared_ptr
}

/// the plan of k: kept, being made by prepare() (waited for), or made here
cohere_asr_chain::Impl::plan_ptr cohere_asr_chain::Impl::get(const key_t& k) {
    const auto t0 = clk::now();
    std::shared_future<plan_ptr> pending;
    {
        std::lock_guard<std::mutex> lk(plan_mu);
        for (auto it = plans.begin(); it != plans.end(); ++it)
            if (it->first == k) {
                plans.splice(plans.begin(), plans, it);
                return plans.front().second;
            }
        if (auto b = building.find(k); b != building.end()) pending = b->second;
    }
    plan_ptr p;
    if (pending.valid()) {
        p = pending.get();   // the worker keeps it
    } else {
        std::vector<plan_ptr> evicted;   // room first: an evicted plan frees its runs before the new one takes the heap
        {
            std::lock_guard<std::mutex> lk(plan_mu);
            while (!plans.empty() && plans.size() >= MAX_PLANS) evicted.push_back(std::move(plans.back().second)), plans.pop_back();
        }
        {   // with no runlist of the process running: freeing runs beside the decoder's steps breaks the context on Windows
            cohere_asr_launch::array_lock array;
            evicted.clear();
            p = make(k);
        }
        std::lock_guard<std::mutex> lk(plan_mu);
        keep_plan(k, p);
    }
    t.plan = since(t0);
    return p;
}

/// k's plan made on a thread of its own, unless kept or being made: the next chunk's while this one runs on the NPU
void cohere_asr_chain::Impl::prepare(const key_t& k) {
    if (!PLAN_AHEAD) return;   // get() makes it
    std::lock_guard<std::mutex> lk(plan_mu);
    for (auto it = workers.begin(); it != workers.end();)   // the finished workers
        if (it->done->load()) {
            it->th.join();
            it = workers.erase(it);
        } else {
            ++it;
        }
    if (building.count(k)) return;
    for (const auto& e : plans)
        if (e.first == k) return;
    auto promise = std::make_shared<std::promise<plan_ptr>>();
    building[k] = promise->get_future().share();
    auto done = std::make_shared<std::atomic<bool>>(false);
    workers.push_back({std::thread([this, k, promise, done] {
                           try {
                               plan_ptr p = make(k);
                               {
                                   std::lock_guard<std::mutex> l(plan_mu);
                                   keep_plan(k, p);
                                   building.erase(k);
                               }
                               promise->set_value(p);
                           } catch (...) {
                               {
                                   std::lock_guard<std::mutex> l(plan_mu);
                                   building.erase(k);
                               }
                               promise->set_exception(std::current_exception());
                           }
                           done->store(true);
                       }),
                       done});
}

cohere_asr_chain::cohere_asr_chain(npu_app_manager* mgr, const std::string& switches, const std::string& safetensors,
                                   cohere_asr_gemm_npu& gemm, std::mutex* npu_lock, int layers)
    : impl_(std::make_unique<Impl>(mgr, gemm, npu_lock)) {
    using namespace cohere_asr_cpu;
    Impl& I = *impl_;
    I.layers = layers;
    I.sw.load_file(switches, mgr->get_device(), mgr->get_context(), mgr->get_kernel_name());
    for (const char* app : {"gemm", "rowops", "attn"})
        if (!I.sw.has(std::string("cold_") + app)) throw std::runtime_error("cohere_asr_chain: " + switches + " has no cold_" + app);
    {
        const auto rtp = I.rtps = read_rtp(switches);
        auto at = [&](const char* app) { return rtp.count(app) ? rtp.at(app) : -1; };
        if (at("gemm") != (int)gemm_bf16::CT_RTP_ADDR || at("rowops") < 0 || at("attn") < 0)
            throw std::runtime_error("cohere_asr_chain: the .rtp file does not match the gemm sequence's RTP address or lacks an app");
        I.rowops_rtp = at("rowops");
        I.attn_rtp = at("attn");
        I.sub_rtp = at("sub");
        if (I.sw.has("cold_bnorm")) I.bnorm_rtp = at("bnorm");
        if (I.sw.has("cold_melfe")) I.melfe_rtp = at("melfe");
    }
    gemm.set_window([&I] { return I.sw.make_run("cold_gemm"); });

    I.res = I.zeros((size_t)MAX_ROWS * RES_PITCH);
    I.big = I.zeros((size_t)MAX_ROWS * BIG_PITCH);
    I.hbuf = I.zeros((size_t)MAX_ROWS * H_PITCH);
    I.qk = I.zeros((size_t)MAX_ROWS * QK_PITCH);
    I.obuf = I.zeros((size_t)MAX_ROWS * O_PITCH);
    I.none = I.zeros(64);

    safetensors_file f(safetensors);
    auto cat = [](std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    auto add = [&](const std::vector<float>& W, int N, int K, const std::vector<float>& b) {
        return gemm.add_weight(W.data(), N, K, b.empty() ? nullptr : b.data(), /*exact_a=*/true, /*exact_w=*/false);
    };
    I.lw.resize(layers);
    for (int l = 0; l < layers; l++) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        auto T = [&](const std::string& name) -> const st_tensor& { return f.get(p + name); };
        auto F = [&](const std::string& name) { return to_f32(T(name)); };
        auto norm_w = [&](const std::string& name) {
            buffer<u16> b = mgr->create_bo_buffer<u16>(rowops::W_SLOTS);
            std::memset(b.data(), 0, rowops::W_SLOTS * 2);
            rowops::pack_resnorm(b.data(), T(name).data);
            b.sync_to_device();
            return b;
        };
        Impl::layer_t& L = I.lw[l];
        for (int j = 0; j < 2; j++) {
            const std::string ff = j ? "feed_forward2." : "feed_forward1.";
            L.gu[j] = add(cat(F(ff + "gate_proj.weight"), F(ff + "up_proj.weight")), 2 * FF, D, cat(F(ff + "gate_proj.bias"), F(ff + "up_proj.bias")));
            L.down[j] = add(F(ff + "down_proj.weight"), D, FF, F(ff + "down_proj.bias"));
        }
        L.qkv = add(cat(cat(F("self_attn.linear_q.weight"), F("self_attn.linear_k.weight")), F("self_attn.linear_v.weight")), 3 * D, D, {});
        L.o = add(F("self_attn.linear_out.weight"), D, D, F("self_attn.linear_out.bias"));
        L.pw1 = add(F("conv.pointwise_conv1.weight"), 2 * D, D, F("conv.pointwise_conv1.bias"));
        L.pw2 = add(F("conv.pointwise_conv2.weight"), D, D, F("conv.pointwise_conv2.bias"));
        L.n_ff1 = norm_w("norm_feed_forward1.weight");
        L.n_att = norm_w("norm_self_att.weight");
        L.n_conv = norm_w("norm_conv.weight");
        L.n_ff2 = norm_w("norm_feed_forward2.weight");
        L.q_norm.assign(T("self_attn.q_norm.weight").data, T("self_attn.q_norm.weight").data + rowops::HD);
        L.k_norm.assign(T("self_attn.k_norm.weight").data, T("self_attn.k_norm.weight").data + rowops::HD);
        L.w_conv = mgr->create_bo_buffer<u16>(rowops::W_SLOTS);
        std::memset(L.w_conv.data(), 0, rowops::W_SLOTS * 2);
        const auto g = F("conv.batch_norm.weight"), b = F("conv.batch_norm.bias");
        const auto m = F("conv.batch_norm.running_mean"), v = F("conv.batch_norm.running_var");
        std::vector<float> bn_a(D), bn_b(D);
        for (int c = 0; c < D; c++) {   // as the host encoder: BatchNorm at inference as y = x a + b
            bn_a[c] = g[c] * (1.0f / std::sqrt(v[c] + 1e-5f));
            bn_b[c] = b[c] - m[c] * bn_a[c];
        }
        rowops::pack_conv(L.w_conv.data(), T("conv.depthwise_conv.weight").data, T("conv.depthwise_conv.bias").data, bn_a.data(), bn_b.data());
        L.w_conv.sync_to_device();
    }
    if (layers == 24 && I.sub_rtp >= 0 && I.sw.has("cold_sub")) I.load_front(safetensors);
}

void cohere_asr_chain::Impl::load_front(const std::string& path) {
    using namespace cohere_asr_cpu;
    safetensors_file f(path);
    auto has = [&](const std::string& name) { return f.tensors.count(name) > 0; };
    auto F = [&](const std::string& name) { return to_f32(f.get(name)); };
    auto add = [&](const std::vector<float>& W, int N, int K, const std::vector<float>& b) {
        return gemm.add_weight(W.data(), N, K, b.empty() ? nullptr : b.data(), /*exact_a=*/true, /*exact_w=*/false);
    };
    // the subsampler: the convolutions' parameter blocks, the products (the Linear's columns (c, f) reordered to (f, c): it
    // reads the [FQ][C] of a token as one row)
    const std::string pe = "encoder.pre_encode.";
    w_stem = zeros((size_t)subs::STEM_BLOCKS * subs::BLOCK);
    subs::pack_stem(w_stem.data(), f.get(pe + "conv.0.weight").data, f.get(pe + "conv.0.bias").data, f.get(pe + "conv.2.weight").data,
                    f.get(pe + "conv.2.bias").data);
    w_stem.sync_to_device();
    w_dw = zeros((size_t)subs::DW_BLOCKS * subs::BLOCK);
    subs::pack_dw(w_dw.data(), f.get(pe + "conv.5.weight").data, f.get(pe + "conv.5.bias").data);
    w_dw.sync_to_device();
    for (int i = 0; i < 2; i++) {
        const std::string pw = pe + "conv." + std::to_string(3 + 3 * i) + ".";
        sub_pw[i] = add(F(pw + "weight"), C, C, F(pw + "bias"));
    }
    {
        const std::vector<float> w = F(pe + "out.weight");   // [D][C FQ], column c FQ + f
        if (w.size() != (size_t)D * C * FQ) throw std::runtime_error("cohere_asr_chain: unexpected pre_encode.out.weight");
        std::vector<float> wp(w.size());
        for (uint32_t o = 0; o < (uint32_t)D; o++)
            for (uint32_t c = 0; c < C; c++)
                for (uint32_t q = 0; q < FQ; q++) wp[((size_t)o * FQ + q) * C + c] = w[((size_t)o * C + c) * FQ + q];
        sub_out = add(wp, D, C * FQ, F(pe + "out.bias"));
    }
    n_final = zeros(rowops::W_SLOTS);
    rowops::pack_resnorm(n_final.data(), f.get("encoder.final_norm.weight").data);
    n_final.sync_to_device();
    mel = zeros((size_t)(MAX_FRAMES + 2 * MEL_PAD + 8) * MELS);
    s1 = zeros((size_t)MAX_S * 32 * C);
    p1 = zeros((size_t)MAX_S * 32 * C);
    d2 = zeros((size_t)MAX_ROWS * FQ * C);
    p2 = zeros((size_t)MAX_ROWS * FQ * C + D);
    front = true;

    // the feature extractor: the STFT product's weights (cohere_asr_melfe::stft_weights: hi rows and their rest from the
    // gemm's own bfp16 values), the filterbank, the buffers
    const char* menv = std::getenv("COHERE_ASR_MEL_NPU");   // 0: no encode_pcm()
    if (melfe_rtp >= 0 && !(menv && std::string(menv) == "0")) {
        const cohere_asr_mel m;
        auto quantize = [](const float* W, uint32_t N, uint32_t K) {   // bf16, then bfp16 blocks of 8 along K
            std::vector<float> q((size_t)N * K);
            for (size_t i = 0; i < q.size(); i += 8) {
                uint16_t v[8];
                uint8_t e[9];
                for (int j = 0; j < 8; j++) v[j] = f2bf(W[i + j]);
                cohere_asr_gemm_seq::encode_block(e, v);
                for (int j = 0; j < 8; j++) q[i + j] = std::ldexp((float)(int8_t)e[1 + j], (int)e[0] - 133);
            }
            return q;
        };
        const std::vector<float> ws = mf::stft_weights(m.window().data(), quantize);
        stft = gemm.add_weight(ws.data(), mf::SPEC_N, 2 * mf::STFT_K, nullptr, /*exact_a=*/true, /*exact_w=*/false);
        fb = mgr->create_bo_buffer<int32_t>(mf::FB_WORDS);
        mf::pack_filterbank(fb.data(), m.filters().data());
        fb.sync_to_device();
        pcm_x = mgr->create_bo_buffer<float>((size_t)(MAX_PRE_BLOCKS + 1) * mf::L);
        std::memset(pcm_x.data(), 0, sizeof(float) * pcm_x.size());
        pcm_x.sync_to_device();
        lm = mgr->create_bo_buffer<float>(LM_SUMS + 8 * mf::BLK_WORDS);
        std::memset(lm.data(), 0, sizeof(float) * lm.size());
        lm.sync_to_device();
        ys = zeros(2 * ((size_t)YPAD + (size_t)(MAX_PRE_BLOCKS + 2) * mf::L));
        spec = zeros((size_t)MAX_FRAMES * mf::SPEC_N);
        pcm = true;
    }

    // the alignment heads: aux_ctc.heads.8 (classes padded to 128), the boundary head's projections
    const std::string ctc_p = "aux_ctc.heads." + std::to_string(CTC_BLOCK) + ".net.1.", bh = "aux_ctc.boundary_head.";
    if (has(ctc_p + "weight") && has(bh + "enc_proj.weight")) {
        const st_tensor& cw = f.get(ctc_p + "weight");
        classes = (int)cw.shape[0];
        ctc_n = (classes + 127) / 128 * 128;
        std::vector<float> W = to_f32(cw), b = F(ctc_p + "bias");
        W.resize((size_t)ctc_n * D, 0.f);
        b.resize(ctc_n, 0.f);
        ctc = add(W, ctc_n, D, b);
        // enc_proj eight times, frame s's bias the projection's plus the frame embedding sub[s]: token r's row is its 8 frames
        const std::vector<float> ew = F(bh + "enc_proj.weight"), eb = F(bh + "enc_proj.bias"), sub = F(bh + "sub");
        std::vector<float> W8((size_t)SUB * BH * D), b8((size_t)SUB * BH);
        for (uint32_t q = 0; q < SUB; q++) {
            std::memcpy(W8.data() + (size_t)q * BH * D, ew.data(), sizeof(float) * BH * D);
            for (uint32_t c = 0; c < BH; c++) b8[q * BH + c] = eb[c] + sub[(size_t)q * BH + c];
        }
        enc_q = add(W8, SUB * BH, D, b8);
        const st_tensor& mw = f.get(bh + "mel_proj.weight");   // [BH][MELS][5] -> [BH][5][MELS]: an im2col row is 5 feature rows
        const std::vector<float> m = to_f32(mw);
        std::vector<float> mp(m.size());
        for (uint32_t o = 0; o < BH; o++)
            for (uint32_t i = 0; i < MELS; i++)
                for (uint32_t k = 0; k < 5; k++) mp[((size_t)o * 5 + k) * MELS + i] = m[((size_t)o * MELS + i) * 5 + k];
        mel_proj = add(mp, BH, 5 * MELS, F(bh + "mel_proj.bias"));
        ctc_y = zeros((size_t)ctc_n * MAX_ROWS);
        bq = zeros(2 * MAX_BH + D);
        heads = true;
        const char* env = std::getenv("COHERE_ASR_BOUNDARY_NPU");   // 0: the blocks on the host (boundary_from_input)
        if (bnorm_rtp >= 0 && !(env && std::string(env) == "0")) {
            // the boundary head's blocks: norm parameter blocks, the dilated convs as products over 5 frames (weight [o][i][k]
            // -> [o][k][i], as mel_proj), the pointwise convs, the classifier as [W | W] on [x | t] (2 classes, padded to 128)
            bnd_w = zeros((size_t)BND_BLOCKS * bn::W_SLOTS);
            for (uint32_t b = 0; b < BND_BLOCKS; b++) {
                const std::string p = bh + "blocks." + std::to_string(b) + ".";
                const std::vector<float> nw = F(p + "norm.weight"), nb = F(p + "norm.bias"), cw = F(p + "conv.weight");
                if (nw.size() != BH || cw.size() != (size_t)BH * BH * 5) throw std::runtime_error("cohere_asr_chain: unexpected boundary block shapes");
                std::vector<uint16_t> wb(BH), bb(BH);
                for (uint32_t c = 0; c < BH; c++) wb[c] = f2bf(nw[c]), bb[c] = f2bf(nb[c]);
                bn::pack(bnd_w.data() + (size_t)b * bn::W_SLOTS, wb.data(), bb.data());
                std::vector<float> cp(cw.size());
                for (uint32_t o = 0; o < BH; o++)
                    for (uint32_t i = 0; i < BH; i++)
                        for (uint32_t k = 0; k < 5; k++) cp[((size_t)o * 5 + k) * BH + i] = cw[((size_t)o * BH + i) * 5 + k];
                bnd_conv[b] = add(cp, BH, 5 * BH, F(p + "conv.bias"));
                bnd_pw[b] = add(F(p + "pw.weight"), BH, BH, F(p + "pw.bias"));
            }
            bnd_w.sync_to_device();
            const std::vector<float> ow = F(bh + "out.weight"), ob = F(bh + "out.bias");
            if (ow.size() != 2 * BH || ob.size() != 2) throw std::runtime_error("cohere_asr_chain: unexpected boundary out shapes");
            std::vector<float> W2((size_t)128 * 2 * BH, 0.f), b2(128, 0.f);
            for (uint32_t j = 0; j < 2; j++) {
                std::memcpy(W2.data() + (size_t)j * 2 * BH, ow.data() + (size_t)j * BH, sizeof(float) * BH);
                std::memcpy(W2.data() + (size_t)j * 2 * BH + BH, ow.data() + (size_t)j * BH, sizeof(float) * BH);
                b2[j] = ob[j];
            }
            bnd_out = add(W2, 128, 2 * BH, b2);
            bnd_h = zeros(bnd_xn_offset((int)BND_BLOCKS));
            bnd_y = zeros((size_t)(MAX_FRAMES + 8 * ROUND + 8) * BH);
            bnd_l = zeros((size_t)(MAX_FRAMES + ROUND) * 128);
            bnd = true;
        } else {
            bx = zeros(2 * MAX_BH + D);
        }
    }

    // the decoder's cross-attention inputs: encoder_bridge, the layers' k_proj / v_proj (no biases), k_norm
    const std::string dp = "transf_decoder._decoder.";
    if (has(dp + "encoder_bridge.weight")) {
        bridge = add(F(dp + "encoder_bridge.weight"), DEC_D, D, {});
        std::vector<float> K, V;
        for (uint32_t l = 0; l < DEC_LAYERS; l++) {
            const std::string ca = dp + "layers." + std::to_string(l) + ".cross_attention.";
            const auto k = F(ca + "k_proj.weight"), v = F(ca + "v_proj.weight"), kn = F(ca + "k_norm.weight");
            if (k.size() != (size_t)DEC_D * DEC_D || kn.size() != DEC_HD) throw std::runtime_error("cohere_asr_chain: unexpected decoder shapes");
            K.insert(K.end(), k.begin(), k.end());
            V.insert(V.end(), v.begin(), v.end());
            ck_norm.insert(ck_norm.end(), kn.begin(), kn.end());
        }
        dec_k = add(K, DEC_LAYERS * DEC_D, DEC_D, {});
        dec_v = add(V, DEC_LAYERS * DEC_D, DEC_D, {});
        for (uint32_t l = 0; l < DEC_LAYERS; l++) {
            std::vector<float> kv((size_t)2 * DEC_D * DEC_D);
            std::memcpy(kv.data(), K.data() + (size_t)l * DEC_D * DEC_D, sizeof(float) * DEC_D * DEC_D);
            std::memcpy(kv.data() + (size_t)DEC_D * DEC_D, V.data() + (size_t)l * DEC_D * DEC_D, sizeof(float) * DEC_D * DEC_D);
            dec_kv[l] = add(kv, 2 * DEC_D, DEC_D, {});
        }
        br = zeros((size_t)MAX_ROWS * DEC_D);
        kc = zeros((size_t)DEC_LAYERS * DEC_D * MAX_ROWS);
        vc = zeros((size_t)DEC_LAYERS * DEC_D * MAX_ROWS);
        cross = true;
    }
}

cohere_asr_chain::~cohere_asr_chain() { impl_->gemm.set_window({}); }

int cohere_asr_chain::layers() const { return impl_->layers; }

int cohere_asr_chain::ctc_stride() const { return impl_->ctc_n; }

void cohere_asr_chain::attach_decoder(cohere_asr_dec_chain* dec) {
    Impl& I = *impl_;
    std::lock_guard<std::mutex> lock(I.mu);
    I.dec = dec;
    I.ring = dec ? dec->ring() : 0;
    I.ctc_slot = (size_t)I.ctc_n * MAX_ROWS;                 // the head's 128-column groups of 256 R rows, R <= 2
    I.bnd_slot = (size_t)(MAX_FRAMES + ROUND) * 128;          // the classifier's rows (whole rounds of frames) of 128
    if (I.ring && I.heads && I.bnd) {
        I.ring_ctc = I.zeros((size_t)I.ring * I.ctc_slot);
        I.ring_bnd = I.zeros((size_t)I.ring * I.bnd_slot);
    }
}

bool cohere_asr_chain::can_encode_to() const {
    const Impl& I = *impl_;
    return I.front && I.pcm && I.dec && I.cross && I.ring > 0;
}

void cohere_asr_chain::encode_pcm_to(const float* samples, size_t n, int what, int slot, pass_out& out) {
    if (!can_encode_to()) throw std::runtime_error("cohere_asr_chain: encode_pcm_to() needs the melfe app and an attached decoder");
    if (n / mf::HOP > (size_t)MAX_FRAMES) throw std::runtime_error("cohere_asr_chain: " + std::to_string(n) + " samples");
    encode_any(nullptr, samples, n, (int)(n / mf::HOP), what | RING, out, slot);
}

cohere_asr_align_npu::logits cohere_asr_chain::ring_logits(int slot, int tokens, int frames) {
    Impl& I = *impl_;
    if (slot < 0 || slot >= I.ring || !I.ring_ctc.size()) throw std::runtime_error("cohere_asr_chain: no logits ring slot " + std::to_string(slot));
    cohere_asr_align_npu::logits g;
    g.ctc = &I.ring_ctc;
    g.ctc_offset = (size_t)slot * I.ctc_slot;
    g.pitch = 128;
    g.ctc_group_stride = rounds((uint32_t)tokens) * ROUND * 128;
    g.frames = tokens;
    g.classes = I.classes;
    g.boundary = &I.ring_bnd;
    g.boundary_offset = (size_t)slot * I.bnd_slot;
    g.boundary_pitch = 128;
    g.valid = frames;
    return g;
}

void cohere_asr_chain::ring_logits_host(int slot, int tokens, int frames, std::vector<float>& ctc, std::vector<float>& bnd) {
    using namespace cohere_asr_cpu;
    Impl& I = *impl_;
    const cohere_asr_align_npu::logits g = ring_logits(slot, tokens, frames);
    const int groups = I.ctc_n / 128;
    I.ring_ctc.sync_range_from_device_exact(g.ctc_offset * 2, (size_t)groups * g.ctc_group_stride * 2);
    I.ring_bnd.sync_range_from_device_exact(g.boundary_offset * 2, (size_t)frames * 128 * 2);
    const uint16_t* y = I.ring_ctc.data() + g.ctc_offset;
    ctc.resize((size_t)tokens * I.ctc_n);
    for (int t = 0; t < tokens; t++)
        for (int k = 0; k < groups; k++)
            for (int i = 0; i < 128; i++) ctc[(size_t)t * I.ctc_n + k * 128 + i] = bf2f(y[(size_t)k * g.ctc_group_stride + (size_t)t * 128 + i]);
    const uint16_t* b = I.ring_bnd.data() + g.boundary_offset;
    bnd.resize((size_t)frames * 2);
    for (int t = 0; t < frames; t++) bnd[2 * t] = bf2f(b[(size_t)t * 128]), bnd[2 * t + 1] = bf2f(b[(size_t)t * 128 + 1]);
}

int cohere_asr_chain::app_rtp(const std::string& app) const {   // app, or app.family (an app of two kernels)
    const Impl& I = *impl_;
    return I.sw.has("cold_" + app.substr(0, app.find('.'))) && I.rtps.count(app) ? I.rtps.at(app) : -1;
}

std::function<flm_rt::run()> cohere_asr_chain::cold_window(const std::string& app) {
    Impl* I = impl_.get();
    const std::string name = "cold_" + app;
    if (!I->sw.has(name)) return {};
    return [I, name] { return I->sw.make_run(name); };
}

bool cohere_asr_chain::can_encode(int what) const {
    const Impl& I = *impl_;
    return I.front && (!(what & TIMED) || I.heads) && (!(what & CROSS) || I.cross);
}

cohere_asr_chain::timing cohere_asr_chain::last_timing() const { return impl_->t; }

namespace {
/// the blocks after which a pass stops for the host to read the output: the kept ones before the last
std::vector<int> cut_points(const std::vector<int>& keep, int first, int last) {
    std::vector<int> cuts;
    for (int b : keep) {
        if (b < first || b > last) throw std::runtime_error("cohere_asr_chain: a kept block outside the range");
        if (b < last) cuts.push_back(b);
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}
}  // namespace

void cohere_asr_chain::prepare(int n, int first, int last, const std::vector<int>& keep) {
    Impl& I = *impl_;
    if (n <= 0 || n > MAX_ROWS || first < 0 || last < first || last >= I.layers) return;
    I.prepare(Impl::key_t{0, n, first, last, cut_points(keep, first, last), 0, 0});
}

void cohere_asr_chain::run(float* x, int n, int first, int last, const std::vector<int>& keep, std::vector<std::vector<float>>& kept) {
    using namespace cohere_asr_cpu;
    Impl& I = *impl_;
    if (n <= 0 || n > MAX_ROWS) throw std::runtime_error("cohere_asr_chain: " + std::to_string(n) + " tokens (at most 512)");
    if (first < 0 || last < first || last >= I.layers) throw std::runtime_error("cohere_asr_chain: bad block range");
    const Impl::key_t key{0, n, first, last, cut_points(keep, first, last), 0, 0};
    std::lock_guard<std::mutex> lock(I.mu);
    I.t = {};
    const Impl::plan_ptr plan = I.get(key);
    Impl::plan& P = *plan;

    auto t0 = clk::now();
    // x into res; rows past n of every buffer zeroed (the products read whole 256-row rounds, the attention's keys up to
    // 128-row blocks: those rows then hold the same values whatever ran before)
    uint16_t* r = I.res.data();
#pragma omp parallel for num_threads(threads())
    for (int i = 0; i < MAX_ROWS; i++) {
        uint16_t* row = r + (size_t)i * RES_PITCH;
        if (i < n)
            for (int c = 0; c < D; c++) row[c] = f2bf(x[(size_t)i * D + c]);
        else
            std::memset(row, 0, RES_PITCH * 2);
    }
    I.res.sync_to_device();
    for (auto [b, pitch] : {std::pair<buffer<u16>*, uint32_t>{&I.big, BIG_PITCH}, {&I.hbuf, H_PITCH}, {&I.qk, QK_PITCH}, {&I.obuf, O_PITCH}}) {
        const size_t off = (size_t)n * pitch * 2, bytes = (size_t)(MAX_ROWS - n) * pitch * 2;
        std::memset((char*)b->data() + off, 0, bytes);
        b->sync_range_to_device_exact(off, bytes);
    }
    I.t.host += since(t0);

    auto read = [&](std::vector<float>& out) {   // res's x columns of the n rows
        const auto t1 = clk::now();
        I.res.sync_range_from_device_exact(0, (size_t)n * RES_PITCH * 2);
        out.resize((size_t)n * D);
#pragma omp parallel for num_threads(threads())
        for (int i = 0; i < n; i++)
            for (int c = 0; c < D; c++) out[(size_t)i * D + c] = bf2f(r[(size_t)i * RES_PITCH + c]);
        I.t.host += since(t1);
    };
    kept.assign(keep.size(), {});
    std::vector<float> y;
    for (size_t w = 0; w < P.lists.size(); w++) {
        t0 = clk::now();
        {
            cohere_asr_launch::array_lock array;
            P.lists[w].execute();
            if (P.lists[w].wait(std::chrono::milliseconds(20000)) == std::cv_status::timeout)
                throw std::runtime_error("cohere_asr_chain: an encoder pass did not complete in 20 s");
        }
        I.t.device += since(t0);
        read(y);   // a window ends with a kept block or the last one
        for (size_t k = 0; k < keep.size(); k++)
            if (keep[k] == P.ends[w]) kept[k] = y;
    }
    std::memcpy(x, y.data(), sizeof(float) * (size_t)n * D);
}

void cohere_asr_chain::prepare_encode(int frames, int what) {
    Impl& I = *impl_;
    if (!I.front || frames <= 0 || frames > MAX_FRAMES) return;
    I.prepare(Impl::key_t{frames, (int)half(half(half((uint32_t)frames))), 0, I.layers - 1, {}, what & (TIMED | CROSS | SUB | RING), 0});
}

bool cohere_asr_chain::can_encode_pcm() const { return impl_->front && impl_->pcm; }

void cohere_asr_chain::prepare_encode_pcm(size_t samples, int what) {
    Impl& I = *impl_;
    const size_t frames = samples / mf::HOP;
    if (!I.front || !I.pcm || frames == 0 || frames > (size_t)MAX_FRAMES) return;
    I.prepare(Impl::key_t{(int)frames, (int)half(half(half((uint32_t)frames))), 0, I.layers - 1, {}, what & (TIMED | CROSS | SUB | RING), (int)samples});
}

void cohere_asr_chain::encode(const float* mel, int frames, int what, pass_out& out) { encode_any(mel, nullptr, 0, frames, what, out); }

void cohere_asr_chain::encode_pcm(const float* samples, size_t n, int what, pass_out& out) {
    if (!can_encode_pcm()) throw std::runtime_error("cohere_asr_chain: encode_pcm() needs the package's melfe app");
    if (n / mf::HOP > (size_t)MAX_FRAMES) throw std::runtime_error("cohere_asr_chain: " + std::to_string(n) + " samples");
    encode_any(nullptr, samples, n, (int)(n / mf::HOP), what, out);
}

void cohere_asr_chain::encode_any(const float* mel, const float* pcm, size_t samples, int frames, int what, pass_out& out, int slot) {
    using namespace cohere_asr_cpu;
    Impl& I = *impl_;
    if (!I.front) throw std::runtime_error("cohere_asr_chain: encode() needs the package's subsampler app and all 24 blocks");
    if (frames <= 0 || frames > MAX_FRAMES) throw std::runtime_error("cohere_asr_chain: " + std::to_string(frames) + " frames");
    if (((what & TIMED) && !I.heads) || ((what & CROSS) && !I.cross))
        throw std::runtime_error("cohere_asr_chain: the checkpoint lacks the alignment heads or the decoder");
    const bool ring = what & RING;
    if (ring && (!I.dec || slot < 0 || slot >= I.ring || !(what & CROSS) || (what & (ENC | SUB | FEAT)) || ((what & TIMED) && !I.bnd)))
        throw std::runtime_error("cohere_asr_chain: encode_pcm_to() needs a decoder, a ring slot, CROSS and nothing for the host");
    const uint32_t F = (uint32_t)frames, S = half(half(F)), n = half(S), R = rounds(n), R1 = rounds(32 * S), R2 = rounds(FQ * n),
                   RF = rounds(F);
    const Impl::key_t key{frames, (int)n, 0, I.layers - 1, {}, what & (TIMED | CROSS | SUB | RING), pcm ? (int)samples : 0};
    std::lock_guard<std::mutex> lock(I.mu);
    I.t = {};
    const Impl::plan_ptr plan = I.get(key);
    Impl::plan& P = *plan;

    auto t0 = clk::now();
    // the features as bf16 rows after MEL_PAD zero rows, zero rows after them as far as the stem and the k = 5 im2col read
    uint16_t* m = I.mel.data();
    const size_t mel_rows = std::max<size_t>((size_t)RF * ROUND + 5, MEL_PAD + F + 1);
    if (pcm) {   // the samples after their zero block (PRE masks what follows them); NORM writes the feature rows (whole 16s)
        const uint32_t B = mf::pre_blocks((uint32_t)samples);
        std::memcpy(I.pcm_x.data() + mf::L, pcm, sizeof(float) * samples);
        I.pcm_x.sync_range_to_device_exact(sizeof(float) * mf::L, sizeof(float) * (size_t)B * mf::L);
        const size_t from = MEL_PAD + (size_t)mf::units(F) * mf::UNIT;
        if (mel_rows > from) {
            std::memset(m + from * MELS, 0, (mel_rows - from) * MELS * 2);
            I.mel.sync_range_to_device_exact(from * MELS * 2, (mel_rows - from) * MELS * 2);
        }
    } else {
#pragma omp parallel for num_threads(threads())
        for (int64_t r = 0; r < (int64_t)mel_rows; r++) {
            uint16_t* row = m + (size_t)r * MELS;
            if (r >= (int64_t)MEL_PAD && r < (int64_t)(MEL_PAD + F))
                for (uint32_t c = 0; c < MELS; c++) row[c] = f2bf(mel[(size_t)(r - MEL_PAD) * MELS + c]);
            else
                std::memset(row, 0, MELS * 2);
        }
        I.mel.sync_range_to_device_exact(0, mel_rows * MELS * 2);
    }
    // what the calls read past their rows, zeroed: a pass depends on its own input only
    auto zero = [](buffer<u16>& b, size_t from, size_t to) {
        if (to <= from) return;
        std::memset(b.data() + from, 0, (to - from) * 2);
        b.sync_range_to_device_exact(from * 2, (to - from) * 2);
    };
    zero(I.res, (size_t)n * RES_PITCH, (size_t)MAX_ROWS * RES_PITCH);
    zero(I.big, (size_t)n * BIG_PITCH, (size_t)MAX_ROWS * BIG_PITCH);
    zero(I.hbuf, (size_t)n * H_PITCH, (size_t)MAX_ROWS * H_PITCH);
    zero(I.qk, (size_t)n * QK_PITCH, (size_t)MAX_ROWS * QK_PITCH);
    zero(I.obuf, (size_t)n * O_PITCH, (size_t)MAX_ROWS * O_PITCH);
    zero(I.s1, (size_t)32 * S * C, (size_t)R1 * ROUND * C);
    zero(I.d2, (size_t)FQ * n * C, (size_t)R2 * ROUND * C);
    zero(I.p2, (size_t)R2 * ROUND * C, (size_t)R * ROUND * FQ * C);
    I.t.host += since(t0);

    auto W = [&](int id) -> buffer<u8>& { return I.gemm.weight_buffer(id); };
    Impl::plan::slot_lists* SL = nullptr;
    if (ring) {   // the slot's own calls, made the first time this plan writes into this slot
        t0 = clk::now();
        SL = &P.slots[slot];
        if (!SL->made) {
            cohere_asr_launch::array_lock array;   // its runs made with no runlist running, as get() makes a plan's
            if (what & TIMED) {
                SL->ctc = I.mgr->create_runlist();
                if (P.cut_app != "gemm") SL->ctc.add(I.sw.make_run(P.cut_app + "_then_gemm"));
                SL->ctc.add(P.ring_ctc->create_run(bound_arg{&I.ring_ctc, (size_t)slot * I.ctc_slot * 2}, I.res, W(I.ctc)));
            }
            SL->tail = I.mgr->create_runlist();
            std::string cur = P.tail_app;
            auto add = [&](const std::string& app, flm_rt::run r) {
                if (cur != app) SL->tail.add(I.sw.make_run(cur + "_then_" + app));
                cur = app;
                SL->tail.add(std::move(r));
            };
            if (what & TIMED) add("gemm", P.ring_bout->create_run(bound_arg{&I.ring_bnd, (size_t)slot * I.bnd_slot * 2}, I.bnd_h, W(I.bnd_out)));
            for (uint32_t l = 0; l < DEC_LAYERS; l++) {
                const cohere_asr_dec_chain::cross_target c = I.dec->cross((int)l, slot);
                add("gemm", P.ring_kv->create_run(bound_arg{c.buf, c.first_elem * 2}, I.br, W(I.dec_kv[l])));
            }
            std::vector<std::pair<std::string, flm_rt::run>> fin;
            I.dec->cross_finish(slot, (int)(R * ROUND), fin);
            for (auto& [app, r] : fin) add(app, std::move(r));
            SL->made = true;
        }
        I.t.plan += since(t0);
    }

    t0 = clk::now();
    {
        cohere_asr_launch::array_lock array;
        auto go = [](flm_rt::runlist& rl) {
            rl.execute();
            if (rl.wait(std::chrono::milliseconds(20000)) == std::cv_status::timeout)
                throw std::runtime_error("cohere_asr_chain: an encoder pass did not complete in 20 s");
        };
        go(P.lists[0]);
        if (SL && (what & TIMED)) go(SL->ctc), go(P.lists[1]);
        if (SL) go(SL->tail);
    }
    I.t.device += since(t0);

    t0 = clk::now();
    out.frames = frames;
    out.tokens = (int)n;
    if (ring) return;   // all on the device
    auto from_device = [](buffer<u16>& b, size_t elems) { b.sync_range_from_device_exact(0, elems * 2); };
    if (what & FEAT) {
        I.mel.sync_range_from_device_exact((size_t)MEL_PAD * MELS * 2, (size_t)F * MELS * 2);
        out.mel.resize((size_t)F * MELS);
        for (size_t i = 0; i < out.mel.size(); i++) out.mel[i] = bf2f(m[MEL_PAD * MELS + i]);
    }
    if (what & (ENC | SUB)) {   // the final norm's output at XN; the subsampler's at x
        const uint32_t col = (what & SUB) ? 0 : XN;
        from_device(I.res, (size_t)n * RES_PITCH);
        out.enc.resize((size_t)n * D);
        const uint16_t* r = I.res.data();
#pragma omp parallel for num_threads(threads())
        for (int i = 0; i < (int)n; i++)
            for (int c = 0; c < D; c++) out.enc[(size_t)i * D + c] = bf2f(r[(size_t)i * RES_PITCH + col + c]);
    }
    const size_t rows = (size_t)R * ROUND;   // a head's / a 128-column group's rows in the device buffers
    if (what & TIMED) {
        const int groups = I.ctc_n / 128;
        from_device(I.ctc_y, (size_t)groups * rows * 128);
        out.ctc.resize((size_t)n * I.ctc_n);
        const uint16_t* y = I.ctc_y.data();
#pragma omp parallel for num_threads(threads())
        for (int t = 0; t < (int)n; t++)
            for (int g = 0; g < groups; g++)
                for (int i = 0; i < 128; i++) out.ctc[(size_t)t * I.ctc_n + g * 128 + i] = bf2f(y[((size_t)g * rows + t) * 128 + i]);
        out.bnd.clear();
        out.bnd_x.clear();
        if (I.bnd) {   // the boundary logits: 2 of each row's 128 columns
            from_device(I.bnd_l, (size_t)F * 128);
            out.bnd.resize((size_t)F * 2);
            const uint16_t* y = I.bnd_l.data();
            for (int t = 0; t < F; t++) out.bnd[2 * t] = bf2f(y[(size_t)t * 128]), out.bnd[2 * t + 1] = bf2f(y[(size_t)t * 128 + 1]);
        } else {
            from_device(I.bx, (size_t)F * BH);
            out.bnd_x.resize((size_t)F * BH);
            const uint16_t* x = I.bx.data();
#pragma omp parallel for num_threads(threads())
            for (int64_t i = 0; i < (int64_t)F * BH; i++) out.bnd_x[i] = bf2f(x[i]);
        }
    }
    if (what & CROSS) {   // [layer][head][rows][128] -> [layer][head][n][128]; the keys' k_norm here for now
        const int G = (int)(DEC_LAYERS * DEC_HEADS);
        from_device(I.kc, (size_t)G * rows * DEC_HD);
        from_device(I.vc, (size_t)G * rows * DEC_HD);
        out.ck.resize((size_t)G * n * DEC_HD);
        out.cv.resize((size_t)G * n * DEC_HD);
        const float eps = 2.44140625e-10f;   // the decoder's rms_eps
#pragma omp parallel for num_threads(threads())
        for (int g = 0; g < G; g++) {
            const float* w = I.ck_norm.data() + (size_t)(g / DEC_HEADS) * DEC_HD;
            for (uint32_t t = 0; t < n; t++) {
                const uint16_t* k = I.kc.data() + ((size_t)g * rows + t) * DEC_HD;
                uint16_t* ko = out.ck.data() + ((size_t)g * n + t) * DEC_HD;
                float ss = 0;
                for (uint32_t i = 0; i < DEC_HD; i++) ss += bf2f(k[i]) * bf2f(k[i]);
                const float r = 1.0f / std::sqrt(ss / (float)DEC_HD + eps);
                for (uint32_t i = 0; i < DEC_HD; i++) ko[i] = f2bf(rbf(bf2f(k[i]) * r) * w[i]);
                std::memcpy(out.cv.data() + ((size_t)g * n + t) * DEC_HD, I.vc.data() + ((size_t)g * rows + t) * DEC_HD, 2 * DEC_HD);
            }
        }
    }
    I.t.host += since(t0);
}

#else   // HRX: no runlists, no switches

struct cohere_asr_chain::Impl {};
cohere_asr_chain::cohere_asr_chain(npu_app_manager*, const std::string&, const std::string&, cohere_asr_gemm_npu&, std::mutex*, int) {
    throw std::runtime_error("cohere_asr_chain: not on HRX");
}
cohere_asr_chain::~cohere_asr_chain() = default;
int cohere_asr_chain::layers() const { return 0; }
cohere_asr_chain::timing cohere_asr_chain::last_timing() const { return {}; }
void cohere_asr_chain::run(float*, int, int, int, const std::vector<int>&, std::vector<std::vector<float>>&) {}
void cohere_asr_chain::prepare(int, int, int, const std::vector<int>&) {}
void cohere_asr_chain::encode(const float*, int, int, pass_out&) {}
void cohere_asr_chain::prepare_encode(int, int) {}
void cohere_asr_chain::encode_pcm(const float*, size_t, int, pass_out&) {}
void cohere_asr_chain::prepare_encode_pcm(size_t, int) {}
bool cohere_asr_chain::can_encode_pcm() const { return false; }
int cohere_asr_chain::ctc_stride() const { return 0; }
void cohere_asr_chain::attach_decoder(cohere_asr_dec_chain*) {}
bool cohere_asr_chain::can_encode_to() const { return false; }
void cohere_asr_chain::encode_pcm_to(const float*, size_t, int, int, pass_out&) {}
cohere_asr_align_npu::logits cohere_asr_chain::ring_logits(int, int, int) { return {}; }
void cohere_asr_chain::ring_logits_host(int, int, int, std::vector<float>&, std::vector<float>&) {}
bool cohere_asr_chain::can_encode(int) const { return false; }
std::function<flm_rt::run()> cohere_asr_chain::cold_window(const std::string&) { return {}; }
int cohere_asr_chain::app_rtp(const std::string&) const { return -1; }

#endif
