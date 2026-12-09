// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_align_npu.cpp
/// \brief cohere_asr_align_npu: the parameters, the log-sigmoid table and the run-time sequence of the align app, and the
///        result as cohere_asr_align::result.
#include "cohere_asr_align_npu.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

#include "cohere_asr_launch.hpp"

#if !defined(FLM_USE_HRX)
#include "cohere_asr_align_seq.hpp"

namespace {
namespace seqg = cohere_asr_align_seq;
using clk = std::chrono::steady_clock;
constexpr uint32_t EW = seqg::EW;
// kernel limits (FLM_Xclbin/cohere_asr/align/kernel/align.cc)
constexpr int MAX_L = 511, MAX_NC = 512, MAX_W = 252, MAX_WINDOW = 63, MAX_FRAMES = 1024, MAX_NB = 64;
constexpr int TAB_EXPONENTS = 32;
// parameter element and result element, words (align.cc)
enum : int {
    P_FRAMES = 0, P_SPLIT, P_L, P_NC, P_W, P_VALID, P_CLASSES, P_ROW_LEN, P_K, P_NB, P_FLAGS, P_WINDOW, P_MIN_DUR,
    P_ELO, P_EHI, P_G_LO, P_G_HI, P_BLANK_D, P_STEP, P_NTAB, P_NBND,
    P_PEN = 32, P_ARRAYS = P_PEN + 2 * 64,
};
enum : int { R_STATUS = 0, R_W, R_WORDS = 8, R_CTC = 8 + 2 * MAX_W, R_CYCLES = 1016 };
// scratch buffer, words: back pointer blocks, the result (2 elements), zeros (1 element)
constexpr uint32_t RES_OFFSET = MAX_NB * EW, ZERO_OFFSET = RES_OFFSET + 2 * EW, SCRATCH_WORDS = ZERO_OFFSET + EW;

uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

struct cohere_asr_align_npu::Impl {
    npu_app_manager* mgr;
    std::mutex own_mu;
    std::mutex& mu;
    std::unique_ptr<npu_app> app;
    buffer<u32> params, scratch;
    std::function<flm_rt::run()> window;
    int elo = 0, ehi = 0;
    uint32_t g_lo = 0, g_hi = 0;
    double device = 0;
    uint32_t cycles[4] = {};
    buffer<u16> host_ctc, host_bnd;   // logits handed over on the host
    size_t host_ctc_n = 0, host_bnd_n = 0;

    Impl(npu_app_manager* m, std::mutex* lock) : mgr(m), mu(lock ? *lock : own_mu) {
        app = std::make_unique<npu_app>(mgr->create_app());
        params = mgr->create_bo_buffer<u32>((size_t)(1 + TAB_EXPONENTS * 128 / EW) * EW);
        scratch = mgr->create_bo_buffer<u32>(SCRATCH_WORDS);
        std::memset(scratch.data(), 0, (size_t)SCRATCH_WORDS * 4);
        scratch.sync_to_device();
        // log1pf(expf(-|x|)) per bf16 code of |x|, as the host aligner's logsigmoid computes it: a table over the exponents
        // where it varies, constants below and above
        auto g = [](uint32_t code) {
            const float x = u2f(code << 16);
            return f2u(std::log1p(std::exp(-std::fabs(x))));
        };
        g_lo = g(0);
        g_hi = g(0x7F7F);
        elo = 255;
        ehi = -1;
        for (uint32_t c = 0; c < 0x7F80; c++) {
            const int ex = (int)(c >> 7);
            if (g(c) != g_lo && ex < elo) elo = ex;
            if (g(c) != g_hi && ex > ehi) ehi = ex;
        }
        if (ehi - elo + 1 > TAB_EXPONENTS || ehi < elo)
            throw std::runtime_error("cohere_asr_align_npu: the log-sigmoid table needs " + std::to_string(ehi - elo + 1) + " exponents");
        uint32_t* tab = params.data() + EW;
        for (int ex = elo; ex <= ehi; ex++)
            for (uint32_t m = 0; m < 128; m++) tab[((ex - elo) << 7) | m] = g(((uint32_t)ex << 7) | m);
    }
};

cohere_asr_align_npu::cohere_asr_align_npu(npu_app_manager* mgr, std::mutex* npu_lock) : impl(std::make_unique<Impl>(mgr, npu_lock)) {}
cohere_asr_align_npu::~cohere_asr_align_npu() = default;
void cohere_asr_align_npu::set_window(std::function<flm_rt::run()> window) { impl->window = std::move(window); }
double cohere_asr_align_npu::last_device_seconds() const { return impl->device; }
std::vector<uint32_t> cohere_asr_align_npu::last_cycles() const { return {impl->cycles, impl->cycles + 4}; }

bool cohere_asr_align_npu::align(const std::vector<cohere_asr_align::word_labels>& words, const logits& in, cohere_asr_align::result& r,
                                 const cohere_asr_align::params& p, std::vector<float>* last_row) {
    Impl& I = *impl;
    r = {};
    // as align_row: the labels, the frames and their split
    std::vector<int> labels, wlab;
    for (const auto& w : words)
        if (!w.labels.empty()) {
            labels.insert(labels.end(), w.labels.begin(), w.labels.end());
            wlab.push_back((int)w.labels.size());
        }
    if (labels.empty()) return true;
    int repeats = 0;
    for (size_t i = 1; i < labels.size(); i++) repeats += labels[i] == labels[i - 1];
    const int frames = std::min(in.frames, (in.valid + p.subsampling - 1) / p.subsampling);
    int split = 0;
    for (int parts : {1, 2})
        if (frames * parts >= (int)labels.size() + repeats) {
            split = parts;
            break;
        }
    if (!split) {
        r.error = std::to_string(frames) + " frames are too few for " + std::to_string(labels.size()) + " CTC labels with " +
                  std::to_string(repeats) + " adjacent repeats, even with each frame split in two.";
        return true;
    }
    std::map<int, int> column;
    for (int l : labels) column.emplace(l, 0);
    column.emplace(p.blank, 0);
    int nc = 0;
    for (auto& [cls, col] : column) col = nc++;
    const int L = (int)labels.size(), W = (int)wlab.size(), S = 2 * L + 1, nvec = (S + 15) / 16, T = frames * split;
    const uint32_t row_len = in.ctc_group_stride ? (uint32_t)(in.classes + 127) / 128 * 128 : (uint32_t)(in.classes + 31) / 32 * 32;
    const int K = (int)EW / nvec, nb = (T + K - 1) / K;
    if (L > MAX_L || nc > MAX_NC || W > MAX_W || p.window > MAX_WINDOW || frames > MAX_FRAMES || nb > MAX_NB || in.valid < 1 ||
        !in.boundary || !in.ctc || in.pitch < (in.ctc_group_stride ? 128u : row_len) || (in.pitch & 1) || (in.boundary_offset & 1) ||
        in.boundary_pitch < 2 || (in.boundary_pitch & 1) || p.blank >= in.classes ||
        (in.ctc_group_stride && (in.ctc_group_stride < (uint64_t)frames * in.pitch || (in.ctc_group_stride & 1))))
        return false;

    // the parameter element
    uint32_t* P = I.params.data();
    std::memset(P, 0, EW * 4);
    const int nbnd = (int)seqg::bnd_elems((uint32_t)in.valid), ntab = (I.ehi - I.elo + 1 + 7) / 8;
    P[P_FRAMES] = frames;
    P[P_SPLIT] = split;
    P[P_L] = L;
    P[P_NC] = nc;
    P[P_W] = W;
    P[P_VALID] = in.valid;
    P[P_CLASSES] = in.classes;
    P[P_ROW_LEN] = row_len;
    P[P_K] = K;
    P[P_NB] = nb;
    P[P_FLAGS] = last_row ? 1 : 0;
    P[P_WINDOW] = p.window;
    P[P_MIN_DUR] = p.min_duration;
    P[P_ELO] = I.elo;
    P[P_EHI] = I.ehi;
    P[P_G_LO] = I.g_lo;
    P[P_G_HI] = I.g_hi;
    P[P_BLANK_D] = column[p.blank];
    P[P_STEP] = p.subsampling / split;
    P[P_NTAB] = ntab;
    P[P_NBND] = nbnd;
    for (int d = 0; d <= p.window; d++) {
        const int64_t v = cohere_asr_align::placement_penalty(p.penalty, d);   // as place_word_boundaries
        std::memcpy(P + P_PEN + 2 * d, &v, 8);
    }
    int16_t* a = (int16_t*)(P + P_ARRAYS);
    for (int j = 0; j < L; j++) a[j] = (int16_t)column[labels[j]];
    int k = L;
    for (const auto& [cls, col] : column) a[k++] = (int16_t)cls;
    for (int w = 0; w < W; w++) a[k++] = (int16_t)wlab[w];
    I.params.sync_to_device();

    seqg::call_t c;
    c.frames = frames;
    c.row_len = row_len;
    c.pitch = in.pitch;
    c.ctc_offset = in.ctc_offset;
    c.valid = in.valid;
    c.bnd_offset = in.boundary_offset;
    c.bnd_pitch = in.boundary_pitch;
    c.ctc_group_stride = in.ctc_group_stride;
    c.nb = nb;
    c.n_tab = ntab;
    c.n_out = last_row ? 2 : 1;
    c.timer = last_row != nullptr;   // the debug call also reads the phases' cycles
    c.res_offset = RES_OFFSET;
    c.zero_offset = ZERO_OFFSET;
    std::vector<int32_t> o(EW * c.n_out);
    {
        std::lock_guard<std::mutex> g(I.mu);
        seqg::gen_seq(I.app->seq(), c);
        const auto t0 = clk::now();
        if (I.window) {
            cohere_asr_launch::array_lock array;
            flm_rt::runlist rl = I.mgr->create_runlist();
            rl.add(I.window());
            rl.add(I.app->create_run(I.scratch, *in.ctc, *in.boundary, I.params));
            rl.execute();
            if (rl.wait(std::chrono::milliseconds(5000)) == std::cv_status::timeout)
                throw std::runtime_error("cohere_asr_align_npu: an alignment did not complete in 5 s");
        } else {
            flm_rt::run run = I.app->create_run(I.scratch, *in.ctc, *in.boundary, I.params);
            run.start();
            if (run.wait2(std::chrono::milliseconds(5000)) == std::cv_status::timeout)
                throw std::runtime_error("cohere_asr_align_npu: an alignment did not complete in 5 s");
        }
        I.device = std::chrono::duration<double>(clk::now() - t0).count();
        I.scratch.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, (size_t)EW * c.n_out * 4, (size_t)RES_OFFSET * 4);
        std::memcpy(o.data(), I.scratch.data() + RES_OFFSET, o.size() * 4);
    }
    const int32_t* res = o.data() + (last_row ? EW : 0);
    if (last_row) {
        last_row->resize(S);
        for (int i = 0; i < S; i++) (*last_row)[i] = u2f((uint32_t)o[i]);
    }
    for (int i = 0; i < 4; i++) I.cycles[i] = (uint32_t)res[R_CYCLES + i];
    if (res[R_W] != W) throw std::runtime_error("cohere_asr_align_npu: the result names " + std::to_string(res[R_W]) + " words, not " + std::to_string(W));
    // the timed words in order, as align_row
    size_t w = 0;
    const bool placed = res[R_STATUS] == 0;
    for (const auto& word : words) {
        if (word.labels.empty()) continue;
        if (placed) {
            r.words.push_back({word.text, res[R_WORDS + 2 * w] * p.hop, res[R_WORDS + 2 * w + 1] * p.hop});
        } else {
            r.words.push_back({word.text, res[R_CTC + 2 * w] * p.hop, std::min(res[R_CTC + 2 * w + 1], in.valid) * p.hop});
        }
        w++;
    }
    if (!placed)
        r.error = "Infeasible word boundary placement: " + std::to_string(W) + " words in " + std::to_string(in.valid) +
                  " spectrogram frames; the words keep the word timestamp head's times.";
    return true;
}

bool cohere_asr_align_npu::align(const std::vector<cohere_asr_align::word_labels>& words, const float* ctc_logits, int ctc_frames,
                                 int classes, int stride, const float* boundary_logits, int valid_frames, cohere_asr_align::result& r,
                                 const cohere_asr_align::params& p) {
    Impl& I = *impl;
    if (ctc_frames <= 0 || ctc_frames > MAX_FRAMES || valid_frames <= 0) return false;
    const uint32_t pitch = (uint32_t)(classes + 31) & ~31u;
    const size_t nc = (size_t)ctc_frames * pitch, nb = (size_t)valid_frames * 2;
    auto bf16 = [](float x) {   // round to nearest even (the logits are bf16 values: exact)
        const uint32_t u = f2u(x);
        return (u16)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    };
    if (nc > I.host_ctc_n) {
        I.host_ctc = I.mgr->create_bo_buffer<u16>(nc);
        I.host_ctc_n = nc;
    }
    if (nb > I.host_bnd_n) {
        I.host_bnd = I.mgr->create_bo_buffer<u16>(nb);
        I.host_bnd_n = nb;
    }
    u16* c = I.host_ctc.data();
    for (int t = 0; t < ctc_frames; t++) {
        const float* x = ctc_logits + (size_t)t * stride;
        u16* y = c + (size_t)t * pitch;
        for (int k = 0; k < classes; k++) y[k] = bf16(x[k]);
    }
    for (size_t i = 0; i < nb; i++) I.host_bnd.data()[i] = bf16(boundary_logits[i]);
    I.host_ctc.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, nc * 2, 0);
    I.host_bnd.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, nb * 2, 0);
    logits in;
    in.ctc = &I.host_ctc;
    in.pitch = pitch;
    in.frames = ctc_frames;
    in.classes = classes;
    in.boundary = &I.host_bnd;
    in.valid = valid_frames;
    return align(words, in, r, p);
}

#else   // HRX: not built

struct cohere_asr_align_npu::Impl {};
cohere_asr_align_npu::cohere_asr_align_npu(npu_app_manager*, std::mutex*) { throw std::runtime_error("cohere_asr_align_npu: not on HRX"); }
cohere_asr_align_npu::~cohere_asr_align_npu() = default;
void cohere_asr_align_npu::set_window(std::function<flm_rt::run()>) {}
double cohere_asr_align_npu::last_device_seconds() const { return 0; }
std::vector<uint32_t> cohere_asr_align_npu::last_cycles() const { return {}; }
bool cohere_asr_align_npu::align(const std::vector<cohere_asr_align::word_labels>&, const logits&, cohere_asr_align::result&,
                                 const cohere_asr_align::params&, std::vector<float>*) {
    return false;
}
bool cohere_asr_align_npu::align(const std::vector<cohere_asr_align::word_labels>&, const float*, int, int, int, const float*, int,
                                 cohere_asr_align::result&, const cohere_asr_align::params&) {
    return false;
}

#endif
