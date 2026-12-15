// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_decoder.cpp
/// \brief Host TDT decoder (see the header).
#include "parakeet_tdt_decoder.hpp"

#include <immintrin.h>

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "../audio/parakeet_tdt_common.hpp"
#include "../audio/parakeet_tdt_gemm.hpp"
#include "nlohmann/json.hpp"

using namespace parakeet_tdt_cpu;

parakeet_tdt_decoder_config parakeet_tdt_decoder_config::load(const std::string& path) {
    parakeet_tdt_decoder_config c;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("parakeet_tdt: cannot open " + path);
    const nlohmann::json j = nlohmann::json::parse(in);
    c.hidden = j.value("decoder_hidden_size", c.hidden);
    c.layers = j.value("num_decoder_layers", c.layers);
    c.vocab = j.value("vocab_size", c.vocab);
    c.blank = j.value("blank_token_id", c.blank);
    if (j.contains("durations")) c.durations = j["durations"].get<std::vector<int>>();
    c.max_symbols = j.value("max_symbols_per_step", c.max_symbols);
    if (j.value("hidden_act", std::string("relu")) != "relu") throw std::runtime_error("parakeet_tdt: joint activation must be relu");
    if (c.hidden % 16 || c.durations.empty() || c.blank < 0 || c.blank >= c.vocab)
        throw std::runtime_error("parakeet_tdt: unsupported decoder shape");
    return c;
}

struct parakeet_tdt_decoder::Impl {
    std::vector<uint16_t> embedding;   // [vocab][hidden] bf16
    std::vector<packed_bf16> lstm;     // per layer [W_ih | W_hh]: [4 hidden][2 hidden]
    std::vector<std::vector<float>> lstm_b;   // b_ih + b_hh
    packed_bf16 proj, head;
    std::vector<float> proj_b, head_b;
};

parakeet_tdt_decoder::parakeet_tdt_decoder(const safetensors_file& f, const parakeet_tdt_decoder_config& cfg) : cfg_(cfg) {
    impl_ = new Impl();
    Impl& I = *impl_;
    const int Hd = cfg_.hidden, G = 4 * Hd;
    const st_tensor& e = f.get("decoder.embedding.weight");
    if (e.numel() != (size_t)cfg_.vocab * Hd) throw std::runtime_error("parakeet_tdt: decoder.embedding.weight has the wrong size");
    I.embedding.assign(e.bits(), e.bits() + e.numel());
    for (int l = 0; l < cfg_.layers; l++) {
        const std::string L = std::to_string(l);
        const st_tensor& wi = f.get("decoder.lstm.weight_ih_l" + L);
        const st_tensor& wh = f.get("decoder.lstm.weight_hh_l" + L);
        if (wi.numel() != (size_t)G * Hd || wh.numel() != (size_t)G * Hd) throw std::runtime_error("parakeet_tdt: LSTM weights have the wrong size");
        std::vector<uint16_t> both((size_t)G * 2 * Hd);
        for (int r = 0; r < G; r++) {
            std::copy(wi.bits() + (size_t)r * Hd, wi.bits() + (size_t)(r + 1) * Hd, both.begin() + (size_t)r * 2 * Hd);
            std::copy(wh.bits() + (size_t)r * Hd, wh.bits() + (size_t)(r + 1) * Hd, both.begin() + (size_t)r * 2 * Hd + Hd);
        }
        I.lstm.push_back(pack_bf16(both.data(), 2 * Hd, G, 2 * Hd));
        std::vector<float> b = f.f32("decoder.lstm.bias_ih_l" + L);
        const std::vector<float> bh = f.f32("decoder.lstm.bias_hh_l" + L);
        for (int i = 0; i < G; i++) b[i] += bh[i];
        I.lstm_b.push_back(std::move(b));
    }
    I.proj = pack_bf16(f.get("decoder.decoder_projector.weight").bits(), Hd, Hd, Hd);
    I.proj_b = f.f32("decoder.decoder_projector.bias");
    I.head = pack_bf16(f.get("joint.head.weight").bits(), Hd, outputs(), Hd);
    I.head_b = f.f32("joint.head.bias");
    if ((int)I.head_b.size() != outputs()) throw std::runtime_error("parakeet_tdt: joint.head has the wrong size");
}

parakeet_tdt_decoder::~parakeet_tdt_decoder() { delete impl_; }

void parakeet_tdt_decoder::start(state& s) const {
    const size_t n = (size_t)cfg_.layers * cfg_.hidden;
    s.h.assign(n, 0.f);
    s.c.assign(n, 0.f);
    s.lstm_out.assign(cfg_.hidden, 0.f);
    s.dec_out.assign(cfg_.hidden, 0.f);
    predict(s, cfg_.blank);
}

void parakeet_tdt_decoder::predict(state& s, int token) const {
    const Impl& I = *impl_;
    const int Hd = cfg_.hidden;
    if (token < 0 || token >= cfg_.vocab) throw std::out_of_range("parakeet_tdt: token id out of range");
    static thread_local std::vector<float> xh, gates;
    xh.resize((size_t)2 * Hd);
    gates.resize((size_t)4 * Hd);
    const uint16_t* emb = I.embedding.data() + (size_t)token * Hd;
    for (int i = 0; i < Hd; i++) xh[i] = bf2f(emb[i]);
    for (int l = 0; l < cfg_.layers; l++) {
        float* h = s.h.data() + (size_t)l * Hd;
        float* c = s.c.data() + (size_t)l * Hd;
        std::copy(h, h + Hd, xh.begin() + Hd);
        gemv(xh.data(), I.lstm[l], I.lstm_b[l].data(), gates.data());
        // gate order i, f, g, o (PyTorch)
        const float* gi = gates.data();
        const float* gf = gi + Hd;
        const float* gg = gf + Hd;
        const float* go = gg + Hd;
        for (int k = 0; k < Hd; k += 16) {
            const __m512 i_ = simd::sigmoid(_mm512_loadu_ps(gi + k));
            const __m512 f_ = simd::sigmoid(_mm512_loadu_ps(gf + k));
            const __m512 g_ = simd::tanh(_mm512_loadu_ps(gg + k));
            const __m512 o_ = simd::sigmoid(_mm512_loadu_ps(go + k));
            const __m512 cn = _mm512_add_ps(_mm512_mul_ps(f_, _mm512_loadu_ps(c + k)), _mm512_mul_ps(i_, g_));
            _mm512_storeu_ps(c + k, cn);
            _mm512_storeu_ps(h + k, _mm512_mul_ps(o_, simd::tanh(cn)));
        }
        std::copy(h, h + Hd, xh.begin());
    }
    std::copy(xh.begin(), xh.begin() + Hd, s.lstm_out.begin());
    gemv(s.lstm_out.data(), I.proj, I.proj_b.data(), s.dec_out.data());
}

void parakeet_tdt_decoder::joint(const float* enc_row, const state& s, float* logits) const {
    const int Hd = cfg_.hidden;
    static thread_local std::vector<float> hid;
    hid.resize(Hd);
    for (int k = 0; k < Hd; k += 16) {
        const __m512 v = _mm512_add_ps(_mm512_loadu_ps(enc_row + k), _mm512_loadu_ps(s.dec_out.data() + k));
        _mm512_storeu_ps(hid.data() + k, _mm512_max_ps(v, _mm512_setzero_ps()));
    }
    gemv(hid.data(), impl_->head, impl_->head_b.data(), logits);
}

void parakeet_tdt_decoder::pick(const float* logits, int& token, int& duration) const {
    token = 0;
    for (int i = 1; i < cfg_.vocab; i++)
        if (logits[i] > logits[token]) token = i;
    int di = 0;
    const int nd = (int)cfg_.durations.size();
    for (int i = 1; i < nd; i++)
        if (logits[cfg_.vocab + i] > logits[cfg_.vocab + di]) di = i;
    duration = cfg_.durations[di];
    if (token == cfg_.blank && duration == 0) duration = 1;
}

std::vector<parakeet_tdt_decoder::step> parakeet_tdt_decoder::greedy(const float* joint_enc, int frames,
                                                                     const std::function<bool()>& cancelled,
                                                                     std::vector<float>* logits, bool* capped) const {
    std::vector<step> steps;
    if (capped) *capped = false;
    if (frames <= 0) return steps;
    const int Hd = cfg_.hidden, NO = outputs();
    const int64_t max_steps = (int64_t)cfg_.max_symbols * frames - 1;
    state s;
    start(s);
    static thread_local std::vector<float> lg;
    lg.resize(NO);
    if (logits) logits->clear();
    int t = 0, prev = cfg_.blank;
    while (t < frames && (int64_t)steps.size() < max_steps) {
        if (cancelled && cancelled()) break;
        joint(joint_enc + (size_t)t * Hd, s, lg.data());
        step st;
        st.t = t;
        st.prev = prev;
        pick(lg.data(), st.token, st.duration);
        steps.push_back(st);
        if (logits) logits->insert(logits->end(), lg.begin(), lg.end());
        if (st.token != cfg_.blank) {
            predict(s, st.token);
            prev = st.token;
        }
        t += st.duration;
    }
    if (capped) *capped = t < frames && (int64_t)steps.size() >= max_steps;
    return steps;
}
