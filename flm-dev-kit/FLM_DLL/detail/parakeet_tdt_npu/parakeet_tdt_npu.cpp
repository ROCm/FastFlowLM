// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_npu.cpp
/// \brief parakeet_tdt_npu: the engine's public class (include/models/parakeet_tdt/parakeet_tdt_npu.hpp) over the pieces in
///        audio/ and decoder/.
#include "models/parakeet_tdt/parakeet_tdt_npu.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>

#include "audio/parakeet_tdt_common.hpp"
#include "audio/parakeet_tdt_encoder.hpp"
#include "audio/parakeet_tdt_mel.hpp"
#include "decoder/parakeet_tdt_decoder.hpp"
#include "decoder/parakeet_tdt_tokenizer.hpp"
#include "npu/parakeet_tdt_enc_npu.hpp"

namespace {
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

std::string strip(const std::string& s) {
    const auto ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

/// PARAKEET_ENCODER: npu (default on Linux with XRT) or host
std::string encoder_mode() {
    const char* e = std::getenv("PARAKEET_ENCODER");
    if (e && *e) return e;
#if defined(__linux__) && !defined(FLM_USE_HRX)
    return "npu";
#else
    return "host";
#endif
}
}  // namespace

struct parakeet_tdt_npu::Impl {
    std::mutex mu;
    std::unique_ptr<parakeet_tdt_mel> mel;
    std::unique_ptr<parakeet_tdt_encoder> enc;
    std::unique_ptr<parakeet_tdt_enc_npu> enc_npu;   // the blocks on the array; null: host encoder
    std::string why_not_npu_encoder;
    bool told_long = false;
    std::unique_ptr<parakeet_tdt_decoder> dec;
    std::unique_ptr<parakeet_tdt_tokenizer> tok;
    double frame_s = 0.08;   // seconds per encoder frame
    timing t;
};

parakeet_tdt_npu::parakeet_tdt_npu(npu_xclbin_manager* npu, const std::string& model_dir, const std::string& xclbin_dir) {
    namespace fs = std::filesystem;
    const fs::path dir(model_dir);
    const fs::path weights = dir / "model.safetensors", config = dir / "config.json", tokenizer = dir / "tokenizer.json",
                   processor = dir / "processor_config.json";
    for (const fs::path& p : {weights, config, tokenizer})
        if (!fs::exists(p)) throw std::runtime_error("parakeet_tdt_npu: " + p.string() + " not found");
    auto I = std::make_unique<Impl>();
    const parakeet_tdt_mel_config mc = parakeet_tdt_mel_config::load(processor.string());
    I->mel = std::make_unique<parakeet_tdt_mel>(mc);
    {
        const parakeet_tdt_cpu::safetensors_file f(weights.string());
        I->enc = std::make_unique<parakeet_tdt_encoder>(f, parakeet_tdt_encoder_config::load(config.string()));
        I->dec = std::make_unique<parakeet_tdt_decoder>(f, parakeet_tdt_decoder_config::load(config.string()));
        const std::string mode = encoder_mode();
        const fs::path xclbin = fs::path(xclbin_dir) / "block_fused.xclbin";
        if (mode != "npu" && mode != "host") throw std::runtime_error("parakeet_tdt_npu: PARAKEET_ENCODER is npu or host");
#if defined(__linux__) && !defined(FLM_USE_HRX)
        const char* untested = "";
#else
        const char* untested = "the NPU encoder is tested on Linux with XRT only (PARAKEET_ENCODER=npu to try it)";
#endif
        if (mode == "host") I->why_not_npu_encoder = std::getenv("PARAKEET_ENCODER") ? "PARAKEET_ENCODER=host" : untested;
        else if (!npu) I->why_not_npu_encoder = "no NPU";
        else if (xclbin_dir.empty() || !fs::exists(xclbin)) I->why_not_npu_encoder = "no " + xclbin.string();
        else {
            try {
                I->enc_npu = std::make_unique<parakeet_tdt_enc_npu>(npu, xclbin.string(), f, *I->enc);
            } catch (const std::exception& ex) {
                I->enc_npu.reset();
                I->why_not_npu_encoder = ex.what();
            }
        }
        if (!I->enc_npu && mode == "npu")
            std::fprintf(stderr, "parakeet_tdt: encoder on the host (%s)\n", I->why_not_npu_encoder.c_str());
    }
    if (I->enc->config().joint_dim != I->dec->config().hidden) throw std::runtime_error("parakeet_tdt_npu: joint sizes differ");
    I->tok = std::make_unique<parakeet_tdt_tokenizer>(tokenizer.string());
    I->frame_s = 8.0 * mc.hop / mc.sample_rate;
    impl_ = I.release();
}

parakeet_tdt_npu::~parakeet_tdt_npu() { delete impl_; }

std::string parakeet_tdt_npu::encoder(std::string* why_not_npu) const {
    if (why_not_npu) *why_not_npu = impl_->why_not_npu_encoder;
    return impl_->enc_npu ? "npu" : "host";
}

std::string parakeet_tdt_npu::decoder(std::string* why_not_npu) const {
    if (why_not_npu) *why_not_npu = "the NPU decoder is not built yet";
    return "host";
}

parakeet_tdt_npu::timing parakeet_tdt_npu::last_timing() const { return impl_->t; }

std::vector<parakeet_tdt_npu::chunk> parakeet_tdt_npu::transcribe(const float* samples, size_t n, const options& opt,
                                                                  const std::function<void(const chunk&)>& on_chunk,
                                                                  const std::function<bool()>& cancelled) {
    Impl& I = *impl_;
    std::lock_guard<std::mutex> lock(I.mu);
    I.t = {};
    std::vector<chunk> out;
    if (n == 0) return out;
    const int blank = I.dec->config().blank;
    for (const auto& [b, e] : I.mel->chunks(samples, n)) {
        if (cancelled && cancelled()) break;
        chunk c;
        c.start = (double)b / sample_rate;
        c.end = (double)e / sample_rate;
        auto t0 = clk::now();
        const std::vector<float> f = I.mel->features(samples + b, e - b);
        const int frames = I.mel->frames(e - b);
        I.t.features += since(t0);
        t0 = clk::now();
        parakeet_tdt_encoder::output o;
        bool done = false;
        if (I.enc_npu && parakeet_tdt_frames(frames) > parakeet_tdt_enc_npu::max_frames) {
            if (!I.told_long)
                std::fprintf(stderr, "parakeet_tdt: chunks over %d encoder frames run on the host (PARAKEET_MAX_CHUNK_S above 30)\n",
                             parakeet_tdt_enc_npu::max_frames);
            I.told_long = true;
        } else if (I.enc_npu) {
            try {
                I.enc_npu->encode(f.data(), frames, o);
                done = true;
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "parakeet_tdt: %s; the encoder runs on the host from now on\n", ex.what());
                I.why_not_npu_encoder = ex.what();
                I.enc_npu.reset();
            }
        }
        if (!done) I.enc->encode(f.data(), frames, o);
        I.t.encoder += since(t0);
        I.t.frames += o.frames;
        t0 = clk::now();
        const auto steps = I.dec->greedy(o.joint_enc.data(), o.frames, cancelled);
        I.t.decoder += since(t0);
        if (cancelled && cancelled()) break;
        I.t.steps += (int)steps.size();
        std::vector<int> ids, ts, ds;
        for (const auto& s : steps)
            if (s.token != blank) {
                ids.push_back(s.token);
                ts.push_back(s.t);
                ds.push_back(s.duration);
            }
        I.t.tokens += (int)ids.size();
        c.text = strip(I.tok->decode(ids));
        if (opt.timestamps)
            for (const auto& w : I.tok->words(ids, ts, ds))
                c.words.push_back(word{w.text, c.start + w.start * I.frame_s, c.start + w.end * I.frame_s});
        out.push_back(std::move(c));
        if (on_chunk) on_chunk(out.back());
    }
    return out;
}
