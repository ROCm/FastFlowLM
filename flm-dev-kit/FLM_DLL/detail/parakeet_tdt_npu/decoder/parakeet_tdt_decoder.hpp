// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_decoder.hpp
/// \brief Parakeet-TDT decoder on the host: the predictor (embedding, 2-layer LSTM, decoder_projector), the joint
///        (head(relu(enc + dec)) -> token and duration logits) and the greedy TDT loop of transformers 5.17:
///        start on the blank id; token and duration are separate argmaxes; blank with duration 0 advances 1 frame; a
///        token with duration 0 stays on its frame (no per-frame symbol limit); only tokens advance the predictor; stop at
///        the last frame or after max_symbols * frames - 1 steps. fp32 math, bf16 matrices widened exactly.
#pragma once
#include <functional>
#include <string>
#include <vector>

namespace parakeet_tdt_cpu {
struct safetensors_file;
}

struct parakeet_tdt_decoder_config {
    int hidden = 640;
    int layers = 2;
    int vocab = 1025;   ///< tokens including the blank
    int blank = 1024;
    std::vector<int> durations = {0, 1, 2, 3, 4};
    int max_symbols = 10;
    /// config.json's decoder fields (missing ones keep their defaults)
    static parakeet_tdt_decoder_config load(const std::string& config_json);
};

class parakeet_tdt_decoder {
public:
    parakeet_tdt_decoder(const parakeet_tdt_cpu::safetensors_file& weights, const parakeet_tdt_decoder_config& cfg = {});
    ~parakeet_tdt_decoder();
    parakeet_tdt_decoder(const parakeet_tdt_decoder&) = delete;
    parakeet_tdt_decoder& operator=(const parakeet_tdt_decoder&) = delete;

    /// the predictor's state: h, c [layers][hidden], the top layer's output and its projection (the joint's decoder half)
    struct state {
        std::vector<float> h, c, lstm_out, dec_out;
    };
    /// zero state, then the predictor on the blank id (the start token)
    void start(state& s) const;
    /// the predictor on one token
    void predict(state& s, int token) const;
    /// logits [vocab + durations] of one frame of the projected encoder output (enc_row [hidden]) with the state's dec_out
    void joint(const float* enc_row, const state& s, float* logits) const;

    struct step {
        int t = 0, prev = 0, token = 0, duration = 0;
    };
    /// the greedy loop over joint_enc [frames][hidden]; logits (when given) gets every step's [vocab + durations];
    /// cancelled is polled once per step. capped: the loop stopped on the step cap.
    std::vector<step> greedy(const float* joint_enc, int frames, const std::function<bool()>& cancelled = {},
                             std::vector<float>* logits = nullptr, bool* capped = nullptr) const;
    /// argmax of the token logits and of the duration logits, with the blank rule (blank + duration 0 -> 1)
    void pick(const float* logits, int& token, int& duration) const;

    const parakeet_tdt_decoder_config& config() const { return cfg_; }
    int outputs() const { return cfg_.vocab + (int)cfg_.durations.size(); }

private:
    struct Impl;
    Impl* impl_;
    parakeet_tdt_decoder_config cfg_;
};
