// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_npu.hpp
/// \brief parakeet_tdt_npu: NVIDIA Parakeet-TDT-0.6B-v2 (English) and -v3 (25 European languages) (transformers'
///        ParakeetForTDT), speech to text with word times. A FastConformer encoder (24 blocks, rel_pos attention) and a TDT decoder (LSTM predictor, joint with token
///        and duration heads). Features on the host; encoder blocks on the NPU (or the host); greedy TDT loop on the NPU on Linux XRT
///        (or the host with PARAKEET_DECODER=host).
///        Weights from the package's model.safetensors (bf16 matrices, fp32 vectors), text from its tokenizer.json.
#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

class npu_xclbin_manager;

class parakeet_tdt_npu {
public:
    /// a word of the transcript; punctuation stays with the word before it
    struct word {
        std::string text;
        double start = 0, end = 0;   ///< seconds from the start of the recording
    };
    /// one chunk of the recording (at most PARAKEET_MAX_CHUNK_S seconds, cut at the quietest 0.1 s of its last 5 s)
    struct chunk {
        double start = 0, end = 0;   ///< seconds from the start of the recording
        std::string text;
        std::vector<word> words;     ///< with options::timestamps
    };
    struct options {
        bool timestamps = true;   ///< word times (from the TDT frames and durations, 80 ms per frame)
    };

    /// \param npu the NPU (nullptr: everything on the host)
    /// \param model_dir the package folder: model.safetensors, config.json, processor_config.json, tokenizer.json
    /// \param xclbin_dir the folder of block_fused.xclbin and dec_loop.xclbin, dec_loop_e.xclbin (v2) or dec_loop_v3.xclbin (v3)
    parakeet_tdt_npu(npu_xclbin_manager* npu, const std::string& model_dir, const std::string& xclbin_dir = {});
    ~parakeet_tdt_npu();
    parakeet_tdt_npu(const parakeet_tdt_npu&) = delete;
    parakeet_tdt_npu& operator=(const parakeet_tdt_npu&) = delete;

    /// where the encoder runs ("npu" or "host"); why_not_npu: why not on the NPU
    std::string encoder(std::string* why_not_npu = nullptr) const;
    /// where the decoder runs ("host", or "npu (b)", "npu (a)", "npu (e)"); why_not_npu: why not on the NPU
    std::string decoder(std::string* why_not_npu = nullptr) const;
    /// the sample rate transcribe() takes
    static constexpr int sample_rate = 16000;

    /// seconds spent in one transcribe(): features, encoder (with the joint's encoder projection), decoder
    struct timing {
        double features = 0, encoder = 0, decoder = 0;
        int frames = 0;   ///< encoder frames
        int steps = 0;    ///< decoder steps (joint evaluations)
        int tokens = 0;   ///< emitted tokens (predictor steps)
    };

    /// \param samples mono, 16 kHz, [-1, 1]
    /// \param on_chunk called with each chunk as soon as it is transcribed (optional)
    /// \param cancelled polled between decoder steps (optional): true stops, and the chunks so far are returned
    /// \param timing_out this call's timing (optional; calls from several threads each get their own)
    /// \return the chunks in order; the transcript is their texts joined with a space
    std::vector<chunk> transcribe(const float* samples, size_t n, const options& opt,
                                  const std::function<void(const chunk&)>& on_chunk = {},
                                  const std::function<bool()>& cancelled = {}, timing* timing_out = nullptr);

private:
    struct Impl;
    Impl* impl_;
};
