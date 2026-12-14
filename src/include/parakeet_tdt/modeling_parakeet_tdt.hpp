// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_parakeet_tdt.hpp
/// \brief Parakeet-TDT (family parakeet-tdt-v2) as the server's ASR model (`flm serve -a parakeet-tdt-v2:0.6b`):
///        audio bytes in any format AudioReader decodes -> English transcript, timed segments and word times.
///        The engine is parakeet_tdt_npu (flm-dev-kit/FLM_DLL/detail/parakeet_tdt_npu).
#pragma once
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "device_runtime.hpp"

class npu_xclbin_manager;
class parakeet_tdt_npu;

class ParakeetASR {
public:
    struct word {
        std::string text;
        double start = 0, end = 0;
    };
    struct segment {
        double start = 0, end = 0;
        std::string text;
        std::vector<word> words;
        bool no_space = false;   ///< always false (English); the same fields as CohereASR::segment
    };
    struct result {
        std::string text;       ///< the chunks' texts joined with a space
        std::string language;   ///< always "en"
        double duration = 0;    ///< seconds of audio
        std::vector<segment> segments;
        std::vector<word> words;   ///< when timed
    };

    /// the uploaded bytes are no audio AudioReader decodes (the server answers 415)
    struct undecodable_audio : std::invalid_argument {
        using std::invalid_argument::invalid_argument;
    };

    ParakeetASR(flm_rt::device* device, bool enable_preemption);
    ~ParakeetASR();

    /// \param model_path the package folder (model.safetensors, config.json, processor_config.json, tokenizer.json)
    /// \param xclbin_dir the folder of block_fused.xclbin, dec_loop.xclbin, dec_loop_e.xclbin
    ///        (<xclbins>/<xclbin_folder>); empty: everything on the host
    /// \throws std::runtime_error when the files are missing
    void load_model(const std::string& model_path, const std::string& xclbin_dir);
    /// English only: "en" or "english" in any case, or empty
    bool has_language(const std::string& language) const;
    /// the languages for an error message
    static const char* languages() { return "English only: en or english, or none"; }

    /// \param audio the uploaded file's bytes
    /// \param language "en" or "english" in any case, or empty
    /// \param timed word times and segments cut at sentence ends; otherwise one segment per chunk
    /// \param on_segment each segment as soon as its chunk is done (optional)
    /// \param cancelled polled between decoder steps (optional)
    /// \throws undecodable_audio, or std::invalid_argument for another language
    result transcribe(const std::vector<uint8_t>& audio, const std::string& language, bool timed,
                      const std::function<void(const segment&)>& on_segment = {},
                      const std::function<bool()>& cancelled = {});

    /// timed words -> segments, cut after a word that ends a sentence (. ? !), as NeMo cuts Parakeet's segments
    static std::vector<segment> group_words(const std::vector<word>& words);

private:
    flm_rt::device* device_;
    bool preemption_;
    std::unique_ptr<npu_xclbin_manager> npu_;
    std::unique_ptr<parakeet_tdt_npu> engine_;
};
