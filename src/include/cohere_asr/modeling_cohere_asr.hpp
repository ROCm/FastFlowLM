// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_cohere_asr.hpp
/// \brief Cohere Transcribe (family cohere-transcribe2) as the server's ASR model (`flm serve -a cohere-transcribe2:nano`):
///        audio bytes in any format AudioReader decodes -> transcript, timed segments and, with word times, words.
///        The engine is cohere_asr_npu (flm-dev-kit/FLM_DLL/detail/cohere_asr_npu).
#pragma once
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "device_runtime.hpp"

class npu_xclbin_manager;
class cohere_asr_npu;
namespace tokenizers {
class Tokenizer;
}

class CohereASR {
public:
    struct word {
        std::string text;
        double start = 0, end = 0;
    };
    struct segment {
        double start = 0, end = 0;
        std::string text;
        std::vector<word> words;
        bool no_space = false;   ///< Chinese or Japanese: joined to the previous segment with no space
    };
    struct result {
        std::string text;       ///< the chunks' texts joined (a space between them, none for Chinese and Japanese)
        std::string language;   ///< the requested language, empty when the model detected it
        double duration = 0;    ///< seconds of audio
        std::vector<segment> segments;
        std::vector<word> words;   ///< when timed
    };

    /// the uploaded bytes are no audio AudioReader decodes (the server answers 415)
    struct undecodable_audio : std::invalid_argument {
        using std::invalid_argument::invalid_argument;
    };

    CohereASR(flm_rt::device* device, bool enable_preemption);
    ~CohereASR();

    /// \param model_path the checkpoint folder (model.safetensors, tokenizer.json, and for word times
    ///        alignment_tokenizer/tokenizer.json: without it, timed requests get one segment per chunk)
    /// \param xclbin_dir the folder of audio_gemm.xclbin (<xclbins>/<xclbin_folder>); empty: the encoder on the host too
    /// \throws std::runtime_error when the files are missing
    void load_model(const std::string& model_path, const std::string& xclbin_dir);
    bool has_language(const std::string& language) const;
    /// the languages for an error message
    static const char* languages() { return "ar de el en es fr it ja ko nl pl pt vi zh; none to detect it"; }

    /// \param audio the uploaded file's bytes
    /// \param language two-letter code, or empty: the model detects it
    /// \param timed word times (the alignment heads), and segments cut at pauses; otherwise one segment per chunk
    /// \param on_segment each segment as soon as its chunk is done (optional)
    /// \param cancelled polled between tokens (optional)
    /// \throws undecodable_audio, or std::invalid_argument for an unsupported language
    result transcribe(const std::vector<uint8_t>& audio, const std::string& language, bool timed,
                      const std::function<void(const segment&)>& on_segment = {},
                      const std::function<bool()>& cancelled = {});

    /// timed words -> segments, cut after a word followed by a pause of 1 s, or that ends a sentence and is followed by
    /// 0.15 s (any pause once the segment is 8 s long). no_space: Chinese or Japanese, whose words (tokens) join with no
    /// space
    static std::vector<segment> group_words(const std::vector<word>& words, bool no_space = false);

private:
    flm_rt::device* device_;
    bool preemption_;
    std::unique_ptr<npu_xclbin_manager> npu_;
    std::unique_ptr<cohere_asr_npu> engine_;
    /// the word timestamp head's vocabulary, with the processor's NFKC and case folding put in front of its normalizer
    std::unique_ptr<tokenizers::Tokenizer> alignment_tokenizer_;
};
