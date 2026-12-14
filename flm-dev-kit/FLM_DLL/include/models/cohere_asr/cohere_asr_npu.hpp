// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_npu.hpp
/// \brief cohere_asr_npu: Cohere Transcribe 2 Nano (CohereLabs/cohere-transcribe-2.0-nano, transformers' cohere_asr_v2),
///        speech to text. The encoder's 24 blocks run on the NPU as one chain of calls in one hardware context
///        (cohere_enc.xclbin and cohere_enc.switches: FLM_Xclbin/cohere_asr/encoder_switches), the subsampler's products
///        in the same context; COHERE_ASR_ENCODER=gemm runs only the encoder's products there (audio_gemm.xclbin, the
///        bfp16 GEMM of FLM_Xclbin/bfp16_gemm). Features, the decoder (COHERE_ASR_DECODE_BATCH chunks at once) and the
///        word alignment (the CTC and word boundary heads, transformers' align_word_timestamps) on the host (AVX-512 BF16).
///        Weights straight from the checkpoint (model.safetensors, BF16), text from its tokenizer.json.
#pragma once
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

class npu_xclbin_manager;

class cohere_asr_npu {
public:
    /// a timed word: a word of the transcript with CTC labels (punctuation alone is added to the word before it, or to the
    /// first word), times on 10 ms frames as align_word_timestamps gives them
    struct word {
        std::string text;
        double start = 0, end = 0;   ///< seconds from the start of the recording
    };
    /// one chunk of the recording: the reference's chunking (at most 35 s, cut at the quietest 0.1 s of its last 5 s)
    struct chunk {
        double start = 0, end = 0;   ///< seconds from the start of the recording
        std::string text;
        std::vector<word> words;     ///< with options::timestamps (empty if the alignment failed: then use start and end)
        bool no_space = false;       ///< Chinese or Japanese (by language, or by script without one): texts join with no space
    };
    struct options {
        std::string language;          ///< ar de el en es fr it ja ko nl pl pt vi zh; empty: <|unklang|> (the model detects it)
        bool punctuation = true;       ///< <|pnc|> / <|nopnc|>
        bool verbatim = true;          ///< <|verbatim|> / <|clean|>
        bool timestamps = false;       ///< word times (the alignment heads); needs ctc_labels
        int max_new_tokens = 448;      ///< per chunk
        /// the CTC labels of a word: the checkpoint's alignment_tokenizer/tokenizer.json on the word after NFKC and case
        /// folding (the processor's _map_to_ctc_labels; the blank, its word-start marker, is dropped here)
        std::function<std::vector<int>(const std::string& word)> ctc_labels;
    };

    /// \param npu the NPU (nullptr: everything on the host)
    /// \param model_dir the checkpoint folder: model.safetensors, tokenizer.json
    /// \param gemm_xclbin path of audio_gemm.xclbin (ignored without npu); cohere_enc.xclbin and cohere_enc.switches are
    ///        looked for beside it (without them, or with COHERE_ASR_ENCODER=gemm, the products run on audio_gemm.xclbin)
    cohere_asr_npu(npu_xclbin_manager* npu, const std::string& model_dir, const std::string& gemm_xclbin);
    ~cohere_asr_npu();
    cohere_asr_npu(const cohere_asr_npu&) = delete;
    cohere_asr_npu& operator=(const cohere_asr_npu&) = delete;

    /// whether the model has a prompt token for this language (two-letter code)
    bool has_language(const std::string& language) const;
    /// where the encoder runs: "chain" (its blocks on the NPU, one hardware context: COHERE_ASR_ENCODER=chain, the
    /// default), "pass" (COHERE_ASR_ENCODER=pass: the whole encoder side, from the features to the decoder's cross keys /
    /// values and the alignment heads' products, as one NPU pass), "gemm" (its products on the NPU), "host";
    /// why_not_chain: why it is not the chain or the pass asked for (empty when it is)
    std::string encoder(std::string* why_not_chain = nullptr) const;
    /// where the features (log-mel) are made: "npu" (the pass's melfe app, from the samples: with the pass when the
    /// package has it; COHERE_ASR_MEL_NPU=0: not) or "host"; why_not_npu: why not, when the pass runs and they are not
    std::string features(std::string* why_not_npu = nullptr) const;
    /// where the word alignment runs: "npu" (COHERE_ASR_ALIGN=npu and cohere_align.xclbin beside audio_gemm.xclbin;
    /// a chunk past the kernel's limits still aligns on the host) or "host"; why_not_npu: why it is not the NPU
    std::string aligner(std::string* why_not_npu = nullptr) const;
    /// where the decoder's steps run: "npu" (COHERE_ASR_DECODER=npu and cohere_dec.xclbin / .switches beside
    /// audio_gemm.xclbin: COHERE_ASR_DECODE_BATCH chunks per step, the control loop on the host) or "host"
    std::string decoder(std::string* why_not_npu = nullptr) const;
    /// the sample rate transcribe() takes
    static constexpr int sample_rate = 16000;

    /// \param samples mono, 16 kHz, [-1, 1]
    /// \param on_chunk called with each chunk as soon as it is transcribed (optional)
    /// \param cancelled polled between tokens (optional): true stops, and the chunks so far are returned
    /// \return the chunks in order; the transcript is their texts joined with a space (none when no_space)
    std::vector<chunk> transcribe(const float* samples, size_t n, const options& opt,
                                  const std::function<void(const chunk&)>& on_chunk = {},
                                  const std::function<bool()>& cancelled = {});

    /// seconds spent in the last transcribe(): features, encoder, decoder, alignment
    struct timing {
        double features = 0, encoder = 0, decoder = 0, alignment = 0;
        int tokens = 0;
    };
    timing last_timing() const;

private:
    struct Impl;
    Impl* impl_;
};
