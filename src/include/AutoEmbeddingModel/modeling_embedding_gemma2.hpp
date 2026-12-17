// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_embedding_gemma2.hpp
/// \brief EmbeddingGemma2: google/embeddinggemma-2 (text, images and audio, interleaved, in one embedding)
#pragma once

#include "auto_embedding_model.hpp"
#include "image/image_reader.hpp"
#include "models/embedding_gemma2/flm/aie2p/embedding_gemma2_npu.hpp"

class EmbeddingGemma2 : public AutoEmbeddingModel {
public:
    /// the input's token ids, media soft tokens included, with the rows the media fill
    struct Sequence {
        std::vector<int> ids;
        std::vector<eg2_embed_span> spans;
        std::vector<float> media;   // [media rows][512], what the spans point into
    };

    static constexpr int kMaxTokens = 8192;
    static constexpr uint32_t kNativeDim = 768;
    static constexpr int kHidden = 512;
    static constexpr int kBos = 2, kEos = 1;
    static constexpr int kBoi = 255999, kImage = 258880, kEoi = 258882;
    static constexpr int kBoa = 256000, kAudio = 258881, kEoa = 258883;
    static constexpr unsigned kImageSoftTokens = 280;    // processor max_soft_tokens
    static constexpr unsigned kAudioSoftTokens = 750;    // processor audio_seq_length
    static constexpr int kAudioRate = 16000;
    static constexpr double kMaxAudioSeconds = 30.0;     // the feature extractor truncates to 480000 samples

    /// \brief the task prefix of embeddinggemma-2's prompts; "none" adds nothing
    static std::string task_prefix(const std::string& task);

    EmbeddingGemma2(flm_rt::device* npu_device_inst);
    ~EmbeddingGemma2();

    void load_model(std::string model_path, json model_info, bool enable_preemption = false) override;
    EmbeddingResult embed(const json& request,
                          std::function<bool()> cancelled = [] { return false; },
                          EmbeddingPolicy policy = EmbeddingPolicy::Legacy) override;

    /// \brief the sequence an input item stands for: a string, {"text", "task", "title"} or {"content": [parts],
    ///        "task"}, parts of type text, image_url (a data URI or base64) and input_audio (base64)
    Sequence build_sequence(const json& input, EmbeddingPolicy policy);

protected:
    embedding_gemma2_npu* engine = nullptr;

    // the engine calls, virtual so the request test can stand in for the NPU
    virtual std::vector<float> run(const Sequence& seq);
    virtual std::vector<float> encode_images(const eg2_image_payload_t& images);
    virtual std::vector<float> encode_audios(const eg2_audio_payload_t& audios);
    virtual bool has_vision() const;
    virtual bool has_audio() const;

private:
    ImageReader image_reader;
    void add_image(const std::string& url, eg2_image_payload_t& payload);
    void add_audio(const std::string& data, eg2_audio_payload_t& payload);
};
