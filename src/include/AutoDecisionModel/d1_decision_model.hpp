// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_decision_model.hpp
/// \brief D1DecisionModel: System One decisions (`POST /v1/systemone`) from a LiquidAI d1 checkpoint (d1-omni:2b).
/// \note  The d1 contract (decision/d1_contract.hpp) builds every sequence and answer slot of a request; the engine
///        (d1_npu, in the lfm3_npu library) runs them in one pass and returns the final-norm hidden rows at the slots
///        (and at the state positions of a read); the host head scores them: option codes over their rows of the tied
///        embedding, reads by the parameter-free pointer (q.k / sqrt(D) over the state rows).
///        Pictures (vision_weight.q4nx) are decoded and cut into patches on the host as the package's processor does,
///        encoded by the engine's vision tower, and their rows replace the `<|image|>` tokens of their markup (d1-3B:
///        LFM2-VL's tiles and thumbnail, their rows the `<image>` runs of the tile markup).
///        Audio clips and spoken questions (audio_weight.q4nx) are decoded, averaged to mono and resampled to 16 kHz on
///        the host as the package's media code does, encoded by the engine's audio tower (log-mel and downsampler on
///        the host), and their rows replace the `<|audio|>` tokens of their markup.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "decision/d1_contract.hpp"
#include "image/image_reader.hpp"
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"

class d1_npu;
class Tokenizer;
struct DecisionReply;

class D1DecisionModel {
public:
    /// The longest sequence one question set makes (state + its questions); a longer one is refused (422).
    static constexpr int MAX_INPUT_TOKENS = 32768;
    /// Padded rows one engine pass takes; a request's sequences beyond it run in further passes.
    static constexpr int PASS_ROWS = 32768;
    /// A picture's file or decoded data, and its pixels before any resize (this server's limits).
    static constexpr long long MAX_IMAGE_BYTES = 32000000;
    static constexpr long long MAX_IMAGE_SOURCE_PIXELS = 16000000;
    /// An audio clip's file or decoded data (this server's limit; its tokens are bounded by MAX_INPUT_TOKENS too).
    static constexpr long long MAX_AUDIO_BYTES = 256000000;
    /// The audio tower's sampling rate (the package's feature extractor, checked at load).
    static constexpr int AUDIO_RATE = 16000;

    /// A media item's rows in the sequences that hold it: `rows` rows of hidden_size() bf16 at `data`, in place of
    /// the run of `token` its markup holds; with `runs`, in place of that many runs of these lengths (an LFM2-VL
    /// picture's tiles and thumbnail), in order.
    struct MediaRows {
        int token = -1;
        int rows = 0;
        const bf16* data = nullptr;
        std::vector<int> runs;
    };
    /// keyed by (MediaRef.question, MediaRef.index)
    using MediaMap = std::map<std::pair<int, size_t>, MediaRows>;

    D1DecisionModel(flm_rt::device* npu_device_inst, std::string model_tag);
    ~D1DecisionModel();

    /// A package directory: config.json (d1_* keys), tokenizer.json, tokenizer_config.json, calibration.json,
    /// model.q4nx and the xclbins of its folder; with vision_weight.q4nx and processor_config.json, pictures too;
    /// with audio_weight.q4nx and processor_config.json, audio clips and spoken questions too. xclbin_folder: the
    /// catalog's folder of kernels when the tag runs another package's (d1:2b runs D1-Omni-2B-NPU2's).
    void load_model(const std::string& model_path, bool enable_preemption, const std::string& xclbin_folder = {});
    /// One `POST /v1/systemone` body -> 200 {"model", "answers", "usage"}, or 422 {"detail": message} for what the package
    /// refuses with its own message.
    DecisionReply system_one(const std::string& raw_body);
    void warmup();

    const std::string& model_tag() const { return tag_; }
    nlohmann::json modalities() const;
    std::vector<std::string> question_types() const;

    /// The scores of a plan's slots from the engine (the contract's Logits); `media`: the rows of its media items.
    /// Public for the rig.
    flm::d1::Logits score(const flm::d1::Plan& plan, const MediaMap& media = {});

private:
    flm_rt::device* npu_device_inst_ = nullptr;
    std::string tag_;
    std::unique_ptr<npu_xclbin_manager> npu_;
    std::unique_ptr<LM_Config> config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<d1_npu> engine_;
    std::unique_ptr<flm::d1::Contract> contract_;
    std::vector<std::string> token_bytes_;   //!< each token's bytes (an added token's content)
    int hidden_ = 0;
    std::mutex turn_;                        //!< one request on the device at a time

    // pictures
    struct Picture {
        struct Crop {
            int grid_h = 0, grid_w = 0;
            std::vector<bf16> patches;
        };
        std::vector<Crop> crops;   //!< one; or (LFM2-VL) rows x cols tiles, row-major, then the thumbnail
        int rows = 0, cols = 0;
    };
    bool vision_ = false;
    bool lfm2vl_ = false;                    //!< the package's processor is LFM2-VL's (d1-3B)
    int image_token_ = -1;
    long long vision_max_pixels_ = 1638400;  //!< config.json d1_vision_max_pixels: the cap before the processor
    int min_pixels_ = 65536, max_pixels_ = 2097152;  //!< the processor's resize bounds
    ImageReader image_reader_;
    /// A picture item's bytes (a file path, or base64 data), decoded, capped and cut into patches.
    Picture picture(const flm::d1::Media& m);

    // audio
    bool audio_ = false;
    int audio_token_ = -1;
    /// An audio item (a clip or a spoken question): a file path, base64 data, or a waveform with its sampling_rate,
    /// decoded, averaged to mono and resampled to 16 kHz.
    std::vector<float> clip(const flm::d1::Media& m);
};
