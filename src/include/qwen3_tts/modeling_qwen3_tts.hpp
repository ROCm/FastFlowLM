// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen3_tts.hpp
/// \brief Qwen3-TTS (family qwen3-tts) behind `flm tts`, `flm serve <tts tag>`, `--tts <tag>` and POST /v1/audio/speech:
///        text -> 24 kHz mono speech. The engine is qwen3_tts_npu (flm-dev-kit/FLM_DLL/detail/qwen3_tts_npu); this class
///        tokenizes, checks the request and turns the samples into WAV or 16-bit PCM bytes.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "device_runtime.hpp"

class npu_xclbin_manager;
class qwen3_tts_npu;
class Tokenizer;

class Qwen3TTS {
public:
    static constexpr int sample_rate = 24000;
    static constexpr const char* default_voice = "vivian";
    /// OpenAI's limit on `input`, in characters (code points)
    static constexpr size_t max_input_chars = 4096;
    /// Base voice clone: the reference clip's length limits (seconds, after decoding)
    static constexpr double max_ref_seconds = 30.0;
    static constexpr double min_ref_seconds = 0.5;

    /// a bad request (HTTP 400); param names the field
    struct request_error : std::invalid_argument {
        std::string param;
        request_error(const std::string& message, std::string field)
            : std::invalid_argument(message), param(std::move(field)) {}
    };
    /// the caller's cancelled() said stop
    struct cancelled_error : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    struct options {
        std::string text;
        std::string voice;                 ///< CustomVoice; empty: default_voice
        std::string instructions;          ///< CustomVoice style instruction; empty: none
        std::string language = "auto";     ///< "auto" or one of languages(), any case
        uint64_t seed = 0;
        std::optional<bool> do_sample;
        std::optional<float> temperature, top_p, repetition_penalty;
        std::optional<int> top_k;
        std::optional<int> max_new_tokens;   ///< frames (80 ms each); capped at the context
        std::string ref_audio;             ///< Base: the reference clip as a WAV / FLAC / MP3 file (bytes)
        std::string ref_text;              ///< Base: the clip's transcript -> ICL clone; empty: x-vector-only clone
        bool x_vector_only = false;        ///< Base: x-vector-only clone even with ref_text
    };

    struct result {
        std::vector<float> samples;
        int frames = 0;
        int prompt_rows = 0;
        int input_tokens = 0;
        int max_frames = 0;           ///< the frame limit this request ran with
        bool capped = false;          ///< the request (or generation_config.json) asked for more frames than the context holds
        bool ended = false;           ///< the model ended the speech (false: max_frames reached)
        std::string voice, language;
        double seconds = 0;           ///< audio length
        double wall_ms = 0, first_audio_ms = 0;
        std::string clone;            ///< Base: "icl" or "x_vector"; empty for CustomVoice
        double ref_seconds = 0;       ///< Base: the reference clip's length
        int ref_frames = 0;           ///< Base ICL: the reference codes' frames
        double ref_decode_ms = 0, speaker_ms = 0, ref_codes_ms = 0;   ///< Base: decode + resample, speaker / codec encoder
    };

    Qwen3TTS(flm_rt::device* device, bool enable_preemption);
    ~Qwen3TTS();

    /// \param model_path the package folder (config.json, generation_config.json, model.q4nx, npu_q41.q4nx,
    ///        tokenizer.json, speech_tokenizer/)
    /// \param xclbin_dir <xclbins>/<xclbin_folder> (layer.xclbin, cp.xclbin, prefill.xclbin, r2t2.switches); empty or
    ///        preemption on: everything on the host
    void load_model(const std::string& model_path, const std::string& xclbin_dir);

    bool is_base() const;
    std::vector<std::string> voices() const;
    std::vector<std::string> languages() const;   ///< "auto" first
    std::string voices_text() const;
    std::string languages_text() const;
    /// the talker's context in rows; a request's frames are capped at this minus its prompt rows
    int context_rows() const;
    /// "talker=npu cp=host"
    std::string parts();

    /// the hint for voice-clone fields sent to a CustomVoice model
    static std::string clone_message(const std::string& tag);

    /// \throws request_error for a bad voice, language, instructions, sampling or clone field (Base: ref_audio is
    ///         required, voice and instructions are refused; CustomVoice: clone fields are refused)
    void check(const options& o, const std::string& tag) const;

    /// \param on_audio each block of samples as soon as the codec made it (optional)
    /// \param cancelled polled between blocks (optional); true stops with cancelled_error
    result synthesize(const options& o, const std::string& tag,
                      const std::function<void(const float*, size_t)>& on_audio = {},
                      const std::function<bool()>& cancelled = {});

    /// the ids the engine gets for `assistant_text(text)` (the tokenizer check)
    std::vector<int> tokenize(const std::string& text);

    /// 16-bit little-endian PCM (samples clamped to [-1, 1], times 32767, rounded to nearest)
    static std::string to_pcm16(const float* samples, size_t count);
    /// a 44-byte RIFF header + to_pcm16
    static std::string to_wav(const std::vector<float>& samples);

private:
    flm_rt::device* device_;
    bool preemption_;
    std::unique_ptr<npu_xclbin_manager> npu_;
    std::unique_ptr<qwen3_tts_npu> engine_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::mutex mu_;
};
