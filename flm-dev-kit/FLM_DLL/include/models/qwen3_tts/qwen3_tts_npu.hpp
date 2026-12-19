// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_npu.hpp
/// \brief qwen3_tts_npu: Qwen3-TTS-12Hz-1.7B (CustomVoice and Base), text to 24 kHz speech.
///        A talker (Qwen3-1.7B shape, one 16-code frame per 80 ms), a code predictor (5 layers, codes 1..15 of a frame)
///        and the codec decoder (codes -> waveform). This part of the engine: the package, the talker prompt for every
///        mode, the samplers (the reference's processors), the frame loop and, on the host (fp32), the talker, the code
///        predictor and the codec decoder; the talker and the code predictor also on the NPU.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class npu_xclbin_manager;

class qwen3_tts_npu {
public:
    static constexpr int sample_rate = 24000;
    static constexpr int samples_per_frame = 1920;
    static constexpr int code_groups = 16;

    /// \param model_dir the package folder: config.json, generation_config.json, model.q4nx, speech_tokenizer/
    explicit qwen3_tts_npu(const std::string& model_dir);
    /// \param npu the NPU (nullptr: host only); \param xclbin_dir the model's xclbin folder (layer.xclbin, cp.xclbin,
    /// prefill.xclbin, r2t2.switches)
    qwen3_tts_npu(const std::string& model_dir, npu_xclbin_manager* npu, const std::string& xclbin_dir);
    ~qwen3_tts_npu();
    qwen3_tts_npu(const qwen3_tts_npu&) = delete;
    qwen3_tts_npu& operator=(const qwen3_tts_npu&) = delete;

    /// "custom_voice" or "base"
    const std::string& model_kind() const;
    int hidden_size() const;
    std::vector<std::string> speakers() const;    ///< CustomVoice voices (lower case)
    std::vector<std::string> languages() const;   ///< codec languages (lower case), plus "auto"

    /// The texts the caller tokenizes (the reference's tokenizer.json, no extra special tokens) for a request.
    static std::string assistant_text(const std::string& text);
    static std::string instruct_text(const std::string& instruct);
    static std::string ref_text(const std::string& ref_text);

    struct request {
        std::vector<int> text_ids;          ///< ids of assistant_text(text)
        std::vector<int> instruct_ids;      ///< ids of instruct_text(instruct); empty = none (CustomVoice only)
        std::string language = "auto";      ///< "auto" or one of languages()
        std::string speaker;                ///< CustomVoice voice; empty for Base
        std::vector<float> speaker_vector;  ///< Base: the speaker encoder's vector (hidden_size floats)
        std::vector<int> ref_ids;           ///< Base ICL: ids of ref_text(ref transcript)
        std::vector<int> ref_codes;         ///< Base ICL: reference codes, frames x 16
        bool non_streaming = true;          ///< the reference wrapper: true for CustomVoice, false for Base
    };

    struct prompt {
        int rows = 0;                ///< P
        std::vector<float> embeds;   ///< P x hidden: the talker's prefill input
        int trailing_rows = 0;       ///< K
        std::vector<float> trailing; ///< K x hidden: text rows added to the frame inputs of steps 0..K-1
        std::vector<float> pad;      ///< hidden: the text row of the steps after those
        std::vector<int> ids;        ///< the token ids the prompt used, in order (instruct, assistant, ref)
    };

    /// Builds the talker prompt like the reference (throws std::invalid_argument on a bad request).
    prompt build_prompt(const request& req) const;

    /// Base voice clone, on the host (loaded on first use). Input: mono 24 kHz samples of the reference clip.
    /// The speaker encoder's vector (request::speaker_vector, hidden_size floats); needs more than 384 samples.
    std::vector<float> speaker_vector(const float* samples, size_t count);
    /// The codec encoder's codes of the clip (request::ref_codes, frames x 16, frames = ceil(count / 1920)).
    std::vector<int> reference_codes(const float* samples, size_t count);

    /// The talker's input row for the next step: the 16 code rows of the frame just made plus text_row.
    void frame_input(const int* codes16, const float* text_row, float* out) const;

    struct sampling {
        bool do_sample = true;
        float temperature = 0.9f;
        int top_k = 50;
        float top_p = 1.0f;
        float repetition_penalty = 1.0f;
        int max_new_tokens = 0;   ///< the stream ends after this many tokens (0: no limit)
    };
    /// generation_config.json's talker and code-predictor (subtalker_*) settings
    sampling talker_sampling() const;
    sampling cp_sampling() const;

    /// The reference's logits processors and sampling for one stream of tokens.
    /// Talker: repetition penalty over the tokens drawn so far, no end of speech before 2 tokens, codes 2048..3071 off
    /// except the end code, then temperature, top-k, top-p. Code predictor: temperature, top-k, top-p.
    class sampler {
    public:
        sampler(int vocab, const sampling& s, uint64_t seed);
        void set_end(int end_token, int min_new_tokens);
        void set_suppress(const std::vector<int>& ids);
        /// scores after every processor (-inf = never drawn); greedy (do_sample false) stops before the warpers
        void process(const float* logits, float* scores) const;
        /// the distribution process() + softmax gives
        void probabilities(const float* logits, float* probs) const;
        /// draws the next token (argmax when do_sample is false) and appends it to the history
        int next(const float* logits);
        bool ended() const { return ended_; }
        const std::vector<int>& history() const { return history_; }
        void reset(uint64_t seed);
        /// a new stream of tokens (empty history, not ended) that keeps the random state
        void restart();

    private:
        int vocab_;
        sampling s_;
        int end_ = -1, min_new_ = 0;
        std::vector<uint8_t> suppressed_;
        std::vector<int> history_;
        uint64_t rng_[4];
        bool ended_ = false;
        mutable std::vector<float> scores_, probs_, sorted_, sorted_scores_;
        mutable std::vector<int> order_;
        double uniform();
    };
    sampler make_talker_sampler(uint64_t seed) const;
    sampler make_talker_sampler(uint64_t seed, const sampling& settings) const;
    sampler make_cp_sampler(uint64_t seed) const;
    int end_code() const;

    /// Codec decoder (host, fp32). mode reference: windows of 300 frames with 25 frames of left context, as the
    /// reference's chunked_decode; mode whole: one causal pass over the clip (what stream gives, chunk by chunk).
    enum class codec_mode { reference, whole };
    std::vector<float> decode(const int* codes, int frames, codec_mode mode = codec_mode::reference);

    /// Streaming codec decoder: push frames as they come; each push returns frames x 1920 samples, the same samples
    /// a whole-clip pass gives (the decoder is causal; its state carries the history).
    class codec_stream {
    public:
        ~codec_stream();
        codec_stream(codec_stream&&) noexcept;
        void push(const int* codes, int frames, std::vector<float>& samples);
        /// frames whose samples are not needed (an ICL clone's reference codes): the state push() leaves, cheaper
        void prime(const int* codes, int frames);
        void reset();

    private:
        friend class qwen3_tts_npu;
        struct state;
        explicit codec_stream(std::unique_ptr<state> s);
        std::unique_ptr<state> s_;
    };
    codec_stream make_codec_stream();

    /// host threads of the codec decoder (default: 4 beside the frame loop, else as set_host_threads;
    /// QWEN3_TTS_THREADS overrides)
    void set_codec_threads(int n);

    /// The frame loop: talker prefill over the prompt, then per frame: code 0 from the talker sampler, codes 1..15
    /// from the code predictor, the next talker input from frame_input(). Stops on the end code (that frame is
    /// dropped) or after max_frames frames. The talker and the code predictor are loaded on first use;
    /// QWEN3_TTS_TALKER (npu | cpu; default npu when the NPU and its xclbins are there) and QWEN3_TTS_CP (cpu by default; npu opt-in) pick
    /// where each runs. The codec stream runs on its own thread beside the frames (QWEN3_TTS_CODEC_THREAD=0: in the loop).
    /// An ICL clone (ref_codes) first primes the codec stream with the reference codes, so the audio is the reference's
    /// decode of ref codes + new codes with the reference part cut off.
    struct synthesis_options {
        uint64_t seed = 0;
        int max_frames = 0;      ///< 0: generation_config.json's max_new_tokens
        int chunk_frames = 4;    ///< frames per codec stream push
        bool audio = true;       ///< false: codes only
        std::optional<sampling> talker;   ///< replaces talker_sampling() (the code predictor keeps cp_sampling())
    };
    struct synthesis_times {
        double prefill_ms = 0, talker_ms = 0, cp_ms = 0, sample_ms = 0, codec_ms = 0, first_audio_ms = 0;
        double codec_wait_ms = 0;   ///< the codec thread's tail after the last frame (codec_ms runs beside the frames)
    };
    struct synthesis {
        int prompt_rows = 0;
        int frames = 0;
        std::vector<int> codes;      ///< frames x 16
        bool ended = false;          ///< the talker drew the end code (false: max_frames reached)
        std::vector<float> samples;  ///< frames x 1920 samples at 24 kHz
        synthesis_times time;        ///< talker_ms / cp_ms / codec_ms are totals over the frames
    };
    /// on_audio (optional) gets each block of samples, on the calling thread, at the first frame after the codec made it
    synthesis synthesize(const request& req, const synthesis_options& options,
                         const std::function<void(const float* samples, size_t count)>& on_audio = nullptr);

    /// Teacher-forced run for accuracy dumps: the same calls as synthesize(), but every code is taken from codes
    /// (frames x 16) instead of being drawn. talker_logits gets (frames + 1) x 3072 raw logits (row t predicts code 0
    /// of frame t; the last row should predict the end code), cp_logits frames x 15 x 2048 raw logits (groups 1..15).
    void teacher_forced(const request& req, const int* codes, int frames, float* talker_logits, float* cp_logits);

    /// the talker's context in rows (prompt rows + frames): QWEN3_TTS_CONTEXT (default 4096) rounded up to a power of two
    int max_rows() const;

    /// "talker=host cp=host"
    std::string parts();
    /// host threads of the talker, the code predictor and the prompt prefill (default: half the logical CPUs, at most 8)
    void set_host_threads(int n);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
