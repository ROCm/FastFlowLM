/// \file modeling_qwen3_asr.hpp
/// \brief Qwen3_ASR class: Confucius4-R2T2 (NetEase Youdao, Qwen3-ASR-1.7B with streaming training, family r2t2) and
///        Qwen3-ASR-1.7B itself (family qwen3-asr, whole files only)
/// \note Speech in, text out. The engine (qwen3_asr_npu) encodes the audio on the host, prefills the prompt on the
///       host and decodes on the NPU; this class owns audio loading, the log-mel front end, the prompt and the output
///       parsing. Prompt: <|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>{pads}<|audio_end|>
///       <|im_end|>\n<|im_start|>assistant\n[language X<asr_text>]; the model answers "language X<asr_text>text".
#pragma once
#include "AutoModel/automodel.hpp"
#include "models/qwen3_asr/flm/aie2p/qwen3_asr_npu.hpp"
#include "audio/audio_reader.hpp"
#include "base64.hpp"

#include <string>
#include <vector>

/************              Qwen3_ASR            **************/
class Qwen3_ASR : public AutoModel {
public:
    explicit Qwen3_ASR(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;

    chat_template_type_t get_chat_template_type() override { return chat_template_type_t::chat_ml; }
    bool thinking_enabled() const override { return false; }
    bool tools_enabled() const override { return false; }

    /// \brief "system_prompt": context / hot words for the model; "language": force a language ("Chinese", "English", ...; "" = auto)
    bool configure_parameter(std::string parameter_name, const std::any& value) override;

    /// \brief the model can transcribe an audio file given as raw bytes (wav / mp3 / flac ...): /v1/audio/transcriptions
    bool supports_transcription() const override { return true; }
    /// \brief Streaming transcription of a whole file, the way the model is meant to run live: the audio is fed in chunks, after
    ///        each one the text that can no longer change (all but the last `unfixed_token_num` tokens) is committed and reported
    ///        through `on_commit` (append-only). Same algorithm and defaults as the reference implementation
    ///        (netease-youdao/Confucius4-R2T2 example.py). Cost per step: encoder + prefill of ALL audio so far + a few decode steps.
    /// \param chunk_ms audio per step (80 ms ... 2 s allowed by the model); 160 ms is the reference default but needs a fast host
    /// \param on_commit called with each newly committed piece of text
    /// \return the final text (the last, complete hypothesis)
    std::string transcribe_streaming(chat_meta_info_t& meta_info, const std::vector<uint8_t>& audio_bytes, const std::string& language,
                                     const std::string& context, int chunk_ms, int lookahead_ms, int unfixed_token_num,
                                     const std::function<void(const std::string&)>& on_commit, std::string& detected_language,
                                     double& duration_seconds, std::function<bool()> is_cancelled = [] { return false; });

    /// \brief Transcribe one audio file. The text is also streamed to `os`.
    /// \param meta_info the request's meta info (max_prefill_len set by the caller; filled with the usual statistics)
    /// \param language forced language, or "" for automatic detection
    /// \param context optional context / hot words
    /// \param detected_language set to the language the model reported ("" if it reported none)
    /// \param duration_seconds set to the audio length
    std::string transcribe(chat_meta_info_t& meta_info, const std::vector<uint8_t>& audio_bytes, const std::string& language, const std::string& context,
                           int length_limit, std::ostream& os, std::string& detected_language, double& duration_seconds,
                           std::function<bool()> is_cancelled = [] { return false; });

private:
    void setup_tokenizer(std::string model_path);

    // ---- token ids (tokenizer.json of the package) ----
    static constexpr int AUDIO_START_ID = 151669;
    static constexpr int AUDIO_END_ID = 151670;
    static constexpr int AUDIO_PAD_ID = 151676;
    static constexpr int SAMPLE_RATE = 16000;
    static constexpr int HOP_LENGTH = 160;
    static constexpr int NUM_MEL_BINS = 128;

    std::string forced_language;                 ///< "" = let the model detect it
    /// \brief r2t2: trained for streaming (its text may end in a "|" marker; transcribe_streaming works). qwen3-asr (the base
    ///        model): whole files only, no "|" cut, and qwen_asr's repetition fix on every piece, as its reference does
    bool streaming_trained_ = true;

    // ---- audio (modeling_qwen3_asr_audio.cpp) ----
    AudioReader audio_reader_;
    audio_data_t load_audio(const std::string& filename);
    audio_data_t load_audio_base64(const std::string& base64_str);
    audio_data_t load_audio_bytes(const std::vector<uint8_t>& bytes);
    /// \brief log-mel [frames][128] fp32 (Whisper feature extractor: n_fft 400, hop 160, Slaney mels, log10 clamp (max-8), (x+4)/4)
    void compute_log_mel(const audio_data_t& audio, std::vector<float>& mel, int& frames);
    /// \brief streaming: the log10 mel frames (before the clip-wide clamp) that later audio cannot change. The STFT window of frame t
    ///        covers samples [160 t - 200, 160 t + 200), so once they exist the frame is final; a step only computes the frames after them.
    struct stream_mel_cache {
        std::vector<float> log10_mel;   ///< [frames][128]
        int frames = 0;
    };
    /// \brief log10(max(mel, 1e-10)) of the frames [first, end) of the clip `x` (end: its frame count, the last STFT frame dropped)
    void _log10_mel_frames(const float* x, int n, int first, std::vector<float>& out, int& end);
    /// \brief the clip-wide end of the feature extractor on log10 mel frames: max(x, max - 8), then (x + 4) / 4
    static void _finish_log_mel(std::vector<float>& mel);
    /// \brief streaming log-mel of the clip x[0, n): the final frames come from (and are added to) `cache`, only the rest is computed
    void _stream_log_mel(const float* x, int n, stream_mel_cache& cache, std::vector<float>& mel, int& frames);
    /// \brief whether two transcript pieces need a space between them (Latin script on both sides; none next to CJK)
    static bool _needs_space(const std::string& before, const std::string& after);
    /// \brief the language the caller asked for, as the model names it: "" (detect), one of the 30 names qwen_asr supports in any
    ///        case ("chinese" -> "Chinese"), or an ISO 639-1 code ("zh" -> "Chinese"); throws std::invalid_argument otherwise
    static std::string _asr_language(const std::string& language);

    /// \brief Build the prompt tokens (audio pads expanded) and the engine payload from mono 16 kHz samples.
    /// \param text_after_assistant text that continues the assistant turn (forced "language X<asr_text>", streaming prefix)
    bool _build_prompt(const std::vector<float>& samples, const std::string& context, const std::string& language,
                       const std::string& assistant_text, std::vector<int>& tokens, void*& payload_out, int& first_len_run,
                       stream_mel_cache* mel_cache = nullptr);
    /// \brief one prefill + a bounded decode: the text the model generates after `assistant_text`, at most max_new_tokens tokens
    std::string _asr_step(chat_meta_info_t& meta_info, const std::vector<float>& samples, const std::string& context,
                          const std::string& language, const std::string& assistant_text, int max_new_tokens,
                          const std::function<bool()>& is_cancelled);
    /// \brief offline transcription of mono 16 kHz samples in pieces of about a minute (each its own context, the next piece's prompt
    ///        prefilled on the CPU during the current piece's decode); the text is streamed to `os`. Used by transcribe() and generate().
    std::string _transcribe_samples(chat_meta_info_t& meta_info, const std::vector<float>& samples, const std::string& context,
                                    const std::string& language, int length_limit, std::ostream& os, std::string& detected_language,
                                    const std::function<bool()>& is_cancelled);
    /// \brief end of a request: the engine drops its context and gives the host memory it used back
    void _release_engine_memory();
    /// \brief insert() only collects the audio and its context; generate() transcribes it (in pieces, as transcribe())
    std::vector<float> pending_samples_;
    std::string pending_context_;
    /// \brief the engine payload of the request being built (kept alive until the prefill)
    std::shared_ptr<void> payload_holder_;
    /// \brief streaming: the engine keeps the encoder output and K/V rows of the closed 8 s windows between the steps; true until the first step has run
    bool stream_reset_pending_ = false;
    bool streaming_caches_ = false;
    stream_mel_cache stream_mel_;
    /// \brief streaming: the whole recording and where the current context's audio starts in it (the next step's audio is known)
    const std::vector<float>* stream_wav_ = nullptr;
    size_t stream_seg_start_ = 0;
    size_t stream_step_ = 0;
};

/// \brief Split the model's answer "language X<asr_text>text" into the language and the text.
/// \param cut_at_bar end the text at the first "|" (r2t2's marker; "|" is plain text for qwen3-asr)
/// \return false if there was no "<asr_text>" marker (then `text` is the whole answer and `language` is empty)
bool qwen3_asr_split_answer(const std::string& answer, std::string& language, std::string& text, bool cut_at_bar = true);

/// \brief qwen_asr detect_and_fix_repetitions (threshold 20): a long run of one character or of a short pattern cut to one copy
std::string qwen3_asr_fix_repetitions(const std::string& text);
