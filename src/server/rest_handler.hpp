/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file rest_handler.hpp
 * \brief RestHandler class and related declarations
 * \author FastFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <optional>
#include <mutex>
#include "model_residency.hpp"

#include "AutoModel/all_models.hpp"
#ifndef FLM_NO_AUDIO
#include "whisper/modeling_whisper.hpp"
#include "cohere_asr/modeling_cohere_asr.hpp"
#include "parakeet_tdt/modeling_parakeet_tdt.hpp"
#include "qwen3_tts/modeling_qwen3_tts.hpp"
#endif
#include "AutoEmbeddingModel/all_embedding_model.hpp"
#include "AutoDecisionModel/auto_decision_model.hpp"
class Qwen3_Reranker;
#include "model_list.hpp"
#include "chat/chat_parser.hpp"
#include "chat/chat_stream.hpp"
#include "program_args.hpp"
#include "model_residency.hpp"


#include "model_downloader.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <memory>
#include <functional>
#include "prompt_cache.hpp"
#include "accelerator_queue.hpp"
#include "kv_spill.hpp"
#include "route/auto_route.hpp"

using json = nlohmann::ordered_json;

// Forward declaration
struct CancellationToken;
namespace minicpm_v_q80_batch { class batcher; }
class chat_sink;

///@brief Stream callback type for sending streaming responses
using StreamResponseCallback = std::function<void(const json&, bool)>; // data, is_final

class RestHandler : public std::enable_shared_from_this<RestHandler> {
public:
    RestHandler(model_list& models, ModelDownloader& downloader, program_args_t& args,
                flm_rt::device* npu_device);
    ~RestHandler();

    void handle_show(const json& request,
        std::function<void(const json&)> send_response,
        StreamResponseCallback send_streaming_response);

    void handle_generate(const json& request, 
                        std::function<void(const json&)> send_response,
                        StreamResponseCallback send_streaming_response,
                        std::shared_ptr<CancellationToken> cancellation_token = nullptr);

    void handle_chat(const json& request,
                    std::function<void(const json&)> send_response, 
                    StreamResponseCallback send_streaming_response,
                    std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    

    void handle_embeddings(const json& request,
                          std::function<void(const json&)> send_response,
                          EmbeddingPolicy policy,
                          std::function<bool()> cancelled = [] { return false; });

    void handle_rerank(const json& request,
                       std::function<void(const json&)> send_response,
                       std::function<bool()> cancelled = [] { return false; });
    

    void handle_models(const json& request,
                      std::function<void(const json&)> send_response,
                      StreamResponseCallback send_streaming_response);
    
    json model_inventory(std::string_view target);
    json health();
    json prompt_diagnostic(std::string_view path, const json& request);

    void handle_ps(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_version(const json& request,
                       std::function<void(const json&)> send_response,
                       StreamResponseCallback send_streaming_response);
    
    // Placeholder handlers for unimplemented endpoints
    void handle_pull(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_push(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_delete(const json& request,
                      std::function<void(const json&)> send_response,
                      StreamResponseCallback send_streaming_response);
    
    void handle_copy(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_create(const json& request,
                      std::function<void(const json&)> send_response,
                      StreamResponseCallback send_streaming_response);

    using Target = AcceleratorRequestCoordinator::Target;
    struct RouteHooks {
        std::function<AcceleratorRequestCoordinator::BusyState()> busy_state;
        std::function<bool()> try_acquire_decision_turn;
        std::function<void()> release_decision_turn;
        std::function<bool(std::function<void()>)> post_decision_work;
    };
    void set_route_hooks(RouteHooks hooks) { route_hooks_ = std::move(hooks); }
    /// Validate --auto-model / --auto-models against the catalog; throws std::invalid_argument on error.
    static std::vector<std::string> validate_auto_model_config(const model_list& models,
                                                               const program_args_t& args,
                                                               int effective_ctx_length);
    /// What the first auto choice learned from the decision model, kept for a second choice.
    struct AutoDecision {
        std::optional<flm::route::DecisionAnswer> answer;
        std::string fallback_reason;
    };
    /// Pre-admission auto-routing hook for POST /v1/chat/completions, /v1/messages, and /v1/responses
    /// (only active for exact model "auto"). Returns true if an optional d3 decision turn was posted
    /// asynchronously on turn_workers_.
    struct AutoPrepareState {
        json& body;
        const std::string& route_path;
        bool& auto_routed;
        bool& preflighted;
        std::string& routed_rule;
        std::string& warning_header;
        std::string& effort_param;
        bool& wire_stream;
        bool& show_local_thinking;
        int& thinking_budget;
        std::function<std::optional<json>()>& choose_again;
    };
    /// \param earlier set for a second choice (state.choose_again), which does not ask the decision model again
    bool prepare_auto_request(AutoPrepareState state,
                              const std::shared_ptr<CancellationToken>& cancellation_token,
                              std::function<void(std::optional<json>, bool)> done,
                              const AutoDecision* earlier = nullptr);
    /// POST /v1/route: side-effect-free routing preview (no chat lease, load, or generation).
    void handle_openai_route(const json& request, std::function<void(const json&)> send_response,
                             std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    /// Called under admission, outside an exclusive turn. Inspects published records only.
    /// `backend_field`: whether the request's protocol has the `backend` field; if not, it must not choose the device.
    Target warm_chat_target(const json& request, bool backend_field);
    /// \brief FLM_MINICPM_V_BATCH: slots asked for (>= 2 turns the batch path on)
    static int minicpm_v_batch_slots();
    /// \brief FLM_MINICPM_V_BATCH: the device a chat may share with other batched chats, or none (it then takes an
    ///        exclusive turn as today). Called under admission like warm_chat_target; inspects published records only.
    std::optional<Target> batch_lease_target(const json& request);
    void handle_openai_chat_completion(json request,
                                      std::function<void(const json&)> send_response,
                                      StreamResponseCallback send_streaming_response,
                                      std::shared_ptr<CancellationToken> cancellation_token = nullptr,
                                      Target target = Target::exclusive,
                                      bool auto_routed = false,
                                      bool preflighted = false,
                                      const std::string& preflight_effort_param = "",
                                      std::function<void()> on_before_begin = nullptr,
                                      bool batched = false);
    void handle_anthropic_messages(const json& request, std::function<void(const json&)> send_response,
                                   StreamResponseCallback send_streaming_response,
                                   std::shared_ptr<CancellationToken> cancellation_token,
                                   Target target = Target::exclusive,
                                   bool auto_routed = false,
                                   std::function<void()> on_before_begin = nullptr,
                                   bool wire_stream = false,
                                   bool show_local_thinking = true,
                                   int thinking_budget = 0);
    void handle_openai_responses(const json& request, std::function<void(const json&)> send_response,
                                StreamResponseCallback send_streaming_response,
                                std::shared_ptr<CancellationToken> cancellation_token,
                                Target target = Target::exclusive,
                                bool auto_routed = false,
                                std::function<void()> on_before_begin = nullptr);
    void handle_openai_audio_transcriptions(const json& request,
                                      std::function<void(const json&)> send_response,
                                      StreamResponseCallback send_streaming_response,
                                      std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    /// \brief POST /v1/audio/speech on the served text-to-speech model (speech_handler.cpp)
    void handle_openai_audio_speech(const json& request, std::function<void(const json&)> send_response,
                                    StreamResponseCallback send_streaming_response,
                                    std::shared_ptr<CancellationToken> cancellation_token = nullptr);
#ifndef FLM_NO_AUDIO
    /// \brief /v1/audio/transcriptions on an ASR engine of its own (-a cohere-transcribe2:..., -a parakeet-tdt-v2/v3:...):
    ///        the same formats as Whisper's. Asr is CohereASR or ParakeetASR (the same result types and calls).
    template <class Asr>
    void handle_engine_transcription(Asr& engine, const std::string& tag, const json& request,
                                     const std::string& response_format, bool stream,
                                     std::function<void(const json&)> send_response,
                                     StreamResponseCallback send_streaming_response,
                                     std::shared_ptr<CancellationToken> cancellation_token);
#endif
    /// GET /v1/systemone/models: the served decision model, in vLLM Semantic Router's
    /// System One list format ({"object": "list", "data": [{"id", "object", "api"}]})
    void handle_systemone_models(std::function<void(const json&)> send_response);

    /// POST /v1/systemone: a System One request for the --decision model
    void handle_systemone(const std::string& raw_body,
                          std::function<void(const json&)> send_response);

    void handle_openai_completion(const json& request,
        std::function<void(const json&)> send_response,
        StreamResponseCallback send_streaming_response,
        std::shared_ptr<CancellationToken> cancellation_token = nullptr);

private:
    struct DiagnosticFrontend {
        std::mutex mutex; // the private tokenizer and template have mutable working storage
        std::unique_ptr<AutoModel> renderer;
        std::unique_ptr<Tokenizer> tokenizer;
        bool default_think = false;
        bool public_diagnostics = false;
        bool positional_tool_results = false;
        bool active_tool_reasoning = false;
        std::string backend_id;
        long long max_length = 0;
        long long decode_cap = 0;
        bool has_backend_decode_cap = false;
    };
    struct ChatModel {
        flm::frontend::FrontendPtr engine;
        flm::backend::BackendSelection selection;
        Target parallel_target = Target::exclusive;
        std::string tag;
        json ps_entry;
        int prefill_chunk = -1;
        bool positional_tool_results = false;
        bool active_tool_reasoning = false;
        bool calibrated = false;
        std::string residency_group;
        std::uint64_t peak_mib = 0;
        std::string device_class;
        std::atomic<std::size_t> hot_context_tokens{0};
        std::atomic<bool> can_spill{false};
        std::atomic<std::int64_t> last_used_ns{0};
        /// \brief --kv-spill-dir: what the model's spill file is for (tag, backend, context length, FLM version); empty = no spill
        std::string spill_identity;
        PromptCache prompt_cache;
        /// \brief this slot's prompt renderer and tokenizer for /tokenize, /detokenize and /apply-template; null when unsupported
        std::shared_ptr<DiagnosticFrontend> diagnostic;
        /// \brief FLM_MINICPM_V_BATCH: made by the first batched request; declared last so it goes before the engine
        std::mutex batch_mutex;
        std::shared_ptr<minicpm_v_q80_batch::batcher> batch;
    };
    /// \param allow_pull false only for an auto-routed request, which also follows auto_eviction_policy_
    /// \param keep_peer fail instead of unloading the other device's model to make room (`flm serve A B`)
    ChatModel* ensure_model_loaded(const std::string& model_tag,
                             const std::string& request_backend = "", std::string* refusal = nullptr,
                             bool allow_pull = true, int* refusal_status = nullptr,
                             bool promote_default = true, bool keep_peer = false);
    /// \brief `flm serve A B`: load both, or throw the reason one of them cannot stay loaded
    void load_both_models(const std::string& default_tag, const std::string& second_tag);
    std::string current_chat_tag() const;
    void evict_chat(std::size_t index);
    struct ResidencyStatsGuard {
        RestHandler* self = nullptr;
        ChatModel* chat = nullptr;
        bool touched = false;
        bool skip_engine_read = false;
        ~ResidencyStatsGuard() {
            if (self && chat) self->refresh_residency_stats(*chat, touched, skip_engine_read);
        }
    };
    void refresh_residency_stats(ChatModel& chat, bool touch_activity = true,
                                 bool skip_engine_read = false);
    flm::residency::SlotSnapshot make_slot_snapshot(const ChatModel* chat,
                                                    std::chrono::steady_clock::time_point now) const;
    std::uint64_t calibrated_peak_mib(const json& info, const std::string& family,
                                      const flm::backend::BackendSelection& sel,
                                      std::string_view device_class,
                                      long long effective_ctx) const;
    flm::residency::EvictionDecision check_slot_eviction(const ChatModel& chat,
                                                         std::chrono::steady_clock::time_point now,
                                                         const flm::residency::EvictionPolicy& policy) const;
    /// \brief whether a slot holds the model (and backend) this chat body names
    /// \param backend_field whether this route reads the body's `backend` (only Chat Completions does)
    bool chat_is_loaded(const json& body, bool backend_field);
    static std::string format_eviction_refusal(std::string_view resident_tag,
                                               std::size_t resident_tokens,
                                               std::string_view requested_tag,
                                               const flm::residency::EvictionDecision& decision,
                                               const flm::residency::EvictionPolicy& policy);
    std::optional<json> generation_model_error(const std::string& model_tag, bool supports_auto_hint = false);
    std::optional<json> chat_model_error(const std::string& model_tag, bool supports_auto_hint = true);
    nlohmann::json build_auto_model_inventory_row();
    void collect_device_state(flm::route::DeviceState& device_state);
    void collect_route_snapshot(const std::string& request_backend,
                                std::vector<flm::route::Candidate>& candidates,
                                flm::route::DeviceState& device_state,
                                std::vector<std::shared_ptr<DiagnosticFrontend>>* diagnostics_out = nullptr,
                                std::vector<std::string>* excluded_tags_out = nullptr);
    flm::route::CandidateContextFit evaluate_candidate_context_fit(
        const std::shared_ptr<DiagnosticFrontend>& diag,
        const json& request,
        const json& effective_tools,
        bool continue_final,
        const flm::route::RequestSignals& signals) const;
    struct AutoRouteOutcome {
        std::optional<json> error_json;
        flm::route::RequestSignals signals;
        flm::route::DeviceState device_state;
        flm::route::RouteResult result;
        std::optional<flm::route::DecisionAnswer> decision;
        long long decision_elapsed_ms = -1;
        std::string decision_fallback_reason;
    };
    /// Evaluates auto routing; invokes `on_complete(outcome, is_async)` either synchronously
    /// (returning false) or on turn_workers_ after an exclusive d3 turn (returning true).
    bool evaluate_auto_route(const json& request, const json& effective_tools,
                             bool continue_final,
                             const std::string& effort_param,
                             const std::shared_ptr<CancellationToken>& cancellation_token,
                             std::function<void(AutoRouteOutcome, bool)> on_complete,
                             bool needs_manual_thinking_budget = false,
                             const AutoDecision* earlier = nullptr);
    /// \param exit_on_failure a model that does not load ends the server (start-up); false: it throws (a request)
    void ensure_asr_model_loaded(const std::string& model_tag, bool exit_on_failure = true);
    void ensure_embed_model_loaded(const std::string& model_tag);
    /// \brief the NPU sidecar a load is for; release_idle_sidecar() leaves that one alone
    enum class Sidecar { none, asr, embedding };
    /// \brief take the hardware contexts of one idle NPU sidecar (the embedding model, then the ASR model) for
    ///        a load that the NPU refused for want of them
    /// \return false when no sidecar has any left to give
    /// \note An engine that can give its contexts back keeps its weights and takes the contexts again at its
    ///       next request; any other is unloaded and loads again then. Callers hold the exclusive turn.
    bool release_idle_sidecar(Sidecar loading);
    void ensure_rerank_model_loaded(const std::string& model_tag);
    void ensure_tts_model_loaded(const std::string& model_tag);
    void ensure_decision_model_loaded(const std::string& model_tag);
    void configure_chat_engine_parameters(AutoModel& engine, const json& request, bool signed_penalties,
                                          std::optional<bool> nested_think = std::nullopt,
                                          const std::optional<std::string>& reasoning_effort = std::nullopt);
    /// \brief Run one chat turn, whatever protocol asked for it, and report it to the sink
    void run_chat_turn(const json& request, chat_sink& sink,
                       std::shared_ptr<CancellationToken> cancellation_token, bool discard_failed_stream_tail,
                       const std::string& effort_param = "reasoning_effort", int thinking_budget = 0,
                       bool use_source_paths = false, Target target = Target::exclusive,
                       bool allow_pull = true, bool report_canonical_tag = false,
                       const std::function<void()>& on_before_begin = nullptr, bool batched = false);
    /// \brief Run the conversations of a Chat Completions request's `batch_messages` together and send
    ///        one chat.completion with a choice for each
    /// \note An exclusive turn: warm_chat_target() never gives a batch a device of its own.
    void run_chat_batch(const json& request, std::function<void(const json&)> send_response,
                        std::shared_ptr<CancellationToken> cancellation_token,
                        const std::string& effort_param = "reasoning_effort");
    /// \brief The backend a model would be loaded on, when that backend was registered without `feature`
    /// \note Read from the catalog and the backend registry (BackendTraits::features): nothing is loaded
    ///       and nothing is unloaded, so a request for a feature the backend lacks leaves the server as it was.
    /// \return nothing when the backend states the feature, or when the tag cannot be resolved, which
    ///         loading the model reports
    std::optional<std::string> backend_lacking(const std::string& model_tag, const std::string& request_backend,
                                               flm::backend::BackendFeature feature);


    flm_rt::device* npu_device_inst;
    std::string power_mode;
    std::array<std::unique_ptr<ChatModel>, 2> chat_models;
    std::size_t last_chat = 0;
    int max_loaded_models = 1;
    flm::residency::SettingsEligibility residency_settings_;
    std::unique_ptr<AutoDecisionModel> decision_engine;
#ifndef FLM_NO_AUDIO
    std::unique_ptr<Whisper> whisper_engine;
#endif
    /// \brief the --asr model when it is an r2t2 (Qwen3-ASR) one: a second engine beside the chat model, used only for transcription
    flm::frontend::FrontendPtr asr_sidecar_engine;
    std::string asr_sidecar_tag;
    int asr_sidecar_prefill_chunk = -1;
#ifndef FLM_NO_AUDIO
    /// \brief the --asr model when it is Cohere Transcribe (cohere-transcribe2:...): answers every transcription
    std::unique_ptr<CohereASR> cohere_asr_engine;
    std::string cohere_asr_tag;
    /// \brief the --asr model when it is Parakeet-TDT (parakeet-tdt-v2:... or parakeet-tdt-v3:...): answers every transcription
    std::unique_ptr<ParakeetASR> parakeet_asr_engine;
    std::string parakeet_asr_tag;
    /// \brief the text-to-speech model (flm serve <tts tag>, or --tts <tag> beside the chat model)
    std::unique_ptr<Qwen3TTS> tts_engine;
#endif
    std::string tts_tag;
    std::mutex tts_mutex;
    /// \brief the --asr tag, and what release_idle_sidecar() did to that model: took its NPU contexts and left it
    ///        loaded (the next transcription takes them back), or unloaded it (the next transcription loads it again)
    std::string asr_tag_;
    bool asr_parked_ = false;
    bool asr_released_ = false;
    std::unique_ptr<AutoEmbeddingModel> auto_embedding_engine;
    std::string current_embedding_tag;
    /// \brief the embedding model is loaded but release_idle_sidecar() took its NPU contexts (the next request takes them back)
    bool embedding_parked_ = false;
    std::mutex embedding_mutex;
    bool embeddings_enabled = false;
    /// \brief the served reranking model (flm serve <rerank tag>); rerank_engine views rerank_frontend
    flm::frontend::FrontendPtr rerank_frontend;
    Qwen3_Reranker* rerank_engine = nullptr;
    std::string current_rerank_tag;
    std::mutex rerank_mutex;
    bool reranking_enabled = false;
    model_list& supported_models;
    ModelDownloader& downloader;
    std::mutex model_info_mutex;
    std::atomic<bool> model_loading_{false};
    std::string default_model_tag;
    bool modelscope;
    bool asr;
    /// \brief the --prefill-chunk-len value, -1 when each model's own is used
    int prefill_chunk_len_arg;
    /// \brief what one request may carry in raw RGB8 frames (--max-raw-frames, --max-raw-mb)
    raw_rgb8_limits_t raw_rgb8_limits;
    int generate_context_id;
    int chat_context_id;
    int ctx_length;
    int img_pre_resize;
    /// \brief the --prefix-cache-mb / --prefix-slots / --prefix-min-gain / --prefix-min-boundary values, -1 when each model's own default is used
    int prefix_cache_mb = -1;
    int prefix_slots = -1;
    int prefix_min_gain = -1;
    int prefix_min_boundary = -1;
    /// \brief --kv-spill-dir / --kv-spill-max-gb: where an unloaded model's prompt snapshots wait for its reload
    flm::kv_spill::SpillDir kv_spill_;
    flm::residency::EvictionPolicy eviction_policy_{};
    /// \brief what an auto-routed request may unload: less than a request that names its model
    flm::residency::EvictionPolicy auto_eviction_policy_{};
    std::string last_question;
    bool preemption;
    /// \brief the --backend value, empty when the flag was not given
    std::string backend;
    bool auto_model_enabled = false;
    std::vector<std::string> auto_model_allowlist;
    RouteHooks route_hooks_;
};