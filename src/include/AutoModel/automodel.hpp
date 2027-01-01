/// \file automodel.hpp
/// \brief automodel class
/// \author FastFlowLM Team
/// \date 2025-09-01
/// \version 0.9.24
/// \note This is a header file for the auto_model class
#pragma once

#include <algorithm>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <memory>
#include <utility>
#include <vector>
#include <iostream>
#include <string>
#include <type_traits>
#include <any>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include "typedef.hpp"
#include "utils/log_privacy.hpp"
#include "image/raw_rgb8.hpp"
#include "causal_lm.hpp"
#include "prefix_slot_cache.hpp"
#include "prompt_reuse.hpp"
#include "lm_config.hpp"
#include "AutoModel/model_backend.hpp"
#include "model_request_error.hpp"
#include "tokenizer/tokenizer.hpp"
#include "modules/sampler.hpp"
#include "utils/utils.hpp"
#include "utils/profiler.hpp"
#include "minja/chat-template.hpp"
#include "chat/chat_format.hpp"
#include "chat/chat_constraint.hpp"
#include "chat/chat_grammar.hpp"
#include "chat/message_roles.hpp"
#include <nlohmann/json.hpp>

// Forward declaration
struct CancellationToken;

typedef enum {
    EOT_DETECTED, 
    MAX_LENGTH_REACHED,
    ERROR_DETECTED,
	CANCEL_DETECTED,
	TOOL_DETECTED
} stop_reason_t;

inline std::string stop_reason_to_string(stop_reason_t reason){
    switch (reason){
        case EOT_DETECTED:
            return "stop";
        case MAX_LENGTH_REACHED:
            return "length";
		case CANCEL_DETECTED:
			return "cancel";
        case ERROR_DETECTED:
            return "error";
		case TOOL_DETECTED:
			return "tool_calls";
		default:
            return "UNKNOWN";
    }
}

/// \brief A sampled token, its raw logprob and the likeliest alternatives
struct chat_token_logprob {
	int token_id;
	float logprob;
	std::vector<token_logprob_t> top;
};

struct chat_meta_info_t {
    int thinking_budget = 0;  ///< Per turn; zero means no manual reasoning-token limit.
	int max_prefill_len;
    int prompt_tokens;        // whole prompt, cached prefix included
    int cached_prompt_tokens; // subset of prompt_tokens served from the KV cache
    prefix_cache_report_t prefix_cache; // what the slot cache did (valid only for models that have one)
    int generated_tokens;
    uint64_t total_duration; // in nanoseconds
    uint64_t load_duration; // in nanoseconds
    uint64_t prefill_duration; // in nanoseconds
    uint64_t decoding_duration; // in nanoseconds
    stop_reason_t stop_reason;
	bool restore_allowed;
	/// \brief Restricts sampling for this request (tool_choice, response_format); may be null
	std::shared_ptr<decode_constraint> constraint;
	/// \brief ignore_eos / min_tokens of the request: end-of-sequence tokens are
	///        never sampled (ignore_eos) or not before min_tokens tokens exist
	bool ignore_eos = false;
	int min_tokens = 0;
	/// \brief insert() sampled a token that generate() has not used yet
	/// \note Models that make the model emit preamble tokens in generate()
	///       throw that sample away; _force_token() takes it back out of the constraint.
	bool insert_sample_pending = false;
	/// \brief Decoded tail of the prompt as fed to the model; the output parser
	///        reads it to tell whether generation starts inside a reasoning block
	std::string prompt_tail;
	/// \brief The prompt ends with a reasoning block the template closed empty
	///        (chat_format_reasoning_closed): thinking is off this turn, so the
	///        sampler takes the block's opener out of the allowed tokens
	bool reasoning_closed = false;
	/// \brief How many alternatives the request wants per token; -1 when it wants no logprobs
	int logprobs_top_n = -1;
	/// \brief One entry per sampled token that reaches the output, in order
	/// \note Filled only when logprobs_top_n >= 0. Special tokens (eos) get none,
	///       nor do tokens a generate() forces instead of sampling.
	std::vector<chat_token_logprob> logprobs;
	/// \brief The last sample added an entry to logprobs
	/// \note So that _skip_insert_sample() can take it back out with the sample.
	bool last_sample_logged = false;
	/// \brief The prompt ends inside the final assistant message, and the output continues it
	/// \note The request's continue_final_message. The template gets no generation
	///       prompt, and the turn starts right after the message's text: insert()
	///       trims no prompt tokens and generate() feeds no preamble of its own.
	bool continue_final_message = false;
	// Raw text and assistant continuations both keep the entire prefix and
	// start with the prefill sample. Only the latter renders chat messages.
	bool text_completion = false;
	bool preserve_prompt_tokens() const { return text_completion || continue_final_message; }
	/// \brief Why insert() returned false, for the reply to the client; empty when it did not say
	/// \note A cancelled prefill leaves it empty: stop_reason (CANCEL_DETECTED) tells that case.
	std::string error_message;
	/// \brief HTTP status that goes with error_message: 0 when unspecified (400 if error_message is set, 500 if empty), else explicit 4xx/5xx
	int error_code = 0;
	/// \brief Requested output token budget propagated centrally from server routes so frontends cannot bypass capacity validation
	std::optional<int> requested_max_new_tokens;
	/// \brief Server-requested prompt-cache miss clear deferred until after capacity validation passes
	bool clear_context_on_miss = false;

	chat_meta_info_t() : max_prefill_len(0), prompt_tokens(0), cached_prompt_tokens(0), generated_tokens(0), total_duration(0), load_duration(0), prefill_duration(0), decoding_duration(0), stop_reason(EOT_DETECTED), restore_allowed(false) {}
};

typedef enum {
	FILE_NAME,
	BASE64_ENCODED,
	URL_LINK
} input_payload_type_t; // so far not used, leave for future use

typedef enum {
	chat_ml,
	harmony,
	gemma4,
	unknown_template
} chat_template_type_t;

struct lm_uniform_input_t {
	std::string prompt;
	nlohmann::ordered_json messages;
	std::vector<std::string> images;
	std::vector<input_payload_type_t> image_payload_types;
	// Raw RGB8 frames of this request; a message's `images` entry {"rgb8": {"batch": b, "frame": f}} names one of them.
	// Only MiniCPM-V reads them; the server refuses raw frames for every other model.
	std::vector<std::shared_ptr<const raw_rgb8_batch_t>> raw_rgb8;
	std::vector<std::string> audios;
	std::vector<input_payload_type_t> audio_payload_types;
	nlohmann::ordered_json tools;
	std::optional<int> requested_max_new_tokens;
};

inline std::optional<int> normalize_requested_max_new_tokens(
	std::optional<int> requested) {
	return requested.has_value() && *requested > 0 ? requested : std::nullopt;
}

using json = nlohmann::ordered_json;

class AutoModel {
protected:
	std::string model_path = "";
	/// the draft package of a tag with a base_model ("" otherwise); model_path is then the base folder
	std::string draft_model_path = "";
	/// \brief the execution backend, which owns the engine
	std::unique_ptr<flm::backend::ModelBackend> backend_ = nullptr;
	/// \brief implementation selected for backend_
	std::string backend_provider_;
	/// \brief registered traits and structured capabilities of the active backend
	flm::backend::BackendTraits backend_traits_;
	/// \brief effective context ceiling enforced at load time and by set_max_length()
	std::uint32_t effective_context_limit_ = 0;
	/// \brief deferred _prefix_legacy_path() forget_all() executed only after capacity validation passes
	bool pending_prefix_forget_ = false;
	/// \brief a non-owning view of backend_'s engine, or null when none is loaded
	causal_lm* lm_engine = nullptr;
	std::unique_ptr<Tokenizer> tokenizer = nullptr;
	std::unique_ptr<Sampler> sampler = nullptr;
	/// \brief the config set_sampler() last made the sampler from, which load_model() sets
	sampler_config loaded_sampler_config;
	/// \brief whether thinking was on when save_request_settings() ran
	bool loaded_thinking = false;
	bool is_model_loaded = false;
	std::string current_model = "";
	std::vector<int> token_history;
	flm_rt::device* npu_device_inst = nullptr;
	std::unique_ptr<npu_xclbin_manager> npu;
	bool enable_preemption = false;
    std::vector<int> checkpoint_his;
	/// \brief dump the undecorated model output to stdout once a turn ends (print_raw_output)
	/// \note off by default: the reply is user content and stays out of the log
	///       (utils/log_privacy.hpp). FLM_LOG_CONTENT=1 or FLM_LOG_RAW_OUTPUT=1 turn
	///       it on for every model; the qualification harness and numerical-match
	///       anchor per-turn parsing on the "Model RAW Output:" marker and set
	///       FLM_LOG_RAW_OUTPUT=1.
	bool log_raw_output = flm::log_privacy::raw_output_enabled();
	/// \brief whether FLM_LOG_CONTENT or FLM_LOG_RAW_OUTPUT asks for the "Model RAW Output:" dump
	static bool env_forces_raw_output() {
		return flm::log_privacy::raw_output_enabled();
	}
	/// \brief print "Model RAW Output:" and `result` when log_raw_output is on; the only place that prints it
	void print_raw_output(const std::string& result) const;
	/// \brief run one more forward on the eos token once a turn ends
	/// \note this keeps the kv cache aligned with token_history so a following
	///       turn can append to it. Models that rewind or clear between turns
	///       throw that state away anyway, so for them it is a wasted step.
	bool forward_on_eos = true;
	/// \brief whether this instance is running under `flm serve`
	/// \note off by default (`flm run`); the server sets it via set_server_mode()
	///       so that serve-only diagnostics don't show up in the CLI.
	bool is_server_mode = false;


	uint32_t MAX_L = 0;
	int last_token = -1;
	uint32_t total_tokens = 0;
	std::unique_ptr<LM_Config> lm_config = nullptr;
	std::unique_ptr<minja::chat_template> chat_tmpl = nullptr;
	/// \brief What the chat template does with instruction messages, and the template source it was probed on (message_roles())
	flm::chat::message_role_support message_roles_;
	std::string message_roles_source_;
	bool message_roles_probed_ = false;
	chat_format_spec chat_format;

	std::string bos_token;
    std::string eos_token;
    std::string boi_token;
    std::string eoi_token;
    bool add_completion_bos_ = false;
    std::vector<int> _encode_prompt(const chat_meta_info_t& meta, const lm_uniform_input_t& input,
                                    const std::string& rendered);
    bool has_bos_token;
    int bos_token_id;
    std::vector<int> eos_token_ids;

	std::string user_system_prompt = "";

    nlohmann::json extra_context;

	typedef enum {
		PREFILL_TIME,
		DECODING_TIME,
		SAMPLING_TIME,
		TKOEN_ENCODE_TIME,
		TKOEN_DECODE_TIME,
		TTFT_TIME,
		TOTAL_TIME,
		PROFILER_TYPE_NUM
	} profiler_type;
	std::vector<profiler> profiler_list;
	time_utils::time_with_unit last_prefill_time;


	void _shared_load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false);
	void _shared_initialize_model_state(
		std::string model_path, json model_info, int context_length,
		const std::string& asset_root = "");
	/// true if model_path + the entry's draft package are what is already loaded
	bool _shared_is_same_model(const std::string& model_path, const json& model_info) const;
	void _shared_initialize_legacy_npu(bool enable_preemption);
	nlohmann::json _shared_setup_tokenizer(std::string model_path);
	/// \brief tokenizer_config.json's bos_token_id, or the tokenizer's id of bos_token when the two disagree (with a warning)
	/// \note The tokenizer must be set up; the config must name a bos_token and state an integer bos_token_id
	int _checked_bos_token_id(const nlohmann::json& tokenizer_config);
	/// \brief Detect chat_format from the template; the tokenizer and bos id must be set up
	void _detect_chat_format(const std::string& template_src);

	/// \brief Load a model onto its chosen backend
	/// \param model_path the model directory
	/// \param model_info the resolved model_list.json entry
	/// \param default_context_length the requested context length, or -1 for the catalog default
	/// \param enable_preemption whether preemption was asked for
	/// \param requested_backend the --backend value, empty when it was not given
	/// \note Resolves the backend, initializes the shared state, builds the
	///       backend through the registry and points lm_engine at its engine.
	///       Every frontend calls this instead of doing it by hand; what is left
	///       for the frontend is the tokenizer, the chat template and the sampler.
	/// \throws std::runtime_error if the backend is unknown, unavailable for the
	///         model, or cannot honour the requested preemption/context length
	void _shared_load_backend(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& requested_backend = "", const nlohmann::json* tokenizer_config = nullptr, bool initialize_host_frontend = true, const std::string& frontend_provider = flm::backend::kBuiltinProviderId);

	/// \brief Drop the conversation after a failed inference
	/// \param poisoned whether the engine can no longer be driven at all
	/// \note A poisoned engine is not asked to clear its context; only a reload
	///       can recover it.
	void _shared_after_inference_failure(bool poisoned);

	/// \brief Refuse to use an engine that needs a reload
	/// \throws ModelRequestError 500 when the backend reports itself poisoned
	void _shared_guard_poisoned() const;

	/// \brief The most tokens the loaded model may hold
	/// \return MAX_L, lowered to the backend's own decode limit when it has one
	uint32_t decode_cap() const {
		const uint32_t backend_cap =
			backend_ ? backend_->max_decode_length() : 0;
		return backend_cap == 0 ? MAX_L : std::min(MAX_L, backend_cap);
	}

	/// \brief Insert tokens into the model
	/// \param meta_info the meta information of the chat
	/// \param tokens the tokens to insert
	/// \param payload the payload, it shall not be used as this function is only used for chunkwised insertion, no image allowed
	/// \return true if the tokens were inserted successfully, false otherwise
	bool _shared_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, std::function<bool()> is_cancelled = [] { return false; }, void* payload = nullptr, int first_len_run = 0, std::optional<int> requested_max_new_tokens = std::nullopt, bool sample_next = true);

	/// \brief decide how much of a prompt with media the engine keeps, before the model trims its payload
	/// \param tokens the prompt exactly as it will go to _shared_insert / _prefix_insert (after any restore or slot
	///        resume, with the generation-prompt tokens the model feeds itself already cut)
	/// \param media its images and audio clips (see prompt_reuse.hpp), with their content hashes
	/// \return the plan: drop skipped_media[kind] leading items of each payload list and pass media_end as first_len_run
	/// \note Clears the context when the plan says so, so the _shared_insert that follows skips exactly plan.skip;
	///       _shared_insert checks that it does when it gets a payload.
	prompt_reuse_t _plan_reuse(const std::vector<int>& tokens, const std::vector<prompt_media_t>& media);
	/// \brief the skip _plan_reuse() promised the next _shared_insert with a payload
	std::optional<size_t> planned_skip_;
	/// \brief the items (with hashes) of the prompt _plan_reuse() planned; token_history's once _shared_insert read it in
	std::optional<std::vector<prompt_media_t>> planned_media_;
	/// \brief the images and audio clips token_history holds, with their content hashes (see plan_prompt_reuse)
	/// \note nullopt after a prefix-slot resume: the slot cache compared the image hashes itself.
	std::optional<std::vector<prompt_media_t>> history_media_ = std::vector<prompt_media_t>{};
	/// \brief the same for checkpoint_his
	std::optional<std::vector<prompt_media_t>> checkpoint_media_ = std::vector<prompt_media_t>{};
	/// \brief take the single checkpoint's token history (checkpoint_his) from token_history, with its media
	void _checkpoint_history() {
		this->checkpoint_his = this->token_history;
		this->checkpoint_media_ = this->history_media_;
	}
	/// \brief token_history (and its media) back to the single checkpoint's, after lm_engine->restore()
	void _restore_history() {
		this->token_history = this->checkpoint_his;
		this->history_media_ = this->checkpoint_media_;
	}
	/// \brief Restore the single engine checkpoint and synchronize total_tokens/token_history.
	/// \return true if the engine restored a valid checkpoint matching checkpoint_his, false otherwise.
	/// \note When restore() fails (< 0) or returns a length that does not match checkpoint_his,
	///       never assigns a negative value to uint32_t total_tokens (which would wrap to UINT32_MAX
	///       and trigger a bogus "Max length reached" rejection in _shared_insert), and clears live
	///       state if the engine was rewound to a mismatched length or total_tokens is out of sync.
	bool _restore_checkpoint();
	/// \brief forget the media of token_history and checkpoint_his, and any plan (with the histories themselves)
	void _forget_history_media() {
		this->history_media_ = std::vector<prompt_media_t>{};
		this->checkpoint_media_ = std::vector<prompt_media_t>{};
		this->planned_skip_.reset();
		this->planned_media_.reset();
	}

	// ---- prefix slot cache (see prefix_slot_cache.hpp) ---------------------------------------
	// Steps every model family with engine snapshots shares; the model supplies the tokens, the image
	// hashes and the cache that holds its slots.

	/// \brief resume from the longest saved prefix of `full_tokens`, or start from an empty engine
	/// \return the number of leading tokens the engine already holds (0 = nothing reused)
	/// \note A start from an empty engine keeps the slots: they hold their own copies, so a request that shares
	///       nothing (a side call with its own short system prompt) must not cost the others their snapshots.
	size_t _prefix_resume(PrefixSlotCache& cache, const std::vector<int>& full_tokens, const std::vector<uint64_t>& image_hashes);

	/// \brief empty the engine and the token history but keep the cache's slots
	void _prefix_cold_start(PrefixSlotCache& cache);

	/// \brief insert a prompt after _prefix_resume, saving snapshots on the way
	/// \param tokens the prompt without its last generation-prompt tokens (what is prefilled)
	/// \param full_tokens the same tokens, kept intact: _shared_insert erases the part the engine already holds from `tokens`
	/// \param match_len what _prefix_resume returned
	/// \param boundary_marker the text that opens a user turn, e.g. "<|im_start|>user": everything before the first one is
	///        the shared head (system + tools), saved as its own slot while prefilling when it is long enough, and everything
	///        before the last one the history, saved as well when the prompt before this one shared it
	/// \param payload image payload or nullptr; a prompt with images is not split at the boundary or the history
	/// \param last_image_token_index as _shared_insert's first_len_run
	bool _prefix_insert(PrefixSlotCache& cache, chat_meta_info_t& meta_info, std::vector<int>& tokens, const std::vector<int>& full_tokens,
	                    const std::vector<uint64_t>& image_hashes, size_t match_len, const std::string& boundary_marker,
	                    void* payload, int last_image_token_index, std::function<bool()> is_cancelled,
	                    std::optional<int> requested_max_new_tokens = std::nullopt);

	/// \brief the cache that holds this model's saved prompt snapshots; disabled until _prefix_attach() gives it an engine
	PrefixSlotCache prefix_cache_;
	int prefix_cache_mb_arg_ = -1;   // --prefix-cache-mb, -1 = default
	int prefix_slots_arg_ = -1;      // --prefix-slots, -1 = default, 0 = off
	int prefix_min_gain_arg_ = -1;   // --prefix-min-gain, -1 = default (128), 0 = no minimum
	int prefix_min_boundary_arg_ = -1; // --prefix-min-boundary, -1 = default (512), 0 = a head of any length
	bool seeded_request_ = false;    // set by set_seed(), cleared by restore_request_settings()

	/// \brief hand the loaded engine and the state table its library exports to the cache (call at the end of load_model)
	/// \param api the library's `<engine>_state_api(engine)`, nullptr if the engine cannot save its context
	/// \param image_token_id placeholder id of images, -1 for a text-only model
	/// \note FLM_DISABLE_PREFIX_SLOTS=1 keeps the cache off (single-checkpoint path), to get a reference to compare against
	void _prefix_attach(void* engine, const flm_state_api* api, int image_token_id = -1);

	/// \brief whether a text-only prompt of `n_tokens` tokens goes through the slots
	/// \param trim how many generation-prompt tokens the model leaves out of the prefill (it decodes them itself)
	bool _prefix_slot_mode(const chat_meta_info_t& meta_info, size_t n_tokens, size_t trim) const;

	/// \brief a request that does not use the slots moves the engine on without telling the cache: drop its copies of the live state
	void _prefix_legacy_path();

	/// \brief insert a text-only prompt through the slots (use when _prefix_slot_mode() said yes)
	/// \param tokens the whole rendered prompt; its last `trim` tokens are left out of the prefill
	/// \param boundary_marker the text that opens a user turn (see _prefix_insert)
	bool _prefix_text_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, size_t trim, const std::string& boundary_marker,
	                         std::function<bool()> is_cancelled, std::optional<int> requested_max_new_tokens = std::nullopt);

	/// \brief empty the engine and the token history (not the slots)
	void _clear_live_context();

	/// \brief Reject a request that cannot fit in the backend's context/output ceiling
	/// \param rendered_tokens the length of the rendered prompt
	/// \param requested the caller's max_new_tokens, if any
	/// \param trim_tokens trailing generation-prompt tokens omitted from prefill
	/// \param engine_lead extra tokens generated internally before assistant output
	/// \throws ModelRequestError 400 when prompt plus output cannot fit
	void _shared_validate_capacity(std::size_t rendered_tokens, std::optional<int> requested,
	                               std::size_t trim_tokens = 0, std::size_t engine_lead = 0) const;
	/// \brief Validate full rendered prompt + output budget BEFORE mutating KV or prefix slots
	void _validate_prompt_capacity(const chat_meta_info_t& meta_info, std::size_t rendered_tokens,
	                               std::size_t trim_tokens = 0,
	                               std::optional<int> requested = std::nullopt) const;
	buffer<bf16> _chunked_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, std::function<bool()> is_cancelled = [] { return false; }, void* payload = nullptr, int first_len_run = 0);
	std::string _shared_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; });
	/// \brief Use the normal streaming loop with an optional batched decoder.
	/// \note The callback can decline with an empty result. It stops at EOS or the token budget
	///       and leaves only its final sample pending in the engine.
	std::string _shared_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
	                            std::function<bool()> is_cancelled,
	                            const std::function<std::vector<int>(int, int)>& decode_batch);

	/// \brief asked by _shared_generate after every decoded token; true ends the reply as a length stop
	/// \note When _shared_generate runs with a decode_batch callback, this hook is only consulted at
	///       batch boundaries after the committed batch drains; models requiring per-token stop checks
	///       must not combine _stop_generation() with decode_batch.
	virtual bool _stop_generation(const chat_meta_info_t& meta_info) const { (void)meta_info; return false; }

	/// \brief Render the chat template for a request
	/// \param inputs the template inputs; add_generation_prompt is set here
	/// \param continue_final_message render no generation prompt and stop right
	///        after the final message's text (see chat_continue.hpp)
	/// \param options minja's render options, for templates that need polyfills turned off
	/// \param prepare_messages optional model adapter applied to each individual render, including prefill probes
	/// \throws ModelRequestError 400 when the final message cannot be continued
	///         because the template rewrote it
	std::string _render_chat_template(minja::chat_template_inputs& inputs, bool continue_final_message,
	                                  const minja::chat_template_options& options = minja::chat_template_options(),
	                                  void (*prepare_messages)(nlohmann::ordered_json&) = nullptr);
	/// \brief The continued assistant turn of the last prompt rendered with continue_final_message:
	///        the template's opening of the turn and the message's text
	/// \note _begin_turn() hands it to the output parser for such a request, which renders it just before.
	std::string continued_turn_;

	/// \brief Note where this turn's output starts, once the prompt is final
	/// \param meta_info the request; gets the prompt tail, and its constraint is started
	/// \param prompt_tokens the whole prompt as the model sees it
	/// \note Every insert() calls this before sampling the first token.
	void _begin_turn(chat_meta_info_t& meta_info, const std::vector<int>& prompt_tokens);

	/// \brief Sample the next token under the request's constraint
	/// \param logits the logits of the token about to be sampled
	/// \param meta_info the request, carrying the constraint
	/// \param ahead earlier sampled tokens in this batch not yet counted in generated_tokens
	/// \return the sampled token, already reported to the constraint
	int _sample(buffer<bf16>& logits, chat_meta_info_t& meta_info, int ahead = 0);

	/// \brief Whether EOS must be masked before this verify-row or plain-sample token
	bool _eos_masked(const chat_meta_info_t& meta_info, int ahead) const;

	/// \brief Sample verify rows until a draft differs, a stop token, or the bonus row
	std::vector<int> _sample_draft(const bf16* rows, int vocab, const int* drafts, int n_drafts,
	                               chat_meta_info_t& meta_info);

	/// \brief _sample() for one verify row of a speculative batch
	/// \param row the row's vocab fp32 logits
	/// \param ahead tokens of the batch committed before this row, not yet in meta_info.generated_tokens
	/// \param greedy take the row's plain argmax inside the masks (no penalties, no penalty window) instead of a draw
	/// \return the token, already reported to the constraint; no logprob is recorded
	/// \note Same constraint mask, ignore_eos / min_tokens EOS mask and fallback as _sample().
	int _sample_row(const float* row, int vocab, chat_meta_info_t& meta_info, int ahead, bool greedy);

	/// \brief The masks, draw, fallback and constraint step _sample() and _sample_row() share
	/// \param at the logit of id i, read only by the fallback
	/// \param draw (mask or nullptr, raw) -> the sampler's token
	template <typename At, typename Draw>
	int _sample_masked(std::size_t n, At at, Draw draw, chat_meta_info_t& meta_info, bool no_eos,
	                   sample_logprobs_t* raw);

	/// \brief Add a token's entry to meta_info.logprobs
	/// \param token_logit the token's raw logit
	/// \param raw its distribution's normaliser and top tokens; the top tokens are moved out
	/// \return false, adding nothing, for a special token, which never reaches the output
	/// \note Callers check meta_info.logprobs_top_n first. For tokens an engine
	///       commits without _sample(), such as speculated ones.
	bool _record_logprob(chat_meta_info_t& meta_info, int token, float token_logit,
	                     sample_logprobs_t& raw);

	/// \brief Report a token the model is made to emit rather than samples
	/// \note For the think preamble some generate()s feed after insert(); the
	///       constraint has to see it like any generated text. The first forced
	///       token of a turn also drops the sample insert() made, which such a
	///       generate() never uses.
	void _force_token(chat_meta_info_t& meta_info, int token);

	/// \brief Drop the sample insert() made when generate() feeds tokens instead
	/// \note For preamble tokens that never reach the output, like the empty
	///       think block fed when thinking is off: the constraint does not see
	///       them, as the output parser does not either.
	void _skip_insert_sample(chat_meta_info_t& meta_info);
	/// \brief Scratch bitmask the constraint fills before each sample
	std::vector<uint32_t> constraint_mask_;
	/// \brief Grammar compiler over this model's vocabulary, built on first use
	std::unique_ptr<chat_grammar_engine> grammar_engine_;
	std::string grammar_engine_path_;
	/// \brief The token that opens a reasoning block (chat_format.reasoning_start), looked
	///        up when that marker changes: -1 when it is not a single token
	int reasoning_open_id_ = -1;
	std::string reasoning_open_for_;
	bool reasoning_open_known_ = false;
	int reasoning_open_id();

public:
	//************ Shared by all models *************/

	/// \brief true if this model clears the kv cache on every insert() and
	///        does not preserve context across turns (e.g. qwen3vl_flash).
	bool single_turn = false;

	virtual ~AutoModel();

	AutoModel(flm_rt::device* npu_device_inst, std::string current_model = "");

	/// \brief Clear the context
	virtual void clear_context();

	/// \brief Mark this instance as running under `flm serve` (vs. `flm run`)
	/// \param value true if running under `flm serve`
	void set_server_mode(bool value) { is_server_mode = value; }

	/// \brief Get the current model
	/// \return the current model
	std::string get_current_model();

	/// \brief Get the id of the backend the model is loaded on
	/// \return the backend id, or empty when no model is loaded
	virtual std::string backend_id() const noexcept {
		return backend_ ? backend_->id() : std::string();
	}
	virtual bool supports_manual_thinking_budget() const { return false; }

	/// \brief Get the current context length
	/// \return the current context length
	virtual int get_current_context_length();

	/// \brief Set the sampler
	/// \param sampler_config the sampler config
	virtual void set_sampler(sampler_config& sampler_config);

	/// \brief Remember the settings a request may change, as the model loaded them
	/// \note Call after load_model()
	void save_request_settings();

	/// \brief Put back the settings save_request_settings() remembered: sampling and thinking
	/// \note The server calls it before applying a request's settings, so a setting one
	///       request leaves out falls back to the model's default rather than to what
	///       the previous request asked for.
	void restore_request_settings();

	/// \brief Remember the request settings that live in a model class's own fields
	///        (reasoning_effort levels, conversational_mode, image_max_tokens)
	/// \note Called by save_request_settings(); a model with such fields overrides both hooks
	virtual void save_model_request_settings() {}

	/// \brief Put back what save_model_request_settings() remembered
	/// \note Called by restore_request_settings()
	virtual void restore_model_request_settings() {}

	/// \brief Set the max length
	/// \param MAX_L the max length
	virtual void set_max_length(unsigned int MAX_L);

	/// \brief Get the max length
	/// \return the max length
	unsigned int get_max_length() const { return MAX_L; }

	/// \brief Effective decode token ceiling (MAX_L, or lower backend-enforced limit)
	uint32_t get_decode_cap() const { return this->decode_cap(); }

	/// \brief Largest cached context (in tokens) held across live history, prefix slots, and backend slots
	std::size_t hot_context_tokens() const {
		std::size_t best = static_cast<std::size_t>(total_tokens);
		if (token_history.size() > best) best = token_history.size();
		const std::size_t slots_max = prefix_cache_.max_cached_tokens();
		if (slots_max > best) best = slots_max;
		if (backend_) {
			const std::size_t backend_max = backend_->cached_context_tokens();
			if (backend_max > best) best = backend_max;
		}
		return best;
	}

	/// \brief Whether this model's runtime engine can spill its prefix cache to disk (flm_state_api v2)
	bool can_spill_prefix_cache() const {
		return prefix_cache_.enabled() && prefix_cache_.can_spill();
	}

	/// \brief Largest prompt/backend cached context (in tokens) that must be covered by spill snapshots
	///        before eviction is treated as spill-safe (excludes freshly decoded output tokens in total_tokens)
	std::size_t spill_required_tokens() const {
		std::size_t best = prefix_cache_.max_cached_tokens();
		if (backend_) {
			const std::size_t backend_max = backend_->cached_context_tokens();
			if (backend_max > best) best = backend_max;
		}
		return best;
	}

	/// \brief Tail tolerance (tokens) below which PrefixSlotCache intentionally skips saving an end snapshot
	std::size_t spill_tail_tolerance_tokens() const {
		return prefix_cache_.min_end_gain;
	}

	/// \brief Longest saved prefix snapshot (in tokens) that spill() would actually write within max_bytes
	std::size_t spillable_context_tokens(std::size_t max_bytes) const {
		return prefix_cache_.max_spillable_tokens(max_bytes);
	}

	/// \brief Generation-prefix tokens trimmed from the rendered prompt before prefill
	virtual size_t prompt_trim_tokens(bool continue_final_message) const {
		(void)continue_final_message;
		return 0;
	}

	/// \brief Extra tokens generate() runs ahead of prefill total_tokens inside MAX_L
	virtual size_t generate_engine_lead(bool continue_final_message) const {
		(void)continue_final_message;
		return 0;
	}

	/// \brief Whether a text-only encoded prompt passes this frontend's token admission rules
	virtual bool validate_text_prompt_tokens(const std::vector<int>& tokens) const {
		(void)tokens;
		return true;
	}

	/// \brief Show the model info
	/// \return the model info
	virtual std::string show_model_info();

	/// \brief Show the profile
	/// \return the profile
	virtual std::string show_profile();

	/// \brief Get the history
	/// \return the history
	virtual std::pair<std::string, std::vector<int>> get_history();

	/// \brief Verbose
	void verbose();

	/// \brief total time held by one profiler slot, in ms
	/// \param slot index into profiler_list, see profiler_type
	float get_profiler_ms(int slot){
		time_utils::time_with_unit t = this->profiler_list[slot].get_total_time();
		return time_utils::cast_to_s(t).first * 1000.0f;
	}

	/// \brief profiler slot ids, so a harness can break a turn down by phase
	enum profiler_slot_t {
		SLOT_PREFILL = PREFILL_TIME,
		SLOT_DECODING = DECODING_TIME,
		SLOT_SAMPLING = SAMPLING_TIME,
		SLOT_ENCODE = TKOEN_ENCODE_TIME,
		SLOT_DECODE = TKOEN_DECODE_TIME,
	};

	float get_ttft(){
    	time_utils::time_with_unit ttft_time = this->profiler_list[TTFT_TIME].get_total_time();
		time_utils::time_with_unit ttft_in_second = time_utils::cast_to_s(ttft_time);
		return ttft_in_second.first;
	}

	/// \brief Set the topk
	/// \param topk the topk
	void set_topk(int topk);

	/// \brief Set the topp
	/// \param topp the topp
	void set_topp(float topp);

	/// \brief Set the minp
	/// \param topp the minp
	void set_minp(float minp);

	/// \brief Set the temperature
	/// \param temperature the temperature
	void set_temperature(float temperature);

	/// \brief Set the presencepenalty
	/// \param presence_penalty the presence penalty
	void set_presence_penalty(float presence_penalty);

	/// \brief Set the repetition penalty
	/// \param repetition_penalty the repetition penalty
	void set_repetition_penalty(float repetition_penalty);

	/// \brief Set the frequency penalty
	/// \param frequency_penalty the frequency penalty
	void set_frequency_penalty(float frequency_penalty);
	/// Set either signed additive penalty without changing the other model default.
	void set_additive_penalties(std::optional<float> presence, std::optional<float> frequency);

	/// \brief Set the penalty window
	/// \param penalty_window how many generated tokens the penalties look at:
	///        -1 the whole reply, 0 penalties off
	void set_penalty_window(int penalty_window);

	/// \brief Restart sampling from a seed, with an empty penalty window
	/// \param seed the seed
	/// \note Marks the request as seeded (see seeded_request()) until the next restore_request_settings().
	void set_seed(uint64_t seed);

	/// \brief Whether the current request set a seed
	/// \note Speculative engines then decide when to speculate from the tokens alone, so the same seed gives the same text.
	bool seeded_request() const { return this->seeded_request_; }

	/// \brief Start the ttft timer
	/// \return the ttft timer
	void start_ttft_timer();

	/// \brief Stop the ttft timer
	/// \return the ttft timer
	void stop_ttft_timer();

	/// \brief Reset the total timer
	/// \return the total timer
	void reset_total_timer();

	/// \brief Start the total timer
	/// \return the total timer
	void start_total_timer();

	/// \brief Stop the total timer
	/// \return the total timer
	void stop_total_timer();


	inline bool is_normal_token(int token) {
		if (token == this->bos_token_id){
			return false;
		}
		else {
			for (auto& id : this->eos_token_ids){
				if (token == id){
					return false;
				}
			}
		}
		return true;
	}

	inline bool is_eos(int token) {
		return std::find(this->eos_token_ids.begin(), this->eos_token_ids.end(), token) != this->eos_token_ids.end();
	}

	/// \brief The text a token adds to the output, as generate() writes it
	/// \note Bytes, not necessarily whole UTF-8 characters: a byte level token
	///       can carry part of one.
	virtual std::string token_text(int token);

	/// \brief Encode text with this frontend's tokenizer.
	/// \note Extension frontends override this instead of exposing a C++
	///       Tokenizer object across the stable ABI.
	virtual std::vector<int> encode_text(const std::string& text);

	/// A private host-only renderer for diagnostics, or null if this frontend cannot reproduce
	/// its prompt without a live engine. No device, cache or per-request state is shared.
	virtual std::unique_ptr<AutoModel> make_prompt_renderer() const { return {}; }

	/// \brief Path used by the host grammar engine for this tokenizer.
	virtual std::string tokenizer_json_path() const;

	/// \brief Whether every output token goes through _sample(), so logprobs can be reported
	virtual bool supports_logprobs() const {
		return true;
	}

	/// \brief Whether a request can continue its final assistant message (continue_final_message)
	/// \note Off unless a model says otherwise: its insert() must pass the flag to
	///       apply_chat_template() and keep every prompt token, and its generate()
	///       must start from the sample insert() made rather than feed a preamble.
	virtual bool supports_continue_final_message() const {
		return false;
	}

	/// \brief Prepare the benchmark
	/// \param text the text to benchmark
	/// \return a pair of the number of tokens and the text that produce 1000 tokens
	std::pair<int, std::string> prepare_benchmark(std::string& text){
		std::vector<int> tokens = this->encode_text(text);
		int num_tokens = tokens.size();
		std::string benchmark_text = text;
		if (num_tokens > 1000 - 32) {
			tokens.resize(1000 - 32); // considering that the chat template always add some tokens to it
			benchmark_text.clear();
			for (int token : tokens) benchmark_text += this->token_text(token);
		}
		return { num_tokens, benchmark_text };
	}

	//************ Unique for each model *************/
	
	virtual void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") {}
	virtual std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) = 0;
	/// \brief Turn structure of the prompt, used by the prompt cache only
	/// \note Output parsing goes by get_chat_format(), not by this
	virtual chat_template_type_t get_chat_template_type() {
		return chat_template_type_t::chat_ml;
	}
	/// \brief What this model's chat template does with `developer` and with a `system` message after the first turn
	/// \note Probed through apply_chat_template, the first time it is asked and again when the template changes.
	///       Not synchronized: callers are serialized by the accelerator queue (/v1/chat/completions is an NPU route,
	///       http_guard.hpp); a caller outside that queue needs a lock
	const flm::chat::message_role_support& message_roles();
	/// \brief How this model writes reasoning and tool calls
	/// \note Detected from the chat template and the tokenizer when the tokenizer is set up
	const chat_format_spec& get_chat_format() const {
		return this->chat_format;
	}
	virtual bool check_using_checkpint() {
		return true;
	}
	/// \brief Whether the model decides on its own, from the tokens, how much of
	///        the previous prompts it can reuse
	/// \note True makes the server stop clearing the context on a message-level
	///       cache miss and always pass restore_allowed: the model matches the
	///       rendered prompt against its saved prefixes, or its checkpoint on an
	///       engine that matches token prefixes, and falls back to a full
	///       prefill by itself.
	virtual bool manages_prefix_cache() const {
		return this->prefix_cache_.enabled() ||
		       (this->backend_ && this->backend_->matches_token_prefixes());
	}

	/// \brief the model transcribes whole audio files itself (/v1/audio/transcriptions), without the Whisper sidecar
	virtual bool supports_transcription() const {
		return false;
	}

	/// \brief --prefix-cache-mb / --prefix-slots / --prefix-min-gain / --prefix-min-boundary (-1 = the default, 0 slots = off);
	///        call before load_model
	void set_prefix_limits(int cache_mb, int slots, int min_gain = -1, int min_boundary = -1) {
		this->prefix_cache_mb_arg_ = cache_mb;
		this->prefix_slots_arg_ = slots;
		this->prefix_min_gain_arg_ = min_gain;
		this->prefix_min_boundary_arg_ = min_boundary;
		this->prefix_cache_.configure(cache_mb, slots, min_gain, min_boundary);
	}
	/// \brief write the saved prompt snapshots to a file before the model is unloaded (serve --kv-spill-dir); see PrefixSlotCache::spill
	PrefixSlotCache::spill_t prefix_spill(const std::string& path, const std::string& identity, size_t max_bytes) const {
		return this->prefix_cache_.spill(path, identity, max_bytes);
	}
	/// \brief after load_model: read back what prefix_spill() wrote, and delete the file; see PrefixSlotCache::restore
	PrefixSlotCache::spill_t prefix_restore(const std::string& path, const std::string& identity) {
		return this->prefix_cache_.restore(path, identity);
	}
	/// \brief Whether the chat template is rendered with thinking on
	/// \note Only models with a thinking switch override this; the rest reason or
	///       not as their template decides, which the constraint leaves alone.
	virtual bool thinking_enabled() const {
		return true;
	}
	/// \brief Whether the chat template is shown the request's tools
	/// \note A model that is not shown them gets no tool grammar and refuses a forced call
	virtual bool tools_enabled() const {
		return true;
	}

	/// \brief Build the sampling constraint a request asks for
	/// \return null when the request needs no constraint
	/// \throws std::invalid_argument when the model cannot do what the request asks
	std::shared_ptr<decode_constraint> make_constraint(const chat_constraint_request& request);
	/// \brief Insert the tokens
	/// \param tokens the tokens
	/// \param is_system_prompt the is system prompt
	/// \return true if the tokens are inserted successfully, false otherwise
	virtual bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) = 0;

	/// \brief Generate the tokens with prompt
	virtual std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) = 0;
	std::string generate_with_prompt(
		chat_meta_info_t& meta_info,
		lm_uniform_input_t& input,
		int length_limit,
		std::ostream& os,
		std::function<bool()> is_cancelled);

	/// \brief Configure a parameter with type-erased value
	/// \param parameter_name the name of the parameter
	/// \param value the value to set (can be any type)
	/// \return true if the parameter was configured successfully, false otherwise
	virtual bool configure_parameter(std::string parameter_name, const std::any& value) {
		if (parameter_name == "system_prompt") {
			try {
				this->user_system_prompt = std::any_cast<std::string>(value);
				this->extra_context["user_system_prompt"] = this->user_system_prompt;
				return true;
			} catch (const std::bad_any_cast&) {
				return false;
			}
		}
		return false;
	}

	/// \brief Convenience template wrapper for type-safe parameter configuration
	template<typename T>
	bool configure_parameter(std::string parameter_name, const T& value) {
		return configure_parameter(parameter_name, std::any(value));
	}

	/// \brief Render the chat
	/// \param continue_final_message continue the final assistant message instead of opening a new turn
	virtual std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) = 0;

};


