/// \file frontend.hpp
/// \brief A single-package Qwen4 text frontend. No native Qwen4 engine casts or NPU state API.
#pragma once

#include "AutoModel/automodel.hpp"
#include "AutoModel/model_frontend.hpp"
#include "models/qwen4/adaptive/backend.hpp"
#include "models/qwen4/adaptive/catalog.hpp"
#include "models/qwen4/adaptive/startup.hpp"
#include "models/qwen4/adaptive/text_assets.hpp"
#include "models/qwen4/adaptive/text_chat.hpp"
#include "picosha2.h"

#include <atomic>
#include <bit>
#include <exception>

namespace flm::qwen4::adaptive {

template<class Generation>
class TextFrontend final : public AutoModel, public TextChat {
    struct Handoff { TextAssets text; };
    using Service = TextBackend<Generation, Handoff>;
    using Cancelled = std::function<bool()>;

    // The two calls share one attempt. Only a successful insert hands its
    // meter to generate; a throw or an early return must still leave a row.
    struct Report {
        Service& engine;
        std::ostream* out;
        const chat_meta_info_t* meta;
        const char* status = "failed";

        ~Report() noexcept {
            if (!status || !engine.meter_) return;
            const auto& m = *engine.meter_;
            const auto terminal = m.now();
            try {
                const auto nullable = [](auto value) { return value ? json(*value) : json(nullptr); };
                json row{
                    {"turn", m.turn}, {"status", status}, {"output_budget", m.output_budget},
                    {"prompt", m.prompt}, {"prefix_credited", nullable(m.prefix_credited)},
                    {"prefill_rows", m.prefill_rows}, {"prefill_tiles", m.prefill_tiles}, {"replayed", m.replayed},
                    {"prefill_start_ns", nullable(m.prefill_start_ns)},
                    {"prefill_ns", nullable(m.prefill_ns)}, {"first_sample_ns", nullable(m.first_sample_ns)},
                    {"committed", m.committed}, {"pad", m.pad}, {"eos", m.eos},
                    {"first_commit_ns", nullable(m.first_commit_ns)}, {"last_commit_ns", nullable(m.last_commit_ns)},
                    {"terminal_ns", terminal}
                };
                if (meta) {
                    if (row["status"] != "failed") row["stop"] = stop_reason_to_string(meta->stop_reason);
                    row["generated"] = meta->generated_tokens;
                    row["profile_prefill_ns"] = meta->prefill_duration;
                    row["profile_decode_ns"] = meta->decoding_duration;
                }
                if (m.prompt) {
                    // _shared_insert trims its vector. Hash the authenticated
                    // LE32 copy, after timing and before the next admission.
                    static_assert(sizeof(int) == 4 && std::endian::native == std::endian::little);
                    const auto* ids = reinterpret_cast<const unsigned char*>(engine.expected_.data());
                    row["prompt_id_digest"] = picosha2::hash256_hex_string(ids, ids + m.prompt * sizeof(int));
                }
                *out << ("\nflm.adaptive_bench " + row.dump() + "\n");
                if (std::uncaught_exceptions()) out->flush(); // unitbuf skips unwinding
            } catch (...) {
                // Diagnostics cannot replace a model error or change a reply.
                // The offline client join rejects a missing turn.
            }
            engine.meter_.reset();
        }
    };

    [[noreturn]] static void invalid(const char* why) {
        throw ModelRequestError(400, false, why, "invalid_request_error");
    }
    [[noreturn]] static void stopped(bool cleared) {
        throw ModelRequestError(500, cleared, "The Qwen4 server is stopping", "server_error");
    }
    Service& service() const {
        _shared_guard_poisoned();
        auto* handle = dynamic_cast<Service*>(backend_.get());
        if (!handle) throw std::logic_error("no paired Qwen4 text backend");
        return *handle;
    }
    static BorrowFloatLogits borrow_sampling_logits(const Service& engine, const Cancelled& cancelled) {
        return [&engine, &cancelled] {
            if (cancelled()) throw TextCancelled();
            return engine.sampling_logits();
        };
    }
    void abort(Service& backend, chat_meta_info_t& meta) {
        pending_ = nullptr;
        meta.insert_sample_pending = false;
        backend.abort();
        if (backend.poisoned()) unavailable_.store(true);
        _shared_after_inference_failure(backend.poisoned());
        _shared_guard_poisoned();
    }
    static void check_options(const chat_meta_info_t& meta) {
        if (meta.preserve_prompt_tokens() || meta.ignore_eos || meta.min_tokens || meta.thinking_budget ||
            meta.constraint || meta.generated_tokens || meta.logprobs_top_n >= 0 ||
            meta.max_prefill_len > catalog::kLocalModelPrefillChunk)
            invalid("unsupported Qwen4 text generation options");
    }

public:
    explicit TextFrontend(std::ostream* benchmark = nullptr) : AutoModel(nullptr, "Qwen4"), benchmark_(benchmark) {}

    // Check the held text files first; preparation must return that very
    // file generation.
    static std::unique_ptr<backend::ModelBackend> prepare(const backend::BackendContext& ctx,
            auto&& open_files, auto&& prepare_decoder) {
        CatalogReader::check_entry(ctx.model_path, ctx.model_info);
        check_adaptive_traits(ctx.traits);
        if (ctx.device || ctx.npu || ctx.config || ctx.tokenizer_config || ctx.enable_preemption ||
            ctx.context_length != attention_capacity || ctx.frontend_provider != backend::kAdaptiveMoeProviderId ||
            ctx.prefix_slots > 0 || ctx.prefix_cache_mb > 0)
            throw std::invalid_argument("invalid adaptive Qwen4 load context");
        std::shared_ptr<const PackageFiles> files = open_files();
        if (!files) throw std::invalid_argument("missing Qwen4 package generation");
        Handoff handoff{TextAssets(*files)};
        auto owner = std::make_unique<Service>(prepare_decoder(files), std::move(handoff));
        if (&owner->package() != files.get()) throw std::runtime_error("Qwen4 package generation mismatch");
        return owner;
    }

    // This frontend casts its engine to its own Service, so only the matching
    // backend may share the provider. Registration opens no package or runtime.
    static void register_pair(backend::BackendFactory factory, std::ostream* benchmark = nullptr) {
        constexpr auto id = backend::kAdaptiveMoeProviderId;
        backend::BackendRegistry::instance().register_provider("qwen4", backend::kAdaptiveMoeBackendId, id,
                                                               std::move(factory), Service::traits());
        frontend::FrontendRegistry::instance().register_frontend("qwen4", [benchmark](void* device) {
            if (device) throw std::invalid_argument("unexpected NPU on local Qwen4 frontend");
            return frontend::own_frontend(std::make_unique<TextFrontend>(benchmark));
        }, id);
    }

    void load_model(std::string path, json info, int context, bool preempt, const std::string& requested) override {
        CatalogReader::check_entry(path, info);
        if (!is_server_mode || backend_ || preempt || (context != -1 && context != attention_capacity) ||
            prefix_slots_arg_ > 0 || prefix_cache_mb_arg_ > 0 ||
            prefix_min_gain_arg_ != -1 || prefix_min_boundary_arg_ != -1)
            throw std::invalid_argument("expected one Qwen4 text server without switching or prefix slots");
        check_adaptive_traits(backend::BackendRegistry::instance().traits(
            "qwen4", backend::kAdaptiveMoeBackendId, backend::kAdaptiveMoeProviderId));
        // Do not open config or tokenizer paths through the default frontend.
        _shared_load_backend(std::move(path), std::move(info), context, false, requested, nullptr, false,
                             backend::kAdaptiveMoeProviderId);
        try {
            auto& engine = service();
            auto& assets = engine.assets_.text;
            if (!engine.supports_state() || !assets.tokenizer || !assets.chat)
                throw std::runtime_error("incomplete Qwen4 text handoff");
            tokenizer = std::move(assets.tokenizer);
            chat_tmpl = std::move(assets.chat);
            has_bos_token = false;
            bos_token_id = -1;
            eos_token = "<|im_end|>";
            eos_token_ids = engine.forced_eos_ids().value();
            _detect_chat_format(chat_tmpl->source());
            if (eos_token_ids != std::vector<int>{248046} || !chat_format.has_reasoning())
                throw std::runtime_error("incompatible Qwen4 template stops or reasoning markers");
            forward_on_eos = false;
            // AutoModel::set_sampler reads the *text* width on every settings
            // restore, not the physical projection width in the package.
            lm_config = std::make_unique<LM_Config>();
            lm_config->_json_config = {{"vocab_size", kTextRows}};
            sampler_config defaults;
            set_sampler(defaults);
        } catch (...) {
            lm_engine = nullptr;
            backend_.reset();
            backend_provider_.clear();
            tokenizer.reset();
            chat_tmpl.reset();
            lm_config.reset();
            sampler.reset();
            is_model_loaded = false;
            throw;
        }
    }

    bool manages_prefix_cache() const override { return true; }
    bool thinking_enabled() const override { return false; }
    bool tools_enabled() const override { return false; }
    std::string token_text(int token) override {
        // PAD cuts PLE history but is not EOS. Keep the sampled ID and its
        // budget charge, never the control spelling in the client's reply.
        return token == 248044 ? std::string{} : AutoModel::token_text(token);
    }
    std::string tokenizer_json_path() const override { return {}; } // no path-based grammar
    void set_max_length(unsigned int length) override {
        if (length != attention_capacity) throw std::invalid_argument("Qwen4 text context is fixed at 2048");
        AutoModel::set_max_length(length);
    }
    bool configure_parameter(std::string name, const std::any& value) override {
        if (name == "enable_think") {
            if (auto on = std::any_cast<bool>(&value); on && !*on) return true;
            invalid("Qwen4 text requires thinking off");
        }
        if (name == "reasoning_effort") {
            if (auto effort = std::any_cast<std::string>(&value); effort && (*effort == "off" || *effort == "none"))
                return true;
            invalid("Qwen4 text requires reasoning_effort=off");
        }
        return false;
    }
    std::string apply_chat_template(json& messages, json tools, bool continuing) override {
        if (!tools.empty() || continuing) invalid("expected a Qwen4 text chat");
        if (!chat_tmpl) throw std::logic_error("no Qwen4 text assets");
        TextPrompt::check_messages(messages);
        return TextAssets::render(*chat_tmpl, messages);
    }

    bool generation_available() const noexcept override {
        // The backend and file lease are immutable after publication. Do not
        // inspect the mutable sequence, sampler or prompt from a health worker.
        const auto* engine = dynamic_cast<const Service*>(backend_.get());
        if (!engine || unavailable_.load()) return false;
        return !engine->owner_->hard_stopped();
    }
    void clear_context() override {
        if (pending_ && benchmark_) {
            if (auto* engine = dynamic_cast<Service*>(backend_.get())) {
                Report abandoned{*engine, benchmark_, nullptr};
            }
        }
        pending_ = nullptr;
        if (lm_engine) AutoModel::clear_context();
    }

    bool insert(chat_meta_info_t& meta, lm_uniform_input_t& input, Cancelled cancelled) override {
        return insert_impl(meta, input, std::move(cancelled), {}, {});
    }
    bool insert_text(chat_meta_info_t& meta, lm_uniform_input_t& input, std::stop_token stop,
                     const std::function<void()>& configure) override {
        if (!stop.stop_possible() || !configure) throw std::logic_error("missing Qwen4 request handoff");
        return insert_impl(meta, input, [stop] { return stop.stop_requested(); }, stop, configure);
    }
private:
    bool insert_impl(chat_meta_info_t& meta, lm_uniform_input_t& input, Cancelled cancelled,
                     std::stop_token stop, const std::function<void()>& configure) {
        auto& engine = service();
        if (pending_) throw std::logic_error("previous Qwen4 request not finished");
        if (benchmark_) {
            auto& meter = engine.meter_.emplace();
            meter.start = TurnMeter::Clock::now();
            meter.turn = ++turns_;
        }
        Report report{engine, benchmark_, &meta};
        check_options(meta);
        if (!input.prompt.empty() || !input.tools.empty() || !input.images.empty() || !input.audios.empty() ||
            !input.raw_rgb8.empty() || !input.image_payload_types.empty() || !input.audio_payload_types.empty())
            invalid("expected text-only Qwen4 chat messages");
        TextPrompt prompt;
        try {
            prompt = TextPrompt::prepare(input.messages, input.requested_max_new_tokens, [&](const auto& messages) {
                return tokenizer->encode(TextAssets::render(*chat_tmpl, messages));
            });
        } catch (const std::invalid_argument& e) {
            invalid(e.what());
        }
        bool started = false;
        try {
            if (cancelled()) throw TextCancelled();
            engine.begin(prompt, stop, meta.restore_allowed);
            started = true;
            if (engine.meter_) {
                engine.meter_->prompt = prompt.ids.size();
                engine.meter_->output_budget = prompt.output_tokens;
            }
            if (configure) configure();
            if (engine.should_restore()) {
                const int count = lm_engine->restore();
                if (count <= 0 || count != static_cast<int>(checkpoint_his.size()) ||
                    checkpoint_his.size() >= prompt.ids.size() ||
                    !std::equal(checkpoint_his.begin(), checkpoint_his.end(), prompt.ids.begin()))
                    throw std::logic_error("Qwen4 checkpoint history mismatch");
                total_tokens = count;
                _restore_history();
            }
            if (!_shared_insert(meta, prompt.ids, cancelled, nullptr, 0, prompt.output_tokens, true,
                                borrow_sampling_logits(engine, cancelled))) {
                if (engine.owner_->hard_stopped()) throw TextStopped();
                abort(engine, meta);
                if (meta.stop_reason == CANCEL_DETECTED) report.status = "cancelled";
                return false;
            }
            if (engine.meter_) engine.meter_->first_sample_ns = engine.meter_->now();
            if (cancelled()) throw TextCancelled();
            if (lm_engine->checkpoint() != static_cast<int>(token_history.size()))
                throw std::logic_error("incomplete Qwen4 checkpoint");
            _checkpoint_history();
            allowance_ = prompt.output_tokens;
            pending_ = &meta;
            report.status = nullptr;
            return true;
        } catch (const TextStopped&) {
            if (started) abort(engine, meta);
            stopped(started);
        } catch (const TextCancelled&) {
            if (started) abort(engine, meta);
            // A disconnect may race an independent hard stop, including
            // before begin(). Never classify both as a clean client abort.
            if (engine.owner_->hard_stopped()) stopped(started);
            meta.stop_reason = CANCEL_DETECTED;
            report.status = "cancelled";
            return false;
        } catch (...) {
            if (!started)
                throw ModelRequestError(500, false, "Qwen4 generation could not be verified", "server_error");
            abort(engine, meta);
            throw;
        }
    }

public:
    std::string generate(chat_meta_info_t& meta, int limit, std::ostream& os, Cancelled cancelled) override {
        auto& engine = service();
        if (pending_ != &meta) throw std::logic_error("Qwen4 generation requires its admitted turn");
        Report report{engine, benchmark_, &meta};
        try {
            check_options(meta);
            if (cancelled()) throw TextCancelled();
            const int count = limit > 0 ? std::min(limit, allowance_) : allowance_;
            engine.before_output();
            meta.insert_sample_pending = false;
            std::function<void(std::span<const int>)> commit;
            if (engine.meter_) {
                engine.meter_->output_budget = count;
                commit = [&m = *engine.meter_](std::span<const int> ids) { m.commit(ids, m.now()); };
            }
            auto text = _shared_generate(meta, count, os, cancelled, {}, borrow_sampling_logits(engine, cancelled), commit);
            if (meta.stop_reason == CANCEL_DETECTED || cancelled()) throw TextCancelled();
            engine.finish();
            pending_ = nullptr;
            report.status = "ok";
            return text;
        } catch (const TextStopped&) {
            abort(engine, meta);
            stopped(true);
        } catch (const TextCancelled&) {
            abort(engine, meta);
            if (engine.owner_->hard_stopped()) stopped(true);
            meta.stop_reason = CANCEL_DETECTED;
            report.status = "cancelled";
            return {};
        } catch (...) {
            abort(engine, meta);
            throw;
        }
    }
    using AutoModel::generate_with_prompt;
    std::string generate_with_prompt(chat_meta_info_t& meta, lm_uniform_input_t& input, int limit,
                                     std::ostream& os) override {
        return AutoModel::generate_with_prompt(meta, input, limit, os, [] { return false; });
    }

private:
    std::ostream* benchmark_; // borrowed from the process, off for ordinary inference
    size_t turns_ = 0;
    chat_meta_info_t* pending_ = nullptr; // identity only; never dereferenced
    std::atomic<bool> unavailable_{false};
    int allowance_ = 0;
};

} // namespace flm::qwen4::adaptive
