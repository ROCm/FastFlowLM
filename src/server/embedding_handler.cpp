/*!
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file embedding_handler.cpp
 * \brief Embedding model loading and request handling.
 */
#include "rest_handler.hpp"
#include "http_guard.hpp"
#include "base64.hpp"
#include <bit>
#include <limits>

///@brief Ensure the embed model is loaded
///@param model_tag the model tag
void RestHandler::ensure_embed_model_loaded(const std::string& model_tag) {
    const std::string tag = supported_models.rectify_model_tag(model_tag);
    if (!supported_models.is_model_supported(tag))
        throw std::invalid_argument("Unknown embedding model: " + model_tag);
    auto info = supported_models.get_model_info(tag).second;
    if (!is_embedding_model(info))
        throw std::invalid_argument("Model is not an embedding model: " + model_tag);
    // The ASR model is the one sidecar that can be holding the hardware contexts this one needs.
    const auto with_contexts = [&](auto&& load) {
        try {
            return flm::residency::load_with_context_retry(load, [&] { return release_idle_sidecar(Sidecar::embedding); });
        } catch (const std::exception& e) {
            if (!flm::residency::hw_contexts_exhausted(e.what())) throw;
            throw std::runtime_error("Failed to load " + tag + ": " + flm::residency::explain_load_failure(e.what()));
        }
    };
    if (auto_embedding_engine && current_embedding_tag == tag) {
        if (embedding_parked_) {
            // release_idle_sidecar() lent this model's contexts to another load: take them back
            bool unused_released = false;
            try {
                flm::residency::restore_sidecar(
                    embedding_parked_, unused_released,
                    [&] { auto_embedding_engine->acquire_npu_contexts(); },
                    [] {},
                    [&] { return release_idle_sidecar(Sidecar::embedding); });
            } catch (const std::exception& e) {
                if (!flm::residency::hw_contexts_exhausted(e.what())) throw;
                throw std::runtime_error("Failed to load " + tag + ": " + flm::residency::explain_load_failure(e.what()));
            }
        }
        return;
    }
    switch (downloader.is_model_downloaded(tag, false, /*fast_check=*/true)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            if (!downloader.pull_model(tag, modelscope))
                throw std::runtime_error("Failed to download embedding model: " + tag);
            info = supported_models.get_model_info(tag).second;
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            throw std::invalid_argument("Embedding model is incompatible: " + tag);
    }
    // Release device resources before constructing the replacement. A failed
    // construction/load leaves no engine or tag, so the next request retries.
    auto_embedding_engine.reset();
    current_embedding_tag.clear();
    embedding_parked_ = false;
    auto* device = utils::require_npu_device(npu_device_inst, power_mode);
    auto_embedding_engine = with_contexts([&] {
        auto engine = get_auto_embedding_model(info, device);
        engine->load_model(supported_models.get_model_path(tag), info, preemption);
        return engine;
    });
    current_embedding_tag = tag;
}

///@brief Handle the embeddings request
///@param request the request
///@param send_response the send response
///@param policy the embedding contract selected by the route
void RestHandler::handle_embeddings(const json& request,
                                   std::function<void(const json&)> send_response,
                                   EmbeddingPolicy policy,
                                   std::function<bool()> cancelled) {
    try {
        if (auto bad = flm::http_guard::validate_embeddings(request)) {
            send_response(*bad);
            return;
        }
        const auto& input = request.at("input");
        bool as_base64 = false;
        if (policy == EmbeddingPolicy::OpenAI) {
            const auto format = request.find("encoding_format");
            if (format != request.end() && !format->is_null()) {
                if (*format != "float" && *format != "base64") {
                    send_response(flm::http_guard::error_body("Expected float or base64.", 400, "encoding_format"));
                    return;
                }
                as_base64 = *format == "base64";
            }
            const auto empty_text = [](const json& item) { return item == ""; };
            if (empty_text(input) || (input.is_array() && std::any_of(input.begin(), input.end(), empty_text))) {
                send_response(flm::http_guard::error_body("Input text must not be empty.", 400, "input"));
                return;
            }
        }
        if (!embeddings_enabled) {
            send_response({{"error", {{"message", "Embeddings are disabled; start with -e <tag> or an embedding primary model"},
                                      {"type", "invalid_request_error"}, {"code", 400}}}});
            return;
        }
        if (cancelled()) throw EmbeddingCancelled();
        std::lock_guard lock(embedding_mutex);
        std::string model = request.at("model");
        const json inputs = input.is_array() ? input : json::array({input});
        ensure_embed_model_loaded(model);
        json embedding_data = json::array();
        uint64_t prompt_tokens = 0;
        json item_request = json::object();
        if (request.contains("dimensions") && !request["dimensions"].is_null())
            item_request["dimensions"] = request["dimensions"];
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (cancelled()) throw EmbeddingCancelled();
            item_request["input"] = inputs[i];
            auto result = auto_embedding_engine->embed(item_request, cancelled, policy);
            prompt_tokens += result.prompt_tokens;
            json vector;
            if (as_base64) {
                static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                              std::endian::native == std::endian::little);
                vector = base64::to_base64({reinterpret_cast<const char*>(result.values.data()),
                                            result.values.size() * sizeof(float)});
            } else {
                vector = result.values;
            }
            embedding_data.push_back({
                {"object", "embedding"},
                {"embedding", std::move(vector)},
                {"index", i}
            });
        }
        if (cancelled()) throw EmbeddingCancelled();

        json response = {
            {"object", "list"},
            {"data", embedding_data},
            {"model", model},
            {"usage", {
                {"prompt_tokens", prompt_tokens},
                {"total_tokens", prompt_tokens}
            }}
        };
        send_response(response);
    }
    catch (const flm::backend::NpuUnavailable& e) {
        header_print("ERROR", "Embedding request failed: " << e.what());
        send_response(flm::error_model::make_error(500, flm::backend::kNoNpuDevice));
    }
    catch (const std::exception& e) {
        if (cancelled() || dynamic_cast<const EmbeddingCancelled*>(&e)) {
            send_response({{"error", {{"message", "Embedding request cancelled"},
                                      {"type", "request_cancelled"}, {"code", 499}}}});
            return;
        }
        const auto err = flm::error_model::exception_error(e);
        if (err.message != e.what()) {
            header_print("ERROR", "Embedding request failed: " << e.what());
        }
        send_response(flm::error_model::make_error(err));
    }
}
