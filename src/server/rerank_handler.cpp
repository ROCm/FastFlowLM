/*!
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file rerank_handler.cpp
 * \brief Reranking model loading and request handling.
 */
#include "rest_handler.hpp"
#include "http_guard.hpp"
#include "AutoModel/modeling_qwen3_reranker.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>

///@brief Ensure the reranking model is loaded
///@param model_tag the model tag
void RestHandler::ensure_rerank_model_loaded(const std::string& model_tag) {
    const std::string tag = supported_models.rectify_model_tag(model_tag);
    if (!supported_models.is_model_supported(tag))
        throw std::invalid_argument("Unknown reranking model: " + model_tag);
    auto info = supported_models.get_model_info(tag).second;
    if (!flm::catalog::is_rerank_model(info))
        throw std::invalid_argument("Model '" + tag + "' is not a reranking model");
    if (rerank_engine && current_rerank_tag == tag) return;
    switch (downloader.is_model_downloaded(tag, false, /*fast_check=*/true)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            if (!downloader.pull_model(tag, modelscope))
                throw std::runtime_error("Failed to download reranking model: " + tag);
            info = supported_models.get_model_info(tag).second;
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            throw std::invalid_argument("Reranking model is incompatible: " + tag);
    }
    // Release device resources before constructing the replacement. A failed
    // construction/load leaves no engine or tag, so the next request retries.
    rerank_engine = nullptr;
    rerank_frontend.reset();
    current_rerank_tag.clear();
    auto* device = utils::require_npu_device(npu_device_inst, power_mode);
    const std::string family = info.at("details").at("family").get<std::string>();
    auto frontend = flm::frontend::FrontendRegistry::instance().create(family, device, info.value("frontend_provider", ""));
    auto* reranker = dynamic_cast<Qwen3_Reranker*>(frontend.get());
    if (reranker == nullptr)
        throw std::runtime_error("No reranking frontend for model family '" + family + "'");
    reranker->set_server_mode(true);
    reranker->load_model(supported_models.get_load_path(tag), info, ctx_length, preemption, backend);
    if (prefill_chunk_len_arg != -1) reranker->set_prefill_chunk_len(prefill_chunk_len_arg);
    rerank_frontend = std::move(frontend);
    rerank_engine = reranker;
    current_rerank_tag = tag;
}

///@brief Handle a rerank request (Jina / Cohere / llama.cpp shape)
///@param request the request
///@param send_response the send response
///@param cancelled whether the client went away
void RestHandler::handle_rerank(const json& request,
                                std::function<void(const json&)> send_response,
                                std::function<bool()> cancelled) {
    try {
        if (auto bad = flm::http_guard::validate_rerank(request)) {
            send_response(*bad);
            return;
        }
        if (!reranking_enabled) {
            send_response(flm::http_guard::error_body(
                "Reranking is disabled; start the server with a reranking model, e.g. `flm serve qwen3-reranker:8b`", 400));
            return;
        }
        const auto instruction_it = request.find("instruction");
        const std::string instruction = instruction_it != request.end() && instruction_it->is_string()
            ? instruction_it->get<std::string>() : std::string(Qwen3_Reranker::kDefaultInstruction);
        const std::string query = request.at("query").get<std::string>();
        std::vector<std::string> documents;
        for (const auto& item : request.at("documents")) {
            if (cancelled()) throw RerankCancelled();
            documents.push_back((item.is_object() ? item.at("text") : item).get<std::string>());
        }
        size_t top_n = documents.size();
        if (const auto it = request.find("top_n"); it != request.end() && !it->is_null())
            top_n = static_cast<size_t>(std::min<uint64_t>(it->get<uint64_t>(), documents.size()));
        const auto return_it = request.find("return_documents");
        const bool return_documents = return_it != request.end() && return_it->is_boolean() && return_it->get<bool>();

        if (cancelled()) throw RerankCancelled();
        std::lock_guard lock(rerank_mutex);
        const auto model_it = request.find("model");
        const std::string model = model_it != request.end() && model_it->is_string()
            ? model_it->get<std::string>() : current_rerank_tag;
        ensure_rerank_model_loaded(model);
        const auto start = std::chrono::steady_clock::now();
        const RerankResult result = rerank_engine->score(instruction, query, documents, cancelled);
        if (cancelled()) throw RerankCancelled();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        header_print("FLM", "Rerank: " << documents.size() << " documents, " << result.prompt_tokens
                                       << " tokens, " << seconds << " s");
        if (result.truncated > 0)
            header_print("WARNING", "Rerank: " << result.truncated << " of " << documents.size()
                                               << " documents truncated to fit the context");

        std::vector<size_t> order(documents.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return result.scores[a].relevance > result.scores[b].relevance;
        });
        const char* debug_env = std::getenv("FLM_RERANK_DEBUG");
        const bool debug = debug_env != nullptr && debug_env[0] != '\0' && std::string(debug_env) != "0";
        json results = json::array();
        for (size_t rank = 0; rank < top_n; ++rank) {
            const size_t i = order[rank];
            const RerankScore& entry = result.scores[i];
            json item = {{"index", i}, {"relevance_score", entry.relevance}};
            if (return_documents) item["document"] = {{"text", documents[i]}};
            if (debug) {
                item["logit_yes"] = entry.logit_yes;
                item["logit_no"] = entry.logit_no;
                item["tokens"] = entry.tokens;
                item["truncated"] = entry.truncated;
            }
            results.push_back(std::move(item));
        }
        send_response({
            {"model", current_rerank_tag},
            {"object", "list"},
            {"results", std::move(results)},
            {"usage", {{"prompt_tokens", result.prompt_tokens}, {"total_tokens", result.prompt_tokens}}}
        });
    }
    catch (const flm::backend::NpuUnavailable& e) {
        header_print("ERROR", "Rerank request failed: " << e.what());
        send_response(flm::error_model::make_error(500, flm::backend::kNoNpuDevice));
    }
    catch (const std::exception& e) {
        if (cancelled() || dynamic_cast<const RerankCancelled*>(&e)) {
            header_print("❌ ", "Rerank Cancelled!");
            send_response({{"error", {{"message", "Rerank request cancelled"},
                                      {"type", "request_cancelled"}, {"code", 499}}}});
            return;
        }
        const auto err = flm::error_model::exception_error(e);
        if (err.message != e.what()) {
            header_print("ERROR", "Rerank request failed: " << e.what());
        }
        send_response(flm::error_model::make_error(err));
    }
}
