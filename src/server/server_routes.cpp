/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file server_routes.cpp
 * \brief Register the model-backed HTTP routes.
 * \author FastFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#include <set>
#include "server.hpp"
#include "device_load.hpp"
#include "rest_handler.hpp"

#include <cstdlib>
#include <string_view>
#include <utility>

namespace {
/// \brief serving a minicpm-v-4.7-q80 family model (under any tag): parallel shots (8 slots) and vision groups
///        of 8 are on unless the caller set FLM_MINICPM_V_BATCH / FLM_MINICPM_V_VISION_AHEAD; any other model
///        keeps today's defaults (all off)
void minicpm_v_q80_serve_defaults(const model_list& models, const std::string& model_tag) {
    if (model_tag == "model-faker") return;
    const nlohmann::json info = models.get_model_info(model_tag).second;
    const std::string family = info.value("details", nlohmann::json::object()).value("family", std::string());
    if (family != "minicpm-v-4.7-q80") return;
    const std::pair<const char*, const char*> defaults[] = {{"FLM_MINICPM_V_BATCH", "8"},
                                                              {"FLM_MINICPM_V_VISION_AHEAD", "8"}};
    for (const auto& [name, value] : defaults) {
        if (std::getenv(name) != nullptr) continue;
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 0);
#endif
    }
}
}  // namespace

///@brief create lm server
///@param models the model list
///@param downloader the downloader
///@param default_tag the default tag
///@param port the port
///@return the server
std::unique_ptr<WebServer> create_lm_server(model_list& models, ModelDownloader& downloader, program_args_t& args,
                                            flm_rt::device* npu_device) {
    minicpm_v_q80_serve_defaults(models, args.model_tag);
    if (const int slots = RestHandler::minicpm_v_batch_slots(); slots >= 2 && !args.socket_given) {
        // one connection for every request the server may hold: the batch's shared leases plus the waiting queue
        const size_t wanted = static_cast<size_t>(2 * slots + 2) + args.max_npu_queue;
        if (args.max_socket_connections < wanted) {
            args.max_socket_connections = wanted;
            header_print("FLM", "FLM_MINICPM_V_BATCH: up to " << wanted << " socket connections (--socket to change)");
        }
    }
    auto server = std::make_unique<WebServer>(args.host, args.port, args.cors);
    server->set_allow_request_half_close(args.allow_request_half_close);
    server->set_idle_timeout(std::chrono::seconds(args.idle_timeout));
    server->set_read_timeout(std::chrono::seconds(args.read_timeout));
    server->set_write_timeout(std::chrono::seconds(args.write_timeout));
    server->set_max_requests_per_connection(static_cast<unsigned>(args.max_requests_per_connection));
    server->set_cors_origins(args.cors_origins);
    auto rest_handler = std::make_shared<RestHandler>(models, downloader, args, npu_device);
    WebServer* host_ptr = server.get();
    rest_handler->set_route_hooks({
        [host_ptr] { return host_ptr->accelerator_busy_state(); },
        [host_ptr] { return host_ptr->try_acquire_decision_turn(); },
        [host_ptr] { host_ptr->release_decision_turn(); },
        [host_ptr](std::function<void()> task) { return host_ptr->post_turn_work(std::move(task)); },
    });
    server->set_chat_classifier([rest_handler](const json& body) { return rest_handler->warm_chat_target(body); });
    if (const int slots = RestHandler::minicpm_v_batch_slots(); slots >= 2) {
        // a waiting request preps its prompt while the slots decode: room for two of them per slot, and two more
        server->set_chat_batch([rest_handler](const json& body) { return rest_handler->batch_lease_target(body); },
                               static_cast<unsigned>(2 * slots + 2));
    }
    if (args.auto_model) {
        server->set_chat_prepare([rest_handler](WebServer::ChatRequestState& chat,
                                                const std::shared_ptr<CancellationToken>& token,
                                                std::function<void(std::optional<json>, bool)> done) {
            return rest_handler->prepare_auto_request(
                {chat.body, chat.route_path, chat.auto_routed, chat.preflighted,
                 chat.routed_rule, chat.warning_header, chat.effort_param,
                 chat.wire_stream, chat.show_local_thinking, chat.thinking_budget},
                token, std::move(done));
        });
    }

    // Register Ollama-compatible routes
    server->register_handler("POST", "/api/show",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
                if (!req.body().empty()) {
                    request_json = take_request_body(req, session);
                }
                rest_handler->handle_show(request_json, send_response, send_streaming_response);
        });

    server->register_handler("POST", "/api/generate",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            if (!req.body().empty()) {
                request_json = take_request_body(req, session);
            }
            rest_handler->handle_generate(request_json, send_response, send_streaming_response, cancellation_token);
        });

    server->register_handler("POST", "/api/chat",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            if (!req.body().empty()) {
                request_json = take_request_body(req, session);
            }
            rest_handler->handle_chat(request_json, send_response, send_streaming_response, cancellation_token);
        });

    server->register_handler("GET", "/api/ps",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            rest_handler->handle_ps(request_json, send_response, send_streaming_response);
        });

    server->register_handler("POST", "/api/embeddings",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            if (!req.body().empty()) {
                request_json = take_request_body(req, session);
            }
            rest_handler->handle_embeddings(request_json, send_response, EmbeddingPolicy::Legacy,
                    [&] { return cancellation_token && cancellation_token->cancelled(); });
        });

    server->register_handler("GET", "/api/tags",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            rest_handler->handle_models(request_json, send_response, send_streaming_response);
        });

    server->register_handler("GET", "/api/version",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            rest_handler->handle_version(request_json, send_response, send_streaming_response);
        });

    // Add NPU status endpoint
    server->register_handler("GET", "/api/npu/status",
        [host = server.get()](const http::request<http::string_body>& req,
           std::function<void(const json&)> send_response,
           std::function<void(const json&, bool)> send_streaming_response,
           std::shared_ptr<HttpSession> session,
           std::shared_ptr<CancellationToken> cancellation_token) {
            const auto status = host->accelerator_status();
            json response = {
                {"npu_available", status.active == 0},
                {"active_requests", status.active},
                {"message", status.active == 0 ? "NPU is available" : "NPU is currently in use"}
            };
            send_response(response);
        });

    // Add other endpoints...
    server->register_handler("POST", "/api/pull",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            if (!req.body().empty()) {
                request_json = take_request_body(req, session);
            }
            rest_handler->handle_pull(request_json, send_response, send_streaming_response);
        });

    server->register_handler("GET", "/v1/flm/devices",
        [read = device_load::make_reader(), host = server.get()](const auto&, auto send, auto, auto, auto) {
            const auto sample = read();
            const auto row = [](const char* kind, const device_load::Device& d) -> json {
                return {{"device", kind}, {"name", d.name}, {"utilization_percent", d.usage.total},
                        {"own_utilization_percent", d.usage.own}, {"memory_shared_bytes", d.shared},
                        {"memory_dedicated_bytes", d.dedicated}};
            };
            const auto [active, queued] = host->accelerator_status();
            send(json{{"devices", {row("npu", sample.npu), row("gpu", sample.gpu)}},
                      {"system_memory_available_bytes", sample.available}, {"sampled_at", sample.sampled_at},
                      {"server", {{"accelerator_busy", active != 0}, {"queued_requests", queued}}}});
        });

    // Add OpenAI endpoints
    server->register_handler("GET", "/v1/version",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
                rest_handler->handle_version(request_json, send_response, send_streaming_response);
        });

    server->register_handler("GET", "/v1/models",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                std::string_view target(req.target().data(), req.target().size());
                send_response(rest_handler->model_inventory(target));
        });

    server->register_handler("GET", "/health",
        [rest_handler](const auto&, auto reply, auto, auto, auto) { reply(rest_handler->health()); });

    for (const char* path : {"/tokenize", "/detokenize", "/apply-template"}) {
        server->register_handler("POST", path,
            [rest_handler, path](const auto& req, auto reply, auto, auto session, auto) {
                reply(rest_handler->prompt_diagnostic(path, take_request_body(req, session)));
            });
    }

    server->register_handler("POST", "/v1/embeddings",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
                if (!req.body().empty()) {
                    request_json = take_request_body(req, session);
                }
                rest_handler->handle_embeddings(request_json, send_response, EmbeddingPolicy::OpenAI,
                    [&] { return cancellation_token && cancellation_token->cancelled(); });
        });

    // Reranking (flm serve <rerank tag>): the Jina / Cohere / llama.cpp request shape on every path they use.
    for (const char* path : {"/v1/rerank", "/rerank", "/v1/reranking", "/api/rerank"}) {
        server->register_handler("POST", path,
            [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
                if (!req.body().empty()) {
                    request_json = take_request_body(req, session);
                }
                rest_handler->handle_rerank(request_json, send_response,
                    [&] { return cancellation_token && cancellation_token->cancelled(); });
        });
    }

    // System One decisions (d3:lite via --decision); /v1/decisions is the alias vLLM Semantic
    // Router also accepts. The handler parses the raw body itself.
    for (const char* path : {"/v1/systemone", "/v1/decisions"}) {
        server->register_handler("POST", path,
            [rest_handler](const http::request<http::string_body>& req,
                std::function<void(const json&)> send_response,
                std::function<void(const json&, bool)> send_streaming_response,
                std::shared_ptr<HttpSession> session,
                std::shared_ptr<CancellationToken> cancellation_token) {
                    rest_handler->handle_systemone(req.body(), send_response);
            });
    }

    server->register_handler("GET", "/v1/systemone/models",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                rest_handler->handle_systemone_models(send_response);
        });

    if (args.auto_model) {
        server->register_handler("POST", "/v1/route",
            [rest_handler](const http::request<http::string_body>& req,
                          std::function<void(const json&)> send_response,
                          std::function<void(const json&, bool)> send_streaming_response,
                          std::shared_ptr<HttpSession> session,
                          std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
                if (!req.body().empty()) {
                    request_json = take_request_body(req, session);
                }
                rest_handler->handle_openai_route(request_json, send_response, cancellation_token);
            });
    }

    server->register_handler("POST", "/v1/chat/completions",
        [rest_handler](const http::request<http::string_body>& req,
                      std::function<void(const json&)> send_response,
                      std::function<void(const json&, bool)> send_streaming_response,
                      std::shared_ptr<HttpSession> session,
                      std::shared_ptr<CancellationToken> cancellation_token) {
            auto& chat = session->chat_request;
            std::function<void(const std::string&)> set_route_header;
            std::function<void(const std::string&)> set_warning_header;
            if (chat.auto_routed && session) {
                set_route_header = [session](const std::string& rule) { session->set_route_header(rule); };
                if (!chat.warning_header.empty()) {
                    set_warning_header = [session](const std::string& w) { session->set_warning_header(w); };
                }
            }
            rest_handler->handle_openai_chat_completion(take_request_body(req, session), send_response, send_streaming_response,
                                                       cancellation_token, chat.target, chat.auto_routed,
                                                       chat.preflighted, chat.effort_param, chat.routed_rule,
                                                       std::move(set_route_header), chat.batched,
                                                       chat.warning_header, std::move(set_warning_header));
        });

    server->register_handler("POST", "/v1/messages",
        [rest_handler](const http::request<http::string_body>& req, auto send, auto stream,
                       std::shared_ptr<HttpSession> session, auto cancel) {
            auto& chat = session->chat_request;
            std::function<void(const std::string&)> set_route_header;
            std::function<void(const std::string&)> set_warning_header;
            if (chat.auto_routed && session) {
                set_route_header = [session](const std::string& rule) { session->set_route_header(rule); };
                if (!chat.warning_header.empty()) {
                    set_warning_header = [session](const std::string& w) { session->set_warning_header(w); };
                }
            }
            rest_handler->handle_anthropic_messages(take_request_body(req, session), std::move(send),
                                                    std::move(stream), std::move(cancel),
                                                    chat.auto_routed, chat.routed_rule, std::move(set_route_header),
                                                    chat.warning_header, std::move(set_warning_header),
                                                    chat.wire_stream, chat.show_local_thinking, chat.thinking_budget);
        });

    server->register_handler("POST", "/v1/responses",
        [rest_handler](const http::request<http::string_body>& req, auto send_response,
                       auto send_streaming_response, std::shared_ptr<HttpSession> session, auto cancellation_token) {
            auto& chat = session->chat_request;
            std::function<void(const std::string&)> set_route_header;
            std::function<void(const std::string&)> set_warning_header;
            if (chat.auto_routed && session) {
                set_route_header = [session](const std::string& rule) { session->set_route_header(rule); };
                if (!chat.warning_header.empty()) {
                    set_warning_header = [session](const std::string& w) { session->set_warning_header(w); };
                }
            }
            rest_handler->handle_openai_responses(take_request_body(req, session), std::move(send_response),
                                                 std::move(send_streaming_response), std::move(cancellation_token),
                                                 chat.auto_routed, chat.routed_rule, std::move(set_route_header),
                                                 chat.warning_header, std::move(set_warning_header));
        });

    server->register_handler("POST", "/v1/audio/transcriptions",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
#ifndef FLM_NO_AUDIO
                std::map<std::string, MultipartPart> parts;
                try {
                    parts = parse_multipart(req);
                } catch (const std::exception& e) {   // not a multipart/form-data body: the client's mistake, not a server error
                    send_response(flm::error_model::make_error(
                        400, std::string("the request must be multipart/form-data with a \"file\" field: ") + e.what()));
                    return;
                }
                request_json["model"] = parts["model"].content;
                request_json["file"] = parts["file"].content;
                for (const char* field : {"language", "prompt", "response_format", "stream", "chunk_size_ms", "lookahead_ms", "unfixed_token_num"}) {
                    auto it = parts.find(field);
                    if (it != parts.end()) {
                        request_json[field] = it->second.content;
                    }
                }
#endif
                rest_handler->handle_openai_audio_transcriptions(request_json, send_response, send_streaming_response, cancellation_token);
        });

    server->register_handler("POST", "/v1/audio/speech",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
#ifndef FLM_NO_AUDIO
                const std::string content_type(req[http::field::content_type]);
                if (content_type.rfind("multipart/form-data", 0) == 0) {
                    std::map<std::string, MultipartPart> parts;
                    try {
                        parts = parse_multipart(req);
                    } catch (const std::exception& e) {
                        send_response(flm::error_model::make_error(400, std::string("bad multipart/form-data body: ") + e.what()));
                        return;
                    }
                    // form fields are text: the number and true / false fields are read as JSON values, the file as raw bytes
                    static const std::set<std::string> typed = {"seed", "temperature", "top_k", "top_p", "repetition_penalty",
                                                                "max_new_tokens", "speed", "do_sample", "x_vector_only"};
                    for (const auto& [name, part] : parts) {
                        if (name == "ref_audio" && !part.filename.empty()) {
                            request_json["__ref_audio_bytes"] = part.content;
                            continue;
                        }
                        const json value = typed.count(name) ? json::parse(part.content, nullptr, false) : json();
                        request_json[name] = !value.is_discarded() && (value.is_number() || value.is_boolean()) ? value : json(part.content);
                    }
                    rest_handler->handle_openai_audio_speech(request_json, send_response, send_streaming_response, cancellation_token);
                    return;
                }
#endif
                if (!req.body().empty()) {
                    request_json = take_request_body(req, session);
                }
                rest_handler->handle_openai_audio_speech(request_json, send_response, send_streaming_response, cancellation_token);
        });

    server->register_handler("POST", "/v1/completions",
        [rest_handler](const http::request<http::string_body>& req,
            std::function<void(const json&)> send_response,
            std::function<void(const json&, bool)> send_streaming_response,
            std::shared_ptr<HttpSession> session,
            std::shared_ptr<CancellationToken> cancellation_token) {
                json request_json;
                if (!req.body().empty()) {
                    request_json = take_request_body(req, session);
                }
                rest_handler->handle_openai_completion(request_json, send_response, send_streaming_response, cancellation_token);
        });


    // Add cancel endpoint - capture server by raw pointer
    WebServer* server_ptr = server.get();
    server->register_handler("POST", "/api/cancel",
        [server_ptr](const http::request<http::string_body>& req,
                     std::function<void(const json&)> send_response,
                     std::function<void(const json&, bool)> send_streaming_response,
                     std::shared_ptr<HttpSession> session,
                     std::shared_ptr<CancellationToken> cancellation_token) {
            json request_json;
            if (!req.body().empty()) {
                request_json = take_request_body(req, session);
            }

            if (!request_json.contains("request_id")) {
                json error_response = {{"error", "request_id is required"}};
                send_response(error_response);
                return;
            }

            if (auto bad = flm::http_guard::validate_cancel_request_id(request_json)) {
                send_response(*bad);
                return;
            }
            const std::string request_id = request_json.at("request_id").get<std::string>();

            // Try to cancel the request
            bool cancelled = server_ptr->cancel_request(request_id);

            json response;
            if (cancelled) {
                response["cancelled"] = true;
                response["message"] = "Request cancelled successfully";
            } else {
                response["cancelled"] = false;
                response["message"] = "Request not found or already completed";
            }
            send_response(response);
        });

    return server;
}
